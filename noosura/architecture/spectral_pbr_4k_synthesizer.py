"""Tiled 4K full-spectral (380-780nm) PBR synthesizer with NRC light baking and MaterialX/OpenPBR export."""
from __future__ import annotations

import math
import os
import re
import struct
import zlib
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WAVELENGTH_MIN_NM = 380.0
WAVELENGTH_MAX_NM = 780.0
NUM_BANDS = 31
LUT_SIZE = 256
MAP_NAMES = ("Albedo", "Normal", "Roughness", "Metallic", "AO", "Spectral_LUT")
PIXEL_MAPS = ("Albedo", "Normal", "Roughness", "Metallic", "AO")
_M32 = 0xFFFFFFFF
_R2 = (0.7548776662466927, 0.5698402909980532)
_SRGB_FROM_XYZ = np.array(
    [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]], dtype=np.float64
)


# ----------------------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class SpectralPBRConfig:
    """Synthesizer configuration; overlap must cover 2*ray_radius+2 so tiles are bit-consistent."""

    resolution: int = 4096
    tile_size: int = 512
    overlap: int = 64
    spectral_bands: int = NUM_BANDS
    seed: int = 0
    relief: float = 0.016
    ao_samples: int = 8
    march_steps: int = 16
    sun_samples: int = 2
    sun_steps: int = 24
    ao_power: float = 1.0
    sun_azimuth_deg: float = 135.0
    sun_elevation_deg: float = 50.0
    sun_intensity: float = 2.0
    sky_intensity: float = 0.8
    nrc_enabled: bool = True
    nrc_hidden: int = 64
    nrc_layers: int = 3
    nrc_freqs: int = 6
    nrc_steps: int = 300
    nrc_batch: int = 4096
    nrc_lr: float = 3e-3
    nrc_train_tiles: int = 8
    nrc_samples_per_tile: int = 2048
    ray_chunk: int = 32768
    bleed_pixels: int = 8
    use_colour: bool = True
    force_fallback: bool = False
    allow_oversize: bool = False
    tiny_mode: bool = False
    device: Optional[str] = None
    verify: bool = True
    seam_ratio_max: float = 4.0
    tile_error_max: float = 1e-3
    light_error_max: float = 2e-2

    def __post_init__(self) -> None:
        self.resolution = max(int(self.resolution), 16)
        self.overlap = max(int(self.overlap), 6)
        self.tile_size = max(int(self.tile_size), 8)
        self.ao_samples = max(int(self.ao_samples), 1)
        self.sun_samples = max(int(self.sun_samples), 1)
        self.march_steps = max(int(self.march_steps), 2)
        self.sun_steps = max(int(self.sun_steps), 2)
        self.spectral_bands = max(int(self.spectral_bands), 8)
        self.bleed_pixels = max(min(int(self.bleed_pixels), self.overlap), 0)

    @classmethod
    def tiny_local(cls, **overrides) -> "SpectralPBRConfig":
        """CPU-friendly preset: 512x512 maps in 256px tiles with a light sample budget."""
        base = dict(resolution=512, tile_size=256, overlap=32, ao_samples=4, march_steps=12, sun_samples=2, sun_steps=16, nrc_steps=80,
                    nrc_hidden=32, nrc_train_tiles=2, nrc_samples_per_tile=1024, bleed_pixels=4, tiny_mode=True)
        base.update(overrides)
        return cls(**base)


# ----------------------------------------------------------------------------------------------------------------------
# Hardware helpers
# ----------------------------------------------------------------------------------------------------------------------
def _pick_device(name: Optional[str]) -> torch.device:
    """Resolve the compute device, defaulting to CUDA when available."""
    if name and str(name).strip().lower() not in ("", "auto"):
        dev = torch.device(name)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _detect_mode(device: torch.device) -> str:
    """Classify the runtime as tiny_local, kaggle_t4 or high-memory."""
    try:
        from noosura.hardware_manager import FORCE_MODE_ENV, MODE_KAGGLE_T4, MODE_TINY_LOCAL

        forced = os.environ.get(FORCE_MODE_ENV)
        if forced in (MODE_KAGGLE_T4, MODE_TINY_LOCAL):
            return str(forced)
    except (ImportError, AttributeError):
        forced = None
    if device.type != "cuda":
        return "tiny_local"
    return "kaggle_t4" if torch.cuda.get_device_capability(device) < (8, 0) else "high"


def _negotiate_amp(device: torch.device) -> torch.dtype:
    """bf16 on Ampere+, fp16 on Turing/Volta, fp32 elsewhere."""
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(device) >= (8, 0) else torch.float16


# ----------------------------------------------------------------------------------------------------------------------
# Periodic procedural noise (pure functions of global integer pixel coordinates => tile independent)
# ----------------------------------------------------------------------------------------------------------------------
def _hash(x: torch.Tensor, y: torch.Tensor, seed: int) -> torch.Tensor:
    """32-bit integer lattice hash on int64 tensors."""
    h = (x * 374761393 + y * 668265263 + (int(seed) & 0xFFFFF) * 2246822519 + 1274126177) & _M32
    h = ((h ^ (h >> 13)) * 1274126177) & _M32
    return (h ^ (h >> 16)) & _M32


def _smoothstep(a: float, b: float, x: torch.Tensor) -> torch.Tensor:
    """Hermite smoothstep."""
    t = ((x - a) / (b - a)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lattice(g: torch.Tensor, period: int, res: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact integer lattice cell and fractional offset for coordinates g in [0,res)."""
    a = g * period
    i = a // res
    return i, (a - i * res).float() / res


def _perlin(gx: torch.Tensor, gy: torch.Tensor, period: int, res: int, seed: int) -> torch.Tensor:
    """Periodic 2D gradient noise in roughly [-1,1]; output [len(gy),len(gx)]."""
    ix, fx = _lattice(gx, period, res)
    iy, fy = _lattice(gy, period, res)
    fx, fy = fx[None, :], fy[:, None]
    i0, i1 = (ix % period)[None, :], ((ix + 1) % period)[None, :]
    j0, j1 = (iy % period)[:, None], ((iy + 1) % period)[:, None]

    def corner(i, j, dx, dy):
        a = _hash(i, j, seed).float() * (2.0 * math.pi / 4294967296.0)
        return torch.cos(a) * dx + torch.sin(a) * dy

    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    n00, n10 = corner(i0, j0, fx, fy), corner(i1, j0, fx - 1.0, fy)
    n01, n11 = corner(i0, j1, fx, fy - 1.0), corner(i1, j1, fx - 1.0, fy - 1.0)
    top = n00 + (n10 - n00) * u
    bot = n01 + (n11 - n01) * u
    return (top + (bot - top) * v) * 1.41421356


def _fbm(gx: torch.Tensor, gy: torch.Tensor, period: int, octaves: int, res: int, seed: int, gain: float = 0.5) -> torch.Tensor:
    """Periodic fractal Brownian motion normalised to roughly [-1,1]."""
    out, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * _perlin(gx, gy, period * (2 ** o), res, seed + 31 * o)
        norm += amp
        amp *= gain
    return out / norm


def _worley(gx: torch.Tensor, gy: torch.Tensor, period: int, res: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Periodic cellular noise returning (F1, F2-F1, cell id in [0,1])."""
    ix, fx = _lattice(gx, period, res)
    iy, fy = _lattice(gy, period, res)
    fx, fy = fx[None, :], fy[:, None]
    shape = (gy.numel(), gx.numel())
    f1 = torch.full(shape, 8.0, device=gx.device)
    f2 = torch.full(shape, 8.0, device=gx.device)
    cid = torch.zeros(shape, device=gx.device)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            h = _hash(((ix + di) % period)[None, :], ((iy + dj) % period)[:, None], seed)
            jx = (h & 0xFF).float() / 255.0
            jy = ((h >> 8) & 0xFF).float() / 255.0
            d = torch.sqrt((di + jx - fx) ** 2 + (dj + jy - fy) ** 2)
            closer = d < f1
            f2 = torch.where(closer, f1, torch.minimum(f2, d))
            cid = torch.where(closer, ((h >> 16) & 0xFFFF).float() / 65535.0, cid)
            f1 = torch.minimum(f1, d)
    return f1, f2 - f1, cid


def _rand2(gx: torch.Tensor, gy: torch.Tensor, count: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel R2 low-discrepancy samples with hashed Cranley-Patterson rotation, shapes [O,count]."""
    h = _hash(gx, gy, seed)
    o1 = (h & 0xFFFF).float() / 65536.0
    o2 = ((h >> 16) & 0xFFFF).float() / 65536.0
    s = torch.arange(1, count + 1, device=gx.device, dtype=torch.float32)
    u1, u2 = o1[:, None] + _R2[0] * s, o2[:, None] + _R2[1] * s
    return u1 - torch.floor(u1), u2 - torch.floor(u2)


# ----------------------------------------------------------------------------------------------------------------------
# Full-spectral colour pipeline (colour-science with analytic CIE/Planck fallback)
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class SpectralTables:
    """Observer/illuminant tables and the white-normalised spectrum->linear-sRGB matrix."""

    wavelengths: np.ndarray
    cmf: np.ndarray
    illuminant: np.ndarray
    rgb_from_spectrum: np.ndarray
    backend: str


@dataclass
class SpectralLUT:
    """256-entry spectral palette with per-entry metallic/roughness and its linear-sRGB projection."""

    spectra: np.ndarray
    metallic: np.ndarray
    roughness: np.ndarray
    rgb: np.ndarray


def _lobe(wl: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    """Asymmetric Gaussian lobe used by the Wyman-Sloan-Shirley CIE fit."""
    return np.exp(-0.5 * ((wl - mu) / np.where(wl < mu, s1, s2)) ** 2)


def _wyman_cmf(wl: np.ndarray) -> np.ndarray:
    """Analytic CIE 1931 2-degree colour matching functions, shape [B,3]."""
    x = 1.056 * _lobe(wl, 599.8, 37.9, 31.0) + 0.362 * _lobe(wl, 442.0, 16.0, 26.7) - 0.065 * _lobe(wl, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(wl, 568.8, 46.9, 40.5) + 0.286 * _lobe(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(wl, 437.0, 11.8, 36.0) + 0.681 * _lobe(wl, 459.0, 26.0, 13.8)
    return np.stack((x, y, z), axis=1)


def _planck(wl: np.ndarray, kelvin: float) -> np.ndarray:
    """Normalised blackbody spectrum (D65 stand-in at 6504K)."""
    lam = wl * 1e-9
    b = lam ** -5 / np.expm1(1.438777e-2 / (lam * kelvin))
    return b / b.max()


def build_spectral_tables(wavelengths: np.ndarray, use_colour: bool = True) -> SpectralTables:
    """Build CMF/illuminant tables via colour-science when installed, else analytic CIE + Planck."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    cmf, illum, backend = None, None, "analytic_cie_wyman"
    if use_colour:
        try:
            import colour

            shape = colour.SpectralShape(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, 1)
            cm = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy()
            cm.align(shape)
            il = colour.SDS_ILLUMINANTS["D65"].copy()
            il.align(shape)
            cmf = np.stack([np.interp(wl, np.asarray(cm.wavelengths, float), np.asarray(cm.values, float)[:, i]) for i in range(3)], axis=1)
            illum = np.interp(wl, np.asarray(il.wavelengths, float), np.asarray(il.values, float).reshape(-1))
            backend = "colour-science"
        except Exception:
            cmf, illum = None, None
    if cmf is None or illum is None or not np.isfinite(cmf).all() or not np.isfinite(illum).all():
        cmf, illum, backend = _wyman_cmf(wl), _planck(wl, 6504.0), "analytic_cie_wyman"
    dl = (wl[-1] - wl[0]) / (len(wl) - 1)
    m = _SRGB_FROM_XYZ @ (cmf * illum[:, None] * dl).T
    m = m / m.sum(axis=1, keepdims=True)
    return SpectralTables(wl, cmf, illum, m, backend)


def spectral_to_linear_rgb(spectra: np.ndarray, tables: SpectralTables) -> np.ndarray:
    """Project reflectance spectra [...,B] onto linear sRGB [...,3]."""
    return np.asarray(spectra, dtype=np.float64) @ tables.rgb_from_spectrum.T


def _control_spectra(wl: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eight seeded control spectra (4 metals F0 + 4 pigments) with metal flags and base roughness."""
    j = np.random.default_rng(int(seed) & 0x7FFFFFFF).uniform(-1.0, 1.0, 8)
    x = (wl - WAVELENGTH_MIN_NM) / (WAVELENGTH_MAX_NM - WAVELENGTH_MIN_NM)

    def edge(l0, w, lo, hi):
        return lo + (hi - lo) / (1.0 + np.exp(-(wl - l0) / w))

    def bump(mu, sg, base, amp):
        return base + amp * np.exp(-0.5 * ((wl - mu) / sg) ** 2)

    spec = np.stack([
        0.91 - 0.04 * x + 0.02 * j[0], edge(600 + 15 * j[1], 18, 0.06, 0.88), edge(510 + 12 * j[2], 22, 0.36, 0.93),
        bump(540 + 15 * j[3], 35, 0.05, 0.55), edge(575 + 10 * j[4], 25, 0.48, 0.95), bump(455 + 12 * j[5], 30, 0.05, 0.60),
        0.52 + 0.12 * x + 0.02 * j[6], edge(560 + 15 * j[7], 35, 0.08, 0.70)])
    metal = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.float64)
    rough = np.array([0.30, 0.65, 0.25, 0.55, 0.28, 0.70, 0.40, 0.80]) + 0.05 * j
    return np.clip(spec, 0.02, 0.98), metal, np.clip(rough, 0.05, 1.0)


def build_spectral_lut(tables: SpectralTables, seed: int, size: int = LUT_SIZE) -> SpectralLUT:
    """Interpolate control spectra into a [size,B] reflectance palette (linear ops commute with the RGB projection)."""
    spec, metal, rough = _control_spectra(tables.wavelengths, seed)
    k = len(spec)
    pos = np.linspace(0.0, 1.0, size) * (k - 1)
    lo = np.minimum(np.floor(pos).astype(np.int64), k - 2)
    f = (pos - lo)[:, None]

    def mix(a: np.ndarray) -> np.ndarray:
        return a[lo] * (1.0 - f) + a[lo + 1] * f

    spectra = mix(spec)
    rgb = np.clip(spectral_to_linear_rgb(spectra, tables), 0.0, 1.0)
    return SpectralLUT(spectra.astype(np.float32), mix(metal[:, None])[:, 0].astype(np.float32),
                       mix(rough[:, None])[:, 0].astype(np.float32), rgb.astype(np.float32))


def _srgb_encode(x: torch.Tensor) -> torch.Tensor:
    """Linear -> sRGB transfer function."""
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1.0 / 2.4) - 0.055)


# ----------------------------------------------------------------------------------------------------------------------
# Neural Radiance Cache
# ----------------------------------------------------------------------------------------------------------------------
class RadianceCache(nn.Module):
    """Torus-Fourier-encoded MLP caching incoming radiance L_in(u,v,n) (seamless by construction)."""

    def __init__(self, freqs: int = 6, hidden: int = 64, layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("k", torch.arange(1, freqs + 1, dtype=torch.float32) * (2.0 * math.pi), persistent=False)
        dims = [4 * freqs + 3] + [hidden] * layers
        blocks: List[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [nn.Linear(a, b), nn.SiLU()]
        self.net = nn.Sequential(*blocks, nn.Linear(hidden, 3))

    def forward(self, uv: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
        """uv[N,2] in [0,1), normal[N,3] -> radiance[N,3] >= 0."""
        a = uv[:, :, None] * self.k
        feats = torch.cat((torch.sin(a).flatten(1), torch.cos(a).flatten(1), normal), dim=1)
        return F.softplus(self.net(feats))


def train_radiance_cache(nrc: RadianceCache, uv: torch.Tensor, nrm: torch.Tensor, target: torch.Tensor, *, steps: int, batch: int,
                         lr: float, seed: int, amp_dtype: torch.dtype) -> float:
    """Fit the cache with the relative-L2 NRC loss under hardware-negotiated precision; returns the final loss."""
    n = uv.shape[0]
    if n == 0 or steps <= 0:
        return 0.0
    dev = uv.device
    use_amp = amp_dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and dev.type == "cuda"))
    opt = torch.optim.Adam(nrc.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
    nrc.train()
    loss_v = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch, n),), generator=gen).to(dev)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype) if use_amp else nullcontext():
            pred = nrc(uv[idx], nrm[idx]).float()
        loss = ((pred - target[idx]) ** 2 / (pred.detach() ** 2 + 0.01)).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_v = float(loss.detach())
    nrc.eval()
    return loss_v


# ----------------------------------------------------------------------------------------------------------------------
# Height-field path tracing kernels
# ----------------------------------------------------------------------------------------------------------------------
def _march(zf: torch.Tensor, w: int, ox: torch.Tensor, oy: torch.Tensor, oz: torch.Tensor, d: torch.Tensor, radius: float,
           steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ray-march a flat height field; returns (hit[O,S], hit_flat_index[O,S])."""
    t = radius * (torch.arange(1, steps + 1, device=zf.device, dtype=torch.float32) / steps) ** 2
    px = ox.float()[:, None, None] + d[..., 0:1] * t
    py = oy.float()[:, None, None] + d[..., 1:2] * t
    pz = oz[:, None, None] + 0.5 + d[..., 2:3] * t
    idx = py.round().long().clamp_(0, w - 1) * w + px.round().long().clamp_(0, w - 1)
    below = pz < zf[idx]
    first = below.int().argmax(-1)
    return below.any(-1), idx.gather(-1, first[..., None])[..., 0]


def _cosine_dirs(u1: torch.Tensor, u2: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Cosine-weighted hemisphere directions about normals n[O,3] (nz>0); output [O,S,3]."""
    nx, ny, nz = n[:, 0:1], n[:, 1:2], n[:, 2:3]
    a = -1.0 / (1.0 + nz)
    b = nx * ny * a
    t1 = torch.cat((1.0 + nx * nx * a, b, -nx), dim=1)
    t2 = torch.cat((b, 1.0 + ny * ny * a, -ny), dim=1)
    r, phi = u1.sqrt(), 2.0 * math.pi * u2
    x, y, z = (r * torch.cos(phi))[..., None], (r * torch.sin(phi))[..., None], (1.0 - u1).clamp_min(0.0).sqrt()[..., None]
    return x * t1[:, None, :] + y * t2[:, None, :] + z * n[:, None, :]


# ----------------------------------------------------------------------------------------------------------------------
# Results, certificates, export
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class SpectralCertificate:
    """Machine-checkable synthesis guarantees."""

    finite: bool
    ranges_ok: bool
    normal_unit_error: float
    spectral_ok: bool
    white_error: float
    seam_ratio: float
    tile_error: float
    light_error: float
    tile_checked: bool
    seam_ok: bool = True
    tile_ok: bool = True

    @property
    def ok(self) -> bool:
        """True when every check passed."""
        return bool(self.finite and self.ranges_ok and self.normal_unit_error < 1e-3 and self.spectral_ok and self.seam_ok and self.tile_ok)


@dataclass
class SpectralPBRResult:
    """Synthesized maps: Albedo/Normal [H,W,3], Roughness/Metallic/AO [H,W], Spectral_LUT [256,B]; extras Lightmap/Height."""

    maps: Dict[str, np.ndarray]
    extras: Dict[str, np.ndarray]
    wavelengths: np.ndarray
    lut_metallic: np.ndarray
    lut_roughness: np.ndarray
    resolution: int
    tile_size: int
    seed: int
    backends: Dict[str, str] = field(default_factory=dict)
    certificate: Optional[SpectralCertificate] = None
    metadata: Dict[str, float] = field(default_factory=dict)

    def textures(self) -> Dict[str, np.ndarray]:
        """The six AssetBundle texture maps."""
        return dict(self.maps)

    def to_torch(self, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Dict[str, torch.Tensor]:
        """Maps as torch tensors."""
        return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device=device, dtype=dtype) for k, v in self.maps.items()}


def _write_png(path: str, img: np.ndarray) -> None:
    """Minimal 8-bit grayscale/RGB PNG writer."""
    h, w = img.shape[:2]
    c = 1 if img.ndim == 2 else img.shape[2]
    raw = np.concatenate((np.zeros((h, 1), np.uint8), np.ascontiguousarray(img, np.uint8).reshape(h, w * c)), axis=1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0 if c == 1 else 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b""))


def build_materialx(name: str, files: Dict[str, str]) -> str:
    """MaterialX 1.39 document wiring image nodes into an OpenPBR surface."""
    root = ET.Element("materialx", {"version": "1.39"})

    def image(node: str, typ: str, key: str, cs: Optional[str] = None) -> None:
        e = ET.SubElement(root, "image", {"name": node, "type": typ})
        i = ET.SubElement(e, "input", {"name": "file", "type": "filename", "value": files[key]})
        if cs:
            i.set("colorspace", cs)

    image("albedo_tex", "color3", "Albedo", "srgb_texture")
    image("normal_tex", "vector3", "Normal")
    image("roughness_tex", "float", "Roughness")
    image("metallic_tex", "float", "Metallic")
    image("ao_tex", "float", "AO")
    nm = ET.SubElement(root, "normalmap", {"name": "normal_map", "type": "vector3"})
    ET.SubElement(nm, "input", {"name": "in", "type": "vector3", "nodename": "normal_tex"})
    sh = ET.SubElement(root, "open_pbr_surface", {"name": f"SR_{name}", "type": "surfaceshader"})
    for inp, typ, node in (("base_color", "color3", "albedo_tex"), ("base_metalness", "float", "metallic_tex"),
                           ("specular_roughness", "float", "roughness_tex"), ("geometry_normal", "vector3", "normal_map")):
        ET.SubElement(sh, "input", {"name": inp, "type": typ, "nodename": node})
    mat = ET.SubElement(root, "surfacematerial", {"name": f"MAT_{name}", "type": "material"})
    ET.SubElement(mat, "input", {"name": "surfaceshader", "type": "surfaceshader", "nodename": f"SR_{name}"})
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")


def _bleed_fallback(img: np.ndarray, valid: np.ndarray, iters: int) -> np.ndarray:
    """Dilate valid-texel colours into invalid gutter texels for `iters` rings (exact local operator)."""
    t = torch.from_numpy(np.ascontiguousarray(img, np.float32)).permute(2, 0, 1)[None]
    m = torch.from_numpy(valid.astype(np.float32))[None, None]
    for _ in range(iters):
        den = F.avg_pool2d(m, 3, 1, 1)
        fill = (m == 0) & (den > 0)
        if not bool(fill.any()):
            break
        num = F.avg_pool2d(t * m, 3, 1, 1)
        t = torch.where(fill, num / den.clamp_min(1e-8), t)
        m = torch.where(fill, torch.ones_like(m), m)
    return t[0].permute(1, 2, 0).contiguous().numpy()


@dataclass
class _Tile:
    """Per-tile device state (halo included)."""

    gx: torch.Tensor
    gy: torch.Tensor
    size: int
    z: torch.Tensor
    height: torch.Tensor
    nrm: torch.Tensor
    albedo: torch.Tensor
    metal: torch.Tensor
    rough: torch.Tensor
    direct: torch.Tensor
    lout: torch.Tensor


# ----------------------------------------------------------------------------------------------------------------------
# Synthesizer
# ----------------------------------------------------------------------------------------------------------------------
class SpectralPBR4KSynthesizer:
    """Overlapping-tile 4K spectral PBR synthesizer with NRC-assisted path-traced light baking."""

    def __init__(self, config: Optional[SpectralPBRConfig] = None, **overrides) -> None:
        cfg = replace(config or SpectralPBRConfig(), **overrides) if overrides else (config or SpectralPBRConfig())
        self.device = _pick_device(cfg.device)
        self.mode = _detect_mode(self.device)
        res = cfg.resolution
        if (cfg.tiny_mode or self.mode in ("tiny_local", "kaggle_t4")) and not cfg.allow_oversize:
            res = min(res, 512)
        tile = math.gcd(res, min(cfg.tile_size, res))
        tile = res if tile < min(64, res) else tile
        self.cfg = replace(cfg, resolution=res, tile_size=tile)
        self.res, self.tile = res, tile
        self.radius = (self.cfg.overlap - 2) // 2
        self.halo = self.cfg.overlap
        self.octaves = int(np.clip(math.log2(max(res / 64.0, 1.0)) + 1, 2, 8))
        self.amp_dtype = _negotiate_amp(self.device)
        self.chunk = self.cfg.ray_chunk
        self.backends: Dict[str, str] = {}
        self._tables: Optional[SpectralTables] = None
        self._nrc: Optional[RadianceCache] = None
        self._nrc_loss = 0.0
        self.seed = -1
        self.accel = self._load_accelerator()
        self.backends["device"] = str(self.device)
        self.backends["mode"] = self.mode
        self.backends["nrc_precision"] = str(self.amp_dtype).replace("torch.", "")

    # -- setup ------------------------------------------------------------------------------------------------------
    def _load_accelerator(self):
        """Fetch the native accelerator for uv_seam_bleed (None -> torch fallback)."""
        if self.cfg.force_fallback:
            return None
        try:
            from noosura.geometry.native_accelerator import get_accelerator

            return get_accelerator(self.device, force_fallback=False)
        except Exception:
            return None

    def _amp(self):
        """Autocast context for the cache network."""
        if self.amp_dtype == torch.float32:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _vram_guard(self) -> None:
        """Scale ray chunking down when free VRAM < 8 GB."""
        self.chunk = self.cfg.ray_chunk
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            gate = 8 * 2 ** 30
            if free < gate:
                self.chunk = max(2048, int(self.cfg.ray_chunk * max(free / gate, 0.125)))

    def _guarded(self, fn: Callable):
        """Run fn with OOM back-off by halving the ray chunk."""
        for _ in range(4):
            try:
                return fn()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.chunk = max(1024, self.chunk // 2)
        raise MemoryError("tile processing exhausted VRAM after chunk back-off")

    def _setup(self, seed: int) -> None:
        """Build the spectral palette and lighting constants for a seed."""
        cfg, dev = self.cfg, self.device
        self.seed = int(seed)
        if self._tables is None:
            wl = np.linspace(WAVELENGTH_MIN_NM, WAVELENGTH_MAX_NM, cfg.spectral_bands)
            self._tables = build_spectral_tables(wl, cfg.use_colour)
            self.backends["spectral"] = self._tables.backend
        self.lut = build_spectral_lut(self._tables, self.seed)
        self.lut_rgb = torch.from_numpy(self.lut.rgb).to(dev)
        self.lut_metal = torch.from_numpy(self.lut.metallic).to(dev)[:, None]
        self.lut_rough = torch.from_numpy(self.lut.roughness).to(dev)[:, None]
        self.z_scale = cfg.relief * math.sqrt(4.0 / self.octaves) * self.res
        az, el = math.radians(cfg.sun_azimuth_deg), math.radians(cfg.sun_elevation_deg)
        l = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
        a = -1.0 / (1.0 + l[2])
        b = l[0] * l[1] * a
        self.sun = torch.tensor(l, dtype=torch.float32, device=dev)
        self.sun_t1 = torch.tensor((1.0 + l[0] * l[0] * a, b, -l[0]), dtype=torch.float32, device=dev)
        self.sun_t2 = torch.tensor((b, 1.0 + l[1] * l[1] * a, -l[1]), dtype=torch.float32, device=dev)
        self.sun_col = torch.tensor((1.0, 0.96, 0.88), dtype=torch.float32, device=dev) * cfg.sun_intensity
        self.sky_col = torch.tensor((0.55, 0.72, 1.0), dtype=torch.float32, device=dev) * cfg.sky_intensity

    @staticmethod
    def _lut_sample(table: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Linear LUT lookup of u in [0,1] -> [...,C]."""
        x = u * (LUT_SIZE - 1)
        i0 = x.floor().long().clamp(0, LUT_SIZE - 2)
        f = (x - i0.float())[..., None]
        return table[i0] * (1.0 - f) + table[i0 + 1] * f

    def tile_plan(self) -> List[Tuple[int, int, int]]:
        """Tile origins (y0, x0, size) covering the full texture."""
        return [(y, x, self.tile) for y in range(0, self.res, self.tile) for x in range(0, self.res, self.tile)]

    # -- tile pipeline ----------------------------------------------------------------------------------------------
    def _sun_dirs(self, gxo: torch.Tensor, gyo: torch.Tensor) -> torch.Tensor:
        """Soft-shadow sun cone directions [O,S,3] keyed by global pixel coordinates."""
        u1, u2 = _rand2(gxo, gyo, self.cfg.sun_samples, self.seed + 211)
        r, phi = 0.07 * u1.sqrt(), 2.0 * math.pi * u2
        d = self.sun + (r * torch.cos(phi))[..., None] * self.sun_t1 + (r * torch.sin(phi))[..., None] * self.sun_t2
        return d / d.norm(dim=-1, keepdim=True)

    def _cache_eval(self, nrc: RadianceCache, t_gx: torch.Tensor, t_gy: torch.Tensor, nrm: torch.Tensor) -> torch.Tensor:
        """Evaluate the radiance cache over a full tile -> [3,S,S]."""
        s = t_gx.numel()
        uv = torch.stack((t_gx[None, :].expand(s, s), t_gy[:, None].expand(s, s)), dim=-1).reshape(-1, 2).float() / self.res
        nf = nrm.reshape(3, -1).T
        out = []
        with torch.no_grad(), self._amp():
            for a in range(0, uv.shape[0], 4 * self.chunk):
                out.append(nrc(uv[a:a + 4 * self.chunk], nf[a:a + 4 * self.chunk]).float())
        return torch.cat(out).T.reshape(3, s, s)

    def _prepare(self, x0: int, y0: int, n: int, halo: int, nrc: Optional[RadianceCache]) -> _Tile:
        """Evaluate material fields, normals, sun visibility and outgoing radiance for a tile with halo."""
        cfg, res, dev, seed = self.cfg, self.res, self.device, self.seed
        size = n + 2 * halo
        ar = torch.arange(size, device=dev)
        gx, gy = (x0 - halo + ar) % res, (y0 - halo + ar) % res
        macro = _fbm(gx, gy, 3, 3, res, seed + 1)
        f1, edge, cid = _worley(gx, gy, 10, res, seed + 2)
        detail = _fbm(gx, gy, 16, self.octaves, res, seed + 3)
        wear = 0.5 + 0.5 * _fbm(gx, gy, 24, 3, res, seed + 4)
        groove = _smoothstep(0.0, 0.10, edge)
        height = 0.32 * detail + 0.28 * groove + 0.12 * macro - 0.15 * f1
        z = height * self.z_scale
        zp = F.pad(z[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        dzx, dzy = 0.5 * (zp[1:-1, 2:] - zp[1:-1, :-2]), 0.5 * (zp[2:, 1:-1] - zp[:-2, 1:-1])
        nrm = torch.stack((-dzx, -dzy, torch.ones_like(z)))
        nrm = nrm / nrm.norm(dim=0, keepdim=True)
        u = (0.72 * cid + 0.18 * (0.5 + 0.5 * macro) + 0.10 * (0.5 + 0.5 * detail)).clamp(0.0, 1.0)
        metal = _smoothstep(0.4, 0.6, self._lut_sample(self.lut_metal, u)[..., 0])
        rough = (self._lut_sample(self.lut_rough, u)[..., 0] * (0.75 + 0.5 * (0.5 + 0.5 * detail)) * (1.0 - 0.35 * wear)).clamp(0.04, 1.0)
        albedo = self._lut_sample(self.lut_rgb, u).permute(2, 0, 1) * (1.0 - 0.3 * (1.0 - groove) * (1.0 - metal))[None]
        zf = z.reshape(-1)
        vis = torch.empty(size * size, device=dev)
        allidx = torch.arange(size * size, device=dev)
        for a in range(0, size * size, self.chunk):
            idx = allidx[a:a + self.chunk]
            oy, ox = idx // size, idx % size
            hit, _ = _march(zf, size, ox, oy, zf[idx], self._sun_dirs(gx[ox], gy[oy]), self.radius, cfg.sun_steps)
            vis[a:a + self.chunk] = 1.0 - hit.float().mean(-1)
        ndl = (nrm * self.sun[:, None, None]).sum(0).clamp_min(0.0)
        direct = self.sun_col[:, None, None] * (ndl * vis.reshape(size, size))[None]
        lin_c = self._cache_eval(nrc, gx, gy, nrm) if nrc is not None else torch.zeros_like(direct)
        return _Tile(gx, gy, size, z, height, nrm, albedo, metal, rough, direct, albedo * (direct + lin_c))

    def _trace(self, t: _Tile, oy: torch.Tensor, ox: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cosine-weighted path tracing from origins; returns (visibility[O], incoming radiance[3,O])."""
        s = self.cfg.ao_samples
        zf, nf, lf = t.z.reshape(-1), t.nrm.reshape(3, -1), t.lout.reshape(3, -1)
        ao, lin = [], []
        for a in range(0, oy.numel(), self.chunk):
            cy, cx = oy[a:a + self.chunk], ox[a:a + self.chunk]
            idx = cy * t.size + cx
            u1, u2 = _rand2(t.gx[cx], t.gy[cy], s, self.seed + 101)
            d = _cosine_dirs(u1, u2, nf[:, idx].T)
            hit, hi = _march(zf, t.size, cx, cy, zf[idx], d, self.radius, self.cfg.march_steps)
            sky = self.sky_col[:, None, None] * (0.4 + 0.6 * d[..., 2].clamp(0.0, 1.0))[None]
            lin.append(torch.where(hit[None], lf[:, hi], sky).mean(-1))
            ao.append(1.0 - hit.float().mean(-1))
        return torch.cat(ao), torch.cat(lin, dim=1)

    def _render_tile(self, x0: int, y0: int, n: int, halo: int, nrc: Optional[RadianceCache]) -> Dict[str, np.ndarray]:
        """Render one tile (core crop only) into NumPy arrays."""
        t = self._prepare(x0, y0, n, halo, nrc)
        ar = torch.arange(n * n, device=self.device)
        ao, lin = self._trace(t, halo + ar // n, halo + ar % n)
        c = slice(halo, halo + n)
        alb = t.albedo[:, c, c]
        nrm = t.nrm[:, c, c] * torch.tensor((1.0, -1.0, 1.0), device=self.device)[:, None, None]
        light = alb * (t.direct[:, c, c] + lin.reshape(3, n, n))

        def np_(x: torch.Tensor) -> np.ndarray:
            return x.detach().float().cpu().numpy()

        return {
            "Albedo": np_(_srgb_encode(alb).permute(1, 2, 0)), "Normal": np_((nrm * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0)),
            "Roughness": np_(t.rough[c, c]), "Metallic": np_(t.metal[c, c]),
            "AO": np_(ao.reshape(n, n).clamp(0.0, 1.0) ** self.cfg.ao_power),
            "Lightmap": np_(light.clamp(0.0, 8.0).permute(1, 2, 0)), "Height": np_((t.height[c, c] * 0.5 + 0.5).clamp(0, 1)),
        }

    # -- neural radiance cache --------------------------------------------------------------------------------------
    def _train_cache(self, tiles: List[Tuple[int, int, int]], progress: Optional[Callable]) -> Tuple[RadianceCache, float]:
        """Pass A: path-trace sparse samples on a tile subset and fit the radiance cache."""
        cfg, dev = self.cfg, self.device
        stride = max(1, len(tiles) // max(cfg.nrc_train_tiles, 1))
        sel = tiles[::stride][:max(cfg.nrc_train_tiles, 1)]
        uvs, nrms, tgts = [], [], []
        for k, (y0, x0, n) in enumerate(sel):
            self._vram_guard()

            def job(y0=y0, x0=x0, n=n, k=k):
                t = self._prepare(x0, y0, n, self.halo, None)
                gen = torch.Generator().manual_seed((self.seed * 7919 + k) & 0x7FFFFFFF)
                perm = torch.randperm(n * n, generator=gen)[:min(cfg.nrc_samples_per_tile, n * n)].to(dev)
                oy, ox = self.halo + perm // n, self.halo + perm % n
                _, lin = self._trace(t, oy, ox)
                uv = torch.stack((t.gx[ox], t.gy[oy]), dim=-1).float() / self.res
                return uv, t.nrm.reshape(3, -1)[:, oy * t.size + ox].T.contiguous(), lin.T.contiguous()

            uv, nr, tg = self._guarded(job)
            uvs.append(uv)
            nrms.append(nr)
            tgts.append(tg)
            if progress:
                progress(k + 1, len(sel), "nrc_samples")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed & 0x7FFFFFFF)
            nrc = RadianceCache(cfg.nrc_freqs, cfg.nrc_hidden, cfg.nrc_layers)
        nrc = nrc.to(dev)
        loss = train_radiance_cache(nrc, torch.cat(uvs), torch.cat(nrms), torch.cat(tgts), steps=cfg.nrc_steps, batch=cfg.nrc_batch,
                                    lr=cfg.nrc_lr, seed=self.seed, amp_dtype=self.amp_dtype)
        return nrc, loss

    # -- seam bleed -------------------------------------------------------------------------------------------------
    def _bleed(self, win: np.ndarray, valid: np.ndarray, iters: int) -> np.ndarray:
        """Gutter fill via native uv_seam_bleed when it validates, else the exact torch operator."""
        if self.accel is not None:
            try:
                out = np.asarray(self.accel.uv_seam_bleed(np.ascontiguousarray(win, np.float32), valid, iters), dtype=np.float32)
                if out.shape == win.shape and np.isfinite(out).all() and np.allclose(out[valid], win[valid], atol=1e-5):
                    self.backends["seam_bleed"] = "native_accelerator"
                    return out
            except Exception:
                self.accel = None
        self.backends["seam_bleed"] = "torch_fallback"
        return _bleed_fallback(win, valid, iters)

    def _gutter_pass(self, maps: Dict[str, np.ndarray], mask: np.ndarray) -> None:
        """Tile-wise UV gutter bleeding of every pixel map using wrapped halos."""
        res, tile, g = self.res, self.tile, self.cfg.bleed_pixels
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (res, res):
            mask = mask[np.ix_(np.arange(res) * mask.shape[0] // res, np.arange(res) * mask.shape[1] // res)]
        if g == 0 or not mask.any() or mask.all():
            return
        src = {k: maps[k].copy() for k in PIXEL_MAPS}
        for y0 in range(0, res, tile):
            for x0 in range(0, res, tile):
                iy, ix = np.arange(y0 - g, y0 + tile + g) % res, np.arange(x0 - g, x0 + tile + g) % res
                valid = mask[np.ix_(iy, ix)]
                if valid.all() or not valid.any():
                    continue
                for k in PIXEL_MAPS:
                    win = src[k][np.ix_(iy, ix)]
                    out = self._bleed(win if win.ndim == 3 else win[..., None], valid, g)[g:g + tile, g:g + tile]
                    maps[k][y0:y0 + tile, x0:x0 + tile] = out if maps[k].ndim == 3 else out[..., 0]
        nrm = maps["Normal"] * 2.0 - 1.0
        maps["Normal"][...] = (nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-8)) * 0.5 + 0.5

    # -- public API -------------------------------------------------------------------------------------------------
    def synthesize(self, seed: Optional[int] = None, *, uv_mask: Optional[np.ndarray] = None,
                   progress: Optional[Callable[[int, int, str], None]] = None) -> SpectralPBRResult:
        """Synthesize seamless Albedo/Normal/Roughness/Metallic/AO/Spectral_LUT (+Lightmap/Height) maps."""
        self._setup(self.cfg.seed if seed is None else seed)
        res, tile = self.res, self.tile
        maps = {"Albedo": np.zeros((res, res, 3), np.float32), "Normal": np.zeros((res, res, 3), np.float32),
                "Roughness": np.zeros((res, res), np.float32), "Metallic": np.zeros((res, res), np.float32), "AO": np.zeros((res, res), np.float32)}
        extras = {"Lightmap": np.zeros((res, res, 3), np.float32), "Height": np.zeros((res, res), np.float32)}
        tiles = self.tile_plan()
        self._nrc, self._nrc_loss = (self._train_cache(tiles, progress) if self.cfg.nrc_enabled else (None, 0.0))
        for k, (y0, x0, n) in enumerate(tiles):
            self._vram_guard()
            out = self._guarded(lambda y0=y0, x0=x0, n=n: self._render_tile(x0, y0, n, self.halo, self._nrc))
            for name, arr in out.items():
                (maps if name in maps else extras)[name][y0:y0 + n, x0:x0 + n] = arr
            if progress:
                progress(k + 1, len(tiles), "render")
            if self.device.type == "cuda" and self.chunk < self.cfg.ray_chunk:
                torch.cuda.empty_cache()
        maps["Spectral_LUT"] = self.lut.spectra.copy()
        result = SpectralPBRResult(maps, extras, np.asarray(self._tables.wavelengths, np.float32), self.lut.metallic.copy(),
                                   self.lut.roughness.copy(), res, tile, self.seed, dict(self.backends), None,
                                   {"tiles": float(len(tiles)), "overlap": float(self.halo), "ray_radius": float(self.radius),
                                    "octaves": float(self.octaves), "nrc_loss": float(self._nrc_loss)})
        if self.cfg.verify:
            result.certificate = self.verify(result)
        if uv_mask is not None:
            self._gutter_pass(maps, uv_mask)
        result.backends = dict(self.backends)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    def verify(self, result: SpectralPBRResult) -> SpectralCertificate:
        """Certify finiteness, ranges, unit normals, spectral integrity, seam continuity and tile-halo independence."""
        cfg, res, tile = self.cfg, result.resolution, result.tile_size
        pix = [result.maps[k] for k in PIXEL_MAPS] + list(result.extras.values())
        finite = all(bool(np.isfinite(a).all()) for a in pix) and bool(np.isfinite(result.maps["Spectral_LUT"]).all())
        ranges_ok = all(float(result.maps[k].min()) >= -1e-5 and float(result.maps[k].max()) <= 1.0 + 1e-5 for k in MAP_NAMES)
        nrm = result.maps["Normal"] * 2.0 - 1.0
        unit_err = float(np.abs(np.linalg.norm(nrm, axis=-1) - 1.0).max())
        lut, wl = result.maps["Spectral_LUT"], result.wavelengths
        white = float(np.abs(self._tables.rgb_from_spectrum.sum(axis=1) - 1.0).max())
        spectral_ok = (lut.shape == (LUT_SIZE, len(wl)) and abs(float(wl[0]) - WAVELENGTH_MIN_NM) < 1e-3
                       and abs(float(wl[-1]) - WAVELENGTH_MAX_NM) < 1e-3 and white < 1e-6)
        ratios = []
        for a in (result.maps["Albedo"].mean(-1), result.maps["AO"], result.maps["Roughness"]):
            for ax in (0, 1):
                d = np.abs(a - np.roll(a, -1, axis=ax)).mean(axis=1 - ax)
                ratios.append(float(d[(np.arange(0, res, tile) - 1) % res].mean() / (d.mean() + 1e-12)))
        seam = max(ratios)
        checked = self.seed == result.seed and (self._nrc is not None or not cfg.nrc_enabled)
        terr, lerr = float("nan"), float("nan")
        if checked:
            n = min(64, res)
            x0, y0 = int(np.clip(tile - n // 2, 0, res - n)), int(np.clip(res // 3, 0, res - n))
            out = self._guarded(lambda: self._render_tile(x0, y0, n, self.halo + 8, self._nrc))
            terr = max(float(np.abs(out[k] - result.maps[k][y0:y0 + n, x0:x0 + n]).max()) for k in PIXEL_MAPS)
            ref = result.extras["Lightmap"][y0:y0 + n, x0:x0 + n]
            lerr = float((np.abs(out["Lightmap"] - ref) / (1.0 + np.abs(ref))).max())
        return SpectralCertificate(finite, ranges_ok, unit_err, bool(spectral_ok), white, seam, terr, lerr, checked,
                                   seam <= cfg.seam_ratio_max, (not checked) or (terr <= cfg.tile_error_max and lerr <= cfg.light_error_max))

    def export_materialx(self, result: SpectralPBRResult, directory: str, name: str = "noosura_material") -> Dict[str, str]:
        """Write PNG maps, the spectral LUT (.npz) and an OpenPBR .mtlx document; returns written paths."""
        os.makedirs(directory, exist_ok=True)
        stem = re.sub(r"\W", "_", name) or "material"
        paths, files = {}, {}
        for key in PIXEL_MAPS:
            fn = f"{stem}_{key.lower()}.png"
            _write_png(os.path.join(directory, fn), np.clip(result.maps[key] * 255.0 + 0.5, 0, 255).astype(np.uint8))
            files[key] = fn
            paths[key] = os.path.join(directory, fn)
        lut_path = os.path.join(directory, f"{stem}_spectral_lut.npz")
        np.savez_compressed(lut_path, wavelengths=result.wavelengths, lut=result.maps["Spectral_LUT"], metallic=result.lut_metallic,
                            roughness=result.lut_roughness)
        mtlx = os.path.join(directory, f"{stem}.mtlx")
        with open(mtlx, "w", encoding="utf-8") as fh:
            fh.write(build_materialx(stem, files))
        paths["Spectral_LUT"], paths["materialx"] = lut_path, mtlx
        return paths

    def release(self) -> None:
        """Drop the radiance cache and free cached VRAM."""
        self._nrc = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def synthesize_pbr_4k(resolution: Optional[int] = None, **overrides) -> SpectralPBRResult:
    """One-shot helper: build a synthesizer and return the verified result."""
    if resolution is not None:
        overrides["resolution"] = resolution
    synth = SpectralPBR4KSynthesizer(**overrides)
    try:
        return synth.synthesize()
    finally:
        synth.release()


def spectral_backends() -> Dict[str, str]:
    """Report optional backend availability for colour-science and the native accelerator."""
    try:
        import colour  # noqa: F401

        colour_status = "available"
    except ImportError:
        colour_status = "analytic_fallback"
    try:
        from noosura.geometry.native_accelerator import backend_report

        rep = backend_report()
        accel = "native" if any(getattr(r, "active", False) for r in rep.values()) else "torch_fallback"
    except Exception:
        accel = "torch_fallback"
    return {"colour": colour_status, "seam_bleed": accel, "cuda": "available" if torch.cuda.is_available() else "cpu_only"}


__all__ = [
    "SpectralPBRConfig", "SpectralPBR4KSynthesizer", "SpectralPBRResult", "SpectralCertificate", "SpectralTables", "SpectralLUT",
    "RadianceCache", "train_radiance_cache", "build_spectral_tables", "build_spectral_lut", "spectral_to_linear_rgb",
    "build_materialx", "synthesize_pbr_4k", "spectral_backends", "MAP_NAMES", "LUT_SIZE", "NUM_BANDS",
]
