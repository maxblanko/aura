"""5-tier 3D/4D verified training-sample factory: procedural + real assets, MinHash dedup, Polars+HDF5 shards, optional R2."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import time
import uuid
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from noosura.data_factory.map_elites_engine import (
    BehaviorSpace,
    CounterfactualFailureMiner,
    MAPElitesArchive,
    ParameterSpace,
    QuasiRandomStream,
    VerifierGate,
    VerifierGatedSelfPlayEngine,
    blue_noise_select,
    default_behavior_space,
    describe_asset,
    iso_line_dd,
    structural_difficulty,
)
from noosura.verifiers.asset_verifier import AssetBundle, VerifierConfig, bundle_from_ingested

try:
    from noosura.hardware_manager import FORCE_MODE_ENV, MODE_TINY_LOCAL
except ImportError:
    FORCE_MODE_ENV, MODE_TINY_LOCAL = "NOOSURA_MODE", "tiny_local"

LOG = logging.getLogger("noosura.data_factory.graphics_generator")

GENOME_DIM = 12
GENOME_NAMES = ("tier_hint", "height", "proportion", "girth", "head_style", "segment_count",
                "complexity", "gait_style", "hue", "surface", "variant", "jitter")
SPECTRAL_BANDS = 31
WAVELENGTHS_NM = np.linspace(380.0, 780.0, SPECTRAL_BANDS)
MOTION_BRICKS = ("Idle", "Walk", "Run", "Jump", "Combat")
MAX_FACTORY_JOINTS = 64


class GraphicsFactoryError(RuntimeError):
    """Raised for unrecoverable data-factory failures."""


@dataclass(frozen=True)
class TierSpec:
    tier: int
    name: str
    archetype: str
    joint_range: Tuple[int, int]
    grid_res: int
    texture_res: int
    clips: Tuple[str, ...]


TIER_SPECS: Dict[int, TierSpec] = {
    1: TierSpec(1, "articulated_primitives", "stylized", (6, 16), 40, 256, ("Idle", "Walk")),
    2: TierSpec(2, "humanoid_hill_muscle", "humanoid", (22, 22), 64, 1024, ("Idle", "Walk", "Run")),
    3: TierSpec(3, "stylized_layered_cloth", "stylized", (30, 52), 56, 1024, ("Idle", "Walk", "Jump")),
    4: TierSpec(4, "multi_limb_creature", "monster", (32, 64), 72, 2048, ("Idle", "Walk", "Run", "Combat")),
    5: TierSpec(5, "hard_surface_volumetric", "mech", (20, 64), 80, 4096, MOTION_BRICKS),
}


@dataclass
class FactoryConfig:
    output_dir: str = "data/graphics_shards"
    seed: int = 20260101
    num_workers: int = 0
    shard_size: int = 16
    fps: float = 360.0
    tiny_local: Optional[bool] = None
    texture_res_cap: int = 0
    tier_weights: Optional[Tuple[float, ...]] = None
    minhash_perms: int = 128
    minhash_bands: int = 32
    minhash_threshold: float = 0.85
    minhash_grid: int = 24
    seal_key: str = "noosura-graphics-factory"
    attempt_factor: float = 3.0
    explore_fraction: float = 0.5
    r2_enabled: Optional[bool] = None
    r2_prefix: str = "noosura/graphics"
    r2_delete_local: bool = False
    real_tier: int = 2
    verifier_overrides: Dict[str, Any] = field(default_factory=dict)
    keep_staging: bool = False

    def is_tiny(self) -> bool:
        if self.tiny_local is not None:
            return bool(self.tiny_local)
        mode = os.environ.get(FORCE_MODE_ENV, "")
        return mode == MODE_TINY_LOCAL or (not mode and not torch.cuda.is_available())

    def workers(self) -> int:
        if self.num_workers > 0:
            return self.num_workers
        cpu = os.cpu_count() or 1
        return max(1, min(2 if self.is_tiny() else 4, cpu - 1 if cpu > 1 else 1))

    def texture_res(self, tier: int) -> int:
        res = TIER_SPECS[tier].texture_res
        cap = self.texture_res_cap or (512 if self.is_tiny() else 0)
        return min(res, cap) if cap else res

    def grid_res(self, tier: int) -> int:
        res = TIER_SPECS[tier].grid_res
        return max(28, int(res * 0.6)) if self.is_tiny() else res


# ----------------------------------------------------------------------------- math utilities
def stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


def genome_seed(genome: np.ndarray) -> int:
    return int.from_bytes(hashlib.sha256(np.round(np.asarray(genome, np.float64), 6).astype(np.float32).tobytes()).digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smootherstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rot_axis(axis: str, ang: np.ndarray) -> np.ndarray:
    """Batched rotation matrices [..., 3, 3] about a principal axis."""
    ang = np.asarray(ang, np.float64)
    c, s = np.cos(ang), np.sin(ang)
    R = np.zeros(ang.shape + (3, 3), np.float64)
    if axis == "x":
        R[..., 0, 0] = 1.0
        R[..., 1, 1] = c
        R[..., 1, 2] = -s
        R[..., 2, 1] = s
        R[..., 2, 2] = c
    elif axis == "y":
        R[..., 1, 1] = 1.0
        R[..., 0, 0] = c
        R[..., 0, 2] = s
        R[..., 2, 0] = -s
        R[..., 2, 2] = c
    else:
        R[..., 2, 2] = 1.0
        R[..., 0, 0] = c
        R[..., 0, 1] = -s
        R[..., 1, 0] = s
        R[..., 1, 1] = c
    return R


def quat_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc unit quaternions (w,x,y,z) rotating a[N,3] onto b[N,3]."""
    a, b = unit(a), unit(b)
    d = (a * b).sum(-1)
    q = np.concatenate([(1.0 + d)[:, None], np.cross(a, b)], axis=1)
    anti = d < -1.0 + 1e-9
    if anti.any():
        helper = np.where((np.abs(a[anti][:, 0]) < 0.9)[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        q[anti] = np.concatenate([np.zeros((int(anti.sum()), 1)), unit(np.cross(a[anti], helper))], axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


class GenomeView:
    """Typed accessor over a unit-cube 12-D genome."""

    def __init__(self, genome: Sequence[float]):
        g = np.clip(np.asarray(genome, np.float64).ravel(), 0.0, 1.0)
        self.g = np.concatenate([g, np.full(max(0, GENOME_DIM - g.size), 0.5)])[:GENOME_DIM]

    def u(self, i: int, lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * self.g[i])

    def pick(self, i: int, n: int) -> int:
        return int(min(int(self.g[i] * n), n - 1))


# ----------------------------------------------------------------------------- spectral + PBR textures
_XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
_SPECTRAL_CACHE: Dict[str, np.ndarray] = {}


def _lobe(wl: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    return np.exp(-0.5 * ((wl - mu) / np.where(wl < mu, s1, s2)) ** 2)


def cie_cmf(wl: np.ndarray) -> np.ndarray:
    """Multi-lobe CIE 1931 colour matching functions [3, L] (Wyman et al. 2013)."""
    x = 1.056 * _lobe(wl, 599.8, 37.9, 31.0) + 0.362 * _lobe(wl, 442.0, 16.0, 26.7) - 0.065 * _lobe(wl, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(wl, 568.8, 46.9, 40.5) + 0.286 * _lobe(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(wl, 437.0, 11.8, 36.0) + 0.681 * _lobe(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


def _spectral_system() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _SPECTRAL_CACHE:
        cmf = cie_cmf(WAVELENGTHS_NM)
        M = cmf * (np.array([0.9505, 1.0, 1.089]) / cmf.sum(axis=1))[:, None]
        centers = np.linspace(390.0, 770.0, 12)
        B = np.exp(-0.5 * ((WAVELENGTHS_NM[:, None] - centers[None, :]) / 30.0) ** 2)
        _SPECTRAL_CACHE.update(M=M, B=B, Ap=np.linalg.pinv(M @ B))
    return _SPECTRAL_CACHE["M"], _SPECTRAL_CACHE["B"], _SPECTRAL_CACHE["Ap"]


def rgb_to_spectra(rgb_linear: np.ndarray) -> np.ndarray:
    """Metameric reflectance spectra [N, 31] on 380-780 nm for linear-sRGB colours [N, 3]."""
    M, B, Ap = _spectral_system()
    xyz = np.asarray(rgb_linear, np.float64) @ np.linalg.inv(_XYZ2RGB).T
    c = xyz @ Ap.T
    s = np.clip(c @ B.T, 0.0, 1.0)
    for _ in range(6):
        c = c + (xyz - s @ M.T) @ Ap.T
        s = np.clip(c @ B.T, 0.0, 1.0)
    return s


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _hsv(h: float, s: float, v: float) -> np.ndarray:
    h6 = (h % 1.0) * 6.0
    i, f = int(h6) % 6, h6 - int(h6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return np.array([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i], np.float32)


@dataclass
class TextureStyle:
    hue: float = 0.1
    sat: float = 0.5
    val: float = 0.7
    metal: float = 0.0
    rough: float = 0.6
    pattern: str = "organic"
    freq: int = 6


def _smooth_upsample(lattice: np.ndarray, res: int) -> np.ndarray:
    n = lattice.shape[0]
    x = np.linspace(0.0, n - 1.0001, res, dtype=np.float32)
    i0 = np.floor(x).astype(np.int64)
    w = x - i0
    w = w * w * (3.0 - 2.0 * w)
    rows = lattice[i0] * (1.0 - w)[:, None] + lattice[i0 + 1] * w[:, None]
    return (rows[:, i0] * (1.0 - w)[None, :] + rows[:, i0 + 1] * w[None, :]).astype(np.float32)


def fbm_noise(rng: np.random.Generator, res: int, base: int, octaves: int, persistence: float = 0.5) -> np.ndarray:
    out = np.zeros((res, res), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * (2 ** o) + 2
        if n > res:
            break
        out += amp * _smooth_upsample(rng.random((n, n), dtype=np.float32), res)
        tot += amp
        amp *= persistence
    return out / max(tot, 1e-9)


def build_spectral_lut(style: TextureStyle, size: int = 256) -> np.ndarray:
    """Spectral LUT [size, 31]: reflectance spectra along the style's shadow-base-highlight ramp."""
    t = np.linspace(0.0, 1.0, size, dtype=np.float64)[:, None]
    base = _hsv(style.hue, style.sat, style.val).astype(np.float64)
    accent = _hsv(style.hue + 0.08, min(1.0, style.sat * 0.8), min(1.0, style.val * 1.15)).astype(np.float64)
    dark = base * 0.35
    pal = np.where(t < 0.5, dark + (base - dark) * (t / 0.5), base + (accent - base) * ((t - 0.5) / 0.5))
    return rgb_to_spectra(_srgb_to_linear(np.clip(pal, 0.0, 1.0))).astype(np.float32)


def synthesize_pbr(res: int, rng: np.random.Generator, style: TextureStyle) -> Dict[str, np.ndarray]:
    """Procedural Albedo/Normal/Roughness/Metallic/AO (float32 in [0,1]) + Spectral_LUT [256,31]."""
    low = min(res, 1024)
    h = fbm_noise(rng, low, style.freq, 5)
    if low < res:
        h = _smooth_upsample(h, res)
    groove = None
    if style.pattern == "panels":
        edge = 0.5 - np.abs((np.linspace(0.0, 2.0 * style.freq, res, endpoint=False, dtype=np.float32) % 1.0) - 0.5)
        groove = np.clip(1.0 - np.minimum(edge[:, None], edge[None, :]) / 0.04, 0.0, 1.0).astype(np.float32)
        h = h * 0.65 - 0.35 * groove
    elif style.pattern == "cloth":
        weave = np.sin(np.linspace(0.0, 2.0 * math.pi * style.freq * 8.0, res, dtype=np.float32))
        h = h + 0.04 * (weave[:, None] * weave[None, :])
    h = h + 0.02 * rng.random((res, res), dtype=np.float32)
    hn = ((h - h.min()) / (float(h.max() - h.min()) + 1e-6)).astype(np.float32)
    base = _hsv(style.hue, style.sat, style.val)
    accent = _hsv(style.hue + 0.08, min(1.0, style.sat * 0.8), min(1.0, style.val * 1.15))
    albedo = (base * (1.0 - hn[..., None]) + accent * hn[..., None]) * (0.8 + 0.2 * hn[..., None])
    if groove is not None:
        albedo = albedo * (1.0 - 0.5 * groove[..., None])
    rough = np.clip(style.rough + 0.35 * (hn - 0.5), 0.04, 1.0)
    metal = np.clip((hn - 0.45) * 10.0, 0.0, 1.0) * style.metal
    gy, gx = np.gradient(hn)
    ao = np.clip(1.0 - (res / 32.0) * np.sqrt(gx * gx + gy * gy), 0.2, 1.0)
    if groove is not None:
        ao = ao * (1.0 - 0.5 * groove)
        metal = metal * (1.0 - groove)
    nrm = np.stack([-gx * (res / 64.0), -gy * (res / 64.0), np.ones_like(gx)], axis=-1)
    nrm = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)
    return {
        "Albedo": np.clip(albedo, 0.0, 1.0).astype(np.float32),
        "Normal": (0.5 * nrm + 0.5).astype(np.float32),
        "Roughness": rough.astype(np.float32),
        "Metallic": metal.astype(np.float32),
        "AO": ao.astype(np.float32),
        "Spectral_LUT": build_spectral_lut(style),
    }


def texture_style_from_genome(G: GenomeView, tier: int) -> TextureStyle:
    """Map genome genes 8/9 to a tier-appropriate surface style."""
    pattern = {1: "organic", 2: "organic", 3: "cloth", 4: "organic", 5: "panels"}[tier]
    return TextureStyle(hue=G.u(8, 0.0, 1.0), sat=G.u(9, 0.25, 0.85), val=G.u(9, 0.45, 0.9),
                        metal=0.85 if tier == 5 else (0.15 if tier == 3 else 0.0),
                        rough=G.u(9, 0.35, 0.8), pattern=pattern, freq=int(G.u(9, 4, 10)))


# ----------------------------------------------------------------------------- SDF primitives + scene
@dataclass
class Prim:
    kind: str
    a: np.ndarray
    b: np.ndarray
    r: np.ndarray
    op: str = "add"
    rot: Optional[np.ndarray] = None


def capsule(a: Any, b: Any, ra: float, rb: Optional[float] = None, op: str = "add") -> Prim:
    return Prim("capsule", np.asarray(a, np.float64), np.asarray(b, np.float64), np.array([ra, ra if rb is None else rb], np.float64), op)


def ellipsoid(c: Any, radii: Sequence[float], op: str = "add") -> Prim:
    c = np.asarray(c, np.float64)
    return Prim("ellipsoid", c, c, np.asarray(radii, np.float64), op)


def box(c: Any, half: Sequence[float], rnd: float = 0.0, rot: Optional[np.ndarray] = None, op: str = "add") -> Prim:
    c = np.asarray(c, np.float64)
    return Prim("box", c, c, np.array([half[0], half[1], half[2], rnd], np.float64), op, rot)


def cylinder(a: Any, b: Any, radius: float, rnd: float = 0.0, op: str = "add") -> Prim:
    return Prim("cylinder", np.asarray(a, np.float64), np.asarray(b, np.float64), np.array([radius, rnd], np.float64), op)


def _t(x: Any) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def prim_aabb(q: Prim) -> Tuple[np.ndarray, np.ndarray]:
    if q.kind == "capsule":
        m = float(np.max(q.r))
        return np.minimum(q.a, q.b) - m, np.maximum(q.a, q.b) + m
    if q.kind == "ellipsoid":
        return q.a - q.r[:3], q.a + q.r[:3]
    if q.kind == "box":
        e = float(np.linalg.norm(q.r[:3])) + float(q.r[3])
        return q.a - e, q.a + e
    m = float(q.r[0] + q.r[1])
    return np.minimum(q.a, q.b) - m, np.maximum(q.a, q.b) + m


def prim_sdf(q: Prim, p: torch.Tensor) -> torch.Tensor:
    if q.kind == "capsule":
        a, b = _t(q.a), _t(q.b)
        ba = b - a
        t = (((p - a) @ ba) / (ba @ ba).clamp_min(1e-12)).clamp(0.0, 1.0)
        return torch.linalg.norm(p - (a + t[:, None] * ba), dim=-1) - (float(q.r[0]) + (float(q.r[1]) - float(q.r[0])) * t)
    if q.kind == "ellipsoid":
        r = _t(q.r[:3])
        s = (p - _t(q.a)) / r
        k0 = torch.linalg.norm(s, dim=-1)
        k1 = torch.linalg.norm(s / r, dim=-1).clamp_min(1e-9)
        return k0 * (k0 - 1.0) / k1
    if q.kind == "box":
        loc = p - _t(q.a)
        if q.rot is not None:
            loc = loc @ _t(q.rot)
        d = loc.abs() - _t(q.r[:3])
        return torch.linalg.norm(d.clamp_min(0.0), dim=-1) + d.max(dim=-1).values.clamp_max(0.0) - float(q.r[3])
    a, b = _t(q.a), _t(q.b)
    ax = b - a
    ln = torch.linalg.norm(ax).clamp_min(1e-9)
    u = ax / ln
    w = p - a
    along = w @ u
    dr = torch.linalg.norm(w - along[:, None] * u, dim=-1) - float(q.r[0])
    dz = (along - 0.5 * ln).abs() - 0.5 * ln
    inner = torch.minimum(torch.maximum(dr, dz), torch.zeros_like(dr))
    outer = torch.linalg.norm(torch.stack([dr.clamp_min(0.0), dz.clamp_min(0.0)], dim=-1), dim=-1)
    return inner + outer - float(q.r[1])


def smooth_min(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    if k <= 0.0:
        return torch.minimum(a, b)
    h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def scene_sdf(prims: Sequence[Prim], p: torch.Tensor, k: float) -> torch.Tensor:
    d = torch.full((p.shape[0],), 1e9, dtype=p.dtype)
    for q in prims:
        di = prim_sdf(q, p)
        d = smooth_min(d, di, k) if q.op == "add" else -smooth_min(-d, di, k)
    return d


@dataclass
class SdfGrid:
    field: np.ndarray
    origin: np.ndarray
    spacing: float


def evaluate_scene(body: Sequence[Prim], extra: Sequence[Prim], csg: Sequence[Tuple[Callable[[torch.Tensor], torch.Tensor], np.ndarray, np.ndarray]],
                   res: int, pad_cells: int, smooth_cells: float) -> Tuple[SdfGrid, Optional[np.ndarray]]:
    """Sample body (+csg) and extra SDFs on a shared padded grid; returns (body grid, extra field)."""
    boxes = [prim_aabb(q) for q in list(body) + list(extra)] + [(lo, hi) for _, lo, hi in csg]
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    h = float(np.max(hi - lo)) / float(res)
    origin = lo - pad_cells * h
    dims = [int(d) for d in (np.ceil((hi - lo) / h).astype(np.int64) + 2 * pad_cells + 1)]
    k = smooth_cells * h
    xs = [origin[i] + h * np.arange(dims[i]) for i in range(3)]
    fb = np.empty(tuple(dims), np.float32)
    fe = np.empty(tuple(dims), np.float32) if len(extra) else None
    rows = max(1, 250000 // (dims[1] * dims[2]))
    with torch.no_grad():
        for i0 in range(0, dims[0], rows):
            i1 = min(i0 + rows, dims[0])
            gx, gy, gz = np.meshgrid(xs[0][i0:i1], xs[1], xs[2], indexing="ij")
            p = torch.from_numpy(np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float32))
            db = scene_sdf(body, p, k)
            for fn, _, _ in csg:
                db = torch.minimum(db, fn(p))
            fb[i0:i1] = db.numpy().reshape(i1 - i0, dims[1], dims[2])
            if fe is not None:
                fe[i0:i1] = scene_sdf(extra, p, k).numpy().reshape(i1 - i0, dims[1], dims[2])
    return SdfGrid(fb, origin, h), fe


# ----------------------------------------------------------------------------- marching tetrahedra (watertight, welded)
_CORNER = np.array([[c & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)], dtype=np.int64)
_KUHN = np.array([[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]], dtype=np.int64)


def _build_tet_table() -> Dict[int, List[Tuple[Tuple[int, int], ...]]]:
    table: Dict[int, List[Tuple[Tuple[int, int], ...]]] = {}
    for code in range(1, 15):
        ins = [i for i in range(4) if (code >> i) & 1]
        out = [i for i in range(4) if not (code >> i) & 1]
        if len(ins) == 1:
            table[code] = [((ins[0], out[0]), (ins[0], out[1]), (ins[0], out[2]))]
        elif len(out) == 1:
            table[code] = [((ins[0], out[0]), (ins[1], out[0]), (ins[2], out[0]))]
        else:
            a, b = ins
            c, d = out
            table[code] = [((a, c), (a, d), (b, d)), ((a, c), (b, d), (b, c))]
    return table


_TET_TABLE = _build_tet_table()


def marching_tets(field: np.ndarray, origin: np.ndarray, spacing: float, level: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented triangle mesh of {field < level}; vertices are welded per grid edge."""
    f = np.asarray(field, np.float64) - float(level)
    nx, ny, nz = f.shape
    ins = f < 0.0
    cnt = np.sum([ins[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz] for dx, dy, dz in _CORNER], axis=0)
    ix, iy, iz = np.nonzero((cnt > 0) & (cnt < 8))
    if ix.size == 0:
        raise GraphicsFactoryError("isosurface is empty (field has no zero crossing)")
    gx, gy, gz = ix[:, None] + _CORNER[None, :, 0], iy[:, None] + _CORNER[None, :, 1], iz[:, None] + _CORNER[None, :, 2]
    gid = (gx * ny + gy) * nz + gz
    fv = f[gx, gy, gz]
    pos = np.stack([origin[0] + spacing * gx, origin[1] + spacing * gy, origin[2] + spacing * gz], axis=-1)
    tg, tv, tp = gid[:, _KUHN].reshape(-1, 4), fv[:, _KUHN].reshape(-1, 4), pos[:, _KUHN].reshape(-1, 4, 3)
    code = ((tv < 0.0) * np.array([1, 2, 4, 8])).sum(1)
    nvert = nx * ny * nz
    keys: List[np.ndarray] = []
    pts: List[np.ndarray] = []
    for c, tris in _TET_TABLE.items():
        rows = np.nonzero(code == c)[0]
        if rows.size == 0:
            continue
        ins_i = [i for i in range(4) if (c >> i) & 1]
        out_i = [i for i in range(4) if not (c >> i) & 1]
        tpr = tp[rows]
        ref = tpr[:, out_i].mean(1) - tpr[:, ins_i].mean(1)
        for tri in tris:
            kk, pp = [], []
            for i, j in tri:
                fi, fj = tv[rows, i], tv[rows, j]
                t = np.clip(fi / (fi - fj), 0.02, 0.98)
                pp.append(tpr[:, i] + (tpr[:, j] - tpr[:, i]) * t[:, None])
                gi, gj = tg[rows, i], tg[rows, j]
                kk.append(np.minimum(gi, gj) * nvert + np.maximum(gi, gj))
            flip = (np.cross(pp[1] - pp[0], pp[2] - pp[0]) * ref).sum(1) < 0.0
            keys.append(np.stack([kk[0], np.where(flip, kk[2], kk[1]), np.where(flip, kk[1], kk[2])], 1))
            pts.append(np.stack([pp[0], np.where(flip[:, None], pp[2], pp[1]), np.where(flip[:, None], pp[1], pp[2])], 1))
    flat = np.concatenate(keys).reshape(-1)
    _, first, inv = np.unique(flat, return_index=True, return_inverse=True)
    return np.concatenate(pts).reshape(-1, 3)[first], inv.reshape(-1, 3).astype(np.int64)


def tet_mesh_from_field(field: np.ndarray, origin: np.ndarray, spacing: float, margin: float) -> Tuple[np.ndarray, np.ndarray]:
    """Conforming interior Kuhn tetrahedralisation of cubes lying fully below -margin."""
    nx, ny, nz = field.shape
    ins = np.asarray(field) < -margin
    cnt = np.sum([ins[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz] for dx, dy, dz in _CORNER], axis=0)
    ix, iy, iz = np.nonzero(cnt == 8)
    if ix.size == 0:
        return np.zeros((0, 3), np.float64), np.zeros((0, 4), np.int64)
    gid = ((ix[:, None] + _CORNER[None, :, 0]) * ny + (iy[:, None] + _CORNER[None, :, 1])) * nz + (iz[:, None] + _CORNER[None, :, 2])
    used, inv = np.unique(gid[:, _KUHN].reshape(-1), return_inverse=True)
    tets = inv.reshape(-1, 4).astype(np.int64)
    nodes = origin[None, :] + spacing * np.stack(np.unravel_index(used, (nx, ny, nz)), axis=1)
    vol = np.einsum("ti,ti->t", np.cross(nodes[tets[:, 1]] - nodes[tets[:, 0]], nodes[tets[:, 2]] - nodes[tets[:, 0]]), nodes[tets[:, 3]] - nodes[tets[:, 0]])
    neg = vol < 0.0
    tets[neg] = tets[neg][:, [0, 1, 3, 2]]
    return nodes, tets


def mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    tri = vertices[faces]
    return float(np.einsum("fi,fi->f", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def atlas_uv_corners(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per-corner UVs [3F,2] from a 6-chart (3x2) dominant-axis atlas strictly inside (0,1)."""
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fi = np.arange(len(faces))
    ax = np.argmax(np.abs(n), axis=1)
    neg = n[fi, ax] < 0.0
    chart = ax * 2 + neg.astype(np.int64)
    lo = vertices.min(0)
    span = max(float((vertices.max(0) - lo).max()), 1e-9)
    u_ax, v_ax = (ax + 1) % 3, (ax + 2) % 3
    corner = np.arange(3)[None, :]
    cu = (tri[fi[:, None], corner, u_ax[:, None]] - lo[u_ax][:, None]) / span
    cv = (tri[fi[:, None], corner, v_ax[:, None]] - lo[v_ax][:, None]) / span
    cu = np.where(neg[:, None], 1.0 - cu, cu)
    pad, cw, ch = 0.01, 1.0 / 3.0, 0.5
    col, row = chart % 3, chart // 3
    U = col[:, None] * cw + pad + cu * (cw - 2 * pad)
    V = row[:, None] * ch + pad + cv * (ch - 2 * pad)
    return np.stack([U, V], axis=-1).reshape(-1, 2).astype(np.float32)


# ----------------------------------------------------------------------------- skinning, rest orientation, Hill muscles
def segment_distance(points: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """Distances [V,J] from points to bone segments."""
    ab = tails - heads
    ab2 = np.maximum((ab * ab).sum(1), 1e-12)
    out = np.empty((points.shape[0], heads.shape[0]), np.float64)
    for s in range(0, points.shape[0], 4096):
        ap = points[s:s + 4096, None, :] - heads[None]
        t = np.clip((ap * ab[None]).sum(-1) / ab2[None], 0.0, 1.0)
        out[s:s + 4096] = np.linalg.norm(ap - t[..., None] * ab[None], axis=-1)
    return out


def compute_skinning(vertices: np.ndarray, heads: np.ndarray, tails: np.ndarray, radii: np.ndarray,
                     sharpness: float = 0.8, rigid: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Top-4 bone skinning (indices [V,4] int64, weights [V,4] f32, rows sum to 1)."""
    if heads.shape[0] < 4:
        raise GraphicsFactoryError("skinning needs at least 4 bones")
    D = segment_distance(vertices, heads, tails)
    part = np.argpartition(D, 3, axis=1)[:, :4]
    d4 = np.take_along_axis(D, part, 1)
    order = np.argsort(d4, axis=1)
    idx, d4 = np.take_along_axis(part, order, 1), np.take_along_axis(d4, order, 1)
    tau = max(sharpness * float(np.median(radii)), 1e-4)
    w = np.exp(-(((d4 - d4[:, :1]) / tau) ** 2))
    if rigid:
        w = np.zeros_like(w)
        w[:, 0] = 1.0
    w = w / w.sum(1, keepdims=True)
    return idx.astype(np.int64), w.astype(np.float32)


def bone_rest_quaternions(heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """Unit quaternions (wxyz) rotating the +Y bone axis onto each rest bone direction."""
    return quat_between(np.tile(np.array([0.0, 1.0, 0.0]), (heads.shape[0], 1)), tails - heads)


def build_hill_muscles(heads: np.ndarray, tails: np.ndarray, radii: np.ndarray, parents: Sequence[int],
                       rng: np.random.Generator, max_pairs: int = 24) -> Optional[Dict[str, np.ndarray]]:
    """Hill-type flexor/extensor pairs spanning parent->child bones; params = f_max,l_opt,l_slack,pennation,activation,radius."""
    cand = [j for j in range(len(parents)) if parents[j] >= 0 and np.linalg.norm(tails[j] - heads[j]) > 0.04 and np.linalg.norm(tails[parents[j]] - heads[parents[j]]) > 0.04]
    cand = sorted(cand, key=lambda j: -float(radii[j]))[:max_pairs]
    org, ins, par, bone = [], [], [], []
    for j in cand:
        p = parents[j]
        dp = unit(tails[p] - heads[p])
        side = np.array([0.0, 0.0, 1.0]) - dp * dp[2]
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
        rad = 0.55 * float(min(radii[p], radii[j]))
        for sgn in (1.0, -1.0):
            o = heads[p] + 0.35 * (tails[p] - heads[p]) + sgn * rad * side
            i = heads[j] + 0.45 * (tails[j] - heads[j]) + sgn * rad * side
            l0 = float(np.linalg.norm(i - o))
            if l0 < 0.02:
                continue
            alpha = float(rng.uniform(0.05, 0.3))
            l_slack = 0.25 * l0
            org.append(o)
            ins.append(i)
            bone.append(j)
            par.append([2.5e5 * math.pi * rad * rad, (l0 - l_slack) / math.cos(alpha), l_slack, alpha, 0.05, rad])
    if not org:
        return None
    return {"origins": np.asarray(org, np.float64), "insertions": np.asarray(ins, np.float64),
            "params": np.asarray(par, np.float32), "bone": np.asarray(bone, np.int64)}


# ----------------------------------------------------------------------------- rig specification
@dataclass
class RigSpec:
    names: List[str]
    parents: List[int]
    pos: np.ndarray
    radius: np.ndarray
    roles: List[str]
    role_k: List[int]
    body: List[Prim]
    extra: List[Prim]
    csg: List[Any]
    legs: List[Dict[str, Any]]
    chains: List[Dict[str, Any]]
    height: float
    shell_cells: Tuple[float, ...]
    rigid: bool
    smooth_cells: float
    archetype: str
    flags: Dict[str, Any]
    heads: np.ndarray
    tails: np.ndarray
    masses: np.ndarray


class RigBuilder:
    """Incremental skeleton + SDF-primitive builder; joint 0 is the root, parents precede children."""

    def __init__(self, height: float):
        self.height = float(height)
        self.names: List[str] = []
        self.parents: List[int] = []
        self.pos: List[np.ndarray] = []
        self.radius: List[float] = []
        self.roles: List[str] = []
        self.role_k: List[int] = []
        self.body: List[Prim] = []
        self.extra: List[Prim] = []
        self.csg: List[Any] = []
        self.legs: List[Dict[str, Any]] = []
        self.chains: List[Dict[str, Any]] = []
        self.shell_cells: Tuple[float, ...] = ()
        self.rigid = False
        self.smooth_cells = 0.6
        self.flags: Dict[str, Any] = {}

    def joint(self, name: str, parent: int, pos: Any, radius: float, role: str = "free", k: int = 0) -> int:
        self.names.append(name)
        self.parents.append(parent)
        self.pos.append(np.asarray(pos, np.float64))
        self.radius.append(float(radius))
        self.roles.append(role)
        self.role_k.append(int(k))
        return len(self.names) - 1

    def limb(self, a: int, b: int, ra: float, rb: Optional[float] = None, extra: bool = False) -> None:
        (self.extra if extra else self.body).append(capsule(self.pos[a], self.pos[b], ra, rb))

    def leg(self, hip: int, knee: int, foot: int, toe: int, group: int, knee_sign: float) -> None:
        self.legs.append({"hip": hip, "knee": knee, "foot": foot, "toe": toe, "group": group % 2, "knee_sign": float(knee_sign),
                          "l1": float(np.linalg.norm(self.pos[knee] - self.pos[hip])), "l2": float(np.linalg.norm(self.pos[foot] - self.pos[knee])),
                          "fy": float(self.pos[foot][1])})

    def chain(self, ids: List[int], stiffness: float, drag: float) -> None:
        self.chains.append({"ids": list(ids), "stiffness": stiffness, "drag": drag})

    def finalize(self, archetype: str) -> RigSpec:
        J = len(self.names)
        if J > MAX_FACTORY_JOINTS:
            raise GraphicsFactoryError(f"rig has {J} joints (> {MAX_FACTORY_JOINTS})")
        pos = np.asarray(self.pos, np.float64)
        kids: List[List[int]] = [[] for _ in range(J)]
        for j, p in enumerate(self.parents):
            if p >= 0:
                kids[p].append(j)
        tails = np.zeros_like(pos)
        for j in range(J):
            if kids[j]:
                tails[j] = pos[kids[j][0]]
            else:
                dv = pos[j] - pos[self.parents[j]] if self.parents[j] >= 0 else np.array([0.0, 1.0, 0.0])
                tails[j] = pos[j] + unit(dv) * max(0.5 * float(np.linalg.norm(dv)), 2.0 * self.radius[j], 0.03)
        r = np.asarray(self.radius, np.float64)
        seg = np.linalg.norm(tails - pos, axis=1)
        masses = np.maximum(900.0 * (math.pi * r * r * seg + 4.0 / 3.0 * math.pi * r ** 3), 0.05)
        return RigSpec(list(self.names), list(self.parents), pos, r, list(self.roles), list(self.role_k), self.body, self.extra, self.csg,
                       self.legs, self.chains, self.height, self.shell_cells, self.rigid, self.smooth_cells, archetype, dict(self.flags),
                       pos.copy(), tails, masses)


# ----------------------------------------------------------------------------- secondary dynamics: SpringChain + Navier-Stokes wind
class SpringChain:
    """Position-based Verlet chain with angular rest springs, quadratic drag and exact bone-length projection."""

    def __init__(self, stiffness: float = 0.003, damping: float = 0.004, drag: float = 0.8, gravity: float = -9.81):
        self.stiffness, self.damping, self.drag, self.gravity = stiffness, damping, drag, gravity

    def simulate(self, anchor: np.ndarray, dirs: np.ndarray, lengths: np.ndarray, fps: float,
                 wind: Optional[Callable[[int, np.ndarray], np.ndarray]] = None) -> np.ndarray:
        T, L = anchor.shape[0], lengths.shape[0]
        dt = 1.0 / fps
        x = np.zeros((L + 1, 3))
        x[0] = anchor[0]
        for k in range(L):
            x[k + 1] = x[k] + dirs[k] * lengths[k]
        xp = x.copy()
        out = np.empty((T, L + 1, 3))
        g = np.array([0.0, self.gravity, 0.0])
        for f in range(T):
            v = (x - xp) * (1.0 - self.damping)
            acc = np.tile(g, (L + 1, 1))
            if wind is not None:
                vrel = wind(f, x[1:]) - (x[1:] - xp[1:]) / dt
                acc[1:] += self.drag * np.linalg.norm(vrel, axis=1, keepdims=True) * vrel
            xp = x.copy()
            x = x + v + acc * dt * dt
            x[0] = anchor[f]
            for k in range(1, L + 1):
                xk = x[k] + self.stiffness * (x[k - 1] + dirs[k - 1] * lengths[k - 1] - x[k])
                dv = xk - x[k - 1]
                x[k] = x[k - 1] + dv * (lengths[k - 1] / max(float(np.linalg.norm(dv)), 1e-12))
            out[f] = x
        return out


class AeroWind:
    """Stable-fluids Navier-Stokes (semi-Lagrangian advection, spectral viscosity + pressure projection) in the root frame."""

    def __init__(self, n: int = 16, extent: float = 2.4, viscosity: float = 2e-3, fluid_dt: float = 1.0 / 60.0):
        self.n, self.E, self.nu, self.dt = n, extent, viscosity, fluid_dt
        self.stride = 1
        self.fields: List[torch.Tensor] = []
        lin = torch.linspace(-1.0, 1.0, n)
        gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")
        self.grid = torch.stack([gx, gy, gz], dim=-1)[None]
        self.cells = self.grid[0].reshape(-1, 3) * extent
        kk = torch.fft.fftfreq(n, d=2.0 * extent / n) * 2.0 * math.pi
        kz, ky, kx = torch.meshgrid(kk, kk, kk, indexing="ij")
        self.k = torch.stack([kx, ky, kz])
        self.k2 = (self.k ** 2).sum(0)
        self.k2[0, 0, 0] = 1.0

    def run(self, body: np.ndarray, body_radius: np.ndarray, root: np.ndarray, fps: float) -> None:
        """Advance the wake field over the animation; body [T,B,3], root [T,3]."""
        T, n = root.shape[0], self.n
        self.stride = max(1, int(round(fps * self.dt)))
        vel_body, vel_root = np.gradient(body, axis=0) * fps, np.gradient(root, axis=0) * fps
        rad2 = float(np.mean(body_radius) * 1.6) ** 2
        u = torch.zeros(1, 3, n, n, n)
        self.fields = []
        with torch.no_grad():
            for f in range(0, T, self.stride):
                rel = torch.from_numpy((body[f] - root[f]).astype(np.float32))
                bv = torch.from_numpy(vel_body[f].astype(np.float32))
                vr = torch.from_numpy(vel_root[f].astype(np.float32)).view(1, 3, 1, 1, 1)
                back = self.grid - ((u - vr) * (self.dt / self.E))[0].permute(1, 2, 3, 0)[None]
                u = torch.nn.functional.grid_sample(u, back, mode="bilinear", padding_mode="border", align_corners=True)
                dmin, arg = ((self.cells[None, :, :] - rel[:, None, :]) ** 2).sum(-1).min(0)
                chi = torch.exp(-dmin / rad2).view(1, 1, n, n, n)
                u = u + chi * (bv[arg].T.reshape(1, 3, n, n, n) - u)
                uh = torch.fft.fftn(u[0], dim=(1, 2, 3)) / (1.0 + self.nu * self.dt * self.k2)
                uh = uh - self.k * (self.k * uh).sum(0) / self.k2
                u = torch.fft.ifftn(uh, dim=(1, 2, 3)).real[None].contiguous()
                self.fields.append(u.clone())

    def sample(self, frame: int, pts_rel: np.ndarray) -> np.ndarray:
        u = self.fields[min(frame // self.stride, len(self.fields) - 1)]
        g = torch.from_numpy((pts_rel / self.E).astype(np.float32)).clamp(-1.0, 1.0).view(1, -1, 1, 1, 3)
        out = torch.nn.functional.grid_sample(u, g, mode="bilinear", padding_mode="border", align_corners=True)
        return out[0, :, :, 0, 0].T.numpy().astype(np.float64)


# ----------------------------------------------------------------------------- gait / motion-brick synthesis
CLIP_GAIT = {
    "Walk": {"steps": 6, "tstep": 0.30, "swing": 0.8, "stride": 0.8, "clear": 0.10, "hold": 0.2},
    "Run": {"steps": 6, "tstep": 0.20, "swing": 1.25, "stride": 1.4, "clear": 0.16, "hold": 0.15},
}
_NOLEG_CLIPS = {"Idle": (1.0, 0.0, 0.0), "Walk": (1.5, 0.6, 0.0), "Run": (1.2, 1.2, 0.0), "Jump": (1.0, 0.3, 0.1), "Combat": (1.5, 0.0, 0.0)}


def _two_bone_ik(hip: np.ndarray, target: np.ndarray, l1: float, l2: float, pole: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic two-bone IK; returns (knee, foot) with exact bone lengths (foot pulled in when out of reach)."""
    v = target - hip
    dist = np.linalg.norm(v, axis=1)
    dc = np.clip(dist, abs(l1 - l2) + 1e-4 * (l1 + l2), 0.9995 * (l1 + l2))
    vh = v / np.maximum(dist, 1e-12)[:, None]
    foot = hip + vh * dc[:, None]
    a = (l1 * l1 - l2 * l2 + dc * dc) / (2.0 * dc)
    h = np.sqrt(np.maximum(l1 * l1 - a * a, 0.0))
    pn = pole[None, :] - (pole[None, :] * vh).sum(1, keepdims=True) * vh
    bad = np.linalg.norm(pn, axis=1) < 1e-6
    if bad.any():
        pn[bad] = np.cross(vh[bad], np.array([1.0, 0.0, 0.0]))
    return hip + vh * a[:, None] + unit(pn) * h[:, None], foot


def _group_progress(t: np.ndarray, events: List[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, lift, swing, cur = np.zeros_like(t), np.zeros_like(t), np.zeros(t.shape, bool), 0.0
    for a, b, tgt in events:
        s = np.clip((t - a) / (b - a), 0.0, 1.0)
        x = np.where(t >= a, cur + (tgt - cur) * smootherstep(s), x)
        inside = (t >= a) & (t < b)
        lift = np.where(inside, np.sin(np.pi * s) ** 4, lift)
        swing |= inside
        cur = tgt
    return x, lift, swing


def _bump_runs(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape)
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        out[s:e] = np.sin(np.pi * (np.arange(e - s) + 0.5) / (e - s)) ** 2
    return out


def _role_rot(role: str, k: int, clip: str, t: np.ndarray, phi: np.ndarray, env: np.ndarray, dur: float) -> Optional[np.ndarray]:
    s = 1.0 if role.endswith("_l") else -1.0
    gait = np.sin(np.pi * phi)
    u = np.clip(t / dur, 0.0, 1.0)
    if role.startswith("arm"):
        if clip in ("Walk", "Run"):
            return rot_axis("x", s * (0.5 if clip == "Walk" else 0.9) * gait)
        if clip == "Jump":
            return rot_axis("x", -1.2 * np.sin(np.pi * u) ** 2)
        if clip == "Combat":
            return rot_axis("x", (-0.9 * env) if s > 0 else (-1.4 * env * np.maximum(0.0, np.sin(4.0 * np.pi * u))))
        return rot_axis("z", s * 0.05 * np.sin(2.0 * np.pi * 0.6 * t) * env)
    if role.startswith("fore"):
        if clip in ("Walk", "Run"):
            return rot_axis("x", -0.5 * np.abs(gait))
        if clip == "Jump":
            return rot_axis("x", -0.8 * np.sin(np.pi * u) ** 2)
        return rot_axis("x", -1.0 * env) if clip == "Combat" else None
    if role == "spine":
        if clip in ("Walk", "Run"):
            return rot_axis("y", 0.06 * (1.0 + 0.2 * k) * gait)
        if clip == "Combat":
            return rot_axis("y", 0.35 / (1.0 + k) * np.sin(2.0 * np.pi * u) * env)
        return rot_axis("x", 0.015 * np.sin(2.0 * np.pi * 0.3 * t + 0.4 * k) * env)
    if role in ("neck", "head"):
        return rot_axis("y", -0.04 * gait) if clip in ("Walk", "Run") else rot_axis("x", 0.02 * np.sin(2.0 * np.pi * 0.4 * t) * env)
    if role == "tail":
        return rot_axis("y", 0.28 * np.sin(2.0 * np.pi * 1.2 * t - 0.6 * k) * env)
    if role.startswith("wing"):
        return rot_axis("z", s * (0.3 if clip == "Idle" else 0.7) * np.sin(2.0 * np.pi * 1.5 * t - 0.25 * k) * env)
    return None


def synthesize_clip(spec: RigSpec, clip: str, state: Dict[str, Any], fps: float, pace: float) -> Dict[str, Any]:
    """One motion brick: feet pinned exactly during stance (zero slide), analytic IK legs, FK role drivers."""
    J, legs = len(spec.names), spec.legs
    K = len(legs)
    lens = [l["l1"] + l["l2"] for l in legs]
    L_ref = float(np.mean(lens)) if K else 0.5 * spec.height
    L_min = min(lens) if K else L_ref
    root_rest = spec.pos[0]
    y_stand = float(root_rest[1] - 0.1 * L_ref) if K else float(root_rest[1])
    psi = float(state["psi"])
    d = np.array([math.sin(psi), 0.0, math.cos(psi)])
    Ry = rot_axis("y", np.asarray(psi))
    org = np.array([state["origin"][0], 0.0, state["origin"][1]])
    prog, lift, swing = [None, None], [None, None], [None, None]
    S, jump = 0.0, {}
    if K and clip in CLIP_GAIT:
        gp = CLIP_GAIT[clip]
        tstep, hold, steps = gp["tstep"] / pace, gp["hold"], gp["steps"]
        sw, S = gp["swing"] * tstep, gp["stride"] * L_min
        ev: List[List[Tuple[float, float, float]]] = [[], []]
        cur = [0.0, 0.0]
        for m in range(1, steps + 1):
            g, a = (m - 1) % 2, hold + (m - 1) * tstep
            tgt = cur[1 - g] + (0.5 * S if m < steps else 0.0)
            ev[g].append((a, a + sw, tgt))
            cur[g] = tgt
        dur = hold + (steps - 1) * tstep + sw + hold
    elif K and clip == "Jump":
        t_air = 0.28 + 0.1 * (pace - 0.8)
        t1, t2 = 0.15, 0.40
        jump = {"t1": t1, "t2": t2, "t3": t2 + 0.1, "t4": t2 + 0.1 + t_air, "air": t_air, "H": 9.81 * t_air * t_air / 8.0, "c": 0.15 * L_ref, "J": 0.5 * L_ref}
        dur = jump["t4"] + 0.25 + 0.15
    elif K:
        dur = 1.0 if clip == "Idle" else 1.5
    else:
        dur = _NOLEG_CLIPS[clip][0]
    n = max(2, int(round(dur * fps)))
    t = np.arange(n) / fps
    u_t = np.clip(t / dur, 0.0, 1.0)
    env = np.sin(np.pi * u_t) ** 2
    dy = np.zeros(n)
    yaw = np.full(n, psi)
    if K:
        zeros = np.zeros(n)
        if clip in CLIP_GAIT:
            for g in (0, 1):
                x, lf, sg = _group_progress(t, ev[g])
                prog[g], lift[g], swing[g] = x, lf * gp["clear"] * L_ref, sg
        elif clip == "Jump":
            s = np.clip((t - jump["t3"]) / jump["air"], 0.0, 1.0)
            fl = (t >= jump["t3"]) & (t < jump["t4"])
            for g in (0, 1):
                prog[g], lift[g], swing[g] = jump["J"] * smootherstep(s), np.where(fl, 0.9 * jump["H"] * np.sin(np.pi * s) ** 4, 0.0), fl
            dy = np.select([t < jump["t1"], t < jump["t2"], t < jump["t3"], t < jump["t4"], t < jump["t4"] + 0.25],
                           [zeros, -jump["c"] * smoothstep((t - jump["t1"]) / 0.25), -jump["c"] * (1.0 - smoothstep((t - jump["t2"]) / 0.1)),
                            jump["H"] * 4.0 * s * (1.0 - s), -0.6 * jump["c"] * np.sin(np.pi * (t - jump["t4"]) / 0.25) ** 2], 0.0)
        else:
            for g in (0, 1):
                prog[g], lift[g], swing[g] = zeros, zeros, np.zeros(n, bool)
            if clip == "Combat":
                dy = -0.04 * L_ref * env
                yaw = psi + 0.25 * np.sin(2.0 * np.pi * u_t) * env
            else:
                dy = 0.005 * L_ref * np.sin(2.0 * np.pi * 0.5 * t) * env
        X = np.mean([prog[l["group"]] for l in legs], axis=0)
        if clip in CLIP_GAIT:
            phi = X / (0.5 * S)
            dy = -0.02 * L_ref * np.sin(np.pi * phi) ** 2 + (0.03 * L_ref * _bump_runs(swing[0] & swing[1]) if clip == "Run" else 0.0)
        else:
            phi = np.zeros(n)
    else:
        dist, hop = _NOLEG_CLIPS[clip][1] * spec.height, _NOLEG_CLIPS[clip][2] * spec.height
        X = dist * smootherstep(u_t)
        dy = hop * 4.0 * u_t * (1.0 - u_t)
        phi = 3.0 * u_t if clip in ("Walk", "Run") else np.zeros(n)
    root_pos = np.stack([org[0] + X * d[0], y_stand + dy, org[2] + X * d[2]], axis=1)
    Rroot = rot_axis("y", yaw)
    Rfoot = np.broadcast_to(Ry, (n, 3, 3))
    foot_t: Dict[int, np.ndarray] = {}
    for l in legs:
        off = spec.pos[l["foot"]] - root_rest
        base = org + Ry @ np.array([off[0], 0.0, off[2]])
        ft = base[None, :] + prog[l["group"]][:, None] * d[None, :]
        ft[:, 1] = l["fy"] + lift[l["group"]]
        foot_t[l["foot"]] = ft
    rots: Dict[int, np.ndarray] = {}
    for j in range(1, J):
        r = _role_rot(spec.roles[j], spec.role_k[j], clip, t, phi, env, dur)
        if r is not None:
            rots[j] = r
    by_knee = {l["knee"]: l for l in legs}
    by_foot = {l["foot"]: l for l in legs}
    dyn = {j for ch in spec.chains for j in ch["ids"][1:]}
    P, Rw = np.zeros((n, J, 3)), np.zeros((n, J, 3, 3))
    P[:, 0], Rw[:, 0] = root_pos, Rroot
    foot_fix: Dict[int, np.ndarray] = {}
    for j in range(1, J):
        if j in dyn:
            continue
        p = spec.parents[j]
        if j in by_knee:
            l = by_knee[j]
            P[:, j], foot_fix[l["foot"]] = _two_bone_ik(P[:, l["hip"]], foot_t[l["foot"]], l["l1"], l["l2"], d * l["knee_sign"])
            Rw[:, j] = Rfoot
        elif j in by_foot:
            P[:, j], Rw[:, j] = foot_fix[j], Rfoot
        else:
            P[:, j] = P[:, p] + np.einsum("tij,j->ti", Rw[:, p], spec.pos[j] - spec.pos[p])
            Rw[:, j] = Rw[:, p] @ rots[j] if j in rots else Rw[:, p]
    contact = np.stack([~swing[l["group"]] for l in legs], axis=1) if K else np.zeros((n, 0), bool)
    return {"P": P, "contact": contact, "origin": np.array([org[0] + X[-1] * d[0], org[2] + X[-1] * d[2]])}


def synthesize_motion(spec: RigSpec, clips: Sequence[str], fps: float, rng: np.random.Generator, pace: float, aero: bool) -> Dict[str, Any]:
    """Concatenate motion bricks, then run SpringChain (+ Navier-Stokes wind) secondary dynamics on the whole sequence."""
    state: Dict[str, Any] = {"origin": np.zeros(2), "psi": float(rng.uniform(-math.pi, math.pi))}
    Ps, Cs, bricks, cursor = [], [], {}, 0
    for clip in clips:
        out = synthesize_clip(spec, clip, state, fps, pace)
        n = out["P"].shape[0]
        bricks[clip] = {"start": cursor, "end": cursor + n}
        cursor += n
        Ps.append(out["P"])
        Cs.append(out["contact"])
        state["origin"] = out["origin"]
    P = np.concatenate(Ps)
    root = P[:, 0].copy()
    J = len(spec.names)
    dyn = {j for ch in spec.chains for j in ch["ids"][1:]}
    wind_fn = None
    if spec.chains and aero:
        body_ids = [j for j in range(J) if j not in dyn]
        wind = AeroWind()
        wind.run(P[:, body_ids], spec.radius[body_ids], root, fps)
        wind_fn = lambda f, pts: wind.sample(f, pts - root[f])
    for ch in spec.chains:
        ids = ch["ids"]
        rest = spec.pos[ids[1:]] - spec.pos[ids[:-1]]
        lens = np.linalg.norm(rest, axis=1)
        sim = SpringChain(stiffness=ch["stiffness"], drag=ch["drag"]).simulate(P[:, ids[0]], rest / lens[:, None], lens, fps, wind_fn)
        P[:, ids[1:]] = sim[:, 1:]
    feet = [l["foot"] for l in spec.legs]
    return {"P": P, "contact": np.concatenate(Cs) if feet else None, "bricks": bricks, "feet": feet}


def passive_traces(P: np.ndarray, masses: np.ndarray, parents: Sequence[int], rest_pos: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact modal solution of the damped bone-spring rig: monotone energy, conserved momentum, Lyapunov V=E/E0."""
    T, J = P.shape[0], P.shape[1]
    m = np.maximum(masses, 1e-3)
    K = np.zeros((J, J))
    for j, p in enumerate(parents):
        if p >= 0:
            w = 400.0 * min(m[j], m[p])
            K[j, j] += w
            K[p, p] += w
            K[j, p] -= w
            K[p, j] -= w
    mi = 1.0 / np.sqrt(m)
    lam, U = np.linalg.eigh(mi[:, None] * K * mi[None, :])
    lam = np.where(lam < 1e-9 * max(float(lam.max()), 1.0), 0.0, lam)
    om = np.sqrt(lam)
    beta = 0.8 / max(float(om.max()), 1e-9)
    a = 0.5 * beta * om * om
    wd = np.where(om > 0, om * np.sqrt(np.maximum(1.0 - (0.5 * beta * om) ** 2, 1e-12)), 1.0)
    sm = np.sqrt(m)[:, None]
    z0, zd0 = U.T @ (sm * (P[0] - rest_pos)), U.T @ (sm * (P[1] - P[0]) * fps)
    t = (np.arange(T) / fps)[:, None]
    env = np.exp(-a[None, :] * t)
    c, s = np.cos(wd[None, :] * t)[..., None], np.sin(wd[None, :] * t)[..., None]
    B = (zd0 + a[:, None] * z0) / wd[:, None]
    z = env[..., None] * (z0[None] * c + B[None] * s)
    zd = env[..., None] * ((-a[None, :, None] * z0[None] + wd[None, :, None] * B[None]) * c + (-a[None, :, None] * B[None] - wd[None, :, None] * z0[None]) * s)
    zero = om == 0.0
    z[:, zero] = z0[zero][None] + t[:, :, None] * zd0[zero][None]
    zd[:, zero] = zd0[zero][None]
    energy = np.minimum.accumulate(0.5 * (zd ** 2).sum((1, 2)) + 0.5 * (lam[None, :, None] * z ** 2).sum((1, 2)))
    momentum = (sm[None] * np.einsum("ij,tjd->tid", U, zd)).sum(1)
    return energy, momentum, energy / max(float(energy[0]), 1e-12)


# ----------------------------------------------------------------------------- differentiable B-Rep / CSG + MPM seeding
class DifferentiableCSG(torch.nn.Module):
    """Smooth CSG tree over box / z-cylinder / sphere B-Rep primitives with trainable parameters."""

    def __init__(self, nodes: Sequence[Tuple[str, str, Sequence[float]]], k: float = 0.01):
        super().__init__()
        self.kinds = [n[0] for n in nodes]
        self.ops = [n[1] for n in nodes]
        self.k = float(k)
        self.params = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(list(n[2]), dtype=torch.float32)) for n in nodes])

    @staticmethod
    def _node(kind: str, prm: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        w = p - prm[:3]
        if kind == "box":
            q = w.abs() - prm[3:6]
            return torch.linalg.norm(q.clamp_min(0.0), dim=-1) + q.max(dim=-1).values.clamp_max(0.0)
        if kind == "cyl_z":
            dr, dz = torch.linalg.norm(w[:, :2], dim=-1) - prm[3], w[:, 2].abs() - prm[4]
            return torch.minimum(torch.maximum(dr, dz), torch.zeros_like(dr)) + torch.linalg.norm(torch.stack([dr.clamp_min(0.0), dz.clamp_min(0.0)], dim=-1), dim=-1)
        return torch.linalg.norm(w, dim=-1) - prm[3]

    def sdf(self, p: torch.Tensor) -> torch.Tensor:
        d: Optional[torch.Tensor] = None
        for kind, op, prm in zip(self.kinds, self.ops, self.params):
            di = self._node(kind, prm, p)
            if d is None:
                d = di
            elif op == "add":
                d = smooth_min(d, di, self.k)
            else:
                d = -smooth_min(-d, di, self.k)
        return d

    def aabb(self) -> Tuple[np.ndarray, np.ndarray]:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for kind, op, prm in zip(self.kinds, self.ops, self.params):
            if op != "add":
                continue
            v = prm.detach().cpu().numpy().astype(np.float64)
            e = v[3:6] if kind == "box" else (np.array([v[3], v[3], v[4]]) if kind == "cyl_z" else np.full(3, v[3]))
            lo, hi = np.minimum(lo, v[:3] - e), np.maximum(hi, v[:3] + e)
        return lo - self.k, hi + self.k

    def brep(self) -> List[Dict[str, Any]]:
        """Analytic boundary faces (plane / cylinder / sphere) of every primitive at the current parameters."""
        faces: List[Dict[str, Any]] = []
        for kind, op, prm in zip(self.kinds, self.ops, self.params):
            v = [float(x) for x in prm.detach().cpu().numpy()]
            if kind == "box":
                for ax in range(3):
                    for sgn in (-1.0, 1.0):
                        nrm = [0.0, 0.0, 0.0]
                        nrm[ax] = sgn
                        faces.append({"type": "plane", "op": op, "normal": nrm, "offset": sgn * v[ax] + v[3 + ax]})
            elif kind == "cyl_z":
                faces.append({"type": "cylinder", "op": op, "axis": [0.0, 0.0, 1.0], "center": v[:3], "radius": v[3]})
                for sgn in (-1.0, 1.0):
                    faces.append({"type": "plane", "op": op, "normal": [0.0, 0.0, sgn], "offset": sgn * v[2] + v[4]})
            else:
                faces.append({"type": "sphere", "op": op, "center": v[:3], "radius": v[3]})
        return faces

    def gradient_certificate(self, points: torch.Tensor) -> Tuple[float, bool]:
        """(parameter-gradient norm, finite) of mean(sdf^2) via autograd."""
        self.zero_grad(set_to_none=True)
        (self.sdf(points) ** 2).mean().backward()
        grads = [(p.grad ** 2).sum() for p in self.params if p.grad is not None]
        g = float(torch.sqrt(torch.stack(grads).sum())) if grads else 0.0
        self.zero_grad(set_to_none=True)
        return g, bool(math.isfinite(g))


def build_mpm_particles(field: np.ndarray, origin: np.ndarray, h: float, rng: np.random.Generator, max_particles: int = 50000) -> Optional[Dict[str, Any]]:
    """Jittered interior material points for MPM fracture simulation (one per interior node, capped)."""
    idx = np.argwhere(field < 0.0)
    if idx.shape[0] == 0:
        return None
    total = idx.shape[0] * h ** 3
    if idx.shape[0] > max_particles:
        idx = idx[rng.choice(idx.shape[0], max_particles, replace=False)]
    pos = origin[None, :] + h * (idx + rng.uniform(-0.5, 0.5, idx.shape))
    return {"positions": pos.astype(np.float32), "volume": np.full(idx.shape[0], total / idx.shape[0], np.float32), "volume_total": float(total)}


# ----------------------------------------------------------------------------- tier rig builders
def _leg_prims(rb: RigBuilder, hip: int, knee: int, foot: int, toe: int, r0: float, r1: float, r2: float, rt: float) -> None:
    rb.limb(hip, knee, r0, r1)
    rb.limb(knee, foot, r1, r2)
    if toe >= 0:
        rb.limb(foot, toe, r2, rt)


def _build_primitives(G: GenomeView, rng: np.random.Generator, res: int) -> RigBuilder:
    """Tier 1: robot-arm chain, stick biped or stick quadruped (6-16 joints)."""
    H, variant = G.u(1, 1.0, 1.8), G.pick(10, 3)
    vox = 1.2 * H / res
    R = lambda r: max(r * H, 1.4 * vox)
    rb = RigBuilder(H)
    fy = max(0.045 * H, 1.4 * vox)
    if variant == 0:
        n = 6 + G.pick(5, 11)
        prev = rb.joint("Base", -1, (0.0, 0.08 * H, 0.0), R(0.07))
        rb.body.append(box((0.0, 0.04 * H, 0.0), (0.12 * H, 0.04 * H, 0.12 * H), 0.01 * H))
        step = 0.9 * H / n
        for k in range(1, n):
            cur = rb.joint(f"Link{k}", prev, (0.0, 0.08 * H + step * k, 0.015 * H * math.sin(1.3 * k)), R(0.05 * (1 - 0.4 * k / n)), "tail", k)
            rb.limb(prev, cur, R(0.05 * (1 - 0.4 * (k - 1) / n)), R(0.05 * (1 - 0.4 * k / n)))
            prev = cur
        rb.body.append(ellipsoid(rb.pos[prev], [R(0.07)] * 3))
        rb.flags["kind"] = "arm"
        return rb
    hy = (0.5 if variant == 1 else 0.38) * H
    L = hy - fy
    root = rb.joint("Root", -1, (0.0, hy, 0.0), R(0.08))
    if variant == 1:
        sp = rb.joint("Spine", root, (0.0, hy + 0.2 * H, 0.0), R(0.06), "spine", 0)
        head = rb.joint("Head", sp, (0.0, hy + 0.34 * H, 0.0), R(0.07), "head")
        rb.body += [ellipsoid((0.0, hy + 0.1 * H, 0.0), (R(0.11), 0.16 * H, R(0.08))), ellipsoid(rb.pos[head], [R(0.08)] * 3)]
        rb.limb(root, sp, R(0.08), R(0.06))
        rb.limb(sp, head, R(0.05), R(0.04))
        for side, P in ((1.0, "L"), (-1.0, "R")):
            arm = rb.joint(P + "Arm", sp, (side * 0.16 * H, hy + 0.17 * H, 0.0), R(0.04), "arm_" + P.lower())
            hand = rb.joint(P + "Hand", arm, (side * 0.16 * H, hy - 0.03 * H, 0.0), R(0.035), "fore_" + P.lower())
            rb.limb(sp, arm, R(0.05), R(0.04))
            rb.limb(arm, hand, R(0.04), R(0.034))
            hip = rb.joint(P + "Hip", root, (side * 0.07 * H, hy, 0.0), R(0.05))
            knee = rb.joint(P + "Knee", hip, (side * 0.07 * H, hy - 0.52 * L, 0.0), R(0.045))
            foot = rb.joint(P + "Foot", knee, (side * 0.07 * H, fy, 0.0), fy)
            _leg_prims(rb, hip, knee, foot, -1, R(0.05), R(0.045), fy, fy)
            rb.body.append(ellipsoid((side * 0.07 * H, fy, 0.03 * H), (R(0.05), fy, 0.07 * H)))
            rb.leg(hip, knee, foot, -1, 0 if side > 0 else 1, 1.0)
        rb.flags["kind"] = "biped"
        return rb
    B = H * 1.1
    neck = rb.joint("Neck", root, (0.0, hy + 0.12 * B, 0.3 * B), R(0.06), "neck")
    head = rb.joint("Head", neck, (0.0, hy + 0.2 * B, 0.42 * B), R(0.07), "head")
    tail = rb.joint("Tail", root, (0.0, hy, -0.4 * B), R(0.04), "tail", 0)
    rb.body += [ellipsoid((0.0, hy, 0.0), (R(0.12), R(0.12), 0.36 * B)), ellipsoid(rb.pos[head], [R(0.07)] * 3)]
    rb.limb(root, neck, R(0.09), R(0.06))
    rb.limb(neck, head, R(0.06), R(0.05))
    rb.limb(root, tail, R(0.07), R(0.035))
    for iz, z in enumerate((0.28 * B, -0.28 * B)):
        for side, P in ((1.0, "L"), (-1.0, "R")):
            x, tag = side * 0.12 * B, P + str(iz)
            hip = rb.joint("Hip" + tag, root, (x, hy, z), R(0.05))
            knee = rb.joint("Knee" + tag, hip, (x, hy - 0.52 * L, z), R(0.04))
            foot = rb.joint("Foot" + tag, knee, (x, fy, z), fy)
            _leg_prims(rb, hip, knee, foot, -1, R(0.05), R(0.04), fy, fy)
            rb.leg(hip, knee, foot, -1, iz + (0 if side > 0 else 1), 1.0 if iz == 0 else -1.0)
    rb.flags["kind"] = "quadruped"
    return rb


def _build_humanoid(G: GenomeView, rng: np.random.Generator, tier: int, res: int) -> Tuple[RigBuilder, Dict[str, int], float]:
    """Tiers 2/3: 22-joint Mixamo-named biped (soft skin); returns builder, key joint ids, vox size."""
    H, g = G.u(1, 1.45, 2.0), G.u(3, 0.85, 1.2)
    hs = G.u(4, 0.9, 1.3 if tier == 2 else 1.6)
    vox = 1.25 * H / res
    R = lambda r: max(r * H, 1.2 * vox)
    rb = RigBuilder(H)
    fy = max(0.04 * H, 1.2 * vox)
    hy = H * G.u(2, 0.48, 0.54)
    L = hy - fy
    w = 0.085 * H * g
    hips = rb.joint("Hips", -1, (0.0, hy, 0.0), R(0.07 * g))
    sp, prev = [], hips
    for k, nm in enumerate(("Spine", "Spine1", "Spine2")):
        prev = rb.joint(nm, prev, (0.0, hy + (0.07 + 0.08 * k) * H, 0.0), R(0.075 * g), "spine", k)
        sp.append(prev)
    neck = rb.joint("Neck", sp[2], (0.0, hy + 0.30 * H, 0.0), R(0.03), "neck")
    head = rb.joint("Head", neck, (0.0, hy + 0.35 * H, 0.0), R(0.05), "head")
    ys = hy + 0.27 * H
    for side, P in ((1.0, "Left"), (-1.0, "Right")):
        sfx = "_l" if side > 0 else "_r"
        sh = rb.joint(P + "Shoulder", sp[2], (side * 0.07 * H, ys, 0.0), R(0.035))
        arm = rb.joint(P + "Arm", sh, (side * 0.19 * H, ys, 0.0), R(0.04), "arm" + sfx)
        fa = rb.joint(P + "ForeArm", arm, (side * 0.19 * H, ys - 0.17 * H, 0.0), R(0.032), "fore" + sfx)
        hd = rb.joint(P + "Hand", fa, (side * 0.19 * H, ys - 0.32 * H, 0.0), R(0.028))
        rb.limb(sh, arm, R(0.04))
        rb.limb(arm, fa, R(0.04), R(0.032))
        rb.limb(fa, hd, R(0.032), R(0.026))
        rb.body.append(ellipsoid(rb.pos[hd], [R(0.03)] * 3))
    for side, P in ((1.0, "Left"), (-1.0, "Right")):
        up = rb.joint(P + "UpLeg", hips, (side * w, hy, 0.0), R(0.06 * g))
        kn = rb.joint(P + "Leg", up, (side * w, hy - 0.52 * L, 0.0), R(0.045))
        ft = rb.joint(P + "Foot", kn, (side * w, fy, 0.0), fy)
        to = rb.joint(P + "ToeBase", ft, (side * w, fy, 0.11 * H), fy * 0.75)
        _leg_prims(rb, up, kn, ft, to, R(0.06 * g), R(0.045), fy, fy * 0.75)
        rb.leg(up, kn, ft, to, 0 if side > 0 else 1, 1.0)
    rb.body += [ellipsoid((0.0, hy + 0.17 * H, 0.0), (0.13 * H * g, 0.17 * H, 0.08 * H * g)),
                ellipsoid((0.0, hy + 0.02 * H, 0.0), (0.12 * H * g, 0.07 * H, 0.075 * H * g)),
                ellipsoid((0.0, hy + 0.385 * H, 0.005 * H), (0.065 * H * hs, 0.085 * H * hs, 0.075 * H * hs))]
    rb.limb(neck, head, R(0.03))
    rb.flags["kind"] = "humanoid"
    return rb, {"hips": hips, "spine2": sp[2], "head": head, "hy": hy}, vox


def _add_cloth(rb: RigBuilder, G: GenomeView, ids: Dict[str, int], vox: float) -> None:
    """Tier 3: hair chains, cape chain + plates, nested garment shells, Navier-Stokes wind coupling."""
    H, hy = rb.height, ids["hy"]
    hair_n = 3 + G.pick(6, 3)
    seg = 0.06 * H
    r_h = max(0.02 * H, 1.1 * vox)
    for ci, (hx, n) in enumerate(((0.0, hair_n + 1), (0.055 * H, hair_n), (-0.055 * H, hair_n))):
        prev = rb.joint(f"HairRoot{ci}", ids["head"], (hx, hy + 0.435 * H, -0.045 * H), r_h)
        nodes = [prev]
        for k in range(1, n):
            cur = rb.joint(f"Hair{ci}_{k}", prev, (hx, hy + 0.435 * H - seg * k, -0.055 * H - 0.008 * H * k), r_h)
            rb.limb(prev, cur, r_h, r_h, extra=True)
            nodes.append(cur)
            prev = cur
        rb.chain(nodes, 0.003, 0.9)
    cape_n = 4 + G.pick(6, 3)
    prev = rb.joint("CapeRoot", ids["spine2"], (0.0, hy + 0.27 * H, -0.085 * H), max(0.02 * H, 1.1 * vox))
    nodes, thick = [prev], max(0.014 * H, 1.1 * vox)
    for k in range(1, cape_n + 1):
        cur = rb.joint(f"Cape{k}", prev, (0.0, hy + 0.27 * H - 0.09 * H * k, -0.085 * H - 0.012 * H * k), thick)
        zax = unit(rb.pos[cur] - rb.pos[prev])
        xax = unit(np.array([1.0, 0.0, 0.0]) - zax * zax[0])
        rot = np.stack([xax, np.cross(zax, xax), zax], axis=1)
        half_len = 0.5 * float(np.linalg.norm(rb.pos[cur] - rb.pos[prev])) * 1.08
        rb.extra.append(box(0.5 * (rb.pos[cur] + rb.pos[prev]), (0.17 * H * (1.0 + 0.08 * k), thick, half_len), 0.3 * thick, rot))
        nodes.append(cur)
        prev = cur
    rb.chain(nodes, 0.002, 1.2)
    rb.shell_cells = (0.0, 2.5, 5.0) if G.pick(6, 2) else (0.0, 2.5)
    rb.flags["aero"] = True


def _build_creature(G: GenomeView, rng: np.random.Generator, res: int) -> RigBuilder:
    """Tier 4: quadruped / winged / six-legged beast with neck, jaw, tail (32-64 joints)."""
    B, g, variant = G.u(1, 1.3, 2.4), G.u(3, 0.85, 1.2), G.pick(10, 3)
    vox = (2.7 if variant == 1 else 1.5) * B / res
    R = lambda r: max(r * B, 1.2 * vox)
    fy = max(0.035 * B, 1.2 * vox)
    L = 0.55 * B * G.u(2, 0.85, 1.1)
    hy = L + fy
    rb = RigBuilder(B)
    root = rb.joint("Root", -1, (0.0, hy, 0.0), R(0.10 * g))
    rb.body.append(ellipsoid((0.0, hy, 0.0), (0.20 * B * g, 0.17 * B * g, 0.46 * B)))
    for iz, z in enumerate((0.30, -0.30) if variant < 2 else (0.32, 0.0, -0.32)):
        for side, P in ((1.0, "L"), (-1.0, "R")):
            x, zz, tag = side * 0.17 * B * g, z * B, P + str(iz)
            hip = rb.joint("Hip" + tag, root, (x, hy, zz), R(0.06))
            kn = rb.joint("Knee" + tag, hip, (x, hy - 0.52 * L, zz), R(0.045))
            ft = rb.joint("Foot" + tag, kn, (x, fy, zz), fy)
            to = rb.joint("Toe" + tag, ft, (x, fy, zz + 0.06 * B), fy * 0.8)
            _leg_prims(rb, hip, kn, ft, to, R(0.06), R(0.045), R(0.035), fy * 0.8)
            rb.leg(hip, kn, ft, to, iz + (0 if side > 0 else 1), -1.0 if z < 0 else 1.0)
    nn = 3 + G.pick(5, 3)
    prev = root
    for k in range(nn):
        cur = rb.joint(f"Neck{k}", prev, (0.0, hy + (0.08 + 0.06 * k) * B, (0.40 + 0.09 * k) * B), R(0.07 - 0.008 * k), "neck", k)
        rb.limb(prev, cur, R(0.09 - 0.008 * k), R(0.07 - 0.008 * k))
        prev = cur
    head = rb.joint("Head", prev, (0.0, hy + (0.08 + 0.06 * nn) * B, (0.40 + 0.09 * nn) * B), R(0.08), "head")
    jaw = rb.joint("Jaw", head, (0.0, hy + (0.03 + 0.06 * nn) * B, (0.47 + 0.09 * nn) * B), R(0.04), "free")
    rb.body += [ellipsoid(rb.pos[head], (R(0.08), R(0.07), R(0.10))), ellipsoid(rb.pos[jaw], (R(0.05), R(0.035), R(0.07)))]
    rb.limb(prev, head, R(0.07), R(0.07))
    if variant == 1:
        for side, P in ((1.0, "L"), (-1.0, "R")):
            sfx, y0, z0 = "_l" if side > 0 else "_r", hy + 0.16 * B, 0.10 * B
            sh = rb.joint(P + "WingRoot", root, (side * 0.14 * B, y0, z0), R(0.04), "wing" + sfx, 0)
            el = rb.joint(P + "WingElbow", sh, (side * 0.55 * B, y0, z0 - 0.03 * B), R(0.03), "wing" + sfx, 1)
            wr = rb.joint(P + "WingWrist", el, (side * 0.95 * B, y0, z0 - 0.05 * B), R(0.025), "wing" + sfx, 2)
            rb.limb(sh, el, R(0.04), R(0.03))
            rb.limb(el, wr, R(0.03), R(0.025))
            for f in range(3):
                fb = rb.joint(f"{P}Finger{f}a", wr, (side * 1.10 * B, y0, z0 - (0.05 + 0.20 * f) * B), R(0.02), "wing" + sfx, 3)
                ft2 = rb.joint(f"{P}Finger{f}b", fb, (side * 1.28 * B, y0, z0 - (0.10 + 0.30 * f) * B), R(0.018), "wing" + sfx, 4)
                rb.limb(wr, fb, R(0.025), R(0.02))
                rb.limb(fb, ft2, R(0.02), R(0.016))
            rb.body.append(ellipsoid((side * 0.62 * B, y0, z0 - 0.17 * B), (0.5 * B, max(0.012 * B, 1.3 * vox), 0.20 * B)))
    tail_len = int(min(max(4 + G.pick(5, 9), 32 - len(rb.names)), 20, MAX_FACTORY_JOINTS - len(rb.names)))
    prev = root
    for k in range(1, tail_len + 1):
        cur = rb.joint(f"Tail{k}", prev, (0.0, hy - 0.012 * B * k, -(0.40 + 0.07 * k) * B), R(0.06 * (1.0 - 0.8 * k / (tail_len + 1))), "tail", k)
        rb.limb(prev, cur, R(0.06 * (1.0 - 0.8 * (k - 1) / (tail_len + 1))), R(0.06 * (1.0 - 0.8 * k / (tail_len + 1))))
        prev = cur
    for k in range(G.pick(6, 6)):
        z = (0.35 - 0.14 * k) * B
        rb.body.append(capsule((0.0, hy + 0.15 * B, z), (0.0, hy + 0.15 * B + 0.10 * B, z - 0.03 * B), R(0.025), R(0.01)))
    rb.flags["kind"] = ("quadruped", "winged", "hexapod")[variant]
    return rb


def _build_mech(G: GenomeView, rng: np.random.Generator, res: int) -> RigBuilder:
    """Tier 5: rigid-skinned hard-surface mech with smooth-CSG armour, internal cavity and MPM-ready volume."""
    H, g, variant = G.u(1, 2.8, 4.5), G.u(3, 0.9, 1.25), G.pick(10, 3)
    vox = 1.3 * H / res
    R = lambda r: max(r * H, 1.3 * vox)
    fy = max(0.03 * H, 1.3 * vox)
    L = 0.5 * H * G.u(2, 0.9, 1.1)
    hy = L + fy
    rb = RigBuilder(H)
    rb.rigid, rb.smooth_cells = True, 0.0
    root = rb.joint("Hips", -1, (0.0, hy, 0.0), R(0.08))
    rb.body.append(box((0.0, hy, 0.0), (0.2 * H * g, 0.06 * H, 0.14 * H), 0.02 * H))
    for iz, z in enumerate((0.0,) if variant == 0 else ((0.2, -0.2) if variant == 1 else (0.25, 0.0, -0.25))):
        for side, P in ((1.0, "L"), (-1.0, "R")):
            x, zz, tag = side * 0.17 * H * g, z * H, P + str(iz)
            hip = rb.joint("Hip" + tag, root, (x, hy, zz), R(0.05))
            kn = rb.joint("Knee" + tag, hip, (x, hy - 0.52 * L, zz), R(0.045))
            ft = rb.joint("Foot" + tag, kn, (x, fy, zz), fy)
            to = rb.joint("Toe" + tag, ft, (x, fy, zz + 0.06 * H), fy * 0.8)
            ky, ty = hy - 0.52 * L, 0.5 * (hy - 0.52 * L + fy)
            rb.body += [box((x, 0.5 * (hy + ky), zz), (R(0.045), 0.5 * (hy - ky), R(0.045)), 0.01 * H),
                        box((x, ty, zz), (R(0.04), 0.5 * (ky - fy), R(0.04)), 0.01 * H),
                        cylinder((x - 0.05 * H, ky, zz), (x + 0.05 * H, ky, zz), R(0.045)),
                        box((x, fy, zz + 0.03 * H), (R(0.06), fy, 0.1 * H), 0.005 * H)]
            rb.leg(hip, kn, ft, to, iz + (0 if side > 0 else 1), -1.0 if variant > 0 and z < 0 else 1.0)
    ty0 = hy + 0.2 * H
    torso = rb.joint("Torso", root, (0.0, hy + 0.18 * H, 0.0), R(0.1), "spine", 0)
    cock = rb.joint("Cockpit", torso, (0.0, hy + 0.40 * H, 0.04 * H), R(0.07), "spine", 1)
    head = rb.joint("Sensor", cock, (0.0, hy + 0.50 * H, 0.06 * H), R(0.04), "head")
    half = np.array([0.26 * H * g, 0.16 * H, 0.17 * H * g])
    rb.body += [box((0.0, ty0, 0.0), half, 0.02 * H), ellipsoid(rb.pos[cock], (0.1 * H, 0.07 * H, 0.1 * H)), ellipsoid(rb.pos[head], [R(0.04)] * 3)]
    cav = np.minimum(np.maximum(half * 0.5, 3.5 * vox), half - 4.0 * vox)
    if float(cav.min()) >= 2.5 * vox:
        rb.body.append(ellipsoid((0.0, ty0, 0.0), cav, op="sub"))
    for side, P in ((1.0, "L"), (-1.0, "R")):
        sfx, x, y = "_l" if side > 0 else "_r", side * 0.34 * H * g, hy + 0.30 * H
        arm = rb.joint(P + "Arm", torso, (x, y, 0.0), R(0.05), "arm" + sfx)
        fa = rb.joint(P + "ForeArm", arm, (x, y - 0.17 * H, 0.0), R(0.045), "fore" + sfx)
        hd = rb.joint(P + "Hand", fa, (x, y - 0.32 * H, 0.0), R(0.04))
        gun = rb.joint(P + "Barrel", hd, (x, y - 0.32 * H, 0.25 * H), R(0.03))
        rb.body += [cylinder((x - 0.05 * H, y, 0.0), (x + 0.05 * H, y, 0.0), R(0.06)),
                    box((x, y - 0.085 * H, 0.0), (R(0.05), 0.085 * H, R(0.05)), 0.01 * H),
                    box((x, y - 0.245 * H, 0.0), (R(0.045), 0.075 * H, R(0.045)), 0.01 * H),
                    cylinder(rb.pos[hd], rb.pos[gun], R(0.03))]
    prev = head
    for k in range(G.pick(5, 5)):
        cur = rb.joint(f"Antenna{k}", prev, (0.0, hy + (0.54 + 0.05 * k) * H, 0.06 * H), R(0.012), "tail", k)
        rb.limb(prev, cur, R(0.012))
        prev = cur
    cy = hy + 0.22 * H
    for pi, (cx, cz, hw) in enumerate(((0.0, 0.2 * H, 0.2 * H * g), (0.0, 0.14 * H, 0.14 * H * g))):
        yy = cy if pi == 0 else hy + 0.02 * H
        nodes = [("box", "add", [cx, yy, cz, hw, 0.12 * H if pi == 0 else 0.05 * H, 0.03 * H]),
                 ("cyl_z", "sub", [-0.1 * H * g, yy, cz, 0.03 * H, 0.05 * H]), ("cyl_z", "sub", [0.1 * H * g, yy, cz, 0.03 * H, 0.05 * H]),
                 ("sphere", "add", [cx, yy, cz + 0.03 * H, 0.04 * H])]
        part = DifferentiableCSG(nodes, k=0.0)
        lo, hi = part.aabb()
        rb.csg.append((part.sdf, lo, hi))
        rb.flags.setdefault("csg_parts", []).append(part)
    rb.flags["kind"] = ("biped_mech", "quad_mech", "hex_mech")[variant]
    rb.flags["volumetric"] = True
    return rb


def build_rig(tier: int, G: GenomeView, rng: np.random.Generator, res: int) -> RigSpec:
    """Dispatch to the tier-specific rig builder and finalize the specification."""
    if tier == 1:
        rb = _build_primitives(G, rng, res)
    elif tier in (2, 3):
        rb, ids, vox = _build_humanoid(G, rng, tier, res)
        if tier == 3:
            _add_cloth(rb, G, ids, vox)
    elif tier == 4:
        rb = _build_creature(G, rng, res)
    elif tier == 5:
        rb = _build_mech(G, rng, res)
    else:
        raise GraphicsFactoryError(f"unknown tier {tier}")
    return rb.finalize(TIER_SPECS[tier].archetype)


# ----------------------------------------------------------------------------- bundle assembly
def _mesh_from_spec(spec: RigSpec, res: int) -> Tuple[np.ndarray, np.ndarray, SdfGrid]:
    """Watertight mesh = nested level-set shells (skin, garments) of the SDF scene."""
    cells = spec.shell_cells or (0.0,)
    grid, fe = evaluate_scene(spec.body, spec.extra, spec.csg, res, int(math.ceil(max(cells))) + 4, spec.smooth_cells)
    h = grid.spacing
    verts, faces, off = [], [], 0
    for k, c in enumerate(cells):
        if fe is not None and k == len(cells) - 1:
            field_k, level = np.minimum(grid.field - c * h, fe), 0.0
        else:
            field_k, level = grid.field, c * h
        v, f = marching_tets(field_k, grid.origin, h, level)
        verts.append(v)
        faces.append(f + off)
        off += v.shape[0]
    return np.concatenate(verts), np.concatenate(faces), grid


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _finish_bundle(tier: int, spec: RigSpec, G: GenomeView, rng: np.random.Generator, seed: int, verts: np.ndarray, faces: np.ndarray,
                   grid: SdfGrid, fps: float, tex: int, name: str) -> AssetBundle:
    ts, h = TIER_SPECS[tier], grid.spacing
    skin_idx, skin_w = compute_skinning(verts, spec.heads, spec.tails, spec.radius, rigid=spec.rigid)
    muscles = None if spec.rigid else build_hill_muscles(spec.heads, spec.tails, spec.radius, spec.parents, rng)
    motion = synthesize_motion(spec, ts.clips, fps, rng, G.u(7, 0.8, 1.25), bool(spec.flags.get("aero")))
    P = motion["P"]
    energy, momentum, lyap = passive_traces(P, spec.masses, spec.parents, spec.pos, fps)
    meta: Dict[str, Any] = {
        "tier": tier, "tier_name": ts.name, "seed": int(seed), "genome": [float(x) for x in G.g], "kind": spec.flags.get("kind", ""),
        "shell_count": len(spec.shell_cells) or 1, "grid_spacing": float(h), "motion_bricks": motion["bricks"], "fps": float(fps),
        "spectral_range_nm": [380.0, 780.0], "spectral_bands": SPECTRAL_BANDS, "texture_resolution": int(tex),
        "pbr_maps": ["Albedo", "Normal", "Roughness", "Metallic", "AO", "Spectral_LUT"], "aero_navier_stokes": bool(spec.flags.get("aero")),
        "spring_chains": len(spec.chains), "muscle_model": "hill" if muscles is not None else "none",
    }
    if not spec.rigid:
        nodes, tets = tet_mesh_from_field(grid.field, grid.origin, h, 0.5 * h)
        if tets.shape[0]:
            meta["tet_nodes"], meta["tets"] = nodes.astype(np.float32), tets.astype(np.int32)
    kw: Dict[str, Any] = {
        "vertices": verts, "faces": faces, "uvs": atlas_uv_corners(verts, faces), "textures": synthesize_pbr(tex, rng, texture_style_from_genome(G, tier)),
        "joint_names": list(spec.names), "joint_parents": np.asarray(spec.parents, np.int64), "joint_mask": np.ones(len(spec.names), bool),
        "joint_rotations": bone_rest_quaternions(spec.heads, spec.tails), "bone_heads": spec.heads, "bone_tails": spec.tails,
        "skin_indices": skin_idx, "skin_weights": skin_w, "fps": float(fps), "timestamps": np.arange(P.shape[0]) / fps, "animation_positions": P,
        "joint_masses": spec.masses, "energy_trace": energy, "momentum_trace": momentum, "lyapunov_trace": lyap,
        "up_axis": "Y", "unit_scale_m": 1.0, "metadata": meta,
    }
    if muscles is not None:
        kw.update(muscle_origins=muscles["origins"], muscle_insertions=muscles["insertions"], muscle_params=muscles["params"], muscle_bone=muscles["bone"])
    if motion["feet"]:
        kw.update(foot_joints=np.asarray(motion["feet"], np.int64), contact_mask=motion["contact"])
    if spec.flags.get("volumetric"):
        kw["volume"] = grid.field.astype(np.float32)
        kw["affine"] = np.array([[h, 0, 0, grid.origin[0]], [0, h, 0, grid.origin[1]], [0, 0, h, grid.origin[2]], [0, 0, 0, 1.0]], np.float64)
        mpm = build_mpm_particles(grid.field, grid.origin, h, rng)
        if mpm is not None:
            meta.update(mpm_positions=mpm["positions"], mpm_volume=mpm["volume"], mpm_volume_total=mpm["volume_total"],
                        mpm_material={"E": 5.0e6, "nu": 0.3, "density": 2700.0, "yield_stress": 4.0e4, "fracture_energy": 150.0, "grid_dx": 2.0 * h})
        parts = spec.flags.get("csg_parts", [])
        grads, breps = [], []
        for part in parts:
            lo, hi = part.aabb()
            pts = torch.from_numpy(rng.uniform(lo - 0.05, hi + 0.05, (512, 3)).astype(np.float32))
            grads.append(part.gradient_certificate(pts))
            breps.append(part.brep())
        meta.update(csg_grad_norm=[g for g, _ in grads], csg_grad_finite=bool(all(ok for _, ok in grads)), brep_faces=breps)
    return AssetBundle(name=name, archetype=ts.archetype, **kw)


def build_procedural_bundle(tier: int, genome: Sequence[float], *, fps: float = 360.0, tex_res: Optional[int] = None, grid_res: Optional[int] = None,
                            seed: Optional[int] = None, name: Optional[str] = None) -> AssetBundle:
    """Genome -> complete AssetBundle (mesh, UV atlas, skin, muscles, tets, PBR+spectral, 360 fps motion bricks, physics traces)."""
    ts, G = TIER_SPECS[tier], GenomeView(genome)
    seed = genome_seed(G.g) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    res = int(grid_res or ts.grid_res)
    spec = build_rig(tier, G, rng, res)
    verts, faces, grid = _mesh_from_spec(spec, res)
    return _finish_bundle(tier, spec, G, rng, seed, verts, faces, grid, fps, int(tex_res or ts.texture_res), name or f"t{tier}_{ts.archetype}_{seed:016x}")


def _rodrigues(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    a = unit(axis)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    c, s = np.cos(ang)[..., None, None], np.sin(ang)[..., None, None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def build_real_bundle(path: str, *, tier: int, fps: float, tex_res: int, seed: int, name: str) -> AssetBundle:
    """Ingest a real mesh, auto-rig it with a PCA medial chain, undulate it at 360 fps and attach procedural PBR."""
    from noosura.geometry.universal_ingestor import UniversalIngestor

    ts, rng = TIER_SPECS[tier], np.random.default_rng(seed)
    asset = UniversalIngestor(auto_uv=True, auto_tet=False).ingest(path)
    if asset.faces is None or int(asset.faces.shape[0]) == 0:
        raise GraphicsFactoryError(f"{path}: no surface mesh after ingest")
    v = np.asarray(asset.vertices, np.float64)
    v = (v - np.array([0.5 * (v[:, 0].min() + v[:, 0].max()), v[:, 1].min(), 0.5 * (v[:, 2].min() + v[:, 2].max())])) * (1.8 / max(float((v.max(0) - v.min(0)).max()), 1e-9))
    try:
        asset.vertices[:] = v
    except (ValueError, TypeError):
        asset.vertices = v
    n = 8 + int(rng.integers(0, 7))
    c = v.mean(0)
    ax = np.linalg.svd(v - c, full_matrices=False)[2][0]
    proj = (v - c) @ ax
    lo, hi = float(proj.min()), float(proj.max())
    pos, rad = [], []
    for q in np.linspace(0.08, 0.92, n):
        band = np.abs(proj - (lo + q * (hi - lo))) < 0.75 * (hi - lo) / n
        sel = v[band] if int(band.sum()) >= 3 else v
        pos.append(sel.mean(0))
        rad.append(max(0.5 * math.sqrt(float(np.mean(np.var(sel, axis=0)))), 0.02))
    pos, rad = np.asarray(pos), np.asarray(rad)
    parents = [-1] + list(range(n - 1))
    tails = np.vstack([pos[1:], pos[-1:] + unit(pos[-1] - pos[-2]) * max(0.5 * float(np.linalg.norm(pos[-1] - pos[-2])), 0.03)])
    masses = np.maximum(900.0 * (math.pi * rad ** 2 * np.linalg.norm(tails - pos, axis=1) + 4.0 / 3.0 * math.pi * rad ** 3), 0.05)
    skin_idx, skin_w = compute_skinning(v, pos, tails, rad)
    T = int(round(1.2 * fps))
    t = np.arange(T) / fps
    env = np.sin(np.pi * t / t[-1]) ** 2
    perp = np.cross(ax, np.array([0.0, 1.0, 0.0]))
    perp = perp if np.linalg.norm(perp) > 1e-6 else np.cross(ax, np.array([1.0, 0.0, 0.0]))
    theta = 0.18 * np.sin(2.0 * np.pi * t[:, None] - 0.7 * np.arange(n)[None, :]) * env[:, None]
    cum = np.cumsum(theta, axis=1)
    P = np.zeros((T, n, 3))
    P[:, 0] = pos[0]
    for k in range(1, n):
        P[:, k] = P[:, k - 1] + np.einsum("tij,j->ti", _rodrigues(perp, cum[:, k - 1]), pos[k] - pos[k - 1])
    energy, momentum, lyap = passive_traces(P, masses, parents, pos, fps)
    G = GenomeView(rng.random(GENOME_DIM))
    meta = {"tier": tier, "tier_name": ts.name, "seed": int(seed), "source": os.path.basename(path), "real_asset": True, "fps": float(fps),
            "spectral_range_nm": [380.0, 780.0], "spectral_bands": SPECTRAL_BANDS, "texture_resolution": int(tex_res),
            "motion_bricks": {"Idle": {"start": 0, "end": T}}}
    return bundle_from_ingested(asset, ts.archetype, name=name, textures=synthesize_pbr(tex_res, rng, texture_style_from_genome(G, tier)),
                                joint_names=[f"Chain{k}" for k in range(n)], joint_parents=np.asarray(parents, np.int64), joint_mask=np.ones(n, bool),
                                joint_rotations=bone_rest_quaternions(pos, tails), bone_heads=pos, bone_tails=tails, skin_indices=skin_idx,
                                skin_weights=skin_w, fps=float(fps), timestamps=t, animation_positions=P, joint_masses=masses, energy_trace=energy,
                                momentum_trace=momentum, lyapunov_trace=lyap, up_axis="Y", unit_scale_m=1.0, metadata=meta)


# ----------------------------------------------------------------------------- MinHash 3D geometric deduplication
class MinHash3D:
    """MinHash-LSH over pose-normalised voxel shingles + rig topology tokens (rotation/scale/translation invariant)."""

    def __init__(self, perms: int = 128, bands: int = 32, threshold: float = 0.85, grid: int = 24, seed: int = 0x5EED):
        if perms % bands:
            raise GraphicsFactoryError("minhash_perms must be divisible by minhash_bands")
        self.perms, self.bands, self.rows, self.threshold, self.grid = perms, bands, perms // bands, threshold, grid
        self.seeds = np.random.default_rng(seed).integers(1, 2 ** 63 - 1, perms, dtype=np.uint64)
        self.buckets: List[Dict[bytes, List[int]]] = [dict() for _ in range(bands)]
        self.sigs: List[np.ndarray] = []

    @staticmethod
    def _mix(x: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            x = x + np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            return x ^ (x >> np.uint64(31))

    def shingles(self, vertices: np.ndarray, faces: np.ndarray, parents: Sequence[int], heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
        tri = vertices[faces]
        pts = np.concatenate([vertices, tri.mean(1)])
        if pts.shape[0] > 60000:
            pts = pts[np.random.default_rng(7).choice(pts.shape[0], 60000, replace=False)]
        c = pts.mean(0)
        basis = np.linalg.svd(pts - c, full_matrices=False)[2]
        co = (pts - c) @ basis.T
        co = co * np.where((co ** 3).sum(0) < 0.0, -1.0, 1.0)[None, :]
        scale = max(float(np.abs(co).max()), 1e-9)
        q = np.clip(((co / scale) * 0.5 + 0.5) * self.grid, 0, self.grid - 1).astype(np.int64)
        ids = np.unique((q[:, 0] * self.grid + q[:, 1]) * self.grid + q[:, 2]).astype(np.uint64)
        depth = np.zeros(len(parents), np.int64)
        for j, p in enumerate(parents):
            depth[j] = 0 if p < 0 else depth[p] + 1
        ql = np.floor(np.linalg.norm(tails - heads, axis=1) / scale / 0.02).astype(np.int64)
        tok = (np.int64(1) << np.int64(40)) + depth * 100000 + ql * 10
        return np.unique(np.concatenate([ids, tok.astype(np.uint64)]))

    def signature(self, shingle_set: np.ndarray) -> np.ndarray:
        return np.array([self._mix(shingle_set ^ s).min() for s in self.seeds], dtype=np.uint64)

    def _key(self, sig: np.ndarray, b: int) -> bytes:
        return sig[b * self.rows:(b + 1) * self.rows].tobytes()

    def find_duplicate(self, sig: np.ndarray) -> Optional[Tuple[int, float]]:
        cand: set = set()
        for b in range(self.bands):
            cand.update(self.buckets[b].get(self._key(sig, b), ()))
        best: Optional[Tuple[int, float]] = None
        for i in cand:
            jac = float(np.mean(self.sigs[i] == sig))
            if jac >= self.threshold and (best is None or jac > best[1]):
                best = (i, jac)
        return best

    def add(self, sig: np.ndarray) -> int:
        idx = len(self.sigs)
        self.sigs.append(sig)
        for b in range(self.bands):
            self.buckets[b].setdefault(self._key(sig, b), []).append(idx)
        return idx

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, sigs=np.stack(self.sigs) if self.sigs else np.zeros((0, self.perms), np.uint64))
        os.replace(tmp, path)

    def load(self, path: Path) -> int:
        if not path.exists():
            return 0
        sigs = np.load(path)["sigs"]
        if sigs.ndim != 2 or sigs.shape[1] != self.perms:
            return 0
        for s in sigs:
            self.add(s.astype(np.uint64))
        return int(sigs.shape[0])


# ----------------------------------------------------------------------------- atomic HDF5 sample/shard serialization
_TEX_U8 = ("Albedo", "Normal", "Roughness", "Metallic", "AO")
_H5_FIELDS: Dict[str, Any] = {
    "vertices": np.float32, "faces": np.int32, "uvs": np.float32, "joint_parents": np.int32, "joint_mask": np.uint8, "joint_rotations": np.float32,
    "bone_heads": np.float32, "bone_tails": np.float32, "skin_indices": np.int32, "skin_weights": np.float32, "animation_positions": np.float32,
    "timestamps": np.float64, "joint_masses": np.float32, "energy_trace": np.float64, "momentum_trace": np.float64, "lyapunov_trace": np.float64,
    "muscle_origins": np.float32, "muscle_insertions": np.float32, "muscle_params": np.float32, "muscle_bone": np.int32, "foot_joints": np.int32,
    "contact_mask": np.uint8, "volume": np.float32, "affine": np.float64,
}


def _put(group: Any, name: str, arr: np.ndarray) -> None:
    arr = np.asarray(arr)
    if arr.ndim >= 1 and arr.size > 256:
        group.create_dataset(name, data=arr, compression="gzip", compression_opts=4, shuffle=True)
    else:
        group.create_dataset(name, data=arr)


def write_sample_h5(path: Path, sample_id: str, bundle: AssetBundle, row: Dict[str, Any]) -> None:
    """Atomically write one verified sample (textures quantised to uint8, gzip) to a staging HDF5 file."""
    import h5py

    tmp = path.with_name(path.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        g = f.create_group(sample_id)
        for key, dt in _H5_FIELDS.items():
            val = getattr(bundle, key, None)
            if val is not None:
                _put(g, key, np.asarray(val).astype(dt))
        g.create_dataset("joint_names", data=np.asarray(list(bundle.joint_names), dtype=object), dtype=h5py.string_dtype())
        tg = g.create_group("textures")
        for k, v in (bundle.textures or {}).items():
            a = np.asarray(v)
            _put(tg, k, np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8) if k in _TEX_U8 else a.astype(np.float32))
        tg.attrs["encoding"] = "uint8=round(x*255) for Albedo,Normal(0.5n+0.5),Roughness,Metallic,AO; Spectral_LUT float32 [N,31] on 380-780nm"
        meta = dict(getattr(bundle, "metadata", None) or {})
        mg = g.create_group("metadata_arrays")
        for k, v in meta.items():
            if isinstance(v, np.ndarray):
                _put(mg, k, v)
        g.attrs["metadata_json"] = json.dumps({k: v for k, v in meta.items() if not isinstance(v, np.ndarray)}, default=_json_default)
        g.attrs["row_json"] = json.dumps(row, default=_json_default)
        g.attrs["archetype"] = str(bundle.archetype)
        g.attrs["fps"] = float(bundle.fps)
    os.replace(tmp, path)


def load_shard_sample(h5_path: str, sample_id: str) -> Dict[str, Any]:
    """Read one sample back from a shard (textures stay uint8-quantised; metadata arrays merged into metadata)."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        g = f[sample_id]
        out: Dict[str, Any] = {k: g[k][()] for k in g if isinstance(g[k], h5py.Dataset)}
        out["joint_names"] = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in out["joint_names"]]
        out["textures"] = {k: g["textures"][k][()] for k in g["textures"]}
        out["metadata"] = json.loads(g.attrs["metadata_json"])
        out["metadata"].update({k: g["metadata_arrays"][k][()] for k in g["metadata_arrays"]})
        out["row"] = json.loads(g.attrs["row_json"])
    return out


def read_shard_index(output_dir: str) -> Any:
    """Concatenate every committed shard's Polars index (parquet) into one DataFrame."""
    import polars as pl

    files = sorted(Path(output_dir).glob("shard-*.parquet"))
    return pl.concat([pl.read_parquet(p) for p in files]) if files else pl.DataFrame()


class R2Uploader:
    """Optional Cloudflare R2 (S3 API) shard uploader; enabled by R2_* env vars + boto3, size-verified with retries."""

    def __init__(self, prefix: str, enabled: Optional[bool]):
        self.prefix, self.client = prefix.strip("/"), None
        env = {k: os.environ.get(k, "") for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")}
        self.bucket = env["R2_BUCKET"]
        if enabled is False or not (enabled or all(env.values())):
            return
        try:
            import boto3

            self.client = boto3.client("s3", endpoint_url=f"https://{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com", aws_access_key_id=env["R2_ACCESS_KEY_ID"],
                                       aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"], region_name="auto")
        except ImportError:
            LOG.warning("R2 upload requested but boto3 is not installed; uploads disabled")

    @property
    def enabled(self) -> bool:
        return self.client is not None and bool(self.bucket)

    def upload(self, path: Path) -> bool:
        key = f"{self.prefix}/{path.name}"
        for attempt in range(3):
            try:
                self.client.upload_file(str(path), self.bucket, key)
                if int(self.client.head_object(Bucket=self.bucket, Key=key)["ContentLength"]) == path.stat().st_size:
                    return True
            except Exception as exc:  # boto/botocore raise many network error types
                LOG.warning("R2 upload attempt %d for %s failed: %s", attempt + 1, path.name, exc)
            time.sleep(2 ** attempt)
        return False


class ShardWriter:
    """Collects verified staging samples and commits them as atomic HDF5 + Polars(parquet) shard pairs."""

    def __init__(self, out_dir: Path, shard_size: int, uploader: R2Uploader, delete_local: bool):
        self.out, self.size, self.uploader, self.delete_local = out_dir, max(1, shard_size), uploader, delete_local
        self.pending: List[Tuple[Dict[str, Any], Path]] = []
        self.shards: List[str] = []
        self.uploaded = False
        self.next_index = len(list(out_dir.glob("shard-*.parquet")))

    def add(self, row: Dict[str, Any], staging: Path) -> None:
        self.pending.append((row, staging))
        if len(self.pending) >= self.size:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        import h5py
        import polars as pl

        stem = f"shard-{self.next_index:05d}-{uuid.uuid4().hex[:8]}"
        self.next_index += 1
        h5_final, pq_final = self.out / f"{stem}.h5", self.out / f"{stem}.parquet"
        h5_tmp, pq_tmp = self.out / f"{stem}.h5.tmp", self.out / f"{stem}.parquet.tmp"
        with h5py.File(h5_tmp, "w") as dst:
            for row, path in self.pending:
                with h5py.File(path, "r") as src:
                    src.copy(row["sample_id"], dst, name=row["sample_id"])
            dst.attrs["num_samples"] = len(self.pending)
        pl.DataFrame([dict(r, shard_file=h5_final.name) for r, _ in self.pending]).write_parquet(pq_tmp)
        os.replace(h5_tmp, h5_final)
        os.replace(pq_tmp, pq_final)
        for _, p in self.pending:
            p.unlink(missing_ok=True)
        self.pending.clear()
        self.shards.append(stem)
        if self.uploader.enabled and self.uploader.upload(h5_final) and self.uploader.upload(pq_final):
            self.uploaded = True
            if self.delete_local:
                h5_final.unlink(missing_ok=True)
                pq_final.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- multi-process workers
@dataclass
class GenTask:
    sample_id: str
    tier: int
    seed: int
    genome: np.ndarray
    kind: str = "procedural"
    path: str = ""


@dataclass
class GenResult:
    sample_id: str
    tier: int
    ok: bool
    stage: str
    reason: str
    seconds: float
    genome: np.ndarray
    descriptor: Optional[np.ndarray]
    difficulty: float
    seal: Any
    signature: Optional[np.ndarray]
    staging: str
    row: Dict[str, Any]
    failing: List[str]
    warnings: int


_WORKER: Dict[str, Any] = {}


def _vconfig(cfg: FactoryConfig, tier: int) -> VerifierConfig:
    return VerifierConfig().with_overrides(**{"texture_resolution": cfg.texture_res(tier), "target_fps": cfg.fps, **cfg.verifier_overrides})


def _gate_for(cfg: FactoryConfig, tier: int) -> VerifierGate:
    return VerifierGate.from_asset_verifier(_vconfig(cfg, tier), key=cfg.seal_key.encode("utf-8"))


def _worker_init(cfg: FactoryConfig) -> None:
    torch.set_num_threads(1)
    _WORKER.update(cfg=cfg, gates={}, hasher=MinHash3D(cfg.minhash_perms, cfg.minhash_bands, cfg.minhash_threshold, cfg.minhash_grid))


def _worker_run(task: GenTask) -> GenResult:
    """Generate -> verify (asset_verifier gate) -> signature -> atomic staging write; only verified samples touch disk."""
    t0, cfg = time.time(), _WORKER["cfg"]

    def fail(stage: str, reason: str, failing: Sequence[str] = (), warnings: int = 0) -> GenResult:
        return GenResult(task.sample_id, task.tier, False, stage, reason, time.time() - t0, task.genome, None, 0.0, None, None, "", {}, list(failing), warnings)

    try:
        if task.kind == "real":
            bundle = build_real_bundle(task.path, tier=task.tier, fps=cfg.fps, tex_res=cfg.texture_res(task.tier), seed=task.seed, name=task.sample_id)
        else:
            bundle = build_procedural_bundle(task.tier, task.genome, fps=cfg.fps, tex_res=cfg.texture_res(task.tier), grid_res=cfg.grid_res(task.tier),
                                             seed=task.seed, name=task.sample_id)
    except Exception as exc:  # per-sample isolation: any generator defect rejects only this sample
        return fail("generate", f"{type(exc).__name__}: {exc}")
    try:
        if task.tier not in _WORKER["gates"]:
            _WORKER["gates"][task.tier] = _gate_for(cfg, task.tier)
        verdict = _WORKER["gates"][task.tier].evaluate(task.genome, bundle)
    except Exception as exc:  # verifier crash is a rejection, not a factory crash
        return fail("verify", f"{type(exc).__name__}: {exc}")
    n_warn = int(verdict.warnings) if isinstance(verdict.warnings, (int, np.integer)) else len(verdict.warnings)
    if not verdict.passed:
        return fail("verify", "asset_verifier rejected sample", [str(c) for c in verdict.failing_checks], n_warn)
    try:
        desc = np.asarray(describe_asset(bundle), np.float64).reshape(-1)
        diff = float(structural_difficulty(desc, warnings_count=n_warn))
        hasher: MinHash3D = _WORKER["hasher"]
        sig = hasher.signature(hasher.shingles(np.asarray(bundle.vertices, np.float64), np.asarray(bundle.faces, np.int64)[:, :3], bundle.joint_parents,
                                               np.asarray(bundle.bone_heads, np.float64), np.asarray(bundle.bone_tails, np.float64)))
        row = {"sample_id": task.sample_id, "tier": task.tier, "tier_name": TIER_SPECS[task.tier].name, "archetype": str(bundle.archetype), "kind": task.kind,
               "seed": int(task.seed), "genome": [float(x) for x in task.genome], "descriptor": [float(x) for x in desc], "difficulty": diff,
               "num_vertices": int(np.asarray(bundle.vertices).shape[0]), "num_faces": int(np.asarray(bundle.faces).shape[0]),
               "num_joints": len(bundle.joint_names), "num_frames": int(np.asarray(bundle.animation_positions).shape[0]), "fps": float(bundle.fps),
               "texture_resolution": cfg.texture_res(task.tier), "warnings": n_warn, "verified": True, "minhash": sig.tobytes().hex(),
               "gen_seconds": float(time.time() - t0)}
        staging = Path(cfg.output_dir) / "staging" / f"{task.sample_id}.h5"
        write_sample_h5(staging, task.sample_id, bundle, row)
    except Exception as exc:  # serialization/IO failure rejects only this sample
        return fail("serialize", f"{type(exc).__name__}: {exc}", [], n_warn)
    return GenResult(task.sample_id, task.tier, True, "done", "", time.time() - t0, task.genome, desc, diff, verdict.seal, sig, str(staging), row, [], n_warn)


# ----------------------------------------------------------------------------- MAP-Elites integration + factory
class TieredCandidateGenerator:
    """`CandidateGenerator` (parameter_space / decode / describe) over the 12-D unit genome; gene 0 selects the tier."""

    def __init__(self, config: Optional[FactoryConfig] = None, tier: Optional[int] = None):
        self.cfg, self.fixed_tier = config or FactoryConfig(), tier
        self.parameter_space = ParameterSpace(names=tuple(GENOME_NAMES), lows=(0.0,) * GENOME_DIM, highs=(1.0,) * GENOME_DIM,
                                              integer=(False,) * GENOME_DIM, log_scale=(False,) * GENOME_DIM)

    def tier_of(self, genome: Sequence[float]) -> int:
        return self.fixed_tier or 1 + min(int(float(np.clip(np.asarray(genome, np.float64).ravel()[0], 0.0, 1.0)) * 5), 4)

    def decode(self, genome: Sequence[float]) -> AssetBundle:
        t = self.tier_of(genome)
        return build_procedural_bundle(t, genome, fps=self.cfg.fps, tex_res=self.cfg.texture_res(t), grid_res=self.cfg.grid_res(t))

    def describe(self, genome: Sequence[float], payload: AssetBundle) -> np.ndarray:
        return np.asarray(describe_asset(payload), np.float64).reshape(-1)


@dataclass
class FactoryReport:
    requested: int
    accepted: int
    attempts: int
    generate_failures: int
    verify_failures: int
    serialize_failures: int
    duplicates: int
    per_tier: Dict[int, int]
    shards: List[str]
    elapsed_s: float
    r2_uploaded: bool
    archive_coverage: float
    archive_qd_score: float
    failure_reasons: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _as_points(sel: Any, pts: np.ndarray) -> np.ndarray:
    a = np.asarray(sel)
    return pts[a] if a.ndim == 1 and np.issubdtype(a.dtype, np.integer) else a.reshape(-1, pts.shape[1])


class GraphicsDataFactory:
    """5-tier curriculum factory: QD genome proposals -> multi-process generate+verify -> MinHash dedup -> atomic shards (+R2)."""

    def __init__(self, config: Optional[FactoryConfig] = None, **overrides: Any):
        self.cfg = dc_replace(config or FactoryConfig(), **overrides)
        cfg = self.cfg
        self.out = Path(cfg.output_dir)
        (self.out / "staging").mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(cfg.seed)
        self.hasher = MinHash3D(cfg.minhash_perms, cfg.minhash_bands, cfg.minhash_threshold, cfg.minhash_grid)
        self.index_path = self.out / "minhash_index.npz"
        self.loaded_signatures = self.hasher.load(self.index_path)
        self.generator = TieredCandidateGenerator(cfg)
        self.behavior: BehaviorSpace = default_behavior_space(6, MAX_FACTORY_JOINTS)
        self.gate = _gate_for(cfg, 2)
        self.archive = MAPElitesArchive(self.behavior, authenticator=self.gate.authenticate, keep_payloads=False)
        self.miner = CounterfactualFailureMiner(GENOME_DIM)
        self.uploader = R2Uploader(cfg.r2_prefix, cfg.r2_enabled)
        self.writer = ShardWriter(self.out, cfg.shard_size, self.uploader, cfg.r2_delete_local)
        self.elites: Dict[int, List[np.ndarray]] = {t: [] for t in TIER_SPECS}
        self.streams: Dict[int, QuasiRandomStream] = {}
        self.buffers: Dict[int, List[np.ndarray]] = {t: [] for t in TIER_SPECS}
        self._warned: set = set()

    def self_play_engine(self, **kwargs: Any) -> VerifierGatedSelfPlayEngine:
        """Verifier-gated MAP-Elites engine driving this factory's tiered generator."""
        return VerifierGatedSelfPlayEngine(generator=self.generator, gate=self.gate, behavior_space=self.behavior, **kwargs)

    def tier_weights(self, progress: float) -> np.ndarray:
        if self.cfg.tier_weights is not None:
            w = np.asarray(self.cfg.tier_weights, np.float64)
            if w.shape != (5,):
                raise GraphicsFactoryError("tier_weights must have 5 entries")
        else:
            w = np.exp(-0.5 * ((np.arange(1, 6) - (1.0 + 4.0 * float(np.clip(progress, 0.0, 1.0)))) / 1.2) ** 2) + 0.03
        return w / w.sum()

    def _soft(self, tag: str, exc: Exception) -> None:
        if tag not in self._warned:
            self._warned.add(tag)
            LOG.warning("MAP-Elites %s unavailable (%s: %s); continuing with quasi-random proposals", tag, type(exc).__name__, exc)

    def _explore_point(self, tier: int) -> np.ndarray:
        if not self.buffers[tier]:
            stream = self.streams.setdefault(tier, QuasiRandomStream(GENOME_DIM, seed=stable_seed(self.cfg.seed, "qrs", tier) % (2 ** 31)))
            pts = np.asarray(stream.draw(16), np.float64).reshape(-1, GENOME_DIM)
            self.buffers[tier] = list(_as_points(blue_noise_select(pts, 8), pts))
        return np.asarray(self.buffers[tier].pop(), np.float64)

    def propose_genome(self, tier: int, generation: int) -> np.ndarray:
        r, elites, genome = float(self.rng.random()), self.elites[tier], None
        if len(elites) >= 2 and r >= self.cfg.explore_fraction:
            if r >= 0.5 * (1.0 + self.cfg.explore_fraction):
                try:
                    props = self.miner.propose(1, self.rng, generation=generation)
                    genome = np.asarray(props[0].genome, np.float64).ravel() if props else None
                except Exception as exc:  # miner API is auxiliary
                    self._soft("counterfactual miner", exc)
            if genome is None:
                try:
                    i, j = self.rng.integers(0, len(elites), 2)
                    genome = np.asarray(iso_line_dd(elites[i][None, :], elites[j][None, :], self.rng, sigma_iso=0.02, sigma_line=0.25), np.float64).reshape(-1, GENOME_DIM)[0]
                except Exception as exc:  # operator API is auxiliary
                    self._soft("iso+line operator", exc)
        genome = self._explore_point(tier) if genome is None or genome.size != GENOME_DIM else genome
        genome = np.clip(genome, 0.0, 1.0)
        genome[0] = (tier - 0.5) / 5.0
        return genome

    def _handle(self, res: GenResult, generation: int, stats: Dict[str, Any]) -> bool:
        if not res.ok:
            stats[f"{res.stage}_failures"] += 1
            key = f"{res.stage}:{res.reason[:80]}" if not res.failing else "verify:" + ",".join(res.failing[:3])
            stats["reasons"][key] = stats["reasons"].get(key, 0) + 1
            if res.stage == "verify":
                try:
                    self.miner.record_failure(res.genome, source="asset_verifier", severity=1.0, failing_checks=res.failing, generation=generation)
                except Exception as exc:  # miner API is auxiliary
                    self._soft("failure miner", exc)
            return False
        hit = self.hasher.find_duplicate(res.signature)
        if hit is not None:
            stats["duplicates"] += 1
            Path(res.staging).unlink(missing_ok=True)
            return False
        self.hasher.add(res.signature)
        self.elites[res.tier] = (self.elites[res.tier] + [np.asarray(res.genome, np.float64)])[-256:]
        try:
            self.archive.try_insert(genome=res.genome, descriptor=res.descriptor, difficulty=res.difficulty, seal=res.seal)
        except Exception as exc:  # archive API is auxiliary bookkeeping
            self._soft("archive insert", exc)
        self.writer.add(res.row, Path(res.staging))
        stats["per_tier"][res.tier] = stats["per_tier"].get(res.tier, 0) + 1
        return True

    def run(self, num_samples: int, *, real_paths: Optional[Sequence[str]] = None, progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> FactoryReport:
        """Produce `num_samples` verified, de-duplicated samples (procedural curriculum + optional real assets)."""
        cfg, t0, target = self.cfg, time.time(), int(num_samples)
        real = list(real_paths or ())
        budget = int(math.ceil(cfg.attempt_factor * max(target, 1))) + len(real)
        stats: Dict[str, Any] = {"generate_failures": 0, "verify_failures": 0, "serialize_failures": 0, "duplicates": 0, "per_tier": {}, "reasons": {}}
        attempts = accepted = generation = 0
        workers = cfg.workers()
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_init, initargs=(cfg,)) as pool:
            in_flight: set = set()
            while True:
                while attempts < budget and accepted + len(in_flight) < target and len(in_flight) < 2 * workers:
                    seed = stable_seed(cfg.seed, "sample", attempts + self.loaded_signatures)
                    if real and attempts % 4 == 3:
                        task = GenTask(f"real-{seed:016x}", cfg.real_tier, seed, np.full(GENOME_DIM, 0.5), "real", str(real.pop(0)))
                    else:
                        tier = int(self.rng.choice(np.arange(1, 6), p=self.tier_weights(accepted / max(target, 1))))
                        task = GenTask(f"t{tier}-{seed:016x}", tier, seed, self.propose_genome(tier, generation))
                    in_flight.add(pool.submit(_worker_run, task))
                    attempts += 1
                if not in_flight:
                    break
                done, in_flight = cf.wait(in_flight, return_when=cf.FIRST_COMPLETED)
                for fut in done:
                    try:
                        res = fut.result()
                    except Exception as exc:  # broken pool / unpicklable result
                        raise GraphicsFactoryError(f"worker failure: {type(exc).__name__}: {exc}") from exc
                    generation += 1
                    accepted += int(self._handle(res, generation, stats))
                    if progress is not None:
                        progress({"accepted": accepted, "attempts": attempts, "tier": res.tier, "ok": res.ok, "stage": res.stage, "seconds": res.seconds})
        self.writer.flush()
        self.hasher.save(self.index_path)
        try:
            coverage, qd = float(self.archive.coverage), float(self.archive.qd_score)
        except Exception as exc:  # archive API is auxiliary bookkeeping
            self._soft("archive stats", exc)
            coverage = qd = 0.0
        return FactoryReport(target, accepted, attempts, stats["generate_failures"], stats["verify_failures"], stats["serialize_failures"], stats["duplicates"],
                             dict(sorted(stats["per_tier"].items())), list(self.writer.shards), time.time() - t0, self.writer.uploaded, coverage, qd, stats["reasons"])


def discover_real_assets(root: str, patterns: Sequence[str] = ("*.obj", "*.ply", "*.stl", "*.off", "*.glb", "*.gltf")) -> List[str]:
    """Sorted mesh files under `root` for the real-dataset path."""
    return sorted(str(p) for pat in patterns for p in Path(root).rglob(pat))


def generate_graphics_dataset(num_samples: int, output_dir: str = "data/graphics_shards", *, real_paths: Optional[Sequence[str]] = None, **overrides: Any) -> FactoryReport:
    """One-call factory run (spawn-safe: call under `if __name__ == "__main__"` on Windows)."""
    return GraphicsDataFactory(output_dir=output_dir, **overrides).run(num_samples, real_paths=real_paths)


def build_sample(tier: int, genome: Optional[Sequence[float]] = None, *, seed: int = 0, tiny_local: bool = True, fps: float = 360.0) -> AssetBundle:
    """Single in-process AssetBundle for a tier (no verification, no IO)."""
    cfg = FactoryConfig(tiny_local=tiny_local, fps=fps)
    g = np.random.default_rng(seed).random(GENOME_DIM) if genome is None else np.asarray(genome, np.float64)
    return build_procedural_bundle(tier, g, fps=fps, tex_res=cfg.texture_res(tier), grid_res=cfg.grid_res(tier), seed=seed or None)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="NOOSURA 5-tier 3D/4D verified graphics data factory")
    ap.add_argument("--out", default="data/graphics_shards")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--real-dir", default="")
    a = ap.parse_args()
    report = generate_graphics_dataset(a.n, a.out, real_paths=discover_real_assets(a.real_dir) if a.real_dir else None, num_workers=a.workers, seed=a.seed,
                                       tiny_local=True if a.tiny else None)
    print(json.dumps(report.to_dict(), indent=2, default=_json_default))


__all__ = [
    "AeroWind", "DifferentiableCSG", "FactoryConfig", "FactoryReport", "GENOME_DIM", "GENOME_NAMES", "GenomeView", "GraphicsDataFactory",
    "GraphicsFactoryError", "MOTION_BRICKS", "MinHash3D", "R2Uploader", "RigSpec", "ShardWriter", "SpringChain", "TIER_SPECS", "TierSpec",
    "TieredCandidateGenerator", "build_procedural_bundle", "build_real_bundle", "build_sample", "discover_real_assets", "generate_graphics_dataset",
    "load_shard_sample", "marching_tets", "read_shard_index", "synthesize_motion", "synthesize_pbr",
]

if __name__ == "__main__":
    main()
