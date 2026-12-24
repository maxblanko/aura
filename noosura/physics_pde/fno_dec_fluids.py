"""3D FNO/PINN incompressible aerodynamics and Discrete Exterior Calculus fluid transport on triangle meshes."""
from __future__ import annotations

import importlib
import itertools
import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "AeroConfig", "FluidState", "SurfaceLoads", "SpectralGrid", "SpectralConv3d", "FNO3d",
    "NavierStokesAerodynamicsSolver", "DECConfig", "HodgeDecomposition", "DiscreteExteriorCalculusEngine",
    "vertex_area_normals", "guarded_batch", "release_memory", "fluids_backends", "FRAME_RATE",
]

FRAME_RATE = 360.0
VRAM_GUARD_BYTES = 8 * 1024 ** 3


def _load(modules: Sequence[str], names: Sequence[str]) -> Dict[str, Callable]:
    """Import optional native symbols from the first module exposing all of them."""
    for mod in modules:
        try:
            m = importlib.import_module(mod)
            return {n: getattr(m, n) for n in names}
        except Exception:
            continue
    return {}


_TRITON_MODS = ("noosura.native_triton.fused_sheaf_pde_kernels", "noosura.native_triton")
_NATIVE = _load(_TRITON_MODS, ("build_dec_operators", "dec_diffuse", "dec_stable_timestep"))
_RELEASE = _load(_TRITON_MODS, ("release_vram",))
_STATUS = _load(_TRITON_MODS, ("triton_status",))
_ACCEL = _load(("noosura.geometry.native_accelerator",), ("get_accelerator",))


def _negotiate_dtype(device) -> torch.dtype:
    """bfloat16 on Ampere+, float16 on Turing/Volta, float32 on CPU/MPS."""
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu") if (device is None or str(device).strip().lower() in ("", "auto")) else torch.device(device)
    if d.type != "cuda" or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(d)
    return torch.bfloat16 if major >= 8 else torch.float16


def _autocast(device, enabled: bool = True):
    """Autocast context in the negotiated precision on CUDA, a no-op elsewhere."""
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu") if (device is None or str(device).strip().lower() in ("", "auto")) else torch.device(device)
    if d.type != "cuda" or not torch.cuda.is_available():
        return nullcontext()
    return torch.autocast("cuda", dtype=_negotiate_dtype(d), enabled=enabled)


def guarded_batch(requested: int, device=None) -> int:
    """Scale a batch size down proportionally when free VRAM is below 8 GB."""
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu") if (device is None or str(device).strip().lower() in ("", "auto")) else torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = max(1, int(requested))
    if d.type != "cuda" or not torch.cuda.is_available():
        return n
    free, _ = torch.cuda.mem_get_info(d)
    return n if free >= VRAM_GUARD_BYTES else max(1, int(n * free / VRAM_GUARD_BYTES))


def release_memory(device=None) -> None:
    """Free cached CUDA blocks (torch and the Triton runtime) after a job."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if _RELEASE:
        try:
            _RELEASE["release_vram"](device)
        except Exception:
            return


def fluids_backends() -> Dict[str, object]:
    """Report native Triton / accelerator availability for the fluid stack."""
    out: Dict[str, object] = {"dec_native": bool(_NATIVE), "accelerator": bool(_ACCEL), "cuda": torch.cuda.is_available()}
    if _STATUS:
        try:
            out["triton"] = _STATUS["triton_status"]()
        except Exception as exc:
            out["triton"] = f"error: {exc}"
    if _ACCEL:
        try:
            out["accelerator_report"] = _ACCEL["get_accelerator"]("cuda" if torch.cuda.is_available() else "cpu", False).report()
        except Exception as exc:
            out["accelerator_report"] = f"error: {exc}"
    return out


def vertex_area_normals(pos: torch.Tensor, faces: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """pos [B,V,3], faces [F,3] -> (unit vertex normals [B,V,3], barycentric vertex areas [B,V])."""
    t = pos[:, faces]
    fn = 0.5 * torch.cross(t[:, :, 1] - t[:, :, 0], t[:, :, 2] - t[:, :, 0], dim=-1)
    B = pos.shape[0]
    idx = faces.reshape(-1)
    nv = pos.new_zeros(pos.shape).index_add_(1, idx, (fn / 3)[:, :, None, :].expand(-1, -1, 3, -1).reshape(B, -1, 3))
    av = pos.new_zeros(pos.shape[:2]).index_add_(1, idx, (fn.norm(dim=-1) / 3)[:, :, None].expand(-1, -1, 3).reshape(B, -1))
    return nv / nv.norm(dim=-1, keepdim=True).clamp_min(1e-12), av


# --------------------------------------------------------------------------------------------------
# Spectral machinery
# --------------------------------------------------------------------------------------------------
class SpectralGrid:
    """Cached wavenumbers, 2/3 de-aliasing mask and spectral operators on a periodic box."""

    def __init__(self, shape: Sequence[int], lengths: Sequence[float], device="cpu"):
        self.shape = tuple(int(n) for n in shape)
        self.lengths = tuple(float(l) for l in lengths)
        self.spacing = tuple(l / n for l, n in zip(self.lengths, self.shape))
        X, Y, Z = self.shape
        ks = [torch.fft.fftfreq(n, d=h) * 2 * math.pi for n, h in zip((X, Y), self.spacing[:2])]
        ks.append(torch.fft.rfftfreq(Z, d=self.spacing[2]) * 2 * math.pi)
        keep = [(km.abs() <= (2.0 / 3.0) * math.pi / h).float() for km, h in zip(ks, self.spacing)]
        for k, n in zip(ks, self.shape):
            if n % 2 == 0:
                k[n // 2] = 0.0
        self.k = torch.stack(torch.meshgrid(*ks, indexing="ij")).to(device)
        self.k2 = (self.k ** 2).sum(0)
        self.inv_k2 = torch.where(self.k2 > 0, 1.0 / self.k2.clamp_min(1e-30), torch.zeros_like(self.k2))
        self.dealias = (keep[0][:, None, None] * keep[1][None, :, None] * keep[2][None, None, :]).to(device)
        self.dV = math.prod(self.spacing)

    def fwd(self, f: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfftn(f, dim=(-3, -2, -1))

    def inv(self, fh: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfftn(fh, s=self.shape, dim=(-3, -2, -1))

    def project(self, uh: torch.Tensor) -> torch.Tensor:
        """Leray projection onto divergence-free fields: u - k (k.u)/|k|^2."""
        return uh - self.k * ((self.k * uh).sum(-4, keepdim=True) * self.inv_k2)

    def curl_hat(self, uh: torch.Tensor) -> torch.Tensor:
        kx, ky, kz = self.k
        ux, uy, uz = uh.unbind(-4)
        return 1j * torch.stack([ky * uz - kz * uy, kz * ux - kx * uz, kx * uy - ky * ux], dim=-4)

    def div_hat(self, uh: torch.Tensor) -> torch.Tensor:
        return 1j * (self.k * uh).sum(-4, keepdim=True)

    def grad_hat(self, fh: torch.Tensor) -> torch.Tensor:
        """Gradient of a scalar spectrum [B,1,X,Y,Zr] -> [B,3,X,Y,Zr]."""
        return 1j * self.k * fh


class SpectralConv3d(nn.Module):
    """Fourier layer: truncated complex multiplication over the four low-frequency corner blocks."""

    def __init__(self, cin: int, cout: int, modes: Sequence[int]):
        super().__init__()
        self.cin, self.cout, self.modes = cin, cout, tuple(int(m) for m in modes)
        self.weight = nn.Parameter(torch.randn(4, cin, cout, *self.modes, 2) / (cin * cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with _autocast(x.device, enabled=False):
            x = x.float()
            B, _, X, Y, Z = x.shape
            xh = torch.fft.rfftn(x, dim=(-3, -2, -1))
            m1, m2, m3 = min(self.modes[0], X // 2), min(self.modes[1], Y // 2), min(self.modes[2], Z // 2 + 1)
            w = torch.view_as_complex(self.weight.float().contiguous())
            out = torch.zeros(B, self.cout, X, Y, Z // 2 + 1, dtype=xh.dtype, device=x.device)
            blocks = [(slice(0, m1), slice(0, m2)), (slice(X - m1, X), slice(0, m2)),
                      (slice(0, m1), slice(Y - m2, Y)), (slice(X - m1, X), slice(Y - m2, Y))]
            for i, (sx, sy) in enumerate(blocks):
                out[:, :, sx, sy, :m3] = torch.einsum("bixyz,ioxyz->boxyz", xh[:, :, sx, sy, :m3], w[i, :, :, :m1, :m2, :m3])
            return torch.fft.irfftn(out, s=(X, Y, Z), dim=(-3, -2, -1))


class FNO3d(nn.Module):
    """3D Fourier Neural Operator: lift -> (spectral + pointwise) x layers -> projection."""

    def __init__(self, in_channels: int, out_channels: int, width: int = 16, modes: Sequence[int] = (6, 6, 6), layers: int = 3):
        super().__init__()
        self.lift = nn.Conv3d(in_channels, width, 1)
        self.spec = nn.ModuleList(SpectralConv3d(width, width, modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv3d(width, 2 * width, 1), nn.GELU(), nn.Conv3d(2 * width, out_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for s, w in zip(self.spec, self.skip):
            h = F.gelu(s(h) + w(h))
        return self.proj(h)


# --------------------------------------------------------------------------------------------------
# Navier-Stokes aerodynamics
# --------------------------------------------------------------------------------------------------
@dataclass
class AeroConfig:
    grid: Tuple[int, int, int] = (32, 32, 32)
    lengths: Tuple[float, float, float] = (4.0, 4.0, 4.0)
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    viscosity: float = 2e-3
    density: float = 1.225
    fps: float = FRAME_RATE
    cfl: float = 0.4
    max_substeps: int = 16
    eta: float = 1e-3
    sponge_width: float = 0.15
    sponge_strength: float = 20.0
    wind: Tuple[float, float, float] = (8.0, 0.0, 0.0)
    width: int = 16
    modes: Tuple[int, int, int] = (6, 6, 6)
    layers: int = 3
    correction_gain: float = 1e-2
    w_momentum: float = 1.0
    w_div: float = 1.0
    w_slip: float = 1.0
    seed: int = 0
    device: Optional[str] = None

    @classmethod
    def tiny_local(cls, **kw) -> "AeroConfig":
        return cls(**{**dict(grid=(16, 16, 16), width=8, modes=(4, 4, 4), layers=2), **kw})


@dataclass
class FluidState:
    velocity: torch.Tensor
    pressure: torch.Tensor
    vorticity: Optional[torch.Tensor]
    body_force: torch.Tensor
    substeps: int = 1
    time: float = 0.0


@dataclass
class SurfaceLoads:
    force: torch.Tensor
    pressure_jump: torch.Tensor
    area: torch.Tensor
    relative_velocity: torch.Tensor


class NavierStokesAerodynamicsSolver(nn.Module):
    """Pseudo-spectral Brinkman-penalized Navier-Stokes with an FNO divergence-free closure and PINN residual losses."""

    def __init__(self, config: Optional[AeroConfig] = None, **overrides):
        super().__init__()
        cfg = config or AeroConfig()
        self.cfg = cfg = replace(cfg, **overrides) if overrides else cfg
        self.dev = torch.device(cfg.device) if (cfg.device and str(cfg.device).strip().lower() not in ("", "auto")) else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_dtype = _negotiate_dtype(self.dev)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.fno = FNO3d(8, 3, cfg.width, cfg.modes, cfg.layers)
        self.gain = nn.Parameter(torch.tensor(float(cfg.correction_gain)))
        self.grid = SpectralGrid(cfg.grid, cfg.lengths, self.dev)
        wind = torch.tensor(cfg.wind, dtype=torch.float32, device=self.dev)
        self.uref = max(float(wind.norm()), 1.0)
        self.register_buffer("wind", wind.view(1, 3, 1, 1, 1), persistent=False)
        axis = int(wind.abs().argmax())
        n_ax = cfg.grid[axis]
        x = (torch.arange(n_ax, device=self.dev, dtype=torch.float32) + 0.5) / n_ax
        ramp = cfg.sponge_strength * (1 - torch.minimum(x, 1 - x) / max(cfg.sponge_width, 1e-6)).clamp(0, 1) ** 2
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = n_ax
        self.register_buffer("sponge", ramp.view(shape), persistent=False)
        coords = torch.stack(torch.meshgrid(*[(torch.arange(n, device=self.dev, dtype=torch.float32) + 0.5) / n for n in cfg.grid], indexing="ij"))
        self.register_buffer("coords", coords[None], persistent=False)
        self.to(self.dev)

    # ---- physics ----
    def _nonlinear(self, uh: torch.Tensor) -> torch.Tensor:
        """De-aliased rotational convection u x omega (gradient part is absorbed by the pressure)."""
        g = self.grid
        return g.dealias * g.fwd(torch.cross(g.inv(uh), g.inv(g.curl_hat(uh)), dim=1))

    def physics_step(self, u, mask, dt: float, body_u=None, forcing=None, sponge: bool = True):
        """Integrating-factor Heun + implicit Brinkman/sponge + Leray projection -> (velocity, static pressure, body force [B,3])."""
        g, cfg = self.grid, self.cfg
        uh = g.project(g.fwd(u))
        fac = torch.exp(-cfg.viscosity * g.k2 * dt)
        k1 = self._nonlinear(uh)
        k2 = self._nonlinear(g.project(fac * (uh + dt * k1)))
        us = g.inv(fac * uh + 0.5 * dt * (fac * k1 + k2))
        if forcing is not None:
            us = us + dt * forcing
        ub = torch.zeros_like(u) if body_u is None else body_u
        pen = mask / cfg.eta
        spo = self.sponge if sponge else torch.zeros_like(self.sponge)
        us = (us + dt * (pen * ub + spo * self.wind)) / (1 + dt * (pen + spo))
        ush = g.fwd(us)
        phi = g.inv(-g.div_hat(ush) * g.inv_k2)
        un = g.inv(g.project(ush))
        p = cfg.density / dt * phi - 0.5 * cfg.density * (un ** 2).sum(1, keepdim=True)
        force = cfg.density * (pen * (un - ub)).sum(dim=(2, 3, 4)) * g.dV
        return un, p, force

    def forward(self, u, mask, dt: float, body_u=None, forcing=None, correct: bool = True, diagnostics: bool = True) -> FluidState:
        """One learned step: physics step + gain * curl(FNO(.)) closure (exactly divergence-free)."""
        g = self.grid
        u, mask = u.to(self.dev, torch.float32), mask.to(self.dev, torch.float32)
        un, p, force = self.physics_step(u, mask, dt, body_u, forcing)
        if correct:
            feat = torch.cat([un / self.uref, mask, self.coords.expand(un.shape[0], -1, -1, -1, -1), torch.full_like(mask, dt * self.cfg.fps)], 1)
            with _autocast(self.dev):
                psi = self.fno(feat)
            un = un + self.gain * self.uref * g.inv(g.dealias * g.curl_hat(g.fwd(psi.float())))
        vort = g.inv(g.curl_hat(g.fwd(un))) if diagnostics else None
        return FluidState(un, p, vort, force)

    def substeps_for(self, u: torch.Tensor) -> int:
        """Substep count keeping the advective CFL number below cfg.cfl at the 360 fps frame rate."""
        sp = torch.tensor(self.grid.spacing, device=u.device, dtype=u.dtype).view(1, 3, 1, 1, 1)
        rate = float((u.abs() / sp).amax(dim=(0, 2, 3, 4)).sum())
        return int(min(self.cfg.max_substeps, max(1, math.ceil(rate / (self.cfg.cfl * self.cfg.fps)))))

    @torch.no_grad()
    def advance_frame(self, u, mask, body_u=None, forcing=None, correct: bool = True, time: float = 0.0) -> FluidState:
        """Advance exactly one 1/fps frame with adaptive CFL substepping."""
        u = u.to(self.dev, torch.float32)
        n = self.substeps_for(u)
        dt = 1.0 / (self.cfg.fps * n)
        st = None
        for i in range(n):
            st = self.forward(u, mask, dt, body_u, forcing, correct, diagnostics=(i == n - 1))
            u = st.velocity
        st.substeps, st.time = n, time + n * dt
        return st

    @torch.no_grad()
    def rollout(self, u0, mask, frames: int, mask_fn: Optional[Callable[[int], Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None, correct: bool = True):
        """Real-time rollout; mask_fn(frame) -> (mask, body_velocity) supports deforming capes/hair/wings."""
        u, t, out = u0, 0.0, []
        for i in range(frames):
            m, bu = mask_fn(i) if mask_fn else (mask, None)
            st = self.advance_frame(u, m, bu, None, correct, t)
            u, t = st.velocity, st.time
            out.append(st)
        release_memory(self.dev)
        return out

    def uniform_flow(self, batch: int = 1) -> torch.Tensor:
        return self.wind.expand(batch, -1, *self.cfg.grid).clone()

    def pressure_gradient(self, state: FluidState) -> torch.Tensor:
        g = self.grid
        return g.inv(g.grad_hat(g.fwd(state.pressure)))

    # ---- PINN ----
    def pinn_residual(self, u0, state: FluidState, mask, dt: float, body_u=None) -> Dict[str, torch.Tensor]:
        """Momentum (rotational form), continuity and no-slip residuals of a predicted step."""
        g, cfg = self.grid, self.cfg
        u1 = state.velocity
        um = 0.5 * (u0 + u1)
        umh = g.fwd(um)
        ub = torch.zeros_like(um) if body_u is None else body_u
        bern = state.pressure / cfg.density + 0.5 * (um ** 2).sum(1, keepdim=True)
        forcing = mask / cfg.eta * (ub - um) + self.sponge * (self.wind - um)
        res = (u1 - u0) / dt - torch.cross(um, g.inv(g.curl_hat(umh)), dim=1) + g.inv(g.grad_hat(g.fwd(bern))) \
            - cfg.viscosity * g.inv(-g.k2 * umh) - forcing
        return {"momentum": res, "divergence": g.inv(g.div_hat(g.fwd(u1))), "no_slip": mask * (u1 - ub)}

    def pinn_loss(self, u0, state: FluidState, mask, dt: float, body_u=None):
        """Weighted, non-dimensional PINN loss -> (total, parts)."""
        r = self.pinn_residual(u0, state, mask, dt, body_u)
        cfg, s, h = self.cfg, self.uref, sum(self.grid.spacing) / 3
        parts = {"momentum": cfg.w_momentum * ((r["momentum"] * (1 - mask) * dt / s) ** 2).mean(),
                 "divergence": cfg.w_div * ((r["divergence"] * h / s) ** 2).mean(),
                 "no_slip": cfg.w_slip * ((r["no_slip"] / s) ** 2).mean()}
        return sum(parts.values()), parts

    def make_scaler(self):
        """GradScaler enabled only for float16 (T4/V100) training."""
        return torch.amp.GradScaler("cuda", enabled=self.dev.type == "cuda" and self.amp_dtype == torch.float16)

    def training_step(self, u0, mask, dt: float, body_u=None, optimizer=None, scaler=None, refine: int = 4) -> Dict[str, float]:
        """Distil `refine` fine physics substeps into one FNO step, plus PINN residuals."""
        u0, mask = u0.to(self.dev, torch.float32), mask.to(self.dev, torch.float32)
        with torch.no_grad():
            ref = u0
            for _ in range(refine):
                ref = self.physics_step(ref, mask, dt / refine, body_u)[0]
        st = self.forward(u0, mask, dt, body_u, diagnostics=False)
        data = ((st.velocity - ref) / self.uref).pow(2).mean()
        phys, parts = self.pinn_loss(u0, st, mask, dt, body_u)
        loss = data + phys
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        return {"loss": float(loss.detach()), "data": float(data.detach()), **{k: float(v.detach()) for k, v in parts.items()}}

    # ---- geometry coupling ----
    def voxelize(self, vertices, faces, velocities=None, thickness: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Splat triangle samples of capes/hair/wings into a solid mask [B,1,X,Y,Z] and body velocity [B,3,X,Y,Z]."""
        cfg, X, Y, Z = self.cfg, *self.cfg.grid
        verts = torch.as_tensor(vertices, dtype=torch.float32, device=self.dev)
        verts = verts[None] if verts.dim() == 2 else verts
        fc = torch.as_tensor(faces, dtype=torch.long, device=self.dev)
        B = verts.shape[0]
        tri = verts[:, fc]
        n = int(min(24, max(1, math.ceil(float((tri - tri.roll(-1, 2)).norm(dim=-1).max()) / (0.5 * min(self.grid.spacing))))))
        ij = torch.stack(torch.meshgrid(torch.arange(n + 1), torch.arange(n + 1), indexing="ij"), -1).reshape(-1, 2)
        ij = ij[ij.sum(-1) <= n].to(self.dev, torch.float32) / n
        bary = torch.cat([1 - ij.sum(-1, keepdim=True), ij], -1)
        pts = torch.einsum("sk,bfkc->bfsc", bary, tri).reshape(B, -1, 3)
        vel = None
        if velocities is not None:
            vt = torch.as_tensor(velocities, dtype=torch.float32, device=self.dev)
            vt = (vt[None] if vt.dim() == 2 else vt).expand(B, -1, -1)
            vel = torch.einsum("sk,bfkc->bfsc", bary, vt[:, fc]).reshape(B, -1, 3)
        origin = torch.tensor(cfg.origin, device=self.dev)
        shp = torch.tensor(cfg.grid, device=self.dev)
        gpos = (pts - origin) / torch.tensor(self.grid.spacing, device=self.dev) - 0.5
        base = gpos.floor()
        frac, base = gpos - base, base.long()
        dens, mom = pts.new_zeros(B, X * Y * Z), pts.new_zeros(B, 3, X * Y * Z)
        for corner in itertools.product((0, 1), repeat=3):
            off = torch.tensor(corner, device=self.dev)
            idx = base + off
            w = torch.where(off.bool(), frac, 1 - frac).prod(-1) * ((idx >= 0) & (idx < shp)).all(-1)
            idx = torch.minimum(idx.clamp_min(0), shp - 1)
            lin = (idx[..., 0] * Y + idx[..., 1]) * Z + idx[..., 2]
            dens.scatter_add_(1, lin, w)
            if vel is not None:
                mom.scatter_add_(2, lin[:, None].expand(-1, 3, -1), vel.transpose(1, 2) * w[:, None])
        thickness = max(0, int(round(float(thickness))))
        k = 2 * thickness + 1
        dg =F.avg_pool3d(dens.view(B, 1, X, Y, Z), k, 1, thickness)
        mask = (dg > 1e-6).float()
        return mask, F.avg_pool3d(mom.view(B, 3, X, Y, Z), k, 1, thickness) / dg.clamp_min(1e-12) * mask

    def sample(self, field: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Trilinear sample of field [B,C,X,Y,Z] at world points [B,N,3] -> [B,N,C]."""
        origin = torch.tensor(self.cfg.origin, device=points.device, dtype=points.dtype)
        size = torch.tensor(self.cfg.lengths, device=points.device, dtype=points.dtype)
        g = (2 * (points - origin) / size - 1).flip(-1)[:, :, None, None, :]
        out = F.grid_sample(field, g, mode="bilinear", padding_mode="border", align_corners=False)
        return out[..., 0, 0].transpose(1, 2)

    def surface_loads(self, state: FluidState, positions, faces, velocities=None, skin_friction: float = 0.01,
                      engine: Optional["DiscreteExteriorCalculusEngine"] = None, smooth_time: float = 0.0) -> SurfaceLoads:
        """Two-sided pressure-jump + skin-friction forces per vertex, optionally DEC flux-smoothed with exact force conservation."""
        B = state.velocity.shape[0]
        pos = torch.as_tensor(positions, dtype=torch.float32, device=self.dev)
        pos = (pos[None] if pos.dim() == 2 else pos).expand(B, -1, -1).contiguous()
        fc = torch.as_tensor(faces, dtype=torch.long, device=self.dev)
        n, area = vertex_area_normals(pos, fc)
        off = 1.5 * min(self.grid.spacing) * n
        dp = self.sample(state.pressure, pos + off) - self.sample(state.pressure, pos - off)
        rel = self.sample(state.velocity, pos)
        if velocities is not None:
            rel = rel - torch.as_tensor(velocities, dtype=torch.float32, device=self.dev)
        tang = rel - (rel * n).sum(-1, keepdim=True) * n
        a = area[..., None]
        force = -dp * a * n + 0.5 * self.cfg.density * skin_friction * a * tang.norm(dim=-1, keepdim=True) * tang
        if engine is not None and smooth_time > 0:
            w = engine.star0.to(device=force.device, dtype=force.dtype)
            dens = (force / w[None, :, None]).permute(1, 0, 2).reshape(w.numel(), -1)
            dens = engine.flux_diffuse(dens.to(engine.dev, engine.dtype), smooth_time).to(force.device, force.dtype)
            force = dens.reshape(w.numel(), B, 3).permute(1, 0, 2) * w[None, :, None]
        return SurfaceLoads(force, dp.squeeze(-1), area, rel)

    def release(self) -> None:
        release_memory(self.dev)

    @torch.no_grad()
    def certify(self) -> Dict[str, float]:
        """Taylor-Green decay, divergence, drag sign and no-slip checks on a deterministic fixture."""
        cfg, g = self.cfg, self.grid
        L = cfg.lengths
        kx, ky = 2 * math.pi / L[0], 2 * math.pi / L[1]
        x, y = self.coords[:, 0] * L[0], self.coords[:, 1] * L[1]
        u0 = torch.zeros_like(self.coords)
        u0[:, 0] = ky * torch.sin(kx * x) * torch.cos(ky * y)
        u0[:, 1] = -kx * torch.cos(kx * x) * torch.sin(ky * y)
        dt, steps, u = 1.0 / cfg.fps, 8, u0
        zero = torch.zeros_like(self.coords[:, :1])
        for _ in range(steps):
            u = self.physics_step(u, zero, dt, sponge=False)[0]
        decay = math.exp(-cfg.viscosity * (kx ** 2 + ky ** 2) * steps * dt)
        tg = float((u - decay * u0).norm() / u0.norm())
        sphere = (((self.coords - 0.5) * torch.tensor(L, device=self.dev).view(1, 3, 1, 1, 1)).norm(dim=1, keepdim=True) < 0.15 * min(L)).float()
        st = None
        v = self.uniform_flow()
        for i in range(2):
            st = self.advance_frame(v, sphere, correct=True, time=0.0 if st is None else st.time)
            v = st.velocity
        div = g.inv(g.div_hat(g.fwd(v))).abs().max()
        wdir = self.wind / self.wind.norm().clamp_min(1e-12)
        return {
            "taylor_green_rel_error": tg,
            "divergence_rel": float(div * min(g.spacing) / self.uref),
            "drag_along_wind": float((st.body_force * wdir.view(1, 3)).sum(-1).mean()),
            "penetration_rel": float((sphere * v).abs().max() / self.uref),
            "substeps": float(st.substeps),
            "finite": float(bool(torch.isfinite(v).all() and torch.isfinite(st.pressure).all())),
        }


# --------------------------------------------------------------------------------------------------
# Discrete Exterior Calculus
# --------------------------------------------------------------------------------------------------
def _cg(apply: Callable[[torch.Tensor], torch.Tensor], b: torch.Tensor, w: torch.Tensor, tol: float, max_iter: int) -> torch.Tensor:
    """Weighted conjugate gradient for self-adjoint PSD systems (consistent RHS); columns are independent."""
    wv = w.view(-1, *([1] * (b.dim() - 1)))
    tiny = torch.finfo(b.dtype).tiny

    def dot(a, c):
        return (wv * a * c).sum(0)

    x, r = torch.zeros_like(b), b.clone()
    p, rs = r.clone(), dot(r, r)
    thresh = tol * tol * dot(b, b).clamp_min(tiny)
    for _ in range(max_iter):
        if bool((rs <= thresh).all()):
            break
        Ap = apply(p)
        alpha = rs / dot(p, Ap).clamp_min(tiny)
        x, r = x + alpha * p, r - alpha * Ap
        rs_new = dot(r, r)
        p = r + (rs_new / rs.clamp_min(tiny)) * p
        rs = rs_new
    return x


@dataclass
class DECConfig:
    hodge: str = "cotan"
    dtype: torch.dtype = torch.float64
    eps: float = 1e-12
    clamp_negative: bool = True
    cg_tol: float = 1e-10
    cg_max_iter: int = 4000
    conductivity: float = 1.0
    safety: float = 0.9
    force_fallback: bool = False
    device: Optional[str] = None


@dataclass
class HodgeDecomposition:
    exact: torch.Tensor
    coexact: torch.Tensor
    harmonic: torch.Tensor
    potential: torch.Tensor
    stream: torch.Tensor


class DiscreteExteriorCalculusEngine:
    """Simplicial DEC: d0/d1, diagonal Hodge stars, adjoint codifferentials, Hodge-Helmholtz and conservative flux transport."""

    def __init__(self, vertices, faces, config: Optional[DECConfig] = None, **overrides):
        cfg = config or DECConfig()
        self.cfg = cfg = replace(cfg, **overrides) if overrides else cfg
        self.dev = torch.device(cfg.device) if (cfg.device and str(cfg.device).strip().lower() not in ("", "auto")) else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = cfg.dtype
        f = torch.as_tensor(faces, dtype=torch.long, device=self.dev)
        v0 = torch.as_tensor(vertices, dtype=self.dtype, device=self.dev)
        if f.dim() != 2 or f.shape[1] != 3 or v0.dim() != 2 or v0.shape[1] != 3:
            raise ValueError("vertices must be [V,3] and faces [F,3]")
        if f.numel() == 0 or int(f.min()) < 0 or int(f.max()) >= v0.shape[0]:
            raise ValueError("faces empty or index out of range")
        self.faces, self.V, self.F = f, v0.shape[0], f.shape[0]
        pairs = torch.stack([f, f.roll(-1, 1)], -1)
        uk, inv = torch.unique((pairs.min(-1).values * self.V + pairs.max(-1).values).reshape(-1), return_inverse=True)
        self.fe_edge = inv.view(self.F, 3)
        self.edge_src, self.edge_dst, self.E = uk // self.V, uk % self.V, uk.numel()
        self.fe_sign = (pairs[..., 0] < pairs[..., 1]).to(self.dtype) * 2 - 1
        self.boundary_edges = torch.bincount(inv, minlength=self.E) == 1
        self.native, self.backend = None, "fallback"
        self.rebuild(v0)

    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=self.dtype, device=self.dev)

    @staticmethod
    def _bc(s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return s.view(-1, *([1] * (x.dim() - 1)))

    def rebuild(self, vertices) -> None:
        """Recompute geometry-dependent Hodge stars (and native Triton DEC operators) for new vertex positions."""
        cfg, f = self.cfg, self.faces
        v = self._t(vertices)
        if tuple(v.shape) != (self.V, 3):
            raise ValueError("vertex count must match the engine topology")
        tri = v[f]
        cr = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        twice = cr.norm(dim=-1).clamp_min(cfg.eps)
        area = 0.5 * twice
        p0, p1, po = tri, tri.roll(-1, 1), tri.roll(-2, 1)
        if cfg.hodge == "cotan":
            w = 0.5 * ((p0 - po) * (p1 - po)).sum(-1) / twice[:, None]
        elif cfg.hodge == "barycentric":
            w = (po - 0.5 * (p0 + p1)).norm(dim=-1) / (3 * (p1 - p0).norm(dim=-1).clamp_min(cfg.eps))
        else:
            raise ValueError("hodge must be 'cotan' or 'barycentric'")
        s1 = v.new_zeros(self.E).index_add_(0, self.fe_edge.reshape(-1), w.reshape(-1))
        s0 = v.new_zeros(self.V).index_add_(0, f.reshape(-1), (area / 3).repeat_interleave(3))
        self.vertices, self._tri, self.area, self.face_normal = v, tri, area, cr / twice[:, None]
        self.star0, self.star1, self.star2 = s0.clamp_min(cfg.eps), (s1.clamp_min(cfg.eps) if cfg.clamp_negative else s1), 1.0 / area
        self.native, self.backend = None, "fallback"
        if _NATIVE and not cfg.force_fallback:
            try:
                self.native = _NATIVE["build_dec_operators"](v, f, eps=cfg.eps)
                self.backend = "native"
            except Exception:
                self.native = None

    # ---- operators ----
    def d(self, x, k: int) -> torch.Tensor:
        """Exterior derivative d0: [V,...]->[E,...], d1: [E,...]->[F,...] (d1 d0 = 0 exactly)."""
        x = self._t(x)
        if k == 0:
            return x[self.edge_dst] - x[self.edge_src]
        if k == 1:
            return (x[self.fe_edge] * self.fe_sign.view(self.F, 3, *([1] * (x.dim() - 1)))).sum(1)
        raise ValueError("k must be 0 or 1")

    def _d0t(self, w: torch.Tensor) -> torch.Tensor:
        return w.new_zeros(self.V, *w.shape[1:]).index_add_(0, self.edge_dst, w).index_add_(0, self.edge_src, -w)

    def _d1t(self, g: torch.Tensor) -> torch.Tensor:
        sg = self.fe_sign.view(self.F, 3, *([1] * (g.dim() - 1)))
        return g.new_zeros(self.E, *g.shape[1:]).index_add_(0, self.fe_edge.reshape(-1), (sg * g[:, None]).reshape(-1, *g.shape[1:]))

    def star(self, x, k: int, inverse: bool = False) -> torch.Tensor:
        """Diagonal Hodge star on k-cochains (k=0 vertex dual area, k=1 dual/primal edge ratio, k=2 inverse face area)."""
        x = self._t(x)
        s = (self.star0, self.star1, self.star2)[k]
        return x * self._bc(1.0 / s if inverse else s, x)

    def delta(self, x, k: int) -> torch.Tensor:
        """Codifferential as the exact adjoint of d under the star inner products: *^-1 d^T *."""
        x = self._t(x)
        if k == 1:
            return self.star(self._d0t(self.star(x, 1)), 0, inverse=True)
        if k == 2:
            return self.star(self._d1t(self.star(x, 2)), 1, inverse=True)
        raise ValueError("k must be 1 or 2")

    def laplace(self, x, k: int) -> torch.Tensor:
        """Hodge-de Rham Laplacian d delta + delta d (positive semi-definite)."""
        x = self._t(x)
        if k == 0:
            return self.delta(self.d(x, 0), 1)
        if k == 1:
            return self.d(self.delta(x, 1), 0) + self.delta(self.d(x, 1), 2)
        if k == 2:
            return self.d(self.delta(x, 2), 1)
        raise ValueError("k must be 0, 1 or 2")

    def inner(self, a, b, k: int) -> torch.Tensor:
        """Discrete L2 inner product <a, *b> of k-cochains."""
        return (self._t(a) * self.star(b, k)).sum()

    def wedge01(self, f0, w1) -> torch.Tensor:
        """0-form ^ 1-form: edge value times the endpoint average of f0."""
        f0, w1 = self._t(f0), self._t(w1)
        return w1 * self._bc(0.5 * (f0[self.edge_src] + f0[self.edge_dst]), w1) if f0.dim() == 1 else w1 * 0.5 * (f0[self.edge_src] + f0[self.edge_dst])

    def flat(self, vec) -> torch.Tensor:
        """Vertex vectors [V,3(,C)] -> 1-form [E(,C)] by trapezoid integration along oriented edges."""
        vec = self._t(vec)
        e = self.vertices[self.edge_dst] - self.vertices[self.edge_src]
        return ((0.5 * (vec[self.edge_dst] + vec[self.edge_src])) * e.view(self.E, 3, *([1] * (vec.dim() - 2)))).sum(1)

    def sharp(self, omega) -> torch.Tensor:
        """Whitney interpolation of a 1-form [E(,C)] to per-face tangent vectors [F,3(,C)] at barycentres."""
        om = self._t(omega)
        flat = om.reshape(self.E, -1)
        ow = flat[self.fe_edge] * self.fe_sign[..., None]
        opp = self._tri.roll(-2, 1) - self._tri.roll(-1, 1)
        grad = torch.cross(self.face_normal[:, None].expand(-1, 3, -1), opp, dim=-1) / (2 * self.area)[:, None, None]
        phi = (grad.roll(-1, 1) - grad) / 3
        return torch.einsum("fjc,fjx->fxc", ow, phi).reshape(self.F, 3, *om.shape[1:])

    def sharp_vertices(self, omega) -> torch.Tensor:
        """Area-weighted vertex vectors [V,3(,C)] from a 1-form."""
        vf = self.sharp(omega)
        wf = (self.area / 3).view(-1, *([1] * (vf.dim() - 1))) * vf
        out = wf.new_zeros(self.V, *vf.shape[1:])
        for j in range(3):
            out.index_add_(0, self.faces[:, j], wf)
        return out / self._bc(self.star0, out)

    # ---- solvers ----
    def solve_poisson(self, rhs) -> torch.Tensor:
        """Solve Delta0 u = rhs (rhs must have zero mass)."""
        return _cg(lambda y: self.laplace(y, 0), self._t(rhs), self.star0, self.cfg.cg_tol, self.cfg.cg_max_iter)

    def hodge_decompose(self, omega) -> HodgeDecomposition:
        """omega = d alpha + delta beta + h, mutually orthogonal under the Hodge inner product."""
        om = self._t(omega)
        alpha = self.solve_poisson(self.delta(om, 1))
        beta = _cg(lambda y: self.laplace(y, 2), self.d(om, 1), self.star2, self.cfg.cg_tol, self.cfg.cg_max_iter)
        exact, coexact = self.d(alpha, 0), self.delta(beta, 2)
        return HodgeDecomposition(exact, coexact, om - exact - coexact, alpha, beta)

    def leray(self, omega) -> torch.Tensor:
        """Remove the exact (gradient) part: the discrete incompressible projection of a velocity 1-form."""
        om = self._t(omega)
        return om - self.d(self.solve_poisson(self.delta(om, 1)), 0)

    def heat_flow(self, x, k: int, dt: float) -> torch.Tensor:
        """Implicit Euler Hodge heat flow (I + dt Delta_k)^-1 x; energy-decreasing, harmonic part conserved."""
        return _cg(lambda y: y + dt * self.laplace(y, k), self._t(x), (self.star0, self.star1, self.star2)[k], self.cfg.cg_tol, self.cfg.cg_max_iter)

    def stable_timestep(self, conductivity=None) -> float:
        """Gershgorin explicit-Euler bound for the 0-form flux update."""
        kap = float(torch.as_tensor(self.cfg.conductivity if conductivity is None else conductivity).max())
        row = self.star1.new_zeros(self.V).index_add_(0, self.edge_src, self.star1).index_add_(0, self.edge_dst, self.star1)
        return self.cfg.safety / (kap * float((row / self.star0).max()) + torch.finfo(self.dtype).tiny)

    def flux_diffuse(self, u, dt: float, steps: int = 1, conductivity=None, source=None) -> torch.Tensor:
        """Mass-conserving Hodge flux diffusion on [V(,C)] cochains via native Triton DEC, else exact PyTorch."""
        cfg, u = self.cfg, self._t(u)
        kap = cfg.conductivity if conductivity is None else conductivity
        if self.native is not None and not cfg.force_fallback:
            try:
                ds = float(torch.as_tensor(_NATIVE["dec_stable_timestep"](self.native, kap, cfg.safety)).min())
                n = max(1, math.ceil(dt / ds)) if ds > 0 else 1
                out = _NATIVE["dec_diffuse"](u, self.native, dt=dt / n, steps=n * steps, conductivity=kap, source=source, force_fallback=False)
                self.backend = "native"
                return (out[0] if isinstance(out, tuple) else out).to(u)
            except Exception:
                self.backend = "fallback"
        n = max(1, math.ceil(dt / self.stable_timestep(kap)))
        h, s1 = dt / n, self.star1 * self._t(kap)
        src = None if source is None else self._t(source)
        for _ in range(n * steps):
            u = u - h * self.star(self._d0t(self._bc(s1, u) * self.d(u, 0)), 0, inverse=True)
            if src is not None:
                u = u + h * src
        return u

    # ---- conserved quantities ----
    def mass(self, u) -> torch.Tensor:
        u = self._t(u)
        return (self._bc(self.star0, u) * u).sum(0)

    def linear_momentum(self, velocity, density: float = 1.0) -> torch.Tensor:
        return density * self.mass(velocity)

    def angular_momentum(self, velocity, density: float = 1.0) -> torch.Tensor:
        return density * (self.star0[:, None] * torch.cross(self.vertices, self._t(velocity), dim=-1)).sum(0)

    def dirichlet_energy(self, u) -> torch.Tensor:
        """0.5 <d0 u, d0 u>_1 (non-increasing under flux_diffuse)."""
        du = self.d(u, 0)
        return 0.5 * self.inner(du, du, 1)

    def vorticity(self, velocity_1form) -> torch.Tensor:
        """Circulation 2-form d1 u (exactly zero for exact velocity fields)."""
        return self.d(velocity_1form, 1)

    def certify(self, seed: int = 0) -> Dict[str, float]:
        """Exact-identity and conservation checks (d1 d0, adjointness, Hodge orthogonality, mass, energy, circulation)."""
        gen = torch.Generator().manual_seed(seed)

        def rnd(*s):
            return torch.randn(*s, generator=gen, dtype=self.dtype).to(self.dev)

        f0, w1, w1b, w2 = rnd(self.V), rnd(self.E), rnd(self.E), rnd(self.F)
        eps = torch.finfo(self.dtype).tiny

        def rel(a, b):
            return float((a - b).abs() / (a.abs() + b.abs() + eps))

        out = {"d1d0_max": float(self.d(self.d(f0, 0), 1).abs().max()),
               "adjoint0": rel(self.inner(self.d(f0, 0), w1, 1), self.inner(f0, self.delta(w1, 1), 0)),
               "adjoint1": rel(self.inner(self.d(w1, 1), w2, 2), self.inner(w1, self.delta(w2, 2), 1)),
               "laplace1_symmetry": rel(self.inner(self.laplace(w1, 1), w1b, 1), self.inner(w1, self.laplace(w1b, 1), 1))}
        closed = not bool(self.boundary_edges.any())
        out["stokes_closed"] = float(self.d(w1, 1).sum().abs()) if closed else 0.0
        hd = self.hodge_decompose(w1)
        n2 = lambda x: self.inner(x, x, 1)
        out["hodge_pythagoras"] = rel(n2(w1), n2(hd.exact) + n2(hd.coexact) + n2(hd.harmonic))
        out["harmonic_closed"] = float(self.d(hd.harmonic, 1).abs().max())
        out["harmonic_coclosed"] = float(self.delta(hd.harmonic, 1).abs().max())
        u = rnd(self.V).abs() + 0.1
        un = self.flux_diffuse(u, 5.0 * self.stable_timestep())
        out["mass_drift"] = rel(self.mass(u), self.mass(un))
        out["energy_nonincreasing"] = float(bool(self.dirichlet_energy(un) <= self.dirichlet_energy(u) * (1 + 1e-9)))
        hh = self.hodge_decompose(self.heat_flow(w1, 1, 0.5)).harmonic
        out["harmonic_conserved"] = float((hh - hd.harmonic).abs().max())
        out["heat_energy_nonincreasing"] = float(bool(n2(self.heat_flow(w1, 1, 0.5)) <= n2(w1) * (1 + 1e-9)))
        out["native_star1_rel_err"] = self._native_star_error()
        out["backend_native"] = float(self.native is not None)
        return out

    def _native_star_error(self) -> float:
        """Max relative deviation between this engine's star1 and the native DEC star1 (edges matched by key)."""
        if self.native is None:
            return -1.0
        try:
            a, b = self.native.edge_src.long().cpu(), self.native.edge_dst.long().cpu()
            key = torch.minimum(a, b) * self.V + torch.maximum(a, b)
            order = key.argsort()
            mine = (self.edge_src * self.V + self.edge_dst).cpu()
            if key.numel() != self.E or not torch.equal(key[order], mine):
                return 1.0
            ref = self.star1.cpu()
            got = self.native.star1.detach().to(torch.float64).cpu()[order]
            return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-300))
        except Exception:
            return float("nan")
