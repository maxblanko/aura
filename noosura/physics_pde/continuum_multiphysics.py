"""Cauchy-Born homogenization, Hill muscles and Warp/PyTorch MPM thermo-fracture coupled to aero and DEC at 360 fps."""
import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as TF

from noosura.physics_pde.fno_dec_fluids import (
    FRAME_RATE,
    AeroConfig,
    DECConfig,
    DiscreteExteriorCalculusEngine,
    NavierStokesAerodynamicsSolver,
    release_memory,
    vertex_area_normals,
)

try:
    import warp as wp

    wp.config.quiet = True
    wp.init()
    _WARP = True
except Exception:
    wp = None
    _WARP = False

STEFAN_BOLTZMANN = 5.670374419e-8
_VRAM_GUARD = 8 * 1024 ** 3
_LATTICES = {"sc": (1, 1.0), "bcc": (2, math.sqrt(3.0) / 2.0), "fcc": (4, 1.0 / math.sqrt(2.0))}

if _WARP:

    @wp.func
    def _wp_w(f: float):
        return wp.vec3(0.5 * (1.5 - f) * (1.5 - f), 0.75 - (f - 1.0) * (f - 1.0), 0.5 * (f - 0.5) * (f - 0.5))

    @wp.kernel
    def _wp_p2g(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), m: wp.array(dtype=float),
                aff: wp.array(dtype=wp.mat33), gm: wp.array(dtype=float), gmv: wp.array(dtype=wp.vec3),
                org: wp.vec3, inv_dx: float, dx: float, ny: int, nz: int):
        p = wp.tid()
        xp = x[p]
        r0 = (xp[0] - org[0]) * inv_dx
        r1 = (xp[1] - org[1]) * inv_dx
        r2 = (xp[2] - org[2]) * inv_dx
        b0 = int(wp.floor(r0 - 0.5))
        b1 = int(wp.floor(r1 - 0.5))
        b2 = int(wp.floor(r2 - 0.5))
        f0 = r0 - float(b0)
        f1 = r1 - float(b1)
        f2 = r2 - float(b2)
        w0 = _wp_w(f0)
        w1 = _wp_w(f1)
        w2 = _wp_w(f2)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    w = w0[i] * w1[j] * w2[k]
                    dp = wp.vec3((float(i) - f0) * dx, (float(j) - f1) * dx, (float(k) - f2) * dx)
                    n = ((b0 + i) * ny + (b1 + j)) * nz + (b2 + k)
                    wp.atomic_add(gm, n, w * m[p])
                    wp.atomic_add(gmv, n, w * (m[p] * v[p] + aff[p] * dp))

    @wp.kernel
    def _wp_g2p(x: wp.array(dtype=wp.vec3), gv: wp.array(dtype=wp.vec3), nv: wp.array(dtype=wp.vec3),
                nc: wp.array(dtype=wp.mat33), org: wp.vec3, inv_dx: float, dx: float, ny: int, nz: int):
        p = wp.tid()
        xp = x[p]
        r0 = (xp[0] - org[0]) * inv_dx
        r1 = (xp[1] - org[1]) * inv_dx
        r2 = (xp[2] - org[2]) * inv_dx
        b0 = int(wp.floor(r0 - 0.5))
        b1 = int(wp.floor(r1 - 0.5))
        b2 = int(wp.floor(r2 - 0.5))
        f0 = r0 - float(b0)
        f1 = r1 - float(b1)
        f2 = r2 - float(b2)
        w0 = _wp_w(f0)
        w1 = _wp_w(f1)
        w2 = _wp_w(f2)
        vel = wp.vec3(0.0, 0.0, 0.0)
        cm = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    w = w0[i] * w1[j] * w2[k]
                    dp = wp.vec3((float(i) - f0) * dx, (float(j) - f1) * dx, (float(k) - f2) * dx)
                    g = gv[((b0 + i) * ny + (b1 + j)) * nz + (b2 + k)]
                    vel += w * g
                    cm += wp.outer(g, dp) * (w * 4.0 * inv_dx * inv_dx)
        nv[p] = vel
        nc[p] = cm


def continuum_backends() -> Dict[str, bool]:
    """Report which optional accelerators are importable."""
    return {"warp": _WARP, "warp_cuda": bool(_WARP and torch.cuda.is_available()), "torch": True}


def _vec3(x) -> np.ndarray:
    a = np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, dtype=np.float64).reshape(-1)
    return np.repeat(a, 3) if a.size == 1 else a[:3]


def _neighbors(lattice: str) -> np.ndarray:
    if lattice == "sc":
        v = np.vstack([np.eye(3), -np.eye(3)])
    elif lattice == "bcc":
        v = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    else:
        v = np.array([p for p in itertools.product((-1.0, 0.0, 1.0), repeat=3) if sorted(abs(c) for c in p) == [0.0, 1.0, 1.0]])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ------------------------------------------------------------------ molecular -> macro

@dataclass
class MicroParams:
    """Atomistic inputs: LJ well depth [J], yield stress [Pa], diffusivity [m^2/s], latent heat [J/kg]."""
    lattice: str = "fcc"
    lattice_constant: float = 4.05e-10
    bond_energy: float = 2.6e-20
    atomic_mass: float = 4.48e-26
    yield_stress: float = 2.7e7
    hardening_ratio: float = 0.02
    thermal_diffusivity: float = 9.7e-5
    specific_heat: float = 900.0
    latent_heat_fusion: float = 3.97e5
    melt_temperature: float = 933.0
    reference_temperature: float = 293.15
    emissivity: float = 0.3


@dataclass
class MacroMaterial:
    """Macroscopic elastoplastic, fracture and phase-transition constitutive data (SI units)."""
    density: float
    bulk_modulus: float
    shear_modulus: float
    lame_lambda: float
    young_modulus: float
    poisson_ratio: float
    yield_stress: float
    hardening: float
    specific_heat: float
    thermal_diffusivity: float
    thermal_conductivity: float
    latent_heat: float
    melt_temperature: float
    reference_temperature: float
    emissivity: float
    fracture_stretch: float
    stiffness_voigt: np.ndarray
    liquid_stiffness: np.ndarray

    def enthalpy(self, temperature):
        """Specific enthalpy [J/kg] at the solid side of the melt plateau for T<=Tm, liquid side above."""
        t = torch.as_tensor(temperature)
        return self.specific_heat * t + self.latent_heat * (t > self.melt_temperature).to(t.dtype)

    def temperature_phase(self, h):
        """Enthalpy method: (temperature, liquid_fraction) from specific enthalpy."""
        hs = self.specific_heat * self.melt_temperature
        hl = hs + self.latent_heat
        temp = torch.where(h <= hs, h / self.specific_heat, torch.where(h >= hl, self.melt_temperature + (h - hl) / self.specific_heat, torch.full_like(h, self.melt_temperature)))
        return temp, ((h - hs) / self.latent_heat).clamp(0.0, 1.0)

    def stiffness(self, phi) -> torch.Tensor:
        """Voigt stiffness [...,6,6] blended between the solid Cauchy-Born tensor and the bulk-only liquid tensor."""
        p = torch.as_tensor(phi, dtype=torch.float64)[..., None, None]
        return (1.0 - p) * torch.as_tensor(self.stiffness_voigt) + p * torch.as_tensor(self.liquid_stiffness)

    def rescaled(self, max_modulus: float) -> "MacroMaterial":
        """Cap all moduli (and strengths) so explicit substepping stays inside the 360 fps budget."""
        s = min(1.0, float(max_modulus) / self.young_modulus)
        return replace(self, bulk_modulus=self.bulk_modulus * s, shear_modulus=self.shear_modulus * s, lame_lambda=self.lame_lambda * s,
                       young_modulus=self.young_modulus * s, yield_stress=self.yield_stress * s, hardening=self.hardening * s,
                       stiffness_voigt=self.stiffness_voigt * s, liquid_stiffness=self.liquid_stiffness * s)


class MolecularToMacroHomogenizer:
    """Cauchy-Born closure of a Lennard-Jones lattice into macroscopic elastoplastic and phase-change tensors."""

    def __init__(self, micro: Optional[MicroParams] = None, **overrides):
        self.micro = replace(micro or MicroParams(), **overrides)
        p = self.micro
        if p.lattice not in _LATTICES:
            raise ValueError(f"lattice must be one of {sorted(_LATTICES)}")
        if min(p.lattice_constant, p.bond_energy, p.atomic_mass, p.specific_heat, p.latent_heat_fusion, p.thermal_diffusivity) <= 0.0:
            raise ValueError("micro parameters must be positive")
        if p.melt_temperature <= p.reference_temperature:
            raise ValueError("melt_temperature must exceed reference_temperature")
        self._nb = torch.as_tensor(_neighbors(p.lattice), dtype=torch.float64)
        self._atoms = _LATTICES[p.lattice][0]
        self._cell_volume = p.lattice_constant ** 3 / self._atoms
        self._cache: Optional[MacroMaterial] = None

    def strain_energy(self, e: torch.Tensor) -> torch.Tensor:
        """Cauchy-Born strain energy density [Pa] for engineering Voigt strain e[6] (nearest-neighbour LJ)."""
        z = e[0] * 0.0
        strain = torch.stack([torch.stack([e[0], e[5] / 2, e[4] / 2]), torch.stack([e[5] / 2, e[1], e[3] / 2]), torch.stack([e[4] / 2, e[3] / 2, e[2]])])
        d = (self._nb @ (torch.eye(3, dtype=e.dtype) + strain).T).norm(dim=-1)
        s6 = (2.0 ** (-1.0 / 6.0) / d) ** 6
        return z + 0.5 * (4.0 * self.micro.bond_energy * (s6 * s6 - s6)).sum() / self._cell_volume

    def cauchy_born_stiffness(self) -> np.ndarray:
        """Voigt stiffness C = d2W/dE2 at the stress-free lattice, symmetrized [6,6] Pa."""
        h = torch.autograd.functional.hessian(self.strain_energy, torch.zeros(6, dtype=torch.float64)).numpy()
        return 0.5 * (h + h.T)

    def homogenize(self) -> MacroMaterial:
        """Run the closure and return the macroscopic material."""
        if self._cache is not None:
            return self._cache
        p, c = self.micro, self.cauchy_born_stiffness()
        off = c[0, 1] + c[0, 2] + c[1, 2]
        k = (c[0, 0] + c[1, 1] + c[2, 2] + 2.0 * off) / 9.0
        g = (c[0, 0] + c[1, 1] + c[2, 2] - off + 3.0 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15.0
        if k <= 0.0 or g <= 0.0:
            raise ValueError("lattice is mechanically unstable under the chosen pair potential")
        rho = self._atoms * p.atomic_mass / p.lattice_constant ** 3
        liquid = np.zeros((6, 6))
        liquid[:3, :3] = k
        self._cache = MacroMaterial(
            density=rho, bulk_modulus=k, shear_modulus=g, lame_lambda=k - 2.0 * g / 3.0, young_modulus=9.0 * k * g / (3.0 * k + g),
            poisson_ratio=(3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g)), yield_stress=p.yield_stress, hardening=p.hardening_ratio * g,
            specific_heat=p.specific_heat, thermal_diffusivity=p.thermal_diffusivity, thermal_conductivity=p.thermal_diffusivity * rho * p.specific_heat,
            latent_heat=p.latent_heat_fusion, melt_temperature=p.melt_temperature, reference_temperature=p.reference_temperature,
            emissivity=p.emissivity, fracture_stretch=(13.0 / 7.0) ** (1.0 / 6.0) - 1.0, stiffness_voigt=c, liquid_stiffness=liquid)
        return self._cache

    def certify(self) -> Dict[str, float]:
        """Residual stress, symmetry, positive-definiteness and cubic anisotropy of the closure."""
        c = self.cauchy_born_stiffness()
        grad = torch.autograd.functional.jacobian(self.strain_energy, torch.zeros(6, dtype=torch.float64)).abs().max().item()
        return {"cb_residual_stress": grad / max(abs(c[0, 0]), 1e-30), "cb_symmetry_error": float(np.abs(c - c.T).max() / max(np.abs(c).max(), 1e-30)),
                "cb_min_eigenvalue": float(np.linalg.eigvalsh(c).min()), "cb_zener_ratio": float(2.0 * c[3, 3] / max(c[0, 0] - c[0, 1], 1e-30))}


# ------------------------------------------------------------------ Hill-type muscles

@dataclass
class MuscleState:
    """Per-step musculotendon kinematics, forces and the end-point loads to apply to the continuum."""
    force: torch.Tensor
    activation: torch.Tensor
    fiber_length: torch.Tensor
    length: torch.Tensor
    velocity: torch.Tensor
    direction: torch.Tensor
    points: torch.Tensor
    forces: torch.Tensor


class HillMuscleSystem:
    """Thelen-type Hill muscles (rigid tendon, constant-thickness pennation) with first-order activation dynamics."""

    def __init__(self, params: torch.Tensor, *, v_max: float = 10.0, tau_act: float = 0.015, tau_deact: float = 0.05,
                 gamma: float = 0.45, k_pe: float = 4.0, e0: float = 0.6, gain: float = 1.0):
        params = torch.as_tensor(params, dtype=torch.float32)
        if params.ndim != 2 or params.shape[1] != 6:
            raise ValueError("muscle_params must have shape [M,6]: f_max,l_opt,l_slack,pennation,activation,radius")
        self.f_max, self.l_opt, self.l_slack, self.penn, self.a0, self.radius = params.unbind(-1)
        self.a = self.a0.clone()
        self.v_max, self.tau_act, self.tau_deact, self.gamma, self.k_pe, self.e0, self.gain = v_max, tau_act, tau_deact, gamma, k_pe, e0, gain

    def activate(self, excitation, dt: float) -> torch.Tensor:
        """Advance activation toward excitation with Thelen's state-dependent time constants."""
        u = self.a0 if excitation is None else torch.as_tensor(excitation, dtype=self.a.dtype, device=self.a.device).clamp(0.0, 1.0).expand_as(self.a)
        s = 0.5 + 1.5 * self.a
        tau = torch.where(u > self.a, self.tau_act * s, self.tau_deact / s)
        self.a = (self.a + dt * (u - self.a) / tau).clamp(0.0, 1.0)
        return self.a

    def tendon_force(self, l_mt: torch.Tensor, v_mt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Force along the line of action and fiber length for musculotendon length/velocity."""
        x = (l_mt - self.l_slack).clamp_min(0.0)
        h = self.l_opt * torch.sin(self.penn)
        lm = torch.sqrt(x * x + h * h).clamp_min(0.2 * self.l_opt)
        cosa = (x / lm).clamp(0.0, 1.0)
        ln = lm / self.l_opt
        fl = torch.exp(-(ln - 1.0) ** 2 / self.gamma)
        vn = (v_mt * cosa / (self.v_max * self.l_opt)).clamp(-1.0, 1.0)
        fv = 0.1433 / (0.1074 + torch.exp(-1.409 * torch.sinh(3.2 * vn + 1.6)))
        fp = torch.where(ln > 1.0, (torch.exp(self.k_pe * (ln - 1.0) / self.e0) - 1.0) / (math.exp(self.k_pe) - 1.0), torch.zeros_like(ln))
        return (self.f_max * (self.a * fl * fv + fp) * cosa * self.gain).clamp_min(0.0), lm

    def evaluate(self, origin, insertion, v_origin, v_insertion, excitation, dt: float) -> MuscleState:
        """Activate, then compute attachment loads (+F at origin toward insertion, -F at insertion)."""
        d = insertion - origin
        length = d.norm(dim=-1).clamp_min(1e-9)
        u = d / length[:, None]
        v_mt = ((v_insertion - v_origin) * u).sum(-1)
        self.activate(excitation, dt)
        f, lm = self.tendon_force(length, v_mt)
        return MuscleState(f, self.a.clone(), lm, length, v_mt, u, torch.cat([origin, insertion]), torch.cat([f[:, None] * u, -f[:, None] * u]))


# ------------------------------------------------------------------ MPM thermo-fracture

@dataclass
class ContinuumConfig:
    """Coupling, MPM, thermo-fracture and substepping settings."""
    tiny: bool = False
    seed: int = 0
    resolution: int = 32
    particles_per_axis: int = 2
    max_particles: int = 200_000
    gravity: tuple = (0.0, -9.81, 0.0)
    max_modulus: float = 5.0e6
    cfl: float = 0.3
    boundary_cells: int = 3
    max_substeps: int = 96
    ambient_temperature: float = 293.15
    radiation: bool = True
    taylor_quinney: float = 0.9
    softening_factor: float = 3.0
    conv_h0: float = 10.0
    conv_h1: float = 10.0
    skin_thickness: float = 0.0
    skin_friction: float = 0.0026
    smooth_time: float = 0.0
    attach_k: int = 8
    aero_gain: float = 1.0
    muscle_gain: float = 1.0
    aero_enabled: bool = True
    dec_enabled: bool = True
    dec_rebuild_every: int = 24
    dec_max_steps: int = 64
    aero_overrides: dict = field(default_factory=dict)
    force_fallback: bool = False

    @classmethod
    def tiny_local(cls, **kw) -> "ContinuumConfig":
        """CPU-friendly preset."""
        base = dict(tiny=True, resolution=16, max_substeps=32, max_particles=20_000, dec_max_steps=8, max_modulus=1.0e6)
        base.update(kw)
        return cls(**base)


class _St(NamedTuple):
    idx: torch.Tensor
    w: torch.Tensor
    dpos: torch.Tensor


class MPMSolver:
    """MLS-MPM (APIC, quadratic B-splines) with J2 plasticity, damage fracture, enthalpy melting and blackbody radiation."""

    def __init__(self, x, v, material: MacroMaterial, cfg: ContinuumConfig, origin, res, dx: float, vol: float, temperature=None):
        self.cfg, self.mat, self.dx = cfg, material, float(dx)
        dev = x.device
        self.device = dev
        self.x, self.v = x.float().contiguous(), v.float().contiguous()
        self.N = self.x.shape[0]
        self.res = tuple(int(r) for r in res)
        self.nx, self.ny, self.nz = self.res
        self.G = self.nx * self.ny * self.nz
        self.inv_dx = 1.0 / self.dx
        self.origin_f = tuple(float(o) for o in origin)
        self.origin = torch.tensor(self.origin_f, dtype=torch.float32, device=dev)
        res_t = torch.tensor(self.res, dtype=torch.float32, device=dev)
        self._lo, self._hi = self.origin + self.dx, self.origin + (res_t - 2.0) * self.dx
        self.vol = torch.full((self.N,), float(vol), dtype=torch.float32, device=dev)
        self.mass = self.vol * material.density
        self.eye = torch.eye(3, dtype=torch.float32, device=dev)
        self.F = self.eye.expand(self.N, 3, 3).clone()
        self.C = torch.zeros(self.N, 3, 3, device=dev)
        self.q, self.D = torch.zeros(self.N, device=dev), torch.zeros(self.N, device=dev)
        t0 = torch.full((self.N,), cfg.ambient_temperature, device=dev) if temperature is None else torch.as_tensor(temperature, dtype=torch.float32, device=dev).expand(self.N).clone()
        self.h = material.enthalpy(t0).float()
        self.gravity = torch.tensor(cfg.gravity, dtype=torch.float32, device=dev)
        self.grid_v = torch.zeros(self.G, 3, device=dev)
        self.grid_m = torch.zeros(self.G, device=dev)
        self.grid_T = torch.full((self.G,), cfg.ambient_temperature, device=dev)
        self._occ = torch.zeros(self.G, dtype=torch.bool, device=dev)
        off = torch.stack(torch.meshgrid(*(torch.arange(3),) * 3, indexing="ij"), -1).reshape(27, 3).to(dev)
        self._off_l, self._off_f = off, off.float()
        self._cell = torch.stack(torch.meshgrid(*(torch.arange(n) for n in self.res), indexing="ij"), -1).reshape(-1, 3).to(dev)
        self._res_l = torch.tensor(self.res, dtype=torch.long, device=dev)
        self._nbr = []
        for ax in range(3):
            for lo, hi in ((2, None), (0, -2)):
                s = [slice(1, -1)] * 3
                s[ax] = slice(lo, hi)
                self._nbr.append(tuple(s))
        self.backend = "warp" if (_WARP and not cfg.force_fallback and dev.type == "cuda") else "torch"

    def _clamp(self, pts: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(pts, self._hi), self._lo)

    def _stencil(self, pts: torch.Tensor) -> _St:
        xr = (self._clamp(pts) - self.origin) / self.dx
        base = torch.floor(xr - 0.5)
        fx = xr - base
        w = torch.stack([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2], dim=1)
        wt = (w[:, :, 0, None, None] * w[:, None, :, 1, None] * w[:, None, None, :, 2]).reshape(-1, 27)
        nd = base.long()[:, None, :] + self._off_l
        return _St((nd[..., 0] * self.ny + nd[..., 1]) * self.nz + nd[..., 2], wt, (self._off_f - fx[:, None, :]) * self.dx)

    def _wp_args(self):
        return wp.device_from_torch(self.x.device), wp.vec3(*self.origin_f)

    def _p2g(self, st: _St, affine: torch.Tensor):
        if self.backend == "warp":
            try:
                dev, org = self._wp_args()
                gm, gmv = torch.zeros(self.G, device=self.device), torch.zeros(self.G, 3, device=self.device)
                wp.launch(_wp_p2g, dim=self.N, device=dev, inputs=[
                    wp.from_torch(self._clamp(self.x).contiguous(), dtype=wp.vec3), wp.from_torch(self.v, dtype=wp.vec3), wp.from_torch(self.mass),
                    wp.from_torch(affine.contiguous(), dtype=wp.mat33), wp.from_torch(gm), wp.from_torch(gmv, dtype=wp.vec3), org,
                    self.inv_dx, self.dx, self.ny, self.nz])
                wp.synchronize_device(dev)
                return gm, gmv
            except Exception:
                self.backend = "torch"
        mom = st.w[..., None] * ((self.mass[:, None] * self.v)[:, None, :] + torch.einsum("nij,nkj->nki", affine, st.dpos))
        flat = st.idx.reshape(-1)
        gmv = torch.zeros(self.G, 3, device=self.device).index_add_(0, flat, mom.reshape(-1, 3))
        gm = torch.zeros(self.G, device=self.device).index_add_(0, flat, (st.w * self.mass[:, None]).reshape(-1))
        return gm, gmv

    def _g2p(self, st: _St, gv: torch.Tensor):
        if self.backend == "warp":
            try:
                dev, org = self._wp_args()
                nv, nc = torch.empty(self.N, 3, device=self.device), torch.empty(self.N, 3, 3, device=self.device)
                wp.launch(_wp_g2p, dim=self.N, device=dev, inputs=[
                    wp.from_torch(self._clamp(self.x).contiguous(), dtype=wp.vec3), wp.from_torch(gv.contiguous(), dtype=wp.vec3),
                    wp.from_torch(nv, dtype=wp.vec3), wp.from_torch(nc, dtype=wp.mat33), org, self.inv_dx, self.dx, self.ny, self.nz])
                wp.synchronize_device(dev)
                return nv, nc
            except Exception:
                self.backend = "torch"
        g = gv[st.idx]
        return (st.w[..., None] * g).sum(1), (4.0 * self.inv_dx ** 2) * torch.einsum("nk,nki,nkj->nij", st.w, g, st.dpos)

    def thermal_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-particle (temperature, liquid_fraction)."""
        return self.mat.temperature_phase(self.h)

    def stable_dt(self) -> float:
        """Minimum of the elastic-wave CFL step and the explicit heat-diffusion limit."""
        m = self.mat
        c = math.sqrt((m.bulk_modulus + 4.0 * m.shear_modulus / 3.0) / m.density)
        vmax = float(self.v.norm(dim=-1).max()) if self.N else 0.0
        return min(self.cfg.cfl * self.dx / (c + vmax), 0.1 * self.dx ** 2 / max(m.thermal_diffusivity, 1e-30))

    def sample_velocity(self, pts: torch.Tensor) -> torch.Tensor:
        """Grid velocity interpolated at arbitrary points [K,3]."""
        st = self._stencil(pts)
        return (st.w[..., None] * self.grid_v[st.idx]).sum(1)

    def sample_temperature(self, pts: torch.Tensor) -> torch.Tensor:
        """Occupancy-normalized grid temperature at points [K,3]."""
        st = self._stencil(pts)
        occ = self._occ.float()[st.idx]
        num, den = (st.w * occ * self.grid_T[st.idx]).sum(1), (st.w * occ).sum(1)
        return torch.where(den > 1e-6, num / den.clamp_min(1e-6), torch.full_like(num, self.cfg.ambient_temperature))

    def add_heat(self, pts: torch.Tensor, d_temperature: torch.Tensor) -> None:
        """Deposit a point temperature change into nearby particles as enthalpy."""
        sp = self._stencil(pts)
        flat = sp.idx.reshape(-1)
        num = torch.zeros(self.G, device=self.device).index_add_(0, flat, (sp.w * d_temperature[:, None]).reshape(-1))
        den = torch.zeros(self.G, device=self.device).index_add_(0, flat, sp.w.reshape(-1))
        g = torch.where(den > 1e-6, num / den.clamp_min(1e-6), torch.zeros_like(num))
        sq = self._stencil(self.x)
        self.h = self.h + self.mat.specific_heat * (sq.w * g[sq.idx]).sum(1)

    def _kirchhoff(self, mu: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        u, _, vh = torch.linalg.svd(self.F)
        r, j = u @ vh, torch.linalg.det(self.F)
        dmg = (1.0 - self.D) ** 2
        lam_e = lam * torch.where(j >= 1.0, dmg, torch.ones_like(dmg))
        return 2.0 * (mu * dmg)[:, None, None] * (self.F - r) @ self.F.transpose(1, 2) + (lam_e * j * (j - 1.0))[:, None, None] * self.eye

    def _plasticity(self, mu: torch.Tensor, sy: torch.Tensor):
        u, s, vh = torch.linalg.svd(self.F)
        eps = torch.log(s.clamp_min(1e-4))
        tr = eps.sum(-1, keepdim=True)
        dev = eps - tr / 3.0
        nd = dev.norm(dim=-1).clamp_min(1e-12)
        mus = mu.clamp_min(1e-3 * self.mat.shear_modulus)
        sy_eff = sy + self.mat.hardening * self.q
        dg = (nd - math.sqrt(2.0 / 3.0) * sy_eff / (2.0 * mus)).clamp_min(0.0) / (1.0 + self.mat.hardening / (3.0 * mus))
        sn = torch.exp(dev * (1.0 - dg / nd)[:, None] + tr / 3.0)
        self.F = u @ torch.diag_embed(sn) @ vh
        dq = math.sqrt(2.0 / 3.0) * dg
        self.q = self.q + dq
        return dq, sy_eff, sn.max(-1).values

    def _thermal(self, st: _St, gm: torch.Tensor, temp: torch.Tensor, dt: float) -> torch.Tensor:
        m, cfg = self.mat, self.cfg
        occ = gm > 1e-10
        num = torch.zeros(self.G, device=self.device).index_add_(0, st.idx.reshape(-1), (st.w * (self.mass * temp)[:, None]).reshape(-1))
        tg = torch.where(occ, num / gm.clamp_min(1e-10), torch.full_like(gm, cfg.ambient_temperature))
        self._occ, self.grid_T = occ, tg
        t3, o3 = tg.view(self.res), occ.view(self.res).float()
        tp, mk = TF.pad(t3, (1, 1, 1, 1, 1, 1)), TF.pad(o3, (1, 1, 1, 1, 1, 1))
        lap = sum(mk[s] * (tp[s] - t3) for s in self._nbr)
        d_t = (m.thermal_diffusivity * dt / self.dx ** 2) * lap * o3
        dh = m.specific_heat * (st.w * d_t.reshape(-1)[st.idx]).sum(1)
        if cfg.radiation:
            surf = (1.5 * (1.0 - (st.w * gm[st.idx]).sum(1) / (self.dx ** 3 * m.density))).clamp(0.0, 1.0)
            rad = -surf * m.emissivity * STEFAN_BOLTZMANN * (temp ** 4 - cfg.ambient_temperature ** 4) * dt / (m.density * self.dx)
            dh = dh + torch.clamp(rad, min=-m.specific_heat * (temp - cfg.ambient_temperature).clamp_min(0.0),
                                  max=m.specific_heat * (cfg.ambient_temperature - temp).clamp_min(0.0))
        return dh

    @torch.no_grad()
    def step(self, dt: float, forces: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> None:
        """One explicit MLS-MPM substep; forces = (points[K,3], force[K,3]) are spread with the same B-spline kernel."""
        cfg, m = self.cfg, self.mat
        temp, phi = self.thermal_state()
        t_hat = ((temp - m.reference_temperature) / (m.melt_temperature - m.reference_temperature)).clamp(0.0, 1.0)
        mu = m.shear_modulus * (1.0 - 0.5 * t_hat) * (1.0 - phi)
        lam = (m.bulk_modulus * (1.0 - 0.2 * t_hat) - 2.0 * mu / 3.0).clamp_min(0.0)
        sy = m.yield_stress * (1.0 - t_hat) * (1.0 - phi)
        st = self._stencil(self.x)
        affine = (-(dt * self.vol * 4.0 * self.inv_dx ** 2))[:, None, None] * self._kirchhoff(mu, lam) + self.mass[:, None, None] * self.C
        gm, gmv = self._p2g(st, affine)
        if forces is not None and forces[0].shape[0] > 0:
            sf = self._stencil(forces[0])
            gmv.index_add_(0, sf.idx.reshape(-1), (dt * sf.w[..., None] * forces[1][:, None, :]).reshape(-1, 3))
        occ = (gm > 1e-10)[:, None]
        gv = torch.where(occ, gmv / gm.clamp_min(1e-10)[:, None] + dt * self.gravity, torch.zeros_like(gmv))
        gv = torch.where(self._cell < cfg.boundary_cells, gv.clamp_min(0.0), gv)
        gv = torch.where(self._cell >= self._res_l - cfg.boundary_cells, gv.clamp_max(0.0), gv)
        self.grid_v, self.grid_m = gv, gm
        vel, cn = self._g2p(st, gv)
        dh = self._thermal(st, gm, temp, dt)
        self.v, self.C = vel, cn
        self.x = self._clamp(self.x + dt * vel)
        self.F = (self.eye + dt * cn) @ self.F
        dq, sy_eff, s_max = self._plasticity(mu, sy)
        self.h = self.h + dh + cfg.taylor_quinney * sy_eff * dq / m.density
        sc = m.fracture_stretch * (1.0 - 0.5 * t_hat)
        self.D = torch.maximum(self.D, ((s_max - 1.0 - sc) / ((cfg.softening_factor - 1.0) * sc)).clamp(0.0, 1.0))
        molten = self.thermal_state()[1] >= 0.999
        j = torch.linalg.det(self.F).clamp_min(1e-3)
        self.F = torch.where(molten[:, None, None], j.pow(1.0 / 3.0)[:, None, None] * self.eye, self.F)
        self.D, self.q = torch.where(molten, torch.zeros_like(self.D), self.D), torch.where(molten, torch.zeros_like(self.q), self.q)


# ------------------------------------------------------------------ geometry helpers

def _winding(points: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    chunk, out = max(32, int(2.0e6 / max(faces.shape[0], 1))), []
    for s in range(0, points.shape[0], chunk):
        p = points[s:s + chunk, None, :]
        ra, rb, rc = a - p, b - p, c - p
        la, lb, lc = ra.norm(dim=-1), rb.norm(dim=-1), rc.norm(dim=-1)
        num = (ra * torch.cross(rb, rc, dim=-1)).sum(-1)
        den = la * lb * lc + (ra * rb).sum(-1) * lc + (rb * rc).sum(-1) * la + (rc * ra).sum(-1) * lb
        out.append(torch.atan2(num, den).sum(1) / (2.0 * math.pi))
    return torch.cat(out) if out else points.new_zeros(0)


def sample_volume_particles(vertices: torch.Tensor, faces: torch.Tensor, spacing: float, *, seed: int = 0, jitter: float = 0.5) -> torch.Tensor:
    """Jittered lattice particles inside a closed triangle mesh via generalized winding number [N,3] on CPU."""
    v, f = torch.as_tensor(vertices, dtype=torch.float32).cpu(), torch.as_tensor(faces, dtype=torch.long).cpu()
    lo, hi = v.min(0).values, v.max(0).values
    axes = []
    for i in range(3):
        a = torch.arange(float(lo[i]) + spacing / 2, float(hi[i]), spacing)
        axes.append(a if a.numel() else ((lo[i] + hi[i]) / 2)[None])
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    gen = torch.Generator().manual_seed(int(seed))
    grid = grid + (torch.rand(grid.shape, generator=gen) - 0.5) * spacing * jitter
    inside = _winding(grid, v, f).abs() > 0.5
    if not bool(inside.any()):
        raise ValueError("mesh encloses no volume; pass explicit particles")
    return grid[inside]


def _vram_cap(n: int, device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return n
    free = torch.cuda.mem_get_info(device)[0]
    cap = int(0.25 * free / 4096)
    if free < _VRAM_GUARD:
        cap = int(cap * free / _VRAM_GUARD)
    return max(1024, min(n, cap))


# ------------------------------------------------------------------ unified engine

@dataclass
class FrameReport:
    """Diagnostics of one 1/360 s multiphysics frame."""
    time: float
    substeps: int
    dt: float
    aero_substeps: int
    aero_force: List[float]
    muscle_force: float
    muscle_activation: float
    max_temperature: float
    mean_liquid_fraction: float
    mean_damage: float
    broken_fraction: float
    kinetic_energy: float
    momentum: List[float]
    surface_momentum: List[float]
    backend: str

    def to_dict(self) -> Dict[str, object]:
        """Plain-dict view."""
        return dict(self.__dict__)


class ContinuumMultiphysicsEngine:
    """Aerodynamics + DEC skin conduction + Hill muscles + MPM thermo-fracture stepped at 360 fps."""

    def __init__(self, vertices, faces, *, micro: Optional[MicroParams] = None, material: Optional[MacroMaterial] = None,
                 particles=None, particle_volume: Optional[float] = None, muscle_origins=None, muscle_insertions=None,
                 muscle_params=None, muscle_bone=None, num_bones: Optional[int] = None,
                 config: Optional[ContinuumConfig] = None, **overrides):
        cfg = replace(config or ContinuumConfig(), **overrides)
        self.cfg, self.time, self.frame = cfg, 0.0, 0
        self.aero, self.u, self.dec, self.muscles, self.bone_load = None, None, None, None, None
        if cfg.aero_enabled:
            ac = AeroConfig.tiny_local() if cfg.tiny else AeroConfig()
            self.aero = NavierStokesAerodynamicsSolver(ac, **cfg.aero_overrides)
            self.u = self.aero.uniform_flow(1)
            self.device = self.u.device
            ac = getattr(self.aero, "config", getattr(self.aero, "cfg", ac))
        else:
            self.device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        self.vertices = torch.as_tensor(vertices, dtype=torch.float32, device=self.device).contiguous()
        self.faces = torch.as_tensor(faces, dtype=torch.long, device=self.device).contiguous()
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("vertices must be [V,3] and faces [F,3]")
        if cfg.aero_enabled:
            origin, lengths, grid = _vec3(ac.origin), _vec3(ac.lengths), _vec3(ac.grid)
            self.thickness = float((lengths / grid).max())
        else:
            lo, hi = self.vertices.min(0).values.cpu().numpy(), self.vertices.max(0).values.cpu().numpy()
            pad = np.maximum(0.25 * (hi - lo), 0.1)
            origin, lengths = lo - pad, (hi - lo) + 2.0 * pad
            self.thickness = float(lengths.max() / cfg.resolution)
        dx = float(lengths.max() / cfg.resolution)
        res = np.maximum(np.ceil(lengths / dx).astype(int), 2 * cfg.boundary_cells + 4)
        self.homogenizer = None
        if material is None:
            self.homogenizer = MolecularToMacroHomogenizer(micro)
            material = self.homogenizer.homogenize()
        self.material = material.rescaled(cfg.max_modulus)
        spacing = dx / cfg.particles_per_axis
        x = sample_volume_particles(self.vertices, self.faces, spacing, seed=cfg.seed) if particles is None else torch.as_tensor(particles, dtype=torch.float32).cpu()
        if x.ndim != 2 or x.shape[1] != 3 or x.shape[0] == 0:
            raise ValueError("particles must be a non-empty [N,3] array")
        vol, n0 = float(particle_volume) if particle_volume else spacing ** 3, x.shape[0]
        n = min(cfg.max_particles, _vram_cap(n0, self.device))
        if n < n0:
            x = x[torch.randperm(n0, generator=torch.Generator().manual_seed(cfg.seed))[:n]]
            vol *= n0 / n
        self.mpm = MPMSolver(x.to(self.device), torch.zeros_like(x).to(self.device), self.material, cfg, origin, res, dx, vol)
        self.mass_ref = float(self.mpm.mass.sum())
        if cfg.dec_enabled:
            self.dec = DiscreteExteriorCalculusEngine(self.vertices.double(), self.faces, DECConfig(conductivity=self.material.thermal_diffusivity, force_fallback=cfg.force_fallback))
        if muscle_params is not None:
            if muscle_origins is None or muscle_insertions is None:
                raise ValueError("muscle_params requires muscle_origins and muscle_insertions")
            self.muscles = HillMuscleSystem(torch.as_tensor(muscle_params, dtype=torch.float32, device=self.device), gain=cfg.muscle_gain)
            ends = torch.stack([torch.as_tensor(muscle_origins, dtype=torch.float32), torch.as_tensor(muscle_insertions, dtype=torch.float32)], 1).to(self.device)
            k = min(cfg.attach_k, self.mpm.N)
            near = torch.topk(torch.cdist(ends.reshape(-1, 3), self.mpm.x), k, largest=False).indices
            self.m_idx = near.reshape(-1, 2, k)
            self.muscle_bone = None if muscle_bone is None else torch.as_tensor(muscle_bone, dtype=torch.long, device=self.device)
            self.num_bones = int(num_bones if num_bones is not None else (int(self.muscle_bone.max()) + 1 if self.muscle_bone is not None else 0))

    def _aero_stage(self, vel_v: torch.Tensor):
        a, dev, dt_ = self.aero, self.u.device, self.u.dtype
        pos, vel = self.vertices.to(dev, dt_)[None], vel_v.to(dev, dt_)[None]
        mask, body_u = a.voxelize(pos, self.faces, vel, self.thickness)
        state = a.advance_frame(self.u, mask, body_u, None, True, self.time)
        self.u = state.velocity
        try:
            force = a.surface_loads(state, pos, self.faces, vel, skin_friction=self.cfg.skin_friction, engine=None, smooth_time=self.cfg.smooth_time).force
        except (TypeError, ValueError, RuntimeError, AttributeError):
            nrm, area = vertex_area_normals(pos, self.faces)
            force = -a.sample(state.pressure, pos) * nrm * area[..., None]
        urel = (a.sample(state.velocity, pos) - vel).norm(dim=-1)
        force = torch.nan_to_num(force[0] * self.cfg.aero_gain)
        return force.to(self.vertices), torch.nan_to_num(urel[0]).to(self.vertices), int(state.substeps)

    def _skin_stage(self, urel: torch.Tensor, dtf: float) -> List[float]:
        cfg, m = self.cfg, self.material
        if self.frame > 0 and self.frame % cfg.dec_rebuild_every == 0:
            self.dec.rebuild(self.vertices.double())
        ts = self.mpm.sample_temperature(self.vertices)
        ref = self.dec.star0
        conv = cfg.conv_h0 + cfg.conv_h1 * urel.sqrt()
        src = -conv * (ts - cfg.ambient_temperature) / (m.density * m.specific_heat * (cfg.skin_thickness or self.mpm.dx))
        dt_stab = max(float(self.dec.stable_timestep()), 1e-12)
        steps, cond = max(1, math.ceil(dtf / dt_stab)), m.thermal_diffusivity
        if steps > cfg.dec_max_steps:
            cond, steps = cond * cfg.dec_max_steps * dt_stab / dtf, cfg.dec_max_steps
        out = self.dec.flux_diffuse(ts.to(ref.device, ref.dtype), dtf / steps, steps, cond, src.to(ref.device, ref.dtype))
        out = out[0] if isinstance(out, tuple) else out
        self.mpm.add_heat(self.vertices, out.to(self.vertices) - ts)
        vel = self.mpm.sample_velocity(self.vertices).to(ref.device, ref.dtype)
        return torch.as_tensor(self.dec.linear_momentum(vel)).reshape(-1).tolist()

    @torch.no_grad()
    def advance_frame(self, excitation=None) -> FrameReport:
        """Advance one 1/360 s frame; excitation is a [M] tensor or a callable(time) -> [M]."""
        cfg, dtf, mp = self.cfg, 1.0 / FRAME_RATE, self.mpm
        aero_f, urel, aero_sub = torch.zeros_like(self.vertices), torch.zeros(self.vertices.shape[0], device=self.device), 0
        if self.aero is not None:
            aero_f, urel, aero_sub = self._aero_stage(mp.sample_velocity(self.vertices))
        exc = excitation(self.time) if callable(excitation) else excitation
        n = int(min(max(math.ceil(dtf / mp.stable_dt()), 1), cfg.max_substeps))
        dt, mus = dtf / n, None
        for _ in range(n):
            pts, frc = [self.vertices], [aero_f]
            if self.muscles is not None:
                ap, av = mp.x[self.m_idx].mean(2), mp.v[self.m_idx].mean(2)
                mus = self.muscles.evaluate(ap[:, 0], ap[:, 1], av[:, 0], av[:, 1], exc, dt)
                pts.append(mus.points)
                frc.append(mus.forces)
            mp.step(dt, (torch.cat(pts), torch.cat(frc)))
            self.vertices = mp._clamp(self.vertices + dt * mp.sample_velocity(self.vertices))
        if mus is not None and self.muscle_bone is not None:
            self.bone_load = torch.zeros(self.num_bones, 3, device=self.device).index_add_(0, self.muscle_bone, mus.force[:, None] * mus.direction)
        surf_mom = self._skin_stage(urel, dtf) if self.dec is not None else [0.0, 0.0, 0.0]
        self.time += dtf
        self.frame += 1
        temp, phi = mp.thermal_state()
        return FrameReport(
            time=self.time, substeps=n, dt=dt, aero_substeps=aero_sub, aero_force=aero_f.sum(0).tolist(),
            muscle_force=0.0 if mus is None else float(mus.force.sum()), muscle_activation=0.0 if mus is None else float(mus.activation.mean()),
            max_temperature=float(temp.max()), mean_liquid_fraction=float(phi.mean()), mean_damage=float(mp.D.mean()), broken_fraction=float((mp.D > 0.99).float().mean()),
            kinetic_energy=float(0.5 * (mp.mass * mp.v.pow(2).sum(-1)).sum()), momentum=(mp.mass[:, None] * mp.v).sum(0).tolist(),
            surface_momentum=surf_mom, backend=mp.backend)

    def run(self, frames: int, excitation=None, callback: Optional[Callable[[FrameReport], None]] = None) -> List[FrameReport]:
        """Step a number of 360 fps frames, optionally reporting each."""
        reports = []
        for _ in range(int(frames)):
            r = self.advance_frame(excitation)
            reports.append(r)
            if callback is not None:
                callback(r)
        return reports

    def certify(self) -> Dict[str, float]:
        """Closure, Hill, enthalpy and MPM conservation checks plus live-state sanity."""
        out = dict(self.homogenizer.certify()) if self.homogenizer is not None else {}
        out.update(certify_continuum(self.material, self.cfg, self.device))
        mp = self.mpm
        out["state_finite"] = float(all(bool(torch.isfinite(t).all()) for t in (mp.x, mp.v, mp.F, mp.h)))
        out["state_mass_error"] = abs(float(mp.mass.sum()) - self.mass_ref) / self.mass_ref
        return out

    def release(self) -> None:
        """Free solver memory and empty the CUDA cache."""
        if self.aero is not None:
            self.aero.release()
        release_memory(self.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def certify_continuum(material: MacroMaterial, cfg: Optional[ContinuumConfig] = None, device=None) -> Dict[str, float]:
    """Isometric Hill force, enthalpy round trip and free-flight MPM momentum/mass conservation."""
    cfg, dev = cfg or ContinuumConfig.tiny_local(), torch.device(device or "cpu")
    hill = HillMuscleSystem(torch.tensor([[1000.0, 0.1, 0.2, 0.0, 1.0, 0.01]], device=dev))
    z = torch.zeros(1, 3, device=dev)
    st = hill.evaluate(z, torch.tensor([[0.3, 0.0, 0.0]], device=dev), z, z, None, 0.0)
    temps = torch.tensor([300.0, 0.5 * material.melt_temperature, 1.5 * material.melt_temperature], dtype=torch.float64)
    back = material.temperature_phase(material.enthalpy(temps))[0]
    dx = 1.0 / 16.0
    ax = torch.arange(0.375, 0.625, dx / 2.0)
    x = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3).to(dev)
    v0 = torch.tensor([0.3, 0.1, -0.2], device=dev).expand_as(x).contiguous()
    mpm = MPMSolver(x, v0, material, replace(cfg, gravity=(0.0, 0.0, 0.0), force_fallback=True, radiation=False), (0.0, 0.0, 0.0), (16, 16, 16), dx, (dx / 2.0) ** 3)
    p0 = (mpm.mass[:, None] * mpm.v).sum(0)
    dt = 0.5 * mpm.stable_dt()
    for _ in range(5):
        mpm.step(dt)
    p1 = (mpm.mass[:, None] * mpm.v).sum(0)
    return {"hill_isometric_error": abs(float(st.force[0]) / 1000.0 - 1.0), "enthalpy_roundtrip_error": float((back - temps).abs().max()),
            "mpm_momentum_drift": float((p1 - p0).norm() / p0.norm()), "mpm_mass_error": abs(float(mpm.grid_m.sum()) - float(mpm.mass.sum())) / float(mpm.mass.sum())}


def build_continuum_engine(vertices, faces, **kw) -> ContinuumMultiphysicsEngine:
    """Convenience constructor."""
    return ContinuumMultiphysicsEngine(vertices, faces, **kw)
