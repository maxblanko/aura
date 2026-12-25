"""Axiomatic evolutionary formal-proof test-time engine: null-space adapters, proof-gated AlphaEvolve search, physics red-team."""
import gc
import hashlib
import math
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import torch

try:
    import z3
except Exception:
    z3 = None
try:
    import warp as wp
except Exception:
    wp = None

__all__ = [
    "EvoProofConfig", "AdaptationTask", "EvoProofResult", "AxiomaticEvoProofEngine", "ProofGate", "ProofCertificate",
    "Certified", "Candidate", "RedTeamFalsifier", "RedTeamReport", "Attack", "AttackResult", "ATTACKS", "Geometry",
    "LawIntegrator", "Poly", "ProofError", "adapt_with_proofs", "evo_proof_backends", "law_trajectory", "uv_sphere",
    "default_skeleton", "cotan_stars", "quat_rows", "iso_defect", "pair_dvdt", "release_vram",
]

QUANT = 4096
LAW_Q = 16
GEO_Q = 4096
FPS = 360.0
VRAM_GUARD_BYTES = 8 * 1024 ** 3
F64 = torch.float64


class ProofError(RuntimeError):
    """Raised when a Certified witness is forged or a proof obligation is violated."""


def _device(name: Optional[str]) -> torch.device:
    """Resolve the compute device (CUDA when present, else CPU; float64 proof path excludes MPS)."""
    if name:
        dev = torch.device(name)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return dev
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def _vram_chunk(n: int, device: torch.device) -> int:
    """VRAM guard: shrink the candidate chunk by 4x when free device memory drops below 8 GB."""
    if device.type != "cuda":
        return max(1, n)
    try:
        free = torch.cuda.mem_get_info(device)[0]
    except Exception:
        return max(1, n)
    return max(1, n) if free >= VRAM_GUARD_BYTES else max(1, n // 4)


def release_vram(device: Optional[torch.device] = None) -> None:
    """Free cached accelerator memory after a job."""
    gc.collect()
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.empty_cache()


def _frac(x, q: int) -> Fraction:
    """Exact rational on the 1/q dyadic grid."""
    return Fraction(int(round(float(x) * q)), q)


class Poly:
    """Exact multivariate polynomial over the rationals with operator overloading (shared by exact and z3 proofs)."""

    __slots__ = ("t", "n")

    def __init__(self, t: Dict[Tuple[int, ...], Fraction], n: int):
        self.t = {m: c for m, c in t.items() if c != 0}
        self.n = n

    @staticmethod
    def var(i: int, n: int) -> "Poly":
        e = [0] * n
        e[i] = 1
        return Poly({tuple(e): Fraction(1)}, n)

    @staticmethod
    def const(c, n: int) -> "Poly":
        return Poly({(0,) * n: Fraction(c)}, n)

    def _lift(self, o) -> "Poly":
        return o if isinstance(o, Poly) else Poly.const(o, self.n)

    def __add__(self, o) -> "Poly":
        r = dict(self.t)
        for m, c in self._lift(o).t.items():
            r[m] = r.get(m, 0) + c
        return Poly(r, self.n)

    __radd__ = __add__

    def __neg__(self) -> "Poly":
        return Poly({m: -c for m, c in self.t.items()}, self.n)

    def __sub__(self, o) -> "Poly":
        return self + (-self._lift(o))

    def __rsub__(self, o) -> "Poly":
        return self._lift(o) - self

    def __mul__(self, o) -> "Poly":
        r: Dict[Tuple[int, ...], Fraction] = {}
        for m, c in self.t.items():
            for q, d in self._lift(o).t.items():
                key = tuple(x + y for x, y in zip(m, q))
                r[key] = r.get(key, 0) + c * d
        return Poly(r, self.n)

    __rmul__ = __mul__

    def __pow__(self, e: int) -> "Poly":
        r = Poly.const(1, self.n)
        for _ in range(e):
            r = r * self
        return r

    def diff(self, i: int) -> "Poly":
        r: Dict[Tuple[int, ...], Fraction] = {}
        for m, c in self.t.items():
            if m[i]:
                key = m[:i] + (m[i] - 1,) + m[i + 1:]
                r[key] = r.get(key, 0) + c * m[i]
        return Poly(r, self.n)

    def to_z3(self, xs):
        tot = z3.RealVal(0)
        for m, c in self.t.items():
            term = z3.Q(c.numerator, c.denominator)
            for i, e in enumerate(m):
                for _ in range(e):
                    term = term * xs[i]
            tot = tot + term
        return tot


def quat_rows(a, b, c, d):
    """3x3 integer-polynomial rows M(q) of the unnormalised quaternion rotation R = M(q)/|q|^2 (works on Poly, z3, torch)."""
    return [[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]]


def iso_defect(a, b, c, d, x, y, z):
    """|M(q)v|^2 - |q|^4 |v|^2, identically zero iff every quaternion rotation is an isometry (bone isometry lemma)."""
    rows = quat_rows(a, b, c, d)
    lhs = sum((rows[i][0] * x + rows[i][1] * y + rows[i][2] * z) ** 2 for i in range(3))
    return lhs - (a * a + b * b + c * c + d * d) ** 2 * (x * x + y * y + z * z)


def pair_dvdt(k, c, a, gam, g):
    """dV/dt and per-mode V for a gyroscopically coupled cubic oscillator pair over (x1,v1,x2,v2); exact rationals."""
    n = 4
    var = [Poly.var(i, n) for i in range(n)]
    tot, vs = Poly({}, n), []
    for m in range(2):
        x, v, vo = var[2 * m], var[2 * m + 1], var[2 * (1 - m) + 1]
        f = -k[m] * x - c[m] * v - a[m] * x ** 3 + (gam if m == 0 else -gam) * vo + g
        pot = Fraction(1, 2) * v ** 2 + (k[m] / 2) * x ** 2 + (a[m] / 4) * x ** 4 - g * x
        tot = tot + pot.diff(2 * m) * v + pot.diff(2 * m + 1) * f
        vs.append(pot)
    return tot, vs


@dataclass
class EvoProofConfig:
    seed: int = 0
    population: int = 16
    generations: int = 64
    budget_s: float = 3.0
    reserve_frac: float = 0.3
    elite: int = 4
    rank: int = 4
    modes: int = 4
    joints: int = 8
    context_dim: int = 16
    known_contexts: int = 8
    test_contexts: int = 4
    mesh_rings: int = 6
    mesh_segments: int = 10
    adapter_scale: float = 0.12
    steps: int = 72
    attack_steps: int = 48
    fps: float = FPS
    mutation_sigma: float = 0.12
    crossover_rate: float = 0.8
    energy_tol: float = 0.12
    k_range: Tuple[float, float] = (10.0, 800.0)
    c_max: float = 20.0
    a_max: float = 400.0
    z3_timeout_ms: int = 300
    random_attacks: int = 4
    patience: int = 8
    device: Optional[str] = None
    force_fallback: bool = False

    def __post_init__(self):
        if self.modes % 2 or self.population < 2 or not 1 <= self.elite < self.population:
            raise ValueError("modes must be even and 1 <= elite < population")

    @classmethod
    def tiny_local(cls, **kw) -> "EvoProofConfig":
        return cls(**{"device": "cpu", "force_fallback": True, **kw})

    def with_overrides(self, **kw) -> "EvoProofConfig":
        return replace(self, **kw) if kw else self


@dataclass(frozen=True)
class ProofCertificate:
    lyapunov: bool
    bounded: bool
    isometry: bool
    no_intersection: bool
    null_space: bool
    backend: str
    metrics: Dict[str, float]

    @property
    def ok(self) -> bool:
        return self.lyapunov and self.bounded and self.isometry and self.no_intersection and self.null_space

    def failures(self) -> Tuple[str, ...]:
        return tuple(n for n in ("lyapunov", "bounded", "isometry", "no_intersection", "null_space") if not getattr(self, n))


@dataclass
class Candidate:
    genome: torch.Tensor
    Z: torch.Tensor
    k: tuple
    c: tuple
    a: tuple
    qi: torch.Tensor
    delta: float
    clearance: float
    bone_err: float
    bone_tol: float
    fold_ok: bool
    growth: float
    null_leak: float
    gamma: Fraction = Fraction(0)
    drag: Fraction = Fraction(0)
    forcing: Fraction = Fraction(0)
    wind: Fraction = Fraction(0)
    key: str = field(init=False, default="")

    def __post_init__(self):
        h = hashlib.blake2b(digest_size=8)
        h.update(self.genome.numpy().tobytes())
        h.update(self.qi.numpy().tobytes())
        h.update(repr((self.k, self.c, self.a, self.gamma, self.drag, self.forcing, self.wind)).encode())
        self.key = h.hexdigest()


_SEAL = object()


class Certified:
    """Curry-Howard witness: a Candidate paired with a passing ProofCertificate, mintable only by ProofGate."""

    __slots__ = ("candidate", "certificate")

    def __init__(self, candidate: Candidate, certificate: ProofCertificate, *, _seal=None):
        if _seal is not _SEAL or not certificate.ok:
            raise ProofError("Certified is minted only by ProofGate from a fully passing certificate")
        self.candidate, self.certificate = candidate, certificate


class ProofGate:
    """Z3 SMT proof gate (exact-rational fallback): Lyapunov dV/dt<=0, bounded V, bone isometry, self-intersection margin."""

    def __init__(self, cfg: EvoProofConfig):
        self.cfg, self.cache = cfg, {}
        self.backend = "z3" if z3 is not None else "exact"
        self.isometry_lemma = self._prove_isometry_lemma()

    def _prove_isometry_lemma(self) -> bool:
        exact = not iso_defect(*[Poly.var(i, 7) for i in range(7)]).t
        if z3 is None:
            return exact
        xs = [z3.Real(f"q{i}") for i in range(7)]
        s = z3.Solver()
        s.set("timeout", 5000)
        s.add(iso_defect(*xs) != 0)
        r = s.check()
        return exact if r == z3.unknown else r == z3.unsat

    def _nonpos(self, p: Poly, exact_ok: bool) -> bool:
        """True iff p<=0 over all reals: z3 unsat of p>0, with an exact certificate when z3 is absent or times out."""
        if not p.t:
            return True
        if z3 is None:
            return exact_ok
        s = z3.Solver()
        s.set("timeout", self.cfg.z3_timeout_ms)
        s.add(p.to_z3([z3.Real(f"s{i}") for i in range(p.n)]) > 0)
        r = s.check()
        if r == z3.unsat:
            return True
        return exact_ok if r == z3.unknown else False

    def prove_law(self, k, c, a, gamma, drag, forcing, wind) -> Tuple[bool, bool]:
        """Prove dV/dt<=0 and V>=-g^2/(2k) for every coupled mode pair under drag/wind/gravity/vortex terms."""
        key = (tuple(k), tuple(c), tuple(a), gamma, drag, forcing, wind)
        if key in self.cache:
            return self.cache[key]
        g, ce, lyap, bound = forcing + drag * wind, [ci + drag for ci in c], True, True
        for p in range(len(k) // 2):
            kk, cc, aa = k[2 * p:2 * p + 2], ce[2 * p:2 * p + 2], a[2 * p:2 * p + 2]
            dv, vs = pair_dvdt(kk, cc, aa, gamma, g)
            ex = all(m in ((0, 2, 0, 0), (0, 0, 0, 2)) and co <= 0 for m, co in dv.t.items())
            lyap = lyap and self._nonpos(dv, ex)
            for m in range(2):
                ok = kk[m] > 0 and aa[m] >= 0
                w = vs[m] + g * g / (2 * kk[m]) if kk[m] > 0 else Poly({}, 4)
                bound = bound and ok and self._nonpos(-w, ok)
        self.cache[key] = (lyap, bound)
        return lyap, bound

    def prove_margin(self, clearance: float, delta: float) -> bool:
        """Prove n>=s, e<=2d, s>2d  =>  n-e>0 (reverse triangle inequality on sampled non-adjacent pairs)."""
        if not math.isfinite(clearance):
            return True
        s = Fraction(math.floor(clearance * GEO_Q), GEO_Q)
        d = Fraction(math.ceil(delta * 1.05 * GEO_Q), GEO_Q)
        exact = s > 2 * d
        if z3 is None:
            return exact
        n, e = z3.Reals("n e")
        sv = z3.Solver()
        sv.set("timeout", self.cfg.z3_timeout_ms)
        sv.add(n >= z3.Q(s.numerator, s.denominator), e >= 0, e <= 2 * z3.Q(d.numerator, d.denominator), n - e <= 0)
        r = sv.check()
        return exact if r == z3.unknown else r == z3.unsat

    def certify(self, cand: Candidate) -> Tuple[ProofCertificate, Optional[Certified]]:
        lyap, bound = self.prove_law(cand.k, cand.c, cand.a, cand.gamma, cand.drag, cand.forcing, cand.wind)
        iso = self.isometry_lemma and bool(((cand.qi.double() ** 2).sum(-1) > 0).all()) and cand.bone_err <= cand.bone_tol
        inter = cand.fold_ok and self.prove_margin(cand.clearance, cand.delta)
        cert = ProofCertificate(lyap, bound, iso, inter, cand.null_leak <= 1e-8, self.backend,
                                {"delta": cand.delta, "clearance": cand.clearance, "bone_err": cand.bone_err, "growth": cand.growth})
        return cert, (Certified(cand, cert, _seal=_SEAL) if cert.ok else None)


def uv_sphere(rings: int, seg: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unit UV sphere: vertices[V,3] f64, faces[F,3] int64."""
    th = torch.linspace(0.0, math.pi, rings + 1, dtype=F64)[1:-1]
    ph = torch.arange(seg, dtype=F64) * (2 * math.pi / seg)
    ring = torch.stack([th.sin()[:, None] * ph.cos()[None], th.cos()[:, None].expand(-1, seg), th.sin()[:, None] * ph.sin()[None]], -1).reshape(-1, 3)
    verts = torch.cat([torch.tensor([[0.0, 1.0, 0.0]], dtype=F64), ring, torch.tensor([[0.0, -1.0, 0.0]], dtype=F64)])
    rr, s = rings - 1, torch.arange(seg)
    sp, last = (s + 1) % seg, 1 + (rings - 1) * seg

    def idx(r, c):
        return 1 + r * seg + c

    faces = [torch.stack([torch.zeros_like(s), idx(0, sp), idx(0, s)], 1), torch.stack([torch.full_like(s, last), idx(rr - 1, s), idx(rr - 1, sp)], 1)]
    for r in range(rr - 1):
        faces += [torch.stack([idx(r, s), idx(r + 1, s), idx(r, sp)], 1), torch.stack([idx(r, sp), idx(r + 1, s), idx(r + 1, sp)], 1)]
    return verts, torch.cat(faces).long()


def default_skeleton(joints: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Binary-tree skeleton inside the unit sphere: rest joints[J,3] f64, parents[J] (root = -1)."""
    par = [-1] + [(j - 1) // 2 for j in range(1, joints)]
    pos = [torch.tensor([0.0, -0.4, 0.0], dtype=F64)]
    for j in range(1, joints):
        d = torch.tensor([0.5 if j % 2 else -0.5, 0.8, 0.15 * ((j % 3) - 1)], dtype=F64)
        pos.append(pos[par[j]] + 0.3 * d / d.norm())
    return torch.stack(pos), torch.tensor(par)


def cotan_stars(v: torch.Tensor, f: torch.Tensor):
    """Cotangent DEC operators: edge_src[E], edge_dst[E], star1[E], star0[V] (identical to the DEC engine's cotan Hodge)."""
    nv, p, keys, ws = v.shape[0], v[f], [], []
    area2 = torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=-1).norm(dim=-1).clamp_min(1e-30)
    for i in range(3):
        u, w = p[:, (i + 1) % 3] - p[:, i], p[:, (i + 2) % 3] - p[:, i]
        cot = (u * w).sum(-1) / torch.cross(u, w, dim=-1).norm(dim=-1).clamp_min(1e-30)
        a, b = f[:, (i + 1) % 3], f[:, (i + 2) % 3]
        keys.append(torch.minimum(a, b) * nv + torch.maximum(a, b))
        ws.append(0.5 * cot)
    uk, inv = torch.unique(torch.cat(keys), return_inverse=True)
    star1 = torch.zeros(uk.shape[0], dtype=v.dtype).index_add_(0, inv, torch.cat(ws)).clamp_min(0)
    star0 = torch.zeros(nv, dtype=v.dtype).index_add_(0, f.reshape(-1), (area2 / 6).repeat_interleave(3))
    return uk // nv, uk % nv, star1, star0


@dataclass
class BaseState:
    qi: torch.Tensor
    verts: torch.Tensor
    normals: torch.Tensor
    energy: torch.Tensor
    clearance: float


class Geometry:
    """Skinned rig + DEC operators: quantised-quaternion FK, LBS, DEC elastic energy, clearance and fold certificates."""

    def __init__(self, cfg: EvoProofConfig, device: torch.device, vertices=None, faces=None, rest=None, parents=None, skin=None):
        self.cfg, self.device = cfg, device
        if rest is None:
            rest, par = default_skeleton(cfg.joints)
        else:
            if parents is None:
                raise ValueError("parents are required with rest_joints")
            rest, par = torch.as_tensor(rest, dtype=F64), torch.as_tensor(parents).long()
        verts, fcs = uv_sphere(cfg.mesh_rings, cfg.mesh_segments) if vertices is None else (torch.as_tensor(vertices, dtype=F64), torch.as_tensor(faces).long())
        nv, nf, self.J = verts.shape[0], fcs.shape[0], rest.shape[0]
        if nv + nf > 6000:
            raise ValueError("mesh too large for dense clearance certificates; decimate below 6000 vertices+faces")
        if skin is None:
            skin = torch.softmax(-((verts[:, None] - rest[None]) ** 2).sum(-1) / (2 * 0.35 ** 2), 1)
        self.par = [int(p) for p in par.tolist()]
        self.rest, self.verts, self.faces, self.w = rest.to(device), verts.to(device), fcs.to(device), torch.as_tensor(skin, dtype=F64).to(device)
        self.rel = self.verts[:, None] - self.rest[None]
        self.off = self.rest - self.rest[torch.tensor([max(p, 0) for p in self.par], device=device)]
        nr = [j for j, p in enumerate(self.par) if p >= 0]
        self.nr, self.par_nr = torch.tensor(nr, device=device), torch.tensor([self.par[j] for j in nr], device=device)
        self.bone_len = (self.rest[self.nr] - self.rest[self.par_nr]).norm(dim=-1)
        self.bone_tol = 1e-9 * (1.0 + float(self.bone_len.max()))
        self.extent = float(self.verts.norm(dim=-1).max())
        self.dec_backend = "cotan-torch"
        try:
            from noosura.physics_pde.fno_dec_fluids import DECConfig, DiscreteExteriorCalculusEngine
            eng = DiscreteExteriorCalculusEngine(verts, fcs, DECConfig(force_fallback=cfg.force_fallback))
            es, ed, s1, s0 = (torch.as_tensor(t).detach().to(device) for t in (eng.edge_src, eng.edge_dst, eng.star1, eng.star0))
            if not (es.shape == ed.shape == s1.shape and s0.shape == (nv,) and bool(torch.isfinite(s1).all()) and bool(torch.isfinite(s0).all())):
                raise ValueError("DEC operator shape mismatch")
            self.src, self.dst, self.star1, self.star0 = es.long(), ed.long(), s1.to(F64).clamp_min(0), s0.to(F64)
            self.dec_backend = f"dec:{eng.backend}"
        except Exception:
            self.src, self.dst, self.star1, self.star0 = (t.to(device) for t in cotan_stars(verts, fcs))
        self.mass = float(self.star0.sum())
        inc = torch.zeros(nv, nf, dtype=F64)
        inc[fcs.reshape(-1), torch.arange(nf).repeat_interleave(3)] = 1.0
        vv, ff = (inc @ inc.T) > 0, (inc.T @ inc) > 0
        vf = (inc @ ff.to(F64)) > 0
        self.adj = torch.cat([torch.cat([vv, vf], 1), torch.cat([vf.T, ff], 1)], 0).to(device)
        self.rest_clearance = self.clearance(self.verts)

    def clearance(self, v: torch.Tensor) -> float:
        """Minimum distance between non-adjacent samples (vertices + face centroids)."""
        pts = torch.cat([v, v[self.faces].mean(1)])
        return float(torch.cdist(pts, pts).masked_fill(self.adj, float("inf")).min())

    def quats(self, y: torch.Tensor) -> torch.Tensor:
        """Axis-angle[...,3J] -> integer quaternions[...,J,4] on the 1/QUANT grid (the exact values that get proven)."""
        th = y.reshape(*y.shape[:-1], self.J, 3)
        ang = th.norm(dim=-1, keepdim=True)
        h = ang / 2
        s = torch.where(ang > 1e-12, torch.sin(h) / ang.clamp_min(1e-12), torch.full_like(ang, 0.5))
        return torch.round(torch.cat([torch.cos(h), s * th], -1) * QUANT).to(torch.int64)

    def rotations(self, qi: torch.Tensor) -> torch.Tensor:
        a, b, c, d = qi.to(F64).unbind(-1)
        rows = quat_rows(a, b, c, d)
        return torch.stack([torch.stack(r, -1) for r in rows], -2) / (a * a + b * b + c * c + d * d)[..., None, None]

    def fk(self, rot: torch.Tensor):
        g, p = [None] * self.J, [None] * self.J
        for j in range(self.J):
            pj = self.par[j]
            if pj < 0:
                g[j], p[j] = rot[:, j], self.rest[j].expand(rot.shape[0], 3)
            else:
                p[j] = p[pj] + g[pj] @ self.off[j]
                g[j] = g[pj] @ rot[:, j]
        return torch.stack(g, 1), torch.stack(p, 1)

    def skin(self, g: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        rot = torch.einsum("njab,vjb->nvja", g, self.rel) + p[:, None]
        return torch.einsum("vj,nvja->nva", self.w, rot)

    def fnormals(self, v: torch.Tensor) -> torch.Tensor:
        t = v[:, self.faces]
        return torch.cross(t[:, :, 1] - t[:, :, 0], t[:, :, 2] - t[:, :, 0], dim=-1)

    def dec_energy(self, v: torch.Tensor) -> torch.Tensor:
        """DEC elastic energy 1/2 sum_e star1_e |d(u)_e|^2 of the displacement from rest, per mesh [N]."""
        ed = v - self.verts
        return 0.5 * (self.star1[None, :, None] * (ed[:, self.dst] - ed[:, self.src]) ** 2).sum((1, 2))

    def realize(self, y: torch.Tensor):
        qi = self.quats(y)
        g, p = self.fk(self.rotations(qi))
        return qi, self.skin(g, p), p

    def base_state(self, y: torch.Tensor) -> BaseState:
        qi, v, _ = self.realize(y)
        return BaseState(qi, v, self.fnormals(v), self.dec_energy(v), min(self.clearance(m) for m in v))

    def measure(self, y: torch.Tensor, bs: BaseState) -> Dict[str, torch.Tensor]:
        """Per-candidate geometry metrics for poses y[K,B,3J] against the base-model meshes."""
        kk, bb, _ = y.shape
        ch = _vram_chunk(kk, self.device)
        acc: Dict[str, List[torch.Tensor]] = {n: [] for n in ("qi", "delta", "com", "gap", "bone", "fold")}
        for i in range(0, kk, ch):
            yy = y[i:i + ch]
            k = yy.shape[0]
            qi, v, p = self.realize(yy.reshape(k * bb, -1))
            v = v.reshape(k, bb, -1, 3)
            d = v - bs.verts
            en = self.dec_energy(v.reshape(k * bb, -1, 3)).reshape(k, bb)
            bl = (p[:, self.nr] - p[:, self.par_nr]).norm(dim=-1).reshape(k, bb, -1)
            fn = self.fnormals(v.reshape(k * bb, -1, 3)).reshape(k, bb, -1, 3)
            acc["qi"].append(qi.reshape(k, bb, self.J, 4))
            acc["delta"].append(d.norm(dim=-1).amax((1, 2)))
            acc["com"].append(((self.star0[None, None, :, None] * d).sum(2) / self.mass).norm(dim=-1).amax(1))
            acc["gap"].append(((en - bs.energy).abs() / (bs.energy + 1e-3)).mean(1))
            acc["bone"].append((bl - self.bone_len).abs().amax((1, 2)))
            acc["fold"].append(((fn * bs.normals).sum(-1) > 0).all(2).all(1))
        return {n: torch.cat(v) for n, v in acc.items()}


def law_trajectory(k: torch.Tensor, c: torch.Tensor, a: torch.Tensor, x0: torch.Tensor, v0: torch.Tensor, steps: int, dt: float) -> torch.Tensor:
    """Semi-implicit symplectic rollout of the cubic oscillator bank; returns x[T,M]."""
    x, v, out = x0.clone(), v0.clone(), []
    for _ in range(steps):
        v = (v - dt * (k * x + a * x ** 3)) / (1 + c * dt)
        x = x + dt * v
        out.append(x)
    return torch.stack(out)


class LawIntegrator:
    """Batched cubic-oscillator rollouts: NVIDIA Warp kernel on CUDA, mathematically identical torch scheme elsewhere."""

    def __init__(self, cfg: EvoProofConfig, device: torch.device):
        self.cfg, self.device, self.dt = cfg, device, 1.0 / cfg.fps
        self.kernel, self.backend = None, "torch"
        if wp is not None and device.type == "cuda" and not cfg.force_fallback:
            try:
                self._build_warp()
                self.backend = "warp"
            except Exception:
                self.kernel = None

    def _build_warp(self) -> None:
        wp.config.quiet = True
        wp.init()

        @wp.kernel
        def rollout_kernel(k: wp.array(dtype=wp.float32), c: wp.array(dtype=wp.float32), a: wp.array(dtype=wp.float32),
                           x0: wp.array(dtype=wp.float32), v0: wp.array(dtype=wp.float32), obs: wp.array2d(dtype=wp.float32),
                           dt: wp.float32, steps: int, nm: int, err: wp.array(dtype=wp.float32), grow: wp.array(dtype=wp.float32)):
            i = wp.tid()
            m = i % nm
            x = x0[m]
            v = v0[m]
            ki = k[i]
            ci = c[i]
            ai = a[i]
            e0 = 0.5 * v * v + 0.5 * ki * x * x + 0.25 * ai * x * x * x * x
            emax = e0
            acc = float(0.0)
            for t in range(steps):
                v = (v - dt * (ki * x + ai * x * x * x)) / (1.0 + ci * dt)
                x = x + dt * v
                d = x - obs[t, m]
                acc += d * d
                emax = wp.max(emax, 0.5 * v * v + 0.5 * ki * x * x + 0.25 * ai * x * x * x * x)
            err[i] = acc / float(steps)
            grow[i] = (emax - e0) / (wp.abs(e0) + 1.0e-3)

        self.kernel = rollout_kernel
        dev = self.device
        k = torch.tensor([[50.0, 120.0], [300.0, 10.0]], dtype=F64, device=dev)
        c = torch.tensor([[1.0, 0.0], [2.0, 5.0]], dtype=F64, device=dev)
        a = torch.tensor([[0.0, 100.0], [20.0, 0.0]], dtype=F64, device=dev)
        x0, v0, obs = torch.tensor([0.3, -0.2], dtype=F64, device=dev), torch.zeros(2, dtype=F64, device=dev), torch.zeros(8, 2, dtype=F64, device=dev)
        w, t = self._warp(k, c, a, x0, v0, obs), self._torch(k, c, a, x0, v0, obs, None, 0.0, 0.0, 0.0, 0.0, False)
        if not (torch.allclose(w[0], t[0], rtol=5e-3, atol=1e-6) and torch.allclose(w[1], t[1], rtol=5e-3, atol=1e-5)):
            raise RuntimeError("warp/torch parity failure")

    def _warp(self, k, c, a, x0, v0, obs):
        kk, mm = k.shape
        flat = lambda t: wp.from_torch(t.reshape(-1).float().contiguous(), dtype=wp.float32)
        err, grow = torch.zeros(kk * mm, device=self.device), torch.zeros(kk * mm, device=self.device)
        dev = wp.device_from_torch(self.device)
        wp.launch(self.kernel, dim=kk * mm, inputs=[flat(k), flat(c), flat(a), flat(x0), flat(v0), wp.from_torch(obs.float().contiguous(), dtype=wp.float32),
                                                    float(self.dt), int(obs.shape[0]), int(mm), wp.from_torch(err), wp.from_torch(grow)], device=dev)
        wp.synchronize_device(dev)
        return err.view(kk, mm).mean(1).to(F64), grow.view(kk, mm).amax(1).to(F64), torch.zeros(kk, dtype=F64, device=self.device)

    def _torch(self, k, c, a, x0, v0, obs, steps, g, drag, wind, gyro, adaptive):
        kk, mm = k.shape
        steps = obs.shape[0] if obs is not None else (steps or self.cfg.attack_steps)
        ct, gt = c + drag, g + drag * wind
        x, v, shift = x0.expand(kk, mm).clone(), v0.expand(kk, mm).clone(), gt * gt / (2 * k)

        def energy(x, v):
            return 0.5 * v * v + 0.5 * k * x * x + 0.25 * a * x ** 4 - gt * x + shift

        e0 = energy(x, v)
        om = torch.sqrt(k + 3 * a * 2 * e0.clamp_min(0) / k).amax(1)
        sub = int(min(8, max(1, math.ceil(self.dt * float(om.max()) / 0.15)))) if adaptive else 1
        h = self.dt / sub
        cs, sn = math.cos(gyro * h), math.sin(gyro * h)
        err, emax = torch.zeros_like(x), e0.clone()
        for t in range(steps * sub):
            v = (v + h * (gt - k * x - a * x ** 3)) / (1 + ct * h)
            if gyro:
                vp = v.view(kk, mm // 2, 2)
                v = torch.stack([cs * vp[..., 0] + sn * vp[..., 1], cs * vp[..., 1] - sn * vp[..., 0]], -1).reshape(kk, mm)
            x = x + h * v
            if obs is not None:
                err = err + (x - obs[t]) ** 2
            emax = torch.maximum(emax, energy(x, v))
        return err.mean(1) / steps, ((emax - e0) / (e0.abs() + 1e-3)).amax(1), h * om

    def rollout(self, k, c, a, x0, v0, obs=None, *, steps=None, g=0.0, drag=0.0, wind=0.0, gyro=0.0, adaptive=False):
        """Return (trajectory error[K], energy growth[K], dt*omega stiffness[K]) for law batch k,c,a[K,M]."""
        if self.kernel is not None and obs is not None and not (g or drag or gyro or adaptive):
            try:
                return self._warp(k, c, a, x0, v0, obs)
            except Exception:
                self.kernel, self.backend = None, "torch"
        return self._torch(k, c, a, x0, v0, obs, steps, g, drag, wind, gyro, adaptive)


@dataclass(frozen=True)
class Attack:
    name: str
    gravity: float = 0.0
    drag: float = 0.0
    wind: float = 0.0
    gyro: float = 0.0
    kick_v: float = 0.0
    kick_pose: float = 0.0


ATTACKS = (
    Attack("gravity_x10", gravity=98.1), Attack("gravity_reversed", gravity=-98.1), Attack("gravity_extreme", gravity=981.0, kick_v=-20.0),
    Attack("wind_vortex", drag=2.0, wind=25.0, gyro=60.0), Attack("wind_vortex_extreme", drag=25.0, wind=-80.0, gyro=400.0),
    Attack("impulse_linear", kick_v=150.0), Attack("impulse_reversed", kick_v=-300.0), Attack("impulse_pose", kick_pose=0.6),
    Attack("storm", gravity=300.0, drag=30.0, wind=-40.0, gyro=150.0, kick_v=300.0, kick_pose=0.9),
)


@dataclass(frozen=True)
class AttackResult:
    name: str
    passed: bool
    failed_checks: Tuple[str, ...]
    metrics: Dict[str, float]


@dataclass(frozen=True)
class RedTeamReport:
    passed: bool
    results: Tuple[AttackResult, ...]
    elapsed_s: float
    attacks: int

    @property
    def failed(self) -> Tuple[str, ...]:
        return tuple(f"{r.name}:{','.join(r.failed_checks)}" for r in self.results if not r.passed)


class RedTeamFalsifier:
    """Attacks the winner with gravity shifts, wind vortices and impulses; any degraded check falsifies it."""

    def __init__(self, engine: "AxiomaticEvoProofEngine"):
        self.engine = engine

    def _random_attacks(self) -> List[Attack]:
        g = torch.Generator().manual_seed(self.engine.cfg.seed + 99)
        u = lambda: float(torch.rand((), generator=g))
        return [Attack(f"random_{i}", gravity=(2 * u() - 1) * 500, drag=40 * u() ** 2, wind=(2 * u() - 1) * 100, gyro=(2 * u() - 1) * 300,
                       kick_v=(2 * u() - 1) * 200, kick_pose=(2 * u() - 1) * 0.8) for i in range(self.engine.cfg.random_attacks)]

    def attack(self, cand: Candidate, ctx: "TaskContext", atk: Attack) -> AttackResult:
        eng, geo, dev = self.engine, self.engine.geo, self.engine.device
        q = lambda v: _frac(v, LAW_Q)
        gam, drag, wind, forc = q(atk.gyro), q(atk.drag), q(atk.wind), q(atk.gravity)
        kt, ct, at = (torch.tensor([float(v) for v in t], dtype=F64, device=dev)[None] for t in (cand.k, cand.c, cand.a))
        sgn_m = torch.where(torch.arange(eng.M, device=dev) % 2 == 0, 1.0, -1.0).to(F64)
        _, grow, hw = eng.integrator.rollout(kt, ct, at, ctx.x0, ctx.v0 + atk.kick_v * sgn_m, None, g=float(forc), drag=float(drag),
                                             wind=float(wind), gyro=float(gam), adaptive=True)
        shift = atk.kick_pose * torch.where(torch.arange(eng.P, device=dev) % 2 == 0, 1.0, -1.0).to(F64)
        ya = ctx.base_pred + ctx.C @ cand.Z.to(dev).T
        bs = geo.base_state(ctx.base_pred + shift)
        m = geo.measure((ya + shift)[None], bs)
        cand2 = replace(cand, qi=m["qi"][0].cpu(), delta=float(m["delta"][0]), clearance=bs.clearance, bone_err=float(m["bone"][0]),
                        fold_ok=bool(m["fold"][0]), growth=float(grow[0]), gamma=gam, drag=drag, forcing=forc, wind=wind)
        cert, _ = eng.gate.certify(cand2)
        fails = list(cert.failures())
        base_ok = not math.isfinite(bs.clearance) or bs.clearance >= 0.05 * geo.rest_clearance
        if "no_intersection" in fails and not base_ok:
            fails.remove("no_intersection")
        tol = eng.cfg.energy_tol + 0.5 * float(hw[0])
        if not math.isfinite(float(grow[0])) or float(grow[0]) > tol:
            fails.append("energy_growth")
        return AttackResult(atk.name, not fails, tuple(fails), {"growth": float(grow[0]), "tol": tol, "delta": cand2.delta, "clearance": bs.clearance})

    def run(self, cand: Candidate, ctx: "TaskContext", deadline: float) -> RedTeamReport:
        t0, attacks, results = time.perf_counter(), list(ATTACKS) + self._random_attacks(), []
        for atk in attacks:
            if time.perf_counter() > deadline:
                results.append(AttackResult(atk.name, False, ("deadline",), {}))
                break
            results.append(self.attack(cand, ctx, atk))
            if not results[-1].passed:
                break
        ok = len(results) == len(attacks) and all(r.passed for r in results)
        return RedTeamReport(ok, tuple(results), time.perf_counter() - t0, len(attacks))


@dataclass
class AdaptationTask:
    contexts: torch.Tensor
    targets: torch.Tensor
    obs: torch.Tensor
    x0: torch.Tensor
    v0: torch.Tensor


@dataclass
class TaskContext:
    N: torch.Tensor
    C: torch.Tensor
    r: int
    base_pred: torch.Tensor
    Y: torch.Tensor
    bs: BaseState
    obs: torch.Tensor
    x0: torch.Tensor
    v0: torch.Tensor
    pose_ref: float
    traj_ref: float
    leak: float


@dataclass
class EvoProofResult:
    accepted: bool
    fallback: bool
    reason: str
    head: torch.Tensor
    adapter: torch.Tensor
    pose: torch.Tensor
    law: Optional[Dict[str, Tuple[float, ...]]]
    fitness: float
    certificate: Optional[ProofCertificate]
    redteam: Optional[RedTeamReport]
    history: List[Dict[str, float]]
    generations: int
    evaluations: int
    elapsed_s: float
    within_budget: bool
    backends: Dict[str, str]
    digest: str

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Run the deployed head (adapted, or the base model after fallback) on contexts[..., F]."""
        return x.to(self.head.dtype).to(self.head.device) @ self.head.T


class AxiomaticEvoProofEngine:
    """K=16 parallel AlphaEvolve adaptations (null-space adapter + symbolic law), proof-gated, red-teamed, base fallback."""

    def __init__(self, config: Optional[EvoProofConfig] = None, *, base_head=None, known_contexts=None, rest_joints=None, parents=None,
                 vertices=None, faces=None, skin_weights=None, **overrides):
        self.cfg = (config or EvoProofConfig()).with_overrides(**overrides)
        cfg, dev = self.cfg, _device(self.cfg.device)
        self.device, self.M = dev, cfg.modes
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(cfg.seed)
        self.geo = Geometry(cfg, dev, vertices, faces, rest_joints, parents, skin_weights)
        self.P = 3 * self.geo.J
        cg = torch.Generator().manual_seed(cfg.seed + 1)
        base_head = torch.randn(self.P, cfg.context_dim, generator=cg, dtype=F64) * 0.05 if base_head is None else torch.as_tensor(base_head)
        if base_head.shape[0] != self.P:
            raise ValueError("base_head rows must equal 3 * joints")
        self.W0, self.F = base_head.to(dev, F64), base_head.shape[1]
        xk = torch.as_tensor(known_contexts) if known_contexts is not None else torch.randn(cfg.known_contexts, self.F, generator=cg, dtype=F64) / math.sqrt(self.F)
        self.Xk = xk.to(dev, F64)
        _, s, vh = torch.linalg.svd(self.Xk, full_matrices=True)
        self.null = vh[int((s > 1e-9 * float(s[0])).sum()):].T.contiguous()
        if self.null.shape[1] < 1:
            raise ValueError("known contexts span the whole context space: no null-space left for adapters")
        self.gate = ProofGate(cfg)
        self.integrator = LawIntegrator(cfg, dev)
        self.redteam = RedTeamFalsifier(self)

    def report(self) -> Dict[str, str]:
        return {"device": str(self.device), "proof": self.gate.backend, "law": self.integrator.backend, "dec": self.geo.dec_backend}

    def _basis(self, X: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Orthonormal null-space basis N[F,r] aligned with the test contexts (Xk @ N == 0)."""
        _, s, vh = torch.linalg.svd(X @ self.null @ self.null.T, full_matrices=False)
        rk = int((s > 1e-9 * max(float(s[0]), 1e-300)).sum())
        r = max(1, min(self.cfg.rank, rk, self.null.shape[1]))
        return (vh[:r].T.contiguous() if rk > 0 else self.null[:, :1]), r

    def synthetic_task(self, seed: Optional[int] = None) -> AdaptationTask:
        """Deterministic test-time shift: hidden null-space adapter plus a hidden cubic-oscillator law."""
        cfg = self.cfg
        g = torch.Generator().manual_seed(cfg.seed + 7 if seed is None else seed)
        x = torch.randn(cfg.test_contexts, self.F, generator=g, dtype=F64)
        x = x / x.norm(dim=1, keepdim=True)
        n = self._basis(x.to(self.device))[0].cpu()
        ztrue = torch.randn(self.P, n.shape[1], generator=g, dtype=F64) * 0.02
        y = x @ self.W0.cpu().T + (x @ n) @ ztrue.T
        i = torch.arange(self.M, dtype=F64)
        k, c, a = 100.0 + 60.0 * i, 0.5 + 0.5 * (i % 3), 50.0 * (i % 4)
        x0, v0 = 0.3 * torch.cos(1.0 + i), torch.zeros(self.M, dtype=F64)
        obs = law_trajectory(k, c, a, x0, v0, cfg.steps, 1.0 / cfg.fps) + 1e-3 * torch.randn(cfg.steps, self.M, generator=g, dtype=F64)
        return AdaptationTask(x, y, obs, x0, v0)

    def _prepare(self, task: AdaptationTask) -> TaskContext:
        dev = self.device
        X, Y = task.contexts.to(dev, F64), task.targets.to(dev, F64)
        n, r = self._basis(X)
        base = X @ self.W0.T
        obs = task.obs.to(dev, F64)
        return TaskContext(n, X @ n, r, base, Y, self.geo.base_state(base), obs, task.x0.to(dev, F64), task.v0.to(dev, F64),
                           float(((base - Y) ** 2).mean()) + 1e-12, float((obs ** 2).mean()) + 1e-12, float((self.Xk @ n).abs().max()))

    def _random_pop(self, n: int, ctx: TaskContext) -> torch.Tensor:
        pr = self.P * ctx.r
        pop = torch.rand(n, pr + self.M * 3, device=self.device, generator=self.gen, dtype=F64)
        pop[:, :pr] = 0.5 + 0.3 * (pop[:, :pr] - 0.5)
        return pop

    def _init_population(self, ctx: TaskContext) -> torch.Tensor:
        """Random unit-cube genomes plus memetic ridge-solution seeds at full, half and quarter strength."""
        pop, pr = self._random_pop(self.cfg.population, ctx), self.P * ctx.r
        zs = torch.linalg.solve(ctx.C.T @ ctx.C + 1e-8 * torch.eye(ctx.r, dtype=F64, device=self.device), ctx.C.T @ (ctx.Y - ctx.base_pred)).T
        for j, s in enumerate((1.0, 0.5, 0.25)):
            if j < pop.shape[0]:
                pop[j, :pr] = (0.5 + s * zs / (2 * self.cfg.adapter_scale)).reshape(-1).clamp(0, 1)
        return pop

    def _decode(self, pop: torch.Tensor, ctx: TaskContext):
        cfg, kk, pr = self.cfg, pop.shape[0], self.P * ctx.r
        z = (pop[:, :pr].view(kk, self.P, ctx.r) - 0.5) * 2 * cfg.adapter_scale
        u, (lo, hi) = pop[:, pr:].view(kk, self.M, 3), cfg.k_range
        q = lambda t: torch.round(t * LAW_Q) / LAW_Q
        return z, q(lo * (hi / lo) ** u[..., 0]).clamp_min(1.0 / LAW_Q), q(cfg.c_max * u[..., 1] ** 2), q(cfg.a_max * u[..., 2] ** 2)

    def _evaluate(self, pop: torch.Tensor, ctx: TaskContext) -> Dict[str, object]:
        """Batched fitness: pose fit + Warp/torch law rollout + DEC energy gap + clearance margin."""
        z, k, c, a = self._decode(pop, ctx)
        pred = ctx.base_pred[None] + torch.einsum("kpr,br->kbp", z, ctx.C)
        pose = ((pred - ctx.Y[None]) ** 2).mean((1, 2))
        m = self.geo.measure(pred, ctx.bs)
        err, grow, _ = self.integrator.rollout(k, c, a, ctx.x0, ctx.v0, ctx.obs)
        clear = ctx.bs.clearance
        viol = torch.relu(2.1 * m["delta"] - clear) / max(clear, 1e-9) if math.isfinite(clear) else torch.zeros_like(m["delta"])
        fit = -(pose / ctx.pose_ref + err / ctx.traj_ref + 2.0 * torch.relu(grow - self.cfg.energy_tol) + 0.05 * m["gap"]
                + 0.2 * m["com"] / self.geo.extent + 5.0 * viol + 5.0 * (~m["fold"]).to(F64))
        fit = torch.nan_to_num(fit, nan=-1e9, posinf=-1e9, neginf=-1e9)
        return {"Z": z, "k": k, "c": c, "a": a, "m": m, "grow": grow, "fit": fit}

    def _candidate(self, pop: torch.Tensor, ev: Dict[str, object], i: int, ctx: TaskContext) -> Candidate:
        m = ev["m"]
        fr = lambda t: tuple(_frac(v, LAW_Q) for v in ev[t][i].tolist())
        return Candidate(pop[i].detach().cpu(), ev["Z"][i].detach().cpu(), fr("k"), fr("c"), fr("a"), m["qi"][i].cpu(), float(m["delta"][i]),
                         ctx.bs.clearance, float(m["bone"][i]), self.geo.bone_tol, bool(m["fold"][i]), float(ev["grow"][i]), ctx.leak)

    def _reproduce(self, parents: torch.Tensor, gen: int, ctx: TaskContext) -> torch.Tensor:
        """Elitism + uniform crossover + annealed sparse Gaussian mutation + one random immigrant."""
        e, gdim, n = parents.shape[0], parents.shape[1], max(0, self.cfg.population - parents.shape[0] - 1)
        d, g = self.device, self.gen
        pa = parents[torch.randint(e, (n,), device=d, generator=g)]
        pb = parents[torch.randint(e, (n,), device=d, generator=g)]
        use = (torch.rand(n, gdim, device=d, generator=g, dtype=F64) < 0.5) & (torch.rand(n, 1, device=d, generator=g, dtype=F64) < self.cfg.crossover_rate)
        sigma = self.cfg.mutation_sigma * (1.0 - 0.8 * gen / max(1, self.cfg.generations))
        hit = torch.rand(n, gdim, device=d, generator=g, dtype=F64) < 0.3
        child = torch.where(use, pb, pa) + hit * sigma * torch.randn(n, gdim, device=d, generator=g, dtype=F64)
        return torch.cat([parents, child, self._random_pop(1, ctx)]).clamp(0.0, 1.0)

    def _finish(self, t0, t_end, **kw) -> EvoProofResult:
        elapsed = time.perf_counter() - t0
        within = time.perf_counter() <= t_end
        release_vram(self.device)
        return EvoProofResult(elapsed_s=elapsed, within_budget=within, backends=self.report(), **kw)

    def _fallback(self, task, reason, t0, t_end, hist, gens, evals, rt=None) -> EvoProofResult:
        head = self.W0.clone()
        pose = task.contexts.to(self.device, F64) @ self.W0.T
        return self._finish(t0, t_end, accepted=False, fallback=True, reason=reason, head=head, adapter=torch.zeros_like(head), pose=pose, law=None,
                            fitness=float("-inf"), certificate=None, redteam=rt, history=hist, generations=gens, evaluations=evals, digest="base")

    def adapt(self, task: Optional[AdaptationTask] = None, *, budget_s: Optional[float] = None) -> EvoProofResult:
        """Evolve, formally certify and red-team an adaptation inside the wall-clock budget; fall back to the base model on any failure."""
        t0, cfg = time.perf_counter(), self.cfg
        budget = cfg.budget_s if budget_s is None else budget_s
        task = task if task is not None else self.synthetic_task()
        t_end, t_evo = t0 + budget, t0 + budget * (1.0 - cfg.reserve_frac)
        hist, evals, gens = [], 0, 0
        try:
            ctx, certs, best, stale = self._prepare(task), {}, None, 0
            pop = self._init_population(ctx)
            for gens in range(1, cfg.generations + 1):
                ev = self._evaluate(pop, ctx)
                evals += pop.shape[0]
                fit, elites, rejected = ev["fit"], [], 0
                for i in torch.argsort(fit, descending=True).tolist()[: cfg.elite * 3]:
                    if len(elites) >= cfg.elite or time.perf_counter() > t_end:
                        break
                    cand = self._candidate(pop, ev, i, ctx)
                    if cand.key not in certs:
                        certs[cand.key] = self.gate.certify(cand)
                    cert, cz = certs[cand.key]
                    if cz is None:
                        rejected += 1
                        continue
                    elites.append(i)
                    if best is None or float(fit[i]) > best[0] + 1e-9:
                        best, stale = (float(fit[i]), cand, cert), -1
                stale += 1
                hist.append({"gen": gens, "best": float(fit.max()), "mean": float(fit.mean()), "elites": len(elites), "rejected": rejected,
                             "t": round(time.perf_counter() - t0, 4)})
                if time.perf_counter() > t_evo or stale >= cfg.patience:
                    break
                pop = self._reproduce(pop[elites], gens, ctx) if elites else self._random_pop(cfg.population, ctx)
            if best is None:
                return self._fallback(task, "no candidate passed the formal proof gate", t0, t_end, hist, gens, evals)
            rt = self.redteam.run(best[1], ctx, t_end)
            if not rt.passed:
                return self._fallback(task, "red-team falsified winner: " + "; ".join(rt.failed), t0, t_end, hist, gens, evals, rt)
            fit, cand, cert = best
            zc = cand.Z.to(self.device)
            law = {n: tuple(float(v) for v in getattr(cand, n)) for n in ("k", "c", "a")}
            adapter = zc @ ctx.N.T
            return self._finish(t0, t_end, accepted=True, fallback=False, reason="certified and survived red-team", head=self.W0 + adapter, adapter=adapter,
                                pose=ctx.base_pred + ctx.C @ zc.T, law=law, fitness=fit, certificate=cert, redteam=rt, history=hist, generations=gens,
                                evaluations=evals, digest=cand.key)
        except Exception as exc:
            return self._fallback(task, f"{type(exc).__name__}: {exc}", t0, t_end, hist, gens, evals)

    def physics_ir(self, result: EvoProofResult):
        """Best-effort PhysicsIR export of the proven law through the symbolic engine; None when unavailable."""
        if result.law is None:
            return None
        try:
            from noosura.architecture.symbolic_egraph_discovery import PhysicsIR, SymbolicConfig, SymbolicLawDiscoveryEngine
            eng = SymbolicLawDiscoveryEngine(SymbolicConfig.tiny_local())
            names = [f"{s}{m}" for m in range(self.M) for s in ("x", "v")]
            k, c, a = result.law["k"], result.law["c"], result.law["a"]
            eqs = []
            for m in range(self.M):
                eqs += [eng.parse(f"v{m}", names), eng.parse(f"-{k[m]!r}*x{m} - {c[m]!r}*v{m} - {a[m]!r}*x{m}**3", names)]
            return PhysicsIR(names, names, eqs, "ode", None)
        except Exception:
            return None

    def certify(self, seed: int = 0) -> Dict[str, float]:
        """Self-test: adapt a synthetic shift, check null-space preservation, proof soundness on known-bad laws and the budget."""
        task = self.synthetic_task(seed)
        res = self.adapt(task)
        ctx = self._prepare(task)
        fr, gate = Fraction, self.gate
        z = lambda v: (fr(v),) * self.M
        zero = fr(0)
        good = gate.prove_law(z(100), z(1), z(50), zero, zero, zero, zero)
        bad_c = gate.prove_law(z(100), z(-1), z(0), zero, zero, zero, zero)
        bad_k = gate.prove_law(z(-100), z(1), z(0), zero, zero, zero, zero)
        storm = gate.prove_law(z(100), z(1), z(50), fr(400), fr(25), fr(981), fr(-80))
        margin = gate.prove_margin(0.5, 0.1) and not gate.prove_margin(0.1, 0.2)
        consistent = res.fallback or (res.accepted and res.certificate is not None and res.certificate.ok and res.redteam is not None and res.redteam.passed)
        out = {"accepted": float(res.accepted), "fallback": float(res.fallback), "elapsed_s": res.elapsed_s, "within_budget": float(res.within_budget),
               "generations": float(res.generations), "evaluations": float(res.evaluations), "null_space_leak": ctx.leak,
               "isometry_lemma": float(gate.isometry_lemma), "good_law_proved": float(good == (True, True)), "unstable_law_rejected": float(not bad_c[0]),
               "unbounded_law_rejected": float(not bad_k[1]), "storm_law_proved": float(storm == (True, True)), "margin_sound": float(margin),
               "attacks_run": float(len(res.redteam.results)) if res.redteam is not None else 0.0}
        out["ok"] = float(consistent and res.within_budget and ctx.leak <= 1e-8 and gate.isometry_lemma and good == (True, True) and not bad_c[0]
                          and not bad_k[1] and storm == (True, True) and margin)
        return out

    def release(self) -> None:
        self.gate.cache.clear()
        release_vram(self.device)


def adapt_with_proofs(task: Optional[AdaptationTask] = None, config: Optional[EvoProofConfig] = None, **overrides) -> EvoProofResult:
    """One-shot helper: build the engine and adapt (synthetic task when none is given)."""
    return AxiomaticEvoProofEngine(config, **overrides).adapt(task)


def evo_proof_backends() -> Dict[str, str]:
    """Report optional backends used by the proof engine."""
    return {"z3": z3.get_version_string() if z3 is not None else "absent", "warp": getattr(wp, "__version__", "present") if wp is not None else "absent",
            "cuda": str(torch.cuda.is_available())}
