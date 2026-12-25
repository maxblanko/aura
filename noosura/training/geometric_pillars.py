"""Nine information-theoretic and geometric learning pillars with cosine tier curriculum (POET, SE(3) quotient, holography, Stiefel, DreamCoder, MDL, Noether, empowerment, distillation)."""
from __future__ import annotations

import contextlib
import dataclasses
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GENOME_DIM = 12
TIERS = (1, 2, 3, 4, 5)
EPS = 1e-8
LN2 = math.log(2.0)
VRAM_GUARD_BYTES = 8 * 1024 ** 3

__all__ = [
    "GeometricPillarsConfig", "CosineCurriculum", "TaskBatch", "POETTaskMutator", "QuotientOutput", "LieQuotientProjector",
    "HolographicOutput", "HolographicBoundaryEncoder", "SuperpositionOutput", "StiefelSuperpositionLayer", "Primitive",
    "ExtractionReport", "DreamCoderPrimitiveExtractor", "SolomonoffMDLLoss", "CanonicalAngleAction", "NoetherCanonicalLoss",
    "EmpowermentOutput", "EmpowermentBottleneckObjective", "DistilledPolicy", "SearchPolicyDistiller", "GeometricPillars",
    "build_geometric_pillars", "farthest_point_sample", "stiefel_retract", "stiefel_tangent", "stiefel_distance",
    "noether_charges", "kinematic_program", "skinning_program", "pde_programs", "negotiate_dtype", "autocast_context",
    "make_scaler", "guarded_batch", "release_vram", "geometric_backends",
]


# ----------------------------------------------------------------------------- hardware
def _device(device: Optional[Any] = None) -> torch.device:
    if device is None or (isinstance(device, str) and device.strip().lower() in ("", "auto")):
        return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def negotiate_dtype(device: Any) -> torch.dtype:
    """bfloat16 on Ampere+, float16 on Turing/Volta, float32 on CPU/MPS."""
    d = _device(device)
    if d.type != "cuda":
        return torch.float32
    return torch.bfloat16 if tuple(torch.cuda.get_device_capability(d)) >= (8, 0) else torch.float16


@contextlib.contextmanager
def autocast_context(device: Any) -> Iterator[None]:
    """Autocast with the negotiated dtype on CUDA; no-op elsewhere."""
    d = _device(device)
    if d.type != "cuda":
        yield
        return
    with torch.autocast("cuda", dtype=negotiate_dtype(d)):
        yield


def make_scaler(device: Any) -> torch.amp.GradScaler:
    """GradScaler enabled only for float16 on CUDA."""
    d = _device(device)
    return torch.amp.GradScaler("cuda", enabled=d.type == "cuda" and negotiate_dtype(d) == torch.float16)


def guarded_batch(requested: int, device: Optional[Any] = None, floor: int = 1) -> int:
    """Scale the batch down when free VRAM falls below 8 GB."""
    d = _device(device)
    if d.type == "cuda":
        free, _ = torch.cuda.mem_get_info(d)
        if free < VRAM_GUARD_BYTES:
            requested = int(requested * max(free / VRAM_GUARD_BYTES, 0.0625))
    return max(floor, int(requested))


def release_vram(device: Optional[Any] = None) -> None:
    """Free cached CUDA memory after a job."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def geometric_backends() -> Dict[str, str]:
    """Report which optional noosura backends resolve for this module."""
    out = {"device": "cuda" if torch.cuda.is_available() else "cpu", "dtype": str(negotiate_dtype(_device()))}
    for key, mod in (("asset_verifier", "noosura.verifiers.asset_verifier"), ("graphics_generator", "noosura.data_factory.graphics_generator"),
                     ("axiomatic_evo_proof", "noosura.evo_proof_engine.axiomatic_evo_proof")):
        try:
            __import__(mod)
            out[key] = "available"
        except ImportError:
            out[key] = "unavailable"
    return out


# ----------------------------------------------------------------------------- config and curriculum
@dataclass
class GeometricPillarsConfig:
    """Hyper-parameters for all nine pillars."""
    seed: int = 0
    device: Optional[str] = None
    total_steps: int = 20000
    early_tiers: Tuple[int, ...] = (1, 2)
    late_tiers: Tuple[int, ...] = (3, 4, 5)
    genome_dim: int = GENOME_DIM
    poet_pool: int = 128
    poet_sigma: float = 0.12
    poet_target: float = 0.5
    poet_width: float = 0.25
    poet_min_c: float = 0.1
    poet_max_c: float = 0.9
    poet_novelty: float = 0.5
    poet_loss_ref: float = 1.0
    poet_attempts: int = 6
    poet_reeval: int = 10
    verifier_overrides: Dict[str, Any] = field(default_factory=dict)
    holo_channels: int = 8
    holo_latent: int = 64
    holo_hidden: int = 128
    holo_delta: float = 2.0
    holo_area: float = 1.0
    stiefel_dim: int = 64
    stiefel_blocks: int = 4
    stiefel_k: int = 128
    mdl_bits: float = 8.0
    mdl_final_rank: float = 0.25
    noether_layers: int = 3
    noether_hidden: int = 32
    state_dim: int = 12
    action_dim: int = 4
    emp_latent: int = 16
    emp_hidden: int = 64
    emp_horizon: int = 4
    emp_bits: Tuple[float, float] = (32.0, 8.0)
    distill_hidden: int = 256
    distill_depth: int = 3
    distill_lr: float = 1e-3
    distill_buffer: int = 65536
    distill_fallback_weight: float = 0.25
    pillar_weights: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "stiefel": (1.0, 0.3), "noether": (1.0, 0.4), "holographic": (0.1, 0.5), "mdl": (0.05, 0.5), "empowerment": (0.05, 0.3)})

    def __post_init__(self) -> None:
        if not self.early_tiers or not self.late_tiers or not set(self.early_tiers + self.late_tiers) <= set(TIERS):
            raise ValueError("early_tiers/late_tiers must be non-empty subsets of 1..5")
        if set(self.early_tiers) & set(self.late_tiers):
            raise ValueError("early_tiers and late_tiers must be disjoint")

    def with_overrides(self, **kw: Any) -> "GeometricPillarsConfig":
        """Return a copy with validated field overrides."""
        bad = set(kw) - {f.name for f in dataclasses.fields(self)}
        if bad:
            raise TypeError(f"unknown config fields: {sorted(bad)}")
        return dataclasses.replace(self, **kw)

    @classmethod
    def tiny_local(cls, **kw: Any) -> "GeometricPillarsConfig":
        """CPU-sized preset for local pytest runs."""
        base = dict(total_steps=200, poet_pool=16, holo_latent=16, holo_hidden=32, stiefel_dim=16, stiefel_blocks=2, stiefel_k=16,
                    noether_hidden=16, emp_hidden=32, emp_horizon=2, distill_hidden=64, distill_depth=2, distill_buffer=4096)
        base.update(kw)
        return cls(**base)

    @staticmethod
    def resolve(config: Optional["GeometricPillarsConfig"], overrides: Mapping[str, Any]) -> "GeometricPillarsConfig":
        """Resolve optional config plus keyword overrides."""
        cfg = config if config is not None else GeometricPillarsConfig()
        return cfg.with_overrides(**overrides) if overrides else cfg


class CosineCurriculum:
    """Cosine schedule mixing Tiers 1-2 (early) into Tiers 3-5 (late)."""

    def __init__(self, total_steps: int, early_tiers: Sequence[int] = (1, 2), late_tiers: Sequence[int] = (3, 4, 5)):
        self.total = max(int(total_steps), 1)
        self.early, self.late = tuple(early_tiers), tuple(late_tiers)

    def progress(self, step: int) -> float:
        return min(max(step / max(self.total - 1, 1), 0.0), 1.0)

    def late_mix(self, step: int) -> float:
        return 0.5 * (1.0 - math.cos(math.pi * self.progress(step)))

    def blend(self, early: float, late: float, step: int) -> float:
        m = self.late_mix(step)
        return early * (1.0 - m) + late * m

    def tier_weights(self, step: int) -> torch.Tensor:
        m, w = self.late_mix(step), torch.zeros(len(TIERS))
        for t in self.early:
            w[t - 1] = (1.0 - m) / len(self.early)
        for t in self.late:
            w[t - 1] = m / len(self.late)
        return w

    def sample_tiers(self, n: int, step: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        w = self.tier_weights(step).clamp_min(1e-9)
        return torch.multinomial(w, n, replacement=True, generator=generator) + 1


def _mlp(din: int, dh: int, dout: int, depth: int = 2) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = din
    for _ in range(depth):
        layers += [nn.Linear(d, dh), nn.SiLU()]
        d = dh
    return nn.Sequential(*layers, nn.Linear(d, dout))


# ----------------------------------------------------------------------------- 1. POET
@dataclass
class TaskBatch:
    """Verified task genomes [n,D], tiers [n], parent pool index [n] (-1 = fresh), rejected count."""
    genomes: torch.Tensor
    tiers: torch.Tensor
    parents: torch.Tensor
    rejected: int


class POETTaskMutator:
    """Open-ended co-evolutionary curriculum at the zone of proximal development, gated by the asset verifier."""

    def __init__(self, config: Optional[GeometricPillarsConfig] = None, *, verify_fn: Optional[Callable[[np.ndarray, int], bool]] = None, **overrides: Any):
        self.cfg = GeometricPillarsConfig.resolve(config, overrides)
        c = self.cfg
        self.curriculum = CosineCurriculum(c.total_steps, c.early_tiers, c.late_tiers)
        self.gen = torch.Generator().manual_seed(c.seed)
        self.pool_g, self.pool_t, self.pool_c = torch.empty(0, c.genome_dim), torch.empty(0, dtype=torch.long), torch.empty(0)
        self.verify_fn, self.gate_backend, self.rejected, self._verifier = verify_fn, "callable" if verify_fn else "unresolved", 0, None

    def competence(self, loss: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + loss.float().clamp_min(0.0) / self.cfg.poet_loss_ref)

    def zpd(self, comp: torch.Tensor) -> torch.Tensor:
        return torch.exp(-(((comp - self.cfg.poet_target) / self.cfg.poet_width) ** 2))

    @staticmethod
    def novelty(g: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if ref.shape[0] == 0:
            return torch.ones(g.shape[0])
        d = torch.cdist(g, ref)
        return d.topk(min(4, ref.shape[0]), dim=1, largest=False).values.mean(1) / math.sqrt(g.shape[1])

    def fitness(self) -> torch.Tensor:
        return self.zpd(self.pool_c) * (1.0 + self.cfg.poet_novelty * self.novelty(self.pool_g, self.pool_g))

    def _candidates(self, m: int, step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        D, g = self.cfg.genome_dim, self.gen
        if self.pool_g.shape[0] == 0:
            return torch.rand(m, D, generator=g), torch.full((m,), -1, dtype=torch.long)
        prob = self.fitness() + 1e-6
        pi = torch.multinomial(prob, m, replacement=True, generator=g)
        mate = self.pool_g[torch.multinomial(prob, m, replacement=True, generator=g)]
        par = self.pool_g[pi]
        sigma = self.cfg.poet_sigma * (1.0 - 0.5 * self.curriculum.late_mix(step))
        noise = torch.randn(m, D, generator=g) * sigma
        op = torch.randint(0, 3, (m,), generator=g)[:, None]
        child = torch.where(op == 0, par + noise, par)
        child = torch.where(op == 1, torch.where(torch.rand(m, D, generator=g) < 0.5, par, mate) + 0.25 * noise, child)
        pick = torch.rand(m, D, generator=g) < (2.0 / D)
        pick[torch.arange(m), torch.randint(0, D, (m,), generator=g)] = True
        child = torch.where((op == 2) & pick, torch.rand(m, D, generator=g), child)
        return child.clamp(0.0, 1.0), pi

    def _resolve_gate(self) -> Callable[[np.ndarray, int], bool]:
        if self.verify_fn is not None:
            return self.verify_fn
        try:
            from noosura.data_factory.graphics_generator import FactoryConfig, GraphicsDataFactory, TieredCandidateGenerator
            fc = FactoryConfig(seed=self.cfg.seed, tiny_local=True)
            factory = GraphicsDataFactory(fc)
            gens = {t: TieredCandidateGenerator(fc, t) for t in TIERS}
        except (ImportError, TypeError, AttributeError, ValueError, OSError) as exc:
            self.gate_backend = f"structural({type(exc).__name__})"
            self.verify_fn = lambda genome, tier: True
            return self.verify_fn

        def gate(genome: np.ndarray, tier: int) -> bool:
            try:
                return bool(factory.gate.evaluate(genome, gens[tier].decode(genome)).passed)
            except (ValueError, RuntimeError, ArithmeticError):
                return False
        self.gate_backend, self.verify_fn = "asset_verifier", gate
        return gate

    def bundle_gate(self, bundle: Any) -> bool:
        """Gate an externally supplied AssetBundle through the AssetVerifier."""
        from noosura.verifiers.asset_verifier import AssetVerifier, VerifierConfig
        if self._verifier is None:
            self._verifier = AssetVerifier(VerifierConfig().with_overrides(**self.cfg.verifier_overrides))
        return bool(self._verifier.verify(bundle).passed)

    def _gate(self, g: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ok = g.isfinite().all(1) & (g >= 0).all(1) & (g <= 1).all(1)
        fn = self._resolve_gate()
        for i in torch.nonzero(ok).flatten().tolist():
            ok[i] = bool(fn(g[i].numpy().astype(np.float64), int(t[i])))
        return ok

    def propose(self, n: int, step: int = 0) -> TaskBatch:
        """Mutate fitness-selected parents, assign cosine-scheduled tiers, keep only verifier-passing tasks."""
        gs, ts, ps, rejected = [], [], [], 0
        for _ in range(self.cfg.poet_attempts):
            need = n - sum(x.shape[0] for x in gs)
            if need <= 0:
                break
            g, p = self._candidates(need * 2, step)
            t = self.curriculum.sample_tiers(g.shape[0], step, self.gen)
            ok = self._gate(g, t)
            rejected += int((~ok).sum())
            gs.append(g[ok]), ts.append(t[ok]), ps.append(p[ok])
        self.rejected += rejected
        D = self.cfg.genome_dim
        g = torch.cat(gs) if gs else torch.empty(0, D)
        t = torch.cat(ts) if ts else torch.empty(0, dtype=torch.long)
        p = torch.cat(ps) if ps else torch.empty(0, dtype=torch.long)
        return TaskBatch(g[:n], t[:n], p[:n], rejected)

    def observe(self, genomes: torch.Tensor, tiers: torch.Tensor, losses: torch.Tensor) -> int:
        """Admit tasks whose learner competence is inside the minimal criterion band; returns admitted count."""
        comp = self.competence(losses.detach().cpu())
        keep = (comp >= self.cfg.poet_min_c) & (comp <= self.cfg.poet_max_c)
        self.pool_g = torch.cat([self.pool_g, genomes.detach().cpu()[keep].float()])
        self.pool_t = torch.cat([self.pool_t, tiers.detach().cpu()[keep].long()])
        self.pool_c = torch.cat([self.pool_c, comp[keep]])
        self._trim()
        return int(keep.sum())

    def _trim(self) -> None:
        cap = self.cfg.poet_pool
        if self.pool_g.shape[0] > cap:
            idx = self.fitness().topk(cap).indices
            self.pool_g, self.pool_t, self.pool_c = self.pool_g[idx], self.pool_t[idx], self.pool_c[idx]

    def reevaluate(self, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        """POET transfer: re-score the pool under the current learner and retire mastered tasks."""
        if self.pool_g.shape[0] == 0:
            return
        comp = self.competence(loss_fn(self.pool_g, self.pool_t).detach().cpu())
        self.pool_c = 0.5 * self.pool_c + 0.5 * comp
        keep = self.pool_c <= self.cfg.poet_max_c
        self.pool_g, self.pool_t, self.pool_c = self.pool_g[keep], self.pool_t[keep], self.pool_c[keep]

    def step(self, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], n: int, step: int) -> Dict[str, float]:
        """One propose -> evaluate -> admit -> (periodic) transfer cycle."""
        batch = self.propose(n, step)
        admitted = 0
        if batch.genomes.shape[0]:
            admitted = self.observe(batch.genomes, batch.tiers, loss_fn(batch.genomes, batch.tiers))
        if self.cfg.poet_reeval and step % self.cfg.poet_reeval == 0:
            self.reevaluate(loss_fn)
        zpd = float(self.zpd(self.pool_c).mean()) if self.pool_c.numel() else 0.0
        return {"proposed": float(batch.genomes.shape[0]), "rejected": float(batch.rejected), "admitted": float(admitted),
                "pool": float(self.pool_g.shape[0]), "zpd_mass": zpd, "late_mix": self.curriculum.late_mix(step)}


# ----------------------------------------------------------------------------- 2. SE(3) quotient
@dataclass
class QuotientOutput:
    """canonical [B,N,3], rotation [B,3,3], translation [B,1,3], invariants [B,N,K], scale [B,1,1]."""
    canonical: torch.Tensor
    rotation: torch.Tensor
    translation: torch.Tensor
    invariants: torch.Tensor
    scale: torch.Tensor


class LieQuotientProjector(nn.Module):
    """Projects point sets onto SE(3)-invariant quotient coordinates via a moment-based canonical frame."""

    def __init__(self, *, normalize_scale: bool = False, eps: float = 1e-9):
        super().__init__()
        self.normalize_scale, self.eps = normalize_scale, eps

    def frame(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Canonical (R, centroid, rms scale); the frame is a stop-gradient constant (eigh stability)."""
        with torch.no_grad():
            xd = x.detach().double()
            B, N, _ = xd.shape
            w = torch.full((B, N), 1.0 / N, dtype=xd.dtype, device=xd.device) if mask is None else mask.double() / mask.double().sum(1, keepdim=True).clamp_min(1)
            c = (w[..., None] * xd).sum(1, keepdim=True)
            xc = xd - c
            cov = torch.einsum("bn,bni,bnj->bij", w, xc, xc)
            tr = cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(self.eps)
            cov = cov + (self.eps * tr)[:, None, None] * torch.eye(3, dtype=xd.dtype, device=xd.device)
            ev = torch.linalg.eigh(cov)[1].flip(-1)
            skew = (w[..., None] * (xc @ ev).pow(3)).sum(1)
            ev = ev * torch.where(skew < 0, -torch.ones_like(skew), torch.ones_like(skew))[:, None, :]
            det = torch.linalg.det(ev).sign()[:, None, None]
            ev = torch.cat([ev[..., :2], ev[..., 2:] * det], -1)
            s = (w * xc.pow(2).sum(-1)).sum(1).sqrt().clamp_min(1e-9)[:, None, None]
        return ev.to(x.dtype), c.to(x.dtype), s.to(x.dtype)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, features: Optional[torch.Tensor] = None) -> QuotientOutput:
        x = x.float()
        R, c, s = self.frame(x, mask)
        canon = (x - c) @ R
        if self.normalize_scale:
            canon = canon / s
        inv = torch.cat([canon, canon.norm(dim=-1, keepdim=True)] + ([features.float()] if features is not None else []), -1)
        return QuotientOutput(canon, R, c, inv, s)

    def lift(self, canonical: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact inverse of the projection."""
        y = canonical * scale if (self.normalize_scale and scale is not None) else canonical
        return y @ rotation.transpose(-1, -2) + translation

    @staticmethod
    def vectors(v: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """Express world vectors [B,N,3] in the canonical frame."""
        return v @ rotation

    def equivariance_error(self, x: torch.Tensor, seed: int = 0) -> float:
        """Max |canon(gx) - canon(x)| for a random g in SE(3)."""
        g = torch.Generator().manual_seed(seed)
        q, r = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=x.dtype))
        q = q * torch.sign(torch.diagonal(r))
        if torch.linalg.det(q) < 0:
            q[:, 2] = -q[:, 2]
        t = torch.randn(1, 1, 3, generator=g, dtype=x.dtype)
        q, t = q.to(x.device), t.to(x.device)
        with torch.no_grad():
            a, b = self(x).canonical, self(x @ q.T + t).canonical
        return float((a - b).abs().max())

    @staticmethod
    def capacity_report(num_points: int) -> Dict[str, float]:
        """Ambient vs quotient dimension (SE(3) removes 6 gauge degrees of freedom)."""
        amb = 3.0 * num_points
        return {"ambient_dim": amb, "quotient_dim": amb - 6.0, "removed_dims": 6.0, "capacity_ratio": amb / max(amb - 6.0, 1.0)}


# ----------------------------------------------------------------------------- 3. holography
def farthest_point_sample(x: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic farthest-point indices [B,k] from points [B,N,3]."""
    B, N, _ = x.shape
    k = min(k, N)
    ar = torch.arange(B, device=x.device)
    idx = torch.zeros(B, k, dtype=torch.long, device=x.device)
    dist = torch.full((B, N), float("inf"), device=x.device, dtype=x.dtype)
    far = torch.zeros(B, dtype=torch.long, device=x.device)
    for i in range(k):
        idx[:, i] = far
        dist = torch.minimum(dist, (x - x[ar, far][:, None, :]).pow(2).sum(-1))
        far = dist.argmax(-1)
    return idx


def _fourier(x: torch.Tensor, n: int) -> torch.Tensor:
    f = (2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)) * math.pi
    a = x[..., None] * f
    return torch.cat([x, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


@dataclass
class HolographicOutput:
    """bulk [B,Nq,C], latent [B,Nb,D], depth z [B,Nq], boundary_recon [B,Nb,C], entropy (effective rank) [B], area_bound."""
    bulk: torch.Tensor
    latent: torch.Tensor
    depth: torch.Tensor
    boundary_recon: torch.Tensor
    entropy: torch.Tensor
    area_bound: float


class HolographicBoundaryEncoder(nn.Module):
    """AdS/CFT-style boundary-to-bulk encoding: bulk-to-boundary propagator K=(z/(z^2+d^2))^Delta over a boundary latent."""

    def __init__(self, channels: int, latent: int = 64, hidden: int = 128, *, delta: float = 2.0, area_coeff: float = 1.0, fourier: int = 4, chunk: int = 4096):
        super().__init__()
        pe = 3 + 6 * fourier
        self.fourier, self.area_coeff, self.chunk = fourier, area_coeff, chunk
        self.log_delta = nn.Parameter(torch.tensor(math.log(delta)))
        self.enc, self.dec = _mlp(pe + channels, hidden, latent), _mlp(latent + pe + 2, hidden, channels)

    @staticmethod
    def _normalize(b: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = b.mean(1, keepdim=True)
        s = (b - c).norm(dim=-1).amax(1)[:, None, None].clamp_min(1e-6)
        return (b - c) / s, (q - c) / s

    def encode(self, b: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        """Boundary operator sources -> boundary latent [B,Nb,D] (inputs already normalised)."""
        return self.enc(torch.cat([_fourier(b, self.fourier), val], -1))

    def reconstruct(self, latent: torch.Tensor, b: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bulk field at queries via radial depth z = distance to the boundary; z->0 recovers boundary values."""
        delta, outs, zs = self.log_delta.exp(), [], []
        for s in range(0, q.shape[1], self.chunk):
            qq = q[:, s:s + self.chunk]
            d = (qq[:, :, None] - b[:, None]).pow(2).sum(-1).clamp_min(1e-12).sqrt()
            z = d.min(-1).values.clamp_min(1e-6)
            w = (delta * (z.log()[..., None] - (z[..., None] ** 2 + d ** 2).log())).softmax(-1)
            h = torch.cat([w @ latent, _fourier(qq, self.fourier), z[..., None], z.log()[..., None]], -1)
            outs.append(self.dec(h)), zs.append(z)
        return torch.cat(outs, 1), torch.cat(zs, 1)

    def entropy(self, latent: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Spectral effective rank of the latent versus the Ryu-Takayanagi-style area bound c*Nb^(2/3)."""
        p = torch.linalg.svdvals(latent.float() - latent.float().mean(1, keepdim=True)).pow(2)
        p = p / (p.sum(-1, keepdim=True) + EPS)
        return torch.exp(-(p * (p + EPS).log()).sum(-1)), self.area_coeff * latent.shape[1] ** (2.0 / 3.0)

    def forward(self, boundary_pos: torch.Tensor, boundary_val: torch.Tensor, query: Optional[torch.Tensor] = None) -> HolographicOutput:
        b, q = self._normalize(boundary_pos.float(), (boundary_pos if query is None else query).float())
        lat = self.encode(b, boundary_val.float())
        bulk, depth = self.reconstruct(lat, b, q)
        rec = bulk if query is None else self.reconstruct(lat, b, b)[0]
        ent, bound = self.entropy(lat)
        return HolographicOutput(bulk, lat, depth, rec, ent, bound)

    def loss(self, out: HolographicOutput, boundary_val: torch.Tensor, target_bulk: Optional[torch.Tensor] = None, *, entropy_weight: float = 0.1) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Boundary consistency + bulk reconstruction + area-law penalty."""
        bnd = F.mse_loss(out.boundary_recon, boundary_val.float())
        blk = F.mse_loss(out.bulk, target_bulk.float()) if target_bulk is not None else out.bulk.new_zeros(())
        area = F.relu(out.entropy - out.area_bound).mean() / max(out.area_bound, 1.0)
        return bnd + blk + entropy_weight * area, {"boundary": float(bnd), "bulk": float(blk), "area": float(area)}


# ----------------------------------------------------------------------------- 4. Stiefel superposition
def stiefel_retract(w: torch.Tensor) -> torch.Tensor:
    """Polar retraction onto the Stiefel manifold (batched over leading dims)."""
    u, _, vh = torch.linalg.svd(w.float(), full_matrices=False)
    return (u @ vh).to(w.dtype)


def stiefel_tangent(w: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Project an ambient gradient onto the Stiefel tangent space at w."""
    a = w.transpose(-1, -2) @ g
    return g - w @ (0.5 * (a + a.transpose(-1, -2)))


def stiefel_distance(w: torch.Tensor) -> torch.Tensor:
    """||W^T W - I||_F^2 per matrix."""
    eye = torch.eye(w.shape[-1], dtype=w.dtype, device=w.device)
    return (w.transpose(-1, -2) @ w - eye).pow(2).sum((-1, -2))


@dataclass
class SuperpositionOutput:
    """y [...,D], code [...,G*D] (Top-K sparse), mask [...,G*D] bool, reconstruction MSE."""
    y: torch.Tensor
    code: torch.Tensor
    mask: torch.Tensor
    reconstruction: torch.Tensor


class StiefelSuperpositionLayer(nn.Module):
    """Union of G orthonormal (Stiefel) bases forming a tight frame with Top-K sparse overcomplete coding."""

    def __init__(self, dim: int, blocks: int = 4, k: Optional[int] = None, out_dim: Optional[int] = None):
        super().__init__()
        self.dim, self.blocks = dim, blocks
        self.k_target = min(k if k is not None else dim, blocks * dim)
        self.k_eff = blocks * dim
        self.basis = nn.Parameter(torch.linalg.qr(torch.randn(blocks, dim, dim))[0])
        self.out = nn.Linear(dim, out_dim) if out_dim is not None else nn.Identity()
        off = torch.block_diag(*[torch.ones(dim, dim)] * blocks) < 0.5
        self.register_buffer("off_block", off, persistent=False)

    def anneal(self, progress: float) -> None:
        """Linearly tighten sparsity from dense (G*D) to the target K."""
        full = self.blocks * self.dim
        self.k_eff = int(round(full - (full - self.k_target) * min(max(progress, 0.0), 1.0)))

    def forward(self, x: torch.Tensor) -> SuperpositionOutput:
        lead = x.shape[:-1]
        z = torch.einsum("...d,gcd->...gc", x, self.basis).reshape(*lead, self.blocks * self.dim)
        if self.k_eff < z.shape[-1]:
            with torch.no_grad():
                thr = z.abs().topk(self.k_eff, dim=-1).values[..., -1:]
            mask = z.abs() >= thr
        else:
            mask = torch.ones_like(z, dtype=torch.bool)
        code = z * mask
        xh = torch.einsum("...gc,gcd->...d", code.reshape(*lead, self.blocks, self.dim), self.basis) / self.blocks
        return SuperpositionOutput(self.out(xh), code, mask, F.mse_loss(xh, x.detach()))

    def penalty(self, coherence_weight: float = 0.1) -> torch.Tensor:
        """Stiefel orthogonality + inter-block coherence above the 1/sqrt(D) Welch level."""
        pen = stiefel_distance(self.basis).mean()
        if self.blocks > 1:
            gram = self.basis.reshape(-1, self.dim) @ self.basis.reshape(-1, self.dim).T
            pen = pen + coherence_weight * F.relu(gram.abs() - 1.0 / math.sqrt(self.dim)).pow(2)[self.off_block].mean()
        return pen

    @torch.no_grad()
    def retract_(self) -> None:
        """Re-project all bases onto the Stiefel manifold after an optimizer step."""
        self.basis.copy_(stiefel_retract(self.basis))

    @torch.no_grad()
    def project_grad_(self) -> None:
        """Replace the basis gradient with its Riemannian (tangent) projection."""
        if self.basis.grad is not None:
            self.basis.grad.copy_(stiefel_tangent(self.basis, self.basis.grad))


# ----------------------------------------------------------------------------- 5. DreamCoder
@dataclass(frozen=True)
class _Hole:
    idx: int


def _is_node(e: Any) -> bool:
    return isinstance(e, tuple) and len(e) > 0 and isinstance(e[0], str)


def _freeze(e: Any) -> Any:
    return tuple(_freeze(x) for x in e) if isinstance(e, (list, tuple)) else e


def _nodes(e: Any) -> int:
    return 1 + sum(_nodes(c) for c in e[1:]) if _is_node(e) else 1


def _walk(e: Any) -> Iterator[Any]:
    yield e
    if _is_node(e):
        for c in e[1:]:
            yield from _walk(c)


def _truncate(e: Any, depth: int, binds: Dict[Any, int]) -> Any:
    if depth == 0 or not _is_node(e):
        return _Hole(binds.setdefault(e, len(binds)))
    return (e[0],) + tuple(_truncate(c, depth - 1, binds) for c in e[1:])


def _internal(p: Any) -> int:
    return 1 + sum(_internal(c) for c in p[1:]) if isinstance(p, tuple) else 0


def _match(p: Any, e: Any, b: Dict[int, Any]) -> bool:
    if isinstance(p, _Hole):
        if p.idx in b:
            return b[p.idx] == e
        b[p.idx] = e
        return True
    if isinstance(p, tuple):
        return _is_node(e) and len(e) == len(p) and e[0] == p[0] and all(_match(pc, ec, b) for pc, ec in zip(p[1:], e[1:]))
    return p == e


def _subst(body: Any, args: Sequence[Any]) -> Any:
    if isinstance(body, _Hole):
        return args[body.idx]
    return (body[0],) + tuple(_subst(c, args) for c in body[1:]) if isinstance(body, tuple) else body


_NUM_OPS: Dict[str, Callable[..., torch.Tensor]] = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
    "neg": lambda a: -a, "pw": lambda a, b: a ** b}
_NUM_FNS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "sin": torch.sin, "cos": torch.cos, "tanh": torch.tanh, "exp": torch.exp, "sqrt": torch.sqrt, "log": torch.log, "abs": torch.abs}


@dataclass
class Primitive:
    """Reusable symbolic primitive: body with holes, arity, occurrences, description-length gain, domain."""
    name: str
    body: Any
    arity: int
    count: int
    gain: float
    domain: str


@dataclass
class ExtractionReport:
    """Compressed programs plus description-length accounting (library cost included)."""
    programs: List[Any]
    base_dl: int
    final_dl: int
    primitives: List[Primitive]

    @property
    def compression(self) -> float:
        return self.base_dl / max(self.final_dl, 1)


class DreamCoderPrimitiveExtractor:
    """Greedy library learning: mines recurring sub-graphs (depth-truncated, shared-hole patterns) into primitives."""

    def __init__(self, *, max_primitives: int = 16, max_depth: int = 4, max_arity: int = 6, min_count: int = 2, min_gain: int = 1, beam: int = 8, prefix: str = "prim"):
        self.max_primitives, self.max_depth, self.max_arity = max_primitives, max_depth, max_arity
        self.min_count, self.min_gain, self.beam, self.prefix = min_count, min_gain, beam, prefix
        self.library: Dict[str, Primitive] = {}

    def _candidates(self, progs: Sequence[Any], doms: Sequence[str]) -> Dict[Any, List[Any]]:
        stats: Dict[Any, List[Any]] = {}
        for p, dom in zip(progs, doms):
            for node in _walk(p):
                if not _is_node(node):
                    continue
                last = None
                for d in range(1, self.max_depth + 1):
                    binds: Dict[Any, int] = {}
                    pat = _truncate(node, d, binds)
                    if pat == last:
                        break
                    last = pat
                    if _internal(pat) < 2 or len(binds) > self.max_arity:
                        continue
                    s = stats.setdefault(pat, [0, _internal(pat), len(binds), Counter()])
                    s[0] += 1
                    s[3][dom] += 1
        return stats

    def _apply(self, prim: Primitive, e: Any) -> Any:
        if not _is_node(e):
            return e
        b: Dict[int, Any] = {}
        if _match(prim.body, e, b):
            return ("@" + prim.name,) + tuple(self._apply(prim, b[i]) for i in range(prim.arity))
        return (e[0],) + tuple(self._apply(prim, c) for c in e[1:])

    def extract(self, programs: Sequence[Any], domains: Optional[Sequence[str]] = None) -> ExtractionReport:
        """Learn a primitive library over programs (tuple ASTs) and return the compressed corpus."""
        progs = [_freeze(p) for p in programs]
        doms = list(domains) if domains is not None else ["symbolic"] * len(progs)
        self.library, lib_cost = {}, 0
        base = cur = sum(_nodes(p) for p in progs)
        for _ in range(self.max_primitives):
            stats = self._candidates(progs, doms)
            ranked = sorted(stats.items(), key=lambda kv: -(kv[1][0] * (kv[1][1] - 1) - _nodes(kv[0])))[:self.beam]
            best = None
            for body, (count, _, arity, dc) in ranked:
                if count < self.min_count:
                    continue
                prim = Primitive(f"{self.prefix}{len(self.library)}", body, arity, count, 0.0, dc.most_common(1)[0][0])
                new = [self._apply(prim, p) for p in progs]
                total = sum(_nodes(p) for p in new) + lib_cost + _nodes(body) + 1
                if total < cur - self.min_gain and (best is None or total < best[0]):
                    best = (total, prim, new)
            if best is None:
                break
            total, prim, progs = best
            prim.gain, cur = float(cur - total), total
            lib_cost += _nodes(prim.body) + 1
            self.library[prim.name] = prim
        return ExtractionReport(progs, base, cur, list(self.library.values()))

    def rewrite(self, program: Any) -> Any:
        """Compress a new program with the learned library (discovery order)."""
        p = _freeze(program)
        for prim in self.library.values():
            p = self._apply(prim, p)
        return p

    def expand(self, program: Any) -> Any:
        """Inline every primitive call; exact inverse of rewrite."""
        if not _is_node(program):
            return program
        args = [self.expand(a) for a in program[1:]]
        if program[0].startswith("@"):
            return self.expand(_subst(self.library[program[0][1:]].body, args))
        return (program[0],) + tuple(args)

    def description_length(self, programs: Sequence[Any]) -> int:
        """Node-count description length of programs plus library entries."""
        return sum(_nodes(_freeze(p)) for p in programs) + sum(_nodes(p.body) + 1 for p in self.library.values())

    def evaluate(self, expr: Any, env: Mapping[str, Any], holes: Optional[Sequence[torch.Tensor]] = None) -> torch.Tensor:
        """Numerically evaluate an expression (calls evaluated through primitive bodies)."""
        if isinstance(expr, _Hole):
            return holes[expr.idx]
        if not _is_node(expr):
            return torch.as_tensor(env[expr]) if isinstance(expr, str) else torch.as_tensor(float(expr))
        tag = expr[0]
        if tag.startswith("@"):
            return self.evaluate(self.library[tag[1:]].body, env, [self.evaluate(a, env, holes) for a in expr[1:]])
        if tag == "var":
            return torch.as_tensor(env[expr[1]])
        if tag == "const":
            return torch.as_tensor(float(expr[1]))
        if tag == "fn":
            return _NUM_FNS[expr[1]](self.evaluate(expr[2], env, holes))
        return _NUM_OPS[tag](*[self.evaluate(c, env, holes) for c in expr[1:]])

    def compile(self, name: str) -> Callable[..., torch.Tensor]:
        """Callable for a primitive taking `arity` tensor arguments."""
        prim = self.library[name]
        return lambda *args: self.evaluate(prim.body, {}, [torch.as_tensor(a) for a in args])

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return {k: {"arity": p.arity, "count": p.count, "gain": p.gain, "domain": p.domain, "body": repr(p.body)} for k, p in self.library.items()}


def kinematic_program(parents: Sequence[int]) -> List[Any]:
    """One forward-kinematics chain program per leaf joint (root -> leaf)."""
    par = [int(p) for p in parents]
    leaves = [j for j in range(len(par)) if j not in set(par)]
    progs = []
    for leaf in leaves:
        chain, j = [], leaf
        while j >= 0:
            chain.append(j)
            j = par[j]
        e: Any = ("root",)
        for j in reversed(chain):
            e = ("fk", e, ("rot", f"j{j}"))
        progs.append(e)
    return progs


def skinning_program(indices: Any, weights: Any, max_vertices: int = 256) -> List[Any]:
    """Per-vertex linear-blend-skinning expression sum_k w_k * T_bone_k."""
    ind, wt = np.asarray(indices), np.asarray(weights)
    stride = max(1, ind.shape[0] // max_vertices)
    progs = []
    for v in range(0, ind.shape[0], stride):
        terms = [("mul", f"w{k}", f"T{int(ind[v, k])}") for k in range(ind.shape[1]) if wt[v, k] > 1e-6]
        e = terms[0] if terms else ("const", 0.0)
        for t in terms[1:]:
            e = ("add", e, t)
        progs.append(e)
    return progs


def pde_programs(dims: Sequence[int] = (1, 2, 3)) -> List[Any]:
    """Finite-difference Laplacian stencils u_{+a} + u_{-a} - 2u over `dims` axes."""
    progs = []
    for n in dims:
        terms = [("sub", ("add", f"u{a}p", f"u{a}m"), ("mul", 2.0, "u")) for a in range(n)]
        e = terms[0]
        for t in terms[1:]:
            e = ("add", e, t)
        progs.append(("div", e, ("pw", "h", 2.0)))
    return progs


# ----------------------------------------------------------------------------- 6. Solomonoff MDL
class SolomonoffMDLLoss(nn.Module):
    """Two-part-code penalty: spectral rank entropy plus description length in excess of a shrinking rank budget."""

    def __init__(self, *, bits: float = 8.0, final_rank: float = 0.25, entropy_weight: float = 1.0, excess_weight: float = 1.0, data_weight: float = 0.0, max_numel: int = 1 << 22):
        super().__init__()
        self.bits, self.final_rank, self.max_numel = bits, final_rank, max_numel
        self.entropy_weight, self.excess_weight, self.data_weight = entropy_weight, excess_weight, data_weight

    def budget_fraction(self, progress: float) -> float:
        return 1.0 - (1.0 - self.final_rank) * 0.5 * (1.0 - math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    def rank_stats(self, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(normalised spectral entropy, effective rank) of an operator (leading dim = rows)."""
        m = w.float().reshape(w.shape[0], -1)
        if m.numel() > self.max_numel:
            m = m[::-(-m.numel() // self.max_numel)]
        s = torch.linalg.svdvals(m)
        p = s / (s.sum() + EPS)
        h = -(p * (p + EPS).log()).sum()
        return h / math.log(max(s.numel(), 2)), torch.exp(h)

    @staticmethod
    def collect(module: nn.Module) -> Dict[str, torch.Tensor]:
        """All matrix-like weights of a module."""
        return {n: p for n, p in module.named_parameters() if p.ndim >= 2 and n.endswith("weight") and min(p.shape[0], p.numel() // p.shape[0]) >= 2}

    def forward(self, operators: Any, residual: Optional[torch.Tensor] = None, *, progress: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
        if isinstance(operators, nn.Module):
            ops = self.collect(operators)
        elif isinstance(operators, Mapping):
            ops = dict(operators)
        else:
            ops = {str(i): w for i, w in enumerate(operators)}
        if not ops:
            return torch.zeros(()), {}
        frac, ent, exc, rk, used_f = self.budget_fraction(progress), [], [], [], []
        for w in ops.values():
            m, n = w.shape[0], w.numel() // w.shape[0]
            hn, er = self.rank_stats(w)
            dense, used = m * n * self.bits, er * (m + n) * self.bits
            ent.append(hn), exc.append(F.relu(used - frac * min(m, n) * (m + n) * self.bits) / dense)
            rk.append(float(er) / min(m, n)), used_f.append(float(used) / dense)
        loss = self.entropy_weight * torch.stack(ent).mean() + self.excess_weight * torch.stack(exc).mean()
        data = torch.zeros((), device=loss.device)
        if residual is not None:
            data = 0.5 * torch.log2(residual.float().pow(2).mean() + EPS)
            loss = loss + self.data_weight * data
        return loss, {"rank_entropy": float(torch.stack(ent).mean()), "excess_dl": float(torch.stack(exc).mean()), "effective_rank_frac": float(np.mean(rk)),
                      "model_bits_frac": float(np.mean(used_f)), "data_bits": float(data), "budget_fraction": frac}


# ----------------------------------------------------------------------------- 7. Noether / canonical
def _mass4(mass: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    m = mass.to(ref.device, ref.dtype)
    return m.view(1, 1, -1, 1) if m.ndim == 1 else m[:, None, :, None]


def noether_charges(q: torch.Tensor, v: torch.Tensor, mass: torch.Tensor, potential_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
    """Energy [B,T], linear momentum [B,T,3], angular momentum [B,T,3] from q,v [B,T,N,3]."""
    m = _mass4(mass, q)
    ke = 0.5 * (m * v.pow(2)).sum((2, 3))
    pe = potential_fn(q) if potential_fn is not None else torch.zeros_like(ke)
    return {"energy": ke + pe, "kinetic": ke, "potential": pe, "linear": (m * v).sum(2), "angular": (m * torch.cross(q, v, dim=-1)).sum(2)}


class _GradShear(nn.Module):
    """Gradient of a learned scalar potential: yields exactly symplectic shear maps."""

    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.Softplus(), nn.Linear(hidden, hidden), nn.Softplus(), nn.Linear(hidden, 1))

    def grad(self, x: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            xi = x if x.requires_grad else x.detach().requires_grad_(True)
            return torch.autograd.grad(self.net(xi).sum(), xi, create_graph=True)[0]


class CanonicalAngleAction(nn.Module):
    """Symplectic (q,p)->(Q,P) map built from alternating gradient shears; actions I=(Q^2+P^2)/2."""

    def __init__(self, layers: int = 3, hidden: int = 32):
        super().__init__()
        self.s = nn.ModuleList(_GradShear(hidden) for _ in range(layers))
        self.t = nn.ModuleList(_GradShear(hidden) for _ in range(layers))

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for S, T in zip(self.s, self.t):
            p = p + S.grad(q)
            q = q + T.grad(p)
        return q, p

    def inverse(self, Q: torch.Tensor, P: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for S, T in zip(reversed(self.s), reversed(self.t)):
            Q = Q - T.grad(P)
            P = P - S.grad(Q)
        return Q, P

    @staticmethod
    def actions(Q: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        return 0.5 * (Q.pow(2) + P.pow(2))


class NoetherCanonicalLoss(nn.Module):
    """Penalises drift of energy, linear and angular momentum plus action drift under a learned symplectic action-angle map."""

    def __init__(self, layers: int = 3, hidden: int = 32, *, energy_weight: float = 1.0, linear_weight: float = 1.0, angular_weight: float = 1.0, action_weight: float = 0.5, fit_weight: float = 0.5):
        super().__init__()
        self.canon = CanonicalAngleAction(layers, hidden)
        self.energy_head = nn.Sequential(nn.Linear(3, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.w = dict(energy=energy_weight, linear=linear_weight, angular=angular_weight, action=action_weight, fit=fit_weight)

    @staticmethod
    def _drift(x: torch.Tensor, ext: Optional[torch.Tensor], scale: torch.Tensor) -> torch.Tensor:
        y = x if ext is None else x - ext
        return (y - y[:, :1]).pow(2).sum(-1).mean() / (scale.pow(2) + EPS)

    def forward(self, q: torch.Tensor, v: torch.Tensor, mass: torch.Tensor, *, potential_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                impulse: Optional[torch.Tensor] = None, torque_impulse: Optional[torch.Tensor] = None, work: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        q, v = q.float(), v.float()
        m = _mass4(mass.float(), q)
        ch = noether_charges(q, v, mass.float(), potential_fn)
        with torch.no_grad():
            s_lin = (m[..., 0] * v.norm(dim=-1)).sum(-1).mean()
            s_ang = (m[..., 0] * torch.cross(q, v, dim=-1).norm(dim=-1)).sum(-1).mean()
            s_en = ch["kinetic"].mean() + ch["potential"].abs().mean()
        e_dr = self._drift(ch["energy"][..., None], None if work is None else work[..., None], s_en)
        l_dr, a_dr = self._drift(ch["linear"], impulse, s_lin), self._drift(ch["angular"], torque_impulse, s_ang)
        Q, P = self.canon(q, m * v)
        act = self.canon.actions(Q, P)
        act_dr = (act - act[:, :1]).pow(2).mean() / (act.detach().pow(2).mean() + EPS)
        en = ch["energy"].detach()
        fit = F.mse_loss(self.energy_head(act).squeeze(-1).sum(-1), en) / (en.pow(2).mean() + EPS)
        loss = self.w["energy"] * e_dr + self.w["linear"] * l_dr + self.w["angular"] * a_dr + self.w["action"] * act_dr + self.w["fit"] * fit
        return loss, {"energy_drift": float(e_dr), "linear_drift": float(l_dr), "angular_drift": float(a_dr), "action_drift": float(act_dr), "energy_fit": float(fit)}

    def symplectic_error(self, n: int = 4, seed: int = 0) -> float:
        """max |J^T Omega J - Omega| of the canonical map at random phase points."""
        dev = next(self.parameters()).device
        z = torch.randn(n, 6, generator=torch.Generator().manual_seed(seed)).to(dev)
        om = torch.zeros(6, 6, device=dev)
        om[:3, 3:], om[3:, :3] = torch.eye(3), -torch.eye(3)
        err = 0.0
        for i in range(n):
            J = torch.autograd.functional.jacobian(lambda zz: torch.cat(self.canon(zz[:3], zz[3:]), -1), z[i])
            err = max(err, float((J.T @ om @ J - om).abs().max()))
        return err

    def certify(self, q: torch.Tensor, v: torch.Tensor, mass: torch.Tensor, *, tol: float = 1e-3, **kw: Any) -> Dict[str, float]:
        """Relative Noether drifts (RMS), symplectic and inverse errors; ok=1.0 when all are below tol."""
        with torch.no_grad():
            _, parts = self(q, v, mass, **kw)
            qq, pp = q.float()[:, :1], (_mass4(mass.float(), q.float()) * v.float())[:, :1]
            qr, pr = self.canon.inverse(*self.canon(qq, pp))
            inv = float(max((qr - qq).abs().max(), (pr - pp).abs().max()))
        sym = self.symplectic_error()
        out = {"energy_rms": math.sqrt(parts["energy_drift"]), "linear_rms": math.sqrt(parts["linear_drift"]), "angular_rms": math.sqrt(parts["angular_drift"]), "symplectic_error": sym, "inverse_error": inv}
        out["ok"] = float(max(out["energy_rms"], out["linear_rms"], out["angular_rms"]) < tol and sym < 1e-3 and inv < 1e-3)
        return out


# ----------------------------------------------------------------------------- 8. empowerment
class _GaussianHead(nn.Module):
    def __init__(self, din: int, dout: int, hidden: int):
        super().__init__()
        self.net = _mlp(din, hidden, 2 * dout)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mu, ls = self.net(x).chunk(2, -1)
        ls = ls.clamp(-6.0, 3.0)
        return (-0.5 * (((y - mu) * torch.exp(-ls)).pow(2) + 2.0 * ls + math.log(2 * math.pi))).sum(-1)


@dataclass
class EmpowermentOutput:
    """loss, mi_bits, rate_bits, budget_bits, dual lambda, source_nll, pointwise MI [B,T-k] (bits)."""
    loss: torch.Tensor
    mi_bits: torch.Tensor
    rate_bits: torch.Tensor
    budget_bits: float
    lam: float
    source_nll: torch.Tensor
    pointwise: torch.Tensor


class EmpowermentBottleneckObjective(nn.Module):
    """Barber-Agakov estimate of I(A_t; S_{t+k} | S_t) maximised under a Lagrangian latent bit-rate budget."""

    def __init__(self, state_dim: int, action_dim: int, *, latent: int = 16, hidden: int = 64, horizon: int = 4, bits: Tuple[float, float] = (32.0, 8.0), dual_lr: float = 0.05, lam0: float = 0.1, lam_max: float = 10.0):
        super().__init__()
        self.k, self.bits, self.dual_lr, self.lam_max, self.latent = horizon, bits, dual_lr, lam_max, latent
        self.encoder = _mlp(state_dim, hidden, 2 * latent)
        self.inverse = _GaussianHead(2 * latent, action_dim * horizon, hidden)
        self.source = _GaussianHead(latent, action_dim * horizon, hidden)
        self.register_buffer("lam", torch.tensor(lam0))

    def budget(self, progress: float) -> float:
        return self.bits[0] + (self.bits[1] - self.bits[0]) * 0.5 * (1.0 - math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    def _encode(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, ls = self.encoder(s.float()).chunk(2, -1)
        ls = ls.clamp(-6.0, 3.0)
        z = mu + torch.exp(ls) * torch.randn_like(mu) if self.training else mu
        return z, 0.5 * (mu.pow(2) + torch.exp(2 * ls) - 1.0 - 2 * ls).sum(-1) / LN2

    def _windows(self, a: torch.Tensor) -> torch.Tensor:
        B, T, Da = a.shape
        return a.float().unfold(1, self.k, 1)[:, :T - self.k].permute(0, 1, 3, 2).reshape(B, T - self.k, self.k * Da)

    def forward(self, states: torch.Tensor, actions: torch.Tensor, *, progress: float = 0.0) -> EmpowermentOutput:
        if states.shape[1] <= self.k:
            raise ValueError("sequence length must exceed the empowerment horizon")
        z, kl = self._encode(states)
        zt, zk, a = z[:, :-self.k], z[:, self.k:], self._windows(actions)
        logq, logp = self.inverse.log_prob(torch.cat([zt, zk], -1), a), self.source.log_prob(zt.detach(), a)
        point = (logq - logp.detach()) / LN2
        rate, budget = 0.5 * (kl[:, :-self.k] + kl[:, self.k:]).mean(), self.budget(progress)
        loss = -point.mean() + self.lam.clone() * F.relu(rate - budget) / max(budget, 1.0) - logp.mean() / (a.shape[-1] * LN2)
        if self.training:
            with torch.no_grad():
                self.lam.add_(self.dual_lr * (rate.detach() - budget) / max(budget, 1.0)).clamp_(0.0, self.lam_max)
        return EmpowermentOutput(loss, point.mean().detach(), rate.detach(), budget, float(self.lam), (-logp.mean()).detach(), point.detach())

    @torch.no_grad()
    def score(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Pointwise information gain (bits) usable as an intrinsic reward."""
        was = self.training
        self.eval()
        out = self(states, actions).pointwise
        self.train(was)
        return out


# ----------------------------------------------------------------------------- 9. distillation
class DistilledPolicy(nn.Module):
    """Single-pass student: MLP trunk with policy head (optionally simplex-shaped [H,K] logits) and value head."""

    def __init__(self, obs_dim: int, out_dim: int, hidden: int = 256, depth: int = 3, shape: Optional[Tuple[int, ...]] = None):
        super().__init__()
        layers: List[nn.Module] = []
        d = obs_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
            d = hidden
        self.trunk, self.head, self.value, self.shape = nn.Sequential(*layers), nn.Linear(d, out_dim), nn.Linear(d, 1), shape

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        out = self.head(h)
        if self.shape is not None:
            out = out.reshape(*out.shape[:-1], *self.shape)
        return out, self.value(h).squeeze(-1)


def _featurize(*objs: Any) -> torch.Tensor:
    parts = []
    for o in objs:
        names = [f.name for f in dataclasses.fields(o)] if dataclasses.is_dataclass(o) else list(vars(o))
        for n in names:
            val = getattr(o, n)
            if isinstance(val, (torch.Tensor, np.ndarray, float, int)):
                parts.append(torch.as_tensor(val, dtype=torch.float32).detach().cpu().flatten())
    return torch.cat(parts)


class SearchPolicyDistiller:
    """Distills MCTS plans and AxiomaticEvoProofEngine heads into single-pass students with tier-curriculum sampling."""

    def __init__(self, config: Optional[GeometricPillarsConfig] = None, **overrides: Any):
        self.cfg = GeometricPillarsConfig.resolve(config, overrides)
        self.device = _device(self.cfg.device)
        self.curriculum = CosineCurriculum(self.cfg.total_steps, self.cfg.early_tiers, self.cfg.late_tiers)
        self.gen = torch.Generator().manual_seed(self.cfg.seed)
        self.students, self.opts, self.simplex, self.buffers = nn.ModuleDict(), {}, {}, {}
        self.scaler, self.rejected = make_scaler(self.device), 0

    def _ensure(self, kind: str, obs_dim: int, tshape: Tuple[int, ...], simplex: bool) -> None:
        if kind in self.students:
            return
        stu = DistilledPolicy(obs_dim, int(np.prod(tshape)), self.cfg.distill_hidden, self.cfg.distill_depth, tuple(tshape) if simplex else None).to(self.device)
        self.students[kind], self.simplex[kind] = stu, simplex
        self.opts[kind] = torch.optim.AdamW(stu.parameters(), lr=self.cfg.distill_lr, weight_decay=1e-4)
        self.buffers[kind] = {k: torch.empty(0) for k in ("obs", "target", "weight", "value", "vmask")} | {"tier": torch.empty(0, dtype=torch.long)}

    def add(self, kind: str, obs: Any, target: Any, *, weight: Any = None, tier: Any = 1, value: Any = None, simplex: bool = False) -> int:
        """Append teacher samples (obs [N,F], target [N,...]); returns buffer size."""
        o = torch.as_tensor(obs, dtype=torch.float32).detach().cpu()
        o = o.reshape(1, -1) if o.ndim == 1 else o.reshape(o.shape[0], -1)
        t = torch.as_tensor(target, dtype=torch.float32).detach().cpu()
        n = o.shape[0]
        t = t.reshape(n, *t.shape[1:]) if simplex else t.reshape(n, -1)
        if simplex:
            t = t.clamp_min(0.0)
            t = t / t.sum(-1, keepdim=True).clamp_min(EPS)
        self._ensure(kind, o.shape[1], tuple(t.shape[1:]), simplex)
        w = torch.ones(n) if weight is None else torch.as_tensor(weight, dtype=torch.float32).reshape(-1).expand(n)
        tr = torch.as_tensor(tier, dtype=torch.long).reshape(-1).expand(n)
        val = torch.zeros(n) if value is None else torch.as_tensor(value, dtype=torch.float32).reshape(-1).expand(n)
        new = {"obs": o, "target": t, "weight": w, "tier": tr, "value": val, "vmask": torch.full((n,), 0.0 if value is None else 1.0)}
        buf = self.buffers[kind]
        for k, x in new.items():
            buf[k] = torch.cat([buf[k], x])[-self.cfg.distill_buffer:] if buf[k].numel() else x[-self.cfg.distill_buffer:]
        return int(buf["obs"].shape[0])

    def collect_mcts(self, planner: Any, states: Sequence[Any], goals: Any, interventions: Any = None, *, tier: int = 1) -> int:
        """Run the planner per (single-batch state, goal); keep certified trajectories as simplex-weight targets."""
        kept = 0
        for i, state in enumerate(states):
            goal = goals[i] if isinstance(goals, (list, tuple)) else goals
            traj = planner.run(goal, interventions, state)
            if not traj.certificate.ok:
                self.rejected += 1
                continue
            self.add("mcts", _featurize(state, goal), torch.as_tensor(traj.weights)[None], tier=tier, value=-float(traj.objective_after), simplex=True)
            kept += 1
        return kept

    def collect_evo(self, engine: Any, tasks: Sequence[Any], *, budget_s: Optional[float] = None, tier: int = 1) -> int:
        """Adapt the evo-proof engine per task and distil its certified pose head; fallbacks are down-weighted."""
        kept = 0
        for task in tasks:
            res = engine.adapt(task) if budget_s is None else engine.adapt(task, budget_s=budget_s)
            x = torch.as_tensor(task.contexts, dtype=torch.float32).detach().cpu()
            y = x @ torch.as_tensor(res.head, dtype=torch.float32).detach().cpu().T
            ok = bool(res.accepted) and not bool(res.fallback)
            self.add("evo", x, y, weight=1.0 if ok else self.cfg.distill_fallback_weight, tier=tier)
            kept += int(ok)
            self.rejected += int(not ok)
        return kept

    def _loss(self, kind: str, out: torch.Tensor, val: torch.Tensor, buf: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.simplex[kind]:
            t = buf["target"]
            main = (t * (t.clamp_min(EPS).log() - F.log_softmax(out, -1))).sum(-1).mean()
        else:
            main = F.smooth_l1_loss(out, buf["target"])
        vm = buf["vmask"]
        return main + 0.1 * ((val - buf["value"]).pow(2) * vm).sum() / vm.sum().clamp_min(1.0)

    def fit(self, steps: int = 1, batch_size: int = 256, *, step: int = 0, kinds: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Weighted-replay distillation; sampling mass follows sample weight times cosine tier weight."""
        out, tw = {}, self.curriculum.tier_weights(step)
        for kind in (kinds if kinds is not None else list(self.buffers)):
            buf = self.buffers.get(kind)
            if buf is None or buf["obs"].shape[0] == 0:
                continue
            stu, opt, bs = self.students[kind], self.opts[kind], guarded_batch(batch_size, self.device)
            stu.train()
            prob = buf["weight"] * tw[buf["tier"] - 1] + 1e-8
            total = 0.0
            for _ in range(steps):
                idx = torch.multinomial(prob, bs, replacement=True, generator=self.gen)
                batch = {k: v[idx].to(self.device) for k, v in buf.items()}
                with autocast_context(self.device):
                    pred, val = stu(batch["obs"])
                loss = self._loss(kind, pred.float(), val.float(), batch)
                opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(stu.parameters(), 1.0)
                self.scaler.step(opt)
                self.scaler.update()
                total += float(loss.detach())
            out[kind] = total / max(steps, 1)
        release_vram(self.device) if self.device.type == "cuda" else None
        return out

    @torch.no_grad()
    def act(self, kind: str, obs: torch.Tensor) -> torch.Tensor:
        """Single forward pass of the distilled student (simplex kinds return probabilities)."""
        stu = self.students[kind].eval()
        with autocast_context(self.device):
            out, _ = stu(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        out = out.float()
        return out.softmax(-1) if self.simplex[kind] else out

    @torch.no_grad()
    def agreement(self, kind: str, max_n: int = 1024) -> float:
        """Mean KL (simplex) or MSE (regression) between student and stored teacher targets."""
        buf = self.buffers[kind]
        o, t = buf["obs"][:max_n].to(self.device), buf["target"][:max_n].to(self.device)
        p = self.act(kind, o)
        if self.simplex[kind]:
            return float((t * (t.clamp_min(EPS).log() - p.clamp_min(EPS).log())).sum(-1).mean())
        return float(F.mse_loss(p, t))

    def certify(self) -> Dict[str, float]:
        """Per-kind agreement and simplex-sum error of the students."""
        out: Dict[str, float] = {"rejected": float(self.rejected)}
        for kind, buf in self.buffers.items():
            if buf["obs"].shape[0] == 0:
                continue
            out[f"{kind}_agreement"] = self.agreement(kind)
            if self.simplex[kind]:
                out[f"{kind}_simplex_error"] = float((self.act(kind, buf["obs"][:64].to(self.device)).sum(-1) - 1.0).abs().max())
        return out

    def release(self) -> None:
        release_vram(self.device)


# ----------------------------------------------------------------------------- suite
class GeometricPillars(nn.Module):
    """Bundles all nine pillars with cosine-scheduled loss weights (early: geometric priors, late: compression)."""

    def __init__(self, config: Optional[GeometricPillarsConfig] = None, **overrides: Any):
        super().__init__()
        self.cfg = c = GeometricPillarsConfig.resolve(config, overrides)
        self.device = _device(c.device)
        self.curriculum = CosineCurriculum(c.total_steps, c.early_tiers, c.late_tiers)
        self.poet = POETTaskMutator(c)
        self.quotient = LieQuotientProjector()
        self.holographic = HolographicBoundaryEncoder(c.holo_channels, c.holo_latent, c.holo_hidden, delta=c.holo_delta, area_coeff=c.holo_area)
        self.stiefel = StiefelSuperpositionLayer(c.stiefel_dim, c.stiefel_blocks, c.stiefel_k)
        self.dreamcoder = DreamCoderPrimitiveExtractor()
        self.mdl = SolomonoffMDLLoss(bits=c.mdl_bits, final_rank=c.mdl_final_rank)
        self.noether = NoetherCanonicalLoss(c.noether_layers, c.noether_hidden)
        self.empowerment = EmpowermentBottleneckObjective(c.state_dim, c.action_dim, latent=c.emp_latent, hidden=c.emp_hidden, horizon=c.emp_horizon, bits=c.emp_bits)
        self.distiller = SearchPolicyDistiller(c)
        self.to(self.device)

    def weights(self, step: int) -> Dict[str, float]:
        """Cosine-blended loss weights per pillar."""
        return {k: self.curriculum.blend(e, l, step) for k, (e, l) in self.cfg.pillar_weights.items()}

    def regularize(self, step: int, *, model: Optional[nn.Module] = None, operators: Any = None, trajectory: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
                   boundary: Optional[Mapping[str, torch.Tensor]] = None, states_actions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Weighted sum of the active pillar losses; also anneals Top-K sparsity with progress."""
        w, prog, terms = self.weights(step), self.curriculum.progress(step), {}
        terms["stiefel"] = self.stiefel.penalty()
        if model is not None or operators is not None:
            terms["mdl"] = self.mdl(operators if operators is not None else model, progress=prog)[0]
        if trajectory is not None:
            terms["noether"] = self.noether(*trajectory)[0]
        if boundary is not None:
            out = self.holographic(boundary["pos"], boundary["val"], boundary.get("query"))
            terms["holographic"] = self.holographic.loss(out, boundary["val"], boundary.get("target"))[0]
        if states_actions is not None:
            terms["empowerment"] = self.empowerment(*states_actions, progress=prog).loss
        total = sum(w[k] * v for k, v in terms.items())
        self.stiefel.anneal(prog)
        return total, {k: float(v) for k, v in terms.items()} | {f"w_{k}": w[k] for k in terms}

    @torch.no_grad()
    def certify(self, seed: int = 0) -> Dict[str, float]:
        """Synthetic self-checks for every analytic pillar (floats; ok=1.0 when all pass)."""
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(2, 48, 3, generator=g).to(self.device) * torch.tensor([3.0, 1.5, 0.7], device=self.device) + 0.5
        x = x + 0.2 * x.pow(3) / (1.0 + x.abs().pow(2))
        out = {"quotient_equivariance": self.quotient.equivariance_error(x, seed)}
        out["quotient_lift_error"] = float((self.quotient.lift(*(lambda o: (o.canonical, o.rotation, o.translation))(self.quotient(x))) - x).abs().max())
        self.stiefel.retract_()
        out["stiefel_distance"] = float(stiefel_distance(self.stiefel.basis).max())
        lowrank = torch.randn(32, 2, generator=g) @ torch.randn(2, 32, generator=g)
        out["mdl_lowrank_vs_full"] = float(self.mdl([lowrank])[0] - self.mdl([torch.randn(32, 32, generator=g)])[0])
        N, T = 5, 8
        q0, v0, mass = torch.randn(1, 1, N, 3, generator=g), torch.randn(1, 1, N, 3, generator=g), torch.rand(N, generator=g) + 0.5
        t = torch.arange(T, dtype=torch.float32).view(1, T, 1, 1) * 0.01
        nc = self.noether.certify((q0 + v0 * t).to(self.device), v0.expand(1, T, N, 3).to(self.device), mass.to(self.device))
        out.update({f"noether_{k}": v for k, v in nc.items()})
        progs = kinematic_program([-1, 0, 1, 2, 0, 4, 5]) + kinematic_program([-1, 0, 1, 2, 0, 4, 5]) + pde_programs()
        rep = self.dreamcoder.extract(progs)
        out["dreamcoder_compression"] = rep.compression
        out["dreamcoder_roundtrip"] = float(all(self.dreamcoder.expand(r) == p for r, p in zip(rep.programs, progs)))
        pos = x[:, :32]
        hout = self.holographic(pos, torch.sin(pos.sum(-1, keepdim=True)).expand(-1, -1, self.cfg.holo_channels).contiguous())
        out["holographic_finite"] = float(torch.isfinite(hout.bulk).all())
        out["poet_zpd_peak"] = float(self.poet.zpd(torch.tensor(self.cfg.poet_target)))
        out["ok"] = float(out["quotient_lift_error"] < 1e-4 and out["stiefel_distance"] < 1e-3 and out["mdl_lowrank_vs_full"] < 0.0
                          and out["dreamcoder_roundtrip"] == 1.0 and out["noether_ok"] == 1.0 and out["holographic_finite"] == 1.0)
        return out

    def release(self) -> None:
        """Free cached VRAM held by the pillars."""
        self.distiller.release()
        release_vram(self.device)


def build_geometric_pillars(config: Optional[GeometricPillarsConfig] = None, **overrides: Any) -> GeometricPillars:
    """Factory for the full pillar suite."""
    return GeometricPillars(config, **overrides)
