"""Active inference (JEPA-3D variational free energy) + Lagrangian mechanics + causal MCTS counterfactual planner."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import Tensor, nn

try:
    from noosura.architecture.symbolic_egraph_discovery import SymbolicConfig, SymbolicLawDiscoveryEngine
except ImportError:
    SymbolicConfig = None
    SymbolicLawDiscoveryEngine = None

__all__ = [
    "ActiveInferenceConfig", "ArticulatedRig", "build_rig", "biped_rig", "strain_action_library", "State", "Env", "Intervention",
    "default_interventions", "LagrangianDynamics", "JEPA3D", "gaussian_kl", "CausalMCTS", "SearchResult", "PlanGoal", "PlanResult",
    "CounterfactualReport", "TrajectoryCertificate", "VerifiedTrajectory", "SymbolicBridge", "ActiveInferenceLagrangianPlanner",
    "build_planner", "plan_trajectory", "resolve_device", "compute_dtype", "guarded_batch", "release_vram", "active_inference_backends",
]

LV_MIN, LV_MAX = -8.0, 2.0


def resolve_device(device: Optional[str] = None) -> torch.device:
    """Pick explicit device, else CUDA, else MPS, else CPU."""
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    mps = getattr(torch.backends, "mps", None)
    return torch.device("mps") if mps is not None and mps.is_available() else torch.device("cpu")


def compute_dtype(device) -> torch.dtype:
    """float64 on CPU/CUDA for exact cross-device parity, float32 on MPS."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def guarded_batch(requested: int, device) -> int:
    """Scale batch down proportionally when free CUDA memory is below 8 GB."""
    d, req = torch.device(device), max(1, int(requested))
    if d.type != "cuda":
        return req
    try:
        free = torch.cuda.mem_get_info(d)[0]
    except (RuntimeError, ValueError):
        return req
    gb = 8 * 1024 ** 3
    return req if free >= gb else max(1, int(req * free / gb))


def release_vram(device=None) -> None:
    """Free cached CUDA memory after a job."""
    if torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda"):
        torch.cuda.empty_cache()


def _finite(x: Tensor, bound: float = 1e6) -> Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=bound, neginf=-bound)


@dataclass
class ActiveInferenceConfig:
    seed: int = 0
    fps: float = 360.0
    substeps: int = 4
    macro_frames: int = 12
    horizon: int = 5
    num_actions: int = 9
    action_amp: float = 0.05
    stiffness: float = 1.5e4
    damping: float = 60.0
    drag: float = 0.6
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0)
    contact_tol: float = 1e-3
    mcts_iterations: int = 8
    parallel_leaves: int = 8
    breadth: int = 4
    rollout_depth: int = 2
    ucb_c: float = math.sqrt(2.0)
    cost_scale: float = 0.15
    latent_dim: int = 16
    hidden: int = 48
    sigma_obs: float = 1.0
    sigma_pref: float = 1.0
    ema: float = 0.99
    efe_weight: float = 0.05
    vfe_weight: float = 0.05
    vfe_steps: int = 4
    vfe_lr: float = 0.05
    pretrain_steps: int = 60
    data_batch: int = 24
    refine_steps: int = 8
    refine_lr: float = 0.2
    goal_offset: Tuple[float, float, float] = (0.0, 0.0, 0.3)
    w_goal: float = 3.0
    w_height: float = 6.0
    w_effort: float = 0.05
    w_speed: float = 0.2
    speed_soft: float = 2.0
    foot_slide_max_cm_s: float = 0.5
    max_speed: float = 60.0
    device: Optional[str] = None
    tiny: bool = False

    @classmethod
    def tiny_local(cls, **kw) -> "ActiveInferenceConfig":
        base = dict(tiny=True, macro_frames=6, horizon=3, num_actions=5, mcts_iterations=4, parallel_leaves=4, breadth=3,
                    rollout_depth=2, latent_dim=8, hidden=24, pretrain_steps=20, data_batch=12, refine_steps=4)
        base.update(kw)
        return cls(**base)


@dataclass
class ArticulatedRig:
    positions: Tensor
    masses: Tensor
    edge_src: Tensor
    edge_dst: Tensor
    rest: Tensor
    stiffness: Tensor
    feet: Tensor
    floor: float = 0.0

    @property
    def num_nodes(self) -> int:
        return int(self.positions.shape[0])

    def to(self, device, dtype) -> "ArticulatedRig":
        f = lambda t: t.to(device=device, dtype=dtype)
        i = lambda t: t.to(device=device)
        return ArticulatedRig(f(self.positions), f(self.masses), i(self.edge_src), i(self.edge_dst), f(self.rest), f(self.stiffness), i(self.feet), self.floor)


def build_rig(positions, masses=None, feet=None, *, cutoff: float = 0.8, min_degree: int = 3, stiffness: float = 1.5e4,
              floor: float = 0.0, device=None, dtype=torch.float64) -> ArticulatedRig:
    """Spring truss from points: all pairs within cutoff plus k-nearest connectivity."""
    pos = torch.as_tensor(positions, dtype=dtype).clone()
    n = pos.shape[0]
    m = torch.ones(n, dtype=dtype) if masses is None else torch.as_tensor(masses, dtype=dtype).clone()
    dist = torch.cdist(pos, pos)
    eye = torch.eye(n, dtype=torch.bool)
    k = max(1, min(min_degree, n - 1))
    knn = dist.masked_fill(eye, float("inf")).topk(k, largest=False).indices
    near = torch.zeros(n, n, dtype=torch.bool).scatter_(1, knn, True)
    adj = ((dist < cutoff) & ~eye) | near | near.T
    ar = torch.arange(n)
    pairs = (adj & (ar[:, None] < ar[None, :])).nonzero()
    src, dst = pairs[:, 0].contiguous(), pairs[:, 1].contiguous()
    rest = (pos[dst] - pos[src]).norm(dim=-1)
    fi = (pos[:, 1] <= pos[:, 1].min() + 0.02).nonzero().flatten() if feet is None else torch.as_tensor(feet, dtype=torch.int64)
    return ArticulatedRig(pos, m, src, dst, rest, torch.full_like(rest, stiffness), fi, floor).to(device or "cpu", dtype)


def biped_rig(device=None, dtype=torch.float64, **kw) -> ArticulatedRig:
    """13-node biped truss with four foot contact points (heel/toe)."""
    pts = [(0, .95, 0), (0, 1.35, 0), (0, 1.68, .02), (-.2, 1.3, 0), (.2, 1.3, 0), (-.1, .92, 0), (.1, .92, 0), (-.1, .5, .03),
           (.1, .5, .03), (-.1, 0, -.06), (.1, 0, -.06), (-.1, 0, .16), (.1, 0, .16)]
    ms = [15, 18, 5, 4, 4, 6, 6, 5, 5, 2.5, 2.5, 2.5, 2.5]
    return build_rig(pts, ms, feet=[9, 10, 11, 12], device=device, dtype=dtype, **kw)


def strain_action_library(rig: ArticulatedRig, num_actions: int) -> Tensor:
    """[K,E] rest-length strain patterns u^T S u (row 0 neutral, then +/- yy, zz, xx, yz modes)."""
    d = rig.positions[rig.edge_dst] - rig.positions[rig.edge_src]
    u = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    rows = [torch.zeros(u.shape[0], dtype=u.dtype, device=u.device)]
    axes = [(1, 1), (2, 2), (0, 0), (1, 2), (0, 2), (0, 1)]
    for i in range(num_actions - 1):
        a, b = axes[(i // 2) % 6]
        pat = (1.0 if i % 2 == 0 else -1.0) * u[:, a] * u[:, b]
        rows.append(pat / pat.abs().max().clamp_min(1e-9))
    return torch.stack(rows)


@dataclass
class State:
    q: Tensor
    v: Tensor
    contact: Tensor
    anchor: Tensor

    @property
    def batch(self) -> int:
        return int(self.q.shape[0])

    def chunk(self, lo: int, hi: int) -> "State":
        return State(self.q[lo:hi], self.v[lo:hi], self.contact[lo:hi], self.anchor[lo:hi])

    def select(self, idx: Tensor) -> "State":
        return State(self.q.index_select(0, idx), self.v.index_select(0, idx), self.contact.index_select(0, idx), self.anchor.index_select(0, idx))

    def repeat(self, n: int) -> "State":
        return self.select(torch.arange(self.batch, device=self.q.device).repeat_interleave(n))

    @staticmethod
    def cat(items: Sequence["State"]) -> "State":
        return State(*[torch.cat([getattr(s, f) for s in items]) for f in ("q", "v", "contact", "anchor")])


@dataclass
class Env:
    gravity: Tensor
    wind: Tensor
    gate: Tensor

    def chunk(self, lo: int, hi: int) -> "Env":
        return Env(self.gravity[lo:hi], self.wind[lo:hi], self.gate[lo:hi])

    def select(self, idx: Tensor) -> "Env":
        return Env(self.gravity.index_select(0, idx), self.wind.index_select(0, idx), self.gate.index_select(0, idx))


@dataclass
class Intervention:
    """Causal do-operator: fixes gravity / wind velocity / foot-contact gate, cutting their default mechanisms."""
    name: str
    gravity: Optional[Sequence[float]] = None
    wind: Optional[Sequence[float]] = None
    contact: Optional[object] = None


def default_interventions() -> List[Intervention]:
    return [Intervention("factual"), Intervention("do(gravity=moon)", gravity=(0.0, -1.62, 0.0)),
            Intervention("do(wind=gust)", wind=(6.0, 0.0, 2.0)), Intervention("do(contact=off)", contact=False)]


class LagrangianDynamics:
    """Euler-Lagrange dynamics of a spring truss, L = T - V, integrated with symplectic kick-drift-kick (velocity Verlet)."""

    def __init__(self, rig: ArticulatedRig, cfg: ActiveInferenceConfig):
        self.rig, self.cfg = rig, cfg
        self.device, self.dtype = rig.positions.device, rig.positions.dtype
        self.dt = 1.0 / (cfg.fps * cfg.substeps)
        self.mass_total = rig.masses.sum()
        self.m3 = rig.masses.view(1, -1, 1)
        self.library = strain_action_library(rig, cfg.num_actions)
        self.xz = torch.tensor([True, False, True], device=self.device)
        self.default_g = torch.tensor(cfg.gravity, dtype=self.dtype, device=self.device)

    def initial_state(self, batch: int = 1) -> State:
        q = self.rig.positions.unsqueeze(0).repeat(batch, 1, 1)
        qf = q[:, self.rig.feet]
        return State(q, torch.zeros_like(q), qf[..., 1] <= self.rig.floor + self.cfg.contact_tol, qf.clone())

    def make_env(self, interventions: Sequence[Intervention]) -> Env:
        k, zero = int(self.rig.feet.numel()), torch.zeros(3, dtype=self.dtype, device=self.device)
        vec = lambda x, d: d if x is None else torch.as_tensor(x, dtype=self.dtype, device=self.device)
        g = torch.stack([vec(i.gravity, self.default_g) for i in interventions])
        w = torch.stack([vec(i.wind, zero) for i in interventions])
        gate = torch.stack([torch.as_tensor(True if i.contact is None else i.contact, device=self.device).to(torch.bool).expand(k) for i in interventions])
        return Env(g, w, gate.clone())

    def rest_lengths(self, w: Tensor) -> Tensor:
        return self.rig.rest.unsqueeze(0) * (1.0 + self.cfg.action_amp * (w.clamp(-1.0, 1.0) @ self.library))

    def _lengths(self, q: Tensor) -> Tensor:
        d = q[:, self.rig.edge_dst] - q[:, self.rig.edge_src]
        return torch.sqrt((d * d).sum(-1) + 1e-18)

    def kinetic(self, v: Tensor) -> Tensor:
        return 0.5 * (self.m3 * v * v).sum((-1, -2))

    def potential(self, q: Tensor, l0: Tensor, g: Tensor) -> Tensor:
        spring = 0.5 * (self.rig.stiffness * (self._lengths(q) - l0) ** 2).sum(-1)
        return spring - (self.rig.masses * (q * g.unsqueeze(1)).sum(-1)).sum(-1)

    def lagrangian(self, q: Tensor, v: Tensor, l0: Tensor, g: Tensor) -> Tensor:
        return self.kinetic(v) - self.potential(q, l0, g)

    def energy(self, st: State, l0: Tensor, env: Env) -> Tensor:
        return self.kinetic(st.v) + self.potential(st.q, l0, env.gravity)

    def accel(self, q: Tensor, v: Tensor, l0: Tensor, env: Env) -> Tensor:
        """Generalised acceleration M^-1 (-grad V + dashpot + wind drag)."""
        r = self.rig
        d = q[:, r.edge_dst] - q[:, r.edge_src]
        length = torch.sqrt((d * d).sum(-1) + 1e-18)
        u = d / length.unsqueeze(-1)
        vr = ((v[:, r.edge_dst] - v[:, r.edge_src]) * u).sum(-1)
        fv = (r.stiffness * (length - l0) + self.cfg.damping * vr).unsqueeze(-1) * u
        f = torch.zeros_like(q).index_add(1, r.edge_src, fv).index_add(1, r.edge_dst, -fv)
        f = f + self.m3 * env.gravity.unsqueeze(1) + self.cfg.drag * (env.wind.unsqueeze(1) - v)
        return f / self.m3

    def constrain(self, q: Tensor, v: Tensor, contact: Tensor, anchor: Tensor, gate: Tensor) -> State:
        """Inelastic floor plus Coulomb-stick foot locks (zero horizontal slip while grounded)."""
        fl, f = self.rig.floor, self.rig.feet
        y, vy = q[..., 1], v[..., 1]
        hit = y <= fl
        q = torch.stack((q[..., 0], torch.clamp(y, min=fl), q[..., 2]), -1)
        v = torch.stack((v[..., 0], torch.where(hit & (vy < 0), torch.zeros_like(vy), vy), v[..., 2]), -1)
        qf, vf = q[:, f], v[:, f]
        at = (qf[..., 1] <= fl + self.cfg.contact_tol) & gate
        anchor = torch.where((at & ~contact).unsqueeze(-1), qf, anchor)
        lock = at.unsqueeze(-1) & self.xz
        qf = torch.where(lock, anchor, qf)
        vf = torch.where(lock, torch.zeros_like(vf), vf)
        return State(q.index_copy(1, f, qf), v.index_copy(1, f, vf), at, anchor)

    def step(self, st: State, env: Env, l0: Tensor) -> State:
        h = 0.5 * self.dt
        vh = st.v + h * self.accel(st.q, st.v, l0, env)
        q = st.q + self.dt * vh
        v = vh + h * self.accel(q, vh, l0, env)
        return self.constrain(q, v, st.contact, st.anchor, env.gate)

    def macro_step(self, st: State, env: Env, w: Tensor, record: bool = False) -> Tuple[State, Optional[Tensor], None]:
        """Advance macro_frames 1/fps frames under action mixture w[B,K]; optionally record frame-end positions [B,F,N,3]."""
        l0, frames = self.rest_lengths(w), []
        for _ in range(self.cfg.macro_frames):
            for _ in range(self.cfg.substeps):
                st = self.step(st, env, l0)
            if record:
                frames.append(st.q)
        st = State(torch.nan_to_num(st.q, nan=0.0, posinf=1e3, neginf=-1e3), torch.nan_to_num(st.v, nan=0.0, posinf=1e3, neginf=-1e3), st.contact, st.anchor)
        return st, (torch.stack(frames, 1) if record else None), None

    def com(self, q: Tensor) -> Tensor:
        return (q * self.m3).sum(1) / self.mass_total

    def stage_cost(self, st: State, w: Tensor, goal: "PlanGoal") -> Tensor:
        """Goal distance + fall penalty + effort + overspeed, per batch element."""
        c, vc, cfg = self.com(st.q), self.com(st.v), self.cfg
        d = c - goal.target.unsqueeze(0)
        dist = torch.sqrt(d[:, 0] ** 2 + d[:, 2] ** 2 + 1e-12)
        speed = Fn.relu(torch.sqrt((vc ** 2).sum(-1) + 1e-12) - cfg.speed_soft)
        return cfg.w_goal * dist + cfg.w_height * Fn.relu(goal.height - c[:, 1]) + cfg.w_effort * (w ** 2).sum(-1) + cfg.w_speed * speed

    def foot_mask(self, pos: Tensor) -> Tensor:
        return pos[:, self.rig.feet, 1] <= self.rig.floor + self.cfg.contact_tol

    def lock_feet(self, pos: Tensor) -> Tuple[Tensor, Tensor]:
        """Pin foot xz to first frame of every ground-contact segment; returns (pos[T,N,3], mask[T,K])."""
        t, mask = pos.shape[0], self.foot_mask(pos)
        k = mask.shape[1]
        start = mask & ~torch.cat([torch.zeros_like(mask[:1]), mask[:-1]])
        idx = torch.arange(t, device=pos.device).unsqueeze(1).expand(t, k)
        first = torch.where(start, idx, torch.full_like(idx, -1)).cummax(0).values.clamp_min(0)
        feet = pos[:, self.rig.feet]
        anchored = torch.gather(feet, 0, first.unsqueeze(-1).expand(t, k, 3))
        feet = torch.where(mask.unsqueeze(-1) & self.xz, anchored, feet)
        return pos.index_copy(1, self.rig.feet, feet), mask

    def foot_slide(self, pos: Tensor, mask: Tensor) -> float:
        """Max horizontal foot speed (cm/s) over consecutive grounded frames."""
        if pos.shape[0] < 2:
            return 0.0
        feet = pos[:, self.rig.feet]
        sp = torch.sqrt(((feet[1:, :, [0, 2]] - feet[:-1, :, [0, 2]]) ** 2).sum(-1)) * self.cfg.fps * 100.0
        return float((sp * (mask[1:] & mask[:-1])).max())


def gaussian_kl(mu_q: Tensor, lv_q: Tensor, mu_p: Tensor, lv_p: Tensor) -> Tensor:
    """KL(N(mu_q, e^lv_q) || N(mu_p, e^lv_p)) for diagonal Gaussians, summed over latent dim."""
    return 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1.0).sum(-1)


class StateEncoder(nn.Module):
    """Permutation-aware 3D state encoder: per-node MLP (+ node id) -> mean/max pool + COM -> diagonal Gaussian latent."""

    def __init__(self, masses: Tensor, latent: int, hidden: int):
        super().__init__()
        self.register_buffer("masses", masses.detach().clone())
        self.node_emb = nn.Embedding(masses.numel(), 8)
        self.node_mlp = nn.Sequential(nn.Linear(15, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden + 6, hidden), nn.SiLU(), nn.Linear(hidden, 2 * latent))

    def forward(self, q: Tensor, v: Tensor) -> Tuple[Tensor, Tensor]:
        m = self.masses.view(1, -1, 1)
        com, vc = (q * m).sum(1) / m.sum(), (v * m).sum(1) / m.sum()
        x = torch.cat([q - com.unsqueeze(1), v - vc.unsqueeze(1), q[..., 1:2], self.node_emb.weight.unsqueeze(0).expand(q.shape[0], -1, -1)], -1)
        h = self.node_mlp(x)
        mu, lv = self.head(torch.cat([h.mean(1), h.amax(1), com, vc], -1)).chunk(2, -1)
        return mu, lv.clamp(LV_MIN, LV_MAX)


class JEPA3D(nn.Module):
    """JEPA-3D world model: online/EMA-target encoders, latent transition prior, VFE F = complexity + accuracy, EFE planning cost."""

    def __init__(self, masses: Tensor, num_actions: int, latent: int, hidden: int, sigma_obs: float = 1.0, sigma_pref: float = 1.0, ema: float = 0.99):
        super().__init__()
        self.latent, self.sigma_obs, self.sigma_pref, self.ema = latent, sigma_obs, sigma_pref, ema
        self.encoder = StateEncoder(masses, latent, hidden)
        self.target = copy.deepcopy(self.encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.pred = nn.Sequential(nn.Linear(latent + num_actions, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2 * latent))
        self.readout = nn.Linear(latent, latent)

    def encode(self, q: Tensor, v: Tensor) -> Tuple[Tensor, Tensor]:
        return self.encoder(q, v)

    def target_features(self, q: Tensor, v: Tensor) -> Tensor:
        with torch.no_grad():
            return self.target(q, v)[0]

    def predict(self, mu: Tensor, w: Tensor) -> Tuple[Tensor, Tensor]:
        d, lv = self.pred(torch.cat([mu, w], -1)).chunk(2, -1)
        return mu + d, lv.clamp(LV_MIN, LV_MAX)

    def accuracy(self, mu_q: Tensor, lv_q: Tensor, y: Tensor) -> Tensor:
        """-E_q[log p(y|z)] up to a constant, with p(y|z)=N(Hz, sigma_obs^2) and exact variance trace."""
        var = lv_q.exp()
        return 0.5 * (((y - self.readout(mu_q)) ** 2).sum(-1) + (var @ (self.readout.weight ** 2).T).sum(-1)) / self.sigma_obs ** 2

    def vfe(self, mu_q: Tensor, lv_q: Tensor, mu_p: Tensor, lv_p: Tensor, y: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Variational free energy (F, complexity, accuracy) per sample."""
        comp, acc = gaussian_kl(mu_q, lv_q, mu_p, lv_p), self.accuracy(mu_q, lv_q, y)
        return comp + acc, comp, acc

    def efe(self, mu_q: Tensor, lv_q: Tensor, y: Tensor, z_pref: Tensor) -> Tensor:
        """Expected free energy = risk KL(q || preferred) + ambiguity (unexplained observation)."""
        pref = z_pref.unsqueeze(0).expand_as(mu_q)
        risk = gaussian_kl(mu_q, lv_q, pref, torch.full_like(lv_q, 2.0 * math.log(self.sigma_pref)))
        return risk + self.accuracy(mu_q, lv_q, y)

    @torch.no_grad()
    def ema_update(self) -> None:
        for pt, po in zip(self.target.parameters(), self.encoder.parameters()):
            pt.mul_(self.ema).add_(po.detach(), alpha=1.0 - self.ema)

    def train_step(self, opt: torch.optim.Optimizer, q0: Tensor, v0: Tensor, w: Tensor, q1: Tensor, v1: Tensor) -> Dict[str, float]:
        """One self-supervised VFE step on (o_t, a_t, o_t+1) with a variance hinge against latent collapse."""
        mu0, _ = self.encode(q0, v0)
        mu1, lv1 = self.encode(q1, v1)
        mp, lp = self.predict(mu0, w)
        f, comp, acc = self.vfe(mu1, lv1, mp, lp, self.target_features(q1, v1))
        hinge = Fn.relu(0.5 - mu1.std(0)).mean() + Fn.relu(0.5 - mu0.std(0)).mean() if q0.shape[0] > 1 else f.new_zeros(())
        loss = f.mean() / self.latent + 5.0 * hinge
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], 5.0)
        opt.step()
        self.ema_update()
        return {"vfe": float(f.mean().detach()), "complexity": float(comp.mean().detach()), "accuracy": float(acc.mean().detach()), "loss": float(loss.detach())}

    def infer(self, q: Tensor, v: Tensor, mu_p: Tensor, lv_p: Tensor, steps: int = 4, lr: float = 0.05) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Perception as free-energy descent on (mu, logvar) with per-sample backtracking; F is monotone non-increasing."""
        with torch.no_grad():
            mu, lv = self.encode(q, v)
            y = self.target_features(q, v)
            cur = self.vfe(mu, lv, mu_p, lv_p, y)[0]
        f0 = cur.clone()
        for _ in range(steps):
            mr, lvr = mu.clone().requires_grad_(True), lv.clone().requires_grad_(True)
            with torch.enable_grad():
                gm, gl = torch.autograd.grad(self.vfe(mr, lvr, mu_p, lv_p, y)[0].sum(), (mr, lvr))
            step = lr
            for _b in range(4):
                mc, lc = mu - step * _finite(gm), (lv - step * _finite(gl)).clamp(LV_MIN, LV_MAX)
                with torch.no_grad():
                    fc = self.vfe(mc, lc, mu_p, lv_p, y)[0]
                better = fc < cur
                mu, lv = torch.where(better.unsqueeze(-1), mc, mu), torch.where(better.unsqueeze(-1), lc, lv)
                cur = torch.where(better, fc, cur)
                step *= 0.5
        return mu, lv, f0.mean(), cur.mean()


@dataclass
class SearchResult:
    actions: List[int]
    value: float
    lcb: float
    ucb: float
    root_visits: List[int]
    simulations: int
    nodes: int
    cost: float


class _Tree:
    def __init__(self, root: State):
        self.state, self.parent, self.action, self.depth = [root], [-1], [-1], [0]
        self.visits, self.value, self.cum, self.prior = [0], [0.0], [0.0], [0.0]
        self.children, self.expanded = [[]], [False]

    def add(self, parent: int, action: int, state: State, cum: float, prior: float) -> int:
        i = len(self.state)
        self.state.append(state); self.parent.append(parent); self.action.append(action); self.depth.append(self.depth[parent] + 1)
        self.visits.append(0); self.value.append(0.0); self.cum.append(cum); self.prior.append(prior)
        self.children.append([]); self.expanded.append(False); self.children[parent].append(i)
        return i


CostFn = Callable[[State, Tensor], Tensor]


class CausalMCTS:
    """Leaf-parallel UCB1 tree search with ToT breadth pruning; one tree per causal scenario, simulated in lock-step."""

    def __init__(self, dyn: LagrangianDynamics, cfg: ActiveInferenceConfig):
        self.dyn, self.cfg = dyn, cfg

    def _advance(self, st: State, env: Env, w: Tensor, cost_fn: CostFn) -> Tuple[State, Tensor]:
        parts, costs, chunk = [], [], guarded_batch(st.batch, self.dyn.device)
        for lo in range(0, st.batch, chunk):
            hi, wc = lo + chunk, w[lo:lo + chunk]
            nxt, _, _ = self.dyn.macro_step(st.chunk(lo, hi), env.chunk(lo, hi), wc)
            parts.append(nxt)
            costs.append(cost_fn(nxt, wc))
        return State.cat(parts), torch.nan_to_num(torch.cat(costs), nan=1e6, posinf=1e6, neginf=0.0)

    def _expand(self, trees: List[_Tree], jobs: List[Tuple[int, int]], env: Env, cost_fn: CostFn) -> None:
        if not jobs:
            return
        cfg, dev = self.cfg, self.dyn.device
        k = cfg.num_actions
        sidx = torch.tensor([s for s, _ in jobs], device=dev).repeat_interleave(k)
        base = State.cat([trees[s].state[i] for s, i in jobs]).repeat(k)
        w = torch.eye(k, dtype=self.dyn.dtype, device=dev).repeat(len(jobs), 1)
        nxt, cost = self._advance(base, env.select(sidx), w, cost_fn)
        cl = [round(c, 6) for c in cost.tolist()]
        for j, (s, i) in enumerate(jobs):
            t = trees[s]
            t.expanded[i] = True
            for a in sorted(range(k), key=lambda x: (cl[j * k + x], x))[:cfg.breadth]:
                r = j * k + a
                t.add(i, a, nxt.chunk(r, r + 1), round(t.cum[i] + cl[r], 6), math.exp(-cl[r] / cfg.cost_scale))

    def _rollout(self, trees: List[_Tree], leaves: List[Tuple[int, int]], env: Env, cost_fn: CostFn, gen: torch.Generator) -> List[float]:
        cfg, dev, dt = self.cfg, self.dyn.device, self.dyn.dtype
        k, n_leaf = cfg.num_actions, len(leaves)
        e = env.select(torch.tensor([s for s, _ in leaves], device=dev))
        st = State.cat([trees[s].state[i] for s, i in leaves])
        depth = torch.tensor([trees[s].depth[i] for s, i in leaves], device=dev)
        cum = torch.tensor([trees[s].cum[i] for s, i in leaves], dtype=dt, device=dev)
        n = depth.to(dt).clone()
        for r in range(cfg.rollout_depth):
            act = (depth + r) < cfg.horizon
            if not bool(act.any()):
                break
            w = Fn.one_hot(torch.randint(0, k, (n_leaf,), generator=gen).to(dev), k).to(dt)
            st, c = self._advance(st, e, w, cost_fn)
            cum = cum + torch.where(act, c, torch.zeros_like(c))
            n = n + act.to(dt)
        return [round(x, 6) for x in torch.exp(-(cum / n.clamp_min(1.0)) / cfg.cost_scale).tolist()]

    def _select(self, t: _Tree) -> List[int]:
        node, path = 0, [0]
        t.visits[0] += 1
        while t.children[node]:
            logn, best, best_s = math.log(max(t.visits[node], 1)), -1, -math.inf
            for j in t.children[node]:
                nj = t.visits[j]
                s = 1e9 + t.prior[j] if nj == 0 else t.value[j] / nj + self.cfg.ucb_c * math.sqrt(logn / nj)
                if s > best_s:
                    best, best_s = j, s
            node = best
            t.visits[node] += 1
            path.append(node)
        return path

    def _summarize(self, t: _Tree) -> SearchResult:
        k, node, acts, first = self.cfg.num_actions, 0, [], None
        while t.children[node]:
            best = max(t.children[node], key=lambda j: (t.visits[j], t.value[j] / max(t.visits[j], 1)))
            if t.visits[best] == 0:
                break
            acts.append(t.action[best])
            first = best if first is None else first
            node = best
        rv = [0] * k
        for j in t.children[0]:
            rv[t.action[j]] = t.visits[j]
        anchor = 0 if first is None else first
        n = max(t.visits[anchor], 1)
        q, rad = t.value[anchor] / n, math.sqrt(math.log(40.0) / (2.0 * n))
        return SearchResult(acts, q, max(0.0, q - rad), min(1.0, q + rad), rv, t.visits[0], len(t.state), t.cum[node])

    def search(self, root: State, env: Env, cost_fn: CostFn) -> List[SearchResult]:
        """Run MCTS for every scenario row of env; rewards are exp(-avg cost/scale) in (0,1] so UCB1 bounds hold."""
        cfg, s_n = self.cfg, int(env.gravity.shape[0])
        gen = torch.Generator().manual_seed(cfg.seed + 17)
        trees = [_Tree(root.chunk(0, 1)) for _ in range(s_n)]
        with torch.no_grad():
            self._expand(trees, [(s, 0) for s in range(s_n)], env, cost_fn)
            for _ in range(cfg.mcts_iterations):
                leaves, paths = [], []
                for s in range(s_n):
                    for _p in range(cfg.parallel_leaves):
                        path = self._select(trees[s])
                        paths.append(path)
                        leaves.append((s, path[-1]))
                todo = list(dict.fromkeys((s, i) for s, i in leaves if not trees[s].expanded[i] and trees[s].depth[i] < cfg.horizon))
                self._expand(trees, todo, env, cost_fn)
                for (s, _), path, r in zip(leaves, paths, self._rollout(trees, leaves, env, cost_fn, gen)):
                    for node in path:
                        trees[s].value[node] += r
        return [self._summarize(t) for t in trees]


@dataclass
class PlanGoal:
    target: Tensor
    height: float
    z_pref: Tensor


@dataclass
class CounterfactualReport:
    names: List[str]
    own_reward: List[float]
    transfer_reward: List[float]
    effect: List[float]
    regret: List[float]

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        return {n: {"own": a, "transfer": b, "effect": c, "regret": d} for n, a, b, c, d in zip(self.names, self.own_reward, self.transfer_reward, self.effect, self.regret)}


@dataclass
class PlanResult:
    actions: List[int]
    weights: Tensor
    search: List[SearchResult]
    report: CounterfactualReport
    goal: PlanGoal
    state: State
    env: Env
    interventions: List[Intervention]


@dataclass
class TrajectoryCertificate:
    finite: bool
    floor_ok: bool
    slide_ok: bool
    speed_ok: bool
    foot_slide_cm_s: float
    raw_foot_slide_cm_s: float
    max_speed: float
    min_height: float
    free_energy_before: float
    free_energy_after: float

    @property
    def ok(self) -> bool:
        return self.finite and self.floor_ok and self.slide_ok and self.speed_ok and self.free_energy_after <= self.free_energy_before + 1e-9


@dataclass
class VerifiedTrajectory:
    positions: Tensor
    velocities: Tensor
    contact: Tensor
    com: Tensor
    weights: Tensor
    fps: float
    source: str
    certificate: TrajectoryCertificate
    objective_before: float = float("nan")
    objective_after: float = float("nan")
    plan: Optional[PlanResult] = None


class SymbolicBridge:
    """Bridge to SymbolicLawDiscoveryEngine: Lyapunov proof of dissipation and law discovery on emitted trajectories."""
    CODES = {"proved": 1.0, "unknown": 0.5, "disproved": 0.0}

    def __init__(self, tiny: bool = True):
        self.tiny, self._engine = tiny, None

    def engine(self):
        if self._engine is None and SymbolicLawDiscoveryEngine is not None:
            try:
                self._engine = SymbolicLawDiscoveryEngine(SymbolicConfig.tiny_local() if self.tiny else SymbolicConfig())
            except Exception:
                self._engine = None
        return self._engine

    def prove_dissipation(self, mass: float, stiffness: float, damping: float) -> Dict[str, float]:
        """dV/dt <= 0 for the damped reduced mode V = k x^2/2 + m v^2/2; engine proof code plus exact grid check of dV/dt."""
        k, m, c = float(stiffness), float(mass), float(damping)
        dyn = {"x": "v", "v": f"-({k / m!r})*x-({c / m!r})*v"}
        code, eng = -1.0, self.engine()
        if eng is not None:
            try:
                cert = eng.prove_lyapunov(dyn, f"0.5*({k!r})*x**2+0.5*({m!r})*v**2", bounds={"x": (-1.0, 1.0), "v": (-1.0, 1.0)})
                code = self.CODES.get(str(getattr(cert, "status", "unknown")), 0.5)
            except Exception:
                code = -1.0
        g = torch.linspace(-1.0, 1.0, 41, dtype=torch.float64)
        x, v = torch.meshgrid(g, g, indexing="ij")
        dvdt = k * x * v + m * v * (-(k / m) * x - (c / m) * v)
        return {"lyapunov_code": code, "dVdt_max": float(dvdt.max()) / (k + m + c)}


class ActiveInferenceLagrangianPlanner:
    """Plans macro-actions by causal MCTS, refines them by VFE/EFE descent, emits verified 360 fps foot-locked trajectories."""

    def __init__(self, config: Optional[ActiveInferenceConfig] = None, rig: Optional[ArticulatedRig] = None, **overrides):
        cfg = config if config is not None else ActiveInferenceConfig()
        self.config = replace(cfg, **overrides) if overrides else cfg
        cfg = self.config
        self.device, self.dtype = resolve_device(cfg.device), compute_dtype(resolve_device(cfg.device))
        base = biped_rig(stiffness=cfg.stiffness) if rig is None else rig
        self.rig = base.to(self.device, self.dtype)
        self.dynamics = LagrangianDynamics(self.rig, cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            world = JEPA3D(self.rig.masses.detach().cpu(), cfg.num_actions, cfg.latent_dim, cfg.hidden, cfg.sigma_obs, cfg.sigma_pref, cfg.ema)
        self.world = world.to(device=self.device, dtype=self.dtype).eval()
        self.mcts = CausalMCTS(self.dynamics, cfg)
        self.symbolic = SymbolicBridge(tiny=cfg.tiny)
        self._trained = False

    def initial_state(self, batch: int = 1) -> State:
        return self.dynamics.initial_state(batch)

    def _observe(self, st: State) -> Tuple[Tensor, Tensor, Tensor]:
        mu, lv = self.world.encode(st.q, st.v)
        return mu, lv, self.world.target_features(st.q, st.v)

    def _cost(self, st: State, w: Tensor, goal: PlanGoal, enc: Optional[Tuple[Tensor, Tensor, Tensor]] = None) -> Tensor:
        mu, lv, y = self._observe(st) if enc is None else enc
        return self.dynamics.stage_cost(st, w, goal) + self.config.efe_weight * self.world.efe(mu, lv, y, goal.z_pref) / self.config.latent_dim

    def default_goal(self, state: State) -> PlanGoal:
        cfg, dyn = self.config, self.dynamics
        com = dyn.com(state.q[:1])
        off = torch.tensor(cfg.goal_offset, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            z_pref = self.world.encode(state.q[:1] + off, torch.zeros_like(state.v[:1]))[0][0]
        return PlanGoal(com[0] + off, float(0.85 * com[0, 1]), z_pref)

    def train_world_model(self, steps: Optional[int] = None) -> Dict[str, float]:
        """Self-supervised VFE training of JEPA-3D on simulated transitions across causal scenarios."""
        cfg, dyn, dev = self.config, self.dynamics, self.device
        steps, b, k = cfg.pretrain_steps if steps is None else steps, cfg.data_batch, cfg.num_actions
        gen = torch.Generator().manual_seed(cfg.seed + 101)
        envs = dyn.make_env(default_interventions())
        env = envs.select(torch.arange(b, device=dev).remainder(envs.gravity.shape[0]))
        st = dyn.initial_state(b)
        st.v = (0.2 * torch.randn(st.v.shape, generator=gen, dtype=torch.float64)).to(dev, self.dtype)
        data = []
        with torch.no_grad():
            for _ in range(3):
                w = Fn.one_hot(torch.randint(0, k, (b,), generator=gen).to(dev), k).to(self.dtype)
                nxt, _, _ = dyn.macro_step(st, env, w)
                data.append((st.q, st.v, w, nxt.q, nxt.v))
                st = nxt
        q0, v0, w, q1, v1 = [torch.cat([d[i] for d in data]) for i in range(5)]
        opt = torch.optim.AdamW([p for p in self.world.parameters() if p.requires_grad], lr=2e-3)
        stats: Dict[str, float] = {}
        self.world.train()
        for _ in range(steps):
            stats = self.world.train_step(opt, q0, v0, w, q1, v1)
        self.world.eval()
        self._trained = True
        return stats

    def ensure_world_model(self) -> None:
        if not self._trained:
            self.train_world_model()

    def evaluate_sequences(self, w: Tensor, state: State, env: Env, goal: PlanGoal) -> Tuple[Tensor, Tensor]:
        """Replay action mixtures w[S,H,K] in scenarios env[S]; returns (reward[S] in (0,1], avg cost[S])."""
        s_n, h = int(w.shape[0]), int(w.shape[1])
        st, total = state.chunk(0, 1).repeat(s_n), torch.zeros(s_n, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            for d in range(h):
                st, _, _ = self.dynamics.macro_step(st, env, w[:, d])
                total = total + self._cost(st, w[:, d], goal)
            avg = total / h
            return torch.exp(-avg / self.config.cost_scale), avg

    def plan(self, state: Optional[State] = None, goal: Optional[PlanGoal] = None, interventions: Optional[Sequence[Intervention]] = None) -> PlanResult:
        """MCTS per causal scenario (row 0 is factual) plus counterfactual transfer / regret of the factual plan."""
        cfg, dyn = self.config, self.dynamics
        self.ensure_world_model()
        state = dyn.initial_state(1) if state is None else state
        goal = self.default_goal(state) if goal is None else goal
        ivs = list(interventions) if interventions else default_interventions()
        if ivs[0].gravity is not None or ivs[0].wind is not None or ivs[0].contact is not None:
            ivs.insert(0, Intervention("factual"))
        env = dyn.make_env(ivs)
        results = self.mcts.search(state, env, lambda s, w: self._cost(s, w, goal))
        h, k, s_n = cfg.horizon, cfg.num_actions, len(ivs)
        acts = [(r.actions + [0] * h)[:h] for r in results]
        w = Fn.one_hot(torch.tensor(acts, device=self.device), k).to(self.dtype)
        own, _ = self.evaluate_sequences(w, state, env, goal)
        tr, _ = self.evaluate_sequences(w[:1].expand(s_n, -1, -1), state, env, goal)
        rep = CounterfactualReport([i.name for i in ivs], own.tolist(), tr.tolist(), (tr - tr[0]).tolist(), (own - tr).tolist())
        return PlanResult(acts[0], w, results, rep, goal, state, env, ivs)

    def _objective(self, w: Tensor, state: State, env: Env, goal: PlanGoal) -> Tensor:
        cfg, world = self.config, self.world
        st, mu_prev = state.chunk(0, 1), self.world.encode(state.q[:1], state.v[:1])[0]
        total = torch.zeros((), dtype=self.dtype, device=self.device)
        for d in range(w.shape[0]):
            wd = w[d:d + 1].clamp(-1.0, 1.0)
            st, _, _ = self.dynamics.macro_step(st, env, wd)
            enc = self._observe(st)
            mp, lp = world.predict(mu_prev, wd)
            total = total + self._cost(st, wd, goal, enc).sum() + cfg.vfe_weight * world.vfe(enc[0], enc[1], mp, lp, enc[2])[0].sum() / cfg.latent_dim
            mu_prev = enc[0]
        return total / w.shape[0]

    def refine(self, w0: Tensor, state: State, env: Env, goal: PlanGoal) -> Tuple[Tensor, float, float]:
        """Projected Adam on mixture weights minimising mean stage cost + VFE through the differentiable simulator; never worse than w0."""
        cfg = self.config
        w = w0.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=cfg.refine_lr)
        best, best_w, first = math.inf, w0.detach().clone(), math.inf
        for it in range(cfg.refine_steps + 1):
            with torch.enable_grad():
                obj = self._objective(w, state, env, goal)
                g = torch.autograd.grad(obj, w, allow_unused=True)[0]
            jv = float(obj.detach()) if math.isfinite(float(obj.detach())) else 1e9
            first = jv if it == 0 else first
            if jv < best:
                best, best_w = jv, w.detach().clone()
            if it == cfg.refine_steps:
                break
            g = torch.zeros_like(w) if g is None else _finite(g)
            w.grad = g / g.norm().clamp_min(1.0)
            opt.step()
            with torch.no_grad():
                w.clamp_(-1.0, 1.0)
        return best_w, first, best

    def _trajectory_free_energy(self, states: List[State], w: Tensor) -> Tuple[float, float]:
        q, v = torch.cat([s.q for s in states]), torch.cat([s.v for s in states])
        with torch.no_grad():
            mu, _ = self.world.encode(q, v)
            mp, lp = self.world.predict(mu[:-1], w)
        _, _, f0, f1 = self.world.infer(q[1:], v[1:], mp, lp, self.config.vfe_steps, self.config.vfe_lr)
        return float(f0), float(f1)

    def emit(self, w: Tensor, state: State, env: Env, source: str = "mcts") -> VerifiedTrajectory:
        """Simulate w[H,K] at fps, lock feet, verify finiteness / floor / foot-slide / speed / free-energy descent."""
        cfg, dyn = self.config, self.dynamics
        st, chunks, macro = state.chunk(0, 1), [state.q[:1]], [state.chunk(0, 1)]
        with torch.no_grad():
            for d in range(w.shape[0]):
                st, fr, _ = dyn.macro_step(st, env.chunk(0, 1), w[d:d + 1], record=True)
                chunks.append(fr[0])
                macro.append(st)
        pos = torch.cat([c if c.dim() == 3 else c.unsqueeze(0) for c in chunks])
        raw_finite = bool(torch.isfinite(pos).all())
        pos = _finite(pos)
        raw_slide = dyn.foot_slide(pos, dyn.foot_mask(pos))
        pos, mask = dyn.lock_feet(pos)
        slide = dyn.foot_slide(pos, mask)
        vel = _finite(torch.gradient(pos, spacing=1.0 / cfg.fps, dim=0)[0])
        speed, min_h = float(vel.norm(dim=-1).max()), float(pos[..., 1].min()) - self.rig.floor
        f0, f1 = self._trajectory_free_energy(macro, w)
        cert = TrajectoryCertificate(raw_finite and math.isfinite(f1), min_h >= -1e-9, slide <= cfg.foot_slide_max_cm_s, speed <= cfg.max_speed, slide, raw_slide, speed, min_h, f0, f1)
        return VerifiedTrajectory(pos, vel, mask, dyn.com(pos), w.detach(), cfg.fps, source, cert)

    def run(self, goal: Optional[PlanGoal] = None, interventions: Optional[Sequence[Intervention]] = None, state: Optional[State] = None) -> VerifiedTrajectory:
        """Full pipeline: counterfactual MCTS -> free-energy refinement -> verified emission (refined -> mcts -> neutral fallback)."""
        plan = self.plan(state, goal, interventions)
        env0, w0 = plan.env.chunk(0, 1), plan.weights[0]
        wr, j0, j1 = self.refine(w0, plan.state, env0, plan.goal)
        neutral = torch.zeros_like(w0)
        neutral[:, 0] = 1.0
        traj = None
        for name, w in (("refined", wr), ("mcts", w0), ("neutral", neutral)):
            traj = self.emit(w, plan.state, env0, name)
            if traj.certificate.ok:
                break
        traj.objective_before, traj.objective_after, traj.plan = j0, j1, plan
        release_vram(self.device)
        return traj

    def discover_law(self, traj: VerifiedTrajectory):
        """Run symbolic law discovery on the COM height ODE of an emitted trajectory (None if engine unavailable)."""
        eng = self.symbolic.engine()
        if eng is None:
            return None
        y, dt = traj.com[:, 1].detach().cpu().numpy().astype(np.float64), 1.0 / self.config.fps
        try:
            return eng.discover(np.stack([y, np.gradient(y, dt)], axis=1), dt, ["y", "vy"])
        except Exception:
            return None

    def certify(self, seed: int = 0) -> Dict[str, float]:
        """Verify EL residual, autograd force, energy/momentum bounds, dissipation, foot-slide, VFE descent, parity."""
        cfg, dt = self.config, self.dtype
        tol = 1e-6 if dt == torch.float64 else 5e-2
        free = replace(self.rig, floor=-1.0e9)
        gen = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64).to(self.device, dt)
        n, k = free.num_nodes, int(free.feet.numel())
        out: Dict[str, float] = {}
        d0 = LagrangianDynamics(free, replace(cfg, damping=0.0, drag=0.0))
        env = d0.make_env([Intervention("vacuum", gravity=(0.0, 0.0, 0.0))])
        q0 = free.positions.unsqueeze(0) + 0.01 * rn(1, n, 3)
        st0 = State(q0, 0.3 * rn(1, n, 3), torch.zeros(1, k, dtype=torch.bool, device=self.device), q0[:, free.feet].clone())
        l0 = d0.rest_lengths(torch.zeros(1, cfg.num_actions, dtype=dt, device=self.device))
        steps = 300

        def roll(dyn: LagrangianDynamics) -> List[State]:
            seq, s = [st0], st0
            with torch.no_grad():
                for _ in range(steps):
                    s = dyn.step(s, env, l0)
                    seq.append(s)
            return seq

        seq = roll(d0)
        qs = torch.cat([s.q for s in seq])
        e = torch.stack([d0.energy(s, l0, env)[0] for s in seq])
        mom = torch.stack([(d0.m3 * s.v).sum(1)[0] for s in seq])
        ang = torch.stack([(d0.m3 * torch.cross(s.q, s.v, dim=-1)).sum(1)[0] for s in seq])
        acc = d0.accel(qs[1:-1], torch.zeros_like(qs[1:-1]), l0.expand(steps - 1, -1), env.select(torch.zeros(steps - 1, dtype=torch.int64, device=self.device)))
        res = ((qs[2:] - 2 * qs[1:-1] + qs[:-2]) / d0.dt ** 2 - acc).abs().max() / acc.abs().max().clamp_min(1e-12)
        qg = qs[1:5].clone().requires_grad_(True)
        gv = torch.autograd.grad(d0.potential(qg, l0.expand(4, -1), env.gravity.expand(4, -1)).sum(), qg)[0]
        fa = d0.accel(qs[1:5], torch.zeros_like(qs[1:5]), l0.expand(4, -1), env.select(torch.zeros(4, dtype=torch.int64, device=self.device))) * d0.m3
        out["el_residual"] = float(res)
        out["autograd_force_error"] = float((fa + gv).abs().max() / fa.abs().max().clamp_min(1e-12))
        out["energy_drift"] = float((e - e[0]).abs().max() / e[0].abs().clamp_min(1e-12))
        out["momentum_error"] = float((mom - mom[0]).abs().max() / (d0.m3 * st0.v.abs()).sum().clamp_min(1e-12))
        out["angular_momentum_error"] = float((ang - ang[0]).abs().max() / (d0.m3 * q0.abs() * st0.v.abs()).sum().clamp_min(1e-12))
        d1 = LagrangianDynamics(free, replace(cfg, drag=0.0))
        e1 = torch.stack([d1.energy(s, l0, env)[0] for s in roll(d1)])
        out["dissipation_ratio"] = float(e1[-1] / e1[0].clamp_min(1e-12))
        w = Fn.one_hot(torch.randint(0, cfg.num_actions, (2,), generator=gen).to(self.device), cfg.num_actions).to(dt)
        state, fenv = self.initial_state(1), self.dynamics.make_env([Intervention("factual")])
        traj = self.emit(w, state, fenv, "certify")
        c = traj.certificate
        out.update(foot_slide_cm_s=c.foot_slide_cm_s, trajectory_finite=float(c.finite), trajectory_ok=float(c.ok), vfe_gain=c.free_energy_before - c.free_energy_after)
        out.update(self.symbolic.prove_dissipation(float(free.masses.min()), float(cfg.stiffness), float(cfg.damping)))
        parity = 0.0
        if self.device.type == "cuda":
            cpu = ActiveInferenceLagrangianPlanner(replace(cfg, device="cpu"))
            ref = cpu.emit(w.cpu(), cpu.initial_state(1), cpu.dynamics.make_env([Intervention("factual")]), "certify")
            parity = float((ref.positions - traj.positions.cpu()).abs().max())
        out["parity_error"] = parity
        out["ok"] = float(out["el_residual"] <= tol and out["autograd_force_error"] <= tol and out["energy_drift"] <= 5e-2 and out["momentum_error"] <= tol
                          and out["angular_momentum_error"] <= tol and out["dissipation_ratio"] <= 1.02 and c.ok and out["dVdt_max"] <= 1e-9
                          and parity <= (1e-8 if dt == torch.float64 else 1e-3))
        return out

    def release(self) -> None:
        release_vram(self.device)


def build_planner(config: Optional[ActiveInferenceConfig] = None, **overrides) -> ActiveInferenceLagrangianPlanner:
    """Factory for ActiveInferenceLagrangianPlanner."""
    return ActiveInferenceLagrangianPlanner(config, **overrides)


def plan_trajectory(config: Optional[ActiveInferenceConfig] = None, **overrides) -> VerifiedTrajectory:
    """One-shot: build a planner and emit a verified trajectory for the default goal."""
    planner = ActiveInferenceLagrangianPlanner(config, **overrides)
    try:
        return planner.run()
    finally:
        planner.release()


def active_inference_backends() -> Dict[str, str]:
    """Report device, precision and symbolic backend availability."""
    dev = resolve_device()
    return {"device": dev.type, "dtype": str(compute_dtype(dev)).replace("torch.", ""), "symbolic": "available" if SymbolicLawDiscoveryEngine is not None else "unavailable"}
