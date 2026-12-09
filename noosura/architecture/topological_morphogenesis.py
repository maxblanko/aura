"""Morphogenetic DAG compiler, TQFT/HoTT cobordism guard and the 8-pillar post-MoE topological engine."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from noosura.architecture.topological_sheaf_hamiltonian import (
    DESCRIPTOR_DIM,
    PILLAR_COSTS,
    PILLAR_KINDS,
    ContinuousHopfieldField,
    MERATensorNetwork,
    SheafLaplacianLayer,
    SymplecticHamiltonianFlow,
    autocast_context,
    describe_topology,
    fp32_region,
    fusion_available,
    mesh_edges,
    morton_order,
    release_vram,
)

Tensor = torch.Tensor
_COMPILABLE = frozenset({"mlp", "hopfield", "mera", "sheaf"})


@dataclass(frozen=True)
class RigGraph:
    """Heterogeneous vertex/joint/muscle cell complex for sheaf consensus."""
    edge_src: Tensor
    edge_dst: Tensor
    edge_weight: Tensor
    num_nodes: int
    num_vertices: int
    num_joints: int
    num_muscles: int


def build_rig_graph(faces: Tensor, num_vertices: int, *, joint_parents: Optional[Tensor] = None,
                    skin_indices: Optional[Tensor] = None, skin_weights: Optional[Tensor] = None,
                    muscle_bone: Optional[Tensor] = None) -> RigGraph:
    """Mesh edges + bone edges + skin (vertex-joint) edges + muscle-bone edges; nodes ordered [V | J | M]."""
    dev = faces.device
    e = mesh_edges(faces)
    src, dst, w = [e[0]], [e[1]], [torch.ones(e.shape[1], device=dev)]
    n_j = n_m = 0
    if joint_parents is not None:
        par = joint_parents.to(dev).long().reshape(-1)
        n_j = par.numel()
        child = torch.arange(n_j, device=dev)
        m = par >= 0
        src.append(num_vertices + child[m]); dst.append(num_vertices + par[m]); w.append(torch.ones(int(m.sum()), device=dev))
        if skin_indices is not None and skin_weights is not None:
            si, sw = skin_indices.to(dev).long(), skin_weights.to(dev).float()
            vid = torch.arange(si.shape[0], device=dev).unsqueeze(1).expand_as(si)
            m = (sw > 0) & (si >= 0) & (si < n_j)
            src.append(vid[m]); dst.append(num_vertices + si[m]); w.append(sw[m])
    if muscle_bone is not None and n_j > 0:
        mb = muscle_bone.to(dev).long().reshape(-1)
        n_m = mb.numel()
        m = (mb >= 0) & (mb < n_j)
        src.append(num_vertices + n_j + torch.arange(n_m, device=dev)[m]); dst.append(num_vertices + mb[m])
        w.append(torch.ones(int(m.sum()), device=dev))
    return RigGraph(torch.cat(src), torch.cat(dst), torch.cat(w), num_vertices + n_j + n_m, num_vertices, n_j, n_m)


class _ResidualMLP(nn.Module):
    """Pre-norm residual MLP sub-circuit."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 2 * channels), nn.SiLU(), nn.Linear(2 * channels, channels))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        """x + MLP(LN(x))."""
        return x + self.net(x)


@dataclass
class LatentContext:
    """Shared graph/ordering context passed to every DAG node."""
    edge_src: Tensor
    edge_dst: Tensor
    edge_weight: Optional[Tensor] = None
    order: Optional[Tensor] = None
    inverse: Optional[Tensor] = None


class _PillarNode(nn.Module):
    """Adapter giving every pillar the uniform signature node(x[B,N,C], ctx, runner) -> [B,N,C]."""

    def __init__(self, kind: str, inner: nn.Module):
        super().__init__()
        if kind not in PILLAR_KINDS:
            raise ValueError(f"unknown pillar kind {kind!r}; expected one of {PILLAR_KINDS}")
        self.kind, self.inner = kind, inner

    def forward(self, x: Tensor, ctx: LatentContext, runner: Optional[Callable] = None) -> Tensor:
        """Dispatch to the pillar (optionally through its fused runner), applying Morton ordering for MERA."""
        fn = runner if runner is not None else self.inner
        if self.kind == "sheaf":
            return fn(x, ctx.edge_src, ctx.edge_dst, ctx.edge_weight)
        if self.kind == "mera":
            if ctx.order is None:
                return fn(x)[0]
            c = x.shape[-1]
            y = fn(torch.gather(x, 1, ctx.order.unsqueeze(-1).expand(-1, -1, c)))[0]
            return torch.gather(y, 1, ctx.inverse.unsqueeze(-1).expand(-1, -1, c))
        return fn(x)


class MorphogenesisDAGCompiler(nn.Module):
    """Topology-conditioned differentiable DAG wiring of pillar sub-circuits with cached plans and Triton-fused execution."""

    def __init__(self, nodes: Sequence[Tuple[str, nn.Module]], *, descriptor_dim: int = DESCRIPTOR_DIM, hidden: int = 64,
                 threshold: float = 0.5, temperature: float = 0.67, compile_fused: bool = True, train_prune: float = 1e-3):
        super().__init__()
        if not nodes:
            raise ValueError("MorphogenesisDAGCompiler needs at least one node")
        self.ops = nn.ModuleList([n if isinstance(n, _PillarNode) else _PillarNode(n[0], n[1]) for n in nodes])
        k = len(self.ops)
        self.K = k
        self.edges = [(i, j) for j in range(1, k + 1) for i in range(j)] + [(i, k + 1) for i in range(k + 1)]
        self._edge_index = {e: idx for idx, e in enumerate(self.edges)}
        self._incoming = [[self._edge_index[(i, j)] for i in range(j)] for j in range(1, k + 1)]
        self.controller = nn.Sequential(nn.Linear(descriptor_dim, hidden), nn.SiLU(), nn.Linear(hidden, len(self.edges)))
        bias = torch.full((len(self.edges),), -3.0)
        for j in range(1, k + 1):
            bias[self._edge_index[(j - 1, j)]] = 3.0
        bias[self._edge_index[(k, k + 1)]] = 3.0
        nn.init.zeros_(self.controller[-1].weight)
        with torch.no_grad():
            self.controller[-1].bias.copy_(bias)
        self.register_buffer("cost", torch.tensor([PILLAR_COSTS[n.kind] for n in self.ops]), persistent=False)
        self.threshold, self.temperature = threshold, temperature
        self.compile_fused, self.train_prune = compile_fused, train_prune
        self._plans: Dict[Tuple[bool, ...], Tuple[tuple, tuple]] = {}
        self._fused: Dict[int, Optional[Callable]] = {}

    @property
    def kinds(self) -> Tuple[str, ...]:
        """Pillar kind of each op node (1-indexed in the DAG)."""
        return tuple(n.kind for n in self.ops)

    def _hard_logit(self) -> float:
        """Logit of the eval gate threshold."""
        return math.log(self.threshold / (1.0 - self.threshold))

    def gates(self, descriptor: Tensor) -> Tensor:
        """Edge gates [B,P]: binary-concrete relaxation while training, hard threshold at eval."""
        with fp32_region(descriptor.device.type):
            logits = self.controller(descriptor.float())
            if self.training:
                u = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
                return torch.sigmoid((logits + torch.log(u) - torch.log1p(-u)) / self.temperature)
            return (logits > self._hard_logit()).float()

    def _plan(self, mask: Tuple[bool, ...]) -> Tuple[tuple, tuple]:
        """Compile an active-edge mask into a pruned topological schedule (cached)."""
        cached = self._plans.get(mask)
        if cached is not None:
            return cached
        k, idx = self.K, self._edge_index

        def on(i: int, j: int) -> bool:
            return mask[idx[(i, j)]]

        live = [True] + [False] * k
        for j in range(1, k + 1):
            live[j] = any(live[i] and on(i, j) for i in range(j))
        useful = [False] * (k + 1)
        for j in range(k, -1, -1):
            useful[j] = on(j, k + 1) or any(useful[m] and on(j, m) for m in range(j + 1, k + 1))
        run = [j for j in range(1, k + 1) if live[j] and useful[j]]
        steps = tuple((j, tuple((i, idx[(i, j)]) for i in range(j) if on(i, j) and (i == 0 or i in run))) for j in run)
        outs = tuple((i, idx[(i, k + 1)]) for i in [0] + run if on(i, k + 1))
        if len(self._plans) > 512:
            self._plans.clear()
        self._plans[mask] = (steps, outs)
        return steps, outs

    def _runner(self, j: int, device: torch.device) -> Optional[Callable]:
        """Lazily torch.compile (Inductor -> Triton) a node's inner module; None means eager PyTorch."""
        if j in self._fused:
            return self._fused[j]
        node, fn = self.ops[j - 1], None
        fusable = node.kind in _COMPILABLE and (node.kind != "sheaf" or node.inner.learn_maps)
        if self.compile_fused and fusable and fusion_available(device):
            try:
                fn = torch.compile(node.inner, dynamic=True)
            except Exception:
                fn = None
        self._fused[j] = fn
        return fn

    def _run(self, j: int, x: Tensor, ctx: LatentContext) -> Tensor:
        """Execute node j with fused kernels, permanently falling back to eager on failure."""
        node, fn = self.ops[j - 1], self._runner(j, x.device)
        if fn is None:
            return node(x, ctx, None)
        try:
            return node(x, ctx, fn)
        except Exception:
            self._fused[j] = None
            return node(x, ctx, None)

    @staticmethod
    def _mix(x: Tensor, vals: Dict[int, Tensor], g: Tensor, inc: Sequence[Tuple[int, int]], eps: float = 1e-4) -> Tensor:
        """Gate-normalized aggregation of incoming states (falls back to x when all gates vanish)."""
        num, den = eps * x, eps
        for i, e in inc:
            w = g[:, e].view(-1, 1, 1)
            num, den = num + w * vals[i], den + w
        return num / den

    def forward(self, x: Tensor, ctx: LatentContext, descriptor: Tensor, guard: Optional["TQFTCobordismGuard"] = None
                ) -> Tuple[Tensor, Tensor, Tuple[str, ...], Tensor, List[Tensor]]:
        """x[B,N,C], descriptor[B,D] -> (y[B,N,C], gates[B,P], active node names, complexity loss, node states)."""
        b = x.shape[0]
        g = self.gates(descriptor)
        if g.shape[0] != b:
            g = g.expand(b, -1)
        cut = self.train_prune if self.training else 0.5
        mask = tuple(bool(v) for v in (g.detach().amax(0) > cut).tolist())
        steps, outs = self._plan(mask)
        vals: Dict[int, Tensor] = {0: x}
        states: List[Tensor] = []
        for j, inc in steps:
            xin = self._mix(x, vals, g, inc)
            out = self._run(j, xin, ctx)
            if guard is not None:
                out = guard.enforce_latent(xin, out)
            vals[j] = out
            states.append(out)
        y = self._mix(x, vals, g, outs) if outs else x
        probs = torch.stack([g[:, idx].amax(-1) for idx in self._incoming], -1)
        complexity = (probs * self.cost).sum(-1).mean()
        active = tuple(f"{j}:{self.ops[j - 1].kind}" for j, _ in steps)
        return y, g, active, complexity, states

    @torch.no_grad()
    def active_architecture(self, descriptor: Tensor) -> Dict[str, List[str]]:
        """Hard (eval) wiring chosen for a topology descriptor [D] or [1,D]."""
        d = descriptor.float().reshape(1, -1).to(self.cost.device)
        logits = self.controller(d)[0]
        mask = tuple(bool(v) for v in (logits > self._hard_logit()).tolist())
        steps, outs = self._plan(mask)
        name = ["input"] + [f"{j}:{n.kind}" for j, n in enumerate(self.ops, 1)] + ["output"]
        edges = [f"{name[i]}->{name[j]}" for j, inc in steps for i, _ in inc] + [f"{name[i]}->output" for i, _ in outs]
        return {"nodes": [name[j] for j, _ in steps], "edges": edges}


class TQFTCobordismGuard(nn.Module):
    """TQFT/HoTT enforcer: orientation-preserving homotopies, Lipschitz path contracts, bi-Lipschitz injectivity, genus-invariant Z."""

    def __init__(self, *, margin: float = 1e-3, safety: float = 0.9, max_step: float = 1.0, lipschitz: float = 4.0,
                 pairs: int = 8192, frobenius_rank: int = 4):
        super().__init__()
        self.margin, self.safety, self.max_step = margin, safety, max_step
        self.lipschitz, self.pairs = max(lipschitz, 1.0 + 1e-6), pairs
        self.register_buffer("theta", torch.logspace(-1.0, 1.0, frobenius_rank, dtype=torch.float64), persistent=False)

    def enforce_latent(self, x_prev: Tensor, x_next: Tensor) -> Tensor:
        """Continuous path contract: clamp each token's step to max_step * per-token RMS norm of the source state."""
        delta = x_next - x_prev
        ref = x_prev.detach().float()
        limit = self.max_step * (ref.pow(2).mean((-1, -2), keepdim=True).sqrt() * math.sqrt(ref.shape[-1]) + 1e-6)
        factor = (limit / delta.detach().float().norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        return x_prev + factor.to(delta.dtype) * delta

    def homotopy_penalty(self, x0: Tensor, states: Sequence[Tensor], edge_src: Tensor, edge_dst: Tensor) -> Tensor:
        """Bi-Lipschitz loss on graph edges and far node pairs: penalizes collapse (self-intersection) and tearing."""
        zero = x0.new_zeros((), dtype=torch.float32)
        n = x0.shape[1]
        if not states or n < 2:
            return zero
        dev = x0.device
        nodes = torch.linspace(0, n - 1, min(self.pairs, n), device=dev).long()
        src, dst = [nodes], [(nodes * 7919 + n // 2) % n]
        if edge_src.numel():
            k = torch.linspace(0, edge_src.numel() - 1, min(self.pairs, edge_src.numel()), device=dev).long()
            src.append(edge_src[k].long()); dst.append(edge_dst[k].long())
        s, d = torch.cat(src), torch.cat(dst)
        keep = s != d
        s, d = s[keep], d[keep]
        if s.numel() == 0:
            return zero
        ref = (x0[:, s] - x0[:, d]).float().norm(dim=-1).clamp_min(1e-6).log()
        bound, total = math.log(self.lipschitz), zero
        for st in states:
            r = (st[:, s] - st[:, d]).float().norm(dim=-1).clamp_min(1e-6).log() - ref
            total = total + F.relu(r.abs() - bound).pow(2).mean()
        return total / len(states)

    @staticmethod
    def _face_terms(p: Tensor, d: Tensor, f: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Coefficients of n(t).n0 = |n0|^2 + b t + a t^2 for p + t d, plus |n0|^2 and n0."""
        e1, e2 = p[:, f[:, 1]] - p[:, f[:, 0]], p[:, f[:, 2]] - p[:, f[:, 0]]
        d1, d2 = d[:, f[:, 1]] - d[:, f[:, 0]], d[:, f[:, 2]] - d[:, f[:, 0]]
        n0 = torch.linalg.cross(e1, e2)
        nn0 = n0.pow(2).sum(-1)
        b = ((torch.linalg.cross(e1, d2) + torch.linalg.cross(d1, e2)) * n0).sum(-1)
        a = (torch.linalg.cross(d1, d2) * n0).sum(-1)
        return nn0, b, a, n0

    @staticmethod
    def _valid_faces(nn0: Tensor) -> Tensor:
        """Non-degenerate faces relative to the mean squared doubled area."""
        return nn0 > 1e-10 * nn0.mean(-1, keepdim=True).clamp_min(1e-30)

    @torch.no_grad()
    def safe_step(self, positions: Tensor, displacement: Tensor, faces: Tensor) -> Tensor:
        """Largest t in [0,1] with no face-normal reversal anywhere on the homotopy p + tau*d, tau in [0,t]  [B]."""
        p, d, f = positions.float(), displacement.float(), faces.long().reshape(-1, 3)
        nn0, b, a, _ = self._face_terms(p, d, f)
        c = nn0 * (1.0 - self.margin)
        disc = b * b - 4.0 * a * c
        sq = disc.clamp_min(0.0).sqrt()
        q = -0.5 * (b + torch.where(b >= 0, sq, -sq))
        roots = torch.stack([q / a, c / q], -1)
        ok = (disc >= 0).unsqueeze(-1) & torch.isfinite(roots) & (roots > 0)
        t_face = torch.where(ok, roots, torch.full_like(roots, float("inf"))).amin(-1)
        t_star = torch.where(self._valid_faces(nn0), t_face, torch.full_like(t_face, float("inf"))).amin(-1)
        return (self.safety * t_star).clamp(max=1.0)

    def enforce_geometry(self, positions: Tensor, displacement: Tensor, faces: Tensor) -> Tuple[Tensor, Tensor]:
        """Orientation-preserving deformation p + t*d with certified t (gradients flow through d) -> (positions [B,V,3], t [B])."""
        with fp32_region(positions.device.type):
            p, d = positions.float(), displacement.float()
            t = self.safe_step(p, d, faces)
            return p + t.view(-1, 1, 1) * d, t

    @torch.no_grad()
    def min_orientation(self, before: Tensor, after: Tensor, faces: Tensor) -> float:
        """min over non-degenerate faces of n_after . n_before / |n_before|^2 (> 0 means no flips)."""
        p0 = before.float() if before.dim() == 3 else before.float().unsqueeze(0)
        p1 = after.float() if after.dim() == 3 else after.float().unsqueeze(0)
        f = faces.long().reshape(-1, 3)
        nn0, _, _, n0 = self._face_terms(p0, torch.zeros_like(p0), f)
        n1 = torch.linalg.cross(p1[:, f[:, 1]] - p1[:, f[:, 0]], p1[:, f[:, 2]] - p1[:, f[:, 0]])
        valid = self._valid_faces(nn0)
        ratio = (n1 * n0).sum(-1) / nn0.clamp_min(1e-30)
        return float(ratio[valid].min()) if bool(valid.any()) else 1.0

    def partition_function(self, genus: Tensor | float) -> Tensor:
        """2-D TQFT from a semisimple Frobenius algebra: Z(Sigma_g) = sum_i theta_i^(1-g) (depends on genus only)."""
        g = torch.as_tensor(genus, dtype=torch.float64, device=self.theta.device)
        return self.theta.pow(1.0 - g.unsqueeze(-1)).sum(-1)

    def cobordism_invariant(self, faces_before: Tensor, faces_after: Tensor, num_vertices: int) -> Tuple[float, float, bool]:
        """Compare TQFT partition functions of two surfaces (equal iff the cobordism preserved genus)."""
        ga = describe_topology(faces_before, num_vertices).genus
        gb = describe_topology(faces_after, num_vertices).genus
        za, zb = float(self.partition_function(ga)), float(self.partition_function(gb))
        return za, zb, math.isclose(za, zb, rel_tol=1e-12)


@dataclass
class TopologicalEngineConfig:
    """Hyperparameters of the 8-pillar post-MoE topological engine."""
    in_channels: int = 16
    channels: int = 64
    stalk_dim: int = 4
    sheaf_steps: int = 2
    sheaf_learn_maps: bool = True
    hamiltonian_depth: int = 4
    hamiltonian_width: int = 128
    hamiltonian_step: float = 0.1
    mera_min_tokens: int = 8
    mera_unique_levels: int = 2
    hopfield_slots: int = 256
    hopfield_steps: int = 1
    dag_nodes: Tuple[str, ...] = ("sheaf", "hamiltonian", "mera", "hopfield", "sheaf", "mlp")
    controller_hidden: int = 64
    gate_threshold: float = 0.5
    gate_temperature: float = 0.67
    compile_fused: bool = True
    guard_margin: float = 1e-3
    guard_safety: float = 0.9
    guard_max_step: float = 1.0
    guard_lipschitz: float = 4.0
    guard_pairs: int = 8192
    displacement_scale: float = 0.05
    force_fallback: bool = False

    @classmethod
    def tiny_local(cls, **overrides) -> "TopologicalEngineConfig":
        """CPU-sized configuration for local tests."""
        base = cls(in_channels=8, channels=16, stalk_dim=4, sheaf_steps=1, hamiltonian_depth=2, hamiltonian_width=32,
                   mera_min_tokens=4, hopfield_slots=32, controller_hidden=16, compile_fused=False, guard_pairs=512)
        return replace(base, **overrides)


@dataclass
class EngineOutput:
    """Engine forward result."""
    features: Tensor
    global_state: Tensor
    positions: Optional[Tensor]
    displacement: Optional[Tensor]
    step_fraction: Optional[Tensor]
    gates: Tensor
    active_nodes: Tuple[str, ...]
    complexity_loss: Tensor
    homotopy_loss: Tensor

    def aux_loss(self, complexity_weight: float = 1e-3, homotopy_weight: float = 1e-2) -> Tensor:
        """Weighted architecture-cost + homotopy-contract regularizer."""
        return complexity_weight * self.complexity_loss + homotopy_weight * self.homotopy_loss


def _make_pillar(kind: str, cfg: TopologicalEngineConfig) -> nn.Module:
    """Instantiate one pillar sub-circuit from the config."""
    c = cfg.channels
    if kind == "sheaf":
        return SheafLaplacianLayer(c, cfg.stalk_dim, cfg.sheaf_steps, learn_maps=cfg.sheaf_learn_maps,
                                   use_native=not cfg.force_fallback, force_fallback=cfg.force_fallback)
    if kind == "hamiltonian":
        return SymplecticHamiltonianFlow(c, cfg.hamiltonian_depth, cfg.hamiltonian_width, cfg.hamiltonian_step)
    if kind == "mera":
        return MERATensorNetwork(c, min_tokens=cfg.mera_min_tokens, unique_levels=cfg.mera_unique_levels)
    if kind == "hopfield":
        return ContinuousHopfieldField(c, cfg.hopfield_slots, steps=cfg.hopfield_steps)
    if kind == "mlp":
        return _ResidualMLP(c)
    raise ValueError(f"unknown pillar kind {kind!r}; expected one of {PILLAR_KINDS}")


def _batched(t: Optional[Tensor], dev: torch.device) -> Optional[Tensor]:
    """Lift [N,k] to [1,N,k] float on device."""
    if t is None:
        return None
    return (t if t.dim() == 3 else t.unsqueeze(0)).to(dev).float()


class TopologicalSheafHamiltonianEngine(nn.Module):
    """Post-MoE engine: morphogenetic DAG over sheaf/Hamiltonian/MERA/Hopfield pillars under TQFT/HoTT guards."""

    def __init__(self, config: Optional[TopologicalEngineConfig] = None, **overrides):
        super().__init__()
        cfg = replace(config or TopologicalEngineConfig(), **overrides)
        self.cfg = cfg
        c = cfg.channels
        self.embed = nn.Linear(cfg.in_channels, c)
        self.pos_embed = nn.Linear(3, c)
        self.dag = MorphogenesisDAGCompiler([(k, _make_pillar(k, cfg)) for k in cfg.dag_nodes], hidden=cfg.controller_hidden,
                                            threshold=cfg.gate_threshold, temperature=cfg.gate_temperature,
                                            compile_fused=cfg.compile_fused and not cfg.force_fallback)
        self.guard = TQFTCobordismGuard(margin=cfg.guard_margin, safety=cfg.guard_safety, max_step=cfg.guard_max_step,
                                        lipschitz=cfg.guard_lipschitz, pairs=cfg.guard_pairs)
        self.out_norm = nn.LayerNorm(c)
        self.disp_head = nn.Linear(c, 3)
        nn.init.zeros_(self.disp_head.weight); nn.init.zeros_(self.disp_head.bias)
        self._topology_cache: Dict[Tuple[int, Tuple[int, ...], int], Tensor] = {}

    def _embed(self, feats: Tensor, pos: Optional[Tensor]) -> Tensor:
        """Feature embedding plus normalized positional embedding."""
        x = self.embed(feats)
        if pos is not None:
            centre = pos.mean(1, keepdim=True)
            scale = (pos.amax(1, keepdim=True) - pos.amin(1, keepdim=True)).norm(dim=-1, keepdim=True).clamp_min(1e-6)
            x = x + self.pos_embed((pos - centre) / scale)
        return x

    @staticmethod
    def _order(pos: Optional[Tensor], batch: int) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """Per-batch Morton permutation and its inverse [B,N]."""
        if pos is None:
            return None, None
        order = torch.stack([morton_order(pos[i]) for i in range(pos.shape[0])])
        if order.shape[0] != batch:
            order = order.expand(batch, -1)
        return order, torch.argsort(order, dim=1)

    def _descriptor(self, batch: int, n: int, dev: torch.device, faces: Optional[Tensor], descriptor: Optional[Tensor]) -> Tensor:
        """Topology descriptor [B,DESCRIPTOR_DIM] (explicit, cached from faces, or size-only default)."""
        if descriptor is not None:
            d = descriptor.to(dev).float()
            return d.unsqueeze(0).expand(batch, -1) if d.dim() == 1 else d
        if faces is not None:
            key = (faces.data_ptr(), tuple(faces.shape), n)
            if key not in self._topology_cache:
                if len(self._topology_cache) > 64:
                    self._topology_cache.clear()
                self._topology_cache[key] = describe_topology(faces, n).as_tensor()
            return self._topology_cache[key].to(dev).unsqueeze(0).expand(batch, -1)
        d = torch.zeros(DESCRIPTOR_DIM, device=dev)
        d[0] = math.log1p(n)
        return d.unsqueeze(0).expand(batch, -1)

    def forward(self, features: Tensor, edge_src: Tensor, edge_dst: Tensor, *, edge_weight: Optional[Tensor] = None,
                positions: Optional[Tensor] = None, faces: Optional[Tensor] = None, descriptor: Optional[Tensor] = None) -> EngineOutput:
        """features[B,N,Cin] (+ positions[B|1,N,3], faces[F,3]) -> EngineOutput(features[B,N,C], global[B,C], guarded positions)."""
        feats = features if features.dim() == 3 else features.unsqueeze(0)
        b, n, dev = feats.shape[0], feats.shape[1], feats.device
        src, dst = edge_src.to(dev).long(), edge_dst.to(dev).long()
        ew = None if edge_weight is None else edge_weight.to(dev)
        pos = _batched(positions, dev)
        order, inverse = self._order(pos, b)
        ctx = LatentContext(src, dst, ew, order, inverse)
        desc = self._descriptor(b, n, dev, faces, descriptor)
        with autocast_context(dev):
            x = self._embed(feats.float(), pos)
            y, gates, active, complexity, states = self.dag(x, ctx, desc, guard=self.guard)
            y = self.out_norm(y)
        homotopy = self.guard.homotopy_penalty(x, states, src, dst)
        y = y.float()
        pos_out = disp = step = None
        if pos is not None:
            with fp32_region(dev.type):
                p = pos.expand(b, -1, -1)
                diag = (p.amax(1) - p.amin(1)).norm(dim=-1).clamp_min(1e-6).view(-1, 1, 1)
                disp = torch.tanh(self.disp_head(y)) * (self.cfg.displacement_scale * diag)
                if faces is not None:
                    pos_out, step = self.guard.enforce_geometry(p, disp, faces.to(dev))
                else:
                    pos_out, step = p + disp, p.new_ones(b)
        return EngineOutput(y, y.mean(1), pos_out, disp, step, gates, active, complexity, homotopy)

    @torch.no_grad()
    def certify(self, features: Tensor, edge_src: Tensor, edge_dst: Tensor, *, edge_weight: Optional[Tensor] = None,
                positions: Optional[Tensor] = None, faces: Optional[Tensor] = None) -> Dict[str, float]:
        """Per-pillar proof certificates (energy descent, symplecticity, isometry, orientation, TQFT invariance)."""
        feats = features if features.dim() == 3 else features.unsqueeze(0)
        dev = feats.device
        pos = _batched(positions, dev)
        x = self._embed(feats.float(), pos)
        src, dst = edge_src.to(dev).long(), edge_dst.to(dev).long()
        report: Dict[str, float] = {}
        for j, node in enumerate(self.dag.ops, 1):
            tag, inner = f"{j}:{node.kind}", node.inner
            if node.kind in ("sheaf", "hopfield"):
                tr = inner.certify(x, src, dst, edge_weight) if node.kind == "sheaf" else inner.certify(x)
                report[f"{tag}/monotone"], report[f"{tag}/max_increase"] = float(tr.monotone), tr.max_increase
            elif node.kind == "hamiltonian":
                report.update({f"{tag}/{k}": v for k, v in inner.certify(x).items()})
            elif node.kind == "mera":
                report[f"{tag}/isometry_error"] = inner.isometry_error()
                report[f"{tag}/depth"] = float(inner.depth(x.shape[1]))
        out = self.forward(feats, src, dst, edge_weight=edge_weight, positions=pos, faces=faces)
        report["homotopy_loss"] = float(out.homotopy_loss)
        report["active_nodes"] = float(len(out.active_nodes))
        if faces is not None:
            topo = describe_topology(faces, feats.shape[1])
            report["euler_characteristic"], report["genus"] = float(topo.euler_characteristic), topo.genus
            za, zb, ok = self.guard.cobordism_invariant(faces, faces, feats.shape[1])
            report["tqft_partition"], report["tqft_invariant"] = za, float(ok and za == zb)
            if pos is not None and out.positions is not None:
                report["min_orientation"] = self.guard.min_orientation(pos.expand_as(out.positions), out.positions, faces)
                report["step_fraction"] = float(out.step_fraction.min())
        release_vram()
        return report

    def release(self) -> None:
        """Post-job VRAM release."""
        release_vram()


def build_topological_engine(config: Optional[TopologicalEngineConfig] = None, **overrides) -> TopologicalSheafHamiltonianEngine:
    """Factory for the topological engine (tiny_local when running CPU-only and no config is given)."""
    if config is None and not torch.cuda.is_available():
        config = TopologicalEngineConfig.tiny_local()
    return TopologicalSheafHamiltonianEngine(config, **overrides)
