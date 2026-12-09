"""Post-MoE topological engine: sheaf consensus, reversible symplectic flows, MERA, Hopfield memory, morphogenesis and TQFT/HoTT guards."""
from __future__ import annotations

import contextlib
import importlib.util
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from noosura.native_triton.fused_sheaf_pde_kernels import build_constant_sheaf as _nt_constant_sheaf
    from noosura.native_triton.fused_sheaf_pde_kernels import sheaf_laplacian_apply as _nt_sheaf_apply
    _NATIVE_SHEAF = True
except Exception:
    try:
        from noosura.native_triton import build_constant_sheaf as _nt_constant_sheaf
        from noosura.native_triton import sheaf_laplacian_apply as _nt_sheaf_apply
        _NATIVE_SHEAF = True
    except Exception:
        _nt_constant_sheaf = None
        _nt_sheaf_apply = None
        _NATIVE_SHEAF = False

Tensor = torch.Tensor
VRAM_GUARD_BYTES = 8 * 1024 ** 3
DESCRIPTOR_DIM = 8
PILLAR_KINDS = ("sheaf", "hamiltonian", "mera", "hopfield", "mlp")
PILLAR_COSTS = {"sheaf": 2.0, "hamiltonian": 1.5, "mera": 1.0, "hopfield": 1.0, "mlp": 0.5}
_MORPHOGENESIS_EXPORTS = frozenset({"RigGraph", "build_rig_graph", "LatentContext", "MorphogenesisDAGCompiler",
                                    "TQFTCobordismGuard", "TopologicalEngineConfig", "EngineOutput",
                                    "TopologicalSheafHamiltonianEngine", "build_topological_engine"})
_NATIVE_VERIFIED: Dict[str, bool] = {}


def negotiate_dtype(device: torch.device | str) -> torch.dtype:
    """Precision contract: bf16 on sm>=80, fp16 on older CUDA, fp32 on CPU/MPS."""
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(dev)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def autocast_context(device: torch.device | str):
    """Autocast context matching the negotiated precision (no-op on CPU/MPS)."""
    dev = torch.device(device)
    dtype = negotiate_dtype(dev)
    if dev.type == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def fp32_region(device_type: str):
    """Disable autocast so certified numerics (expm, scatter, energies) run in fp32."""
    if device_type in ("cuda", "cpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


def vram_chunk(default: int, device: torch.device | str) -> int:
    """Scale a token chunk size down proportionally when free VRAM is below the 8 GB guard."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return default
    try:
        free, _ = torch.cuda.mem_get_info(dev)
    except Exception:
        return default
    if free >= VRAM_GUARD_BYTES:
        return default
    return max(1024, int(default * max(free, 1) / VRAM_GUARD_BYTES))


def release_vram() -> None:
    """Return cached CUDA blocks to the driver after a job."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fusion_available(device: torch.device | str) -> bool:
    """True when torch.compile can lower to Triton kernels on this device."""
    dev = torch.device(device)
    return (dev.type == "cuda" and torch.cuda.is_available() and hasattr(torch, "compile")
            and importlib.util.find_spec("triton") is not None)


def topological_backends() -> Dict[str, bool]:
    """Availability of native sheaf kernels, Triton and CUDA fusion."""
    return {"native_sheaf": _NATIVE_SHEAF, "triton": importlib.util.find_spec("triton") is not None,
            "cuda": torch.cuda.is_available(), "fusion": fusion_available("cuda")}


def mesh_edges(faces: Tensor) -> Tensor:
    """Unique undirected edges [2,E] (src<dst) of a triangle mesh."""
    f = faces.long().reshape(-1, 3)
    e = torch.sort(torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 0), 1).values
    return torch.unique(e, dim=0).t().contiguous()


def connected_components(num_nodes: int, src: Tensor, dst: Tensor) -> Tensor:
    """Component label per node (SciPy csgraph, else min-label propagation with pointer jumping)."""
    if num_nodes == 0:
        return torch.zeros(0, dtype=torch.long, device=src.device)
    try:
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components as _cc
        s, d = src.detach().long().cpu().numpy(), dst.detach().long().cpu().numpy()
        graph = coo_matrix((np.ones(s.shape[0], dtype=np.int8), (s, d)), shape=(num_nodes, num_nodes))
        _, lab = _cc(graph, directed=False)
        return torch.as_tensor(lab, dtype=torch.long, device=src.device)
    except Exception:
        labels = torch.arange(num_nodes, device=src.device)
        if src.numel() == 0:
            return labels
        s, d = src.long(), dst.long()
        for _ in range(num_nodes + 1):
            m = torch.minimum(labels[s], labels[d])
            new = labels.scatter_reduce(0, s, m, reduce="amin").scatter_reduce(0, d, m, reduce="amin")
            new = new[new]
            if torch.equal(new, labels):
                break
            labels = new
        return labels


@dataclass(frozen=True)
class TopologyDescriptor:
    """Combinatorial topology summary driving morphogenesis."""
    num_vertices: int
    num_faces: int
    num_edges: int
    euler_characteristic: int
    components: int
    boundary_loops: int
    genus: float
    num_joints: int
    num_muscles: int

    def as_tensor(self, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        """Normalized [DESCRIPTOR_DIM] feature vector."""
        vals = [math.log1p(self.num_vertices), math.log1p(self.num_faces), math.log1p(self.genus),
                math.log1p(self.components), math.log1p(self.boundary_loops), math.log1p(self.num_joints),
                math.log1p(self.num_muscles), math.asinh(self.euler_characteristic) / 10.0]
        return torch.tensor(vals, dtype=dtype, device=device)


def describe_topology(faces: Tensor, num_vertices: int, num_joints: int = 0, num_muscles: int = 0) -> TopologyDescriptor:
    """Euler characteristic, components, boundary loops and orientable genus g=(2c-chi-b)/2."""
    f = faces.detach().long().reshape(-1, 3)
    if f.shape[0] == 0:
        return TopologyDescriptor(num_vertices, 0, 0, num_vertices, num_vertices, 0, 0.0, num_joints, num_muscles)
    he = torch.sort(torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 0), 1).values
    uniq, counts = torch.unique(he, dim=0, return_counts=True)
    used = torch.zeros(num_vertices, dtype=torch.bool, device=f.device)
    used[f.reshape(-1)] = True
    chi = int(used.sum()) - int(uniq.shape[0]) + int(f.shape[0])
    comps = int(torch.unique(connected_components(num_vertices, uniq[:, 0], uniq[:, 1])[used]).numel())
    bnd = uniq[counts == 1]
    loops = 0
    if bnd.shape[0]:
        bl = connected_components(num_vertices, bnd[:, 0], bnd[:, 1])
        mask = torch.zeros(num_vertices, dtype=torch.bool, device=f.device)
        mask[bnd.reshape(-1)] = True
        loops = int(torch.unique(bl[mask]).numel())
    genus = max(0.0, (2 * comps - chi - loops) / 2.0)
    return TopologyDescriptor(num_vertices, int(f.shape[0]), int(uniq.shape[0]), chi, comps, loops, genus, num_joints, num_muscles)


def _spread_bits(v: Tensor) -> Tensor:
    """Interleave 21-bit integers with two zero bits (3-D Morton)."""
    v = v & 0x1FFFFF
    v = (v | (v << 32)) & 0x1F00000000FFFF
    v = (v | (v << 16)) & 0x1F0000FF0000FF
    v = (v | (v << 8)) & 0x100F00F00F00F00F
    v = (v | (v << 4)) & 0x10C30C30C30C30C3
    return (v | (v << 2)) & 0x1249249249249249


def morton_order(positions: Tensor) -> Tensor:
    """Z-order permutation [N] giving spatially coherent 1-D sequences for MERA."""
    p = positions.detach().float().reshape(-1, 3)
    lo = p.amin(0)
    span = (p.amax(0) - lo).max().clamp_min(1e-12)
    q = ((p - lo) / span * 2097151.0).round().long().clamp(0, 2097151)
    code = _spread_bits(q[:, 0]) | (_spread_bits(q[:, 1]) << 1) | (_spread_bits(q[:, 2]) << 2)
    return torch.argsort(code)


@dataclass(frozen=True)
class DescentTrace:
    """Energy sequence of a gradient-flow pillar with monotonicity certificate (dV/dt <= 0)."""
    energies: Tuple[float, ...]
    monotone: bool
    max_increase: float


def _trace(energies: Sequence[float], rtol: float = 1e-5) -> DescentTrace:
    """Build a DescentTrace from an energy list."""
    inc = max([b - a for a, b in zip(energies[:-1], energies[1:])], default=0.0)
    scale = max(abs(energies[0]), 1e-12) if energies else 1.0
    return DescentTrace(tuple(float(e) for e in energies), inc <= rtol * scale, float(inc))


class SheafLaplacianLayer(nn.Module):
    """O(E) cellular sheaf diffusion over vertex/joint/muscle stalks with orthogonal restriction maps and certified descent."""

    def __init__(self, channels: int, stalk_dim: int = 4, steps: int = 2, *, learn_maps: bool = True,
                 safety: float = 0.95, use_native: bool = True, force_fallback: bool = False):
        super().__init__()
        if channels % stalk_dim:
            raise ValueError(f"channels={channels} must be divisible by stalk_dim={stalk_dim}")
        self.channels, self.d, self.f = channels, stalk_dim, channels // stalk_dim
        self.steps, self.safety, self.use_native, self.force_fallback = steps, safety, use_native, force_fallback
        self.n_skew = stalk_dim * (stalk_dim - 1) // 2
        self.map_net = (nn.Sequential(nn.Linear(2 * channels, channels), nn.SiLU(), nn.Linear(channels, 2 * self.n_skew))
                        if learn_maps and self.n_skew else None)
        if self.map_net is not None:
            nn.init.zeros_(self.map_net[-1].weight); nn.init.zeros_(self.map_net[-1].bias)
        self.alpha_logit = nn.Parameter(torch.tensor(1.0))
        self.norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, 2 * channels), nn.SiLU(), nn.Linear(2 * channels, channels))
        nn.init.zeros_(self.ffn[-1].weight); nn.init.zeros_(self.ffn[-1].bias)
        self.register_buffer("_iu", torch.triu_indices(stalk_dim, stalk_dim, 1), persistent=False)

    @property
    def learn_maps(self) -> bool:
        """Whether restriction maps are feature-conditioned (non-constant sheaf)."""
        return self.map_net is not None

    def restriction_maps(self, x: Tensor, src: Tensor, dst: Tensor) -> Tuple[Tensor, Tensor]:
        """Orthogonal restriction maps F_src, F_dst [B,E,d,d] = expm(skew(MLP(x_u, x_v)))."""
        v = self.map_net(torch.cat([x[:, src], x[:, dst]], -1)).float()
        b, e = v.shape[:2]
        a = v.new_zeros(b, e, 2, self.d, self.d)
        a[..., self._iu[0], self._iu[1]] = v.view(b, e, 2, self.n_skew)
        maps = torch.linalg.matrix_exp(a - a.transpose(-1, -2))
        return maps[:, :, 0], maps[:, :, 1]

    def step_size(self, w: Tensor, src: Tensor, dst: Tensor, n: int) -> Tensor:
        """Descent-safe step sigma(a)*safety*2/lambda_max with block-Gershgorin bound lambda_max <= 2*max weighted degree."""
        if w.dim() == 1:
            deg = w.new_zeros(n).index_add_(0, src, w).index_add_(0, dst, w)
            bound = 2.0 * deg.max().reshape(1)
        else:
            deg = w.new_zeros(w.shape[0], n).index_add_(1, src, w).index_add_(1, dst, w)
            bound = 2.0 * deg.amax(1)
        return torch.sigmoid(self.alpha_logit) * self.safety * 2.0 / bound.clamp_min(1e-12)

    @staticmethod
    def _local_laplacian(x4: Tensor, src: Tensor, dst: Tensor, fu: Optional[Tensor], fv: Optional[Tensor], w: Tensor) -> Tensor:
        """L_F x = delta^T W delta x via two gathers and two index_adds (linear in E)."""
        xu, xv = x4[:, src], x4[:, dst]
        delta = (xu - xv if fu is None else fu @ xu - fv @ xv) * w[..., None, None]
        gu = delta if fu is None else fu.transpose(-1, -2) @ delta
        gv = delta if fv is None else fv.transpose(-1, -2) @ delta
        return torch.zeros_like(x4).index_add_(1, src, gu).index_add_(1, dst, -gv)

    @staticmethod
    def _energy(x4: Tensor, src: Tensor, dst: Tensor, fu: Optional[Tensor], fv: Optional[Tensor], w: Tensor) -> float:
        """Sheaf Dirichlet energy 0.5*sum_e w_e |F_u x_u - F_v x_v|^2."""
        xu, xv = x4[:, src], x4[:, dst]
        delta = xu - xv if fu is None else fu @ xu - fv @ xv
        return float(0.5 * (w[..., None, None] * delta.pow(2)).sum())

    def _native_eligible(self, h: Tensor) -> bool:
        """Native Triton sheaf path: constant sheaf, CUDA, inference, calibration not failed."""
        return (self.use_native and not self.force_fallback and _NATIVE_SHEAF and self.map_net is None
                and h.device.type == "cuda" and not torch.is_grad_enabled() and _NATIVE_VERIFIED.get(str(h.device), True))

    def _native_sheaves(self, src: Tensor, dst: Tensor, w: Tensor, n: int, device: torch.device) -> Optional[List[object]]:
        """Build native constant sheaves (one per weight batch)."""
        try:
            ws = [w] if w.dim() == 1 else list(w.unbind(0))
            return [_nt_constant_sheaf(edge_src=src, edge_dst=dst, num_nodes=n, stalk_dim=self.channels,
                                       edge_weight=wb, dtype=torch.float32, device=device) for wb in ws]
        except Exception:
            _NATIVE_VERIFIED[str(device)] = False
            return None

    def _native_laplacian(self, x4: Tensor, src: Tensor, dst: Tensor, w: Tensor, sheaves: List[object]) -> Optional[Tensor]:
        """Native sheaf Laplacian, cross-checked once per device against the exact PyTorch operator."""
        b, n = x4.shape[:2]
        key = str(x4.device)
        try:
            out = torch.stack([_nt_sheaf_apply(x4[i].reshape(n, self.channels).contiguous(), sheaves[i if len(sheaves) > 1 else 0],
                                               force_fallback=self.force_fallback).reshape(n, self.d, self.f) for i in range(b)]).to(x4.dtype)
        except Exception:
            _NATIVE_VERIFIED[key] = False
            return None
        if key not in _NATIVE_VERIFIED:
            ref = self._local_laplacian(x4, src, dst, None, None, w)
            _NATIVE_VERIFIED[key] = bool(torch.allclose(out, ref, rtol=1e-3, atol=1e-4 * (1.0 + float(ref.abs().max()))))
            return ref
        return out if _NATIVE_VERIFIED[key] else None

    def _diffuse(self, h: Tensor, src: Tensor, dst: Tensor, w: Tensor, energies: Optional[List[float]] = None) -> Tensor:
        """Explicit Euler sheaf heat flow x <- x - alpha L_F x for `steps` iterations."""
        b, n, _ = h.shape
        fu, fv = self.restriction_maps(h, src, dst) if self.map_net is not None else (None, None)
        step = self.step_size(w, src, dst, n).view(-1, 1, 1, 1)
        x4 = h.reshape(b, n, self.d, self.f)
        sheaves = self._native_sheaves(src, dst, w, n, h.device) if self._native_eligible(h) else None
        for _ in range(self.steps):
            if energies is not None:
                energies.append(self._energy(x4, src, dst, fu, fv, w))
            lx = self._native_laplacian(x4, src, dst, w, sheaves) if sheaves is not None else None
            if lx is None:
                lx = self._local_laplacian(x4, src, dst, fu, fv, w)
            x4 = x4 - step * lx
        if energies is not None:
            energies.append(self._energy(x4, src, dst, fu, fv, w))
        return x4

    @staticmethod
    def _weights(h: Tensor, src: Tensor, edge_weight: Optional[Tensor]) -> Tensor:
        """Non-negative edge weights [E] or [B,E]."""
        return h.new_ones(src.numel()) if edge_weight is None else edge_weight.to(h.device).float().clamp_min(0.0)

    def forward(self, x: Tensor, edge_src: Tensor, edge_dst: Tensor, edge_weight: Optional[Tensor] = None) -> Tensor:
        """x[B,N,C] -> [B,N,C]: certified sheaf consensus followed by a zero-initialized residual FFN."""
        b, n, c = x.shape
        with fp32_region(x.device.type):
            h = x.float()
            src, dst = edge_src.to(x.device).long(), edge_dst.to(x.device).long()
            y = self._diffuse(h, src, dst, self._weights(h, src, edge_weight)).reshape(b, n, c)
            y = y + self.ffn(self.norm(y))
        return y.to(x.dtype)

    @torch.no_grad()
    def certify(self, x: Tensor, edge_src: Tensor, edge_dst: Tensor, edge_weight: Optional[Tensor] = None) -> DescentTrace:
        """Record Dirichlet energies along the diffusion and verify monotone decrease."""
        energies: List[float] = []
        with fp32_region(x.device.type):
            h = x.float()
            src, dst = edge_src.to(x.device).long(), edge_dst.to(x.device).long()
            self._diffuse(h, src, dst, self._weights(h, src, edge_weight), energies)
        return _trace(energies)


def _logcosh(u: Tensor) -> Tensor:
    """Numerically stable log(cosh(u))."""
    a = u.abs()
    return a + F.softplus(-2.0 * a) - math.log(2.0)


class _GradientField(nn.Module):
    """Potential V(z)=sum a*logcosh(zK+b)+0.5|zS|^2 with analytic gradient (symmetric Jacobian => exact symplectic kicks)."""

    def __init__(self, dim: int, width: int, rank: int):
        super().__init__()
        self.K = nn.Parameter(torch.randn(dim, width) / math.sqrt(dim))
        self.b = nn.Parameter(torch.zeros(width))
        self.a = nn.Parameter(torch.randn(width) * 0.01)
        self.S = nn.Parameter(torch.zeros(dim, rank))

    def potential(self, z: Tensor) -> Tensor:
        """Scalar potential per token."""
        return (self.a * _logcosh(z @ self.K + self.b)).sum(-1) + 0.5 * (z @ self.S).pow(2).sum(-1)

    def grad(self, z: Tensor) -> Tensor:
        """Analytic gradient dV/dz."""
        return (torch.tanh(z @ self.K + self.b) * self.a) @ self.K.t() + (z @ self.S) @ self.S.t()


class _LeapfrogLayer(nn.Module):
    """Stormer-Verlet step for H(q,p)=V(q)+0.5|p|^2+T(p): exactly symplectic, volume preserving and invertible."""

    def __init__(self, dim: int, width: int, step: float, rank: int):
        super().__init__()
        self.potential_v = _GradientField(dim, width, rank)
        self.kinetic_t = _GradientField(dim, width, rank)
        self.log_h = nn.Parameter(torch.tensor(math.log(step)))

    def forward(self, q: Tensor, p: Tensor) -> Tuple[Tensor, Tensor]:
        """Kick-drift-kick."""
        h = self.log_h.exp()
        p = p - 0.5 * h * self.potential_v.grad(q)
        q = q + h * (p + self.kinetic_t.grad(p))
        p = p - 0.5 * h * self.potential_v.grad(q)
        return q, p

    def inverse(self, q: Tensor, p: Tensor) -> Tuple[Tensor, Tensor]:
        """Exact algebraic inverse of forward."""
        h = self.log_h.exp()
        p = p + 0.5 * h * self.potential_v.grad(q)
        q = q - h * (p + self.kinetic_t.grad(p))
        p = p + 0.5 * h * self.potential_v.grad(q)
        return q, p

    def hamiltonian(self, q: Tensor, p: Tensor) -> Tensor:
        """Separable Hamiltonian H(q,p)."""
        return 0.5 * p.pow(2).sum(-1) + self.kinetic_t.potential(p) + self.potential_v.potential(q)


class _ReversibleSymplecticFn(torch.autograd.Function):
    """Zero-activation backprop: stores only the final phase state and reconstructs inputs by inverse leapfrog."""

    @staticmethod
    def forward(ctx, q: Tensor, p: Tensor, flow: "SymplecticHamiltonianFlow", *params: Tensor):
        with torch.no_grad():
            q_out, p_out = flow._flow(q, p)
        ctx.flow, ctx.params = flow, params
        ctx.save_for_backward(q_out, p_out)
        return q_out, p_out

    @staticmethod
    def backward(ctx, gq: Optional[Tensor], gp: Optional[Tensor]):
        q, p = ctx.saved_tensors
        index = {id(t): k for k, t in enumerate(ctx.params)}
        grads: List[Optional[Tensor]] = [None] * len(ctx.params)
        gq = torch.zeros_like(q) if gq is None else gq
        gp = torch.zeros_like(p) if gp is None else gp
        for layer in reversed(ctx.flow.layers):
            with torch.no_grad():
                q0, p0 = layer.inverse(q, p)
            lp = [t for t in layer.parameters() if id(t) in index]
            with torch.enable_grad():
                qi, pi = q0.detach().requires_grad_(True), p0.detach().requires_grad_(True)
                qo, po = layer(qi, pi)
                gs = torch.autograd.grad((qo, po), (qi, pi, *lp), (gq, gp), allow_unused=True)
            gq = gs[0] if gs[0] is not None else torch.zeros_like(q0)
            gp = gs[1] if gs[1] is not None else torch.zeros_like(p0)
            for t, g in zip(lp, gs[2:]):
                if g is not None:
                    k = index[id(t)]
                    grads[k] = g if grads[k] is None else grads[k] + g
            q, p = q0, p0
        return (gq, gp, None, *grads)


class SymplecticHamiltonianFlow(nn.Module):
    """Thermodynamically reversible Hamiltonian blocks: symplectic leapfrog stack with O(1) activation memory."""

    def __init__(self, channels: int, depth: int = 4, width: Optional[int] = None, step: float = 0.1, *,
                 reversible: bool = True, rank: int = 8):
        super().__init__()
        if channels % 2 or depth < 1:
            raise ValueError("channels must be even and depth >= 1")
        self.half, self.reversible = channels // 2, reversible
        self.layers = nn.ModuleList([_LeapfrogLayer(self.half, width or 2 * channels, step, rank) for _ in range(depth)])

    def _flow(self, q: Tensor, p: Tensor) -> Tuple[Tensor, Tensor]:
        """Composite symplectic map."""
        for layer in self.layers:
            q, p = layer(q, p)
        return q, p

    def forward(self, x: Tensor) -> Tensor:
        """x[...,C]=(q|p) -> evolved phase state [...,C]."""
        with fp32_region(x.device.type):
            q, p = x.float().split(self.half, -1)
            params = tuple(t for t in self.parameters() if t.requires_grad)
            if self.reversible and torch.is_grad_enabled() and (x.requires_grad or params):
                q, p = _ReversibleSymplecticFn.apply(q, p, self, *params)
            else:
                q, p = self._flow(q, p)
            y = torch.cat([q, p], -1)
        return y.to(x.dtype)

    def inverse(self, y: Tensor) -> Tensor:
        """Exact inverse map (phase state -> initial state)."""
        with fp32_region(y.device.type):
            q, p = y.float().split(self.half, -1)
            for layer in reversed(self.layers):
                q, p = layer.inverse(q, p)
            out = torch.cat([q, p], -1)
        return out.to(y.dtype)

    @torch.no_grad()
    def energy_drift(self, x: Tensor) -> Tensor:
        """Per-layer max |H_l(out) - H_l(in)| (shadow-Hamiltonian conservation diagnostic)."""
        q, p = x.float().split(self.half, -1)
        drifts = []
        for layer in self.layers:
            h0 = layer.hamiltonian(q, p)
            q, p = layer(q, p)
            drifts.append((layer.hamiltonian(q, p) - h0).abs().max())
        return torch.stack(drifts)

    def certify(self, x: Tensor) -> Dict[str, float]:
        """Verify J^T Omega J = Omega, log|det J| = 0 and inverse reconstruction on one phase point."""
        n = self.half
        z = x.detach().float().reshape(-1, 2 * n)[0]

        def fn(v: Tensor) -> Tensor:
            q, p = self._flow(v[:n].unsqueeze(0), v[n:].unsqueeze(0))
            return torch.cat([q, p], -1)[0]

        with torch.enable_grad():
            jac = torch.autograd.functional.jacobian(fn, z)
        with torch.no_grad():
            eye, zero = torch.eye(n, device=z.device), torch.zeros(n, n, device=z.device)
            omega = torch.cat([torch.cat([zero, eye], 1), torch.cat([-eye, zero], 1)], 0)
            sym = (jac.t() @ omega @ jac - omega).abs().max()
            logdet = torch.linalg.slogdet(jac.double())[1]
            rec = (self.inverse(fn(z).unsqueeze(0))[0] - z).abs().max()
            drift = self.energy_drift(z.unsqueeze(0)).max()
        return {"symplectic_error": float(sym), "log_det_jacobian": float(logdet),
                "inverse_error": float(rec), "max_energy_drift": float(drift)}


class MERATensorNetwork(nn.Module):
    """Scale-invariant MERA: orthogonal disentanglers + isometric 2->1 coarse-graining, O(log N) depth, O(N) work."""

    def __init__(self, channels: int, *, min_tokens: int = 8, unique_levels: int = 2, max_levels: int = 40):
        super().__init__()
        c, lv = channels, max(1, unique_levels)
        self.channels, self.min_tokens, self.max_levels, self.levels = c, max(2, min_tokens), max_levels, lv
        self.u_gen = nn.Parameter(torch.randn(lv, 2 * c, 2 * c) * 0.01)
        self.w_gen = nn.Parameter(torch.randn(lv, 2 * c, 2 * c) * 0.01)
        eye = torch.eye(c)
        self.register_buffer("w0", torch.cat([eye, eye], 1) / math.sqrt(2.0), persistent=False)
        self.gate = nn.Parameter(torch.full((lv,), 0.5))
        self.top = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, c), nn.SiLU(), nn.Linear(c, c))
        self.norm = nn.LayerNorm(c)
        self.out = nn.Linear(c, c)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def tensors(self) -> Tuple[Tensor, Tensor]:
        """Disentanglers U [L,2C,2C] (orthogonal) and isometries W [L,C,2C] (W W^T = I)."""
        u = torch.linalg.matrix_exp(self.u_gen - self.u_gen.transpose(-1, -2))
        w = self.w0 @ torch.linalg.matrix_exp(self.w_gen - self.w_gen.transpose(-1, -2))
        return u, w

    def depth(self, n: int) -> int:
        """Number of renormalization levels for n tokens."""
        lv = 0
        while n > self.min_tokens and lv < self.max_levels:
            n, lv = (n + 1) // 2, lv + 1
        return lv

    @staticmethod
    def _disentangle(h: Tensor, u: Tensor) -> Tensor:
        """Apply a 2-site unitary across block boundaries (pairs offset by one)."""
        b, n, c = h.shape
        if n < 4:
            return h
        mid = (h[:, 1:n - 1].reshape(b, (n - 2) // 2, 2 * c) @ u.t()).reshape(b, n - 2, c)
        return torch.cat([h[:, :1], mid, h[:, n - 1:]], 1)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """x[B,N,C] (Morton-ordered) -> (multi-scale features [B,N,C], global renormalized state [B,C])."""
        b, _, c = x.shape
        with fp32_region(x.device.type):
            us, ws = self.tensors()
            h, stack, lv = x.float(), [], 0
            while h.shape[1] > self.min_tokens and lv < self.max_levels:
                k = min(lv, self.levels - 1)
                n = h.shape[1]
                if n % 2:
                    h = F.pad(h, (0, 0, 0, 1))
                h = self._disentangle(h, us[k])
                stack.append((h, n, k))
                h = h.reshape(b, -1, 2 * c) @ ws[k].t()
                lv += 1
            h = h + self.top(h)
            glob = h.mean(1)
            for skip, n, k in reversed(stack):
                up = (h @ ws[k]).reshape(b, -1, c)
                h = self._disentangle(skip + torch.tanh(self.gate[k]) * up, us[k].t())[:, :n]
            y = x.float() + self.out(self.norm(h))
        return y.to(x.dtype), glob.to(x.dtype)

    @torch.no_grad()
    def isometry_error(self) -> float:
        """max(|U U^T - I|, |W W^T - I|) over all unique renormalization tensors."""
        u, w = self.tensors()
        c = self.channels
        eu = (u @ u.transpose(-1, -2) - torch.eye(2 * c, device=u.device)).abs().max()
        ew = (w @ w.transpose(-1, -2) - torch.eye(c, device=w.device)).abs().max()
        return float(torch.maximum(eu, ew))


class ContinuousHopfieldField(nn.Module):
    """Modern continuous Hopfield memory: CCCP single-step retrieval into learned energy-minima attractors."""

    def __init__(self, channels: int, memory_slots: int = 256, pattern_dim: Optional[int] = None, *, steps: int = 1,
                 beta: float = 1.0, chunk: int = 65536):
        super().__init__()
        d = pattern_dim or channels
        self.steps, self.chunk = max(1, steps), chunk
        self.patterns = nn.Parameter(torch.randn(memory_slots, d) / math.sqrt(d))
        self.norm = nn.LayerNorm(channels)
        self.q_proj = nn.Linear(channels, d)
        self.out = nn.Linear(d, channels)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.log_beta = nn.Parameter(torch.tensor(math.log(beta)))

    def beta(self) -> Tensor:
        """Inverse temperature (positive)."""
        return self.log_beta.exp()

    def memory(self, batch: int, extra: Optional[Tensor] = None) -> Tensor:
        """Stored patterns [B,M,D], optionally extended with external patterns."""
        p = self.patterns.float().unsqueeze(0).expand(batch, -1, -1)
        return p if extra is None else torch.cat([p, extra.float()], 1)

    def energy(self, xi: Tensor, patterns: Tensor) -> Tensor:
        """E(xi) = -lse(beta X xi)/beta + 0.5|xi|^2 + log(M)/beta + 0.5 max|x_i|^2  [B,n]."""
        b = self.beta()
        lse = torch.logsumexp(b * xi @ patterns.transpose(-1, -2), -1)
        return (-lse / b + 0.5 * xi.pow(2).sum(-1) + math.log(patterns.shape[-2]) / b
                + 0.5 * patterns.pow(2).sum(-1).amax(-1, keepdim=True))

    def retrieve(self, xi: Tensor, patterns: Tensor) -> Tensor:
        """CCCP update xi <- X^T softmax(beta X xi) (guaranteed energy descent)."""
        return torch.softmax(self.beta() * xi @ patterns.transpose(-1, -2), -1) @ patterns

    def forward(self, x: Tensor, memory: Optional[Tensor] = None) -> Tensor:
        """x[B,N,C] -> denoised x + out(xi* - xi0) [B,N,C], chunked under the VRAM guard."""
        b, n, _ = x.shape
        with fp32_region(x.device.type):
            h = x.float()
            pat = self.memory(b, memory)
            chunk = max(1, vram_chunk(self.chunk, x.device))
            outs = []
            for s in range(0, n, chunk):
                xi0 = self.q_proj(self.norm(h[:, s:s + chunk]))
                xi = xi0
                for _ in range(self.steps):
                    xi = self.retrieve(xi, pat)
                outs.append(self.out(xi - xi0))
            y = h + torch.cat(outs, 1)
        return y.to(x.dtype)

    @torch.no_grad()
    def certify(self, x: Tensor, memory: Optional[Tensor] = None) -> DescentTrace:
        """Mean Hopfield energy along retrieval steps with monotone-descent check."""
        with fp32_region(x.device.type):
            h = x.float()
            pat = self.memory(h.shape[0], memory)
            xi = self.q_proj(self.norm(h))
            energies = [float(self.energy(xi, pat).mean())]
            for _ in range(self.steps):
                xi = self.retrieve(xi, pat)
                energies.append(float(self.energy(xi, pat).mean()))
        return _trace(energies)


def __getattr__(name: str):
    """PEP 562 lazy re-export of the morphogenesis/guard/engine half from topological_morphogenesis (no import cycle)."""
    if name in _MORPHOGENESIS_EXPORTS:
        return getattr(importlib.import_module("noosura.architecture.topological_morphogenesis"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")