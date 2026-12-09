"""Riemannian SE(3) + TQFT + gauge-equivariant steerable backbone with cross-field pure-quad retopology."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "BackboneConfig", "BackboneOutput", "RiemannianGaugeBackbone", "build_backbone",
    "ManifoldGeometry", "build_manifold_geometry", "CobordismGuard", "TopologyInvariants",
    "topology_invariants", "TQFTPartitionEmbedding", "SteerableConv", "GaugeActivation", "GaugeBlock",
    "QuadConfig", "CrossField", "QuadCertificate", "QuadRetopology", "FrameFieldQuadOptimizer",
    "quad_retopology", "verify_quads", "unique_edges", "directed_edges", "tangent_frames",
    "vertex_normals", "face_geometry", "negotiate_dtype", "autocast_context", "fp32_region",
    "vram_chunk", "release_vram",
]

_EPS = 1e-12
_TWO_PI = 2.0 * math.pi
_VRAM_GUARD_BYTES = 8 * 1024 ** 3
_NUM_CURV = 4


# --------------------------------------------------------------------------------------
# Hardware resilience
# --------------------------------------------------------------------------------------
def negotiate_dtype(device: torch.device) -> torch.dtype:
    """bfloat16 on Ampere/Hopper+, float16 on Turing/Volta, float32 on CPU/MPS."""
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def autocast_context(device: torch.device):
    """Autocast context negotiated for the device (no-op on CPU/MPS)."""
    dtype = negotiate_dtype(device)
    if device.type == "cuda" and dtype != torch.float32:
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


def fp32_region(device: torch.device):
    """Context that disables autocast for numerically sensitive geometry."""
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device.type, enabled=False)
    return nullcontext()


def vram_chunk(default: int, device: torch.device) -> int:
    """Scale a chunk size down when free VRAM is below 8 GiB."""
    if device.type != "cuda":
        return default
    free, _ = torch.cuda.mem_get_info(device)
    if free >= _VRAM_GUARD_BYTES:
        return default
    return max(1024, int(default * free / _VRAM_GUARD_BYTES))


def release_vram(device: Optional[torch.device] = None) -> None:
    """Free cached CUDA allocations after a job."""
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Mesh primitives (batched over positions [B,V,3], shared triangle topology [F,3])
# --------------------------------------------------------------------------------------
def unique_edges(faces: Tensor, num_vertices: int) -> Tuple[Tensor, Tensor, Tensor]:
    """Undirected edges [U,2] (lo<hi), half-edge->edge inverse [F*k], incidence counts [U]."""
    he = torch.stack([faces, torch.roll(faces, -1, dims=1)], dim=-1).reshape(-1, 2)
    lo, hi = torch.minimum(he[:, 0], he[:, 1]), torch.maximum(he[:, 0], he[:, 1])
    ukey, inv, counts = torch.unique(lo * num_vertices + hi, return_inverse=True, return_counts=True)
    return torch.stack([ukey // num_vertices, ukey % num_vertices], dim=-1), inv, counts


def directed_edges(faces: Tensor, num_vertices: int) -> Tuple[Tensor, Tensor]:
    """Both orientations of every undirected edge as (src, dst)."""
    edges, _, _ = unique_edges(faces, num_vertices)
    return torch.cat([edges[:, 0], edges[:, 1]]), torch.cat([edges[:, 1], edges[:, 0]])


def boundary_vertex_mask(faces: Tensor, num_vertices: int) -> Tensor:
    """Boolean [V] mask of vertices on a boundary edge."""
    edges, _, counts = unique_edges(faces, num_vertices)
    mask = torch.zeros(num_vertices, dtype=torch.bool, device=faces.device)
    mask[edges[counts == 1].reshape(-1)] = True
    return mask


def face_geometry(pos: Tensor, faces: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Returns (2*area normals cross [B,F,3], area [B,F], unit normals [B,F,3])."""
    a, b, c = pos[:, faces[:, 0]], pos[:, faces[:, 1]], pos[:, faces[:, 2]]
    cr = torch.linalg.cross(b - a, c - a, dim=-1)
    area2 = cr.norm(dim=-1)
    return cr, 0.5 * area2, cr / area2.clamp_min(_EPS).unsqueeze(-1)


def vertex_normals(pos: Tensor, faces: Tensor) -> Tensor:
    """Area-weighted unit vertex normals [B,V,3] with a +z fallback for isolated vertices."""
    cr, _, _ = face_geometry(pos, faces)
    acc = torch.zeros_like(pos)
    for k in range(3):
        acc.index_add_(1, faces[:, k], cr)
    norm = acc.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(acc)
    fallback[..., 2] = 1.0
    return torch.where(norm > 1e-12, acc / norm.clamp_min(1e-12), fallback)


def corner_angles(pos: Tensor, faces: Tensor) -> Tuple[Tensor, Tensor]:
    """Interior angles and cotangents at each face corner, both [B,F,3]."""
    pts = [pos[:, faces[:, k]] for k in range(3)]
    angs, cots = [], []
    for k in range(3):
        u, w = pts[(k + 1) % 3] - pts[k], pts[(k + 2) % 3] - pts[k]
        dot = (u * w).sum(-1)
        cr = torch.linalg.cross(u, w, dim=-1).norm(dim=-1).clamp_min(_EPS)
        angs.append(torch.atan2(cr, dot))
        cots.append(dot / cr)
    return torch.stack(angs, -1), torch.stack(cots, -1)


def vertex_angle_sums(pos: Tensor, faces: Tensor) -> Tensor:
    """Sum of incident corner angles per vertex [B,V]."""
    ang, _ = corner_angles(pos, faces)
    out = pos.new_zeros(pos.shape[0], pos.shape[1])
    for k in range(3):
        out.index_add_(1, faces[:, k], ang[..., k])
    return out


def curvature_fields(pos: Tensor, faces: Tensor, normals: Tensor, boundary: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Angle-defect Gaussian curvature, cotangent mean curvature and barycentric area, each [B,V]."""
    _, area, _ = face_geometry(pos, faces)
    ang, cot = corner_angles(pos, faces)
    va, asum, lap = pos.new_zeros(pos.shape[:2]), pos.new_zeros(pos.shape[:2]), torch.zeros_like(pos)
    for k in range(3):
        p, q = faces[:, (k + 1) % 3], faces[:, (k + 2) % 3]
        va.index_add_(1, faces[:, k], area / 3.0)
        asum.index_add_(1, faces[:, k], ang[..., k])
        w = cot[..., k].unsqueeze(-1) * (pos[:, q] - pos[:, p])
        lap.index_add_(1, p, w)
        lap.index_add_(1, q, -w)
    va = va.clamp_min(_EPS)
    total = _TWO_PI - math.pi * boundary.to(pos.dtype)
    gauss = (total - asum) / va
    mean = -(lap * normals).sum(-1) / (4.0 * va)
    return gauss, mean, va


def tangent_frames(n: Tensor) -> Tensor:
    """Duff branchless orthonormal frames [...,3,3] with rows (e1, e2, n) and e1 x e2 = n."""
    nx, ny, nz = n.unbind(-1)
    sg = torch.copysign(torch.ones_like(nz), nz)
    a = -1.0 / (sg + nz)
    b = nx * ny * a
    e1 = torch.stack([1.0 + sg * nx * nx * a, sg * b, -sg * nx], -1)
    e2 = torch.stack([b, sg + ny * ny * a, -ny], -1)
    return torch.stack([e1, e2, n], -2)


@dataclass
class ManifoldGeometry:
    """Per-mesh Riemannian data: frames, curvatures and per-edge polar/transport coordinates."""

    positions: Tensor
    faces: Tensor
    edge_src: Tensor
    edge_dst: Tensor
    frames: Tensor
    normals: Tensor
    gauss: Tensor
    mean: Tensor
    area: Tensor
    scale: Tensor
    theta: Tensor
    length: Tensor
    transport: Tensor
    edge_curv: Tensor
    inv_deg: Tensor

    def kernel_basis(self, bins: int) -> Tensor:
        """Radial x (1, Gaussian, mean, edge-normal curvature) steerable kernel basis [B,E,bins*4]."""
        dst = self.edge_dst
        ell = self.scale[:, dst].clamp_min(_EPS)
        rr = self.length / ell
        mu = torch.linspace(0.0, 2.0, bins, device=rr.device, dtype=rr.dtype)
        sig = 2.0 / max(bins - 1, 1)
        phi = torch.exp(-(((rr.unsqueeze(-1) - mu) / sig) ** 2))
        psi = torch.stack([
            torch.ones_like(rr), torch.tanh(self.gauss[:, dst] * ell ** 2),
            torch.tanh(self.mean[:, dst] * ell), torch.tanh(self.edge_curv * ell)], -1)
        basis = (phi.unsqueeze(-1) * psi.unsqueeze(-2)).reshape(rr.shape[0], rr.shape[1], bins * _NUM_CURV)
        return basis * self.inv_deg[dst].view(1, -1, 1)

    def node_invariants(self) -> Tensor:
        """Scale-free per-vertex invariants [B,V,3]: tanh(K l^2), tanh(H l), log area ratio."""
        ell = self.scale
        rel = torch.log(self.area / self.area.mean(dim=-1, keepdim=True).clamp_min(_EPS)).clamp(-5.0, 5.0)
        return torch.stack([torch.tanh(self.gauss * ell ** 2), torch.tanh(self.mean * ell), rel], -1)


@torch.no_grad()
def build_manifold_geometry(positions: Tensor, faces: Tensor) -> ManifoldGeometry:
    """Build frames, curvatures, edge polar angles and parallel-transport angles (detached)."""
    pos = positions if positions.dim() == 3 else positions.unsqueeze(0)
    pos = pos.detach()
    if pos.dtype not in (torch.float32, torch.float64):
        pos = pos.float()
    nv = pos.shape[1]
    normals = vertex_normals(pos, faces)
    frames = tangent_frames(normals)
    boundary = boundary_vertex_mask(faces, nv)
    gauss, mean, area = curvature_fields(pos, faces, normals, boundary)
    src, dst = directed_edges(faces, nv)
    d = pos[:, src] - pos[:, dst]
    length = d.norm(dim=-1).clamp_min(_EPS)
    fr_i, fr_j = frames[:, dst], frames[:, src]
    theta = torch.atan2((d * fr_i[:, :, 1]).sum(-1), (d * fr_i[:, :, 0]).sum(-1))
    n_i, n_j = normals[:, dst], normals[:, src]
    edge_curv = -2.0 * (d * n_i).sum(-1) / length ** 2
    cosv = (n_j * n_i).sum(-1, keepdim=True)
    axis = torch.linalg.cross(n_j, n_i, dim=-1)
    e1j = fr_j[:, :, 0]
    rot = e1j * cosv + torch.linalg.cross(axis, e1j, dim=-1) + axis * (axis * e1j).sum(-1, keepdim=True) / (1.0 + cosv).clamp_min(1e-6)
    transport = torch.atan2((rot * fr_i[:, :, 1]).sum(-1), (rot * fr_i[:, :, 0]).sum(-1))
    deg = torch.bincount(dst, minlength=nv).clamp_min(1).to(pos.dtype)
    scale = pos.new_zeros(pos.shape[:2]).index_add_(1, dst, length) / deg
    return ManifoldGeometry(pos, faces, src, dst, frames, normals, gauss, mean, area, scale, theta, length, transport, edge_curv, 1.0 / deg)


# --------------------------------------------------------------------------------------
# TQFT: topology invariants, partition-function embedding, cobordism guard
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TopologyInvariants:
    """Euler characteristic, connected components, boundary loops and effective genus."""

    euler: int
    components: int
    boundary_loops: int
    genus: float

    def as_tensor(self, device: Optional[torch.device] = None) -> Tensor:
        """Invariants as a float32 [4] tensor."""
        return torch.tensor([self.euler, self.components, self.boundary_loops, self.genus], dtype=torch.float32, device=device)


def component_labels(num_nodes: int, src: Tensor, dst: Tensor, max_iter: int = 100000) -> Tensor:
    """Connected-component labels by min-label propagation with pointer jumping."""
    lab = torch.arange(num_nodes, device=src.device)
    for _ in range(max_iter):
        new = lab.clone()
        new.scatter_reduce_(0, dst, lab[src], "amin", include_self=True)
        new.scatter_reduce_(0, src, lab[dst], "amin", include_self=True)
        new = new[new]
        if torch.equal(new, lab):
            break
        lab = new
    return lab


def topology_invariants(faces: Tensor, num_vertices: int) -> TopologyInvariants:
    """Compute (chi, components, boundary loops, genus) of a triangle mesh."""
    used = torch.zeros(num_vertices, dtype=torch.bool, device=faces.device)
    used[faces.reshape(-1)] = True
    edges, _, counts = unique_edges(faces, num_vertices)
    chi = int(used.sum().item()) - int(edges.shape[0]) + int(faces.shape[0])
    labels = component_labels(num_vertices, edges[:, 0], edges[:, 1])
    comps = int(torch.unique(labels[used]).numel())
    bedges = edges[counts == 1]
    loops = 0
    if bedges.numel() > 0:
        blab = component_labels(num_vertices, bedges[:, 0], bedges[:, 1])
        loops = int(torch.unique(blab[torch.unique(bedges.reshape(-1))]).numel())
    return TopologyInvariants(chi, comps, loops, (2.0 * comps - chi - loops) / 2.0)


class TQFTPartitionEmbedding(nn.Module):
    """2D semisimple TQFT state Z_i = lambda_i^(g-1) mu_i^b in the idempotent basis, as tanh(log Z)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.log_lambda = nn.Parameter(torch.randn(dim) * 0.3)
        self.log_mu = nn.Parameter(torch.randn(dim) * 0.3)

    def forward(self, inv: TopologyInvariants) -> Tensor:
        """Embedding [dim] depending only on the cobordism invariants (chi, b)."""
        chi, b = float(inv.euler), float(inv.boundary_loops)
        return torch.tanh(-0.5 * (chi + b) * self.log_lambda + b * self.log_mu)


class CobordismGuard:
    """Orientation/area guard that bisects a vertex step so no face flips or collapses."""

    def __init__(self, margin: float = 0.05, min_area_ratio: float = 0.02, iters: int = 14) -> None:
        self.margin, self.min_area_ratio, self.iters = margin, min_area_ratio, iters

    def _valid(self, n0: Tensor, a0: Tensor, pos1: Tensor, faces: Tensor) -> Tensor:
        _, a1, n1 = face_geometry(pos1, faces)
        ok = (((n0 * n1).sum(-1) > self.margin) & (a1 > self.min_area_ratio * a0)) | (a0 <= _EPS)
        return ok.all(dim=1)

    @torch.no_grad()
    def safe_step(self, positions: Tensor, displacement: Tensor, faces: Tensor) -> Tensor:
        """Largest step fraction t[B] in [0,1] with every face orientation preserved."""
        pos = positions if positions.dim() == 3 else positions.unsqueeze(0)
        disp = displacement if displacement.dim() == 3 else displacement.unsqueeze(0)
        _, a0, n0 = face_geometry(pos, faces)
        full = self._valid(n0, a0, pos + disp, faces)
        lo, hi = pos.new_zeros(pos.shape[0]), pos.new_ones(pos.shape[0])
        for _ in range(self.iters):
            mid = 0.5 * (lo + hi)
            ok = self._valid(n0, a0, pos + mid.view(-1, 1, 1) * disp, faces)
            lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
        return torch.where(full, torch.ones_like(lo), lo)

    def enforce(self, positions: Tensor, displacement: Tensor, faces: Tensor) -> Tuple[Tensor, Tensor]:
        """Apply the guarded step; returns (new positions, step fraction t[B]) with the input rank."""
        batched = positions.dim() == 3
        pos = positions if batched else positions.unsqueeze(0)
        disp = displacement if batched else displacement.unsqueeze(0)
        t = self.safe_step(pos, disp.detach(), faces)
        new = pos + t.view(-1, 1, 1) * disp
        return (new, t) if batched else (new[0], t)


# --------------------------------------------------------------------------------------
# Gauge-equivariant steerable layers (feature of frequency k: [B,N,C,2] = (re, im))
# --------------------------------------------------------------------------------------
def _aggregate(f: Tensor, geom: ManifoldGeometry, basis: Tensor, phase: Tensor, conj: bool, chunk: int) -> Tensor:
    """Sum_j basis_q(ij) e^{i phase_ij} f_j into [B,N,NB,C,2], chunked over edges."""
    b, n, c, _ = f.shape
    out = f.new_zeros(b, n, basis.shape[-1], c, 2)
    src, dst = geom.edge_src, geom.edge_dst
    for s in range(0, src.shape[0], chunk):
        sl = slice(s, s + chunk)
        fj = f[:, src[sl]]
        cs, sn = torch.cos(phase[:, sl]).unsqueeze(-1), torch.sin(phase[:, sl]).unsqueeze(-1)
        re, im = fj[..., 0], (-fj[..., 1] if conj else fj[..., 1])
        msg = torch.stack([cs * re - sn * im, cs * im + sn * re], -1)
        out.index_add_(1, dst[sl], basis[:, sl, :, None, None] * msg[:, :, None])
    return out


def _mix(a: Tensor, w: Tensor) -> Tensor:
    """Complex channel mixing of [B,N,NB,C,2] with [NB,C,O,2] into [B,N,O,2]."""
    b, n = a.shape[:2]
    o = w.shape[2]
    ar, ai = a[..., 0].reshape(b, n, -1), a[..., 1].reshape(b, n, -1)
    wr, wi = w[..., 0].reshape(-1, o), w[..., 1].reshape(-1, o)
    return torch.stack([ar @ wr - ai @ wi, ar @ wi + ai @ wr], -1)


def _cmul(f: Tensor, w: Tensor) -> Tensor:
    """Complex linear map of [B,N,C,2] with [C,O,2] into [B,N,O,2]."""
    fr, fi, wr, wi = f[..., 0], f[..., 1], w[..., 0], w[..., 1]
    return torch.stack([fr @ wr - fi @ wi, fr @ wi + fi @ wr], -1)


class SteerableConv(nn.Module):
    """SO(2)-gauge-equivariant steerable convolution on curved meshes with curvature-conditioned kernels."""

    def __init__(self, in_ch: Sequence[int], out_ch: Sequence[int], num_basis: int, edge_chunk: int = 1 << 17) -> None:
        super().__init__()
        self.in_ch, self.out_ch, self.num_basis, self.edge_chunk = tuple(in_ch), tuple(out_ch), num_basis, edge_chunk
        self.lin, self.cj, self.slf = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        for ko, co in enumerate(self.out_ch):
            for ki, ci in enumerate(self.in_ch):
                if ci == 0 or co == 0:
                    continue
                std = 1.0 / math.sqrt(ci * num_basis * (2 if ki > 0 else 1))
                key = f"{ko}_{ki}"
                self.lin[key] = nn.Parameter(torch.randn(num_basis, ci, co, 2) * std)
                if ki > 0:
                    self.cj[key] = nn.Parameter(torch.randn(num_basis, ci, co, 2) * std)
                if ki == ko:
                    self.slf[key] = nn.Parameter(torch.randn(ci, co, 2) * std)
        self.bias = nn.Parameter(torch.zeros(self.out_ch[0]))

    def forward(self, feats: List[Tensor], geom: ManifoldGeometry, basis: Tensor) -> List[Tensor]:
        """Equivariant message passing: lin term e^{i(ko-ki)theta}, conj term e^{i(ko+ki)theta}."""
        b, n = feats[0].shape[:2]
        chunk = vram_chunk(self.edge_chunk, feats[0].device)
        outs = [feats[0].new_zeros(b, n, c, 2) for c in self.out_ch]
        for ki in range(len(self.in_ch)):
            for ko in range(len(self.out_ch)):
                key = f"{ko}_{ki}"
                if key not in self.lin:
                    continue
                ang = (ko - ki) * geom.theta + ki * geom.transport
                outs[ko] = outs[ko] + _mix(_aggregate(feats[ki], geom, basis, ang, False, chunk), self.lin[key])
                if key in self.cj:
                    ang = (ko + ki) * geom.theta - ki * geom.transport
                    outs[ko] = outs[ko] + _mix(_aggregate(feats[ki], geom, basis, ang, True, chunk), self.cj[key])
                if key in self.slf:
                    outs[ko] = outs[ko] + _cmul(feats[ki], self.slf[key])
        re0 = outs[0][..., 0] + self.bias
        outs[0] = torch.stack([re0, torch.zeros_like(re0)], -1)
        return outs


class GaugeActivation(nn.Module):
    """Gauge-invariant gated nonlinearity with scalar LayerNorm and RMS-normalised vector channels."""

    def __init__(self, ch: Sequence[int]) -> None:
        super().__init__()
        self.ch = tuple(ch)
        total = sum(self.ch)
        self.norm0 = nn.LayerNorm(self.ch[0])
        self.mlp = nn.Sequential(nn.Linear(total, 2 * total), nn.SiLU(), nn.Linear(2 * total, total))

    def forward(self, feats: List[Tensor], device: torch.device) -> List[Tensor]:
        """Scalars: SiLU(MLP(invariants)); vectors: sigmoid-gated by invariant MLP outputs."""
        s0 = self.norm0(feats[0][..., 0])
        vec = []
        for f in feats[1:]:
            rms = torch.sqrt((f ** 2).sum(-1).mean(-1, keepdim=True) + 1e-8)
            vec.append(f / rms.unsqueeze(-1))
        inv = torch.cat([s0] + [torch.sqrt((f ** 2).sum(-1) + 1e-8) for f in vec], -1)
        with autocast_context(device):
            h = self.mlp(inv)
        h = h.float()
        c0 = self.ch[0]
        new0 = F.silu(h[..., :c0])
        outs = [torch.stack([new0, torch.zeros_like(new0)], -1)]
        off = c0
        for f, c in zip(vec, self.ch[1:]):
            outs.append(f * torch.sigmoid(h[..., off:off + c]).unsqueeze(-1))
            off += c
        return outs


class GaugeBlock(nn.Module):
    """Residual steerable conv + gauge activation with TQFT FiLM conditioning on scalar channels."""

    def __init__(self, ch: Sequence[int], num_basis: int, topo_dim: int, edge_chunk: int) -> None:
        super().__init__()
        self.conv = SteerableConv(ch, ch, num_basis, edge_chunk)
        self.act = GaugeActivation(ch)
        self.film = nn.Linear(topo_dim, 2 * ch[0])
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, feats: List[Tensor], geom: ManifoldGeometry, basis: Tensor, topo: Tensor, device: torch.device) -> List[Tensor]:
        """One equivariant layer; topo is [B,T]."""
        with fp32_region(device):
            out = self.conv(feats, geom, basis)
            out = self.act(out, device)
            gamma, beta = self.film(topo).chunk(2, dim=-1)
            s = out[0][..., 0] * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            out[0] = torch.stack([s, torch.zeros_like(s)], -1)
        return [o + f for o, f in zip(out, feats)]


# --------------------------------------------------------------------------------------
# Unified backbone
# --------------------------------------------------------------------------------------
@dataclass
class BackboneConfig:
    """Hyper-parameters of RiemannianGaugeBackbone (channels = multiplicities of frequencies 0,1,2)."""

    in_channels: int = 8
    out_channels: int = 32
    channels: Tuple[int, int, int] = (32, 16, 8)
    layers: int = 3
    radial_bins: int = 4
    topo_dim: int = 8
    edge_chunk: int = 1 << 17
    displacement_scale: float = 0.1
    guard_margin: float = 0.05

    def __post_init__(self) -> None:
        if len(self.channels) != 3 or min(self.channels) <= 0:
            raise ValueError("channels must be three positive multiplicities for frequencies 0, 1, 2")
        if self.layers < 1 or self.radial_bins < 1 or self.topo_dim < 1:
            raise ValueError("layers, radial_bins and topo_dim must be >= 1")

    @classmethod
    def tiny_local(cls, **kw: Any) -> "BackboneConfig":
        """Small CPU configuration for tiny_local mode."""
        base = dict(in_channels=4, out_channels=8, channels=(8, 4, 4), layers=2, radial_bins=3, topo_dim=4, edge_chunk=1 << 12)
        base.update(kw)
        return cls(**base)


@dataclass
class BackboneOutput:
    """Invariant features, equivariant 3D vector field, guarded displacement and geometric diagnostics."""

    features: Tensor
    vector_field: Tensor
    displacement: Tensor
    positions: Tensor
    step_fraction: Tensor
    gauss_curvature: Tensor
    mean_curvature: Tensor
    topology: Tensor


class RiemannianGaugeBackbone(nn.Module):
    """SE(3)-invariant/equivariant gauge-steerable TQFT backbone operating on curved triangle meshes."""

    def __init__(self, config: Optional[BackboneConfig] = None, **overrides: Any) -> None:
        super().__init__()
        cfg = config or BackboneConfig()
        if overrides:
            cfg = replace(cfg, **overrides)
        self.config = cfg
        self.channels = tuple(cfg.channels)
        nb = cfg.radial_bins * _NUM_CURV
        total = sum(self.channels)
        self.lift = nn.Linear(cfg.in_channels + 3, self.channels[0])
        self.tqft = TQFTPartitionEmbedding(cfg.topo_dim)
        self.blocks = nn.ModuleList([GaugeBlock(self.channels, nb, cfg.topo_dim, cfg.edge_chunk) for _ in range(cfg.layers)])
        self.head = nn.Sequential(nn.Linear(total, total), nn.SiLU(), nn.Linear(total, cfg.out_channels))
        self.disp_gate = nn.Linear(total, self.channels[1])
        self.guard = CobordismGuard(margin=cfg.guard_margin)

    @staticmethod
    def _invariants(feats: List[Tensor]) -> Tensor:
        """Gauge-invariant descriptor: scalars plus norms of every steerable channel [B,N,sum(C)]."""
        return torch.cat([feats[0][..., 0]] + [torch.sqrt((f ** 2).sum(-1) + 1e-8) for f in feats[1:]], -1)

    def forward(self, features: Tensor, positions: Tensor, faces: Tensor, *, topology: Optional[TopologyInvariants] = None) -> BackboneOutput:
        """features [B,N,Cin] (SE(3)-invariant), positions [B,N,3], faces [F,3] -> BackboneOutput."""
        single = positions.dim() == 2
        pos = (positions.unsqueeze(0) if single else positions).float()
        feat_in = features.unsqueeze(0) if features.dim() == 2 else features
        if feat_in.shape[0] != pos.shape[0] or feat_in.shape[1] != pos.shape[1]:
            raise ValueError("features and positions must share batch and vertex dimensions")
        bsz, n, _ = pos.shape
        dev = pos.device
        geom = build_manifold_geometry(pos.detach(), faces)
        basis = geom.kernel_basis(self.config.radial_bins)
        topo = topology if isinstance(topology, TopologyInvariants) else topology_invariants(faces, n)
        temb = self.tqft(topo).unsqueeze(0).expand(bsz, -1)
        x = torch.cat([feat_in.float(), geom.node_invariants()], -1)
        with autocast_context(dev):
            s0 = self.lift(x)
        s0 = s0.float()
        feats = [torch.stack([s0, torch.zeros_like(s0)], -1)] + [s0.new_zeros(bsz, n, c, 2) for c in self.channels[1:]]
        for block in self.blocks:
            feats = block(feats, geom, basis, temb, dev)
        inv = self._invariants(feats)
        with autocast_context(dev):
            out, gate = self.head(inv), torch.tanh(self.disp_gate(inv))
        out, gate = out.float(), gate.float()
        v = feats[1]
        e1, e2 = geom.frames[:, :, 0].unsqueeze(2), geom.frames[:, :, 1].unsqueeze(2)
        vec = v[..., 0:1] * e1 + v[..., 1:2] * e2
        disp = (gate.unsqueeze(-1) * vec).sum(2) * (geom.scale.unsqueeze(-1) * self.config.displacement_scale)
        new_pos, t = self.guard.enforce(pos, disp, faces)
        result = BackboneOutput(out, vec, disp, new_pos, t, geom.gauss, geom.mean, temb)
        if single:
            result = BackboneOutput(out[0], vec[0], disp[0], new_pos[0], t[0], geom.gauss[0], geom.mean[0], temb[0])
        return result

    @torch.no_grad()
    def certify(self, features: Tensor, positions: Tensor, faces: Tensor, *, seed: int = 0) -> Dict[str, float]:
        """Numerically verify SE(3) invariance of features, equivariance of vectors and frame orthonormality."""
        gen = torch.Generator().manual_seed(seed)
        q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
        q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
        if torch.det(q) < 0:
            q[:, 0] = -q[:, 0]
        dev = positions.device
        q = q.to(device=dev, dtype=torch.float32)
        shift = torch.randn(3, generator=gen).to(dev)
        base = self(features, positions, faces)
        moved = self(features, positions.float() @ q.T + shift, faces)
        frames = build_manifold_geometry(positions.float(), faces).frames
        eye = torch.eye(3, device=dev, dtype=frames.dtype)
        f_err = (frames @ frames.transpose(-1, -2) - eye).abs().max()
        i_err = (base.features - moved.features).abs().max() / (base.features.abs().max() + 1e-6)
        v_err = (base.vector_field @ q.T - moved.vector_field).abs().max() / (base.vector_field.abs().max() + 1e-6)
        d_err = (base.displacement @ q.T - moved.displacement).abs().max() / (base.displacement.abs().max() + 1e-6)
        return {"invariance_error": float(i_err), "vector_equivariance_error": float(v_err),
                "displacement_equivariance_error": float(d_err), "frame_orthonormality_error": float(f_err),
                "step_fraction_min": float(base.step_fraction.min())}


def build_backbone(config: Optional[BackboneConfig] = None, **overrides: Any) -> RiemannianGaugeBackbone:
    """Construct a RiemannianGaugeBackbone from a config plus keyword overrides."""
    return RiemannianGaugeBackbone(config, **overrides)


# --------------------------------------------------------------------------------------
# Frame-field (4-RoSy cross-field) optimisation and pure-quad extraction
# --------------------------------------------------------------------------------------
@dataclass
class QuadConfig:
    """Cross-field optimisation, triangle-pair matching and relaxation settings."""

    iterations: int = 400
    relaxation: float = 0.7
    smooth_weight: float = 1.0
    curvature_weight: float = 0.6
    feature_weight: float = 4.0
    guide_weight: float = 0.3
    feature_angle_deg: float = 40.0
    min_merge_score: float = -0.25
    max_dihedral_deg: float = 30.0
    max_match_rounds: int = 64
    relax_iters: int = 2
    taubin_lambda: float = 0.5
    taubin_mu: float = -0.53
    tol: float = 1e-7
    seed: int = 0
    use_native: bool = True
    force_fallback: bool = False


@dataclass
class CrossField:
    """Optimised per-face 4-RoSy field with curvature diagnostics and singularity indices."""

    u: Tensor
    angles: Tensor
    frames: Tensor
    directions: Tensor
    curvature_angle: Tensor
    anisotropy: Tensor
    gauss: Tensor
    mean: Tensor
    singularity_index: Tensor
    index_residual: float
    energy_initial: float
    energy: float
    iterations: int
    converged: bool
    backend: str


@dataclass
class QuadCertificate:
    """Structural certificate of a pure-quad mesh."""

    finite: bool
    indices_valid: bool
    pure_quad: bool
    manifold: bool
    oriented: bool
    euler: int
    euler_preserved: bool
    boundary_edges: int
    min_area_ratio: float

    @property
    def ok(self) -> bool:
        """True when every structural invariant holds."""
        return self.finite and self.indices_valid and self.pure_quad and self.manifold and self.oriented and self.euler_preserved and self.min_area_ratio > 0.0


@dataclass
class QuadRetopology:
    """Pure-quad mesh extracted from the optimised cross field."""

    vertices: Tensor
    quads: Tensor
    matched_pairs: Tensor
    field: CrossField
    certificate: QuadCertificate
    backend: str


@dataclass
class _Dual:
    f0: Tensor
    i0: Tensor
    f1: Tensor
    i1: Tensor
    bf: Tensor
    bi: Tensor
    inv: Tensor
    uedges: Tensor


def _dual_adjacency(faces: Tensor, nv: int) -> _Dual:
    """Interior/boundary half-edge pairing of a triangle mesh."""
    uedges, inv, counts = unique_edges(faces, nv)
    order = torch.argsort(inv, stable=True)
    starts = torch.cumsum(counts, 0) - counts
    inter = torch.nonzero(counts == 2).squeeze(1)
    bnd = torch.nonzero(counts == 1).squeeze(1)
    h0, h1, hb = order[starts[inter]], order[starts[inter] + 1], order[starts[bnd]]
    return _Dual(h0 // 3, h0 % 3, h1 // 3, h1 % 3, hb // 3, hb % 3, inv, uedges)


def _face_frames(v: Tensor, f: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Face frames [F,3,3], areas [F], per-edge angles in the face frame [F,3], centroids [F,3]."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = torch.linalg.cross(b - a, c - a, dim=-1)
    area2 = cr.norm(dim=-1)
    n = cr / area2.clamp_min(_EPS).unsqueeze(-1)
    e1 = b - a
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp_min(_EPS)
    e2 = torch.linalg.cross(n, e1, dim=-1)
    edges = torch.stack([b - a, c - b, a - c], 1)
    alpha = torch.atan2((edges * e2.unsqueeze(1)).sum(-1), (edges * e1.unsqueeze(1)).sum(-1))
    return torch.stack([e1, e2, n], 1), 0.5 * area2, alpha, (a + b + c) / 3.0


def _face_curvature(v: Tensor, f: Tensor, vn: Tensor, fr: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Per-face shape operator fit: principal angle, anisotropy strength, Gaussian and mean curvature."""
    pts = [v[f[:, k]] for k in range(3)]
    nrm = [vn[f[:, k]] for k in range(3)]
    e1, e2 = fr[:, 0], fr[:, 1]
    zero = torch.zeros(f.shape[0], dtype=v.dtype, device=v.device)
    rows, rhs, lens = [], [], []
    for k in range(3):
        e, dn = pts[(k + 1) % 3] - pts[k], nrm[(k + 1) % 3] - nrm[k]
        ex, ey, dx, dy = (e * e1).sum(-1), (e * e2).sum(-1), (dn * e1).sum(-1), (dn * e2).sum(-1)
        rows += [torch.stack([ex, ey, zero], -1), torch.stack([zero, ex, ey], -1)]
        rhs += [dx, dy]
        lens.append(e.norm(dim=-1))
    mat, y = torch.stack(rows, 1), torch.stack(rhs, 1).unsqueeze(-1)
    mt = mat.transpose(1, 2)
    mtm = mt @ mat
    ridge = 1e-8 * mtm.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-30)
    mtm = mtm + ridge.view(-1, 1, 1) * torch.eye(3, dtype=v.dtype, device=v.device)
    sol = torch.nan_to_num(torch.linalg.solve(mtm, mt @ y).squeeze(-1))
    a, b, c = sol.unbind(-1)
    psi = 0.5 * torch.atan2(2.0 * b, a - c)
    disc = torch.sqrt(((a - c) * 0.5) ** 2 + b ** 2)
    d = 2.0 * disc * torch.stack(lens, -1).mean(-1)
    return psi, d / (d + 0.05), a * c - b * b, 0.5 * (a + c)


def _extract_guide(out: Any, nf: int, nv: int, faces: Tensor, dtype: torch.dtype, device: torch.device) -> Optional[Tensor]:
    """Interpret a native accelerator result as a per-face 3D direction guide [F,3]."""
    if isinstance(out, dict):
        cands = list(out.values())
    elif isinstance(out, (tuple, list)):
        cands = list(out)
    else:
        cands = [out]
    for cand in cands:
        if not hasattr(cand, "shape"):
            continue
        try:
            g = torch.as_tensor(cand, dtype=dtype, device=device)
        except (TypeError, ValueError, RuntimeError):
            continue
        if g.dim() != 2 or g.shape[1] != 3 or not bool(torch.isfinite(g).all()):
            continue
        if g.shape[0] == nf:
            return g
        if g.shape[0] == nv:
            return g[faces].mean(1)
    return None


def _region_quads(corners: Tensor, mids: Tensor, centers: Tensor) -> Tensor:
    """Split ccw regions (corners[R,n], edge midpoints[R,n] between corner k and k+1) into n quads each."""
    prev = torch.roll(mids, 1, dims=1)
    quad = torch.stack([prev, corners, mids, centers.unsqueeze(1).expand_as(corners)], -1)
    return quad.reshape(-1, 4)


def verify_quads(vertices: Tensor, quads: Tensor, *, reference_euler: Optional[int] = None, tol: float = 1e-9) -> QuadCertificate:
    """Certify finiteness, index validity, distinct corners, manifoldness, orientation, Euler number and area."""
    nv, nq = int(vertices.shape[0]), int(quads.shape[0])
    finite = bool(torch.isfinite(vertices).all())
    valid = bool(((quads >= 0) & (quads < nv)).all()) if nq else True
    if not valid:
        return QuadCertificate(finite, False, False, False, False, 0, False, 0, 0.0)
    shaped = quads.dim() == 2 and quads.shape[1] == 4
    distinct = shaped and all(bool((quads[:, i] != quads[:, j]).all()) for i in range(4) for j in range(i + 1, 4))
    edges, _, counts = unique_edges(quads, nv)
    used = torch.zeros(nv, dtype=torch.bool, device=quads.device)
    used[quads.reshape(-1)] = True
    euler = int(used.sum().item()) - int(edges.shape[0]) + nq
    directed = (quads * nv + torch.roll(quads, -1, dims=1)).reshape(-1)
    oriented = int(torch.unique(directed).numel()) == int(directed.numel())
    p = vertices[quads]
    tri = lambda i, j, k: 0.5 * torch.linalg.cross(p[:, j] - p[:, i], p[:, k] - p[:, i], dim=-1).norm(dim=-1)
    areas = torch.stack([tri(0, 1, 2), tri(0, 2, 3), tri(0, 1, 3), tri(1, 2, 3)], -1)
    ratio = float((areas.min(-1).values / (areas[:, :2].sum(-1)).clamp_min(_EPS)).min()) if nq else 0.0
    ok_euler = reference_euler is None or euler == reference_euler
    return QuadCertificate(finite, True, bool(distinct), bool(counts.max() <= 2) if nq else True, oriented, euler, ok_euler,
                           int((counts == 1).sum()), ratio if ratio > tol else 0.0)


class FrameFieldQuadOptimizer:
    """3D 4-RoSy cross-field optimiser (curvature/feature aligned) with conforming pure-quad extraction."""

    def __init__(self, config: Optional[QuadConfig] = None, device: Optional[Any] = None, **overrides: Any) -> None:
        cfg = config or QuadConfig()
        if overrides:
            cfg = replace(cfg, **overrides)
        self.config = cfg
        self.device = torch.device(device) if device is not None else None
        self.guard = CobordismGuard(margin=0.05, min_area_ratio=0.02)

    def _prepare(self, vertices: Any, faces: Any) -> Tuple[Tensor, Tensor]:
        dev = self.device or (vertices.device if torch.is_tensor(vertices) else torch.device("cpu"))
        dt = torch.float64 if dev.type == "cpu" else torch.float32
        v, f = torch.as_tensor(vertices, dtype=dt, device=dev), torch.as_tensor(faces, dtype=torch.int64, device=dev)
        if v.dim() != 2 or v.shape[1] != 3:
            raise ValueError("vertices must have shape [V,3]")
        if f.dim() != 2 or f.shape[1] != 3:
            raise ValueError("faces must be triangles with shape [F,3]")
        if f.numel() and (int(f.min()) < 0 or int(f.max()) >= v.shape[0]):
            raise ValueError("face indices out of range")
        if not bool(torch.isfinite(v).all()):
            raise ValueError("vertices must be finite")
        return v, f

    def _native_guide(self, v: Tensor, f: Tensor) -> Tuple[Optional[Tensor], str]:
        """Query noosura.geometry.native_accelerator for a quad guide; fall back to pure torch."""
        if not self.config.use_native:
            return None, "torch"
        try:
            from noosura.geometry.native_accelerator import get_accelerator
        except Exception:
            return None, "torch"
        vn_, fn_ = v.detach().cpu().numpy(), f.detach().cpu().numpy()
        for dev_arg in (v.device, str(v.device), None):
            try:
                out = get_accelerator(dev_arg, self.config.force_fallback).frame_field_quad_guide(vn_, fn_)
            except Exception:
                continue
            guide = _extract_guide(out, f.shape[0], v.shape[0], f, v.dtype, v.device)
            return (guide, "native_accelerator+torch") if guide is not None else (None, "torch")
        return None, "torch"

    def _guide_faces(self, guide: Any, v: Tensor, f: Tensor) -> Optional[Tensor]:
        if guide is None:
            return None
        g = torch.as_tensor(guide, dtype=v.dtype, device=v.device)
        if g.dim() == 2 and g.shape == (f.shape[0], 3):
            return g
        if g.dim() == 2 and g.shape == (v.shape[0], 3):
            return g[f].mean(1)
        raise ValueError("guide must have shape [F,3] or [V,3]")

    @torch.no_grad()
    def optimize_field(self, vertices: Any, faces: Any, *, guide: Any = None) -> CrossField:
        """Minimise the transported 4-RoSy Dirichlet energy with curvature/feature/boundary alignment."""
        v, f = self._prepare(vertices, faces)
        cfg, nv, nf = self.config, v.shape[0], f.shape[0]
        dt, dev = v.dtype, v.device
        fr, _, alpha, cen = _face_frames(v, f)
        dual = _dual_adjacency(f, nv)
        vn = vertex_normals(v.unsqueeze(0), f)[0]
        psi, strength, kg, hm = _face_curvature(v, f, vn, fr)
        n_f = fr[:, 2]
        f0, i0, f1, i1 = dual.f0, dual.i0, dual.f1, dual.i1
        elen = (v[f[f0, (i0 + 1) % 3]] - v[f[f0, i0]]).norm(dim=-1)
        w = elen / (cen[f0] - cen[f1]).norm(dim=-1).clamp_min(_EPS)
        if w.numel() > 0:
            w = w / w.mean().clamp_min(_EPS)
        rho = alpha[f0, i0] - (alpha[f1, i1] + math.pi)
        src, dst, rot, wd = torch.cat([f1, f0]), torch.cat([f0, f1]), torch.cat([rho, -rho]), torch.cat([w, w])
        rc, rs = torch.cos(4.0 * rot), torch.sin(4.0 * rot)
        dre, dim_ = torch.zeros(nf, dtype=dt, device=dev), torch.zeros(nf, dtype=dt, device=dev)

        def add(idx: Tensor, ang: Tensor, wgt: Any) -> None:
            wt = wgt if torch.is_tensor(wgt) else torch.full_like(ang, float(wgt))
            dre.index_add_(0, idx, wt * torch.cos(4.0 * ang))
            dim_.index_add_(0, idx, wt * torch.sin(4.0 * ang))

        add(torch.arange(nf, device=dev), psi, cfg.curvature_weight * strength)
        sharp = (n_f[f0] * n_f[f1]).sum(-1) < math.cos(math.radians(cfg.feature_angle_deg))
        add(f0[sharp], alpha[f0[sharp], i0[sharp]], cfg.feature_weight)
        add(f1[sharp], alpha[f1[sharp], i1[sharp]], cfg.feature_weight)
        add(dual.bf, alpha[dual.bf, dual.bi], cfg.feature_weight)
        native, backend = self._native_guide(v, f)
        user = self._guide_faces(guide, v, f)
        for g in (native, user):
            if g is None:
                continue
            gx, gy = (g * fr[:, 0]).sum(-1), (g * fr[:, 1]).sum(-1)
            add(torch.arange(nf, device=dev), torch.atan2(gy, gx), cfg.guide_weight * (torch.hypot(gx, gy) > 1e-9).to(dt))
        if user is not None:
            backend = backend + "+user_guide"
        gen = torch.Generator().manual_seed(cfg.seed)
        noise = torch.randn(nf, 2, generator=gen, dtype=dt).to(dev) * 1e-3
        u = torch.stack([dre, dim_], -1) + noise
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        ur, ui = u[:, 0].clone(), u[:, 1].clone()

        def energy(a: Tensor, b: Tensor) -> float:
            c, s = torch.cos(4.0 * rho), torch.sin(4.0 * rho)
            tr, ti = c * a[f1] - s * b[f1], c * b[f1] + s * a[f1]
            return float((w * ((a[f0] - tr) ** 2 + (b[f0] - ti) ** 2)).sum())

        e_init, converged, it, delta = energy(ur, ui), False, 0, float("inf")
        omega = cfg.relaxation
        for it in range(1, cfg.iterations + 1):
            mr, mi = wd * (rc * ur[src] - rs * ui[src]), wd * (rc * ui[src] + rs * ur[src])
            sr = cfg.smooth_weight * torch.zeros_like(ur).index_add_(0, dst, mr) + dre
            si = cfg.smooth_weight * torch.zeros_like(ui).index_add_(0, dst, mi) + dim_
            nrm = torch.hypot(sr, si)
            ok = nrm > 1e-12
            tr, ti = torch.where(ok, sr / nrm.clamp_min(1e-12), ur), torch.where(ok, si / nrm.clamp_min(1e-12), ui)
            nr, ni = (1.0 - omega) * ur + omega * tr, (1.0 - omega) * ui + omega * ti
            n2 = torch.hypot(nr, ni).clamp_min(1e-12)
            nr, ni = nr / n2, ni / n2
            if it % 10 == 0 or it == cfg.iterations:
                delta = float(torch.maximum((nr - ur).abs().max(), (ni - ui).abs().max())) if nf else 0.0
            ur, ui = nr, ni
            if delta < cfg.tol:
                converged = True
                break
        e_final = energy(ur, ui)
        c4, s4 = torch.cos(4.0 * rho), torch.sin(4.0 * rho)
        tr1, ti1 = c4 * ur[f1] - s4 * ui[f1], c4 * ui[f1] + s4 * ur[f1]
        delta_pair = torch.atan2(ui[f0] * tr1 - ur[f0] * ti1, ur[f0] * tr1 + ui[f0] * ti1)
        acc = torch.zeros(nv, dtype=dt, device=dev)
        acc.index_add_(0, f[f0, i0], delta_pair / 4.0).index_add_(0, f[f0, (i0 + 1) % 3], -delta_pair / 4.0)
        defect = _TWO_PI - vertex_angle_sums(v.unsqueeze(0), f)[0]
        interior = ~boundary_vertex_mask(f, nv)
        used = torch.zeros(nv, dtype=torch.bool, device=dev)
        used[f.reshape(-1)] = True
        interior = interior & used
        raw = torch.where(interior, (acc + defect) / _TWO_PI, torch.zeros_like(acc)) * 4.0
        resid = float((raw - torch.round(raw)).abs().max()) if nv else 0.0
        phi = torch.atan2(ui, ur) / 4.0
        d1 = torch.cos(phi).unsqueeze(-1) * fr[:, 0] + torch.sin(phi).unsqueeze(-1) * fr[:, 1]
        d2 = torch.linalg.cross(n_f, d1, dim=-1)
        release_vram(dev)
        return CrossField(torch.stack([ur, ui], -1), phi, fr, torch.stack([d1, d2], 1), psi, strength, kg, hm,
                          torch.round(raw) / 4.0, resid, e_init, e_final, it, converged, backend)

    def _match(self, score: Tensor, valid: Tensor, f0: Tensor, f1: Tensor, nf: int) -> Tensor:
        """Vectorised local-maximum matching of triangle pairs by score rank."""
        ne, dev = score.shape[0], score.device
        sel = torch.zeros(ne, dtype=torch.bool, device=dev)
        if ne == 0:
            return sel
        order = torch.argsort(score, stable=True)
        rank = torch.empty(ne, dtype=torch.int64, device=dev)
        rank[order] = torch.arange(ne, device=dev)
        taken = torch.zeros(nf, dtype=torch.bool, device=dev)
        neg = torch.full((nf,), -1, dtype=torch.int64, device=dev)
        for _ in range(self.config.max_match_rounds):
            alive = valid & ~sel & ~taken[f0] & ~taken[f1]
            if not bool(alive.any()):
                break
            r = torch.where(alive, rank, torch.full_like(rank, -1))
            best = neg.scatter_reduce(0, f0, r, "amax", include_self=True).scatter_reduce(0, f1, r, "amax", include_self=True)
            pick = alive & (r >= best[f0]) & (r >= best[f1])
            sel |= pick
            taken[f0[pick]] = True
            taken[f1[pick]] = True
        return sel

    def _relax(self, verts: Tensor, quads: Tensor, nfixed: int) -> Tensor:
        """Guarded tangential Taubin smoothing of the newly inserted vertices."""
        cfg, nv = self.config, verts.shape[0]
        if cfg.relax_iters <= 0 or quads.shape[0] == 0:
            return verts
        tri = torch.cat([quads[:, :3], quads[:, [0, 2, 3]]], 0)
        qe, _, _ = unique_edges(quads, nv)
        src, dst = torch.cat([qe[:, 0], qe[:, 1]]), torch.cat([qe[:, 1], qe[:, 0]])
        deg = torch.bincount(dst, minlength=nv).clamp_min(1).to(verts.dtype).unsqueeze(-1)
        movable = (torch.arange(nv, device=verts.device) >= nfixed).to(verts.dtype).unsqueeze(-1)
        for _ in range(cfg.relax_iters):
            for lam in (cfg.taubin_lambda, cfg.taubin_mu):
                nrm = vertex_normals(verts.unsqueeze(0), tri)[0]
                avg = torch.zeros_like(verts).index_add_(0, dst, verts[src]) / deg
                d = avg - verts
                d = (d - (d * nrm).sum(-1, keepdim=True) * nrm) * lam * movable
                verts = self.guard.enforce(verts.unsqueeze(0), d.unsqueeze(0), tri)[0][0]
        return verts

    @torch.no_grad()
    def extract_quads(self, vertices: Any, faces: Any, field: Optional[CrossField] = None, *, guide: Any = None) -> QuadRetopology:
        """Pair triangles along the cross field then conformally split every region into pure quads."""
        v, f = self._prepare(vertices, faces)
        cfg, nv, nf = self.config, v.shape[0], f.shape[0]
        field = field or self.optimize_field(v, f, guide=guide)
        fr, area, alpha, _ = _face_frames(v, f)
        dual = _dual_adjacency(f, nv)
        f0, i0, f1, i1 = dual.f0, dual.i0, dual.f1, dual.i1
        ur, ui = field.u[:, 0].to(v.dtype), field.u[:, 1].to(v.dtype)
        align = torch.cos(4.0 * alpha) * ur.unsqueeze(-1) + torch.sin(4.0 * alpha) * ui.unsqueeze(-1)
        n = fr[:, 2]
        pa, pb, pc, pd = v[f[f0, i0]], v[f[f0, (i0 + 1) % 3]], v[f[f0, (i0 + 2) % 3]], v[f[f1, (i1 + 2) % 3]]
        cosd = (n[f0] * n[f1]).sum(-1)
        s_diag = -0.5 * (align[f0, i0] + align[f1, i1])
        outer = (align[f0].sum(-1) - align[f0, i0] + align[f1].sum(-1) - align[f1, i1]) / 4.0
        score = s_diag + 0.5 * outer + 0.25 * cosd
        nsum = n[f0] + n[f1]
        nsum = nsum / nsum.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        sa = (torch.linalg.cross(pa - pc, pd - pc, dim=-1) * nsum).sum(-1)
        sb = (torch.linalg.cross(pb - pc, pd - pc, dim=-1) * nsum).sum(-1)
        valid = ((sa * sb) < 0) & (cosd > math.cos(math.radians(cfg.max_dihedral_deg))) & (s_diag > cfg.min_merge_score) \
            & (area[f0] > _EPS) & (area[f1] > _EPS)
        sel = self._match(score, valid, f0, f1, nf)
        mid = (nv + dual.inv).view(nf, 3)
        taken = torch.zeros(nf, dtype=torch.bool, device=v.device)
        taken[f0[sel]] = True
        taken[f1[sel]] = True
        ut = torch.nonzero(~taken).squeeze(1)
        pf0, pi0, pf1, pi1 = f0[sel], i0[sel], f1[sel], i1[sel]
        nu, nt, npair = dual.uedges.shape[0], ut.numel(), pf0.numel()
        tri = f[ut]
        quads_t = _region_quads(tri, mid[ut], nv + nu + torch.arange(nt, device=v.device))
        corners = torch.stack([f[pf0, (pi0 + 2) % 3], f[pf0, pi0], f[pf1, (pi1 + 2) % 3], f[pf0, (pi0 + 1) % 3]], 1)
        mids = torch.stack([mid[pf0, (pi0 + 2) % 3], mid[pf1, (pi1 + 1) % 3], mid[pf1, (pi1 + 2) % 3], mid[pf0, (pi0 + 1) % 3]], 1)
        quads_p = _region_quads(corners, mids, nv + nu + nt + torch.arange(npair, device=v.device))
        verts = torch.cat([v, 0.5 * (v[dual.uedges[:, 0]] + v[dual.uedges[:, 1]]), v[tri].mean(1), v[corners].mean(1)], 0)
        quads = torch.cat([quads_t, quads_p], 0)
        verts = self._relax(verts, quads, nv)
        chi = topology_invariants(f, nv).euler
        cert = verify_quads(verts, quads, reference_euler=chi)
        release_vram(v.device)
        return QuadRetopology(verts, quads, torch.stack([pf0, pf1], 1), field, cert, field.backend)

    def run(self, vertices: Any, faces: Any, *, guide: Any = None) -> QuadRetopology:
        """Optimise the cross field and extract the pure-quad mesh."""
        v, f = self._prepare(vertices, faces)
        return self.extract_quads(v, f, self.optimize_field(v, f, guide=guide))

    def certify(self, vertices: Any, faces: Any, *, guide: Any = None) -> Dict[str, float]:
        """Run the pipeline and report energy descent, index quantisation and quad-mesh invariants."""
        res = self.run(vertices, faces, guide=guide)
        c = res.certificate
        return {"energy_initial": res.field.energy_initial, "energy": res.field.energy,
                "index_residual": res.field.index_residual, "num_quads": float(res.quads.shape[0]),
                "matched_pairs": float(res.matched_pairs.shape[0]), "pure_quad": float(c.pure_quad),
                "manifold": float(c.manifold), "oriented": float(c.oriented),
                "euler_preserved": float(c.euler_preserved), "min_area_ratio": c.min_area_ratio}


def quad_retopology(vertices: Any, faces: Any, *, guide: Any = None, device: Optional[Any] = None, **overrides: Any) -> QuadRetopology:
    """One-shot cross-field pure-quad retopology of a triangle mesh."""
    return FrameFieldQuadOptimizer(device=device, **overrides).run(vertices, faces, guide=guide)
