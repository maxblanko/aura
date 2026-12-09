"""HoTT skeleton, musculoskeletal top-4 skinning and FACS blendshape networks on the Riemannian gauge backbone."""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from noosura.architecture.riemannian_tqft_backbone import (
    BackboneConfig,
    CobordismGuard,
    RiemannianGaugeBackbone,
    topology_invariants,
    unique_edges,
    vertex_normals,
)
from noosura.geometry.native_accelerator import NativeBackendError, get_accelerator

__all__ = [
    "RiggingNetConfig", "MeshEncoder", "MeshEncoding", "SkeletonRigNet", "SkeletonOutput",
    "MusculoskeletalSkinningNet", "SkinningOutput", "HillMuscleModel", "MuscleActivationHead",
    "NeuralBlendshapeNet", "BlendshapeOutput", "RiggingSuite", "RiggingOutput", "build_rigging_suite",
    "FACS_ACTION_UNITS", "NUM_ACTION_UNITS", "TOP_K", "default_joint_parents", "validate_parents",
    "ancestor_matrix", "child_mean_direction", "bones_from_joints", "path_points", "path_contract",
    "geodesic_flow_target", "densify_weights", "muscle_features", "muscle_bulge_displacement",
    "signed_volume", "surface_area", "volume_correct", "point_segment_geometry", "point_segment_distance",
    "nearest_surface", "quat_normalize", "quat_mul", "quat_from_two_vectors", "quat_rotate",
    "negotiate_dtype", "autocast_ctx", "free_vram_bytes", "low_vram", "row_chunk", "release_vram",
]

EPS = 1e-8
TOP_K = 4
VRAM_GUARD_BYTES = 8 * (1 << 30)
_BUDGET = 1 << 26

_FACS_TABLE = (
    ("AU1", "inner_brow_raiser", True, (0.20, 0.55, 0.80), (0.0, 1.0, 0.0), 0.25),
    ("AU2", "outer_brow_raiser", True, (0.55, 0.60, 0.65), (0.0, 1.0, 0.0), 0.25),
    ("AU4", "brow_lowerer", True, (0.25, 0.50, 0.85), (0.3, -1.0, 0.1), 0.25),
    ("AU5", "upper_lid_raiser", True, (0.35, 0.35, 0.85), (0.0, 1.0, 0.1), 0.15),
    ("AU6", "cheek_raiser", True, (0.50, -0.05, 0.75), (0.0, 1.0, 0.2), 0.30),
    ("AU7", "lid_tightener", True, (0.35, 0.25, 0.85), (0.0, -1.0, 0.0), 0.12),
    ("AU9", "nose_wrinkler", False, (0.0, 0.10, 0.95), (0.0, 1.0, 0.3), 0.20),
    ("AU10", "upper_lip_raiser", True, (0.20, -0.30, 0.90), (0.0, 1.0, 0.1), 0.18),
    ("AU12", "lip_corner_puller", True, (0.35, -0.50, 0.80), (0.6, 0.8, 0.0), 0.20),
    ("AU13", "cheek_puffer", True, (0.50, -0.30, 0.70), (1.0, 0.0, 0.5), 0.25),
    ("AU14", "dimpler", True, (0.30, -0.55, 0.80), (-0.5, 0.0, -0.5), 0.15),
    ("AU15", "lip_corner_depressor", True, (0.33, -0.60, 0.80), (0.3, -1.0, 0.0), 0.18),
    ("AU16", "lower_lip_depressor", False, (0.0, -0.65, 0.90), (0.0, -1.0, 0.0), 0.20),
    ("AU17", "chin_raiser", False, (0.0, -0.85, 0.80), (0.0, 1.0, 0.3), 0.20),
    ("AU18", "lip_pucker", False, (0.0, -0.50, 0.95), (0.0, 0.0, 1.0), 0.22),
    ("AU20", "lip_stretcher", True, (0.30, -0.55, 0.80), (1.0, 0.0, 0.0), 0.20),
    ("AU22", "lip_funneler", False, (0.0, -0.50, 0.95), (0.0, 0.0, 1.2), 0.20),
    ("AU23", "lip_tightener", False, (0.0, -0.50, 0.95), (0.0, 0.0, -0.4), 0.20),
    ("AU24", "lip_pressor", False, (0.0, -0.50, 0.95), (0.0, 0.0, -0.6), 0.15),
    ("AU25", "lips_part", False, (0.0, -0.55, 0.95), (0.0, -1.0, 0.0), 0.20),
    ("AU26", "jaw_drop", False, (0.0, -0.80, 0.60), (0.0, -1.0, -0.3), 0.55),
    ("AU27", "mouth_stretch", False, (0.0, -0.80, 0.60), (0.0, -1.5, -0.5), 0.60),
    ("AU28", "lip_suck", False, (0.0, -0.55, 0.90), (0.0, 0.0, -0.8), 0.18),
    ("AU41", "lid_droop", True, (0.35, 0.33, 0.85), (0.0, -1.0, 0.0), 0.12),
    ("AU43", "eyes_closed", True, (0.35, 0.30, 0.85), (0.0, -1.2, 0.0), 0.18),
)


def _expand_facs() -> Tuple[Tuple[str, ...], Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Tuple[float, ...]]:
    """Expand bilateral FACS rows into left/right action units with mirrored anchors and directions."""
    names: List[str] = []
    anchors: List[Tuple[float, ...]] = []
    dirs: List[Tuple[float, ...]] = []
    radii: List[float] = []
    for code, label, bilateral, (x, y, z), (dx, dy, dz), radius in _FACS_TABLE:
        sides = ((-1.0, "_R"), (1.0, "_L")) if bilateral else ((1.0, ""),)
        for sign, suffix in sides:
            names.append(f"{code}_{label}{suffix}")
            anchors.append((sign * x, y, z))
            dirs.append((sign * dx, dy, dz))
            radii.append(radius)
    return tuple(names), tuple(anchors), tuple(dirs), tuple(radii)


FACS_ACTION_UNITS, _AU_ANCHORS, _AU_DIRS, _AU_RADII = _expand_facs()
NUM_ACTION_UNITS = len(FACS_ACTION_UNITS)


# --------------------------------------------------------------------------- hardware resilience
def negotiate_dtype(device: Any) -> torch.dtype:
    """bf16 on Ampere+, fp16 on Turing/Volta, fp32 on CPU/MPS."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if major >= 7 else torch.float32


def autocast_ctx(device: Any):
    """Autocast context using the negotiated precision (no-op off CUDA)."""
    device = torch.device(device)
    dtype = negotiate_dtype(device)
    if device.type != "cuda" or dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def free_vram_bytes(device: Any) -> Optional[int]:
    """Free device memory in bytes, or None when the device is not CUDA."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info(device)[0])


def low_vram(device: Any) -> bool:
    """True when free VRAM is below the 8 GB guard threshold."""
    free = free_vram_bytes(device)
    return free is not None and free < VRAM_GUARD_BYTES


def row_chunk(batch: int, width: int, device: Any) -> int:
    """Row chunk size keeping temporaries under a fixed element budget, shrunk under the VRAM guard."""
    chunk = max(16, _BUDGET // max(1, batch * width))
    return max(16, chunk // 4) if low_vram(device) else chunk


def release_vram(device: Any) -> None:
    """Return cached CUDA blocks to the allocator after a job."""
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- quaternions (wxyz)
def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    """Project quaternions onto the unit sphere."""
    return q / q.norm(dim=-1, keepdim=True).clamp_min(EPS)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (aw * bw - ax * bx - ay * by - az * bz,
         aw * bx + ax * bw + ay * bz - az * by,
         aw * by - ax * bz + ay * bw + az * bx,
         aw * bz + ax * by - ay * bx + az * bw), -1)


def quat_from_two_vectors(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Shortest-arc unit quaternion rotating a onto b, with an antiparallel fallback."""
    a = F.normalize(a, dim=-1, eps=EPS)
    b = F.normalize(b, dim=-1, eps=EPS)
    dot = (a * b).sum(-1, keepdim=True)
    cross = torch.cross(a, b, dim=-1)
    ex = a.new_tensor((1.0, 0.0, 0.0)).expand_as(a)
    ey = a.new_tensor((0.0, 1.0, 0.0)).expand_as(a)
    helper = torch.where(a[..., :1].abs() < 0.9, ex, ey)
    ortho = F.normalize(torch.cross(a, helper, dim=-1), dim=-1, eps=EPS)
    regular = torch.cat((1.0 + dot, cross), -1)
    flipped = torch.cat((torch.zeros_like(dot), ortho), -1)
    return quat_normalize(torch.where(dot < -1.0 + 1e-6, flipped, regular))


def quat_axis_angle_y(theta: torch.Tensor) -> torch.Tensor:
    """Unit quaternion for a rotation of theta radians about +Y."""
    half = 0.5 * theta
    zero = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zero, torch.sin(half), zero), -1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v[...,3] by unit quaternions q[...,4]."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


# --------------------------------------------------------------------------- skeleton hierarchy
def default_joint_parents(num_joints: int) -> List[int]:
    """Balanced binary-tree parent list with root -1 and parents preceding children."""
    return [-1] + [(j - 1) // 2 for j in range(1, num_joints)]


def validate_parents(parents: torch.Tensor) -> None:
    """Raise ValueError unless joint 0 is the root and every parent index precedes its child."""
    if parents.dim() != 1 or parents.numel() == 0 or int(parents[0]) != -1:
        raise ValueError("joint 0 must be the root with parent -1")
    idx = torch.arange(parents.numel())
    if not bool(((parents[1:] >= 0) & (parents[1:] < idx[1:])).all()):
        raise ValueError("non-root parents must be non-negative and precede their children")


def ancestor_matrix(parents: torch.Tensor) -> torch.Tensor:
    """A[i,j]=1 when joint i is an ancestor of, or equal to, joint j."""
    num = parents.numel()
    anc = torch.eye(num)
    for j in range(1, num):
        anc[:, j] = torch.maximum(anc[:, j], anc[:, int(parents[j])])
    return anc


def child_mean_direction(pos: torch.Tensor, parents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Outgoing bone direction (mean child offset, else incoming offset) and has-child mask."""
    parents = parents.to(pos.device)
    num = pos.shape[1]
    has_parent = parents >= 0
    child_idx = torch.nonzero(has_parent).squeeze(-1)
    par_idx = parents[child_idx]
    acc = torch.zeros_like(pos).index_add_(1, par_idx, pos[:, child_idx] - pos[:, par_idx])
    cnt = pos.new_zeros(num).index_add_(0, par_idx, torch.ones_like(par_idx, dtype=pos.dtype))
    mean = acc / cnt.clamp_min(1.0).view(1, num, 1)
    incoming = pos - pos[:, parents.clamp_min(0)]
    up = pos.new_tensor((0.0, 1.0, 0.0)).expand_as(pos)
    fallback = torch.where(has_parent.view(1, num, 1), incoming, up)
    has_child = cnt > 0
    return torch.where(has_child.view(1, num, 1), mean, fallback), has_child


def bones_from_joints(pos: torch.Tensor, parents: torch.Tensor, leaf_extension: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-joint bone segments (heads[B,J,3], tails[B,J,3]) from joint positions and parents."""
    direction, has_child = child_mean_direction(pos, parents)
    tail = pos + torch.where(has_child.view(1, -1, 1), direction, leaf_extension * direction)
    return pos, tail


# --------------------------------------------------------------------------- geometry kernels
def point_segment_geometry(points: torch.Tensor, heads: torch.Tensor, tails: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perpendicular offsets [B,P,J,3] and clamped segment parameters [B,P,J] of points against segments."""
    seg = tails - heads
    len2 = seg.pow(2).sum(-1).clamp_min(1e-12)
    rel = points.unsqueeze(2) - heads.unsqueeze(1)
    t = ((rel * seg.unsqueeze(1)).sum(-1) / len2.unsqueeze(1)).clamp(0.0, 1.0)
    return rel - t.unsqueeze(-1) * seg.unsqueeze(1), t


def point_segment_distance(points: torch.Tensor, heads: torch.Tensor, tails: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Distances [B,P,J] and segment parameters [B,P,J] from points to segments."""
    diff, t = point_segment_geometry(points, heads, tails)
    return diff.pow(2).sum(-1).add(1e-12).sqrt(), t


def nearest_surface(points: torch.Tensor, verts: torch.Tensor, normals: torch.Tensor,
                    chunk: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Signed distance estimate (negative inside), nearest-vertex distance and nearest normal for points[B,P,3]."""
    batch, count, _ = points.shape
    chunk = chunk or row_chunk(batch, verts.shape[1], points.device)
    sdf: List[torch.Tensor] = []
    dist: List[torch.Tensor] = []
    near: List[torch.Tensor] = []
    for s in range(0, count, chunk):
        p = points[:, s:s + chunk]
        dm, idx = torch.cdist(p, verts).min(-1)
        ix = idx.unsqueeze(-1).expand(-1, -1, 3)
        nv = torch.gather(normals, 1, ix)
        vv = torch.gather(verts, 1, ix)
        sdf.append(((p - vv) * nv).sum(-1))
        dist.append(dm)
        near.append(nv)
    return torch.cat(sdf, 1), torch.cat(dist, 1), torch.cat(near, 1)


def path_points(pos: torch.Tensor, parents: torch.Tensor, samples: int) -> torch.Tensor:
    """Linear parent-to-joint paths sampled at `samples` points: [B,J,S,3]."""
    head = pos[:, parents.to(pos.device).clamp_min(0)]
    t = torch.linspace(0.0, 1.0, samples, device=pos.device, dtype=pos.dtype).view(1, 1, -1, 1)
    return head.unsqueeze(2) + t * (pos - head).unsqueeze(2)


def path_contract(pos: torch.Tensor, parents: torch.Tensor, verts: torch.Tensor, normals: torch.Tensor,
                  samples: int, margin: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """HoTT path contract: max exterior excursion per bone path and the boolean path-inside certificate."""
    pts = path_points(pos, parents, samples)
    batch, num, steps, _ = pts.shape
    sdf, _, _ = nearest_surface(pts.reshape(batch, num * steps, 3), verts, normals)
    viol = F.relu(sdf + 0.5 * margin).view(batch, num, steps).amax(-1)
    return viol, viol <= 0.0


@torch.no_grad()
def geodesic_flow_target(pos: torch.Tensor, normals: torch.Tensor, faces: torch.Tensor, joint_pos: torch.Tensor,
                         *, smooth_iters: int = 8, softness: float = 0.02) -> torch.Tensor:
    """Tangent descent field of the surface-smoothed soft-min joint distance potential: [B,V,3] unit vectors."""
    batch, count, _ = pos.shape
    uniq, _, _ = unique_edges(faces, count)
    uniq = uniq.to(pos.device).long()
    src = torch.cat((uniq[:, 0], uniq[:, 1]))
    dst = torch.cat((uniq[:, 1], uniq[:, 0]))
    phi = -softness * torch.logsumexp(-torch.cdist(pos, joint_pos) / softness, dim=-1)
    deg = pos.new_zeros(count).index_add_(0, src, torch.ones_like(src, dtype=pos.dtype)).clamp_min(1.0)
    for _ in range(smooth_iters):
        phi = 0.5 * phi + 0.5 * torch.zeros_like(phi).index_add_(1, src, phi[:, dst]) / deg
    edge = pos[:, dst] - pos[:, src]
    dphi = phi[:, dst] - phi[:, src]
    gram = pos.new_zeros(batch, count, 3, 3).index_add_(1, src, edge.unsqueeze(-1) * edge.unsqueeze(-2))
    rhs = pos.new_zeros(batch, count, 3).index_add_(1, src, dphi.unsqueeze(-1) * edge)
    reg = (1e-3 * gram.diagonal(dim1=-2, dim2=-1).sum(-1) + 1e-12)[..., None, None] * torch.eye(3, device=pos.device, dtype=pos.dtype)
    flow = -torch.linalg.solve(gram + reg, rhs.unsqueeze(-1)).squeeze(-1)
    flow = flow - (flow * normals).sum(-1, keepdim=True) * normals
    return F.normalize(flow, dim=-1, eps=1e-12)


def densify_weights(indices: torch.Tensor, weights: torch.Tensor, num_bones: int) -> torch.Tensor:
    """Scatter sparse top-k skin weights [...,K] into dense [...,J]."""
    dense = weights.new_zeros(*weights.shape[:-1], num_bones)
    return dense.scatter_add_(-1, indices.clamp(0, num_bones - 1), weights)


def signed_volume(pos: torch.Tensor, faces: torch.Tensor, origin: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Divergence-theorem signed volume [B] of triangle meshes pos[B,V,3]."""
    p = pos if origin is None else pos - origin
    a, b, c = p[:, faces[:, 0]], p[:, faces[:, 1]], p[:, faces[:, 2]]
    return (a * torch.cross(b, c, dim=-1)).sum((-1, -2)) / 6.0


def surface_area(pos: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Total triangle area [B] of meshes pos[B,V,3]."""
    a, b, c = pos[:, faces[:, 0]], pos[:, faces[:, 1]], pos[:, faces[:, 2]]
    return 0.5 * torch.cross(b - a, c - a, dim=-1).norm(dim=-1).sum(-1)


def volume_correct(pos: torch.Tensor, faces: torch.Tensor, target: torch.Tensor, origin: torch.Tensor, iters: int) -> torch.Tensor:
    """Newton-style uniform normal offset restoring the target signed volume (isochoric correction)."""
    limit = 0.02 * (pos.amax(1) - pos.amin(1)).norm(dim=-1)
    for _ in range(iters):
        normals = F.normalize(vertex_normals(pos, faces), dim=-1, eps=EPS)
        area = surface_area(pos, faces).clamp_min(EPS)
        step = ((target - signed_volume(pos, faces, origin)) / area).clamp(min=-limit, max=limit)
        pos = pos + step.view(-1, 1, 1) * normals
    return pos


# --------------------------------------------------------------------------- configuration / encoder
@dataclass
class RiggingNetConfig:
    """Shared hyper-parameters for the skeleton, skinning and blendshape networks."""
    max_joints: int = 64
    hidden: int = 128
    backbone_channels: Tuple[int, int, int] = (32, 16, 16)
    backbone_layers: int = 3
    radial_bins: int = 8
    topo_dim: int = 8
    extra_channels: int = 0
    path_samples: int = 6
    path_margin: float = 0.004
    project_iters: int = 2
    skin_temperature: float = 1.0
    geodesic_iters: int = 24
    jacobi_iters: int = 48
    bone_chunk: int = 16
    muscle_support: float = 3.0
    au_amplitude: float = 0.04
    au_correction: float = 0.02
    bulge_shortening: float = 0.3
    volume_preserve: bool = True
    volume_iters: int = 2
    guard_margin: float = 1e-3
    min_area_ratio: float = 0.05
    force_fallback: bool = False

    @classmethod
    def tiny_local(cls, **overrides: Any) -> "RiggingNetConfig":
        """CPU-sized configuration for local smoke runs."""
        base = cls(max_joints=16, hidden=32, backbone_channels=(8, 8, 8), backbone_layers=1, radial_bins=4,
                   path_samples=4, geodesic_iters=8, jacobi_iters=16, bone_chunk=8, force_fallback=True)
        return replace(base, **overrides)


@dataclass
class MeshEncoding:
    """Backbone features plus the bbox-normalised frame shared by all rigging heads."""
    features: torch.Tensor
    vector_field: torch.Tensor
    normals: torch.Tensor
    positions: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    """Two-layer SiLU perceptron."""
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class MeshEncoder(nn.Module):
    """Riemannian gauge-equivariant backbone encoder over bbox-normalised meshes."""

    def __init__(self, config: Optional[RiggingNetConfig] = None) -> None:
        super().__init__()
        self.config = config or RiggingNetConfig()
        cfg = self.config
        bcfg = BackboneConfig(in_channels=6 + cfg.extra_channels, out_channels=cfg.hidden, channels=cfg.backbone_channels,
                              layers=cfg.backbone_layers, radial_bins=cfg.radial_bins, topo_dim=cfg.topo_dim)
        self.backbone = RiemannianGaugeBackbone(bcfg)

    def forward(self, vertices: torch.Tensor, faces: torch.Tensor, *, extra: Optional[torch.Tensor] = None,
                topology: Optional[torch.Tensor] = None) -> MeshEncoding:
        if vertices.dim() != 3 or vertices.shape[-1] != 3:
            raise ValueError("vertices must have shape [B,V,3]")
        v = vertices.float()
        faces = faces.long().to(v.device)
        lo, hi = v.amin(1, keepdim=True), v.amax(1, keepdim=True)
        center = 0.5 * (lo + hi)
        scale = (hi - lo).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pos = (v - center) / scale
        normals = F.normalize(vertex_normals(pos, faces), dim=-1, eps=EPS)
        feats = torch.cat((pos, normals) + (() if extra is None else (extra.float(),)), -1)
        with autocast_ctx(v.device):
            out = self.backbone(feats, pos, faces, topology=topology)
        return MeshEncoding(out.features.float(), out.vector_field.float(), normals, pos, center, scale)


# --------------------------------------------------------------------------- 1) HoTT skeleton
@dataclass
class SkeletonOutput:
    """Path-verified skeleton: joint_pos/radius/quat/conf, geodesic surface flow and bone segments."""
    joint_pos: torch.Tensor
    joint_radius: torch.Tensor
    joint_quat: torch.Tensor
    joint_conf: torch.Tensor
    flow: torch.Tensor
    parents: torch.Tensor
    bone_heads: torch.Tensor
    bone_tails: torch.Tensor
    path_violation: torch.Tensor
    path_ok: torch.Tensor
    encoding: MeshEncoding


class SkeletonRigNet(nn.Module):
    """Vertex-voting skeleton regressor whose bone paths carry a homotopy (inside-the-shape) contract."""

    def __init__(self, config: Optional[RiggingNetConfig] = None, *, encoder: Optional[MeshEncoder] = None,
                 parents: Optional[Sequence[int]] = None) -> None:
        super().__init__()
        self.config = cfg = config or RiggingNetConfig()
        hid = cfg.hidden
        self.encoder = encoder if encoder is not None else MeshEncoder(cfg)
        par = torch.as_tensor(default_joint_parents(cfg.max_joints) if parents is None else list(parents), dtype=torch.long)
        validate_parents(par)
        if par.numel() > cfg.max_joints:
            raise ValueError("number of joints exceeds config.max_joints")
        self.num_joints = int(par.numel())
        anc = ancestor_matrix(par)
        self.register_buffer("parents", par)
        self.register_buffer("path_weight", anc / anc.sum(0, keepdim=True))
        self.query = nn.Parameter(torch.randn(self.num_joints, hid) / math.sqrt(hid))
        self.token_mlp = _mlp(hid, hid, hid)
        self.key = nn.Linear(hid, hid)
        self.value = nn.Linear(hid, hid)
        self.vote = _mlp(hid, hid, 3)
        self.joint_mlp = _mlp(hid, hid, hid)
        self.pos_head = nn.Linear(hid, 3)
        self.radius_head = nn.Linear(hid, 1)
        self.twist_head = nn.Linear(hid, 1)
        self.conf_head = nn.Linear(hid, 1)
        self.flow_gate = nn.Linear(hid, 1)
        self.flow_mix = nn.Parameter(torch.zeros(()))
        self.flow_log_tau = nn.Parameter(torch.tensor(math.log(0.15)))

    def forward(self, vertices: torch.Tensor, faces: torch.Tensor, *, encoding: Optional[MeshEncoding] = None,
                topology: Optional[torch.Tensor] = None, extra: Optional[torch.Tensor] = None) -> SkeletonOutput:
        cfg = self.config
        enc = encoding if encoding is not None else self.encoder(vertices, faces, extra=extra, topology=topology)
        feat, pos, nrm = enc.features, enc.positions, enc.normals
        hid = feat.shape[-1]
        tok0 = torch.einsum("ij,ih->jh", self.path_weight, self.query)
        tok = tok0 + self.token_mlp(tok0)
        scores = torch.einsum("jh,bvh->bjv", tok, self.key(feat)) / math.sqrt(hid)
        attn = scores.softmax(-1)
        h = torch.einsum("bjv,bvh->bjh", attn, self.value(feat)) + tok.unsqueeze(0)
        h = h + self.joint_mlp(h)
        votes = pos + 0.1 * torch.tanh(self.vote(feat))
        p = torch.einsum("bjv,bvd->bjd", attn, votes) + 0.05 * torch.tanh(self.pos_head(h))
        for _ in range(cfg.project_iters):
            sdf, _, near_n = nearest_surface(p, pos, nrm)
            p = p - F.relu(sdf + cfg.path_margin).unsqueeze(-1) * near_n
        _, depth, _ = nearest_surface(p, pos, nrm)
        radius_n = torch.minimum(F.softplus(self.radius_head(h)).squeeze(-1) * 0.05, depth.clamp_min(1e-4))
        direction, _ = child_mean_direction(p, self.parents)
        up = direction.new_tensor((0.0, 1.0, 0.0)).expand_as(direction)
        twist = math.pi * torch.tanh(self.twist_head(h).squeeze(-1))
        quat = quat_normalize(quat_mul(quat_from_two_vectors(up, direction), quat_axis_angle_y(twist)))
        viol, ok = path_contract(p, self.parents, pos, nrm, cfg.path_samples, cfg.path_margin)
        conf = torch.sigmoid(self.conf_head(h).squeeze(-1)) * torch.exp(-viol.detach() / max(cfg.path_margin, 1e-6))
        assign = scores.transpose(1, 2) - 0.5 * (torch.cdist(pos, p) / self.flow_log_tau.exp()).pow(2)
        toward = torch.einsum("bvj,bjd->bvd", assign.softmax(-1), p) - pos
        raw = F.normalize(toward, dim=-1, eps=1e-6) + self.flow_mix * torch.sigmoid(self.flow_gate(feat)) * enc.vector_field.mean(2)
        raw = raw - (raw * nrm).sum(-1, keepdim=True) * nrm
        flow = F.normalize(raw, dim=-1, eps=1e-8)
        joint_pos = p * enc.scale + enc.center
        heads, tails = bones_from_joints(joint_pos, self.parents)
        return SkeletonOutput(joint_pos, radius_n * enc.scale[..., 0], quat, conf, flow, self.parents, heads, tails, viol, ok, enc)

    def loss(self, out: SkeletonOutput, *, target_pos: Optional[torch.Tensor] = None, target_flow: Optional[torch.Tensor] = None,
             target_conf: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Path-contract, radius, position, geodesic-flow and confidence losses."""
        enc = out.encoding
        terms = {"path": out.path_violation.mean() / max(self.config.path_margin, 1e-6),
                 "radius": F.relu(-out.joint_radius).mean()}
        if target_pos is not None:
            terms["pos"] = ((out.joint_pos - target_pos) / enc.scale).pow(2).sum(-1).mean()
        if target_flow is not None:
            terms["flow"] = (1.0 - (out.flow * target_flow).sum(-1)).mean()
        if target_conf is not None:
            terms["conf"] = F.binary_cross_entropy(out.joint_conf.clamp(1e-6, 1.0 - 1e-6), target_conf.float())
        terms["total"] = sum(terms.values())
        return terms

    @torch.no_grad()
    def certify(self, out: SkeletonOutput, faces: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """Numerical certificate: unit quaternions, bone-axis alignment, path contract, tangent unit flow, tree order."""
        enc = out.encoding
        direction, _ = child_mean_direction(out.joint_pos, out.parents)
        up = direction.new_tensor((0.0, 1.0, 0.0)).expand_as(direction)
        axis = quat_rotate(out.joint_quat, up)
        cos = (axis * F.normalize(direction, dim=-1, eps=EPS)).sum(-1)
        par = out.parents
        order_ok = bool(par[0] < 0) and bool(((par[1:] >= 0) & (par[1:] < torch.arange(1, par.numel(), device=par.device))).all())
        stats = {
            "quat_norm_error": float((out.joint_quat.norm(dim=-1) - 1.0).abs().max()),
            "bone_axis_error": float((1.0 - cos).clamp_min(0.0).max()),
            "path_ok_fraction": float(out.path_ok.float().mean()),
            "max_path_violation": float(out.path_violation.max()),
            "flow_unit_error": float((out.flow.norm(dim=-1) - 1.0).abs().max()),
            "flow_tangent_error": float((out.flow * enc.normals).sum(-1).abs().max()),
            "tree_order_ok": float(order_ok),
        }
        if faces is not None:
            inv = topology_invariants(faces.long(), enc.positions.shape[1])
            stats["mesh_genus"] = float(inv.genus)
        return stats


# --------------------------------------------------------------------------- 2) musculoskeletal skinning
class HillMuscleModel(nn.Module):
    """Hill-type fiber force with Gaussian active and exponential passive force-length curves."""

    def forward(self, origins: torch.Tensor, insertions: torch.Tensor, params: torch.Tensor,
                activation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (force[B,M], drive=force/f_max[B,M], normalised fiber length[B,M])."""
        f_max, l_opt, l_slack, pennation = params[..., 0], params[..., 1], params[..., 2], params[..., 3]
        cos_p = torch.cos(pennation).clamp_min(0.1)
        l_mt = (insertions - origins).norm(dim=-1)
        l_norm = (l_mt - l_slack).clamp_min(1e-5) / cos_p / l_opt.clamp_min(1e-5)
        active = torch.exp(-((l_norm - 1.0) / 0.45).pow(2))
        passive = torch.where(l_norm > 1.0, (torch.exp(4.0 * (l_norm.clamp(max=1.8) - 1.0) / 0.6) - 1.0) / (math.exp(4.0) - 1.0),
                              torch.zeros_like(l_norm))
        drive = (activation * active + passive) * cos_p
        return f_max * drive, drive, l_norm


def muscle_features(origins: torch.Tensor, insertions: torch.Tensor, params: torch.Tensor, enc: MeshEncoding) -> torch.Tensor:
    """Normalised per-muscle descriptor [B,M,12] from attachments and Hill parameters."""
    sc = enc.scale[..., 0]
    o, i = (origins - enc.center) / enc.scale, (insertions - enc.center) / enc.scale
    p = torch.stack((torch.log1p(params[..., 0].clamp_min(0.0)) / 8.0, params[..., 1] / sc, params[..., 2] / sc,
                     params[..., 3], params[..., 4], params[..., 5] / sc), -1)
    return torch.cat((o, i, p), -1)


class MuscleActivationHead(nn.Module):
    """Context-conditioned neural muscle activation initialised at the supplied Hill activation."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.embed = _mlp(12, hidden, hidden)
        self.context = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feats: torch.Tensor, base_activation: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.embed(feats) + self.context(context).unsqueeze(1))
        return torch.sigmoid(torch.logit(base_activation.clamp(1e-4, 1.0 - 1e-4)) + self.out(h).squeeze(-1))


@dataclass
class SkinningOutput:
    """Top-4 GPU skin weights plus the Hill muscle state that shaped them."""
    bone_indices: torch.Tensor
    bone_weights: torch.Tensor
    muscle_activation: torch.Tensor
    muscle_force: torch.Tensor
    solver_params: torch.Tensor
    backends: Tuple[str, ...]
    num_bones: int


class MusculoskeletalSkinningNet(nn.Module):
    """Fuses native CUDA/Laplacian heat-diffusion priors with Hill muscle fiber attachments and learned logits."""

    def __init__(self, config: Optional[RiggingNetConfig] = None, *, encoder: Optional[MeshEncoder] = None,
                 accelerator: Any = None) -> None:
        super().__init__()
        self.config = cfg = config or RiggingNetConfig()
        hid = cfg.hidden
        self.encoder = encoder if encoder is not None else MeshEncoder(cfg)
        self.hill = HillMuscleModel()
        self.activation_head = MuscleActivationHead(hid)
        self.bone_embed = nn.Embedding(cfg.max_joints, hid)
        self.bone_mlp = _mlp(8, hid, hid)
        self.vertex_proj = nn.Linear(hid, hid)
        self.solver_head = _mlp(hid, hid, 4)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(0.1)))
        self.w_geo = nn.Parameter(torch.tensor(1.0))
        self.w_prior = nn.Parameter(torch.tensor(0.5))
        self.log_gain = nn.Parameter(torch.zeros(()))
        self._accelerator = accelerator
        self._accelerators: Dict[str, Any] = {}

    def _accelerator_for(self, device: torch.device) -> Any:
        if self._accelerator is not None:
            return self._accelerator
        key = str(device)
        if key not in self._accelerators:
            self._accelerators[key] = get_accelerator(device=device, force_fallback=self.config.force_fallback)
        return self._accelerators[key]

    @staticmethod
    def _fallback_prior(v: torch.Tensor, heads: torch.Tensor, tails: torch.Tensor, radius: torch.Tensor,
                        falloff: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inverse-distance top-4 prior used when the native solver is unavailable."""
        k = min(TOP_K, heads.shape[0])
        chunk = row_chunk(1, heads.shape[0] * 3, v.device)
        idx_all: List[torch.Tensor] = []
        w_all: List[torch.Tensor] = []
        for s in range(0, v.shape[0], chunk):
            d, _ = point_segment_distance(v[s:s + chunk].unsqueeze(0), heads.unsqueeze(0), tails.unsqueeze(0))
            score = (d[0] / radius.unsqueeze(0)).clamp_min(1e-3).pow(-falloff)
            top, idx = score.topk(k, dim=-1)
            idx_all.append(F.pad(idx, (0, TOP_K - k)))
            w_all.append(F.pad(top / top.sum(-1, keepdim=True).clamp_min(EPS), (0, TOP_K - k)))
        return torch.cat(idx_all, 0), torch.cat(w_all, 0)

    @torch.no_grad()
    def _solve(self, v: torch.Tensor, faces: torch.Tensor, heads: torch.Tensor, tails: torch.Tensor, radius: torch.Tensor,
               solver: torch.Tensor, muscles: Optional[Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, Tuple[str, ...]]:
        cfg = self.config
        accel = self._accelerator_for(v.device)
        chunk = max(1, cfg.bone_chunk // (2 if low_vram(v.device) else 1))
        values = solver.detach().cpu().tolist()
        idx_out: List[torch.Tensor] = []
        w_out: List[torch.Tensor] = []
        names: List[str] = []
        for b in range(v.shape[0]):
            kwargs: Dict[str, Any] = dict(bone_radius=radius[b].contiguous(), falloff_power=values[b][0], geodesic_blend=values[b][1],
                                          heat_time_scale=values[b][2], muscle_gain=values[b][3], geodesic_iters=cfg.geodesic_iters,
                                          jacobi_iters=cfg.jacobi_iters, bone_chunk=chunk)
            if muscles is not None:
                kwargs.update(muscle_origins=muscles["origins"][b].contiguous(), muscle_insertions=muscles["insertions"][b].contiguous(),
                              muscle_params=muscles["params"][b].contiguous(), muscle_bone=muscles["bone"][b].contiguous())
            try:
                res = accel.skinning(v[b].contiguous(), faces, heads[b].contiguous(), tails[b].contiguous(), **kwargs)
                idx = res.bone_indices.long().to(v.device)
                w = res.bone_weights.float().to(v.device)
                if tuple(idx.shape) != (v.shape[1], TOP_K) or tuple(w.shape) != tuple(idx.shape):
                    raise ValueError("native skinning returned unexpected shapes")
                names.append(str(res.backend))
            except (NativeBackendError, TypeError, ValueError, RuntimeError):
                idx, w = self._fallback_prior(v[b], heads[b], tails[b], radius[b], values[b][0])
                names.append("torch_inverse_distance")
            idx_out.append(idx)
            w_out.append(w)
        return torch.stack(idx_out), torch.stack(w_out), tuple(names)

    @staticmethod
    def _muscle_bonus(vc: torch.Tensor, mo: torch.Tensor, mi: torch.Tensor, sigma: torch.Tensor, drive: torch.Tensor,
                      attach: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Fiber-attachment logit bonus: Gaussian fiber proximity x Hill drive split origin->insertion along the fiber."""
        d, t = point_segment_distance(vc, mo, mi)
        infl = torch.exp(-0.5 * (d / sigma.unsqueeze(1)).pow(2)) * drive.unsqueeze(1)
        return torch.einsum("bcm,bmj->bcj", infl * (1.0 - t), attach[0]) + torch.einsum("bcm,bmj->bcj", infl * t, attach[1])

    def forward(self, vertices: torch.Tensor, faces: torch.Tensor, bone_heads: torch.Tensor, bone_tails: torch.Tensor, *,
                bone_radius: Optional[torch.Tensor] = None, bone_mask: Optional[torch.Tensor] = None,
                muscle_origins: Optional[torch.Tensor] = None, muscle_insertions: Optional[torch.Tensor] = None,
                muscle_params: Optional[torch.Tensor] = None, muscle_bone: Optional[torch.Tensor] = None,
                encoding: Optional[MeshEncoding] = None, topology: Optional[torch.Tensor] = None,
                extra: Optional[torch.Tensor] = None) -> SkinningOutput:
        cfg = self.config
        v = vertices.float()
        faces = faces.long().to(v.device)
        enc = encoding if encoding is not None else self.encoder(v, faces, extra=extra, topology=topology)
        batch, count, _ = v.shape
        heads, tails = bone_heads.float(), bone_tails.float()
        nj = heads.shape[1]
        if nj > cfg.max_joints:
            raise ValueError("number of bones exceeds config.max_joints")
        hid = cfg.hidden
        sc = enc.scale
        radius = bone_radius.float() if bone_radius is not None else (0.05 * sc[..., 0]).expand(batch, nj)
        radius = torch.maximum(radius, 1e-3 * sc[..., 0])
        context = enc.features.mean(1)
        raw = self.solver_head(context)
        solver = torch.stack((1.0 + 3.0 * torch.sigmoid(raw[:, 0]), torch.sigmoid(raw[:, 1]),
                              0.25 + 3.75 * torch.sigmoid(raw[:, 2]), 2.0 * torch.sigmoid(raw[:, 3])), -1)
        num_m = 0 if muscle_origins is None else muscle_origins.shape[1]
        activation, force = v.new_zeros(batch, 0), v.new_zeros(batch, 0)
        pack: Optional[Dict[str, torch.Tensor]] = None
        attach = sigma = drive = mo = mi = None
        if num_m > 0:
            mo, mi, mp = muscle_origins.float(), muscle_insertions.float(), muscle_params.float()
            mb = muscle_bone.long() if muscle_bone is not None else point_segment_distance(mo, heads, tails)[0].argmin(-1)
            activation = self.activation_head(muscle_features(mo, mi, mp, enc), mp[..., 4], context)
            force, drive, _ = self.hill(mo, mi, mp, activation)
            drive = drive.clamp(0.0, 1.5)
            org_hot = F.one_hot(mb, nj)
            d_ins = point_segment_distance(mi, heads, tails)[0].masked_fill(org_hot.bool(), float("inf"))
            ib = d_ins.argmin(-1) if nj > 1 else mb
            attach = (org_hot.float(), F.one_hot(ib, nj).float())
            sigma = torch.maximum(mp[..., 5] * cfg.muscle_support, 1e-3 * sc[..., 0])
            sp = mp.detach().clone()
            sp[..., 4] = activation.detach()
            pack = dict(origins=mo.detach(), insertions=mi.detach(), params=sp, bone=mb)
        idx_p, w_p, backends = self._solve(v.detach(), faces, heads.detach(), tails.detach(), radius.detach(), solver, pack)
        prior = densify_weights(idx_p, w_p, nj)
        feat_b = torch.cat(((heads - enc.center) / sc, (tails - enc.center) / sc, radius.unsqueeze(-1) / sc,
                            (tails - heads).norm(dim=-1, keepdim=True) / sc), -1)
        tok = self.bone_mlp(feat_b) + self.bone_embed.weight[:nj].unsqueeze(0)
        gain = (self.log_gain.exp() * solver[:, 3]).view(batch, 1, 1)
        k = min(TOP_K, nj)
        chunk = row_chunk(batch, nj * 3 + 3 * max(num_m, 1), v.device)
        idx_out: List[torch.Tensor] = []
        w_out: List[torch.Tensor] = []
        for s in range(0, count, chunk):
            vc = v[:, s:s + chunk]
            d, _ = point_segment_distance(vc, heads, tails)
            geo = -(d / (sc * self.log_sigma.exp())).pow(2)
            nnl = torch.einsum("bch,bjh->bcj", self.vertex_proj(enc.features[:, s:s + chunk]), tok) / math.sqrt(hid)
            logits = nnl + self.w_geo * geo + self.w_prior * torch.log(prior[:, s:s + chunk] + 1e-6)
            if num_m > 0:
                logits = logits + gain * self._muscle_bonus(vc, mo, mi, sigma, drive, attach)
            if bone_mask is not None:
                logits = logits.masked_fill(~bone_mask.bool().unsqueeze(1), -1e4)
            top, idx = logits.topk(k, dim=-1)
            w = (top / cfg.skin_temperature).softmax(-1)
            idx_out.append(F.pad(idx, (0, TOP_K - k)))
            w_out.append(F.pad(w, (0, TOP_K - k)))
        return SkinningOutput(torch.cat(idx_out, 1), torch.cat(w_out, 1), activation, force, solver, backends, nj)

    def loss(self, out: SkinningOutput, target_indices: torch.Tensor, target_weights: torch.Tensor,
             edges: Optional[torch.Tensor] = None, *, entropy_weight: float = 1e-3, smooth_weight: float = 1e-2) -> Dict[str, torch.Tensor]:
        """Dense L1 skin-weight loss with a sparsity entropy and optional mesh-edge smoothness term."""
        pred = densify_weights(out.bone_indices, out.bone_weights, out.num_bones)
        tgt = densify_weights(target_indices.long(), target_weights.float(), out.num_bones)
        terms = {"l1": (pred - tgt).abs().sum(-1).mean(),
                 "entropy": -(out.bone_weights * torch.log(out.bone_weights + 1e-8)).sum(-1).mean() * entropy_weight}
        if edges is not None:
            terms["smooth"] = (pred[:, edges[0]] - pred[:, edges[1]]).abs().sum(-1).mean() * smooth_weight
        terms["total"] = sum(terms.values())
        return terms

    @torch.no_grad()
    def verify(self, out: SkinningOutput) -> Dict[str, float]:
        """Certificate: simplex weights, valid indices, and no duplicated influencing bone."""
        idx, w = out.bone_indices, out.bone_weights
        same = idx.unsqueeze(-1) == idx.unsqueeze(-2)
        live = (w.unsqueeze(-1) > 0) & (w.unsqueeze(-2) > 0)
        off_diag = ~torch.eye(idx.shape[-1], dtype=torch.bool, device=idx.device)
        return {
            "sum_error": float((w.sum(-1) - 1.0).abs().max()),
            "min_weight": float(w.min()),
            "index_in_range": float(bool(((idx >= 0) & (idx < out.num_bones)).all())),
            "duplicate_influences": float((same & live & off_diag).sum()),
        }


# --------------------------------------------------------------------------- 3) FACS blendshapes + muscle bulge
def muscle_bulge_displacement(vertices: torch.Tensor, origins: torch.Tensor, insertions: torch.Tensor, radius: torch.Tensor,
                              activation: torch.Tensor, *, shortening: float, support: float, scale: torch.Tensor) -> torch.Tensor:
    """Isochoric fiber bulge: axial shortening lambda with radial swelling lambda^-1/2 (lambda*rho^2 = 1)."""
    batch, count, _ = vertices.shape
    seg = insertions - origins
    rest = seg.norm(dim=-1).clamp_min(1e-6)
    axis = seg / rest.unsqueeze(-1)
    lam = (1.0 - shortening * activation).clamp_min(0.1)
    rho = lam.rsqrt()
    sigma = torch.maximum(radius * support, 1e-3 * scale[..., 0])
    chunk = row_chunk(batch, origins.shape[1] * 3, vertices.device)
    out: List[torch.Tensor] = []
    for s in range(0, count, chunk):
        diff, t = point_segment_geometry(vertices[:, s:s + chunk], origins, insertions)
        w = torch.exp(-0.5 * diff.pow(2).sum(-1) / sigma.unsqueeze(1).pow(2))
        radial = (rho - 1.0)[:, None, :, None] * diff
        axial = ((lam - 1.0) * rest)[:, None, :, None] * (t - 0.5).unsqueeze(-1) * axis[:, None]
        out.append((w.unsqueeze(-1) * (radial + axial)).sum(2))
    return torch.cat(out, 1)


@dataclass
class BlendshapeOutput:
    """Deformed vertices with FACS, muscle-bulge displacements and the volume certificate."""
    vertices: torch.Tensor
    au_displacement: torch.Tensor
    bulge_displacement: torch.Tensor
    au_weights: torch.Tensor
    muscle_activation: torch.Tensor
    muscle_force: torch.Tensor
    step_fraction: torch.Tensor
    volume_ratio: torch.Tensor


class NeuralBlendshapeNet(nn.Module):
    """FACS action-unit morph targets (anatomical prior + learned correction) with volume-preserving muscle bulge."""

    def __init__(self, config: Optional[RiggingNetConfig] = None, *, encoder: Optional[MeshEncoder] = None) -> None:
        super().__init__()
        self.config = cfg = config or RiggingNetConfig()
        hid, num_au = cfg.hidden, NUM_ACTION_UNITS
        self.encoder = encoder if encoder is not None else MeshEncoder(cfg)
        dirs = F.normalize(torch.tensor(_AU_DIRS, dtype=torch.float32), dim=-1, eps=EPS)
        mags = torch.tensor([math.sqrt(sum(c * c for c in d)) for d in _AU_DIRS]).clamp(max=1.5).unsqueeze(-1)
        self.register_buffer("au_anchor", torch.tensor(_AU_ANCHORS, dtype=torch.float32))
        self.register_buffer("au_radius", torch.tensor(_AU_RADII, dtype=torch.float32))
        self.register_buffer("au_basis", dirs * mags * cfg.au_amplitude)
        self.corr_head = nn.Sequential(nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, num_au * 3))
        nn.init.zeros_(self.corr_head[-1].weight)
        nn.init.zeros_(self.corr_head[-1].bias)
        self.au_gain = nn.Parameter(torch.ones(num_au))
        self.au_context = nn.Linear(num_au, hid)
        self.activation_head = MuscleActivationHead(hid)
        self.hill = HillMuscleModel()
        self.guard = CobordismGuard(margin=cfg.guard_margin, min_area_ratio=cfg.min_area_ratio)

    def _au_targets(self, enc: MeshEncoding, face_box: Optional[torch.Tensor]) -> torch.Tensor:
        """Unit-activation morph targets [B,V,K,3] in bbox-normalised units."""
        batch, count, _ = enc.positions.shape
        if face_box is None:
            lo, hi = enc.positions.amin(1, keepdim=True), enc.positions.amax(1, keepdim=True)
        else:
            lo, hi = (face_box[:, 0:1] - enc.center) / enc.scale, (face_box[:, 1:2] - enc.center) / enc.scale
        unit = 2.0 * (enc.positions - lo) / (hi - lo).clamp_min(1e-6) - 1.0
        dist = torch.cdist(unit, self.au_anchor.unsqueeze(0).expand(batch, -1, -1))
        support = torch.exp(-0.5 * (dist / self.au_radius).pow(2))
        corr = torch.tanh(self.corr_head(enc.features)).view(batch, count, NUM_ACTION_UNITS, 3) * self.config.au_correction
        return support.unsqueeze(-1) * (self.au_basis + corr) * self.au_gain.view(1, 1, -1, 1)

    @torch.no_grad()
    def morph_targets(self, vertices: torch.Tensor, faces: torch.Tensor, *, face_box: Optional[torch.Tensor] = None,
                      encoding: Optional[MeshEncoding] = None) -> torch.Tensor:
        """World-space unit-activation FACS morph targets [B,K,V,3]."""
        enc = encoding if encoding is not None else self.encoder(vertices, faces)
        return (self._au_targets(enc, face_box) * enc.scale.unsqueeze(2)).permute(0, 2, 1, 3)

    def forward(self, vertices: torch.Tensor, faces: torch.Tensor, au_weights: torch.Tensor, *,
                muscle_origins: Optional[torch.Tensor] = None, muscle_insertions: Optional[torch.Tensor] = None,
                muscle_params: Optional[torch.Tensor] = None, muscle_activation: Optional[torch.Tensor] = None,
                face_box: Optional[torch.Tensor] = None, encoding: Optional[MeshEncoding] = None,
                topology: Optional[torch.Tensor] = None, extra: Optional[torch.Tensor] = None) -> BlendshapeOutput:
        cfg = self.config
        v = vertices.float()
        faces = faces.long().to(v.device)
        enc = encoding if encoding is not None else self.encoder(v, faces, extra=extra, topology=topology)
        batch = v.shape[0]
        a = au_weights.float().clamp(0.0, 1.0)
        if tuple(a.shape) != (batch, NUM_ACTION_UNITS):
            raise ValueError(f"au_weights must have shape [B,{NUM_ACTION_UNITS}]")
        au_disp = torch.einsum("bk,bvkd->bvd", a, self._au_targets(enc, face_box)) * enc.scale
        activation, force, bulge = v.new_zeros(batch, 0), v.new_zeros(batch, 0), torch.zeros_like(v)
        if muscle_origins is not None and muscle_origins.shape[1] > 0:
            mo, mi, mp = muscle_origins.float(), muscle_insertions.float(), muscle_params.float()
            if muscle_activation is None:
                ctx = enc.features.mean(1) + self.au_context(a)
                activation = self.activation_head(muscle_features(mo, mi, mp, enc), mp[..., 4], ctx)
            else:
                activation = muscle_activation.float().clamp(0.0, 1.0)
            force, _, _ = self.hill(mo, mi, mp, activation)
            bulge = muscle_bulge_displacement(v, mo, mi, mp[..., 5], activation, shortening=cfg.bulge_shortening,
                                              support=cfg.muscle_support, scale=enc.scale)
        total = au_disp + bulge
        step = self.guard.safe_step(v, total, faces).to(v.dtype).reshape(batch, 1, 1)
        origin = v.mean(1, keepdim=True)
        vol0 = signed_volume(v, faces, origin)
        x = v + step * total
        if cfg.volume_preserve:
            x = volume_correct(x, faces, vol0, origin, cfg.volume_iters)
        safe = torch.where(vol0.abs() > EPS, vol0, torch.ones_like(vol0))
        ratio = torch.where(vol0.abs() > EPS, signed_volume(x, faces, origin) / safe, torch.ones_like(vol0))
        return BlendshapeOutput(x, au_disp, bulge, a, activation, force, step.reshape(batch), ratio)

    def loss(self, out: BlendshapeOutput, target_vertices: torch.Tensor, *, volume_weight: float = 1.0) -> Dict[str, torch.Tensor]:
        """Diagonal-normalised vertex MSE plus an isochoric volume-ratio penalty."""
        diag = (target_vertices.amax(1) - target_vertices.amin(1)).norm(dim=-1).clamp_min(1e-6).view(-1, 1, 1)
        terms = {"vertex": ((out.vertices - target_vertices) / diag).pow(2).sum(-1).mean(),
                 "volume": volume_weight * (out.volume_ratio - 1.0).pow(2).mean()}
        terms["total"] = terms["vertex"] + terms["volume"]
        return terms


# --------------------------------------------------------------------------- composed suite
@dataclass
class RiggingOutput:
    """Joint output of the shared-backbone rigging suite."""
    skeleton: SkeletonOutput
    skinning: SkinningOutput
    blendshape: Optional[BlendshapeOutput]
    encoding: MeshEncoding


class RiggingSuite(nn.Module):
    """Skeleton, skinning and blendshape networks sharing one gauge backbone encoding."""

    def __init__(self, config: Optional[RiggingNetConfig] = None, *, parents: Optional[Sequence[int]] = None,
                 accelerator: Any = None) -> None:
        super().__init__()
        self.config = cfg = config or RiggingNetConfig()
        self.encoder = MeshEncoder(cfg)
        self.skeleton = SkeletonRigNet(cfg, encoder=self.encoder, parents=parents)
        self.skinning = MusculoskeletalSkinningNet(cfg, encoder=self.encoder, accelerator=accelerator)
        self.blendshapes = NeuralBlendshapeNet(cfg, encoder=self.encoder)

    def forward(self, vertices: torch.Tensor, faces: torch.Tensor, *, au_weights: Optional[torch.Tensor] = None,
                muscle_origins: Optional[torch.Tensor] = None, muscle_insertions: Optional[torch.Tensor] = None,
                muscle_params: Optional[torch.Tensor] = None, muscle_bone: Optional[torch.Tensor] = None,
                muscle_activation: Optional[torch.Tensor] = None, face_box: Optional[torch.Tensor] = None,
                extra: Optional[torch.Tensor] = None, topology: Optional[torch.Tensor] = None,
                release: bool = True) -> RiggingOutput:
        enc = self.encoder(vertices, faces, extra=extra, topology=topology)
        skel = self.skeleton(vertices, faces, encoding=enc)
        skin = self.skinning(vertices, faces, skel.bone_heads, skel.bone_tails, bone_radius=skel.joint_radius,
                             muscle_origins=muscle_origins, muscle_insertions=muscle_insertions, muscle_params=muscle_params,
                             muscle_bone=muscle_bone, encoding=enc)
        blend = None
        if au_weights is not None:
            blend = self.blendshapes(vertices, faces, au_weights, muscle_origins=muscle_origins,
                                     muscle_insertions=muscle_insertions, muscle_params=muscle_params,
                                     muscle_activation=muscle_activation, face_box=face_box, encoding=enc)
        if release:
            release_vram(vertices.device)
        return RiggingOutput(skel, skin, blend, enc)


def build_rigging_suite(config: Optional[RiggingNetConfig] = None, *, parents: Optional[Sequence[int]] = None,
                        accelerator: Any = None, **overrides: Any) -> RiggingSuite:
    """Construct a RiggingSuite, applying keyword overrides to the configuration."""
    cfg = replace(config or RiggingNetConfig(), **overrides) if overrides else (config or RiggingNetConfig())
    return RiggingSuite(cfg, parents=parents, accelerator=accelerator)
