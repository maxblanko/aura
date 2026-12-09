"""Import-safe facade for the fused CUDA skinning extension with a mathematically identical PyTorch fallback."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple, Union

import torch
from torch import Tensor

__all__ = [
    "MUSCLE_PARAM_COUNT",
    "TOPK",
    "CotangentLaplacian",
    "SkinningCertificate",
    "SkinningWeights",
    "build_cotangent_laplacian",
    "build_native_extension",
    "is_native_available",
    "jacobi_contraction_bound",
    "native_status",
    "noosura_cuda_skinning",
    "verify_skinning_weights",
]

TOPK = 4
MUSCLE_PARAM_COUNT = 6  # columns: f_max, l_opt, l_slack, pennation_rad, activation, radius

_ABI_VERSION = 1
_NATIVE_MODULE_NAME = "_noosura_cuda_skinning"

# Numerical constants mirrored 1:1 from skinning_kernel.cu.
_BIG_DISTANCE = 1.0e30
_UNREACHABLE = 0.5e30
_FLOAT_HUGE = 3.0e38
_SEGMENT_EPS = 1.0e-20
_LENGTH_EPS = 1.0e-8
_SUM_EPS = 1.0e-30
_INVALID_VALUE = -1.0
_HILL_GAMMA = 0.45
_HILL_KPE = 5.0
_HILL_EPS0 = 0.6

# Facade-only constants (shared by both backends because they act before dispatch).
_AREA_EPS = 1.0e-20
_MASS_FLOOR = 1.0e-20
_MASS_RELATIVE_FLOOR = 1.0e-6
_DEFAULT_RADIUS_FRACTION = 0.005
_INT32_MAX = 2**31 - 1
_GIB = 1024**3
_LOW_VRAM_BYTES = 8 * _GIB
_LOW_VRAM_FRACTION = 0.35
_HIGH_VRAM_FRACTION = 0.60
_CPU_WORK_BUDGET_BYTES = 1 * _GIB

_NATIVE = None
_NATIVE_ERROR: Optional[str] = None


def _accept_native(module: object) -> bool:
    """Accept a compiled module only when its ABI, Top-K and muscle layout match this facade."""
    return (
        getattr(module, "ABI_VERSION", None) == _ABI_VERSION
        and getattr(module, "TOPK", None) == TOPK
        and getattr(module, "MUSCLE_PARAMS", None) == MUSCLE_PARAM_COUNT
        and callable(getattr(module, "noosura_cuda_skinning", None))
    )


try:
    from noosura.native_cuda import _noosura_cuda_skinning as _candidate
except (ImportError, OSError) as _exc:
    _NATIVE_ERROR = f"native extension not loaded ({type(_exc).__name__}: {_exc})"
else:
    if _accept_native(_candidate):
        _NATIVE = _candidate
    else:
        _NATIVE_ERROR = "native extension ABI mismatch; rebuild with noosura/native_cuda/setup.py"


class SkinningWeights(NamedTuple):
    """Top-4 skinning result: bone_indices [V, 4] int64, bone_weights [V, 4] float32 (rows sum to 1), backend tag."""

    bone_indices: Tensor
    bone_weights: Tensor
    backend: str


class SkinningCertificate(NamedTuple):
    """Checked invariants of a skinning result: partition of unity, non-negativity and index range."""

    partition_error: float
    min_weight: float
    indices_in_range: bool
    holds: bool


class _MuscleSet(NamedTuple):
    """Hill muscles sorted by driven bone with CSR offsets per bone."""

    origins: Tensor
    insertions: Tensor
    params: Tensor
    bone: Tensor
    ptr: Tensor


@dataclass(frozen=True, eq=False)
class CotangentLaplacian:
    """CSR cotangent Laplacian (off-diagonal weights >= 0) with lumped mass (> 0); construction proves the invariants."""

    row_ptr: Tensor
    col_idx: Tensor
    weights: Tensor
    mass: Tensor

    def __post_init__(self) -> None:
        """Validate shapes, dtypes, CSR structure and sign constraints once, at construction."""
        tensors = (self.row_ptr, self.col_idx, self.weights, self.mass)
        if any(not isinstance(t, Tensor) or t.dim() != 1 for t in tensors):
            raise ValueError("CotangentLaplacian fields must be 1-D tensors")
        if len({t.device for t in tensors}) != 1:
            raise ValueError("CotangentLaplacian fields must share one device")
        if self.row_ptr.dtype != torch.int64 or self.col_idx.dtype != torch.int64:
            raise TypeError("row_ptr and col_idx must be int64")
        if self.weights.dtype != torch.float32 or self.mass.dtype != torch.float32:
            raise TypeError("weights and mass must be float32")
        num_vertices = self.mass.shape[0]
        nnz = self.col_idx.shape[0]
        if self.row_ptr.shape[0] != num_vertices + 1 or self.weights.shape[0] != nnz:
            raise ValueError("row_ptr must have V + 1 entries and weights must match col_idx")
        if int(self.row_ptr[0]) != 0 or int(self.row_ptr[-1]) != nnz:
            raise ValueError("row_ptr must start at 0 and end at nnz")
        if num_vertices > 0 and bool((self.row_ptr[1:] < self.row_ptr[:-1]).any()):
            raise ValueError("row_ptr must be non-decreasing")
        if nnz > 0:
            if int(self.col_idx.min()) < 0 or int(self.col_idx.max()) >= num_vertices:
                raise ValueError("col_idx holds an out-of-range vertex index")
            if not bool(torch.isfinite(self.weights).all()) or float(self.weights.min()) < 0.0:
                raise ValueError("weights must be finite and non-negative")
        if num_vertices > 0 and (not bool(torch.isfinite(self.mass).all()) or float(self.mass.min()) <= 0.0):
            raise ValueError("mass must be finite and strictly positive")

    @property
    def num_vertices(self) -> int:
        """Number of mesh vertices V."""
        return int(self.mass.shape[0])

    @property
    def num_nonzeros(self) -> int:
        """Number of stored off-diagonal entries."""
        return int(self.col_idx.shape[0])

    def row_index(self) -> Tensor:
        """Expand the CSR row pointer into one COO row index per stored entry."""
        counts = self.row_ptr[1:] - self.row_ptr[:-1]
        rows = torch.arange(self.num_vertices, dtype=torch.int64, device=self.row_ptr.device)
        return torch.repeat_interleave(rows, counts)

    def to(self, device: Union[torch.device, str]) -> "CotangentLaplacian":
        """Return the same operator on another device."""
        target = torch.device(device)
        if self.mass.device == target:
            return self
        return CotangentLaplacian(
            self.row_ptr.to(target), self.col_idx.to(target), self.weights.to(target), self.mass.to(target)
        )


def is_native_available() -> bool:
    """True when the compiled CUDA extension is loaded and ABI-compatible."""
    return _NATIVE is not None


def native_status() -> Tuple[bool, Optional[str]]:
    """Return (native extension loaded, reason it is unavailable or None)."""
    return _NATIVE is not None, _NATIVE_ERROR


def build_native_extension(verbose: bool = False) -> bool:
    """JIT-compile and load the CUDA extension via torch.utils.cpp_extension (needs nvcc and ninja); never raises."""
    global _NATIVE, _NATIVE_ERROR
    if _NATIVE is not None:
        return True
    if not torch.cuda.is_available():
        _NATIVE_ERROR = "CUDA runtime unavailable; the PyTorch fallback stays active"
        return False
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        from torch.utils.cpp_extension import load

        module = load(
            name=_NATIVE_MODULE_NAME,
            sources=[os.path.join(here, "binding.cpp"), os.path.join(here, "skinning_kernel.cu")],
            extra_include_paths=[here],
            extra_cuda_cflags=["-O3", "--fmad=false"],
            with_cuda=True,
            verbose=verbose,
        )
    except Exception as exc:  # toolchain failures surface as many unrelated exception types
        _NATIVE_ERROR = f"JIT build failed ({type(exc).__name__}: {exc})"
        return False
    if not _accept_native(module):
        _NATIVE_ERROR = "JIT-built extension ABI mismatch"
        return False
    _NATIVE = module
    _NATIVE_ERROR = None
    return True


def _f32(value: float) -> float:
    """Round a Python scalar to the float32 value the CUDA kernels receive."""
    return float(torch.tensor(float(value), dtype=torch.float32))


def _as_float_matrix(tensor: Tensor, columns: int, name: str, device: Optional[torch.device] = None) -> Tensor:
    """Validate a finite [N, columns] tensor and return it detached, contiguous and float32 on the target device."""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dim() != 2 or tensor.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N, {columns}], got {tuple(tensor.shape)}")
    target = tensor.device if device is None else device
    out = tensor.detach().to(device=target, dtype=torch.float32).contiguous()
    if out.numel() > 0 and not bool(torch.isfinite(out).all()):
        raise ValueError(f"{name} contains non-finite values")
    return out


def build_cotangent_laplacian(vertices: Tensor, faces: Optional[Tensor]) -> CotangentLaplacian:
    """Assemble the clamped cotangent Laplacian (CSR) and barycentric lumped mass; no faces yields an empty operator."""
    verts = _as_float_matrix(vertices, 3, "vertices")
    device = verts.device
    num_vertices = verts.shape[0]
    if faces is None or faces.numel() == 0:
        return CotangentLaplacian(
            torch.zeros(num_vertices + 1, dtype=torch.int64, device=device),
            torch.zeros(0, dtype=torch.int64, device=device),
            torch.zeros(0, dtype=torch.float32, device=device),
            torch.ones(num_vertices, dtype=torch.float32, device=device),
        )
    if faces.dim() != 2 or faces.shape[1] != 3 or faces.is_floating_point():
        raise ValueError("faces must be an integer tensor of shape [F, 3]")
    tri = faces.detach().to(device=device, dtype=torch.int64)
    if int(tri.min()) < 0 or int(tri.max()) >= num_vertices:
        raise ValueError("faces reference a vertex outside [0, V)")

    i0, i1, i2 = tri[:, 0], tri[:, 1], tri[:, 2]
    p0, p1, p2 = verts[i0], verts[i1], verts[i2]
    e01, e02, e12 = p1 - p0, p2 - p0, p2 - p1
    double_area = torch.linalg.cross(e01, e02, dim=1).norm(dim=1)
    valid = double_area > _AREA_EPS
    safe = torch.where(valid, double_area, torch.ones_like(double_area))
    zero = torch.zeros_like(double_area)
    cot0 = torch.where(valid, (e01 * e02).sum(dim=1) / safe, zero)
    cot1 = torch.where(valid, -(e01 * e12).sum(dim=1) / safe, zero)
    cot2 = torch.where(valid, (e02 * e12).sum(dim=1) / safe, zero)

    # The cotangent at corner k weights the opposite edge in both directions.
    rows = torch.cat([i1, i2, i2, i0, i0, i1])
    cols = torch.cat([i2, i1, i0, i2, i1, i0])
    vals = 0.5 * torch.cat([cot0, cot0, cot1, cot1, cot2, cot2])
    keep = rows != cols
    rows, cols, vals = rows[keep], cols[keep], vals[keep]

    keys = rows * num_vertices + cols
    unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    weights = torch.zeros(unique_keys.shape[0], dtype=torch.float32, device=device).index_add_(0, inverse, vals)
    weights = weights.clamp_min(0.0)  # obtuse pairs are clamped so Jacobi stays strictly diagonally dominant
    unique_rows = torch.div(unique_keys, num_vertices, rounding_mode="floor")
    unique_cols = unique_keys - unique_rows * num_vertices
    counts = torch.bincount(unique_rows, minlength=num_vertices)
    row_ptr = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(counts, dim=0)])

    corner_area = torch.where(valid, double_area, zero) / 6.0
    mass = torch.zeros(num_vertices, dtype=torch.float32, device=device).index_add_(
        0, torch.cat([i0, i1, i2]), torch.cat([corner_area, corner_area, corner_area])
    )
    mass = mass.clamp_min(max(float(mass.mean()) * _MASS_RELATIVE_FLOOR, _MASS_FLOOR))
    return CotangentLaplacian(row_ptr, unique_cols, weights, mass)


def jacobi_contraction_bound(laplacian: CotangentLaplacian, diffusion_time: float) -> float:
    """Inf-norm of the Jacobi iteration matrix of (M + tL)u = Ma; a value < 1 certifies monotone error decay."""
    if laplacian.num_vertices == 0:
        return 0.0
    weight_sum = torch.zeros_like(laplacian.mass).index_add_(0, laplacian.row_index(), laplacian.weights)
    off_diagonal = float(diffusion_time) * weight_sum
    return float((off_diagonal / (laplacian.mass + off_diagonal)).max())


def verify_skinning_weights(result: SkinningWeights, num_bones: int, atol: float = 1.0e-6) -> SkinningCertificate:
    """Check sum == 1 (canonical order w0 + ((w1 + w2) + w3)), weights >= 0 and indices in [0, num_bones)."""
    indices, weights = result.bone_indices, result.bone_weights
    if weights.numel() == 0:
        return SkinningCertificate(0.0, 0.0, True, True)
    canonical = weights[:, 0] + ((weights[:, 1] + weights[:, 2]) + weights[:, 3])
    partition_error = float((canonical - 1.0).abs().max())
    min_weight = float(weights.min())
    in_range = bool(((indices >= 0) & (indices < int(num_bones))).all())
    holds = partition_error <= atol and min_weight >= 0.0 and in_range
    return SkinningCertificate(partition_error, min_weight, in_range, holds)


def _validate_hyper(
    falloff_power: float,
    geodesic_blend: float,
    seed_tolerance: float,
    heat_time_scale: float,
    muscle_gain: float,
    geodesic_iters: int,
    jacobi_iters: int,
) -> None:
    """Reject hyper-parameters outside the domain on which both backends are defined."""
    named = (
        ("falloff_power", falloff_power),
        ("geodesic_blend", geodesic_blend),
        ("seed_tolerance", seed_tolerance),
        ("heat_time_scale", heat_time_scale),
        ("muscle_gain", muscle_gain),
    )
    for name, value in named:
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if float(falloff_power) <= 0.0:
        raise ValueError("falloff_power must be > 0")
    if not 0.0 <= float(geodesic_blend) <= 1.0:
        raise ValueError("geodesic_blend must lie in [0, 1]")
    if float(seed_tolerance) < 1.0:
        raise ValueError("seed_tolerance must be >= 1")
    if float(heat_time_scale) < 0.0 or float(muscle_gain) < 0.0:
        raise ValueError("heat_time_scale and muscle_gain must be >= 0")
    if int(geodesic_iters) < 0 or int(jacobi_iters) < 0:
        raise ValueError("geodesic_iters and jacobi_iters must be >= 0")
    if int(geodesic_iters) >= _INT32_MAX or int(jacobi_iters) >= _INT32_MAX:
        raise ValueError("iteration counts exceed the int32 range")


def _prepare_bone_radius(bone_radius: Union[Tensor, float, None], verts: Tensor, num_bones: int) -> Tensor:
    """Per-bone falloff radii [B] (> 0); defaults to a uniform 0.5% of the vertex bounding-box diagonal."""
    device = verts.device
    if bone_radius is None:
        extent = verts.max(dim=0).values - verts.min(dim=0).values
        diagonal = float(torch.sqrt((extent * extent).sum()))
        value = max(_DEFAULT_RADIUS_FRACTION * diagonal, _LENGTH_EPS)
        return torch.full((num_bones,), value, dtype=torch.float32, device=device)
    radius = torch.as_tensor(bone_radius, dtype=torch.float32, device=device).detach().reshape(-1)
    if radius.numel() == 1:
        radius = radius.expand(num_bones)
    if radius.shape[0] != num_bones:
        raise ValueError("bone_radius must be a scalar or hold one radius per bone")
    if not bool(torch.isfinite(radius).all()) or float(radius.min()) <= 0.0:
        raise ValueError("bone_radius must be finite and strictly positive")
    return radius.clamp_min(_LENGTH_EPS).contiguous()


def _prepare_muscles(
    origins: Optional[Tensor],
    insertions: Optional[Tensor],
    params: Optional[Tensor],
    bone: Optional[Tensor],
    num_bones: int,
    device: torch.device,
) -> _MuscleSet:
    """Validate Hill muscles and sort them by driven bone (stable) with CSR offsets per bone."""
    provided = [item is not None for item in (origins, insertions, params, bone)]
    if not any(provided):
        return _MuscleSet(
            torch.zeros((0, 3), dtype=torch.float32, device=device),
            torch.zeros((0, 3), dtype=torch.float32, device=device),
            torch.zeros((0, MUSCLE_PARAM_COUNT), dtype=torch.float32, device=device),
            torch.zeros(0, dtype=torch.int64, device=device),
            torch.zeros(num_bones + 1, dtype=torch.int64, device=device),
        )
    if not all(provided):
        raise ValueError("muscle_origins, muscle_insertions, muscle_params and muscle_bone must be given together")
    origin = _as_float_matrix(origins, 3, "muscle_origins", device)
    insertion = _as_float_matrix(insertions, 3, "muscle_insertions", device)
    param = _as_float_matrix(params, MUSCLE_PARAM_COUNT, "muscle_params", device)
    driven = torch.as_tensor(bone, device=device).detach()
    if driven.is_floating_point() or driven.is_complex() or driven.dtype == torch.bool:
        raise TypeError("muscle_bone must be an integer tensor")
    driven = driven.to(torch.int64).reshape(-1)
    count = origin.shape[0]
    if insertion.shape[0] != count or param.shape[0] != count or driven.shape[0] != count:
        raise ValueError("muscle tensors must share their leading dimension")
    if count > 0 and (int(driven.min()) < 0 or int(driven.max()) >= num_bones):
        raise ValueError("muscle_bone references a bone outside [0, B)")
    order = torch.argsort(driven, stable=True)
    driven = driven[order].contiguous()
    counts = torch.bincount(driven, minlength=num_bones)
    ptr = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(counts, dim=0)])
    return _MuscleSet(
        origin[order].contiguous(), insertion[order].contiguous(), param[order].contiguous(), driven, ptr
    )


def _negotiate_bone_chunk(
    device: torch.device, num_bones: int, floats_per_bone: int, requested: Optional[int]
) -> int:
    """VRAM guard: size the bone tile from free memory, shrinking the budget when under 8 GiB is free."""
    if requested is not None:
        if int(requested) <= 0:
            raise ValueError("bone_chunk must be positive")
        return min(int(requested), num_bones)
    if device.type == "cuda":
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
        fraction = _LOW_VRAM_FRACTION if free_bytes < _LOW_VRAM_BYTES else _HIGH_VRAM_FRACTION
        budget = fraction * float(free_bytes)
    else:
        budget = float(_CPU_WORK_BUDGET_BYTES)
    fit = int(budget // (4.0 * float(max(floats_per_bone, 1))))
    return max(1, min(num_bones, fit))


def _point_segment_sq(points: Tensor, seg_a: Tensor, seg_b: Tensor) -> Tensor:
    """Mirror of noosura_point_segment_sq: squared distances [V, S] from points [V, 3] to segments [S, 3]-[S, 3]."""
    ab = seg_b - seg_a
    ap = points[:, None, :] - seg_a[None, :, :]
    denom = (ab * ab).sum(dim=-1)
    valid = denom > _SEGMENT_EPS
    safe = torch.where(valid, denom, torch.ones_like(denom))
    s = (ap * ab[None, :, :]).sum(dim=-1) / safe[None, :]
    s = torch.where(valid[None, :], s.clamp(0.0, 1.0), torch.zeros_like(s))
    diff = ap - s[:, :, None] * ab[None, :, :]
    return (diff * diff).sum(dim=-1)


def _hill_muscle_gain(origins: Tensor, insertions: Tensor, params: Tensor) -> Tuple[Tensor, Tensor]:
    """Mirror of noosura_hill_gain_kernel: isometric Hill force gain [M] and Gaussian factor 1 / (2 r^2) [M]."""
    span = insertions - origins
    musculotendon_length = torch.sqrt((span * span).sum(dim=1))
    f_max = params[:, 0].clamp_min(0.0)
    l_opt = params[:, 1].clamp_min(_LENGTH_EPS)
    l_slack = params[:, 2]
    pennation = params[:, 3]
    activation = params[:, 4].clamp(0.0, 1.0)
    radius = params[:, 5].clamp_min(_LENGTH_EPS)

    height = l_opt * torch.sin(pennation)
    along = (musculotendon_length - l_slack).clamp_min(_LENGTH_EPS)
    fiber_length = torch.sqrt(along * along + height * height)
    cos_alpha = along / fiber_length
    stretch = fiber_length / l_opt - 1.0

    f_active = torch.exp(-(stretch * stretch) / _HILL_GAMMA)
    pe_denom = math.expm1(_HILL_KPE)
    slope = (_HILL_KPE / _HILL_EPS0) * ((pe_denom + 1.0) / pe_denom)
    exponential = torch.expm1(_HILL_KPE * stretch.clamp(0.0, _HILL_EPS0) / _HILL_EPS0) / pe_denom
    linear = 1.0 + slope * (stretch - _HILL_EPS0)
    f_passive = torch.where(stretch > _HILL_EPS0, linear, exponential)

    force = f_max * (activation * f_active + f_passive) * cos_alpha
    inv_two_r2 = 1.0 / (2.0 * radius * radius)
    return force, inv_two_r2


def _nearest_bone(verts: Tensor, heads: Tensor, tails: Tensor, bone_chunk: int) -> Tuple[Tensor, Tensor]:
    """Mirror of noosura_nearest_bone_kernel: Euclidean nearest bone index [V] (lowest wins ties) and distance [V]."""
    num_vertices, num_bones = verts.shape[0], heads.shape[0]
    best_sq = torch.full((num_vertices,), _FLOAT_HUGE, dtype=torch.float32, device=verts.device)
    best_idx = torch.zeros(num_vertices, dtype=torch.int64, device=verts.device)
    for start in range(0, num_bones, bone_chunk):
        stop = min(start + bone_chunk, num_bones)
        chunk_sq, chunk_idx = _point_segment_sq(verts, heads[start:stop], tails[start:stop]).min(dim=1)
        better = chunk_sq < best_sq
        best_sq = torch.where(better, chunk_sq, best_sq)
        best_idx = torch.where(better, chunk_idx + start, best_idx)
    return best_idx, torch.sqrt(best_sq)


def _geodesic_relax(
    d_euclid: Tensor,
    nearest_idx: Tensor,
    nearest_dist: Tensor,
    start: int,
    row_index: Tensor,
    col_index: Tensor,
    edge_length: Tensor,
    iters: int,
    seed_tolerance: float,
) -> Tensor:
    """Mirror of the seed + relax kernels: Jacobi min-plus (Bellman-Ford) sweeps along mesh edges from near-bone seeds."""
    num_cols = d_euclid.shape[1]
    bone_ids = torch.arange(start, start + num_cols, dtype=torch.int64, device=d_euclid.device)
    seed = (nearest_idx[:, None] == bone_ids[None, :]) | (d_euclid <= seed_tolerance * nearest_dist[:, None])
    dist = torch.where(seed, d_euclid, torch.full_like(d_euclid, _BIG_DISTANCE))
    scatter_index = row_index[:, None].expand(-1, num_cols)
    hop = edge_length[:, None]
    for _ in range(iters):
        relaxed = dist.scatter_reduce(0, scatter_index, dist[col_index] + hop, reduce="amin", include_self=True)
        if torch.equal(relaxed, dist):
            break  # fixed point reached: further sweeps are the identity
        dist = relaxed
    return dist


def _fused_affinity(
    verts: Tensor,
    d_euclid: Tensor,
    d_geo: Optional[Tensor],
    radius: Tensor,
    muscles: _MuscleSet,
    force: Tensor,
    inv_two_r2: Tensor,
    start: int,
    blend: Tensor,
    falloff_power: float,
    muscle_gain: float,
) -> Tensor:
    """Mirror of noosura_affinity_kernel: rational bone falloff + Hill-gain muscle Gaussians, zero when unreachable."""
    if d_geo is None:
        distance = d_euclid
    else:
        distance = (1.0 - blend) * d_euclid + blend * d_geo
    ratio = distance / radius[None, :]
    affinity = torch.pow(1.0 + ratio * ratio, -0.5 * falloff_power)

    stop = start + d_euclid.shape[1]
    first, last = int(muscles.ptr[start]), int(muscles.ptr[stop])
    if last > first:
        seg_sq = _point_segment_sq(verts, muscles.origins[first:last], muscles.insertions[first:last])
        bump = (muscle_gain * force[first:last])[None, :] * torch.exp(-seg_sq * inv_two_r2[first:last][None, :])
        affinity.index_add_(1, muscles.bone[first:last] - start, bump)

    if d_geo is not None:
        affinity = torch.where(d_geo < _UNREACHABLE, affinity, torch.zeros_like(affinity))
    return affinity


def _jacobi_heat_diffusion(
    rhs: Tensor,
    row_index: Tensor,
    col_index: Tensor,
    weights: Tensor,
    mass: Tensor,
    inv_diag: Tensor,
    diffusion_time: float,
    iters: int,
) -> Tensor:
    """Mirror of noosura_jacobi_kernel: Jacobi sweeps of (M + tL) u = M a starting from u = a."""
    mass_rhs = mass[:, None] * rhs
    scale = inv_diag[:, None]
    edge_weight = weights[:, None]
    u = rhs
    for _ in range(iters):
        acc = torch.zeros_like(rhs).index_add_(0, row_index, edge_weight * u[col_index])
        u = (mass_rhs + diffusion_time * acc) * scale
    return u


def _merge_top4(top_idx: Tensor, top_val: Tensor, values: Tensor, start: int) -> Tuple[Tensor, Tensor]:
    """Mirror of noosura_warp_top4_kernel: merge a bone tile into the running Top-4 (value desc, lower index on ties)."""
    num_vertices, num_cols = values.shape
    tile_idx = torch.arange(start, start + num_cols, dtype=torch.int64, device=values.device)
    all_val = torch.cat([top_val, values], dim=1)
    all_idx = torch.cat([top_idx, tile_idx[None, :].expand(num_vertices, num_cols)], dim=1)
    order = torch.sort(all_val, dim=1, descending=True, stable=True).indices[:, :TOPK]
    return all_idx.gather(1, order), all_val.gather(1, order)


def _finalize_top4(top_idx: Tensor, top_val: Tensor, nearest_idx: Tensor) -> Tuple[Tensor, Tensor]:
    """Mirror of noosura_finalize_kernel: residual-closed normalization; empty rows bind to the nearest bone."""
    valid = (top_idx >= 0) & (top_val > 0.0)
    value = torch.where(valid, top_val, torch.zeros_like(top_val))
    index = torch.where(valid, top_idx, torch.zeros_like(top_idx))
    total = ((value[:, 0] + value[:, 1]) + value[:, 2]) + value[:, 3]
    ok = total > _SUM_EPS
    safe_total = torch.where(ok, total, torch.ones_like(total))
    w1 = value[:, 1] / safe_total
    w2 = value[:, 2] / safe_total
    w3 = value[:, 3] / safe_total
    w0 = 1.0 - ((w1 + w2) + w3)
    weights = torch.stack([w0, w1, w2, w3], dim=1)
    index = torch.where(weights > 0.0, index, torch.zeros_like(index))

    fallback_weights = torch.zeros_like(weights)
    fallback_weights[:, 0] = 1.0
    fallback_index = torch.zeros_like(index)
    fallback_index[:, 0] = nearest_idx
    weights = torch.where(ok[:, None], weights, fallback_weights)
    index = torch.where(ok[:, None], index, fallback_index)
    return index, weights


def _torch_skinning(
    verts: Tensor,
    heads: Tensor,
    tails: Tensor,
    radius: Tensor,
    muscles: _MuscleSet,
    lap: CotangentLaplacian,
    row_index: Tensor,
    edge_length: Tensor,
    falloff_power: float,
    geodesic_blend: float,
    seed_tolerance: float,
    diffusion_time: float,
    muscle_gain: float,
    geodesic_iters: int,
    jacobi_iters: int,
    bone_chunk: int,
) -> Tuple[Tensor, Tensor]:
    """PyTorch mirror of noosura_skinning_launch: same stages, operation order and float32 arithmetic."""
    device = verts.device
    num_vertices, num_bones = verts.shape[0], heads.shape[0]
    col_index = lap.col_idx
    nnz = lap.num_nonzeros
    use_geodesic = geodesic_blend > 0.0 and geodesic_iters > 0 and nnz > 0
    use_jacobi = jacobi_iters > 0 and diffusion_time > 0.0 and nnz > 0

    weight_sum = torch.zeros(num_vertices, dtype=torch.float32, device=device).index_add_(0, row_index, lap.weights)
    inv_diag = 1.0 / (lap.mass + diffusion_time * weight_sum)
    force, inv_two_r2 = _hill_muscle_gain(muscles.origins, muscles.insertions, muscles.params)
    nearest_idx, nearest_dist = _nearest_bone(verts, heads, tails, bone_chunk)

    top_idx = torch.full((num_vertices, TOPK), -1, dtype=torch.int64, device=device)
    top_val = torch.full((num_vertices, TOPK), _INVALID_VALUE, dtype=torch.float32, device=device)
    blend = torch.tensor(geodesic_blend, dtype=torch.float32, device=device)
    for start in range(0, num_bones, bone_chunk):
        stop = min(start + bone_chunk, num_bones)
        d_euclid = torch.sqrt(_point_segment_sq(verts, heads[start:stop], tails[start:stop]))
        d_geo = None
        if use_geodesic:
            d_geo = _geodesic_relax(
                d_euclid, nearest_idx, nearest_dist, start, row_index, col_index, edge_length,
                geodesic_iters, seed_tolerance,
            )
        affinity = _fused_affinity(
            verts, d_euclid, d_geo, radius[start:stop], muscles, force, inv_two_r2, start, blend,
            falloff_power, muscle_gain,
        )
        if use_jacobi:
            affinity = _jacobi_heat_diffusion(
                affinity, row_index, col_index, lap.weights, lap.mass, inv_diag, diffusion_time, jacobi_iters
            )
        top_idx, top_val = _merge_top4(top_idx, top_val, affinity, start)
    return _finalize_top4(top_idx, top_val, nearest_idx)


def noosura_cuda_skinning(
    vertices: Tensor,
    faces: Optional[Tensor],
    bone_heads: Tensor,
    bone_tails: Tensor,
    *,
    bone_radius: Union[Tensor, float, None] = None,
    muscle_origins: Optional[Tensor] = None,
    muscle_insertions: Optional[Tensor] = None,
    muscle_params: Optional[Tensor] = None,
    muscle_bone: Optional[Tensor] = None,
    laplacian: Optional[CotangentLaplacian] = None,
    falloff_power: float = 4.0,
    geodesic_blend: float = 1.0,
    geodesic_iters: int = 128,
    seed_tolerance: float = 1.05,
    heat_time_scale: float = 4.0,
    jacobi_iters: int = 32,
    muscle_gain: float = 1.0,
    bone_chunk: Optional[int] = None,
    force_fallback: bool = False,
) -> SkinningWeights:
    """Top-4 skinning weights from fused bone/Hill-muscle affinity, cotangent heat diffusion and normalization (float32, non-differentiable)."""
    verts = _as_float_matrix(vertices, 3, "vertices")
    device = verts.device
    heads = _as_float_matrix(bone_heads, 3, "bone_heads", device)
    tails = _as_float_matrix(bone_tails, 3, "bone_tails", device)
    num_vertices, num_bones = verts.shape[0], heads.shape[0]
    if num_bones == 0 or tails.shape[0] != num_bones:
        raise ValueError("bone_heads and bone_tails must share a non-zero leading dimension")
    _validate_hyper(
        falloff_power, geodesic_blend, seed_tolerance, heat_time_scale, muscle_gain, geodesic_iters, jacobi_iters
    )

    use_native = _NATIVE is not None and device.type == "cuda" and not force_fallback
    backend = "cuda_native" if use_native else f"torch_{device.type}"
    if num_vertices == 0:
        return SkinningWeights(
            torch.zeros((0, TOPK), dtype=torch.int64, device=device),
            torch.zeros((0, TOPK), dtype=torch.float32, device=device),
            backend,
        )

    radius = _prepare_bone_radius(bone_radius, verts, num_bones)
    muscles = _prepare_muscles(muscle_origins, muscle_insertions, muscle_params, muscle_bone, num_bones, device)
    lap = build_cotangent_laplacian(verts, faces) if laplacian is None else laplacian.to(device)
    if lap.num_vertices != num_vertices:
        raise ValueError("laplacian was built for a different vertex count")
    nnz = lap.num_nonzeros
    num_muscles = int(muscles.origins.shape[0])

    # Shared pre-dispatch scalars, rounded to float32 so both backends consume identical values.
    row_index = lap.row_index()
    edge_vec = verts[lap.col_idx] - verts[row_index]
    edge_length = torch.sqrt((edge_vec * edge_vec).sum(dim=1))
    mean_edge = float(edge_length.mean()) if nnz > 0 else 0.0
    diffusion_time = _f32(float(heat_time_scale) * mean_edge * mean_edge)
    if not math.isfinite(diffusion_time):
        raise ValueError("heat_time_scale * mean_edge_length^2 overflows float32")
    blend = _f32(geodesic_blend) if nnz > 0 else 0.0
    power = _f32(falloff_power)
    tolerance = _f32(seed_tolerance)
    gain = _f32(muscle_gain)
    geo_iters = int(geodesic_iters) if blend > 0.0 else 0
    jac_iters = int(jacobi_iters) if (diffusion_time > 0.0 and nnz > 0) else 0

    if use_native:
        if max(num_vertices, num_bones, num_muscles, nnz) >= _INT32_MAX:
            raise ValueError("problem size exceeds the int32 indexing range of the CUDA kernels")
        chunk = _negotiate_bone_chunk(device, num_bones, 3 * num_vertices, bone_chunk)
        try:
            indices, weights = _NATIVE.noosura_cuda_skinning(
                verts, heads, tails, radius,
                muscles.origins, muscles.insertions, muscles.params, muscles.ptr.to(torch.int32),
                lap.row_ptr.to(torch.int32), lap.col_idx.to(torch.int32), lap.weights, lap.mass,
                power, blend, tolerance, diffusion_time, gain,
                geo_iters, jac_iters, chunk,
            )
        finally:
            torch.cuda.empty_cache()
        return SkinningWeights(indices, weights, backend)

    floats_per_bone = 16 * num_vertices + 4 * nnz + 4 * num_muscles + 16
    chunk = _negotiate_bone_chunk(device, num_bones, floats_per_bone, bone_chunk)
    try:
        indices, weights = _torch_skinning(
            verts, heads, tails, radius, muscles, lap, row_index, edge_length,
            power, blend, tolerance, diffusion_time, gain, geo_iters, jac_iters, chunk,
        )
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return SkinningWeights(indices, weights, backend)
