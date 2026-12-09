"""Fused Triton kernels for O(N) sheaf-Laplacian diffusion and DEC Hodge-star flux updates with identical PyTorch fallbacks."""

import sys
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORT_ERROR: Optional[str] = None
except Exception as _import_exc:
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR = f"{type(_import_exc).__name__}: {_import_exc}"

_MIN_FREE_VRAM_BYTES = 8 * 1024 ** 3
_INT32_SAFE_LIMIT = 2 ** 31 - 65536
_BLOCK = 256
_PARITY_ATOL = 1e-4
_KERNELS_READY = False
_KERNEL_DEFINE_ERROR: Optional[str] = None

if triton is not None:
    try:

        @triton.jit
        def _sheaf_coboundary_kernel(
            x_ptr, src_ptr, dst_ptr, fs_ptr, fd_ptr, w_ptr, r_ptr, n_lanes,
            D: tl.constexpr, DE: tl.constexpr, BLOCK: tl.constexpr,
        ):
            """Fused gather + restrict + weight: r[e,i] = w[e] * sum_j (Fd[e,i,j] x[dst,j] - Fs[e,i,j] x[src,j])."""
            pid = tl.program_id(0)
            lane = pid * BLOCK + tl.arange(0, BLOCK)
            mask = lane < n_lanes
            e = lane // DE
            i = lane % DE
            u = tl.load(src_ptr + e, mask=mask, other=0)
            v = tl.load(dst_ptr + e, mask=mask, other=0)
            row = e * (DE * D) + i * D
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for j in range(D):
                f_d = tl.load(fd_ptr + row + j, mask=mask, other=0.0)
                f_s = tl.load(fs_ptr + row + j, mask=mask, other=0.0)
                x_d = tl.load(x_ptr + v * D + j, mask=mask, other=0.0)
                x_s = tl.load(x_ptr + u * D + j, mask=mask, other=0.0)
                acc += f_d * x_d - f_s * x_s
            w = tl.load(w_ptr + e, mask=mask, other=0.0)
            tl.store(r_ptr + lane, acc * w, mask=mask)

        @triton.jit
        def _sheaf_adjoint_scatter_kernel(
            out_ptr, src_ptr, dst_ptr, fs_ptr, fd_ptr, r_ptr, n_lanes,
            D: tl.constexpr, DE: tl.constexpr, BLOCK: tl.constexpr,
        ):
            """Fused adjoint + atomic scatter: out[src] += Fs^T r, out[dst] -= Fd^T r (i.e. out -= delta^T r)."""
            pid = tl.program_id(0)
            lane = pid * BLOCK + tl.arange(0, BLOCK)
            mask = lane < n_lanes
            e = lane // D
            j = lane % D
            u = tl.load(src_ptr + e, mask=mask, other=0)
            v = tl.load(dst_ptr + e, mask=mask, other=0)
            base = e * (DE * D) + j
            acc_s = tl.zeros([BLOCK], dtype=tl.float32)
            acc_d = tl.zeros([BLOCK], dtype=tl.float32)
            for i in range(DE):
                r = tl.load(r_ptr + e * DE + i, mask=mask, other=0.0)
                acc_s += tl.load(fs_ptr + base + i * D, mask=mask, other=0.0) * r
                acc_d += tl.load(fd_ptr + base + i * D, mask=mask, other=0.0) * r
            tl.atomic_add(out_ptr + u * D + j, acc_s, mask=mask)
            tl.atomic_add(out_ptr + v * D + j, -acc_d, mask=mask)

        @triton.jit
        def _dec_flux_update_kernel(
            u_ptr, out_ptr, flux_ptr, src_ptr, dst_ptr, coef_ptr, scale_ptr, n_lanes,
            C: tl.constexpr, BLOCK: tl.constexpr,
        ):
            """Fused d0 gather + Hodge star1 flux + d0^T atomic scatter scaled by dt * star0^-1."""
            pid = tl.program_id(0)
            lane = pid * BLOCK + tl.arange(0, BLOCK)
            mask = lane < n_lanes
            e = lane // C
            c = lane % C
            a = tl.load(src_ptr + e, mask=mask, other=0)
            b = tl.load(dst_ptr + e, mask=mask, other=0)
            u_b = tl.load(u_ptr + b * C + c, mask=mask, other=0.0)
            u_a = tl.load(u_ptr + a * C + c, mask=mask, other=0.0)
            q = tl.load(coef_ptr + e, mask=mask, other=0.0) * (u_b - u_a)
            tl.store(flux_ptr + lane, -q, mask=mask)
            s_a = tl.load(scale_ptr + a, mask=mask, other=0.0)
            s_b = tl.load(scale_ptr + b, mask=mask, other=0.0)
            tl.atomic_add(out_ptr + a * C + c, s_a * q, mask=mask)
            tl.atomic_add(out_ptr + b * C + c, -(s_b * q), mask=mask)

        _KERNELS_READY = True
    except Exception as _define_exc:
        _KERNEL_DEFINE_ERROR = f"{type(_define_exc).__name__}: {_define_exc}"


@dataclass
class _TritonState:
    """Process-wide Triton backend state: certification verdict, disable reason and launch counters."""

    certified: Optional[bool] = None
    disabled_reason: Optional[str] = None
    parity_error: Optional[float] = None
    launches: int = 0
    last_backend: str = "torch"
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


_STATE = _TritonState()


def _triton_block_reason() -> Optional[str]:
    """Return why the Triton backend cannot run, or None when it is usable."""
    if triton is None:
        return f"triton import failed ({_TRITON_IMPORT_ERROR})"
    if not _KERNELS_READY:
        return f"kernel definition failed ({_KERNEL_DEFINE_ERROR})"
    if not sys.platform.startswith("linux"):
        return f"unsupported platform '{sys.platform}'"
    if not torch.cuda.is_available():
        return "CUDA unavailable"
    return _STATE.disabled_reason


def is_triton_available() -> bool:
    """True when fused Triton kernels can be launched on this host."""
    return _triton_block_reason() is None


def triton_status() -> Dict[str, object]:
    """Structured diagnostic snapshot of the Triton backend."""
    return {
        "imported": triton is not None,
        "version": getattr(triton, "__version__", None) if triton is not None else None,
        "kernels_ready": _KERNELS_READY,
        "platform": sys.platform,
        "cuda": torch.cuda.is_available(),
        "available": is_triton_available(),
        "certified": _STATE.certified,
        "parity_error": _STATE.parity_error,
        "block_reason": _triton_block_reason(),
        "launches": _STATE.launches,
        "last_backend": _STATE.last_backend,
    }


def last_backend() -> str:
    """Backend ('triton' or 'torch') used by the most recent kernel dispatch."""
    return _STATE.last_backend


def release_vram(device: Union[torch.device, str, None] = None) -> None:
    """Return cached CUDA blocks to the driver after a job (no-op on CPU)."""
    if torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda"):
        torch.cuda.empty_cache()


def _edge_chunk(num_edges: int, device: torch.device) -> int:
    """VRAM guard: shrink the fallback edge chunk when free VRAM drops below 8 GB."""
    if num_edges <= 0:
        return 1
    if device.type != "cuda":
        return num_edges
    try:
        free_bytes, _total = torch.cuda.mem_get_info(device)
    except Exception:
        return num_edges
    if free_bytes >= _MIN_FREE_VRAM_BYTES:
        return num_edges
    fraction = max(float(free_bytes) / float(_MIN_FREE_VRAM_BYTES), 1.0 / 64.0)
    return max(min(num_edges, 4096), int(num_edges * fraction))


def _torch_sheaf_axpy(base, x, src, dst, fs, fd, w_alpha, chunk: int) -> torch.Tensor:
    """Vectorized reference: base - delta^T (w_alpha * delta x), chunked over edges."""
    out = base.clone()
    num_edges = src.shape[0]
    for lo in range(0, num_edges, max(chunk, 1)):
        hi = min(lo + max(chunk, 1), num_edges)
        s, d = src[lo:hi], dst[lo:hi]
        fs_c, fd_c = fs[lo:hi], fd[lo:hi]
        r = torch.einsum("eij,ej->ei", fd_c, x[d]) - torch.einsum("eij,ej->ei", fs_c, x[s])
        r = r * w_alpha[lo:hi].unsqueeze(-1)
        out.index_add_(0, s, torch.einsum("eij,ei->ej", fs_c, r))
        out.index_add_(0, d, -torch.einsum("eij,ei->ej", fd_c, r))
    return out


def _triton_sheaf_axpy(base, x, src, dst, fs, fd, w_alpha) -> torch.Tensor:
    """Two fused Triton launches computing base - delta^T (w_alpha * delta x)."""
    num_edges, de, d = fs.shape
    out = base.detach().clone(memory_format=torch.contiguous_format)
    r = torch.empty(num_edges * de, device=x.device, dtype=torch.float32)
    x_c, fs_c, fd_c, w_c = x.detach().contiguous(), fs.contiguous(), fd.contiguous(), w_alpha.contiguous()
    n1, n2 = num_edges * de, num_edges * d
    _sheaf_coboundary_kernel[(triton.cdiv(n1, _BLOCK),)](
        x_c, src, dst, fs_c, fd_c, w_c, r, n1, D=d, DE=de, BLOCK=_BLOCK
    )
    _sheaf_adjoint_scatter_kernel[(triton.cdiv(n2, _BLOCK),)](
        out, src, dst, fs_c, fd_c, r, n2, D=d, DE=de, BLOCK=_BLOCK
    )
    return out


def _torch_dec_update(base, u, src, dst, coef, scale, chunk: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized reference: flux = -coef * d0 u and out = base + scale * d0^T flux, chunked over edges."""
    out = base.clone()
    num_edges = src.shape[0]
    fluxes: List[torch.Tensor] = []
    for lo in range(0, num_edges, max(chunk, 1)):
        hi = min(lo + max(chunk, 1), num_edges)
        a, b = src[lo:hi], dst[lo:hi]
        q = coef[lo:hi].unsqueeze(-1) * (u[b] - u[a])
        fluxes.append(-q)
        out.index_add_(0, a, scale[a].unsqueeze(-1) * q)
        out.index_add_(0, b, -(scale[b].unsqueeze(-1) * q))
    flux = torch.cat(fluxes, dim=0) if fluxes else u.new_zeros((0, u.shape[1]))
    return out, flux


def _triton_dec_update(base, u, src, dst, coef, scale) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single fused Triton launch for the DEC Hodge-star flux update."""
    num_edges, channels = src.shape[0], u.shape[1]
    out = base.detach().clone(memory_format=torch.contiguous_format)
    flux = torch.empty((num_edges, channels), device=u.device, dtype=torch.float32)
    n = num_edges * channels
    _dec_flux_update_kernel[(triton.cdiv(n, _BLOCK),)](
        u.detach().contiguous(), out, flux, src, dst, coef.contiguous(), scale.contiguous(), n,
        C=channels, BLOCK=_BLOCK,
    )
    return out, flux


def _parity_probe(device: torch.device) -> float:
    """Max abs deviation between Triton kernels and the PyTorch reference on a seeded random problem."""
    gen = torch.Generator(device="cpu").manual_seed(20261207)
    n, e, d, de, c = 37, 301, 3, 2, 5
    src = torch.randint(0, n, (e,), generator=gen).to(device)
    dst = torch.randint(0, n, (e,), generator=gen).to(device)
    fs = torch.randn(e, de, d, generator=gen).to(device)
    fd = torch.randn(e, de, d, generator=gen).to(device)
    w = (0.05 * torch.rand(e, generator=gen)).to(device)
    x = torch.randn(n, d, generator=gen).to(device)
    u = torch.randn(n, c, generator=gen).to(device)
    scale = (0.01 * (torch.rand(n, generator=gen) + 0.5)).to(device)
    ref_x = _torch_sheaf_axpy(x, x, src, dst, fs, fd, w, e)
    got_x = _triton_sheaf_axpy(x, x, src, dst, fs, fd, w)
    ref_u, ref_q = _torch_dec_update(u, u, src, dst, w, scale, e)
    got_u, got_q = _triton_dec_update(u, u, src, dst, w, scale)
    torch.cuda.synchronize(device)
    errors = [(ref_x - got_x), (ref_u - got_u), (ref_q - got_q)]
    return max(float(err.abs().max().item()) for err in errors)


def _certify(device: torch.device) -> bool:
    """One-time proof-carrying gate: Triton is enabled only if it reproduces the PyTorch reference."""
    with _STATE.lock:
        if _STATE.certified is None:
            try:
                err = _parity_probe(device)
                _STATE.parity_error = err
                _STATE.certified = bool(err <= _PARITY_ATOL)
                if not _STATE.certified:
                    _STATE.disabled_reason = f"parity probe failed (max abs err {err:.3e})"
            except Exception as exc:
                _STATE.certified = False
                _STATE.disabled_reason = f"parity probe raised {type(exc).__name__}: {exc}"
        return bool(_STATE.certified)


def _use_triton(force_fallback: bool, tensors: Sequence[Optional[torch.Tensor]], max_offset: int) -> bool:
    """Decide whether a dispatch may run on the Triton backend (CUDA float32, no autograd, int32-safe)."""
    if force_fallback or _triton_block_reason() is not None:
        return False
    if max_offset <= 0 or max_offset >= _INT32_SAFE_LIMIT:
        return False
    live = [t for t in tensors if t is not None]
    for t in live:
        if not t.is_cuda:
            return False
        if t.is_floating_point() and t.dtype != torch.float32:
            return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in live):
        return False
    return _certify(live[0].device)


def _dispatch(use_triton: bool, triton_fn: Callable[[], object], torch_fn: Callable[[], object]):
    """Run the Triton launch when permitted, permanently degrading to PyTorch on any launch failure."""
    if use_triton:
        try:
            result = triton_fn()
            _STATE.launches += 1
            _STATE.last_backend = "triton"
            return result
        except Exception as exc:
            _STATE.disabled_reason = f"launch raised {type(exc).__name__}: {exc}"
    _STATE.last_backend = "torch"
    return torch_fn()


def _as_index(values, device: torch.device) -> torch.Tensor:
    """Normalize an index array to a contiguous 1-D int64 tensor on device."""
    return torch.as_tensor(values).to(device=device, dtype=torch.int64).reshape(-1).contiguous()


@dataclass(frozen=True)
class SheafStructure:
    """Cellular sheaf on a graph: restriction maps F_src, F_dst in R^{E x DE x D} plus non-negative edge weights."""

    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    restrict_src: torch.Tensor
    restrict_dst: torch.Tensor
    edge_weight: torch.Tensor
    num_nodes: int

    def __post_init__(self) -> None:
        if self.edge_src.dim() != 1 or self.edge_dst.shape != self.edge_src.shape:
            raise ValueError("edge_src and edge_dst must be 1-D tensors of equal length")
        num_edges = self.edge_src.shape[0]
        if self.restrict_src.dim() != 3 or self.restrict_src.shape[0] != num_edges:
            raise ValueError("restrict_src must have shape [E, DE, D]")
        if self.restrict_dst.shape != self.restrict_src.shape:
            raise ValueError("restrict_dst must match restrict_src shape [E, DE, D]")
        if tuple(self.edge_weight.shape) != (num_edges,):
            raise ValueError("edge_weight must have shape [E]")
        if self.num_nodes < 0:
            raise ValueError("num_nodes must be non-negative")
        if num_edges > 0:
            lo = int(torch.minimum(self.edge_src.min(), self.edge_dst.min()))
            hi = int(torch.maximum(self.edge_src.max(), self.edge_dst.max()))
            if lo < 0 or hi >= self.num_nodes:
                raise ValueError(f"edge indices must lie in [0, {self.num_nodes}), got [{lo}, {hi}]")

    @property
    def num_edges(self) -> int:
        """Number of edges E."""
        return int(self.edge_src.shape[0])

    @property
    def edge_stalk_dim(self) -> int:
        """Edge stalk dimension DE."""
        return int(self.restrict_src.shape[1])

    @property
    def stalk_dim(self) -> int:
        """Node stalk dimension D."""
        return int(self.restrict_src.shape[2])

    @property
    def device(self) -> torch.device:
        """Device holding the sheaf tensors."""
        return self.restrict_src.device

    def to(self, device=None, dtype: Optional[torch.dtype] = None) -> "SheafStructure":
        """Move the sheaf to a device and/or floating dtype."""
        return SheafStructure(
            self.edge_src.to(device=device),
            self.edge_dst.to(device=device),
            self.restrict_src.to(device=device, dtype=dtype),
            self.restrict_dst.to(device=device, dtype=dtype),
            self.edge_weight.to(device=device, dtype=dtype),
            self.num_nodes,
        )


def make_sheaf(edge_src, edge_dst, restrict_src, restrict_dst, num_nodes: int, edge_weight=None) -> SheafStructure:
    """Validate and normalize raw arrays into a SheafStructure."""
    fs = torch.as_tensor(restrict_src)
    if not fs.is_floating_point():
        fs = fs.to(torch.float32)
    fs = fs.contiguous()
    fd = torch.as_tensor(restrict_dst).to(device=fs.device, dtype=fs.dtype).contiguous()
    src = _as_index(edge_src, fs.device)
    dst = _as_index(edge_dst, fs.device)
    if edge_weight is None:
        weight = torch.ones(src.shape[0], device=fs.device, dtype=fs.dtype)
    else:
        weight = torch.as_tensor(edge_weight).to(device=fs.device, dtype=fs.dtype).reshape(-1).contiguous()
    return SheafStructure(src, dst, fs, fd, weight, int(num_nodes))


def build_constant_sheaf(
    edge_src, edge_dst, num_nodes: int, stalk_dim: int, edge_weight=None,
    dtype: torch.dtype = torch.float32, device=None,
) -> SheafStructure:
    """Constant sheaf (identity restrictions): its Laplacian is the graph Laplacian tensor I_D."""
    target = torch.device(device) if device is not None else torch.as_tensor(edge_src).device
    num_edges = int(torch.as_tensor(edge_src).numel())
    eye = torch.eye(stalk_dim, dtype=dtype, device=target).expand(num_edges, stalk_dim, stalk_dim).contiguous()
    return make_sheaf(edge_src, edge_dst, eye, eye.clone(), num_nodes, edge_weight)


def build_connection_sheaf(edge_src, edge_dst, num_nodes: int, transport, edge_weight=None) -> SheafStructure:
    """Connection sheaf: F_src = transport O_e in R^{E x D x D}, F_dst = I (gauge parallel transport src -> dst)."""
    fs = torch.as_tensor(transport)
    if not fs.is_floating_point():
        fs = fs.to(torch.float32)
    if fs.dim() != 3 or fs.shape[1] != fs.shape[2]:
        raise ValueError("transport must have shape [E, D, D]")
    eye = torch.eye(fs.shape[1], dtype=fs.dtype, device=fs.device).expand_as(fs).contiguous()
    return make_sheaf(edge_src, edge_dst, fs, eye, num_nodes, edge_weight)


def _check_field(x: torch.Tensor, sheaf: SheafStructure) -> None:
    """Validate a 0-cochain x in R^{N x D} against the sheaf."""
    if x.dim() != 2 or tuple(x.shape) != (sheaf.num_nodes, sheaf.stalk_dim):
        raise ValueError(f"x must have shape [{sheaf.num_nodes}, {sheaf.stalk_dim}], got {tuple(x.shape)}")
    if x.device != sheaf.device:
        raise ValueError(f"x on {x.device} but sheaf on {sheaf.device}")
    if not x.is_floating_point():
        raise ValueError("x must be a floating-point tensor")


def _sheaf_axpy(base: torch.Tensor, x: torch.Tensor, sheaf: SheafStructure, alpha, force_fallback: bool) -> torch.Tensor:
    """Backend-dispatched base - alpha * L_F x with L_F = delta^T W delta."""
    _check_field(x, sheaf)
    fs = sheaf.restrict_src.to(x.dtype)
    fd = sheaf.restrict_dst.to(x.dtype)
    w_alpha = sheaf.edge_weight.to(x.dtype) * alpha
    src, dst = sheaf.edge_src, sheaf.edge_dst
    num_edges, de, d = fs.shape
    use = _use_triton(force_fallback, (base, x, fs, fd, w_alpha), num_edges * de * d)
    return _dispatch(
        use,
        lambda: _triton_sheaf_axpy(base, x, src, dst, fs, fd, w_alpha),
        lambda: _torch_sheaf_axpy(base, x, src, dst, fs, fd, w_alpha, _edge_chunk(num_edges, x.device)),
    )


def sheaf_coboundary(x: torch.Tensor, sheaf: SheafStructure) -> torch.Tensor:
    """Coboundary (delta x)_e = F_dst x_dst - F_src x_src, shape [E, DE]."""
    _check_field(x, sheaf)
    fs = sheaf.restrict_src.to(x.dtype)
    fd = sheaf.restrict_dst.to(x.dtype)
    return torch.einsum("eij,ej->ei", fd, x[sheaf.edge_dst]) - torch.einsum("eij,ej->ei", fs, x[sheaf.edge_src])


def sheaf_laplacian_apply(x: torch.Tensor, sheaf: SheafStructure, *, force_fallback: bool = False) -> torch.Tensor:
    """Apply the sheaf Laplacian L_F x = delta^T W delta x in O(E * DE * D)."""
    return _sheaf_axpy(torch.zeros_like(x), x, sheaf, -1.0, force_fallback)


def sheaf_diffusion_step(x: torch.Tensor, sheaf: SheafStructure, alpha, *, force_fallback: bool = False) -> torch.Tensor:
    """One explicit sheaf heat step x - alpha * L_F x."""
    return _sheaf_axpy(x, x, sheaf, alpha, force_fallback)


def sheaf_dirichlet_energy(x: torch.Tensor, sheaf: SheafStructure) -> torch.Tensor:
    """Lyapunov functional V(x) = 0.5 * sum_e w_e |(delta x)_e|^2 = 0.5 x^T L_F x."""
    r = sheaf_coboundary(x, sheaf)
    return 0.5 * (sheaf.edge_weight.to(x.dtype).unsqueeze(-1) * r.square()).sum()


def sheaf_spectral_bound(sheaf: SheafStructure) -> float:
    """Block-Gershgorin upper bound on lambda_max(L_F)."""
    if sheaf.num_edges == 0 or sheaf.num_nodes == 0:
        return 0.0
    ns = sheaf.restrict_src.detach().to(torch.float64).flatten(1).norm(dim=1)
    nd = sheaf.restrict_dst.detach().to(torch.float64).flatten(1).norm(dim=1)
    w = sheaf.edge_weight.detach().to(torch.float64).abs()
    row = torch.zeros(sheaf.num_nodes, dtype=torch.float64, device=sheaf.device)
    row.index_add_(0, sheaf.edge_src, w * ns * (ns + nd))
    row.index_add_(0, sheaf.edge_dst, w * nd * (ns + nd))
    return float(row.max().item())


def sheaf_stable_step(sheaf: SheafStructure, safety: float = 1.0) -> float:
    """Step alpha = safety / lambda_bound guaranteeing dV/dt <= 0 for safety in (0, 1]."""
    bound = sheaf_spectral_bound(sheaf)
    return float(safety) / bound if bound > 0.0 else float(safety)


def sheaf_diffusion(
    x: torch.Tensor, sheaf: SheafStructure, *, alpha=None, steps: int = 1, force_fallback: bool = False
) -> torch.Tensor:
    """Run `steps` explicit sheaf-diffusion iterations (alpha=None selects the certified stable step)."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    step = sheaf_stable_step(sheaf) if alpha is None else alpha
    out = x
    for _ in range(int(steps)):
        out = _sheaf_axpy(out, out, sheaf, step, force_fallback)
    release_vram(x.device)
    return out


@dataclass(frozen=True)
class DECOperators:
    """DEC operators on a triangle mesh: d0 edge incidence, diagonal Hodge star1 (cotan) and star0 (dual area)."""

    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    star1: torch.Tensor
    star0: torch.Tensor

    def __post_init__(self) -> None:
        if self.edge_src.dim() != 1 or self.edge_dst.shape != self.edge_src.shape:
            raise ValueError("edge_src and edge_dst must be 1-D tensors of equal length")
        if self.star1.shape != self.edge_src.shape:
            raise ValueError("star1 must have shape [E]")
        if self.star0.dim() != 1:
            raise ValueError("star0 must have shape [V]")
        if self.edge_src.shape[0] > 0:
            lo = int(torch.minimum(self.edge_src.min(), self.edge_dst.min()))
            hi = int(torch.maximum(self.edge_src.max(), self.edge_dst.max()))
            if lo < 0 or hi >= self.star0.shape[0]:
                raise ValueError(f"edge indices must lie in [0, {self.star0.shape[0]}), got [{lo}, {hi}]")

    @property
    def num_vertices(self) -> int:
        """Number of vertices V."""
        return int(self.star0.shape[0])

    @property
    def num_edges(self) -> int:
        """Number of unique edges E."""
        return int(self.edge_src.shape[0])

    @property
    def device(self) -> torch.device:
        """Device holding the operator tensors."""
        return self.star0.device

    @property
    def inv_star0(self) -> torch.Tensor:
        """Inverse dual-cell areas star0^-1, zero on isolated (zero-area) vertices."""
        tiny = torch.finfo(self.star0.dtype).tiny
        safe = self.star0.clamp_min(tiny)
        return torch.where(self.star0 > tiny, 1.0 / safe, torch.zeros_like(self.star0))

    def to(self, device=None, dtype: Optional[torch.dtype] = None) -> "DECOperators":
        """Move the operators to a device and/or floating dtype."""
        return DECOperators(
            self.edge_src.to(device=device),
            self.edge_dst.to(device=device),
            self.star1.to(device=device, dtype=dtype),
            self.star0.to(device=device, dtype=dtype),
        )


def build_dec_operators(vertices, faces, *, eps: float = 1e-12) -> DECOperators:
    """Assemble unique edges, cotan Hodge star1 and barycentric dual-area star0 from a triangle mesh."""
    verts = torch.as_tensor(vertices)
    out_dtype = verts.dtype if verts.is_floating_point() else torch.float32
    tri = torch.as_tensor(faces).to(device=verts.device, dtype=torch.int64)
    if verts.dim() != 2 or verts.shape[1] not in (2, 3):
        raise ValueError("vertices must have shape [V, 2] or [V, 3]")
    if tri.dim() != 2 or tri.shape[1] != 3:
        raise ValueError("faces must have shape [F, 3]")
    p = verts.to(torch.float64)
    if p.shape[1] == 2:
        p = torch.cat([p, p.new_zeros((p.shape[0], 1))], dim=1)
    n_v = int(p.shape[0])
    if tri.numel() > 0 and (int(tri.min()) < 0 or int(tri.max()) >= n_v):
        raise ValueError("faces reference vertices outside [0, V)")
    i, j, k = tri[:, 0], tri[:, 1], tri[:, 2]
    pi, pj, pk = p[i], p[j], p[k]
    twice_area = torch.linalg.cross(pj - pi, pk - pi, dim=-1).norm(dim=-1)
    valid = twice_area > eps
    denom = twice_area.clamp_min(eps)
    zero = torch.zeros_like(twice_area)
    cot_i = torch.where(valid, ((pj - pi) * (pk - pi)).sum(-1) / denom, zero)
    cot_j = torch.where(valid, ((pk - pj) * (pi - pj)).sum(-1) / denom, zero)
    cot_k = torch.where(valid, ((pi - pk) * (pj - pk)).sum(-1) / denom, zero)
    half_a = torch.cat([j, k, i])
    half_b = torch.cat([k, i, j])
    half_w = 0.5 * torch.cat([cot_i, cot_j, cot_k])
    stride = max(n_v, 1)
    key, inverse = torch.unique(
        torch.minimum(half_a, half_b) * stride + torch.maximum(half_a, half_b), return_inverse=True
    )
    star1 = torch.zeros(key.shape[0], dtype=torch.float64, device=p.device).index_add(0, inverse, half_w)
    corner_area = (twice_area / 6.0).repeat(3)
    star0 = torch.zeros(n_v, dtype=torch.float64, device=p.device).index_add(0, torch.cat([i, j, k]), corner_area)
    edge_src = torch.div(key, stride, rounding_mode="floor")
    edge_dst = key - edge_src * stride
    return DECOperators(edge_src, edge_dst, star1.to(out_dtype), star0.to(out_dtype))


def _dec_coef(dec: DECOperators, conductivity, dtype: torch.dtype) -> torch.Tensor:
    """Fused edge coefficient kappa_e * star1_e."""
    coef = dec.star1.to(dtype)
    if conductivity is None:
        return coef
    kappa = torch.as_tensor(conductivity, dtype=dtype, device=coef.device)
    if kappa.dim() > 0 and tuple(kappa.shape) != tuple(coef.shape):
        raise ValueError("conductivity must be a scalar or have shape [E]")
    return coef * kappa


def _dec_field(u: torch.Tensor, dec: DECOperators) -> torch.Tensor:
    """Validate a 0-form u in R^{V} or R^{V x C} and return it as [V, C]."""
    if u.dim() not in (1, 2) or u.shape[0] != dec.num_vertices:
        raise ValueError(f"u must have shape [{dec.num_vertices}] or [{dec.num_vertices}, C], got {tuple(u.shape)}")
    if u.device != dec.device:
        raise ValueError(f"u on {u.device} but DEC operators on {dec.device}")
    if not u.is_floating_point():
        raise ValueError("u must be a floating-point tensor")
    return u.unsqueeze(-1) if u.dim() == 1 else u


def dec_stable_timestep(dec: DECOperators, conductivity=None, safety: float = 1.0) -> float:
    """Explicit-Euler dt = safety / max_v(sum_e |kappa star1| / star0) guaranteeing dV/dt <= 0 for safety in (0, 1]."""
    if dec.num_edges == 0 or dec.num_vertices == 0:
        return float(safety)
    coef = _dec_coef(dec, conductivity, torch.float64).detach().abs()
    degree = torch.zeros(dec.num_vertices, dtype=torch.float64, device=dec.device)
    degree.index_add_(0, dec.edge_src, coef)
    degree.index_add_(0, dec.edge_dst, coef)
    rate = float((degree * dec.inv_star0.detach().to(torch.float64)).max().item())
    return float(safety) / rate if rate > 0.0 else float(safety)


def dec_dirichlet_energy(u: torch.Tensor, dec: DECOperators, conductivity=None) -> torch.Tensor:
    """Lyapunov functional V(u) = 0.5 * sum_e kappa_e star1_e (d0 u)_e^2."""
    u2 = _dec_field(u, dec)
    coef = _dec_coef(dec, conductivity, u.dtype)
    return 0.5 * (coef.unsqueeze(-1) * (u2[dec.edge_dst] - u2[dec.edge_src]).square()).sum()


def dec_hodge_flux_update(
    u: torch.Tensor, dec: DECOperators, dt, *, conductivity=None, source=None, force_fallback: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused explicit step: flux J = -kappa star1 d0 u, u_new = u + dt star0^-1 d0^T J + dt source; returns (u_new, J)."""
    u2 = _dec_field(u, dec)
    coef = _dec_coef(dec, conductivity, u.dtype)
    scale = dec.inv_star0.to(u.dtype) * dt
    if source is None:
        base = u2
    else:
        base = u2 + dt * torch.as_tensor(source, dtype=u.dtype, device=u.device).reshape(u2.shape)
    src, dst = dec.edge_src, dec.edge_dst
    num_edges, channels = int(src.shape[0]), int(u2.shape[1])
    max_offset = max(num_edges, dec.num_vertices) * channels if num_edges > 0 else 0
    use = _use_triton(force_fallback, (base, u2, coef, scale), max_offset)
    out, flux = _dispatch(
        use,
        lambda: _triton_dec_update(base, u2, src, dst, coef, scale),
        lambda: _torch_dec_update(base, u2, src, dst, coef, scale, _edge_chunk(num_edges, u.device)),
    )
    if u.dim() == 1:
        return out.squeeze(-1), flux.squeeze(-1)
    return out, flux


def dec_diffuse(
    u: torch.Tensor, dec: DECOperators, *, dt=None, steps: int = 1, conductivity=None, source=None,
    force_fallback: bool = False,
) -> torch.Tensor:
    """Run `steps` explicit DEC heat-flow iterations (dt=None selects the certified stable timestep)."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    step = dec_stable_timestep(dec, conductivity) if dt is None else dt
    out = u
    for _ in range(int(steps)):
        out, _flux = dec_hodge_flux_update(
            out, dec, step, conductivity=conductivity, source=source, force_fallback=force_fallback
        )
    release_vram(u.device)
    return out


@dataclass(frozen=True)
class DescentCertificate:
    """Proof record that a discrete flow satisfied dV/dt <= 0 at every step."""

    energies: Tuple[float, ...]
    monotone: bool
    max_increase: float
    backend: str


def _descent_certificate(energies: List[float], rtol: float) -> DescentCertificate:
    """Check the energy trace is non-increasing up to rtol * V(0) round-off slack."""
    tolerance = rtol * max(abs(energies[0]), 1e-30)
    increases = [cur - prev for prev, cur in zip(energies[:-1], energies[1:])]
    monotone = all(inc <= tolerance for inc in increases)
    worst = max(increases) if increases else 0.0
    return DescentCertificate(tuple(energies), bool(monotone), float(worst), last_backend())


def certify_sheaf_descent(
    x: torch.Tensor, sheaf: SheafStructure, *, alpha=None, steps: int = 8, rtol: float = 1e-5,
    force_fallback: bool = False,
) -> DescentCertificate:
    """Run sheaf diffusion and certify the Dirichlet energy never increases (dV/dt <= 0)."""
    step = sheaf_stable_step(sheaf) if alpha is None else alpha
    with torch.no_grad():
        cur = x.detach()
        energies = [float(sheaf_dirichlet_energy(cur.to(torch.float64), sheaf).item())]
        for _ in range(int(steps)):
            cur = sheaf_diffusion_step(cur, sheaf, step, force_fallback=force_fallback)
            energies.append(float(sheaf_dirichlet_energy(cur.to(torch.float64), sheaf).item()))
    return _descent_certificate(energies, rtol)


def certify_dec_descent(
    u: torch.Tensor, dec: DECOperators, *, dt=None, steps: int = 8, conductivity=None, rtol: float = 1e-5,
    force_fallback: bool = False,
) -> DescentCertificate:
    """Run DEC heat flow and certify the Dirichlet energy never increases (dV/dt <= 0)."""
    step = dec_stable_timestep(dec, conductivity) if dt is None else dt
    with torch.no_grad():
        cur = u.detach()
        energies = [float(dec_dirichlet_energy(cur.to(torch.float64), dec, conductivity).item())]
        for _ in range(int(steps)):
            cur, _flux = dec_hodge_flux_update(cur, dec, step, conductivity=conductivity, force_fallback=force_fallback)
            energies.append(float(dec_dirichlet_energy(cur.to(torch.float64), dec, conductivity).item()))
    return _descent_certificate(energies, rtol)


__all__ = [
    "DECOperators",
    "DescentCertificate",
    "SheafStructure",
    "build_connection_sheaf",
    "build_constant_sheaf",
    "build_dec_operators",
    "certify_dec_descent",
    "certify_sheaf_descent",
    "dec_diffuse",
    "dec_dirichlet_energy",
    "dec_hodge_flux_update",
    "dec_stable_timestep",
    "is_triton_available",
    "last_backend",
    "make_sheaf",
    "release_vram",
    "sheaf_coboundary",
    "sheaf_diffusion",
    "sheaf_diffusion_step",
    "sheaf_dirichlet_energy",
    "sheaf_laplacian_apply",
    "sheaf_spectral_bound",
    "sheaf_stable_step",
    "triton_status",
]
