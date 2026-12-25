"""Runtime loader unifying Rust, CUDA-skinning and Triton sheaf/DEC backends with identical PyTorch/SciPy fallbacks."""

import importlib
import threading
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from noosura.native_triton import fused_sheaf_pde_kernels as _kernels
from noosura.native_triton.fused_sheaf_pde_kernels import DECOperators, DescentCertificate, SheafStructure

try:
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla

    _SCIPY_ERROR: Optional[str] = None
except Exception as _scipy_exc:
    _sp = None
    _spla = None
    _SCIPY_ERROR = f"{type(_scipy_exc).__name__}: {_scipy_exc}"

_RUST_WRAPPER = "noosura.native_rust"
_CUDA_WRAPPER = "noosura.native_cuda"
_RUST_CORE_CANDIDATES = ("noosura.native_rust.noosura_rust_core", "noosura_rust_core")
_CUDA_CORE_CANDIDATES = (
    "noosura.native_cuda._noosura_cuda_skinning",
    "noosura_cuda_skinning",
    "_noosura_cuda_skinning",
)
_MIN_FREE_VRAM_BYTES = 8 * 1024 ** 3
_IMPORT_CACHE: Dict[str, Tuple[Optional[ModuleType], Optional[str]]] = {}
_IMPORT_LOCK = threading.Lock()


class NativeBackendError(RuntimeError):
    """Raised when a required noosura native wrapper package or SciPy reference is unavailable."""


@dataclass(frozen=True)
class BackendReport:
    """Resolution record for one accelerator backend."""

    name: str
    wrapper_importable: bool
    native_loaded: bool
    active: str
    detail: str


def _try_import(name: str) -> Tuple[Optional[ModuleType], Optional[str]]:
    """Import a module once, caching either the module or its failure reason."""
    with _IMPORT_LOCK:
        if name not in _IMPORT_CACHE:
            try:
                _IMPORT_CACHE[name] = (importlib.import_module(name), None)
            except Exception as exc:
                _IMPORT_CACHE[name] = (None, f"{type(exc).__name__}: {exc}")
        return _IMPORT_CACHE[name]


def _first_importable(candidates: Sequence[str]) -> Tuple[Optional[ModuleType], str]:
    """Return the first importable candidate and its name, or None with the joined failure reasons."""
    errors = []
    for name in candidates:
        module, error = _try_import(name)
        if module is not None:
            return module, name
        errors.append(f"{name}: {error}")
    return None, "; ".join(errors)


def _safe_call(fn: Optional[Callable[[], Any]], default: Any) -> Any:
    """Call a zero-argument probe, returning default when it is missing or raises."""
    if not callable(fn):
        return default
    try:
        return fn()
    except Exception:
        return default


def _require_scipy() -> None:
    """Guard SciPy-only reference assembly."""
    if _sp is None:
        raise NativeBackendError(f"SciPy sparse backend unavailable ({_SCIPY_ERROR})")


def _edge_coef_numpy(dec: DECOperators, conductivity) -> np.ndarray:
    """Edge coefficients kappa_e * star1_e as float64 NumPy."""
    coef = dec.star1.detach().cpu().to(torch.float64).numpy()
    if conductivity is None:
        return coef
    kappa = torch.as_tensor(conductivity).detach().cpu().to(torch.float64).numpy()
    if kappa.ndim > 0 and kappa.shape != coef.shape:
        raise ValueError("conductivity must be a scalar or have shape [E]")
    return coef * kappa


def assemble_sheaf_laplacian(sheaf: SheafStructure):
    """SciPy CSR reference L_F = delta^T W delta of shape [N*D, N*D]."""
    _require_scipy()
    e, de, d = sheaf.num_edges, sheaf.edge_stalk_dim, sheaf.stalk_dim
    src = sheaf.edge_src.detach().cpu().numpy()
    dst = sheaf.edge_dst.detach().cpu().numpy()
    fs = sheaf.restrict_src.detach().cpu().to(torch.float64).numpy()
    fd = sheaf.restrict_dst.detach().cpu().to(torch.float64).numpy()
    w = sheaf.edge_weight.detach().cpu().to(torch.float64).numpy()
    rows = np.broadcast_to(np.arange(e)[:, None, None] * de + np.arange(de)[None, :, None], (e, de, d)).reshape(-1)
    cols_d = np.broadcast_to(dst[:, None, None] * d + np.arange(d)[None, None, :], (e, de, d)).reshape(-1)
    cols_s = np.broadcast_to(src[:, None, None] * d + np.arange(d)[None, None, :], (e, de, d)).reshape(-1)
    data = np.concatenate([fd.reshape(-1), -fs.reshape(-1)])
    index = (np.concatenate([rows, rows]), np.concatenate([cols_d, cols_s]))
    delta = _sp.coo_matrix((data, index), shape=(e * de, sheaf.num_nodes * d)).tocsr()
    weight = _sp.diags(np.repeat(w, de), offsets=0, shape=(e * de, e * de), format="csr")
    return (delta.T @ weight @ delta).tocsr()


def assemble_dec_laplacian(dec: DECOperators, conductivity=None):
    """SciPy CSR reference L = d0^T diag(kappa star1) d0 of shape [V, V]."""
    _require_scipy()
    e, n_v = dec.num_edges, dec.num_vertices
    src = dec.edge_src.detach().cpu().numpy()
    dst = dec.edge_dst.detach().cpu().numpy()
    coef = np.broadcast_to(_edge_coef_numpy(dec, conductivity), (e,))
    rows = np.arange(e)
    data = np.concatenate([np.ones(e), -np.ones(e)])
    d0 = _sp.coo_matrix((data, (np.concatenate([rows, rows]), np.concatenate([dst, src]))), shape=(e, n_v)).tocsr()
    star1 = _sp.diags(coef, offsets=0, shape=(e, e), format="csr")
    return (d0.T @ star1 @ d0).tocsr()


def _torch_dec_laplacian_apply(v: torch.Tensor, src, dst, coef) -> torch.Tensor:
    """Matrix-free L v = d0^T (coef * d0 v) for v in R^{V x C}."""
    q = coef.unsqueeze(-1) * (v[dst] - v[src])
    out = torch.zeros_like(v)
    out.index_add_(0, dst, q)
    out.index_add_(0, src, -q)
    return out


def _pcg(apply_a: Callable[[torch.Tensor], torch.Tensor], rhs, diag, x0, tol: float, max_iter: int) -> torch.Tensor:
    """Column-batched Jacobi-preconditioned conjugate gradient for SPD systems."""
    x = x0.clone()
    r = rhs - apply_a(x)
    z = r / diag
    p = z.clone()
    rz = (r * z).sum(dim=0)
    rhs_norm = rhs.norm(dim=0).clamp_min(torch.finfo(rhs.dtype).tiny)
    zero = torch.zeros_like(rz)
    for _ in range(int(max_iter)):
        if bool(((r.norm(dim=0) / rhs_norm) <= tol).all()):
            break
        ap = apply_a(p)
        denom = (p * ap).sum(dim=0)
        alpha = torch.where(denom.abs() > 0, rz / denom, zero)
        x = x + alpha * p
        r = r - alpha * ap
        z = r / diag
        rz_new = (r * z).sum(dim=0)
        beta = torch.where(rz.abs() > 0, rz_new / rz, zero)
        p = z + beta * p
        rz = rz_new
    return x


def dec_implicit_step(
    u: torch.Tensor, dec: DECOperators, dt: float, *, conductivity=None, source=None,
    cg_tol: float = 1e-8, cg_max_iter: int = 500,
) -> torch.Tensor:
    """Backward-Euler step (star0 + dt L) u_new = star0 (u + dt source): SciPy sparse LU on CPU, Jacobi-PCG otherwise."""
    if u.dim() not in (1, 2) or u.shape[0] != dec.num_vertices:
        raise ValueError(f"u must have shape [{dec.num_vertices}] or [{dec.num_vertices}, C], got {tuple(u.shape)}")
    if u.device != dec.device:
        raise ValueError(f"u on {u.device} but DEC operators on {dec.device}")
    u2 = (u.unsqueeze(-1) if u.dim() == 1 else u).detach()
    if u2.shape[0] == 0 or u2.shape[1] == 0:
        return u.detach().clone()
    forcing = u2 if source is None else u2 + float(dt) * torch.as_tensor(source, dtype=u2.dtype, device=u2.device).detach().reshape(u2.shape)
    tiny = torch.finfo(dec.star0.dtype).tiny
    mass = torch.where(dec.star0 > tiny, dec.star0, torch.ones_like(dec.star0)).detach()
    if _sp is not None and u.device.type == "cpu":
        mass_np = mass.to(torch.float64).numpy()
        system = (_sp.diags(mass_np, offsets=0, format="csc") + float(dt) * assemble_dec_laplacian(dec, conductivity)).tocsc()
        rhs = mass_np[:, None] * forcing.to(torch.float64).numpy()
        solution = torch.from_numpy(np.ascontiguousarray(_spla.splu(system).solve(rhs))).to(u2.dtype)
    else:
        work = torch.float64 if u.device.type == "cpu" else u2.dtype
        coef = dec.star1.detach().to(work)
        if conductivity is not None:
            coef = coef * torch.as_tensor(conductivity, dtype=work, device=u.device).detach()
        src, dst = dec.edge_src, dec.edge_dst
        mass_w = mass.to(work).unsqueeze(-1)
        degree = torch.zeros(dec.num_vertices, dtype=work, device=u.device)
        degree.index_add_(0, src, coef)
        degree.index_add_(0, dst, coef)
        diag = mass_w + float(dt) * degree.unsqueeze(-1)
        diag = torch.where(diag > 0, diag, mass_w)
        tol = max(float(cg_tol), 10.0 * torch.finfo(work).eps)
        rhs_t = mass_w * forcing.to(work)
        solution = _pcg(
            lambda v: mass_w * v + float(dt) * _torch_dec_laplacian_apply(v, src, dst, coef),
            rhs_t, diag, forcing.to(work), tol, cg_max_iter,
        ).to(u2.dtype)
        _kernels.release_vram(u.device)
    return solution.squeeze(-1) if u.dim() == 1 else solution


def _grid_mesh(n: int, generator: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """Seeded height-jittered n x n triangle grid used by the parity self-test."""
    ys, xs = torch.meshgrid(
        torch.arange(n, dtype=torch.float32), torch.arange(n, dtype=torch.float32), indexing="ij"
    )
    zs = 0.1 * torch.rand(n * n, generator=generator)
    vertices = torch.stack([xs.reshape(-1), ys.reshape(-1), zs], dim=1)
    idx = torch.arange(n * n).reshape(n, n)
    a, b = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    c, d = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces = torch.cat([torch.stack([a, b, c], dim=1), torch.stack([b, d, c], dim=1)], dim=0)
    return vertices, faces


class NativeAccelerator:
    """Single entry point resolving Rust, CUDA-skinning and Triton backends at runtime with transparent fallbacks."""

    def __init__(self, device=None, force_fallback: bool = False) -> None:
        self.device = torch.device(device) if device is not None else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
        if self.device.type == "cuda" and self.device.index is None and torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.force_fallback = bool(force_fallback)

    @staticmethod
    def _wrapper(name: str) -> ModuleType:
        """Import a noosura wrapper package or raise NativeBackendError with the cached reason."""
        module, error = _try_import(name)
        if module is None:
            raise NativeBackendError(f"cannot import '{name}': {error}")
        return module

    @staticmethod
    def _vram_is_low(tensor: Any) -> bool:
        """VRAM guard: True when the tensor's CUDA device has under 8 GB free."""
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
            return False
        try:
            free_bytes, _total = torch.cuda.mem_get_info(tensor.device)
        except Exception:
            return False
        return free_bytes < _MIN_FREE_VRAM_BYTES

    def rust_report(self) -> BackendReport:
        """Resolution state of the `noosura_rust_core` PyO3 extension and its Python wrapper."""
        wrapper, wrapper_error = _try_import(_RUST_WRAPPER)
        core, core_detail = _first_importable(_RUST_CORE_CANDIDATES)
        native = core is not None or bool(_safe_call(getattr(wrapper, "is_native_available", None), False))
        if wrapper is None:
            return BackendReport("rust", False, native, "unavailable", f"wrapper import failed ({wrapper_error})")
        return BackendReport("rust", True, native, "rust" if native else "python-fallback", core_detail)

    def cuda_report(self) -> BackendReport:
        """Resolution state of the `noosura_cuda_skinning` CUDA extension and its PyTorch fallback."""
        wrapper, wrapper_error = _try_import(_CUDA_WRAPPER)
        if wrapper is None:
            return BackendReport("cuda_skinning", False, False, "unavailable", f"wrapper import failed ({wrapper_error})")
        core, _core_detail = _first_importable(_CUDA_CORE_CANDIDATES)
        native = bool(_safe_call(getattr(wrapper, "is_native_available", None), core is not None))
        status = _safe_call(getattr(wrapper, "native_status", None), "native_status unavailable")
        active = "cuda" if native and not self.force_fallback else "torch-fallback"
        return BackendReport("cuda_skinning", True, native, active, str(status))

    def triton_report(self) -> BackendReport:
        """Resolution state of the fused Triton sheaf/DEC kernels."""
        status = _kernels.triton_status()
        native = bool(status["available"])
        active = "triton" if native and not self.force_fallback else "torch-fallback"
        detail = f"triton {status['version']}" if native else str(status["block_reason"])
        return BackendReport("triton_sheaf_pde", True, native, active, detail)

    def report(self) -> Dict[str, BackendReport]:
        """Reports for all three native backends keyed by backend name."""
        reports = (self.rust_report(), self.cuda_report(), self.triton_report())
        return {item.name: item for item in reports}

    def device_profile(self) -> Any:
        """Hardware profile from `noosura.hardware_manager.device_profiler`, or None when it cannot be resolved."""
        module, _error = _try_import("noosura.hardware_manager.device_profiler")
        return _safe_call(getattr(module, "detect_device_profile", None), None)

    def _rust_call(self, function_name: str, *args: Any, **kwargs: Any) -> Any:
        """Dispatch to a `noosura.native_rust` entry point (which selects Rust or its own identical fallback)."""
        fn = getattr(self._wrapper(_RUST_WRAPPER), function_name, None)
        if not callable(fn):
            raise NativeBackendError(f"'{_RUST_WRAPPER}' does not export callable '{function_name}'")
        return fn(*args, **kwargs)

    def repair_and_weld(self, *args: Any, **kwargs: Any) -> Any:
        """Mesh repair + vertex weld via `fast_repair_and_weld`."""
        return self._rust_call("fast_repair_and_weld", *args, **kwargs)

    def uv_seam_bleed(self, *args: Any, **kwargs: Any) -> Any:
        """UV seam texel bleeding via `fast_uv_seam_bleed`."""
        return self._rust_call("fast_uv_seam_bleed", *args, **kwargs)

    def bvh_uv_reproject(self, *args: Any, **kwargs: Any) -> Any:
        """BVH closest-point UV reprojection via `fast_bvh_uv_reproject`."""
        return self._rust_call("fast_bvh_uv_reproject", *args, **kwargs)

    def frame_field_quad_guide(self, *args: Any, **kwargs: Any) -> Any:
        """Frame-field quad guidance via `fast_frame_field_quad_guide`."""
        return self._rust_call("fast_frame_field_quad_guide", *args, **kwargs)

    def skinning(self, vertices, faces, bone_heads, bone_tails, **kwargs: Any) -> Any:
        """Skinning weights via `noosura_cuda_skinning` with VRAM-guarded bone chunking and post-job cache release."""
        module = self._wrapper(_CUDA_WRAPPER)
        if self.force_fallback:
            kwargs["force_fallback"] = True
        chunk = kwargs.get("bone_chunk")
        if isinstance(chunk, int) and chunk > 1 and self._vram_is_low(vertices):
            kwargs["bone_chunk"] = max(1, chunk // 2)
        try:
            return module.noosura_cuda_skinning(vertices, faces, bone_heads, bone_tails, **kwargs)
        finally:
            _kernels.release_vram()

    def verify_skinning(self, result: Any, num_bones: int, atol: float = 1e-4) -> Any:
        """Proof-carrying check of skinning weights via `verify_skinning_weights`."""
        return self._wrapper(_CUDA_WRAPPER).verify_skinning_weights(result, num_bones, atol)

    def cotangent_laplacian(self, vertices, faces) -> Any:
        """CSR cotangent Laplacian via `noosura.native_cuda.build_cotangent_laplacian`."""
        return self._wrapper(_CUDA_WRAPPER).build_cotangent_laplacian(vertices, faces)

    def dec_operators(self, vertices, faces) -> DECOperators:
        """DEC operators of a triangle mesh on the accelerator device."""
        return _kernels.build_dec_operators(vertices, faces).to(self.device)

    def sheaf_laplacian(self, x: torch.Tensor, sheaf: SheafStructure) -> torch.Tensor:
        """Sheaf Laplacian L_F x on the active backend."""
        return _kernels.sheaf_laplacian_apply(x, sheaf, force_fallback=self.force_fallback)

    def sheaf_diffuse(self, x: torch.Tensor, sheaf: SheafStructure, alpha=None, steps: int = 1) -> torch.Tensor:
        """Explicit sheaf diffusion on the active backend."""
        return _kernels.sheaf_diffusion(x, sheaf, alpha=alpha, steps=steps, force_fallback=self.force_fallback)

    def dec_flux_update(
        self, u: torch.Tensor, dec: DECOperators, dt, conductivity=None, source=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One fused DEC Hodge-star flux update on the active backend, returning (u_new, flux)."""
        return _kernels.dec_hodge_flux_update(
            u, dec, dt, conductivity=conductivity, source=source, force_fallback=self.force_fallback
        )

    def dec_diffuse(
        self, u: torch.Tensor, dec: DECOperators, dt=None, steps: int = 1, conductivity=None, source=None
    ) -> torch.Tensor:
        """Explicit DEC heat flow on the active backend."""
        return _kernels.dec_diffuse(
            u, dec, dt=dt, steps=steps, conductivity=conductivity, source=source, force_fallback=self.force_fallback
        )

    def dec_implicit_diffuse(self, u: torch.Tensor, dec: DECOperators, dt: float, steps: int = 1, conductivity=None) -> torch.Tensor:
        """Unconditionally stable backward-Euler DEC heat flow."""
        out = u
        for _ in range(int(steps)):
            out = dec_implicit_step(out, dec, dt, conductivity=conductivity)
        return out

    def certify_sheaf(self, x: torch.Tensor, sheaf: SheafStructure, alpha=None, steps: int = 8) -> DescentCertificate:
        """Certificate that sheaf diffusion satisfies dV/dt <= 0 on the active backend."""
        return _kernels.certify_sheaf_descent(x, sheaf, alpha=alpha, steps=steps, force_fallback=self.force_fallback)

    def certify_dec(self, u: torch.Tensor, dec: DECOperators, dt=None, steps: int = 8, conductivity=None) -> DescentCertificate:
        """Certificate that DEC heat flow satisfies dV/dt <= 0 on the active backend."""
        return _kernels.certify_dec_descent(
            u, dec, dt=dt, steps=steps, conductivity=conductivity, force_fallback=self.force_fallback
        )

    def self_test(self, seed: int = 0) -> Dict[str, float]:
        """Parity residuals of the active backend against PyTorch/SciPy references plus dV/dt <= 0 verdicts."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        vertices, faces = _grid_mesh(6, gen)
        dec = self.dec_operators(vertices, faces)
        n_v, n_e = dec.num_vertices, dec.num_edges
        u = torch.randn(n_v, 3, generator=gen).to(self.device)
        x = torch.randn(n_v, 3, generator=gen).to(self.device)
        sheaf = _kernels.make_sheaf(
            dec.edge_src, dec.edge_dst, torch.randn(n_e, 2, 3, generator=gen), torch.randn(n_e, 2, 3, generator=gen),
            n_v, torch.rand(n_e, generator=gen),
        ).to(self.device)
        dt = _kernels.dec_stable_timestep(dec)
        with torch.no_grad():
            u_new, _flux = self.dec_flux_update(u, dec, dt)
            u_ref, _flux_ref = _kernels.dec_hodge_flux_update(u, dec, dt, force_fallback=True)
            lx = self.sheaf_laplacian(x, sheaf)
            lx_ref = _kernels.sheaf_laplacian_apply(x, sheaf, force_fallback=True)
            u_imp = dec_implicit_step(u, dec, dt)
        results = {
            "dec_backend_vs_torch": float((u_new - u_ref).abs().max().item()),
            "sheaf_backend_vs_torch": float((lx - lx_ref).abs().max().item()),
            "sheaf_descent": 1.0 if self.certify_sheaf(x, sheaf).monotone else 0.0,
            "dec_descent": 1.0 if self.certify_dec(u, dec).monotone else 0.0,
        }
        if _sp is not None:
            u_np = u.cpu().to(torch.float64).numpy()
            imp_np = u_imp.cpu().to(torch.float64).numpy()
            mass = dec.star0.cpu().to(torch.float64).numpy()
            inv_mass = dec.inv_star0.cpu().to(torch.float64).numpy()
            lap = assemble_dec_laplacian(dec)
            explicit_ref = u_np - dt * inv_mass[:, None] * (lap @ u_np)
            results["dec_vs_scipy"] = float(np.abs(explicit_ref - u_new.cpu().to(torch.float64).numpy()).max())
            sheaf_ref = (assemble_sheaf_laplacian(sheaf) @ x.cpu().to(torch.float64).numpy().reshape(-1)).reshape(n_v, 3)
            results["sheaf_vs_scipy"] = float(np.abs(sheaf_ref - lx.cpu().to(torch.float64).numpy()).max())
            residual = mass[:, None] * (imp_np - u_np) + dt * (lap @ imp_np)
            results["implicit_residual"] = float(np.abs(residual).max())
        _kernels.release_vram(self.device)
        return results


_DEFAULT_ACCELERATOR: Optional[NativeAccelerator] = None
_DEFAULT_LOCK = threading.Lock()


def get_accelerator(device=None, force_fallback: bool = False) -> NativeAccelerator:
    """Process-wide default accelerator, or a fresh instance when a device or forced fallback is requested."""
    global _DEFAULT_ACCELERATOR
    if device is not None or force_fallback:
        return NativeAccelerator(device=device, force_fallback=force_fallback)
    with _DEFAULT_LOCK:
        if _DEFAULT_ACCELERATOR is None:
            _DEFAULT_ACCELERATOR = NativeAccelerator()
        return _DEFAULT_ACCELERATOR


def backend_report() -> Dict[str, BackendReport]:
    """Backend resolution reports from the default accelerator."""
    return get_accelerator().report()


__all__ = [
    "BackendReport",
    "NativeAccelerator",
    "NativeBackendError",
    "assemble_dec_laplacian",
    "assemble_sheaf_laplacian",
    "backend_report",
    "dec_implicit_step",
    "get_accelerator",
]
