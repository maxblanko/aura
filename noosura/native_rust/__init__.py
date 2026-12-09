"""``noosura.native_rust`` -- CPU NumPy/SciPy kernels with the same contracts as the Rust PyO3 core (``src/lib.rs``)."""
# Hand-extended from the generated lazy shim (keep `_EXPORTS` / `__getattr__` / `__dir__`); re-running setup_project.py would reset it.

from __future__ import annotations

import os
from importlib import import_module
from typing import Any, Tuple

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.sparse import csgraph

_EXPORTS: dict[str, str] = {}

__all__: list[str] = [
    "fast_repair_and_weld", "fast_uv_seam_bleed", "fast_bvh_uv_reproject", "fast_frame_field_quad_guide",
    "validate_and_repair_manifold", "extract_4_rosy_frame_field", "build_spatial_bvh_and_sdf", "rayon_thread_count",
]
_TAU = 2.0 * np.pi


def __getattr__(name: str) -> Any:
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_path), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def _np(x: Any, dtype: Any = None) -> np.ndarray:
    """Contiguous ndarray from a NumPy array, list or (CPU/GPU) torch tensor."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(x, dtype=dtype)


def _mesh(vertices: Any, faces: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Validated float64 vertices (V,3) and int64 faces (F,3)."""
    v, f = _np(vertices, np.float64), _np(faces, np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3) and faces (F, 3)")
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("face index out of range")
    return v, f


def _edges(f: np.ndarray, nv: int):
    """Half-edges he[3F,2], undirected key, edge id and incidence count per half-edge."""
    he = np.stack([f, np.roll(f, -1, 1)], -1).reshape(-1, 2)
    key = np.minimum(he[:, 0], he[:, 1]) * max(nv, 1) + np.maximum(he[:, 0], he[:, 1])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    return he, key, inv, cnt[inv]


def _pairs(inv: np.ndarray, cnt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Half-edge ids (h_a, h_b) of the two faces sharing every manifold edge."""
    idx = np.flatnonzero(cnt == 2)
    idx = idx[np.argsort(inv[idx], kind="stable")]
    return idx[0::2], idx[1::2]


def _corners(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Interior corner angles [F,3] and unit face normals [F,3]."""
    tri, ang = v[f], np.empty((len(f), 3))
    for k in range(3):
        a, b = tri[:, (k + 1) % 3] - tri[:, k], tri[:, (k + 2) % 3] - tri[:, k]
        den = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)
        ang[:, k] = np.arccos(np.clip((a * b).sum(1) / den, -1.0, 1.0))
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return ang, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def _orient(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Flood-fill consistent winding per component, then outward (positive volume) for closed components."""
    nf = len(f)
    if nf == 0:
        return f, np.zeros(0, bool)
    he, _, inv, cnt = _edges(f, len(v))
    ha, hb = _pairs(inv, cnt)
    fa, fb = ha // 3, hb // 3
    rel = (he[ha, 0] == he[hb, 0]).astype(np.int64) + 1
    nc, lab = csgraph.connected_components(sp.coo_matrix((np.ones(len(fa)), (fa, fb)), shape=(nf, nf)), directed=False)
    first = np.unique(lab, return_index=True)[1]
    rows, cols = np.r_[fa, fb, np.full(len(first), nf)], np.r_[fb, fa, first]
    dat = np.r_[rel, rel, np.ones(len(first), np.int64)]
    ui = np.unique(rows * (nf + 1) + cols, return_index=True)[1]
    graph = sp.csr_matrix((dat[ui], (rows[ui], cols[ui])), shape=(nf + 1, nf + 1))
    order, pred = csgraph.breadth_first_order(graph, nf, directed=False, return_predecessors=True)
    child = order[1:]
    step = (np.asarray(graph[pred[child], child]).ravel() - 1).tolist()
    par = [0] * (nf + 1)
    for c, p, s in zip(child.tolist(), pred[child].tolist(), step):
        par[c] = par[p] ^ s
    flip = np.asarray(par[:nf], bool)
    out = f.copy()
    out[flip] = out[flip][:, ::-1]
    tri = np.nan_to_num(v)[out]
    vol = np.einsum("fi,fi->f", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    is_open = np.bincount(lab[np.flatnonzero(cnt == 1) // 3], minlength=nc) > 0
    neg = ((np.bincount(lab, vol, nc) < 0) & ~is_open)[lab]
    out[neg] = out[neg][:, ::-1]
    return out, flip ^ neg


def _info(v: np.ndarray, f: np.ndarray, flipped: np.ndarray) -> dict:
    """Topology / geometry audit shared by the repair kernels."""
    he, _, inv, cnt = _edges(f, len(v))
    tri = np.nan_to_num(v)[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(cross, axis=1)
    eps = 1e-12 * max(float(np.abs(np.nan_to_num(v)).max(initial=0.0)), 1e-12) ** 2
    used = np.zeros(len(v), bool)
    used[f.ravel()] = True
    ne = int(inv.max()) + 1 if inv.size else 0
    nb, nm = int((cnt == 1).sum()), int(np.unique(inv[cnt > 2]).size)
    return dict(
        num_vertices=len(v), num_faces=len(f), num_edges=ne, num_boundary_edges=nb, num_non_manifold_edges=nm,
        num_degenerate_faces=int((a2 <= eps).sum()), num_non_finite_vertices=int((~np.isfinite(v).all(1)).sum()),
        num_unreferenced_vertices=int((~used).sum()), num_flipped_faces=int(flipped.sum()),
        euler_characteristic=int(used.sum()) - ne + len(f), is_edge_manifold=nm == 0, is_closed=nb == 0 and len(f) > 0,
        is_watertight=nb == 0 and nm == 0 and len(f) > 0, surface_area=float(a2.sum() / 2.0),
        signed_volume=float(np.einsum("fi,fi->f", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0))


def validate_and_repair_manifold(vertices: Any, faces: Any) -> Tuple[np.ndarray, dict]:
    """Audit + winding repair -> (repaired_faces int64 [F,3], info dict); mirrors the Rust half-edge kernel."""
    v, f = _mesh(vertices, faces)
    fixed, flipped = _orient(v, f)
    return fixed, _info(v, fixed, flipped)


def fast_repair_and_weld(vertices: Any, faces: Any, tolerance: float = 0.0, **_: Any) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Weld within `tolerance` (default 1e-8 x bbox diagonal), drop degenerate/duplicate faces, orient -> (vertices f64, faces i64, info)."""
    v, f = _mesh(vertices, faces)
    finite = np.isfinite(v).all(1)
    diag = float(np.linalg.norm(np.ptp(v[finite], 0))) if finite.any() else 0.0
    scale = max(diag, 1e-12)
    tol = float(tolerance) if tolerance and tolerance > 0 else 1e-8 * scale
    _, rep, inv = np.unique(np.round(np.nan_to_num(v) / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv, w = inv.ravel(), finite.astype(np.float64)
    cnt = np.bincount(inv, w, len(rep))
    nv = np.stack([np.bincount(inv, np.nan_to_num(v[:, k]) * w, len(rep)) for k in range(3)], 1) / np.maximum(cnt, 1.0)[:, None]
    g = inv[f]
    t = nv[g]
    a2 = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    keep = (cnt > 0)[g].all(1) & (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2]) & (a2 > 1e-12 * scale ** 2)
    g = g[keep]
    if len(g) == 0:
        return nv[:0], g.reshape(0, 3), dict(welded_vertices=len(v) - len(rep), removed_faces=len(f))
    g = g[np.sort(np.unique(np.sort(g, 1), axis=0, return_index=True)[1])]
    used, new_id = np.unique(g.ravel(), return_inverse=True)
    out_v, out_f = nv[used], new_id.reshape(-1, 3).astype(np.int64)
    out_f, flipped = _orient(out_v, out_f)
    info = _info(out_v, out_f, flipped)
    info.update(welded_vertices=len(v) - len(rep), removed_faces=int(len(f) - len(out_f)))
    return out_v, out_f, info


def fast_uv_seam_bleed(image: Any, valid: Any, iterations: int = 4, **_: Any) -> np.ndarray:
    """Copy the nearest valid texel (Chebyshev rings <= iterations) into invalid gutter texels; valid texels are untouched."""
    img, ok = _np(image), _np(valid, bool)
    if ok.shape != img.shape[:2]:
        raise ValueError("valid mask must match the image's leading (H, W) dims")
    if ok.all() or not ok.any() or int(iterations) <= 0:
        return img.copy()
    dist, idx = ndimage.distance_transform_cdt(~ok, metric="chessboard", return_distances=True, return_indices=True)
    fill = ~ok & (dist <= int(iterations))
    out = img.copy()
    out[fill] = img[idx[0][fill], idx[1][fill]]
    return out


def _closest(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closest point on triangles (Ericson region tests, broadcasting) -> (barycentric [...,3], point [...,3])."""
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = ((ab * ap).sum(-1), (ac * ap).sum(-1), (ab * bp).sum(-1), (ac * bp).sum(-1), (ab * cp).sum(-1), (ac * cp).sum(-1))
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    def safe(x: np.ndarray) -> np.ndarray:
        return np.where(np.abs(x) > 1e-300, x, 1.0)

    z, o = np.zeros_like(d1), np.ones_like(d1)
    conds = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
             (d6 >= 0) & (d5 <= d6), (vb <= 0) & (d2 >= 0) & (d6 <= 0), (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)]
    t_ab, t_ac, t_bc = d1 / safe(d1 - d3), d2 / safe(d2 - d6), (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    den = safe(va + vb + vc)
    wb = np.select(conds, [z, o, t_ab, z, z, 1 - t_bc], vb / den)
    wc = np.select(conds, [z, z, z, o, t_ac, t_bc], vc / den)
    bary = np.stack([1 - wb - wc, wb, wc], -1)
    return bary, bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c


def build_spatial_bvh_and_sdf(vertices: Any, faces: Any, query_points: Any, chunk_elems: int = 500_000):
    """Exact closest-point queries (chunked brute force) -> (signed_distance [Q], closest [Q,3], face_idx [Q], bary [Q,3]); negative inside."""
    v, f = _mesh(vertices, faces)
    q = _np(query_points, np.float64).reshape(-1, 3)
    if len(f) == 0:
        raise ValueError("mesh has no faces")
    tri, (ang, fn) = v[f], _corners(v, f)
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], ang[:, k, None] * fn)
    d2, fid, bary, cps = (np.empty(len(q)), np.empty(len(q), np.int64), np.empty((len(q), 3)), np.empty((len(q), 3)))
    step = max(1, chunk_elems // len(f))
    for s in range(0, len(q), step):
        qc = q[s:s + step]
        bc, cp = _closest(qc[:, None, :], tri[None, :, 0], tri[None, :, 1], tri[None, :, 2])
        dd = ((qc[:, None, :] - cp) ** 2).sum(-1)
        k = dd.argmin(1)
        r = np.arange(len(qc))
        d2[s:s + step], fid[s:s + step], bary[s:s + step], cps[s:s + step] = dd[r, k], k, bc[r, k], cp[r, k]
    nrm = np.einsum("qk,qkc->qc", bary, vn[f[fid]])
    sign = np.where(((q - cps) * nrm).sum(1) < 0, -1.0, 1.0)
    return (sign * np.sqrt(d2)).astype(np.float32), cps.astype(np.float32), fid, bary.astype(np.float32)


def fast_bvh_uv_reproject(vertices: Any, faces: Any, uvs: Any, query_points: Any, **_: Any):
    """Project points onto the surface and interpolate UVs -> (uv [Q,C], closest [Q,3], face_idx [Q], bary [Q,3], distance [Q]); uvs per vertex or per corner."""
    v, f = _mesh(vertices, faces)
    sdf, cp, fid, bary = build_spatial_bvh_and_sdf(v, f, query_points)
    uv = _np(uvs, np.float64)
    corner = uv.reshape(len(f), 3, -1) if uv.shape[0] == len(f) * 3 and uv.shape[0] != len(v) else uv[f]
    out = np.einsum("qk,qkc->qc", bary.astype(np.float64), corner[fid])
    return out.astype(np.float32), cp, fid, bary, np.abs(sdf)


def extract_4_rosy_frame_field(vertices: Any, faces: Any, sharp_creases: Any = None, iterations: int = 300, tol: float = 1e-7):
    """Smooth 4-RoSy cross field (axis-seeded Jacobi relaxation, crease-clamped) -> (u [F,3], v [F,3], singularity_index4 [V] int64, info)."""
    v, f = _mesh(vertices, faces)
    nf, nv = len(f), len(v)
    ang, n = _corners(v, f)
    tri = v[f]
    e1 = tri[:, 1] - tri[:, 0]
    e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-300)
    e2 = np.cross(n, e1)
    he, key, inv, cnt = _edges(f, nv)
    ha, hb = _pairs(inv, cnt)
    a, b = ha // 3, hb // 3
    ev = v[he[ha, 1]] - v[he[ha, 0]]
    ev = ev / np.maximum(np.linalg.norm(ev, axis=1, keepdims=True), 1e-300)

    def alpha(fc: np.ndarray) -> np.ndarray:
        return np.arctan2((ev * e2[fc]).sum(1), (ev * e1[fc]).sum(1))

    al_a, al_b = alpha(a), alpha(b)
    ph = np.exp(4j * (al_a - al_b))
    transport = sp.csr_matrix((np.r_[ph, ph.conj()], (np.r_[a, b], np.r_[b, a])), shape=(nf, nf))
    proj = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
    th0 = np.arctan2(np.einsum("fkc,fc->fk", proj, e2), np.einsum("fkc,fc->fk", proj, e1))
    z0 = ((proj ** 2).sum(-1) * np.exp(4j * th0)).sum(1)
    z0 = np.where(np.abs(z0) > 1e-12, z0 / np.maximum(np.abs(z0), 1e-12), 1.0 + 0j)
    fixed, zc, matched = np.zeros(nf, bool), np.zeros(nf, complex), 0
    crease = _np(sharp_creases, np.int64).reshape(-1, 2) if sharp_creases is not None else np.zeros((0, 2), np.int64)
    if len(crease):
        hit = np.flatnonzero(np.isin(key, np.minimum(crease[:, 0], crease[:, 1]) * nv + np.maximum(crease[:, 0], crease[:, 1])))
        fc, cv = hit // 3, v[he[hit, 1]] - v[he[hit, 0]]
        zc[fc] = np.exp(4j * np.arctan2((cv * e2[fc]).sum(1), (cv * e1[fc]).sum(1)))
        fixed[fc], matched = True, len(hit)
    z = np.where(fixed, zc, z0)
    res, it = np.inf, 0
    while it < int(iterations) and res > tol:
        zn = z + transport @ z + 0.15 * z0
        zn = zn / np.maximum(np.abs(zn), 1e-12)
        zn[fixed] = zc[fixed]
        res, z, it = float(np.linalg.norm(zn - z) / np.sqrt(max(nf, 1))), zn, it + 1
    th = np.angle(z) / 4.0
    du = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    mis = np.angle(np.exp(4j * (th[a] - th[b] - al_a + al_b)))
    acc = np.bincount(he[ha, 0], mis, nv) - np.bincount(he[ha, 1], mis, nv)
    defect = _TAU - np.bincount(f.ravel(), ang.ravel(), nv)
    border = np.zeros(nv, bool)
    border[he[cnt == 1].ravel()] = True
    used = np.bincount(f.ravel(), minlength=nv) > 0
    idx4 = np.where(border | ~used, 0, np.rint((acc + 4.0 * defect) / _TAU)).astype(np.int64)
    ne = int(inv.max()) + 1 if inv.size else 0
    chi = int(used.sum()) - ne + nf
    info = dict(iterations=it, relative_residual=res, converged=res <= tol, num_crease_edges_matched=matched,
                num_crease_edges_unmatched=int(len(crease)) - matched, num_constrained_faces=int(fixed.sum()),
                num_singular_vertices=int((idx4 != 0).sum()), singularity_index_sum4=int(idx4.sum()),
                max_index_defect=abs(int(idx4.sum()) - 4 * chi) if not border.any() else 0, euler_characteristic=chi)
    return du.astype(np.float32), np.cross(n, du).astype(np.float32), idx4, info


def fast_frame_field_quad_guide(vertices: Any, faces: Any, sharp_creases: Any = None, **kwargs: Any):
    """Per-face quad guidance field: same outputs as `extract_4_rosy_frame_field` (first item is the [F,3] guide direction)."""
    return extract_4_rosy_frame_field(vertices, faces, sharp_creases, **kwargs)


def rayon_thread_count() -> int:
    """Worker-thread count available to the CPU kernels (Rust: Rayon pool size)."""
    return int(os.cpu_count() or 1)
