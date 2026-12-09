"""Direct native glTF 2.0 binary (.glb) exporter: skins, column-major IBMs, JOINTS_0/WEIGHTS_0, morph targets, embedded PBR PNGs, multi-clip 360 fps animation."""
from __future__ import annotations

import contextlib
import copy
import json
import math
import struct
import warnings
import zlib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import pygltflib as _pygltflib
except Exception:
    _pygltflib = None

GLB_MAGIC, CHUNK_JSON, CHUNK_BIN = 0x46546C67, 0x4E4F534A, 0x004E4942
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_CTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_CODES = {np.dtype(v).type: k for k, v in _CTYPES.items()}
_IDENTITY_Q = np.array([1.0, 0.0, 0.0, 0.0])


class GLBPackagerError(RuntimeError):
    """Raised when a package cannot be exported to or validated as a glTF binary."""


def is_pygltflib_available() -> bool:
    """Return True when pygltflib is importable."""
    return _pygltflib is not None


def glb_backends() -> Dict[str, bool]:
    """Report available GLB writer backends."""
    return {"pygltflib": _pygltflib is not None, "native": True}


def _np(x: Any, dtype: Any = None) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    return a if dtype is None else a.astype(dtype, copy=False)


@dataclass(frozen=True)
class GLBConfig:
    max_texture_size: int = 4096
    flip_v: bool = True
    max_joints: int = 1024
    max_morph_targets: int = 64
    morph_mode: str = "auto"
    png_level: int = 6
    embed_spectral_lut: bool = True
    strict: bool = True
    force_fallback: bool = False
    generator: str = "NOOSURA glb_packager"

    def with_overrides(self, **kw: Any) -> "GLBConfig":
        """Return a copy with validated field overrides."""
        unknown = set(kw) - {f.name for f in fields(self)}
        if unknown:
            raise GLBPackagerError(f"unknown GLBConfig fields: {sorted(unknown)}")
        out = replace(self, **kw)
        if out.morph_mode not in ("auto", "delta", "absolute") or out.max_texture_size < 1 or not 0 <= out.png_level <= 9:
            raise GLBPackagerError("invalid GLBConfig value")
        return out


@dataclass
class GLBClip:
    name: str = "clip"
    fps: float = 360.0
    positions: Any = None  # [T,J,3] world joint positions
    rotations: Any = None  # [T,J,4] local wxyz
    blendshape_weights: Any = None  # [T,K]


@dataclass
class GLBAssetPackage:
    name: str = "asset"
    vertices: Any = None
    faces: Any = None
    uvs: Any = None
    normals: Any = None
    joint_names: Any = None
    joint_parents: Any = None
    joint_mask: Any = None
    joint_rotations: Any = None
    bone_heads: Any = None
    skin_indices: Any = None
    skin_weights: Any = None
    facs_shapes: Dict[str, Any] = field(default_factory=dict)
    bulge_shapes: Dict[str, Any] = field(default_factory=dict)
    blendshape_weights: Any = None
    textures: Dict[str, Any] = field(default_factory=dict)
    animation_positions: Any = None
    animation_rotations: Any = None
    clips: List[GLBClip] = field(default_factory=list)
    fps: float = 360.0
    up_axis: str = "Y"
    unit_scale_m: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def glb_package_from(obj: Any, *, clips: Optional[Sequence[GLBClip]] = None, **overrides: Any) -> GLBAssetPackage:
    """Build a GLBAssetPackage from any USDAssetPackage / AssetBundle-like object."""
    names = {f.name for f in fields(GLBAssetPackage)}
    if set(overrides) - names:
        raise GLBPackagerError(f"unknown package fields: {sorted(set(overrides) - names)}")
    if clips is not None:
        overrides["clips"] = list(clips)
    if isinstance(obj, GLBAssetPackage):
        return replace(obj, **overrides)
    vals: Dict[str, Any] = {}
    for n in names:
        v = overrides[n] if n in overrides else getattr(obj, n, None)
        if v is not None:
            vals[n] = v
    return GLBAssetPackage(**vals)


def axis_matrix(up_axis: Optional[str]) -> np.ndarray:
    """Return the 3x3 rotation mapping a source up axis onto glTF +Y."""
    key = str(up_axis or "Y").strip().upper().lstrip("+")
    if key == "Y":
        return np.eye(3)
    if key == "Z":
        return np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    if key == "X":
        return np.array([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]])
    raise GLBPackagerError(f"unsupported up_axis {up_axis!r}")


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _qnorm(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / np.maximum(n, 1e-12), _IDENTITY_Q)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit wxyz quaternions [...,4] to rotation matrices [...,3,3]."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    r = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return r.reshape(q.shape[:-1] + (3, 3))


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    return _qnorm(np.array(q, dtype=np.float64))


def _conv_quat(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    if np.allclose(M, np.eye(3)):
        return q
    qm = _mat_to_quat(M)
    return _qnorm(_qmul(_qmul(qm, q), qm * np.array([1.0, -1.0, -1.0, -1.0])))


def triangulate_faces(faces: Any) -> Tuple[np.ndarray, np.ndarray, int]:
    """Fan-triangulate [F,N] or (counts, indices) faces -> (tri[T,3], corner[T,3], n_corners)."""
    if isinstance(faces, tuple) and len(faces) == 2:
        counts, idx = _np(faces[0], np.int64).reshape(-1), _np(faces[1], np.int64).reshape(-1)
        if int(counts.sum()) != idx.size:
            raise GLBPackagerError("face counts do not match index buffer")
    else:
        f = _np(faces, np.int64)
        if f is None or f.ndim != 2 or f.shape[1] < 3:
            raise GLBPackagerError("faces must be [F,N>=3] or (counts, indices)")
        counts, idx = np.full(f.shape[0], f.shape[1], np.int64), f.reshape(-1)
    ntri = np.maximum(counts - 2, 0)
    total = int(ntri.sum())
    if total == 0:
        raise GLBPackagerError("mesh has no triangles")
    pid = np.repeat(np.arange(counts.size), ntri)
    k = np.arange(total) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    base = (np.cumsum(counts) - counts)[pid]
    corner = np.stack([base, base + k + 1, base + k + 2], 1)
    return idx[corner], corner, int(idx.size)


def _vertex_normals(P: np.ndarray, tri: np.ndarray) -> np.ndarray:
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    flat = tri.reshape(-1)
    n = np.stack([np.bincount(flat, weights=np.repeat(fn[:, i], 3), minlength=len(P)) for i in range(3)], 1)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-20, n / np.maximum(ln, 1e-20), np.array([0.0, 1.0, 0.0]))


def _topo_order(parents: np.ndarray) -> np.ndarray:
    j_n = len(parents)
    depth = np.zeros(j_n, np.int64)
    for j in range(j_n):
        d, p = 0, int(parents[j])
        while p >= 0:
            d += 1
            p = int(parents[p])
            if d > j_n:
                raise GLBPackagerError("joint hierarchy contains a cycle")
        depth[j] = d
    return np.argsort(depth, kind="stable")


def _compact_parents(parents: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    j_n = len(parents)
    active = np.flatnonzero(mask)
    remap = np.full(j_n, -1, np.int64)
    remap[active] = np.arange(active.size)
    out = np.full(active.size, -1, np.int64)
    for k, j in enumerate(active):
        p, steps = int(parents[j]), 0
        while p >= 0 and not mask[p]:
            p = int(parents[p])
            steps += 1
            if steps > j_n:
                raise GLBPackagerError("joint hierarchy contains a cycle")
        out[k] = remap[p] if p >= 0 else -1
    return active, remap, out


def _world_rotations(Rl: np.ndarray, parents: np.ndarray, order: np.ndarray) -> np.ndarray:
    Rw = np.empty(Rl.shape, np.float64)
    for j in order:
        p = int(parents[j])
        Rw[:, j] = Rl[:, j] if p < 0 else Rw[:, p] @ Rl[:, j]
    return Rw


def _local_translations(pos: np.ndarray, Rw: np.ndarray, parents: np.ndarray) -> np.ndarray:
    out = np.empty(pos.shape, np.float64)
    for j, p in enumerate(parents):
        out[:, j] = pos[:, j] if p < 0 else np.einsum("tji,tj->ti", Rw[:, p], pos[:, j] - pos[:, p])
    return out


def _to_u8(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return a
    if a.dtype.kind in "iu":
        a = a.astype(np.float64) / (65535.0 if a.size and a.max() > 255 else 255.0)
    else:
        a = np.nan_to_num(a.astype(np.float64))
        if a.size and a.max() > 1.5:
            a = a / 255.0
    return np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _fit(a: np.ndarray, h: int, w: int) -> np.ndarray:
    if a.shape[0] == h and a.shape[1] == w:
        return a
    yi = np.minimum((np.arange(h) * a.shape[0] / h).astype(np.int64), a.shape[0] - 1)
    xi = np.minimum((np.arange(w) * a.shape[1] / w).astype(np.int64), a.shape[1] - 1)
    return a[yi][:, xi]


def _cap(a: np.ndarray, limit: int) -> np.ndarray:
    h, w = a.shape[:2]
    if max(h, w) <= limit:
        return a
    s = limit / max(h, w)
    return _fit(a, max(1, int(h * s)), max(1, int(w * s)))


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(img: np.ndarray, level: int = 6) -> bytes:
    """Encode uint8 [H,W,C in 1|3|4] as an 8-bit PNG with Sub filtering."""
    a = np.ascontiguousarray(img, dtype=np.uint8)
    a = a[..., None] if a.ndim == 2 else a
    h, w, c = a.shape
    if c not in (1, 3, 4) or h < 1 or w < 1:
        raise GLBPackagerError("PNG needs [H,W,1|3|4] with positive size")
    rows = a.reshape(h, w * c)
    buf = np.empty((h, 1 + w * c), np.uint8)
    buf[:, 0] = 1
    buf[:, 1:] = rows
    buf[:, 1 + c:] = rows[:, c:] - rows[:, :-c]
    ihdr = struct.pack(">IIBBBBB", w, h, 8, {1: 0, 3: 2, 4: 6}[c], 0, 0, 0)
    return PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(buf.tobytes(), level)) + _chunk(b"IEND", b"")


def png_info(data: bytes) -> Tuple[int, int, int]:
    """Return (width, height, colour_type) from PNG bytes or raise GLBPackagerError."""
    if len(data) < 33 or data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        raise GLBPackagerError("not a PNG stream")
    w, h, _, ctype = struct.unpack(">IIBB", data[16:26])
    if w < 1 or h < 1:
        raise GLBPackagerError("PNG has empty size")
    return w, h, ctype


def _pack_textures(textures: Dict[str, Any], cfg: GLBConfig) -> Tuple[Dict[str, Tuple[bytes, int, int]], Optional[np.ndarray]]:
    tex = {str(k).lower(): _np(v) for k, v in (textures or {}).items() if v is not None}
    lim, out = cfg.max_texture_size, {}

    def rgb(a: np.ndarray) -> np.ndarray:
        a = _to_u8(a)
        a = np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
        a = np.repeat(a, 3, 2) if a.shape[2] == 1 else a[..., :3]
        return _cap(a, lim)

    for role, key in (("base", "albedo"), ("normal", "normal")):
        if key in tex and tex[key].ndim >= 2:
            a = rgb(tex[key])
            out[role] = (encode_png(a, cfg.png_level), a.shape[1], a.shape[0])
    given = {k: tex[k] for k in ("ao", "roughness", "metallic") if k in tex and tex[k].ndim >= 2}
    if given:
        hh, ww = max(v.shape[0] for v in given.values()), max(v.shape[1] for v in given.values())
        planes = []
        for key, default in (("ao", 255), ("roughness", 128), ("metallic", 0)):
            a = given.get(key)
            planes.append(np.full((hh, ww), default, np.uint8) if a is None else _fit(_to_u8(a if a.ndim == 2 else a[..., 0]), hh, ww))
        orm = _cap(np.stack(planes, -1), lim)
        out["orm"] = (encode_png(orm, cfg.png_level), orm.shape[1], orm.shape[0])
    lut = tex.get("spectral_lut")
    lut = np.nan_to_num(lut.astype(np.float32)) if (cfg.embed_spectral_lut and lut is not None and lut.ndim == 2) else None
    return out, lut


@dataclass
class _Skel:
    active: np.ndarray
    remap: np.ndarray
    parents: np.ndarray
    order: np.ndarray
    names: List[str]
    Rl: np.ndarray
    t: np.ndarray
    q: np.ndarray
    ibm: np.ndarray


@dataclass
class _Clip:
    name: str
    times: np.ndarray
    trans: Optional[np.ndarray]
    rot: Optional[np.ndarray]
    wts: Optional[np.ndarray]


@dataclass
class _Prepared:
    name: str
    positions: np.ndarray
    normals: np.ndarray
    uvs: Optional[np.ndarray]
    indices: np.ndarray
    joints: Optional[np.ndarray]
    weights: Optional[np.ndarray]
    skel: Optional[_Skel]
    morphs: List[Tuple[str, np.ndarray]]
    clips: List[_Clip]
    images: Dict[str, Tuple[bytes, int, int]]
    lut: Optional[np.ndarray]
    meta: Dict[str, Any]


def _build_skeleton(pkg: GLBAssetPackage, M: np.ndarray, scale: float, cfg: GLBConfig) -> Optional[_Skel]:
    if pkg.joint_parents is None or len(pkg.joint_parents) == 0:
        return None
    parents = _np(pkg.joint_parents, np.int64).reshape(-1)
    j_n = parents.size
    if parents.min() < -1 or parents.max() >= j_n:
        raise GLBPackagerError("joint_parents out of range")
    mask = np.ones(j_n, bool) if pkg.joint_mask is None else _np(pkg.joint_mask).astype(bool).reshape(-1)
    if mask.size != j_n:
        raise GLBPackagerError("joint_mask must have one entry per joint")
    if not mask.any():
        return None
    heads = _np(pkg.bone_heads, np.float64)
    if heads is None or heads.shape != (j_n, 3) or not np.isfinite(heads).all():
        raise GLBPackagerError("bone_heads must be finite [J,3] when joints are present")
    active, remap, par = _compact_parents(parents, mask)
    if active.size > min(cfg.max_joints, 65535):
        raise GLBPackagerError(f"{active.size} joints exceed the configured limit")
    order = _topo_order(par)
    q = np.tile(_IDENTITY_Q, (j_n, 1)) if pkg.joint_rotations is None else _np(pkg.joint_rotations, np.float64)
    if q.shape != (j_n, 4):
        raise GLBPackagerError("joint_rotations must be [J,4] wxyz")
    q = _conv_quat(_qnorm(q[active]), M)
    h = (heads[active] @ M.T) * scale
    Rl = quat_to_mat(q)
    Rw = _world_rotations(Rl[None], par, order)[0]
    t = _local_translations(h[None], Rw[None], par)[0]
    ibm = np.zeros((active.size, 4, 4))
    ibm[:, :3, :3] = Rw.transpose(0, 2, 1)
    ibm[:, :3, 3] = -np.einsum("jki,jk->ji", Rw, h)
    ibm[:, 3, 3] = 1.0
    names = list(pkg.joint_names) if pkg.joint_names is not None and len(pkg.joint_names) == j_n else [f"joint_{i}" for i in range(j_n)]
    return _Skel(active, remap, par, order, [str(names[i]) for i in active], Rl, t, q[:, [1, 2, 3, 0]], ibm)


def _skin_attributes(pkg: GLBAssetPackage, skel: _Skel, nv: int) -> Tuple[np.ndarray, np.ndarray]:
    si, sw = _np(pkg.skin_indices, np.int64), _np(pkg.skin_weights, np.float64)
    if si is None or sw is None or si.ndim != 2 or si.shape != sw.shape or si.shape[0] != nv:
        raise GLBPackagerError("skin_indices and skin_weights must both be [V,K]")
    if si.shape[1] < 4:
        pad = 4 - si.shape[1]
        si, sw = np.pad(si, ((0, 0), (0, pad)), constant_values=-1), np.pad(sw, ((0, 0), (0, pad)))
    si, sw = si[:, :4], sw[:, :4]
    jn = len(skel.remap)
    mapped = np.where((si >= 0) & (si < jn), skel.remap[np.clip(si, 0, jn - 1)], -1)
    w = np.where(mapped >= 0, np.nan_to_num(np.clip(sw, 0, None)), 0.0)
    empty = w.sum(1) <= 1e-12
    roots = np.flatnonzero(skel.parents < 0)
    w[empty] = 0.0
    w[empty, 0] = 1.0
    mapped[empty, 0] = int(roots[0]) if roots.size else 0
    w = w / w.sum(1, keepdims=True)
    return np.where(mapped >= 0, mapped, 0).astype(np.uint16), w.astype(np.float32)


def _morph_targets(pkg: GLBAssetPackage, raw: np.ndarray, M: np.ndarray, scale: float, src: np.ndarray, cfg: GLBConfig) -> List[Tuple[str, np.ndarray]]:
    out: List[Tuple[str, np.ndarray]] = []
    used: set = set()
    for group, suffix in ((pkg.facs_shapes or {}, ""), (pkg.bulge_shapes or {}, "__bulge")):
        for key, arr in group.items():
            a = _np(arr, np.float64)
            if a is None or a.shape != raw.shape or not np.isfinite(a).all():
                raise GLBPackagerError(f"morph shape {key!r} must be finite [V,3]")
            absolute = cfg.morph_mode == "absolute" or (cfg.morph_mode == "auto" and np.linalg.norm(a - raw) < np.linalg.norm(a))
            delta = ((a - raw) if absolute else a) @ M.T * scale
            name = str(key)
            name = name + suffix if name in used else name
            used.add(name)
            out.append((name, delta[src].astype(np.float32)))
    return out[: cfg.max_morph_targets]


def _select(arr: np.ndarray, skel: _Skel, d: int) -> np.ndarray:
    if arr.ndim != 3 or arr.shape[2] != d:
        raise GLBPackagerError(f"animation array must be [T,J,{d}]")
    if arr.shape[1] == len(skel.remap):
        return arr[:, skel.active]
    if arr.shape[1] == len(skel.active):
        return arr
    raise GLBPackagerError("animation joint count does not match the skeleton")


def _prepare_clips(pkg: GLBAssetPackage, skel: Optional[_Skel], ntargets: int, M: np.ndarray, scale: float) -> List[_Clip]:
    clips = list(pkg.clips or [])
    if pkg.animation_positions is not None or pkg.animation_rotations is not None or pkg.blendshape_weights is not None:
        clips.insert(0, GLBClip("Default", float(pkg.fps), pkg.animation_positions, pkg.animation_rotations, pkg.blendshape_weights))
    out: List[_Clip] = []
    used: set = set()
    for ci, c in enumerate(clips):
        fps = float(c.fps)
        if not math.isfinite(fps) or fps <= 0:
            raise GLBPackagerError(f"clip {c.name!r} has invalid fps")
        pos, rq, wt = _np(c.positions, np.float64), _np(c.rotations, np.float64), _np(c.blendshape_weights, np.float64)
        pos, rq = (None, None) if skel is None else (pos, rq)
        wt = wt if ntargets else None
        lens = {a.shape[0] for a in (pos, rq, wt) if a is not None}
        if not lens:
            continue
        if len(lens) != 1 or min(lens) < 1:
            raise GLBPackagerError(f"clip {c.name!r} needs consistent non-empty animation arrays")
        n_t = lens.pop()
        trans = rot = None
        if skel is not None and (pos is not None or rq is not None):
            if rq is not None:
                q = _conv_quat(_qnorm(_select(rq, skel, 4)), M)
                Rl = quat_to_mat(q)
                x = q[..., [1, 2, 3, 0]]
                if n_t > 1:
                    s = np.where(np.einsum("tjc,tjc->tj", x[1:], x[:-1]) < 0, -1.0, 1.0)
                    x = x * np.concatenate([np.ones((1, x.shape[1])), np.cumprod(s, axis=0)])[..., None]
                rot = x.astype(np.float32)
            else:
                Rl = np.broadcast_to(skel.Rl, (n_t,) + skel.Rl.shape)
            if pos is not None:
                p = (_select(pos, skel, 3) @ M.T) * scale
                trans = _local_translations(p, _world_rotations(Rl, skel.parents, skel.order), skel.parents).astype(np.float32)
        w = None
        if wt is not None:
            if wt.ndim != 2:
                raise GLBPackagerError("blendshape_weights must be [T,K]")
            w = np.zeros((n_t, ntargets), np.float32)
            k = min(ntargets, wt.shape[1])
            w[:, :k] = np.nan_to_num(wt[:, :k])
        name = str(c.name or f"clip_{ci}")
        while name in used:
            name += f"_{ci}"
        used.add(name)
        out.append(_Clip(name, (np.arange(n_t) / fps).astype(np.float32), trans, rot, w))
    return out


def _prepare(pkg: GLBAssetPackage, cfg: GLBConfig) -> _Prepared:
    M = axis_matrix(pkg.up_axis)
    scale = float(pkg.unit_scale_m) if pkg.unit_scale_m else 1.0
    if not math.isfinite(scale) or scale <= 0:
        raise GLBPackagerError("unit_scale_m must be positive and finite")
    raw = _np(pkg.vertices, np.float64)
    if raw is None or raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] == 0 or not np.isfinite(raw).all():
        raise GLBPackagerError("vertices must be finite [V,3]")
    nv = raw.shape[0]
    P = (raw @ M.T) * scale
    tri, corner, ncorner = triangulate_faces(pkg.faces)
    if tri.min() < 0 or tri.max() >= nv:
        raise GLBPackagerError("face indices out of range")
    if pkg.normals is not None:
        nrm = _np(pkg.normals, np.float64)
        if nrm.shape != raw.shape:
            raise GLBPackagerError("normals must be [V,3]")
        ln = np.linalg.norm(nrm @ M.T, axis=1, keepdims=True)
        N0 = np.where(ln > 1e-12, (nrm @ M.T) / np.maximum(ln, 1e-12), np.array([0.0, 1.0, 0.0]))
    else:
        N0 = _vertex_normals(P, tri)
    uv = _np(pkg.uvs, np.float64)
    if uv is not None:
        if uv.ndim != 2 or uv.shape[1] < 2:
            raise GLBPackagerError("uvs must be [N,2]")
        uv = np.nan_to_num(uv[:, :2]).copy()
        if cfg.flip_v:
            uv[:, 1] = 1.0 - uv[:, 1]
    if uv is not None and uv.shape[0] != nv and uv.shape[0] == ncorner:
        key = np.column_stack([tri.reshape(-1).astype(np.float64), uv[corner.reshape(-1)]])
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        src, out_uv, indices = uniq[:, 0].astype(np.int64), uniq[:, 1:], inv.reshape(-1)
    elif uv is None or uv.shape[0] == nv:
        src, out_uv, indices = np.arange(nv), uv, tri.reshape(-1)
    else:
        raise GLBPackagerError("uvs must be per-vertex [V,2] or per-corner")
    skel = _build_skeleton(pkg, M, scale, cfg)
    joints = weights = None
    if skel is not None:
        joints, weights = _skin_attributes(pkg, skel, nv)
        joints, weights = joints[src], weights[src]
    morphs = _morph_targets(pkg, raw, M, scale, src, cfg)
    meta_src = {k: v for k, v in (pkg.metadata or {}).items() if isinstance(v, (str, int, float, bool)) and (not isinstance(v, float) or math.isfinite(v))}
    meta = {"source_up_axis": str(pkg.up_axis or "Y"), "unit_scale_m_applied": scale, "fps": float(pkg.fps), "metadata": meta_src}
    images, lut = _pack_textures(pkg.textures, cfg)
    return _Prepared(str(pkg.name or "asset"), P[src].astype(np.float32), N0[src].astype(np.float32),
                     None if out_uv is None else out_uv.astype(np.float32), indices.astype(np.uint32), joints, weights, skel, morphs,
                     _prepare_clips(pkg, skel, len(morphs), M, scale), images, lut, meta)


class _Builder:
    """Accumulates the 4-byte aligned binary buffer, bufferViews and accessors."""

    def __init__(self) -> None:
        self.blob, self.views, self.accessors = bytearray(), [], []

    def view(self, raw: bytes, target: Optional[int] = None) -> int:
        self.blob.extend(b"\x00" * ((-len(self.blob)) % 4))
        entry: Dict[str, Any] = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(raw)}
        if target:
            entry["target"] = target
        self.blob.extend(raw)
        self.views.append(entry)
        return len(self.views) - 1

    def accessor(self, arr: np.ndarray, kind: str, *, target: Optional[int] = None, bounds: bool = False) -> int:
        a = np.ascontiguousarray(arr)
        if a.dtype.type not in _CODES:
            raise GLBPackagerError(f"unsupported accessor dtype {a.dtype}")
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        nc = _NCOMP[kind]
        if a.size % nc:
            raise GLBPackagerError("accessor size is not a multiple of its component count")
        count = a.size // nc
        acc: Dict[str, Any] = {"bufferView": self.view(a.tobytes(), target), "componentType": _CODES[a.dtype.type], "count": count, "type": kind}
        if bounds and count:
            flat = a.reshape(count, nc)
            acc["min"], acc["max"] = [float(v) for v in flat.min(0)], [float(v) for v in flat.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def finish(self) -> bytes:
        self.blob.extend(b"\x00" * ((-len(self.blob)) % 4))
        return bytes(self.blob)


def _build_document(prep: _Prepared, cfg: GLBConfig) -> Tuple[Dict[str, Any], bytes, Dict[str, float]]:
    b = _Builder()
    attrs = {"POSITION": b.accessor(prep.positions, "VEC3", target=ARRAY_BUFFER, bounds=True),
             "NORMAL": b.accessor(prep.normals, "VEC3", target=ARRAY_BUFFER)}
    if prep.uvs is not None:
        attrs["TEXCOORD_0"] = b.accessor(prep.uvs, "VEC2", target=ARRAY_BUFFER)
    if prep.skel is not None:
        attrs["JOINTS_0"] = b.accessor(prep.joints, "VEC4", target=ARRAY_BUFFER)
        attrs["WEIGHTS_0"] = b.accessor(prep.weights, "VEC4", target=ARRAY_BUFFER)
    prim: Dict[str, Any] = {"attributes": attrs, "indices": b.accessor(prep.indices, "SCALAR", target=ELEMENT_ARRAY_BUFFER), "mode": 4, "material": 0}
    mesh: Dict[str, Any] = {"name": prep.name, "primitives": [prim]}
    if prep.morphs:
        prim["targets"] = [{"POSITION": b.accessor(d, "VEC3", target=ARRAY_BUFFER, bounds=True)} for _, d in prep.morphs]
        mesh["weights"] = [0.0] * len(prep.morphs)
        mesh["extras"] = {"targetNames": [n for n, _ in prep.morphs]}
    images: List[Dict[str, Any]] = []
    textures: List[Dict[str, Any]] = []

    def tex(role: str, label: str) -> Optional[int]:
        if role not in prep.images:
            return None
        images.append({"name": f"{prep.name}_{label}", "mimeType": "image/png", "bufferView": b.view(prep.images[role][0])})
        textures.append({"sampler": 0, "source": len(images) - 1})
        return len(textures) - 1

    t_base, t_norm, t_orm = tex("base", "albedo"), tex("normal", "normal"), tex("orm", "orm")
    pbr: Dict[str, Any] = {"baseColorFactor": [1.0] * 4 if t_base is not None else [0.8, 0.8, 0.8, 1.0],
                           "metallicFactor": 1.0 if t_orm is not None else 0.0, "roughnessFactor": 1.0 if t_orm is not None else 0.5}
    material: Dict[str, Any] = {"name": f"{prep.name}_material", "doubleSided": False, "pbrMetallicRoughness": pbr}
    if t_base is not None:
        pbr["baseColorTexture"] = {"index": t_base}
    if t_orm is not None:
        pbr["metallicRoughnessTexture"] = {"index": t_orm}
        material["occlusionTexture"] = {"index": t_orm}
    if t_norm is not None:
        material["normalTexture"] = {"index": t_norm}
    if prep.lut is not None:
        lut = {"bufferView": b.view(prep.lut.astype("<f4").tobytes()), "shape": list(prep.lut.shape), "dtype": "float32"}
        if prep.lut.shape[1] == 31:
            lut["wavelength_nm"] = [400 + 10 * i for i in range(31)]
        material["extras"] = {"spectral_lut": lut}
    nodes: List[Dict[str, Any]] = [{"name": f"{prep.name}_mesh", "mesh": 0}]
    scene, skins = [0], []
    sk = prep.skel
    if sk is not None:
        ja = len(sk.parents)
        children: List[List[int]] = [[] for _ in range(ja)]
        for j, p in enumerate(sk.parents):
            if p >= 0:
                children[int(p)].append(1 + j)
            else:
                scene.append(1 + j)
        for j in range(ja):
            nd: Dict[str, Any] = {"name": sk.names[j], "translation": sk.t[j].tolist(), "rotation": sk.q[j].tolist()}
            if children[j]:
                nd["children"] = children[j]
            nodes.append(nd)
        skin: Dict[str, Any] = {"name": f"{prep.name}_skin", "joints": list(range(1, ja + 1)),
                                "inverseBindMatrices": b.accessor(np.ascontiguousarray(sk.ibm.transpose(0, 2, 1)).reshape(ja, 16).astype(np.float32), "MAT4")}
        roots = [1 + j for j, p in enumerate(sk.parents) if p < 0]
        if len(roots) == 1:
            skin["skeleton"] = roots[0]
        nodes[0]["skin"] = 0
        skins.append(skin)
    anims: List[Dict[str, Any]] = []
    for clip in prep.clips:
        tacc = b.accessor(clip.times, "SCALAR", bounds=True)
        samplers: List[Dict[str, Any]] = []
        channels: List[Dict[str, Any]] = []

        def chan(node: int, path: str, kind: str, arr: np.ndarray) -> None:
            samplers.append({"input": tacc, "interpolation": "LINEAR", "output": b.accessor(arr, kind)})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})

        for j in range(0 if sk is None else len(sk.parents)):
            if clip.trans is not None:
                chan(1 + j, "translation", "VEC3", clip.trans[:, j])
            if clip.rot is not None:
                chan(1 + j, "rotation", "VEC4", clip.rot[:, j])
        if clip.wts is not None:
            chan(0, "weights", "SCALAR", clip.wts.reshape(-1))
        anims.append({"name": clip.name, "samplers": samplers, "channels": channels})
    blob = b.finish()
    doc: Dict[str, Any] = {"asset": {"version": "2.0", "generator": cfg.generator, "extras": prep.meta}, "scene": 0,
                           "scenes": [{"name": prep.name, "nodes": scene}], "nodes": nodes, "meshes": [mesh], "materials": [material],
                           "accessors": b.accessors, "bufferViews": b.views, "buffers": [{"byteLength": len(blob)}]}
    if skins:
        doc["skins"] = skins
    if anims:
        doc["animations"] = anims
    if images:
        doc["images"], doc["textures"] = images, textures
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    stats = {"vertices": float(len(prep.positions)), "triangles": float(len(prep.indices) // 3), "joints": float(0 if sk is None else len(sk.parents)),
             "morph_targets": float(len(prep.morphs)), "clips": float(len(prep.clips)),
             "frames": float(sum(len(c.times) for c in prep.clips)), "images": float(len(images))}
    return doc, blob, stats


def pack_glb(doc: Dict[str, Any], blob: bytes) -> bytes:
    """Serialise a glTF document and binary buffer into a GLB container."""
    js = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    bn = bytes(blob) + b"\x00" * ((-len(blob)) % 4)
    total = 20 + len(js) + (8 + len(bn) if bn else 0)
    if total > 0xFFFFFFFF:
        raise GLBPackagerError("GLB exceeds the 4 GiB container limit")
    out = struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), CHUNK_JSON) + js
    return out + (struct.pack("<II", len(bn), CHUNK_BIN) + bn if bn else b"")


def parse_glb(data: bytes) -> Tuple[Dict[str, Any], bytes]:
    """Split a GLB container into (json document, binary chunk)."""
    if len(data) < 20:
        raise GLBPackagerError("GLB is shorter than its header")
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or total > len(data):
        raise GLBPackagerError("bad GLB header")
    pos, doc, blob = 12, None, b""
    while pos + 8 <= total:
        n, tag = struct.unpack_from("<II", data, pos)
        pos += 8
        chunk = data[pos:pos + n]
        if len(chunk) != n:
            raise GLBPackagerError("truncated GLB chunk")
        pos += n
        if tag == CHUNK_JSON and doc is None:
            try:
                doc = json.loads(chunk.decode("utf-8"))
            except ValueError as exc:
                raise GLBPackagerError(f"invalid JSON chunk: {exc}") from exc
        elif tag == CHUNK_BIN and not blob:
            blob = bytes(chunk)
    if doc is None:
        raise GLBPackagerError("GLB has no JSON chunk")
    return doc, blob


def read_glb(path: Union[str, Path]) -> Tuple[Dict[str, Any], bytes]:
    """Read a .glb file into (json document, binary chunk)."""
    return parse_glb(Path(path).read_bytes())


def accessor_array(doc: Dict[str, Any], blob: bytes, index: int) -> np.ndarray:
    """Decode accessor `index` to [count] (SCALAR) or [count, components] (matrices flattened column-major)."""
    acc = doc["accessors"][index]
    if "sparse" in acc:
        raise GLBPackagerError("sparse accessors are not supported")
    dt = np.dtype(_CTYPES[acc["componentType"]]).newbyteorder("<")
    nc, count = _NCOMP[acc["type"]], int(acc["count"])
    if "bufferView" not in acc:
        out = np.zeros((count, nc), dt)
    else:
        bv = doc["bufferViews"][acc["bufferView"]]
        off, esz = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0)), dt.itemsize * nc
        stride = int(bv.get("byteStride") or esz)
        if count > 0 and off + (count - 1) * stride + esz > len(blob):
            raise GLBPackagerError(f"accessor {index} reads past the buffer")
        out = np.ndarray((count, nc), dt, buffer=blob, offset=off, strides=(stride, dt.itemsize)).copy()
    if acc.get("normalized") and dt.kind in "iu":
        out = out.astype(np.float64) / np.iinfo(dt).max
    return out[:, 0] if nc == 1 else out


@dataclass(frozen=True)
class GLBCheck:
    name: str
    passed: bool
    message: str = ""
    blocking: bool = True


@dataclass(frozen=True)
class GLBValidationReport:
    path: str
    backend: str
    checks: Tuple[GLBCheck, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.blocking)

    def failures(self) -> List[GLBCheck]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> str:
        bad = self.failures()
        head = f"{self.path} [{self.backend}]: {'PASS' if self.passed else 'FAIL'} ({len(self.checks) - len(bad)}/{len(self.checks)})"
        return head + "".join(f"\n  - {c.name}: {c.message}" for c in bad)


def _node_worlds(doc: Dict[str, Any]) -> Optional[np.ndarray]:
    nodes = doc.get("nodes", [])
    n = len(nodes)
    parent = [-1] * n
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            if not 0 <= c < n or parent[c] != -1:
                return None
            parent[c] = i
    local = np.tile(np.eye(4), (n, 1, 1))
    for i, nd in enumerate(nodes):
        if "matrix" in nd:
            local[i] = np.array(nd["matrix"], np.float64).reshape(4, 4).T
        else:
            r = quat_to_mat(np.array(nd.get("rotation", [0, 0, 0, 1]), np.float64)[[3, 0, 1, 2]])
            local[i, :3, :3] = r * np.array(nd.get("scale", [1, 1, 1]), np.float64)
            local[i, :3, 3] = nd.get("translation", [0, 0, 0])
    world, stack, seen = local.copy(), [i for i in range(n) if parent[i] == -1], 0
    while stack:
        i = stack.pop()
        seen += 1
        for c in nodes[i].get("children", []):
            world[c] = world[i] @ local[c]
            stack.append(c)
    return world if seen == n else None


def _run_checks(doc: Dict[str, Any], blob: bytes, data: bytes, add: Any, force_fallback: bool) -> None:
    cache: Dict[int, np.ndarray] = {}

    def acc(i: int) -> np.ndarray:
        if i not in cache:
            cache[i] = accessor_array(doc, blob, i)
        return cache[i]

    accessors, nodes, skins, meshes = doc.get("accessors", []), doc.get("nodes", []), doc.get("skins", []), doc.get("meshes", [])
    bufs = doc.get("buffers", [])
    add("asset_version", doc.get("asset", {}).get("version") == "2.0")
    add("buffer", len(bufs) == 1 and "uri" not in bufs[0] and 0 <= len(blob) - bufs[0].get("byteLength", -1) < 4, "single embedded buffer")
    add("alignment", len(data) % 4 == 0 and all(v.get("byteOffset", 0) % 4 == 0 and v.get("byteOffset", 0) + v["byteLength"] <= len(blob)
                                               for v in doc.get("bufferViews", [])), "bufferViews aligned and in range")
    bad: List[str] = []
    for i, a in enumerate(accessors):
        arr = acc(i)
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            bad.append(f"{i}:non-finite")
        if "min" in a and "max" in a and arr.size:
            flat = arr.reshape(len(arr), -1).astype(np.float64)
            if not (np.allclose(flat.min(0), a["min"], rtol=1e-5, atol=1e-5) and np.allclose(flat.max(0), a["max"], rtol=1e-5, atol=1e-5)):
                bad.append(f"{i}:bounds")
    add("accessors", not bad, ", ".join(bad[:6]) or f"{len(accessors)} accessors")
    mesh_skin = {n["mesh"]: n["skin"] for n in nodes if "mesh" in n and "skin" in n}
    issues: List[str] = []
    for mi, mesh in enumerate(meshes):
        for prim in mesh["primitives"]:
            at = prim["attributes"]
            nv = len(acc(at["POSITION"]))
            if any(len(acc(a)) != nv for a in at.values()):
                issues.append("attribute counts differ")
            if "indices" in prim:
                ix = acc(prim["indices"])
                if ix.size % 3 or (ix.size and int(ix.max()) >= nv):
                    issues.append("indices invalid")
            if "NORMAL" in at and not np.allclose(np.linalg.norm(acc(at["NORMAL"]), axis=1), 1.0, atol=1e-3):
                issues.append("normals not unit")
            if "JOINTS_0" in at:
                sk = mesh_skin.get(mi)
                if sk is None or "WEIGHTS_0" not in at:
                    issues.append("JOINTS_0 without skin/WEIGHTS_0")
                else:
                    j, w = acc(at["JOINTS_0"]), acc(at["WEIGHTS_0"])
                    if j.size and int(j.max()) >= len(skins[sk]["joints"]):
                        issues.append("joint index out of range")
                    if (w < 0).any() or not np.allclose(w.sum(1), 1.0, atol=1e-3):
                        issues.append("weights not normalised")
            tg = prim.get("targets", [])
            if any(len(acc(t["POSITION"])) != nv for t in tg) or ("weights" in mesh and len(mesh["weights"]) != len(tg)):
                issues.append("morph targets inconsistent")
            if "material" in prim and not 0 <= prim["material"] < len(doc.get("materials", [])):
                issues.append("material index")
    add("meshes", not issues, "; ".join(sorted(set(issues))) or "primitives valid")
    worlds = _node_worlds(doc)
    add("node_hierarchy", worlds is not None, "acyclic single-parent node tree")
    issues = []
    for sk in skins:
        joints = sk["joints"]
        ibm = acc(sk["inverseBindMatrices"]) if "inverseBindMatrices" in sk else None
        if ibm is None or len(ibm) != len(joints):
            issues.append("inverseBindMatrices count")
            continue
        m = ibm.reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        if not np.allclose(m[:, 3, :], [0, 0, 0, 1], atol=1e-6):
            issues.append("IBM not column-major affine")
        if not np.allclose(m[:, :3, :3] @ m[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-4):
            issues.append("IBM rotation not orthonormal")
        if worlds is not None and np.abs(worlds[joints] @ m - np.eye(4)).max() > 1e-3:
            issues.append("bind pose * IBM != identity")
    add("skins", not issues, "; ".join(sorted(set(issues))) or f"{len(skins)} skins")
    issues = []
    for an in doc.get("animations", []):
        for ch in an["channels"]:
            s, node, path = an["samplers"][ch["sampler"]], ch["target"]["node"], ch["target"]["path"]
            if not 0 <= node < len(nodes) or path not in ("translation", "rotation", "scale", "weights"):
                issues.append("channel target")
                continue
            t, o = acc(s["input"]), acc(s["output"])
            if len(t) == 0 or (len(t) > 1 and not np.all(np.diff(t.astype(np.float64)) > 0)) or "min" not in accessors[s["input"]]:
                issues.append("sampler times")
            if path == "weights":
                tg = meshes[nodes[node]["mesh"]]["primitives"][0].get("targets", []) if "mesh" in nodes[node] else []
                good = bool(tg) and len(o) == len(t) * len(tg)
            else:
                good = len(o) == len(t)
            if not good:
                issues.append("sampler output count")
            if path == "rotation" and not np.allclose(np.linalg.norm(o, axis=1), 1.0, atol=1e-3):
                issues.append("rotation not unit")
    add("animations", not issues, "; ".join(sorted(set(issues))) or f"{len(doc.get('animations', []))} clips")
    issues = []
    ntex, imgs = len(doc.get("textures", [])), doc.get("images", [])
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        for r in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), mat.get("normalTexture"), mat.get("occlusionTexture")):
            if r is not None and not 0 <= r["index"] < ntex:
                issues.append("texture index")
    for tx in doc.get("textures", []):
        if not 0 <= tx["source"] < len(imgs):
            issues.append("image index")
    for im in imgs:
        bv = doc["bufferViews"][im["bufferView"]]
        off = bv.get("byteOffset", 0)
        try:
            png_info(blob[off:off + bv["byteLength"]])
        except GLBPackagerError as exc:
            issues.append(str(exc))
    add("materials", not issues, "; ".join(sorted(set(issues))) or "PBR textures embedded")
    loader = getattr(getattr(_pygltflib, "GLTF2", None), "load_from_bytes", None) if not force_fallback else None
    if loader is not None:
        try:
            with _quiet_pygltflib():
                loader(data)
            add("pygltflib_load", True, "", blocking=False)
        except Exception as exc:
            add("pygltflib_load", False, repr(exc), blocking=False)


def validate_glb(source: Union[str, Path, bytes], *, force_fallback: bool = False) -> GLBValidationReport:
    """Validate a GLB (path or bytes): container, accessors, skins, IBMs, morphs, animations, materials."""
    checks: List[GLBCheck] = []

    def add(name: str, ok: Any, msg: str = "", blocking: bool = True) -> None:
        checks.append(GLBCheck(name, bool(ok), msg, blocking))

    label = "<bytes>" if isinstance(source, (bytes, bytearray, memoryview)) else str(source)
    backend = "pygltflib" if (_pygltflib is not None and not force_fallback) else "native"
    try:
        data = bytes(source) if label == "<bytes>" else Path(source).read_bytes()
        doc, blob = parse_glb(data)
        add("container", True, f"{len(data)} bytes")
        _run_checks(doc, blob, data, add, force_fallback)
    except (OSError, GLBPackagerError, KeyError, IndexError, TypeError, ValueError) as exc:
        add("structure", False, f"{type(exc).__name__}: {exc}")
    return GLBValidationReport(label, backend, tuple(checks))


@contextlib.contextmanager
def _quiet_pygltflib():
    """Scoped filter for the harmless dataclasses_json 'uri' RuntimeWarning raised when decoding embedded GLB images."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*'NoneType' object value of non-optional type uri.*", category=RuntimeWarning)
        yield


def _pack_pygltflib(doc: Dict[str, Any], blob: bytes) -> Optional[bytes]:
    if _pygltflib is None:
        return None
    try:
        with _quiet_pygltflib():
            gltf = _pygltflib.GLTF2.from_dict(copy.deepcopy(doc))
        gltf.set_binary_blob(blob)
        out = gltf.save_to_bytes()
        return bytes(out) if isinstance(out, (bytes, bytearray)) else b"".join(out)
    except Exception:
        return None


@dataclass
class GLBBuild:
    data: bytes
    document: Dict[str, Any]
    blob: bytes
    backend: str
    stats: Dict[str, float]
    validation: GLBValidationReport


@dataclass
class GLBExportResult:
    path: Path
    backend: str
    size_bytes: int
    stats: Dict[str, float]
    validation: GLBValidationReport

    @property
    def ok(self) -> bool:
        return self.validation.passed


class GLBPackager:
    """Builds, writes and validates self-contained skinned glTF 2.0 binaries."""

    def __init__(self, config: Optional[GLBConfig] = None, **overrides: Any) -> None:
        self.config = (config or GLBConfig()).with_overrides(**overrides)

    def build(self, package: Any) -> GLBBuild:
        """Convert a package into validated GLB bytes (pygltflib writer first, native writer as exact fallback)."""
        pkg = package if isinstance(package, GLBAssetPackage) else glb_package_from(package)
        doc, blob, stats = _build_document(_prepare(pkg, self.config), self.config)
        data, backend, report = None, "native", None
        if not self.config.force_fallback:
            cand = _pack_pygltflib(doc, blob)
            if cand is not None:
                rep = validate_glb(cand)
                if rep.passed:
                    data, backend, report = cand, "pygltflib", rep
        if data is None:
            data = pack_glb(doc, blob)
            report = validate_glb(data, force_fallback=self.config.force_fallback)
        if self.config.strict and not report.passed:
            raise GLBPackagerError("GLB validation failed:\n" + report.summary())
        stats["bytes"] = float(len(data))
        return GLBBuild(data, doc, blob, backend, stats, report)

    def export(self, package: Any, path: Union[str, Path]) -> GLBExportResult:
        """Write the package to `path` (suffix forced to .glb)."""
        built = self.build(package)
        out = Path(path).with_suffix(".glb")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(built.data)
        return GLBExportResult(out, built.backend, len(built.data), built.stats, built.validation)

    def validate(self, source: Union[str, Path, bytes]) -> GLBValidationReport:
        """Validate a GLB file or bytes."""
        return validate_glb(source, force_fallback=self.config.force_fallback)


def export_glb(package: Any, path: Union[str, Path], **overrides: Any) -> GLBExportResult:
    """Export a USDAssetPackage / AssetBundle / GLBAssetPackage to a .glb file."""
    return GLBPackager(**overrides).export(package, path)
