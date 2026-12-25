"""Universal 3D/CAD/volumetric ingestor: meshes, point clouds, medical volumes, CAD B-Rep/CSG, UV atlas, tetrahedral synthesis."""
from __future__ import annotations

import base64
import bz2
import gzip
import importlib
import io
import json
import re
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote

import numpy as np

PathLike = Union[str, Path]
RawMesh = Dict[str, Any]

MESH_EXTENSIONS: Tuple[str, ...] = (".obj", ".stl", ".ply", ".glb", ".gltf", ".fbx", ".usd", ".usda", ".usdc", ".usdz", ".off")
POINT_EXTENSIONS: Tuple[str, ...] = (".pcd", ".las", ".laz", ".xyz", ".pts")
VOLUME_EXTENSIONS: Tuple[str, ...] = (".nii", ".nii.gz", ".nrrd", ".nhdr", ".dcm", ".mha", ".mhd")
CAD_EXTENSIONS: Tuple[str, ...] = (".dxf", ".step", ".stp", ".iges", ".igs")
OPTIONAL_BACKENDS: Tuple[str, ...] = (
    "trimesh", "open3d", "point_cloud_utils", "SimpleITK", "nibabel", "pydicom", "laspy", "ezdxf",
    "OCP", "manifold3d", "xatlas", "tetgen", "skimage.measure", "scipy.spatial", "scipy.ndimage", "pxr",
)

_BACKEND_CACHE: Dict[str, Any] = {}


class IngestError(RuntimeError):
    """Raised when an asset cannot be decoded into a valid canonical representation."""


class UnsupportedFormatError(IngestError):
    """Raised when no decoder (native or fallback) exists for a file format."""


def _backend(name: str) -> Any:
    """Lazily import an optional backend module, returning None when it is unavailable."""
    if name not in _BACKEND_CACHE:
        try:
            _BACKEND_CACHE[name] = importlib.import_module(name)
        except Exception:
            _BACKEND_CACHE[name] = None
    return _BACKEND_CACHE[name]


def ingest_backends() -> Dict[str, bool]:
    """Report which optional decoder/processing backends are importable."""
    return {name: _backend(name) is not None for name in OPTIONAL_BACKENDS}


def supported_formats() -> Dict[str, Tuple[str, ...]]:
    """Return the file extensions handled per asset domain."""
    return {"mesh": MESH_EXTENSIONS, "point_cloud": POINT_EXTENSIONS, "volume": VOLUME_EXTENSIONS, "cad": CAD_EXTENSIONS}


@dataclass
class IngestCertificate:
    """Proof-carrying validity record for an ingested asset."""

    finite: bool
    indices_valid: bool
    non_degenerate: bool
    watertight: bool
    boundary_edges: int
    non_manifold_edges: int
    euler_characteristic: int
    uv_valid: bool
    tets_valid: bool
    volume_valid: bool

    @property
    def ok(self) -> bool:
        """True when every structural invariant required for downstream use holds."""
        return bool(self.finite and self.indices_valid and self.uv_valid and self.tets_valid and self.volume_valid)


@dataclass
class IngestedAsset:
    """Canonical ingested 3D asset with optional surface, UV, volume and tetrahedral payloads."""

    kind: str
    source: str
    format: str
    vertices: np.ndarray
    faces: np.ndarray
    normals: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    uvs: Optional[np.ndarray] = None
    volume: Optional[np.ndarray] = None
    affine: Optional[np.ndarray] = None
    tet_vertices: Optional[np.ndarray] = None
    tets: Optional[np.ndarray] = None
    segments: Optional[np.ndarray] = None
    backends: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    certificate: Optional[IngestCertificate] = None

    @property
    def num_vertices(self) -> int:
        """Number of surface vertices or points."""
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        """Number of surface triangles."""
        return int(self.faces.shape[0])

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box (min, max) of the vertices."""
        if self.num_vertices == 0:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def is_watertight(self) -> bool:
        """True when every edge of the surface is shared by exactly two triangles."""
        if self.num_faces == 0:
            return False
        welded_vertices, welded_faces = position_welded_surface(self.vertices, self.faces)
        if len(welded_faces) == 0:
            return False
        boundary, non_manifold, _ = edge_manifold_stats(welded_faces, len(welded_vertices))
        return boundary == 0 and non_manifold == 0

    def to_torch(self, device: Optional[str] = None, dtype: Any = None) -> Dict[str, Any]:
        """Export all payload arrays as torch tensors (float32 by default, int64 indices)."""
        torch = _backend("torch")
        if torch is None:
            raise IngestError("torch is required for IngestedAsset.to_torch()")
        target = torch.device(device) if device is not None else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
        if target.type == "cuda" and target.index is None and torch.cuda.is_available():
            target = torch.device("cuda", torch.cuda.current_device())
        float_dtype = dtype if dtype is not None else torch.float32
        out: Dict[str, Any] = {}
        for name in ("vertices", "normals", "colors", "uvs", "volume", "affine", "tet_vertices", "segments"):
            value = getattr(self, name)
            if value is not None:
                out[name] = torch.as_tensor(np.ascontiguousarray(value), dtype=float_dtype, device=target)
        for name in ("faces", "tets"):
            value = getattr(self, name)
            if value is not None:
                out[name] = torch.as_tensor(np.ascontiguousarray(value), dtype=torch.int64, device=target)
        return out


def _attribute(values: Any, count: int, cols: int) -> Optional[np.ndarray]:
    """Coerce a per-vertex attribute to [count, cols] float64 or None when incompatible."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.size != count * cols or count == 0:
        return None
    return np.ascontiguousarray(arr.reshape(count, cols))


def _raw(vertices: Any, faces: Any = None, uvs: Any = None, colors: Any = None, normals: Any = None, **meta: Any) -> RawMesh:
    """Build the internal raw-geometry record shared by all decoders."""
    v = np.ascontiguousarray(np.asarray(vertices, dtype=np.float64).reshape(-1, 3))
    if faces is None:
        f = np.zeros((0, 3), dtype=np.int64)
    else:
        f = np.ascontiguousarray(np.asarray(faces, dtype=np.int64).reshape(-1, 3))
    col = _attribute(colors, len(v), 3)
    if col is not None and col.size and float(col.max()) > 1.0:
        col = col / (65535.0 if float(col.max()) > 255.0 else 255.0)
    return {"vertices": v, "faces": f, "uvs": _attribute(uvs, len(v), 2), "colors": col,
            "normals": _attribute(normals, len(v), 3), "meta": dict(meta)}


def _merge_raw(parts: Sequence[RawMesh]) -> RawMesh:
    """Concatenate raw geometry records, keeping attributes only when all parts carry them."""
    parts = [p for p in parts if len(p["vertices"]) > 0]
    if not parts:
        raise IngestError("no geometry found in asset")
    if len(parts) == 1:
        return parts[0]
    offsets = np.cumsum([0] + [len(p["vertices"]) for p in parts[:-1]])
    merged: RawMesh = {
        "vertices": np.concatenate([p["vertices"] for p in parts], axis=0),
        "faces": np.concatenate([p["faces"] + int(o) for p, o in zip(parts, offsets)], axis=0),
        "meta": {},
    }
    for key in ("uvs", "colors", "normals"):
        merged[key] = np.concatenate([p[key] for p in parts], axis=0) if all(p[key] is not None for p in parts) else None
    for p in parts:
        merged["meta"].update(p["meta"])
    merged["meta"]["parts"] = len(parts)
    return merged


def triangulate_polygons(counts: Any, indices: Any) -> np.ndarray:
    """Fan-triangulate a polygon soup given per-polygon vertex counts and a flat index list."""
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    if counts.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    valid = (counts >= 3) & (offsets + counts <= indices.size)
    ntri = np.where(valid, counts - 2, 0)
    total = int(ntri.sum())
    if total == 0:
        return np.zeros((0, 3), dtype=np.int64)
    poly = np.repeat(np.arange(counts.size), ntri)
    start = np.concatenate([[0], np.cumsum(ntri)[:-1]])
    local = np.arange(total) - np.repeat(start, ntri)
    base = offsets[poly]
    return np.stack([indices[base], indices[base + local + 1], indices[base + local + 2]], axis=1)


def weld_vertices(vertices: np.ndarray, faces: np.ndarray, tolerance: float, uvs: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Merge coincident (UV-seam aware) vertices and drop collapsed triangles; returns (keep_index, faces)."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(vertices) == 0:
        return np.zeros((0,), dtype=np.int64), faces
    key = np.round(vertices / tolerance) if tolerance > 0.0 else np.asarray(vertices, dtype=np.float64)
    if uvs is not None:
        key = np.concatenate([key, np.round(uvs * 1.0e6)], axis=1)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    keep = first[order]
    new_faces = rank[inverse][faces] if faces.size else faces
    if new_faces.size:
        good = (new_faces[:, 0] != new_faces[:, 1]) & (new_faces[:, 1] != new_faces[:, 2]) & (new_faces[:, 0] != new_faces[:, 2])
        new_faces = new_faces[good]
    return keep.astype(np.int64), new_faces


def compact_mesh(vertices: np.ndarray, faces: np.ndarray, attrs: Dict[str, Optional[np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Optional[np.ndarray]]]:
    """Drop vertices not referenced by any face and remap indices and attributes."""
    if faces.size == 0:
        return vertices, faces, attrs
    used = np.unique(faces)
    if used.size == len(vertices):
        return vertices, faces, attrs
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    return vertices[used], remap[faces], {k: (None if a is None else a[used]) for k, a in attrs.items()}


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals of a triangle mesh."""
    normals = np.zeros_like(vertices, dtype=np.float64)
    if faces.size:
        tri = vertices[faces]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for corner in range(3):
            np.add.at(normals, faces[:, corner], fn)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length > 1.0e-30, length, 1.0)


def edge_manifold_stats(faces: np.ndarray, num_vertices: int) -> Tuple[int, int, int]:
    """Return (boundary_edges, non_manifold_edges, euler_characteristic) of a triangle mesh."""
    if faces.size == 0:
        return 0, 0, 0
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    key = edges[:, 0] * np.int64(max(num_vertices, 1)) + edges[:, 1]
    unique, counts = np.unique(key, return_counts=True)
    euler = int(np.unique(faces).size) - int(unique.size) + int(len(faces))
    return int((counts == 1).sum()), int((counts > 2).sum()), euler


def _apply_affine(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 4x4 column-vector affine transform to [N,3] points."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _read_bytes(path: Path) -> bytes:
    """Read a file fully, transparently inflating gzip containers."""
    data = path.read_bytes()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


# ----------------------------------------------------------------------------------------------
# Standard mesh decoders: OBJ / STL / OFF / PLY
# ----------------------------------------------------------------------------------------------

def _load_obj(path: Path) -> RawMesh:
    """Decode Wavefront OBJ with polygon fans, negative indices, UV seams and vertex colors."""
    verts: List[Tuple[float, float, float]] = []
    cols: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    counts: List[int] = []
    f_v: List[int] = []
    f_t: List[int] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                p = line.split()
                if len(p) < 4:
                    continue
                verts.append((float(p[1]), float(p[2]), float(p[3])))
                if len(p) >= 7:
                    cols.append((float(p[4]), float(p[5]), float(p[6])))
            elif line.startswith("vt "):
                p = line.split()
                if len(p) >= 2:
                    uvs.append((float(p[1]), float(p[2]) if len(p) > 2 else 0.0))
            elif line.startswith("f "):
                tokens = line.split()[1:]
                if len(tokens) < 3:
                    continue
                counts.append(len(tokens))
                for token in tokens:
                    parts = token.split("/")
                    vi = int(parts[0])
                    f_v.append(vi - 1 if vi > 0 else len(verts) + vi)
                    if len(parts) > 1 and parts[1]:
                        ti = int(parts[1])
                        f_t.append(ti - 1 if ti > 0 else len(uvs) + ti)
                    else:
                        f_t.append(-1)
    if not verts:
        raise IngestError(f"OBJ file has no vertices: {path}")
    v = np.asarray(verts, dtype=np.float64)
    c = np.asarray(cols, dtype=np.float64) if len(cols) == len(verts) else None
    fv = np.asarray(f_v, dtype=np.int64)
    ft = np.asarray(f_t, dtype=np.int64)
    if fv.size and (fv.min() < 0 or fv.max() >= len(v)):
        raise IngestError(f"OBJ face index out of range: {path}")
    if uvs and ft.size and ft.min() >= 0 and ft.max() < len(uvs):
        uv = np.asarray(uvs, dtype=np.float64)
        combos, inverse = np.unique(np.stack([fv, ft], axis=1), axis=0, return_inverse=True)
        faces = triangulate_polygons(counts, np.asarray(inverse).reshape(-1))
        return _raw(v[combos[:, 0]], faces, uvs=uv[combos[:, 1]], colors=None if c is None else c[combos[:, 0]])
    return _raw(v, triangulate_polygons(counts, fv), colors=c)


def _load_stl(path: Path) -> RawMesh:
    """Decode binary or ASCII STL into a triangle soup (welded later)."""
    data = path.read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * count and count > 0:
            record = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
            tris = np.frombuffer(data, dtype=record, count=count, offset=84)["v"].astype(np.float64)
            return _raw(tris.reshape(-1, 3), np.arange(count * 3, dtype=np.int64).reshape(-1, 3))
    found = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
    if not found or len(found) % 3 != 0:
        raise IngestError(f"STL file is neither valid binary nor ASCII: {path}")
    v = np.asarray(found, dtype=np.float64)
    return _raw(v, np.arange(len(v), dtype=np.int64).reshape(-1, 3))


def _load_off(path: Path) -> RawMesh:
    """Decode Geomview OFF polygon meshes."""
    lines = [ln.split("#")[0].split() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines or lines[0][0].upper() != "OFF":
        raise IngestError(f"unsupported OFF header: {path}")
    head = lines[0][1:]
    cursor = 1
    if len(head) < 2:
        head = lines[1]
        cursor = 2
    nv, nf = int(head[0]), int(head[1])
    if len(lines) < cursor + nv + nf:
        raise IngestError(f"truncated OFF file: {path}")
    v = np.asarray([ln[:3] for ln in lines[cursor:cursor + nv]], dtype=np.float64)
    counts: List[int] = []
    flat: List[int] = []
    for ln in lines[cursor + nv:cursor + nv + nf]:
        n = int(ln[0])
        counts.append(n)
        flat.extend(int(t) for t in ln[1:1 + n])
    return _raw(v, triangulate_polygons(counts, flat))


_PLY_TYPES: Dict[str, str] = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _ply_binary_element(body: bytes, offset: int, count: int, props: List[Tuple[str, str, str, str]], endian: str) -> Tuple[Dict[str, Any], int]:
    """Decode one binary PLY element; returns (property -> array or list of arrays, new offset)."""
    if count == 0:
        return {name: np.zeros((0,)) for _, name, _, _ in props}, offset
    widths: List[int] = []
    probe = offset
    for kind, _, typ, ctyp in props:
        if kind == "list":
            n = int(np.frombuffer(body, dtype=endian + ctyp, count=1, offset=probe)[0])
            probe += np.dtype(ctyp).itemsize + n * np.dtype(typ).itemsize
            widths.append(n)
        else:
            probe += np.dtype(typ).itemsize
            widths.append(-1)
    fields: List[Tuple[Any, ...]] = []
    for (kind, name, typ, ctyp), n in zip(props, widths):
        if kind == "list":
            fields.append((name + "__n", endian + ctyp))
            fields.append((name, endian + typ, (n,)))
        else:
            fields.append((name, endian + typ))
    dtype = np.dtype(fields)
    if offset + dtype.itemsize * count <= len(body):
        table = np.frombuffer(body, dtype=dtype, count=count, offset=offset)
        uniform = all(bool(np.all(table[name + "__n"] == n)) for (kind, name, _, _), n in zip(props, widths) if kind == "list")
        if uniform:
            return {name: table[name] for _, name, _, _ in props}, offset + dtype.itemsize * count
    out: Dict[str, Any] = {name: [] for _, name, _, _ in props}
    for _ in range(count):
        for kind, name, typ, ctyp in props:
            if kind == "list":
                n = int(np.frombuffer(body, dtype=endian + ctyp, count=1, offset=offset)[0])
                offset += np.dtype(ctyp).itemsize
                out[name].append(np.frombuffer(body, dtype=endian + typ, count=n, offset=offset))
                offset += n * np.dtype(typ).itemsize
            else:
                out[name].append(np.frombuffer(body, dtype=endian + typ, count=1, offset=offset)[0])
                offset += np.dtype(typ).itemsize
    for kind, name, _, _ in props:
        if kind == "scalar":
            out[name] = np.asarray(out[name])
    return out, offset


def _ply_ascii_element(tokens: List[bytes], cursor: int, count: int, props: List[Tuple[str, str, str, str]]) -> Tuple[Dict[str, Any], int]:
    """Decode one ASCII PLY element from a flat token stream."""
    if all(kind == "scalar" for kind, _, _, _ in props):
        width = len(props)
        table = np.asarray(tokens[cursor:cursor + count * width], dtype=np.float64).reshape(count, width)
        return {name: table[:, i] for i, (_, name, _, _) in enumerate(props)}, cursor + count * width
    out: Dict[str, Any] = {name: [] for _, name, _, _ in props}
    for _ in range(count):
        for kind, name, _, _ in props:
            if kind == "list":
                n = int(tokens[cursor])
                out[name].append(np.asarray(tokens[cursor + 1:cursor + 1 + n], dtype=np.float64))
                cursor += 1 + n
            else:
                out[name].append(float(tokens[cursor]))
                cursor += 1
    for kind, name, _, _ in props:
        if kind == "scalar":
            out[name] = np.asarray(out[name], dtype=np.float64)
    return out, cursor


def _ply_columns(element: Dict[str, Any], names: Sequence[str]) -> Optional[np.ndarray]:
    """Stack named scalar PLY properties into a float64 matrix, or None when any is missing."""
    if not all(name in element for name in names):
        return None
    return np.stack([np.asarray(element[name], dtype=np.float64) for name in names], axis=1)


def _load_ply(path: Path) -> RawMesh:
    """Decode ASCII/binary PLY meshes and point clouds with normals, colors and UVs."""
    data = path.read_bytes()
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise IngestError(f"not a PLY file: {path}")
    newline = data.find(b"\n", end)
    body = data[newline + 1:] if newline >= 0 else b""
    fmt = "ascii"
    elements: List[Tuple[str, int, List[Tuple[str, str, str, str]]]] = []
    for line in data[:end].decode("ascii", "replace").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "format" and len(t) > 1:
            fmt = t[1]
        elif t[0] == "element" and len(t) > 2:
            elements.append((t[1], int(t[2]), []))
        elif t[0] == "property" and elements:
            try:
                if t[1] == "list":
                    elements[-1][2].append(("list", t[4], _PLY_TYPES[t[3]], _PLY_TYPES[t[2]]))
                else:
                    elements[-1][2].append(("scalar", t[2], _PLY_TYPES[t[1]], ""))
            except (KeyError, IndexError) as exc:
                raise IngestError(f"unsupported PLY property '{line}' in {path}") from exc
    decoded: Dict[str, Dict[str, Any]] = {}
    try:
        if fmt == "ascii":
            tokens = body.split()
            cursor = 0
            for name, count, props in elements:
                decoded[name], cursor = _ply_ascii_element(tokens, cursor, count, props)
        else:
            endian = ">" if fmt == "binary_big_endian" else "<"
            offset = 0
            for name, count, props in elements:
                decoded[name], offset = _ply_binary_element(body, offset, count, props, endian)
    except (ValueError, IndexError) as exc:
        raise IngestError(f"corrupt PLY payload in {path}: {exc}") from exc
    vertex = decoded.get("vertex")
    xyz = None if vertex is None else _ply_columns(vertex, ("x", "y", "z"))
    if xyz is None:
        raise IngestError(f"PLY file has no vertex positions: {path}")
    uv = None
    for pair in (("s", "t"), ("u", "v"), ("texture_u", "texture_v")):
        uv = _ply_columns(vertex, pair)
        if uv is not None:
            break
    faces = np.zeros((0, 3), dtype=np.int64)
    face_element = decoded.get("face", {})
    for key in ("vertex_indices", "vertex_index"):
        if key in face_element:
            lists = face_element[key]
            if isinstance(lists, np.ndarray) and lists.ndim == 2:
                faces = triangulate_polygons(np.full(lists.shape[0], lists.shape[1]), lists.reshape(-1))
            elif len(lists) > 0:
                faces = triangulate_polygons([len(item) for item in lists], np.concatenate(lists))
            break
    return _raw(xyz, faces, uvs=uv, colors=_ply_columns(vertex, ("red", "green", "blue")),
                normals=_ply_columns(vertex, ("nx", "ny", "nz")))


# ----------------------------------------------------------------------------------------------
# glTF 2.0 / GLB decoder
# ----------------------------------------------------------------------------------------------

_GLTF_COMPONENT: Dict[int, str] = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GLTF_WIDTH: Dict[str, int] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _gltf_view(doc: Dict[str, Any], buffers: List[bytes], view_index: int, offset: int, dtype: np.dtype, count: int, width: int) -> np.ndarray:
    """Read a (possibly interleaved) bufferView region as a [count, width] array."""
    if count == 0:
        return np.zeros((0, width), dtype=dtype)
    view = doc["bufferViews"][view_index]
    buffer = buffers[view["buffer"]]
    start = int(view.get("byteOffset", 0)) + int(offset)
    item = dtype.itemsize * width
    stride = int(view.get("byteStride") or item)
    if stride == item:
        return np.frombuffer(buffer, dtype=dtype, count=count * width, offset=start).reshape(count, width)
    raw = np.frombuffer(buffer, dtype=np.uint8, count=stride * (count - 1) + item, offset=start)
    index = np.arange(count)[:, None] * stride + np.arange(item)[None, :]
    return np.ascontiguousarray(raw[index]).view(dtype).reshape(count, width)


def _gltf_accessor(doc: Dict[str, Any], buffers: List[bytes], index: int) -> np.ndarray:
    """Decode a glTF accessor (with sparse overrides and normalization) to float64 [count, width]."""
    acc = doc["accessors"][index]
    dtype = np.dtype(_GLTF_COMPONENT[acc["componentType"]])
    width = _GLTF_WIDTH[acc["type"]]
    count = int(acc["count"])
    if "bufferView" in acc:
        arr = _gltf_view(doc, buffers, acc["bufferView"], acc.get("byteOffset", 0), dtype, count, width).astype(np.float64)
    else:
        arr = np.zeros((count, width), dtype=np.float64)
    sparse = acc.get("sparse")
    if sparse and int(sparse.get("count", 0)) > 0:
        n = int(sparse["count"])
        idx_dtype = np.dtype(_GLTF_COMPONENT[sparse["indices"]["componentType"]])
        idx = _gltf_view(doc, buffers, sparse["indices"]["bufferView"], sparse["indices"].get("byteOffset", 0), idx_dtype, n, 1)
        val = _gltf_view(doc, buffers, sparse["values"]["bufferView"], sparse["values"].get("byteOffset", 0), dtype, n, width)
        arr[idx.reshape(-1).astype(np.int64)] = val.astype(np.float64)
    if acc.get("normalized") and dtype.kind in "iu":
        arr = np.maximum(arr / float(np.iinfo(dtype).max), -1.0)
    return arr


def _quaternion_matrix(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a unit quaternion given as (x, y, z, w)."""
    x, y, z, w = (float(c) for c in q)
    norm = (x * x + y * y + z * z + w * w) ** 0.5
    if norm < 1.0e-30:
        return np.eye(3)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _gltf_node_matrix(node: Dict[str, Any]) -> np.ndarray:
    """Local 4x4 transform of a glTF node from its matrix or TRS properties."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _quaternion_matrix(node.get("rotation", (0.0, 0.0, 0.0, 1.0))) * np.asarray(node.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64)[None, :]
    m[:3, 3] = np.asarray(node.get("translation", (0.0, 0.0, 0.0)), dtype=np.float64)
    return m


def _gltf_primitive(doc: Dict[str, Any], buffers: List[bytes], prim: Dict[str, Any], matrix: np.ndarray) -> Optional[RawMesh]:
    """Decode one triangle-topology primitive in world space."""
    attrs = prim.get("attributes", {})
    mode = int(prim.get("mode", 4))
    if "POSITION" not in attrs or mode not in (4, 5, 6):
        return None
    if "KHR_draco_mesh_compression" in prim.get("extensions", {}):
        raise IngestError("Draco-compressed glTF primitives require the trimesh/DracoPy decoder")
    pos = _gltf_accessor(doc, buffers, attrs["POSITION"])[:, :3]
    if "indices" in prim:
        idx = _gltf_accessor(doc, buffers, prim["indices"]).reshape(-1).astype(np.int64)
    else:
        idx = np.arange(len(pos), dtype=np.int64)
    if mode == 4:
        faces = idx[: (idx.size // 3) * 3].reshape(-1, 3)
    elif idx.size < 3:
        return None
    elif mode == 5:
        k = np.arange(idx.size - 2)
        odd = (k % 2) == 1
        faces = np.stack([idx[k], np.where(odd, idx[k + 2], idx[k + 1]), np.where(odd, idx[k + 1], idx[k + 2])], axis=1)
    else:
        k = np.arange(1, idx.size - 1)
        faces = np.stack([np.full(k.size, idx[0]), idx[k], idx[k + 1]], axis=1)
    linear = matrix[:3, :3]
    if np.linalg.det(linear) < 0.0:
        faces = faces[:, ::-1]
    normals = None
    if "NORMAL" in attrs:
        normals = _gltf_accessor(doc, buffers, attrs["NORMAL"])[:, :3] @ np.linalg.pinv(linear)
        normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-30)
    uvs = _gltf_accessor(doc, buffers, attrs["TEXCOORD_0"])[:, :2] if "TEXCOORD_0" in attrs else None
    colors = _gltf_accessor(doc, buffers, attrs["COLOR_0"])[:, :3] if "COLOR_0" in attrs else None
    return _raw(_apply_affine(pos, matrix), faces, uvs=uvs, colors=colors, normals=normals)


def _load_gltf(path: Path) -> RawMesh:
    """Decode glTF 2.0 (.gltf with external/embedded buffers, or binary .glb) scene geometry."""
    data = path.read_bytes()
    glb_bin: Optional[bytes] = None
    if data[:4] == b"glTF":
        if len(data) < 20:
            raise IngestError(f"truncated GLB container: {path}")
        doc: Optional[Dict[str, Any]] = None
        cursor = 12
        while cursor + 8 <= len(data):
            length, kind = struct.unpack_from("<II", data, cursor)
            chunk = data[cursor + 8:cursor + 8 + length]
            if kind == 0x4E4F534A:
                doc = json.loads(chunk.decode("utf-8"))
            elif kind == 0x004E4942 and glb_bin is None:
                glb_bin = chunk
            cursor += 8 + length + ((4 - length % 4) % 4)
        if doc is None:
            raise IngestError(f"GLB container has no JSON chunk: {path}")
    else:
        doc = json.loads(data.decode("utf-8-sig"))
    buffers: List[bytes] = []
    for entry in doc.get("buffers", []):
        uri = entry.get("uri")
        if uri is None:
            if glb_bin is None:
                raise IngestError(f"glTF buffer without uri outside a GLB container: {path}")
            buffers.append(glb_bin)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((path.parent / unquote(uri)).read_bytes())
    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes", [])
    if scenes:
        roots = list(scenes[min(int(doc.get("scene", 0)), len(scenes) - 1)].get("nodes", []))
    else:
        children = {c for node in nodes for c in node.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    parts: List[RawMesh] = []
    stack: List[Tuple[int, np.ndarray]] = [(int(r), np.eye(4, dtype=np.float64)) for r in roots]
    visited = 0
    try:
        while stack and visited <= 4 * max(len(nodes), 1):
            index, parent = stack.pop()
            visited += 1
            node = nodes[index]
            world = parent @ _gltf_node_matrix(node)
            if "mesh" in node:
                for prim in doc["meshes"][node["mesh"]].get("primitives", []):
                    part = _gltf_primitive(doc, buffers, prim, world)
                    if part is not None:
                        parts.append(part)
            stack.extend((int(c), world) for c in node.get("children", []))
        if not nodes:
            for mesh in doc.get("meshes", []):
                for prim in mesh.get("primitives", []):
                    part = _gltf_primitive(doc, buffers, prim, np.eye(4, dtype=np.float64))
                    if part is not None:
                        parts.append(part)
    except (KeyError, IndexError, ValueError) as exc:
        raise IngestError(f"malformed glTF document {path}: {exc}") from exc
    return _merge_raw(parts)


# ----------------------------------------------------------------------------------------------
# FBX (binary + ASCII) and USD (pxr / USDA text) decoders, generic trimesh bridge
# ----------------------------------------------------------------------------------------------

_FBX_SCALAR: Dict[str, str] = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}
_FBX_ARRAY: Dict[str, str] = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "u1"}
FbxNode = Tuple[str, List[Any], List[Any]]


def _fbx_read_node(data: bytes, pos: int, wide: bool) -> Tuple[Optional[FbxNode], int]:
    """Parse one binary FBX node record; returns (node or None for a sentinel, next offset)."""
    head = 25 if wide else 13
    if pos + head > len(data):
        return None, len(data)
    end, nprops, plen = struct.unpack_from("<QQQ" if wide else "<III", data, pos)
    name_len = data[pos + head - 1]
    if end == 0:
        return None, pos + head
    p = pos + head
    name = data[p:p + name_len].decode("ascii", "replace")
    p += name_len
    props_end = p + plen
    props: List[Any] = []
    for _ in range(nprops):
        code = chr(data[p])
        p += 1
        if code in _FBX_SCALAR:
            fmt = _FBX_SCALAR[code]
            props.append(struct.unpack_from(fmt, data, p)[0])
            p += struct.calcsize(fmt)
        elif code in _FBX_ARRAY:
            length, encoding, clen = struct.unpack_from("<III", data, p)
            p += 12
            payload = data[p:p + clen]
            p += clen
            if encoding == 1:
                payload = zlib.decompress(payload)
            props.append(np.frombuffer(payload, dtype=_FBX_ARRAY[code], count=length))
        elif code in "SR":
            length = struct.unpack_from("<I", data, p)[0]
            p += 4
            payload = data[p:p + length]
            p += length
            props.append(payload.decode("utf-8", "replace") if code == "S" else payload)
        else:
            raise IngestError(f"unknown FBX property type code '{code}'")
    p = props_end
    children: List[Any] = []
    while p < end:
        child, p = _fbx_read_node(data, p, wide)
        if child is None:
            break
        children.append(child)
    return (name, props, children), int(end)


def _fbx_child(node: FbxNode, name: str) -> Optional[FbxNode]:
    """First direct child of an FBX node with the given name."""
    for child in node[2]:
        if child[0] == name:
            return child
    return None


def _fbx_geometries(nodes: Sequence[FbxNode], out: List[FbxNode]) -> None:
    """Collect every node carrying Vertices and PolygonVertexIndex arrays."""
    for node in nodes:
        if _fbx_child(node, "Vertices") is not None and _fbx_child(node, "PolygonVertexIndex") is not None:
            out.append(node)
        _fbx_geometries(node[2], out)


def _euler_xyz_matrix(degrees: Sequence[float]) -> np.ndarray:
    """Rotation matrix for FBX default eEulerXYZ order (X applied first)."""
    rx, ry, rz = (float(np.radians(a)) for a in degrees)
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return mz @ my @ mx


def _fbx_model_matrix(model: FbxNode) -> np.ndarray:
    """Local transform T * R_pre * R_lcl * S of an FBX Model node (pivots/offsets not applied)."""
    values: Dict[str, Tuple[float, float, float]] = {}
    props70 = _fbx_child(model, "Properties70")
    if props70 is not None:
        for entry in props70[2]:
            p = entry[1]
            if entry[0] == "P" and len(p) >= 7 and isinstance(p[0], str):
                try:
                    values[p[0]] = (float(p[4]), float(p[5]), float(p[6]))
                except (TypeError, ValueError):
                    continue
    m = np.eye(4, dtype=np.float64)
    rotation = _euler_xyz_matrix(values.get("PreRotation", (0.0, 0.0, 0.0))) @ _euler_xyz_matrix(values.get("Lcl Rotation", (0.0, 0.0, 0.0)))
    m[:3, :3] = rotation * np.asarray(values.get("Lcl Scaling", (1.0, 1.0, 1.0)), dtype=np.float64)[None, :]
    m[:3, 3] = np.asarray(values.get("Lcl Translation", (0.0, 0.0, 0.0)), dtype=np.float64)
    return m


def _fbx_polygons(vertices: np.ndarray, poly_index: np.ndarray) -> np.ndarray:
    """Triangulate an FBX PolygonVertexIndex stream (negative index terminates a polygon)."""
    ends = poly_index < 0
    index = np.where(ends, -poly_index - 1, poly_index)
    end_pos = np.nonzero(ends)[0]
    if end_pos.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    counts = np.diff(np.concatenate([[-1], end_pos]))
    faces = triangulate_polygons(counts, index[: int(end_pos[-1]) + 1])
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise IngestError("FBX polygon index out of range")
    return faces


def _load_fbx(path: Path) -> RawMesh:
    """Decode FBX geometry (binary 7.x with model transforms; ASCII geometry blocks)."""
    data = path.read_bytes()
    parts: List[RawMesh] = []
    if data.startswith(b"Kaydara FBX Binary"):
        version = struct.unpack_from("<I", data, 23)[0]
        wide = version >= 7500
        roots: List[FbxNode] = []
        pos = 27
        try:
            while pos < len(data):
                node, pos = _fbx_read_node(data, pos, wide)
                if node is None:
                    break
                roots.append(node)
        except (struct.error, zlib.error, IndexError, ValueError) as exc:
            raise IngestError(f"corrupt binary FBX {path}: {exc}") from exc
        models: Dict[int, FbxNode] = {}
        parent_of: Dict[int, int] = {}
        for root in roots:
            if root[0] == "Objects":
                for obj in root[2]:
                    if obj[0] == "Model" and obj[1] and isinstance(obj[1][0], (int, np.integer)):
                        models[int(obj[1][0])] = obj
            elif root[0] == "Connections":
                for link in root[2]:
                    p = link[1]
                    if len(p) >= 3 and p[0] == "OO":
                        parent_of[int(p[1])] = int(p[2])
        geometries: List[FbxNode] = []
        _fbx_geometries(roots, geometries)
        for geom in geometries:
            v = np.asarray(_fbx_child(geom, "Vertices")[1][0], dtype=np.float64).reshape(-1, 3)
            faces = _fbx_polygons(v, np.asarray(_fbx_child(geom, "PolygonVertexIndex")[1][0], dtype=np.int64))
            world = np.eye(4, dtype=np.float64)
            if geom[0] == "Model":
                world = _fbx_model_matrix(geom)
            current = int(geom[1][0]) if geom[1] and isinstance(geom[1][0], (int, np.integer)) else None
            depth = 0
            while current is not None and depth < 256:
                current = parent_of.get(current)
                if current is not None and current in models:
                    world = _fbx_model_matrix(models[current]) @ world
                depth += 1
            if np.linalg.det(world[:3, :3]) < 0.0:
                faces = faces[:, ::-1]
            parts.append(_raw(_apply_affine(v, world), faces, fbx_version=int(version)))
    else:
        text = data.decode("utf-8", "replace")
        number_list = r"((?:\s*[-+0-9.eE]+\s*,?)+)"
        vert_blocks = re.findall(r"Vertices:\s*(?:\*\d+\s*\{\s*a:)?" + number_list, text)
        index_blocks = re.findall(r"PolygonVertexIndex:\s*(?:\*\d+\s*\{\s*a:)?" + number_list, text)
        for vert_text, index_text in zip(vert_blocks, index_blocks):
            v = _usda_numbers(vert_text, np.float64)
            idx = _usda_numbers(index_text, np.int64)
            v = v[: (v.size // 3) * 3].reshape(-1, 3)
            parts.append(_raw(v, _fbx_polygons(v, idx), transforms_applied=False))
    if not parts:
        raise IngestError(f"FBX file contains no polygon geometry: {path}")
    return _merge_raw(parts)


def _usda_numbers(text: str, dtype: Any) -> np.ndarray:
    """Extract every numeric literal of a USDA array body."""
    return np.asarray(re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text), dtype=np.float64).astype(dtype)


def _load_usda_text(text: str) -> RawMesh:
    """Decode Mesh prims from USDA text (points/faceVertexCounts/faceVertexIndices; no xform stack)."""
    points = re.findall(r"point3[fdh]\[\]\s+points\s*=\s*\[(.*?)\]", text, flags=re.S)
    counts = re.findall(r"int\[\]\s+faceVertexCounts\s*=\s*\[(.*?)\]", text, flags=re.S)
    indices = re.findall(r"int\[\]\s+faceVertexIndices\s*=\s*\[(.*?)\]", text, flags=re.S)
    if not points or len(points) != len(counts) or len(points) != len(indices):
        raise IngestError("USDA text has no decodable Mesh prims")
    parts = []
    for p_text, c_text, i_text in zip(points, counts, indices):
        v = _usda_numbers(p_text, np.float64)
        v = v[: (v.size // 3) * 3].reshape(-1, 3)
        parts.append(_raw(v, triangulate_polygons(_usda_numbers(c_text, np.int64), _usda_numbers(i_text, np.int64)), transforms_applied=False))
    return _merge_raw(parts)


def _load_usd(path: Path) -> Tuple[RawMesh, str]:
    """Decode USD/USDA/USDC/USDZ meshes via pxr when present, else the USDA text decoder."""
    usd = _backend("pxr.Usd")
    usd_geom = _backend("pxr.UsdGeom")
    if usd is not None and usd_geom is not None:
        stage = usd.Stage.Open(str(path))
        if stage is None:
            raise IngestError(f"pxr failed to open USD stage: {path}")
        parts: List[RawMesh] = []
        for prim in stage.Traverse():
            if not prim.IsA(usd_geom.Mesh):
                continue
            mesh = usd_geom.Mesh(prim)
            pts, counts, idx = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
            if pts is None or counts is None or idx is None or len(pts) == 0:
                continue
            m = np.array(usd_geom.Xformable(prim).ComputeLocalToWorldTransform(usd.TimeCode.Default()), dtype=np.float64).reshape(4, 4)
            v = np.asarray(pts, dtype=np.float64).reshape(-1, 3) @ m[:3, :3] + m[3, :3]
            faces = triangulate_polygons(np.asarray(counts), np.asarray(idx))
            left_handed = str(mesh.GetOrientationAttr().Get()) == "leftHanded"
            if (np.linalg.det(m[:3, :3]) < 0.0) != left_handed:
                faces = faces[:, ::-1]
            parts.append(_raw(v, faces))
        return _merge_raw(parts), "pxr"
    data = path.read_bytes()
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith((".usda", ".usd"))]
            payloads = [archive.read(n) for n in names]
        texts = [p for p in payloads if not p.startswith(b"PXR-USDC")]
        if not texts:
            raise IngestError(f"USDZ contains only binary crate layers; install usd-core (pxr): {path}")
        data = texts[0]
    if data.startswith(b"PXR-USDC"):
        raise IngestError(f"binary USD crate requires usd-core (pxr): {path}")
    return _load_usda_text(data.decode("utf-8", "replace")), "usda-text"


def _load_trimesh(path: Path) -> RawMesh:
    """Decode any trimesh-supported format as a single concatenated triangle mesh."""
    trimesh = _backend("trimesh")
    if trimesh is None:
        raise UnsupportedFormatError(f"no decoder available for '{path.suffix}' (trimesh not installed)")
    try:
        mesh = trimesh.load(str(path), force="mesh", process=False)
    except Exception as exc:
        raise IngestError(f"trimesh failed to decode {path}: {exc}") from exc
    vertices = getattr(mesh, "vertices", None)
    if vertices is None or len(vertices) == 0:
        raise IngestError(f"trimesh decoded no geometry from {path}")
    faces = getattr(mesh, "faces", None)
    return _raw(np.asarray(vertices), None if faces is None else np.asarray(faces))


# ----------------------------------------------------------------------------------------------
# Point clouds: PCD / LAS / XYZ / PTS decoders, dedup, normals
# ----------------------------------------------------------------------------------------------

def _lzf_decompress(data: bytes, expected: int) -> bytes:
    """Pure-Python LZF decompression used by binary_compressed PCD payloads."""
    out = bytearray(expected)
    ip, op, n = 0, 0, len(data)
    while ip < n:
        ctrl = data[ip]
        ip += 1
        if ctrl < 32:
            length = ctrl + 1
            if op + length > expected or ip + length > n:
                raise IngestError("corrupt LZF literal run")
            out[op:op + length] = data[ip:ip + length]
            ip += length
            op += length
        else:
            length = ctrl >> 5
            if length == 7:
                length += data[ip]
                ip += 1
            ref = op - ((ctrl & 0x1F) << 8) - data[ip] - 1
            ip += 1
            length += 2
            if ref < 0 or op + length > expected:
                raise IngestError("corrupt LZF back-reference")
            if ref + length <= op:
                out[op:op + length] = out[ref:ref + length]
            else:
                for k in range(length):
                    out[op + k] = out[ref + k]
            op += length
    if op != expected:
        raise IngestError("LZF stream ended before the expected size")
    return bytes(out)


def _unpack_rgb(values: np.ndarray, is_float: bool) -> np.ndarray:
    """Unpack PCL packed rgb/rgba scalars into [N,3] colors in [0,1]."""
    packed = values.astype(np.float32).view(np.uint32) if is_float else values.astype(np.uint32)
    return np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=1).astype(np.float64) / 255.0


def _load_pcd(path: Path) -> RawMesh:
    """Decode PCL PCD v0.7 point clouds (ascii, binary, binary_compressed)."""
    data = path.read_bytes()
    match = re.search(rb"^DATA\s+(\S+)[^\n]*\n", data, flags=re.M)
    if match is None:
        raise IngestError(f"PCD header has no DATA line: {path}")
    mode = match.group(1).decode("ascii").lower()
    body = data[match.end():]
    header: Dict[str, List[str]] = {}
    for line in data[:match.start()].decode("ascii", "replace").splitlines():
        t = line.split()
        if t and not t[0].startswith("#"):
            header[t[0].upper()] = t[1:]
    names = header.get("FIELDS", [])
    sizes = [int(s) for s in header.get("SIZE", ["4"] * len(names))]
    types = header.get("TYPE", ["F"] * len(names))
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(names))]
    if not names or not (len(names) == len(sizes) == len(types) == len(counts)):
        raise IngestError(f"inconsistent PCD field description: {path}")
    width = int(header.get("WIDTH", ["0"])[0])
    height = int(header.get("HEIGHT", ["1"])[0])
    total = int(header.get("POINTS", [str(width * height)])[0])
    kind = {"F": "f", "U": "u", "I": "i"}
    columns: Dict[str, np.ndarray] = {}
    try:
        if mode == "ascii":
            table = np.loadtxt(io.BytesIO(body), ndmin=2, dtype=np.float64) if body.strip() else np.zeros((0, sum(counts)))
            col = 0
            for name, cnt in zip(names, counts):
                columns[name] = table[:, col]
                col += cnt
        else:
            fields = [(f"{name}_{i}", "<" + kind[t.upper()] + str(size), (cnt,)) for i, (name, size, t, cnt) in enumerate(zip(names, sizes, types, counts))]
            dtype = np.dtype(fields)
            if mode == "binary_compressed":
                csize, usize = struct.unpack_from("<II", body, 0)
                planar = _lzf_decompress(body[8:8 + csize], usize)
                offset = 0
                for (fname, ftype, shape), name in zip(fields, names):
                    block = np.frombuffer(planar, dtype=ftype, count=total * shape[0], offset=offset)
                    offset += block.dtype.itemsize * total * shape[0]
                    columns[name] = block.reshape(total, shape[0])[:, 0]
            elif mode == "binary":
                table = np.frombuffer(body, dtype=dtype, count=min(total, len(body) // dtype.itemsize))
                for (fname, _, _), name in zip(fields, names):
                    columns[name] = table[fname][:, 0]
            else:
                raise IngestError(f"unknown PCD DATA mode '{mode}': {path}")
    except (ValueError, KeyError, struct.error) as exc:
        raise IngestError(f"corrupt PCD payload in {path}: {exc}") from exc
    if not all(axis in columns for axis in ("x", "y", "z")):
        raise IngestError(f"PCD file lacks x/y/z fields: {path}")
    xyz = np.stack([columns["x"], columns["y"], columns["z"]], axis=1).astype(np.float64)
    normals = None
    if all(k in columns for k in ("normal_x", "normal_y", "normal_z")):
        normals = np.stack([columns["normal_x"], columns["normal_y"], columns["normal_z"]], axis=1).astype(np.float64)
    colors = None
    for key in ("rgb", "rgba"):
        if key in columns:
            colors = _unpack_rgb(columns[key], types[names.index(key)].upper() == "F")
            break
    return _raw(xyz, colors=colors, normals=normals, organized=(width, height))


_LAS_RGB_OFFSET: Dict[int, int] = {2: 20, 3: 28, 5: 28, 7: 30, 8: 30, 10: 30}


def _load_las(path: Path) -> Tuple[RawMesh, str]:
    """Decode ASPRS LAS/LAZ via laspy when present, else the uncompressed LAS 1.0-1.4 struct decoder."""
    laspy = _backend("laspy")
    if laspy is not None:
        try:
            las = laspy.read(str(path))
            xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1).astype(np.float64)
            colors = None
            if all(name in las.point_format.dimension_names for name in ("red", "green", "blue")):
                colors = np.stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)], axis=1).astype(np.float64)
            return _raw(xyz, colors=colors), "laspy"
        except Exception:
            if path.suffix.lower() == ".laz":
                raise IngestError(f"laspy could not decode LAZ (install lazrs or laszip): {path}")
    data = path.read_bytes()
    if data[:4] != b"LASF" or len(data) < 227:
        raise IngestError(f"not a LAS file: {path}")
    minor = data[25]
    point_offset = struct.unpack_from("<I", data, 96)[0]
    fmt_byte = data[104]
    record = struct.unpack_from("<H", data, 105)[0]
    count = struct.unpack_from("<I", data, 107)[0]
    if minor >= 4 and len(data) >= 255:
        count = max(count, struct.unpack_from("<Q", data, 247)[0])
    if fmt_byte & 0xC0 or path.suffix.lower() == ".laz":
        raise IngestError(f"compressed LAZ payload requires laspy with lazrs/laszip: {path}")
    scale = np.asarray(struct.unpack_from("<3d", data, 131), dtype=np.float64)
    shift = np.asarray(struct.unpack_from("<3d", data, 155), dtype=np.float64)
    if record < 20:
        raise IngestError(f"invalid LAS point record length: {path}")
    count = int(min(count, max(len(data) - point_offset, 0) // record))
    table = np.frombuffer(data, dtype=np.uint8, count=count * record, offset=point_offset).reshape(count, record)
    xyz = np.ascontiguousarray(table[:, :12]).view("<i4").reshape(count, 3).astype(np.float64) * scale + shift
    colors = None
    rgb_at = _LAS_RGB_OFFSET.get(fmt_byte & 0x3F)
    if rgb_at is not None and record >= rgb_at + 6 and count > 0:
        colors = np.ascontiguousarray(table[:, rgb_at:rgb_at + 6]).view("<u2").reshape(count, 3).astype(np.float64)
    return _raw(xyz, colors=colors, las_point_format=int(fmt_byte & 0x3F)), "las-struct"


def _load_xyz(path: Path) -> RawMesh:
    """Decode whitespace/comma separated XYZ and PTS point lists with optional normals or colors."""
    rows: List[List[float]] = []
    for line in _read_bytes(path).decode("utf-8", "replace").splitlines():
        tokens = line.split("#")[0].replace(",", " ").replace(";", " ").split()
        if len(tokens) < 3:
            continue
        try:
            rows.append([float(t) for t in tokens])
        except ValueError:
            continue
    if not rows:
        raise IngestError(f"no XYZ rows found in {path}")
    width = min(len(r) for r in rows)
    table = np.asarray([r[:width] for r in rows], dtype=np.float64)
    xyz = table[:, :3]
    normals = colors = None
    if width == 6:
        extra = table[:, 3:6]
        unit = np.abs(np.linalg.norm(extra, axis=1) - 1.0) < 1.0e-2
        if bool(unit.mean() > 0.9):
            normals = extra
        else:
            colors = extra
    elif width >= 7:
        colors = table[:, width - 3:width]
    return _raw(xyz, colors=colors, normals=normals)


def deduplicate_points(points: np.ndarray, voxel_size: float, force_fallback: bool = False) -> Tuple[np.ndarray, str]:
    """Index of one representative point per voxel (point-cloud-utils when usable, else NumPy hashing)."""
    if len(points) == 0:
        return np.zeros((0,), dtype=np.int64), "numpy"
    pcu = None if force_fallback else _backend("point_cloud_utils")
    if pcu is not None and voxel_size > 0.0:
        try:
            result = pcu.deduplicate_point_cloud(np.ascontiguousarray(points, dtype=np.float64), float(voxel_size))
            keep = np.asarray(result[1], dtype=np.int64).reshape(-1)
            if 0 < keep.size <= len(points) and keep.min() >= 0 and keep.max() < len(points):
                return np.sort(keep), "point_cloud_utils"
        except Exception:
            pcu = None
    if voxel_size > 0.0:
        key = np.floor((points - points.min(axis=0)) / voxel_size).astype(np.int64)
    else:
        key = points
    _, first = np.unique(key, axis=0, return_index=True)
    return np.sort(first).astype(np.int64), "numpy"


def estimate_point_normals(points: np.ndarray, k: int = 16, force_fallback: bool = False) -> Tuple[np.ndarray, str]:
    """PCA normals from k nearest neighbours, oriented away from the centroid."""
    count = len(points)
    if count < 3:
        return np.tile(np.array([[0.0, 0.0, 1.0]]), (count, 1)), "numpy"
    k = int(max(3, min(k, count)))
    normals: Optional[np.ndarray] = None
    backend = "scipy-pca"
    o3d = None if force_fallback else _backend("open3d")
    if o3d is not None:
        try:
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
            cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=k))
            candidate = np.asarray(cloud.normals, dtype=np.float64)
            if candidate.shape == points.shape and bool(np.isfinite(candidate).all()):
                normals, backend = candidate.copy(), "open3d"
        except Exception:
            normals = None
    if normals is None:
        spatial = _backend("scipy.spatial")
        if spatial is None:
            raise IngestError("normal estimation requires open3d or scipy")
        tree = spatial.cKDTree(points)
        normals = np.empty_like(points, dtype=np.float64)
        for start in range(0, count, 65536):
            chunk = points[start:start + 65536]
            _, nbr = tree.query(chunk, k=k)
            local = points[nbr] - points[nbr].mean(axis=1, keepdims=True)
            cov = np.einsum("nki,nkj->nij", local, local)
            _, vecs = np.linalg.eigh(cov)
            normals[start:start + 65536] = vecs[:, :, 0]
    outward = points - points.mean(axis=0)
    flip = np.einsum("ij,ij->i", normals, outward) < 0.0
    normals[flip] *= -1.0
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-30), backend


# ----------------------------------------------------------------------------------------------
# Implicit surfaces: Otsu threshold, marching tetrahedra, generalized winding number
# ----------------------------------------------------------------------------------------------

_CUBE_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.int64)
_KUHN_TETS = np.array([[0, 1, 2, 6], [0, 1, 5, 6], [0, 3, 2, 6], [0, 3, 7, 6], [0, 4, 5, 6], [0, 4, 7, 6]], dtype=np.int64)


def otsu_threshold(volume: np.ndarray, bins: int = 256) -> float:
    """Otsu between-class-variance maximizing threshold of a scalar field."""
    values = np.asarray(volume, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise IngestError("volume has no finite samples")
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(values, bins=bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist = hist.astype(np.float64)
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mu0 = m0 / np.maximum(w0, 1.0)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1.0)
    variance = w0 * w1 * (mu0 - mu1) ** 2
    best = int(np.argmax(variance[:-1]))
    return float(0.5 * (centers[best] + centers[best + 1]))


def _node_positions(node_ids: np.ndarray, ny: int, nz: int) -> np.ndarray:
    """Integer lattice coordinates of flattened (C-order) grid node ids as float64."""
    return np.stack([node_ids // (ny * nz), (node_ids // nz) % ny, node_ids % nz], axis=-1).astype(np.float64)


def marching_tetrahedra(volume: np.ndarray, level: float, mask: Optional[np.ndarray] = None, slab: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight Kuhn-subdivision marching tetrahedra; vertices in index space, normals toward lower values."""
    field_ = np.asarray(volume, dtype=np.float64)
    if field_.ndim != 3 or min(field_.shape) < 2:
        raise IngestError("marching tetrahedra requires a 3D field with at least 2 samples per axis")
    if not bool(np.isfinite(field_).all()):
        field_ = np.where(np.isfinite(field_), field_, float(np.nanmin(field_[np.isfinite(field_)])) if np.isfinite(field_).any() else 0.0)
    nx, ny, nz = field_.shape
    flat = field_.reshape(-1)
    corner_offsets = _CUBE_CORNERS[:, 0] * (ny * nz) + _CUBE_CORNERS[:, 1] * nz + _CUBE_CORNERS[:, 2]
    edge_chunks: List[np.ndarray] = []
    dir_chunks: List[np.ndarray] = []
    jj, kk = np.meshgrid(np.arange(ny - 1), np.arange(nz - 1), indexing="ij")
    plane = (jj * nz + kk).reshape(-1)
    for i0 in range(0, nx - 1, slab):
        i1 = min(i0 + slab, nx - 1)
        base = (np.arange(i0, i1)[:, None] * (ny * nz) + plane[None, :]).reshape(-1)
        if mask is not None:
            base = base[np.asarray(mask[i0:i1], dtype=bool).reshape(-1)]
        cubes = base[:, None] + corner_offsets[None, :]
        inside = flat[cubes] > level
        active = inside.any(axis=1) & ~inside.all(axis=1)
        if not bool(active.any()):
            continue
        tets = cubes[active][:, _KUHN_TETS].reshape(-1, 4)
        ins = flat[tets] > level
        k = ins.sum(axis=1)
        sel = (k > 0) & (k < 4)
        tets, ins, k = tets[sel], ins[sel], k[sel]
        order = np.argsort(~ins, axis=1, kind="stable")
        st = np.take_along_axis(tets, order, axis=1)
        pos = _node_positions(st, ny, nz)
        m1, m2, m3 = k == 1, k == 2, k == 3
        if bool(m1.any()):
            s, p = st[m1], pos[m1]
            edge_chunks.append(np.stack([np.stack([s[:, 0], s[:, j]], axis=1) for j in (1, 2, 3)], axis=1))
            dir_chunks.append(p[:, 1:4].mean(axis=1) - p[:, 0])
        if bool(m3.any()):
            s, p = st[m3], pos[m3]
            edge_chunks.append(np.stack([np.stack([s[:, 3], s[:, j]], axis=1) for j in (0, 1, 2)], axis=1))
            dir_chunks.append(p[:, 3] - p[:, 0:3].mean(axis=1))
        if bool(m2.any()):
            s, p = st[m2], pos[m2]
            direction = p[:, 2:4].mean(axis=1) - p[:, 0:2].mean(axis=1)
            ac, ad = np.stack([s[:, 0], s[:, 2]], axis=1), np.stack([s[:, 0], s[:, 3]], axis=1)
            bd, bc = np.stack([s[:, 1], s[:, 3]], axis=1), np.stack([s[:, 1], s[:, 2]], axis=1)
            edge_chunks.append(np.stack([ac, ad, bd], axis=1))
            dir_chunks.append(direction)
            edge_chunks.append(np.stack([ac, bd, bc], axis=1))
            dir_chunks.append(direction)
    if not edge_chunks:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    edges = np.concatenate(edge_chunks, axis=0)
    direction = np.concatenate(dir_chunks, axis=0)
    lo, hi = edges.min(axis=2), edges.max(axis=2)
    total_nodes = np.int64(nx * ny * nz)
    unique, inverse = np.unique((lo * total_nodes + hi).reshape(-1), return_inverse=True)
    lo_u, hi_u = unique // total_nodes, unique % total_nodes
    va, vb = flat[lo_u], flat[hi_u]
    t = np.clip((level - va) / np.where(vb != va, vb - va, 1.0), 0.0, 1.0)
    pa, pb = _node_positions(lo_u, ny, nz), _node_positions(hi_u, ny, nz)
    vertices = pa + t[:, None] * (pb - pa)
    faces = np.asarray(inverse, dtype=np.int64).reshape(-1, 3)
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", normal, direction) < 0.0
    faces[flip] = faces[flip][:, ::-1]
    return vertices, faces


def extract_isosurface(volume: np.ndarray, level: float, mask: Optional[np.ndarray] = None, force_fallback: bool = False) -> Tuple[np.ndarray, np.ndarray, str]:
    """Iso-surface in voxel-index space via skimage marching cubes or marching tetrahedra."""
    lo, hi = float(np.nanmin(volume)), float(np.nanmax(volume))
    if not (lo < level < hi):
        raise IngestError(f"iso level {level} lies outside the field range [{lo}, {hi}]")
    measure = None if (force_fallback or mask is not None) else _backend("skimage.measure")
    if measure is not None:
        try:
            verts, faces, _, _ = measure.marching_cubes(np.ascontiguousarray(volume, dtype=np.float32), level=float(level))
            return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), "skimage-marching-cubes"
        except Exception:
            measure = None
    verts, faces = marching_tetrahedra(volume, level, mask=mask)
    return verts, faces, "marching-tetrahedra"


def winding_number(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, budget: int = 4_000_000) -> np.ndarray:
    """Generalized winding number of query points with respect to a triangle soup (chunked solid angles)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = np.zeros(len(points), dtype=np.float64)
    if len(faces) == 0 or len(points) == 0:
        return out
    a, b, c = vertices[faces[:, 0]][None], vertices[faces[:, 1]][None], vertices[faces[:, 2]][None]
    step = max(1, budget // len(faces))
    for start in range(0, len(points), step):
        p = points[start:start + step, None, :]
        va, vb, vc = a - p, b - p, c - p
        la, lb, lc = np.linalg.norm(va, axis=2), np.linalg.norm(vb, axis=2), np.linalg.norm(vc, axis=2)
        det = np.einsum("nfi,nfi->nf", va, np.cross(vb, vc))
        den = la * lb * lc + np.einsum("nfi,nfi->nf", va, vb) * lc + np.einsum("nfi,nfi->nf", vb, vc) * la + np.einsum("nfi,nfi->nf", vc, va) * lb
        out[start:start + step] = np.arctan2(det, den).sum(axis=1) / (2.0 * np.pi)
    return out


def reconstruct_surface(points: np.ndarray, normals: np.ndarray, resolution: int = 64, depth: int = 8, force_fallback: bool = False) -> Tuple[np.ndarray, np.ndarray, str]:
    """Surface from oriented points: open3d screened Poisson, else Hoppe tangent-plane SDF + marching tetrahedra."""
    o3d = None if force_fallback else _backend("open3d")
    if o3d is not None:
        try:
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
            cloud.normals = o3d.utility.Vector3dVector(np.ascontiguousarray(normals, dtype=np.float64))
            mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=int(depth))
            density = np.asarray(density, dtype=np.float64)
            if density.size:
                mesh.remove_vertices_by_mask(density < np.quantile(density, 0.02))
            v, f = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles, dtype=np.int64)
            if len(v) > 0 and len(f) > 0:
                return v.copy(), f.copy(), "open3d-poisson"
        except Exception:
            o3d = None
    spatial = _backend("scipy.spatial")
    if spatial is None:
        raise IngestError("surface reconstruction requires open3d or scipy")
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = float(max((hi - lo).max(), 1.0e-12))
    h = extent / float(max(resolution - 4, 4))
    origin = lo - 2.0 * h
    dims = np.maximum(np.ceil((hi - lo) / h).astype(np.int64) + 5, 2)
    grid = np.stack(np.meshgrid(*[np.arange(int(d)) for d in dims], indexing="ij"), axis=-1).reshape(-1, 3)
    nodes = origin + grid.astype(np.float64) * h
    dist, nearest = spatial.cKDTree(points).query(nodes)
    sdf = np.einsum("ij,ij->i", nodes - points[nearest], normals[nearest]).reshape(tuple(int(d) for d in dims))
    near = (dist <= 2.0 * h).reshape(sdf.shape)
    cell_mask = np.ones(tuple(int(d) - 1 for d in dims), dtype=bool)
    for dx, dy, dz in _CUBE_CORNERS:
        cell_mask &= near[dx:dx + cell_mask.shape[0], dy:dy + cell_mask.shape[1], dz:dz + cell_mask.shape[2]]
    verts, faces = marching_tetrahedra(-sdf, 0.0, mask=cell_mask)
    if len(faces) == 0:
        raise IngestError("point cloud too sparse for implicit surface reconstruction")
    return origin + verts * h, faces, "hoppe-marching-tetrahedra"


# ----------------------------------------------------------------------------------------------
# Medical volumes: NIfTI / NRRD / DICOM / MetaImage -> ([X,Y,Z] float32, voxel-to-world affine)
# ----------------------------------------------------------------------------------------------

VolumeRecord = Tuple[np.ndarray, np.ndarray, Dict[str, Any], str]

_NIFTI_TYPES: Dict[int, str] = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4", 1024: "i8", 1280: "u8"}
_NRRD_TYPES: Dict[str, str] = {
    "signed char": "i1", "int8": "i1", "int8_t": "i1", "uchar": "u1", "unsigned char": "u1", "uint8": "u1", "uint8_t": "u1",
    "short": "i2", "short int": "i2", "signed short": "i2", "signed short int": "i2", "int16": "i2", "int16_t": "i2",
    "ushort": "u2", "unsigned short": "u2", "unsigned short int": "u2", "uint16": "u2", "uint16_t": "u2",
    "int": "i4", "signed int": "i4", "int32": "i4", "int32_t": "i4", "uint": "u4", "unsigned int": "u4", "uint32": "u4", "uint32_t": "u4",
    "longlong": "i8", "long long": "i8", "long long int": "i8", "signed long long": "i8", "signed long long int": "i8", "int64": "i8", "int64_t": "i8",
    "ulonglong": "u8", "unsigned long long": "u8", "unsigned long long int": "u8", "uint64": "u8", "uint64_t": "u8",
    "float": "f4", "double": "f8",
}


def _to_3d(array: np.ndarray, leading: bool) -> np.ndarray:
    """Reduce an N-D scalar/vector/time field to its first 3D spatial volume."""
    while array.ndim > 3:
        array = array[0] if leading else array[..., 0]
    while array.ndim < 3:
        array = array[..., None]
    return array


def _sitk_volume(image: Any, sitk: Any, backend: str) -> VolumeRecord:
    """Convert a SimpleITK image to the canonical [X,Y,Z] volume with its LPS affine."""
    array = np.asarray(sitk.GetArrayFromImage(image))
    components = int(image.GetNumberOfComponentsPerPixel())
    if components > 1:
        array = array[..., 0]
    dim = int(image.GetDimension())
    volume = _to_3d(np.transpose(array, tuple(range(array.ndim - 1, -1, -1))), leading=False)
    spacing = np.ones(3, dtype=np.float64)
    origin = np.zeros(3, dtype=np.float64)
    direction = np.eye(3, dtype=np.float64)
    n = min(dim, 3)
    spacing[:n] = np.asarray(image.GetSpacing(), dtype=np.float64)[:n]
    origin[:n] = np.asarray(image.GetOrigin(), dtype=np.float64)[:n]
    direction[:n, :n] = np.asarray(image.GetDirection(), dtype=np.float64).reshape(dim, dim)[:n, :n]
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction * spacing[None, :]
    affine[:3, 3] = origin
    return volume.astype(np.float32), affine, {"world_frame": "LPS"}, backend


def _load_sitk_file(path: Path) -> Optional[VolumeRecord]:
    """Read any ITK-supported image file through SimpleITK, or None when unavailable."""
    sitk = _backend("SimpleITK")
    if sitk is None:
        return None
    try:
        return _sitk_volume(sitk.ReadImage(str(path)), sitk, "SimpleITK")
    except Exception as exc:
        raise IngestError(f"SimpleITK failed to read {path}: {exc}") from exc


def _load_nifti(path: Path, force_fallback: bool = False) -> VolumeRecord:
    """Decode NIfTI via nibabel, SimpleITK, or the built-in NIfTI-1 single-file decoder."""
    nib = None if force_fallback else _backend("nibabel")
    if nib is not None:
        try:
            image = nib.load(str(path))
            volume = _to_3d(np.asarray(image.get_fdata(dtype=np.float32)), leading=False)
            return np.ascontiguousarray(volume, dtype=np.float32), np.asarray(image.affine, dtype=np.float64).reshape(4, 4), {"world_frame": "RAS"}, "nibabel"
        except Exception as exc:
            raise IngestError(f"nibabel failed to read {path}: {exc}") from exc
    if not force_fallback:
        record = _load_sitk_file(path)
        if record is not None:
            return record
    data = _read_bytes(path)
    if len(data) < 352:
        raise IngestError(f"truncated NIfTI header: {path}")
    endian = "<"
    if struct.unpack_from("<i", data, 0)[0] != 348:
        if struct.unpack_from(">i", data, 0)[0] != 348:
            raise IngestError(f"NIfTI-2 or non-NIfTI file requires nibabel: {path}")
        endian = ">"
    dim = struct.unpack_from(endian + "8h", data, 40)
    datatype = struct.unpack_from(endian + "h", data, 70)[0]
    pixdim = struct.unpack_from(endian + "8f", data, 76)
    vox_offset, slope, inter = struct.unpack_from(endian + "3f", data, 108)
    qform_code, sform_code = struct.unpack_from(endian + "2h", data, 252)
    if datatype not in _NIFTI_TYPES or not (1 <= dim[0] <= 7):
        raise IngestError(f"unsupported NIfTI datatype {datatype} in {path}")
    shape = tuple(int(max(d, 1)) for d in dim[1:1 + dim[0]])
    count = int(np.prod(shape))
    dtype = np.dtype(endian + _NIFTI_TYPES[datatype])
    start = int(vox_offset) if vox_offset >= 348 else 352
    if start + count * dtype.itemsize > len(data):
        raise IngestError(f"NIfTI voxel payload is truncated (detached .hdr/.img pairs need nibabel): {path}")
    array = np.frombuffer(data, dtype=dtype, count=count, offset=start).reshape(shape, order="F").astype(np.float32)
    if np.isfinite(slope) and slope != 0.0:
        array = array * np.float32(slope) + np.float32(inter if np.isfinite(inter) else 0.0)
    affine = np.eye(4, dtype=np.float64)
    if sform_code > 0:
        affine[:3, :] = np.asarray(struct.unpack_from(endian + "12f", data, 280), dtype=np.float64).reshape(3, 4)
    elif qform_code > 0:
        b, c, d, qx, qy, qz = struct.unpack_from(endian + "6f", data, 256)
        a = float(np.sqrt(max(1.0 - (b * b + c * c + d * d), 0.0)))
        scale = np.array([pixdim[1], pixdim[2], pixdim[3] * (-1.0 if pixdim[0] < 0.0 else 1.0)], dtype=np.float64)
        affine[:3, :3] = _quaternion_matrix((b, c, d, a)) * scale[None, :]
        affine[:3, 3] = (qx, qy, qz)
    else:
        affine[:3, :3] = np.diag([abs(pixdim[1]) or 1.0, abs(pixdim[2]) or 1.0, abs(pixdim[3]) or 1.0])
    return np.ascontiguousarray(_to_3d(array, leading=False)), affine, {"world_frame": "RAS"}, "nifti1-struct"


def _load_nrrd(path: Path, force_fallback: bool = False) -> VolumeRecord:
    """Decode NRRD/NHDR via SimpleITK or the built-in raw/gzip/bzip2/text decoder."""
    if not force_fallback:
        record = _load_sitk_file(path)
        if record is not None:
            return record
    data = path.read_bytes()
    if not data.startswith(b"NRRD"):
        raise IngestError(f"not an NRRD file: {path}")
    split = re.search(rb"\r?\n\r?\n", data)
    header_bytes = data if split is None else data[:split.start()]
    body = b"" if split is None else data[split.end():]
    fields: Dict[str, str] = {}
    for line in header_bytes.decode("ascii", "replace").splitlines()[1:]:
        if line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip().lower()] = value.lstrip("=").strip()
    try:
        dtype_code = _NRRD_TYPES[fields["type"].lower()]
        sizes = tuple(int(s) for s in fields["sizes"].split())
    except KeyError as exc:
        raise IngestError(f"NRRD header lacks a supported type/sizes field: {path}") from exc
    detached = fields.get("data file", fields.get("datafile"))
    if detached is not None:
        body = (path.parent / detached).read_bytes()
    encoding = fields.get("encoding", "raw").lower()
    if encoding in ("gzip", "gz"):
        body = zlib.decompress(body, 47)
    elif encoding in ("bzip2", "bz2"):
        body = bz2.decompress(body)
    count = int(np.prod(sizes))
    if encoding in ("ascii", "text", "txt"):
        array = np.asarray(body.split(), dtype=np.float64)[:count]
    elif encoding in ("raw", "gzip", "gz", "bzip2", "bz2"):
        endian = ">" if fields.get("endian", "little").lower() == "big" else "<"
        dtype = np.dtype(endian + dtype_code)
        skip = int(fields.get("byte skip", fields.get("byteskip", "0")))
        offset = len(body) - count * dtype.itemsize if skip < 0 else skip
        if offset < 0 or offset + count * dtype.itemsize > len(body):
            raise IngestError(f"NRRD payload is truncated: {path}")
        array = np.frombuffer(body, dtype=dtype, count=count, offset=offset)
    else:
        raise IngestError(f"unsupported NRRD encoding '{encoding}': {path}")
    if array.size != count:
        raise IngestError(f"NRRD payload size mismatch: {path}")
    volume = _to_3d(array.reshape(sizes, order="F").astype(np.float32), leading=True)
    affine = np.eye(4, dtype=np.float64)
    vectors = [v for v in re.findall(r"\(([^)]*)\)", fields.get("space directions", "")) if v.strip()]
    if len(vectors) >= 3:
        for axis, text in enumerate(vectors[-3:]):
            affine[:3, axis] = [float(t) for t in text.split(",")][:3]
    elif "spacings" in fields:
        spacings = [float(t) for t in fields["spacings"].split() if t.lower() != "nan"]
        for axis, value in enumerate(spacings[-3:]):
            affine[axis, axis] = value
    origin = re.findall(r"\(([^)]*)\)", fields.get("space origin", ""))
    if origin:
        affine[:3, 3] = [float(t) for t in origin[0].split(",")][:3]
    return np.ascontiguousarray(volume), affine, {"world_frame": fields.get("space", "unknown")}, "nrrd-struct"


def _load_dicom(path: Path, force_fallback: bool = False) -> VolumeRecord:
    """Decode a DICOM series (directory or member file) via SimpleITK/GDCM or pydicom."""
    directory = path if path.is_dir() else path.parent
    sitk = None if force_fallback else _backend("SimpleITK")
    if sitk is not None:
        try:
            reader = sitk.ImageSeriesReader()
            best: Sequence[str] = ()
            for series_id in reader.GetGDCMSeriesIDs(str(directory)):
                names = reader.GetGDCMSeriesFileNames(str(directory), series_id)
                member = path.is_dir() or any(Path(n).resolve() == path.resolve() for n in names)
                if member and len(names) > len(best):
                    best = names
            if len(best) > 1:
                reader.SetFileNames(list(best))
                return _sitk_volume(reader.Execute(), sitk, "SimpleITK-GDCM")
            if path.is_file():
                return _sitk_volume(sitk.ReadImage(str(path)), sitk, "SimpleITK")
        except Exception:
            sitk = None
    pydicom = _backend("pydicom")
    if pydicom is None:
        raise IngestError("DICOM ingestion requires SimpleITK or pydicom")
    series: Dict[str, List[Any]] = {}
    for candidate in sorted(p for p in directory.iterdir() if p.is_file()):
        try:
            ds = pydicom.dcmread(str(candidate), force=True)
        except Exception:
            continue
        if hasattr(ds, "PixelData") and hasattr(ds, "Rows") and hasattr(ds, "Columns"):
            series.setdefault(str(getattr(ds, "SeriesInstanceUID", "")), []).append((candidate, ds))
    if path.is_file():
        series = {k: v for k, v in series.items() if any(c.resolve() == path.resolve() for c, _ in v)}
    if not series:
        raise IngestError(f"no decodable DICOM slices found in {directory}")
    slices = [ds for _, ds in max(series.values(), key=len)]
    first = slices[0]
    iop = np.asarray(getattr(first, "ImageOrientationPatient", (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)), dtype=np.float64)
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)

    def location(ds: Any) -> float:
        ipp = getattr(ds, "ImagePositionPatient", None)
        return float(np.dot(np.asarray(ipp, dtype=np.float64), normal)) if ipp is not None else float(getattr(ds, "InstanceNumber", 0))

    slices.sort(key=location)
    first = slices[0]
    frames = []
    for ds in slices:
        pixels = np.asarray(ds.pixel_array, dtype=np.float32)
        pixels = pixels * np.float32(getattr(ds, "RescaleSlope", 1.0)) + np.float32(getattr(ds, "RescaleIntercept", 0.0))
        frames.extend(pixels if pixels.ndim == 3 else [pixels])
    shapes = {f.shape for f in frames}
    if len(shapes) != 1:
        raise IngestError(f"DICOM series has inconsistent slice shapes: {directory}")
    volume = np.ascontiguousarray(np.stack(frames, axis=0).transpose(2, 1, 0))
    pixel_spacing = np.asarray(getattr(first, "PixelSpacing", (1.0, 1.0)), dtype=np.float64)
    if len(slices) > 1:
        dz = abs(location(slices[-1]) - location(slices[0])) / float(len(slices) - 1)
    else:
        dz = float(getattr(first, "SpacingBetweenSlices", getattr(first, "SliceThickness", 1.0)) or 1.0)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = row_dir * pixel_spacing[1]
    affine[:3, 1] = col_dir * pixel_spacing[0]
    affine[:3, 2] = normal * (dz if dz > 0.0 else 1.0)
    affine[:3, 3] = np.asarray(getattr(first, "ImagePositionPatient", (0.0, 0.0, 0.0)), dtype=np.float64)
    return volume, affine, {"world_frame": "LPS", "slices": len(frames)}, "pydicom"


# ----------------------------------------------------------------------------------------------
# CAD: DXF (ezdxf / ASCII group codes), STEP + IGES (OCP B-Rep tessellation / faceted text), CSG
# ----------------------------------------------------------------------------------------------

def _segments_from_polyline(points: Sequence[Any]) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """Convert an ordered point list into consecutive 3D line segments."""
    pts = [(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0) for p in points]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def _load_dxf_ezdxf(path: Path, ezdxf: Any, flatten: float) -> RawMesh:
    """Decode DXF faces (3DFACE/MESH/POLYFACE) and flattened curves through ezdxf."""
    try:
        doc = ezdxf.readfile(str(path))
    except Exception as exc:
        raise IngestError(f"ezdxf failed to read {path}: {exc}") from exc
    disassemble = _backend("ezdxf.disassemble")
    ezpath = _backend("ezdxf.path")
    mesh_builder = _backend("ezdxf.render")
    modelspace = doc.modelspace()
    entities = list(disassemble.recursive_decompose(modelspace)) if disassemble is not None else list(modelspace)
    verts: List[Tuple[float, float, float]] = []
    counts: List[int] = []
    index: List[int] = []
    segments: List[Any] = []
    skipped: Dict[str, int] = {}

    def add_polygon(points: Sequence[Any]) -> None:
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
        if len(pts) > 3 and pts[-1] == pts[-2]:
            pts = pts[:-1]
        if len(pts) >= 3:
            counts.append(len(pts))
            index.extend(range(len(verts), len(verts) + len(pts)))
            verts.extend(pts)

    for entity in entities:
        kind = entity.dxftype()
        try:
            if kind == "3DFACE":
                add_polygon([entity.dxf.vtx0, entity.dxf.vtx1, entity.dxf.vtx2, entity.dxf.vtx3])
            elif kind == "MESH":
                mesh_vertices = list(entity.vertices)
                for face in entity.faces:
                    add_polygon([mesh_vertices[i] for i in face])
            elif kind == "POLYLINE" and (entity.is_poly_face_mesh or entity.is_polygon_mesh) and mesh_builder is not None:
                builder = mesh_builder.MeshBuilder.from_polyface(entity)
                builder_vertices = list(builder.vertices)
                for face in builder.faces:
                    add_polygon([builder_vertices[i] for i in face])
            elif ezpath is not None:
                segments.extend(_segments_from_polyline(list(ezpath.make_path(entity).flattening(flatten))))
            else:
                skipped[kind] = skipped.get(kind, 0) + 1
        except Exception:
            skipped[kind] = skipped.get(kind, 0) + 1
    seg = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
    if verts:
        return _raw(np.asarray(verts, dtype=np.float64), triangulate_polygons(counts, index), segments=seg, skipped_entities=skipped)
    if len(seg) == 0:
        raise IngestError(f"DXF contains no tessellatable faces or curves: {path}")
    return _raw(seg.reshape(-1, 3), None, segments=seg, skipped_entities=skipped)


def _load_dxf_ascii(path: Path) -> RawMesh:
    """Decode 3DFACE and LINE entities from ASCII DXF group-code pairs without ezdxf."""
    data = path.read_bytes()
    if data.startswith(b"AutoCAD Binary DXF"):
        raise IngestError(f"binary DXF requires ezdxf: {path}")
    lines = data.decode("utf-8", "replace").splitlines()
    pairs: List[Tuple[int, str]] = []
    for i in range(0, len(lines) - 1, 2):
        try:
            pairs.append((int(lines[i].strip()), lines[i + 1].strip()))
        except ValueError:
            continue
    verts: List[Tuple[float, float, float]] = []
    counts: List[int] = []
    index: List[int] = []
    segments: List[Any] = []
    in_entities = False
    current: Optional[str] = None
    coords: Dict[int, float] = {}

    def flush() -> None:
        corners = [(coords.get(10 + k, 0.0), coords.get(20 + k, 0.0), coords.get(30 + k, 0.0)) for k in range(4) if (10 + k) in coords]
        if current == "3DFACE" and len(corners) >= 3:
            if len(corners) == 4 and corners[3] == corners[2]:
                corners = corners[:3]
            counts.append(len(corners))
            index.extend(range(len(verts), len(verts) + len(corners)))
            verts.extend(corners)
        elif current == "LINE" and len(corners) >= 2:
            segments.append((corners[0], corners[1]))

    for code, value in pairs:
        if code == 2 and value.upper() == "ENTITIES":
            in_entities = True
            continue
        if not in_entities:
            continue
        if code == 0:
            flush()
            current, coords = value.upper(), {}
            if current == "ENDSEC":
                break
        elif current in ("3DFACE", "LINE") and 10 <= code <= 33:
            try:
                coords[code] = float(value)
            except ValueError:
                continue
    seg = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
    if verts:
        return _raw(np.asarray(verts, dtype=np.float64), triangulate_polygons(counts, index), segments=seg)
    if len(seg) == 0:
        raise IngestError(f"ASCII DXF has no 3DFACE/LINE entities (install ezdxf for full support): {path}")
    return _raw(seg.reshape(-1, 3), None, segments=seg)


def _load_brep_ocp(path: Path, linear_deflection: float, angular_deflection: float) -> RawMesh:
    """Tessellate a STEP/IGES B-Rep through OpenCascade (cadquery-ocp)."""
    step_control = _backend("OCP.STEPControl")
    iges_control = _backend("OCP.IGESControl")
    ifselect = _backend("OCP.IFSelect")
    brep_mesh = _backend("OCP.BRepMesh")
    top_exp = _backend("OCP.TopExp")
    top_abs = _backend("OCP.TopAbs")
    topods = _backend("OCP.TopoDS")
    brep = _backend("OCP.BRep")
    top_loc = _backend("OCP.TopLoc")
    if any(m is None for m in (step_control, iges_control, ifselect, brep_mesh, top_exp, top_abs, topods, brep, top_loc)):
        raise IngestError("cadquery-ocp (OCP) is not fully importable")
    is_iges = path.suffix.lower() in (".iges", ".igs")
    reader = iges_control.IGESControl_Reader() if is_iges else step_control.STEPControl_Reader()
    if reader.ReadFile(str(path)) != ifselect.IFSelect_RetDone:
        raise IngestError(f"OpenCascade could not parse {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise IngestError(f"OpenCascade produced an empty shape for {path}")
    brep_mesh.BRepMesh_IncrementalMesh(shape, float(linear_deflection), True, float(angular_deflection), True)
    parts: List[RawMesh] = []
    explorer = top_exp.TopExp_Explorer(shape, top_abs.TopAbs_FACE)
    while explorer.More():
        face = topods.TopoDS.Face_s(explorer.Current())
        location = top_loc.TopLoc_Location()
        triangulation = brep.BRep_Tool.Triangulation_s(face, location)
        if triangulation is not None and triangulation.NbTriangles() > 0:
            transform = location.Transformation()
            nodes = np.empty((triangulation.NbNodes(), 3), dtype=np.float64)
            for i in range(1, triangulation.NbNodes() + 1):
                point = triangulation.Node(i).Transformed(transform)
                nodes[i - 1] = (point.X(), point.Y(), point.Z())
            tris = np.empty((triangulation.NbTriangles(), 3), dtype=np.int64)
            for i in range(1, triangulation.NbTriangles() + 1):
                tri = triangulation.Triangle(i)
                tris[i - 1] = (tri.Value(1) - 1, tri.Value(2) - 1, tri.Value(3) - 1)
            if face.Orientation() == top_abs.TopAbs_REVERSED:
                tris = tris[:, ::-1]
            parts.append(_raw(nodes, tris))
        explorer.Next()
    merged = _merge_raw(parts)
    merged["meta"]["brep_faces"] = len(parts)
    return merged


def _step_arguments(text: str) -> List[Any]:
    """Parse a STEP Part-21 parameter list into nested Python lists of string tokens."""
    stack: List[List[Any]] = [[]]
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            fresh: List[Any] = []
            stack[-1].append(fresh)
            stack.append(fresh)
            i += 1
        elif ch == ")":
            if len(stack) > 1:
                stack.pop()
            i += 1
        elif ch == "'":
            j = i + 1
            while j < n:
                if text[j] == "'":
                    if j + 1 < n and text[j + 1] == "'":
                        j += 2
                        continue
                    break
                j += 1
            stack[-1].append(text[i + 1:j])
            i = j + 1
        elif ch in ", \t\r\n":
            i += 1
        else:
            j = i
            while j < n and text[j] not in ",()":
                j += 1
            stack[-1].append(text[i:j].strip())
            i = j
    return stack[0]


def _load_step_text(path: Path) -> RawMesh:
    """Decode faceted (POLY_LOOP) and AP242 tessellated STEP geometry without OpenCascade."""
    text = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8", errors="replace"), flags=re.S)
    wanted = ("CARTESIAN_POINT", "POLY_LOOP", "COORDINATES_LIST", "TRIANGULATED_FACE", "TRIANGULATED_SURFACE_SET")
    points: Dict[str, Tuple[float, float, float]] = {}
    loops: List[List[str]] = []
    coord_lists: Dict[str, np.ndarray] = {}
    tessellations: List[Tuple[str, List[Any], List[Any]]] = []
    for match in re.finditer(r"(#\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*?)\)\s*;", text, flags=re.S):
        ref, name, body = match.group(1), match.group(2), match.group(3)
        if name not in wanted:
            continue
        try:
            args = _step_arguments(body)
            if name == "CARTESIAN_POINT":
                xyz = [float(t) for t in args[1]] + [0.0, 0.0]
                points[ref] = (xyz[0], xyz[1], xyz[2])
            elif name == "POLY_LOOP":
                loops.append([str(t) for t in args[1]])
            elif name == "COORDINATES_LIST":
                coord_lists[ref] = np.asarray([[float(c) for c in row] for row in args[2]], dtype=np.float64).reshape(-1, 3)
            elif name == "TRIANGULATED_FACE":
                tessellations.append((str(args[1]), args[5] if isinstance(args[5], list) else [], args[6]))
            else:
                tessellations.append((str(args[1]), args[4] if isinstance(args[4], list) else [], args[5]))
        except (IndexError, ValueError, TypeError):
            continue
    parts: List[RawMesh] = []
    if loops:
        refs = sorted({r for loop in loops for r in loop if r in points})
        lookup = {r: i for i, r in enumerate(refs)}
        counts = []
        index: List[int] = []
        for loop in loops:
            if all(r in lookup for r in loop) and len(loop) >= 3:
                counts.append(len(loop))
                index.extend(lookup[r] for r in loop)
        if counts:
            parts.append(_raw(np.asarray([points[r] for r in refs], dtype=np.float64), triangulate_polygons(counts, index)))
    for coord_ref, pn_index, triangles in tessellations:
        if coord_ref not in coord_lists or not triangles:
            continue
        coords = coord_lists[coord_ref]
        try:
            tris = np.asarray([[int(t) for t in tri] for tri in triangles], dtype=np.int64).reshape(-1, 3) - 1
            remap = np.asarray([int(t) for t in pn_index], dtype=np.int64) - 1
        except (ValueError, TypeError):
            continue
        if tris.size == 0:
            continue
        if pn_index:
            if tris.min() < 0 or tris.max() >= remap.size:
                continue
            tris = remap[tris]
        if tris.min() < 0 or tris.max() >= len(coords):
            continue
        parts.append(_raw(coords, tris))
    if not parts:
        raise IngestError(f"analytic B-Rep STEP requires cadquery-ocp (no faceted/tessellated entities found): {path}")
    return _merge_raw(parts)


def csg_boolean(vertices_a: np.ndarray, faces_a: np.ndarray, vertices_b: np.ndarray, faces_b: np.ndarray, operation: str = "union",
                resolution: int = 48, force_fallback: bool = False) -> Tuple[np.ndarray, np.ndarray, str]:
    """Boolean CSG of two closed meshes: exact via manifold3d, else winding-number field CSG + iso-surfacing."""
    op = operation.lower()
    if op not in ("union", "difference", "intersection"):
        raise IngestError(f"unknown CSG operation '{operation}'")
    m3d = None if force_fallback else _backend("manifold3d")
    if m3d is not None:
        try:
            solids = []
            for v, f in ((vertices_a, faces_a), (vertices_b, faces_b)):
                solids.append(m3d.Manifold(m3d.Mesh(vert_properties=np.ascontiguousarray(v, dtype=np.float32), tri_verts=np.ascontiguousarray(f, dtype=np.uint32))))
            if not any(s.is_empty() for s in solids):
                result = solids[0] + solids[1] if op == "union" else (solids[0] - solids[1] if op == "difference" else solids[0] ^ solids[1])
                mesh = result.to_mesh()
                out_v = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
                out_f = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
                return np.ascontiguousarray(out_v), out_f, "manifold3d"
        except Exception:
            m3d = None
    lo = np.minimum(vertices_a.min(axis=0), vertices_b.min(axis=0))
    hi = np.maximum(vertices_a.max(axis=0), vertices_b.max(axis=0))
    h = float(max((hi - lo).max(), 1.0e-12)) / float(max(resolution - 4, 4))
    origin = lo - 2.0 * h
    dims = tuple(int(d) for d in np.maximum(np.ceil((hi - lo) / h).astype(np.int64) + 5, 2))
    grid = np.stack(np.meshgrid(*[np.arange(d) for d in dims], indexing="ij"), axis=-1).reshape(-1, 3)
    nodes = origin + grid.astype(np.float64) * h
    wa = np.clip(winding_number(nodes, vertices_a, faces_a), 0.0, 1.0)
    wb = np.clip(winding_number(nodes, vertices_b, faces_b), 0.0, 1.0)
    occupancy = np.maximum(wa, wb) if op == "union" else (np.minimum(wa, 1.0 - wb) if op == "difference" else np.minimum(wa, wb))
    occupancy = occupancy.reshape(dims)
    if not (float(occupancy.min()) < 0.5 < float(occupancy.max())):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), "winding-field"
    verts, faces = marching_tetrahedra(occupancy, 0.5)
    return origin + verts * h, faces, "winding-field"


# ----------------------------------------------------------------------------------------------
# UV atlas (xatlas / box-projection charts) and tetrahedral volumetric synthesis (tetgen / Delaunay)
# ----------------------------------------------------------------------------------------------

def box_projection_unwrap(vertices: np.ndarray, faces: np.ndarray, padding: float = 0.01) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Six-chart dominant-axis UV atlas; returns (vmapping, faces, uvs) with xatlas-compatible semantics."""
    num_vertices = len(vertices)
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.argmax(np.abs(normal), axis=1)
    negative = normal[np.arange(len(faces)), axis] < 0.0
    chart = axis * 2 + negative.astype(np.int64)
    key = chart[:, None] * np.int64(num_vertices) + faces
    unique, inverse = np.unique(key.reshape(-1), return_inverse=True)
    vmapping = (unique % num_vertices).astype(np.int64)
    vertex_chart = unique // num_vertices
    new_faces = np.asarray(inverse, dtype=np.int64).reshape(-1, 3)
    position = vertices[vmapping]
    uvs = np.zeros((len(vmapping), 2), dtype=np.float64)
    cell = np.array([1.0 / 3.0, 0.5])
    side = float(cell.min()) - 2.0 * padding
    planes = ((1, 2), (2, 0), (0, 1))
    for c in range(6):
        members = vertex_chart == c
        if not bool(members.any()):
            continue
        u_axis, v_axis = planes[c // 2]
        local = position[members][:, [u_axis, v_axis]].copy()
        if c % 2 == 1:
            local[:, 0] = -local[:, 0]
        local -= local.min(axis=0)
        local /= max(float(local.max()), 1.0e-30)
        corner = np.array([(c % 3) * cell[0], (c // 3) * cell[1]])
        uvs[members] = corner + padding + local * side
    return vmapping, new_faces, np.clip(uvs, 0.0, 1.0)


def unwrap_uv_atlas(vertices: np.ndarray, faces: np.ndarray, max_faces: int = 200000, force_fallback: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Automatic UV unwrap: xatlas charts when available and tractable, else box-projection charts."""
    xatlas = None if (force_fallback or len(faces) > max_faces) else _backend("xatlas")
    if xatlas is not None:
        try:
            vmapping, indices, uvs = xatlas.parametrize(np.ascontiguousarray(vertices, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.uint32))
            vmapping = np.asarray(vmapping, dtype=np.int64).reshape(-1)
            indices = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
            uvs = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
            if len(uvs) == len(vmapping) and len(indices) == len(faces) and bool(np.isfinite(uvs).all()):
                return vmapping, indices, np.clip(uvs, 0.0, 1.0), "xatlas"
        except Exception:
            xatlas = None
    vmapping, indices, uvs = box_projection_unwrap(vertices, faces)
    return vmapping, indices, uvs, "box-projection"


def _orient_tets(nodes: np.ndarray, tets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Give every tetrahedron positive signed volume and drop degenerate elements; returns (tets, volumes)."""
    if len(tets) == 0:
        return tets.reshape(-1, 4), np.zeros((0,), dtype=np.float64)
    p = nodes[tets]
    volume = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0
    tets = tets.copy()
    negative = volume < 0.0
    tets[negative] = tets[negative][:, [0, 2, 1, 3]]
    volume = np.abs(volume)
    scale = float(np.ptp(nodes, axis=0).max()) if len(nodes) else 1.0
    keep = volume > 1.0e-14 * max(scale, 1.0e-30) ** 3
    return tets[keep], volume[keep]


def synthesize_tetrahedra(vertices: np.ndarray, faces: np.ndarray, interior_resolution: int = 12, force_fallback: bool = False) -> Tuple[np.ndarray, np.ndarray, str]:
    """Interior tetrahedral mesh: constrained tetgen when it succeeds, else winding-filtered Delaunay."""
    if len(faces) == 0 or len(vertices) < 4:
        raise IngestError("tetrahedral synthesis requires a triangle surface with at least 4 vertices")
    tetgen = None if force_fallback else _backend("tetgen")
    if tetgen is not None:
        try:
            generator = tetgen.TetGen(np.ascontiguousarray(vertices, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32))
            generator.tetrahedralize(order=1, mindihedral=10, minratio=1.5)
            nodes = np.asarray(generator.node, dtype=np.float64).reshape(-1, 3)
            elems = np.asarray(generator.elem, dtype=np.int64).reshape(-1, 4)
            elems, _ = _orient_tets(nodes, elems)
            if len(elems) > 0:
                return nodes, elems, "tetgen"
        except Exception:
            tetgen = None
    spatial = _backend("scipy.spatial")
    if spatial is None:
        raise IngestError("tetrahedral synthesis requires tetgen or scipy")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    step = float(max((hi - lo).max(), 1.0e-12)) / float(max(interior_resolution, 2))
    axes = [np.arange(lo[d] + 0.5 * step, hi[d], step) for d in range(3)]
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if len(lattice) > 0:
        lattice = lattice[winding_number(lattice, vertices, faces) > 0.5]
        if len(lattice) > 0:
            near, _ = spatial.cKDTree(vertices).query(lattice)
            lattice = lattice[near > 0.25 * step]
    nodes = np.concatenate([vertices, lattice], axis=0)
    try:
        simplices = np.asarray(spatial.Delaunay(nodes).simplices, dtype=np.int64)
    except Exception as exc:
        raise IngestError(f"Delaunay tetrahedralization failed: {exc}") from exc
    centroids = nodes[simplices].mean(axis=1)
    simplices = simplices[winding_number(centroids, vertices, faces) > 0.5]
    simplices, _ = _orient_tets(nodes, simplices)
    if len(simplices) == 0:
        raise IngestError("surface encloses no interior volume (mesh is open or inverted)")
    used = np.unique(simplices)
    remap = np.full(len(nodes), -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    return nodes[used], remap[simplices], "delaunay-winding"


# ----------------------------------------------------------------------------------------------
# Certification and ingestion policy
# ----------------------------------------------------------------------------------------------

def position_welded_surface(vertices: np.ndarray, faces: np.ndarray, rel_tolerance: float = 1.0e-7) -> Tuple[np.ndarray, np.ndarray]:
    """Surface with UV-seam duplicates merged by position (topology used for manifold checks, CSG, tets)."""
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0))) if len(vertices) else 0.0
    keep, welded = weld_vertices(vertices, faces, rel_tolerance * diagonal)
    welded_vertices, welded_faces, _ = compact_mesh(vertices[keep], welded, {})
    return welded_vertices, welded_faces


def verify_asset(asset: IngestedAsset, rel_tolerance: float = 1.0e-7) -> IngestCertificate:
    """Check finiteness, index bounds, manifoldness, UV, tetrahedral orientation and volume invariants."""
    v, f = asset.vertices, asset.faces
    finite = bool(np.isfinite(v).all())
    for attribute in (asset.normals, asset.colors, asset.uvs, asset.tet_vertices):
        finite = finite and (attribute is None or bool(np.isfinite(attribute).all()))
    indices_valid = bool(f.size == 0 or (f.min() >= 0 and f.max() < len(v)))
    non_degenerate, watertight, boundary, non_manifold, euler = True, False, 0, 0, 0
    if f.size and indices_valid and finite:
        tri = v[f]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        non_degenerate = bool((area > 0.0).all())
        welded_vertices, welded_faces = position_welded_surface(v, f, rel_tolerance)
        if len(welded_faces) > 0:
            boundary, non_manifold, euler = edge_manifold_stats(welded_faces, len(welded_vertices))
            watertight = boundary == 0 and non_manifold == 0
    uv_valid = asset.uvs is None or bool(asset.uvs.shape == (len(v), 2) and np.isfinite(asset.uvs).all())
    tets_valid = True
    if asset.tets is not None:
        nodes = asset.tet_vertices
        tets_valid = bool(nodes is not None and asset.tets.ndim == 2 and asset.tets.shape[1] == 4 and len(asset.tets) > 0
                          and asset.tets.min() >= 0 and asset.tets.max() < len(nodes))
        if tets_valid:
            p = nodes[asset.tets]
            signed = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
            tets_valid = bool((signed > 0.0).all())
    volume_valid = True
    if asset.volume is not None:
        volume_valid = bool(asset.volume.ndim == 3 and np.isfinite(asset.volume).all() and asset.affine is not None
                            and asset.affine.shape == (4, 4) and abs(float(np.linalg.det(asset.affine[:3, :3]))) > 0.0)
    return IngestCertificate(finite=finite, indices_valid=indices_valid, non_degenerate=non_degenerate, watertight=watertight,
                             boundary_edges=int(boundary), non_manifold_edges=int(non_manifold), euler_characteristic=int(euler),
                             uv_valid=uv_valid, tets_valid=tets_valid, volume_valid=volume_valid)


@dataclass
class IngestConfig:
    """Tunable ingestion policy for every asset domain."""

    weld_tolerance: float = 1.0e-7
    auto_uv: bool = True
    auto_tet: bool = False
    uv_max_faces: int = 200000
    tet_interior_resolution: int = 12
    iso_level: Optional[float] = None
    volume_max_dim: int = 192
    extract_isosurface: bool = True
    point_voxel_size: float = 0.0
    estimate_normals: bool = True
    normal_neighbors: int = 16
    reconstruct_point_clouds: bool = False
    reconstruction_resolution: int = 64
    poisson_depth: int = 8
    cad_linear_deflection: float = 0.001
    cad_angular_deflection: float = 0.5
    cad_curve_flatten: float = 0.01
    csg_resolution: int = 48
    force_fallback: bool = False


_NATIVE_MESH_DECODERS = {".obj": _load_obj, ".stl": _load_stl, ".ply": _load_ply, ".off": _load_off,
                         ".glb": _load_gltf, ".gltf": _load_gltf, ".fbx": _load_fbx}
_DECODE_ERRORS = (IngestError, ValueError, IndexError, KeyError, TypeError, struct.error, UnicodeError, OSError, zlib.error)


def _reraise_decode(exc: BaseException, path: Path) -> None:
    """Re-raise a decoder failure as IngestError, preserving IngestError instances unchanged."""
    if isinstance(exc, IngestError):
        raise exc
    raise IngestError(f"failed to decode {path}: {exc}") from exc


class UniversalIngestor:
    """Domain adapter turning any mesh, point cloud, medical volume or CAD file into a certified IngestedAsset."""

    def __init__(self, config: Optional[IngestConfig] = None, **overrides: Any) -> None:
        base = dict(vars(config)) if config is not None else {}
        base.update(overrides)
        try:
            self.config = IngestConfig(**base)
        except TypeError as exc:
            raise IngestError(f"invalid ingestion option: {exc}") from exc

    @staticmethod
    def detect_domain(path: PathLike) -> Tuple[str, str]:
        """Classify a path as (domain, extension) with domain in mesh/point_cloud/volume/cad."""
        p = Path(path)
        if p.is_dir():
            return "volume", ".dcm"
        ext = ".nii.gz" if p.name.lower().endswith(".nii.gz") else p.suffix.lower()
        for domain, extensions in supported_formats().items():
            if ext in extensions:
                return domain, ext
        if p.is_file():
            with open(p, "rb") as handle:
                if handle.read(132)[128:132] == b"DICM":
                    return "volume", ".dcm"
        return "mesh", ext

    def ingest(self, path: PathLike) -> IngestedAsset:
        """Ingest any supported file or DICOM directory, dispatching on its detected domain."""
        p = Path(path)
        if not p.exists():
            raise IngestError(f"path does not exist: {p}")
        domain, _ = self.detect_domain(p)
        if domain == "point_cloud":
            return self.ingest_point_cloud(p)
        if domain == "volume":
            return self.ingest_volume(p)
        if domain == "cad":
            return self.ingest_cad(p)
        return self.ingest_mesh(p)

    def ingest_mesh(self, path: PathLike) -> IngestedAsset:
        """Ingest OBJ/FBX/GLB/glTF/USD/STL/PLY/OFF (or any trimesh format) as a welded triangle mesh."""
        p = Path(path)
        ext = p.suffix.lower()
        try:
            if ext in (".usd", ".usda", ".usdc", ".usdz"):
                raw, backend = _load_usd(p)
            elif ext in _NATIVE_MESH_DECODERS:
                raw, backend = _NATIVE_MESH_DECODERS[ext](p), "noosura-" + ext.lstrip(".")
            else:
                raw, backend = _load_trimesh(p), "trimesh"
        except _DECODE_ERRORS as exc:
            if _backend("trimesh") is None or ext not in _NATIVE_MESH_DECODERS:
                _reraise_decode(exc, p)
            try:
                raw, backend = _load_trimesh(p), "trimesh"
            except IngestError:
                raise IngestError(f"failed to decode {p}: {exc}") from exc
        if len(raw["faces"]) == 0:
            return self._finish_points(raw, str(p), ext, {"decoder": backend})
        return self._finish_surface(raw, "mesh", str(p), ext, {"decoder": backend})

    def ingest_point_cloud(self, path: PathLike) -> IngestedAsset:
        """Ingest PCD/LAS/LAZ/XYZ/PTS point clouds with dedup, normals and optional surface reconstruction."""
        p = Path(path)
        ext = p.suffix.lower()
        try:
            if ext == ".pcd":
                raw, backend = _load_pcd(p), "noosura-pcd"
            elif ext in (".las", ".laz"):
                raw, backend = _load_las(p)
            else:
                raw, backend = _load_xyz(p), "noosura-xyz"
        except _DECODE_ERRORS as exc:
            o3d = None if (self.config.force_fallback or ext in (".las", ".laz")) else _backend("open3d")
            if o3d is None:
                _reraise_decode(exc, p)
            cloud = o3d.io.read_point_cloud(str(p))
            points = np.asarray(cloud.points, dtype=np.float64)
            if len(points) == 0:
                raise IngestError(f"failed to decode {p}: {exc}") from exc
            raw = _raw(points, colors=np.asarray(cloud.colors) if cloud.has_colors() else None,
                       normals=np.asarray(cloud.normals) if cloud.has_normals() else None)
            backend = "open3d"
        return self._finish_points(raw, str(p), ext, {"decoder": backend})

    def ingest_volume(self, path: PathLike) -> IngestedAsset:
        """Ingest NIfTI/NRRD/DICOM/MetaImage scalar fields and extract their iso-surface."""
        cfg = self.config
        p = Path(path)
        _, ext = self.detect_domain(p)
        try:
            if ext in (".nii", ".nii.gz"):
                record = _load_nifti(p, cfg.force_fallback)
            elif ext in (".nrrd", ".nhdr"):
                record = _load_nrrd(p, cfg.force_fallback)
            elif ext == ".dcm":
                record = _load_dicom(p, cfg.force_fallback)
            else:
                record = _load_sitk_file(p)
                if record is None:
                    raise IngestError(f"MetaImage ingestion requires SimpleITK: {p}")
        except _DECODE_ERRORS as exc:
            _reraise_decode(exc, p)
        volume, affine, meta, backend = record
        if volume.ndim != 3 or volume.size == 0:
            raise IngestError(f"volume payload is not a non-empty 3D field: {p}")
        stride = int(max(1, -(-max(volume.shape) // max(int(cfg.volume_max_dim), 2))))
        if stride > 1:
            volume = volume[::stride, ::stride, ::stride]
            affine = affine @ np.diag([float(stride), float(stride), float(stride), 1.0])
        finite = np.isfinite(volume)
        if not bool(finite.all()):
            volume = np.where(finite, volume, volume[finite].min() if bool(finite.any()) else 0.0)
        volume = np.ascontiguousarray(volume, dtype=np.float32)
        meta = dict(meta, shape=tuple(int(s) for s in volume.shape), stride=stride)
        backends = {"decoder": backend}
        lo, hi = float(volume.min()), float(volume.max())
        if cfg.extract_isosurface and min(volume.shape) >= 2 and hi > lo:
            level = float(cfg.iso_level) if cfg.iso_level is not None else otsu_threshold(volume)
            if cfg.iso_level is None and not (lo < level < hi):
                level = 0.5 * (lo + hi)
            verts, faces, iso_backend = extract_isosurface(volume, level, force_fallback=cfg.force_fallback)
            if len(faces) > 0:
                if np.linalg.det(affine[:3, :3]) < 0.0:
                    faces = faces[:, ::-1]
                backends["isosurface"] = iso_backend
                raw = _raw(_apply_affine(verts, affine), faces, iso_level=level, **meta)
                return self._finish_surface(raw, "volume", str(p), ext, backends, volume=volume, affine=affine)
        asset = IngestedAsset(kind="volume", source=str(p), format=ext, vertices=np.zeros((0, 3), dtype=np.float64),
                              faces=np.zeros((0, 3), dtype=np.int64), volume=volume, affine=affine, backends=backends, metadata=meta)
        asset.certificate = verify_asset(asset, cfg.weld_tolerance)
        return asset

    def ingest_cad(self, path: PathLike) -> IngestedAsset:
        """Ingest DXF drawings and STEP/IGES B-Rep solids as tessellated, welded surfaces."""
        cfg = self.config
        p = Path(path)
        ext = p.suffix.lower()
        try:
            if ext == ".dxf":
                ezdxf = None if cfg.force_fallback else _backend("ezdxf")
                if ezdxf is not None:
                    raw, backend = _load_dxf_ezdxf(p, ezdxf, cfg.cad_curve_flatten), "ezdxf"
                else:
                    raw, backend = _load_dxf_ascii(p), "noosura-dxf"
            elif not cfg.force_fallback and _backend("OCP") is not None:
                try:
                    raw, backend = _load_brep_ocp(p, cfg.cad_linear_deflection, cfg.cad_angular_deflection), "OCP"
                except IngestError:
                    if ext in (".iges", ".igs"):
                        raise
                    raw, backend = _load_step_text(p), "noosura-step"
            elif ext in (".iges", ".igs"):
                raise IngestError(f"IGES ingestion requires cadquery-ocp: {p}")
            else:
                raw, backend = _load_step_text(p), "noosura-step"
        except _DECODE_ERRORS as exc:
            _reraise_decode(exc, p)
        return self._finish_surface(raw, "cad", str(p), ext, {"decoder": backend})

    def unwrap_uv(self, asset: IngestedAsset) -> IngestedAsset:
        """Generate a UV atlas in place (vertices are split along chart seams)."""
        if asset.num_faces == 0:
            raise IngestError("UV unwrapping requires a triangle surface")
        cfg = self.config
        vmapping, faces, uvs, backend = unwrap_uv_atlas(asset.vertices, asset.faces, cfg.uv_max_faces, cfg.force_fallback)
        asset.vertices = np.ascontiguousarray(asset.vertices[vmapping])
        asset.normals = None if asset.normals is None else np.ascontiguousarray(asset.normals[vmapping])
        asset.colors = None if asset.colors is None else np.ascontiguousarray(asset.colors[vmapping])
        asset.faces, asset.uvs = faces, uvs
        asset.backends["uv"] = backend
        asset.certificate = verify_asset(asset, cfg.weld_tolerance)
        return asset

    def tetrahedralize(self, asset: IngestedAsset) -> IngestedAsset:
        """Synthesize the interior tetrahedral mesh of a closed surface in place."""
        cfg = self.config
        surface_vertices, surface_faces = position_welded_surface(asset.vertices, asset.faces, cfg.weld_tolerance)
        nodes, tets, backend = synthesize_tetrahedra(surface_vertices, surface_faces, cfg.tet_interior_resolution, cfg.force_fallback)
        asset.tet_vertices, asset.tets = nodes, tets
        asset.backends["tet"] = backend
        asset.certificate = verify_asset(asset, cfg.weld_tolerance)
        return asset

    def csg(self, a: IngestedAsset, b: IngestedAsset, operation: str = "union") -> IngestedAsset:
        """Boolean-combine two closed surface assets into a new certified CAD asset."""
        cfg = self.config
        if a.num_faces == 0 or b.num_faces == 0:
            raise IngestError("CSG requires two triangle surfaces")
        va, fa = position_welded_surface(a.vertices, a.faces, cfg.weld_tolerance)
        vb, fb = position_welded_surface(b.vertices, b.faces, cfg.weld_tolerance)
        vertices, faces, backend = csg_boolean(va, fa, vb, fb, operation, cfg.csg_resolution, cfg.force_fallback)
        if len(faces) == 0:
            raise IngestError(f"CSG {operation} produced an empty solid")
        return self._finish_surface(_raw(vertices, faces, operands=(a.source, b.source)), "cad", f"csg:{operation.lower()}", ".csg", {"csg": backend})

    def _finish_points(self, raw: RawMesh, source: str, fmt: str, backends: Dict[str, str]) -> IngestedAsset:
        """Clean, deduplicate and orient a point set; optionally reconstruct its surface."""
        cfg = self.config
        points = raw["vertices"]
        keep = np.nonzero(np.isfinite(points).all(axis=1))[0]
        selected, dedup_backend = deduplicate_points(points[keep], cfg.point_voxel_size, cfg.force_fallback)
        keep = keep[selected]
        if keep.size == 0:
            raise IngestError(f"point cloud has no finite points: {source}")
        points = np.ascontiguousarray(points[keep])
        colors = None if raw["colors"] is None else np.ascontiguousarray(raw["colors"][keep])
        normals = None if raw["normals"] is None else raw["normals"][keep]
        backends = dict(backends, dedup=dedup_backend)
        if normals is not None:
            length = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.where(length > 1.0e-30, length, 1.0) if bool(np.isfinite(normals).all()) else None
        if normals is None and cfg.estimate_normals:
            normals, backends["normals"] = estimate_point_normals(points, cfg.normal_neighbors, cfg.force_fallback)
        meta = dict(raw["meta"], num_points=int(len(points)))
        if cfg.reconstruct_point_clouds and normals is not None and len(points) >= 16:
            verts, faces, backends["reconstruction"] = reconstruct_surface(points, normals, cfg.reconstruction_resolution, cfg.poisson_depth, cfg.force_fallback)
            return self._finish_surface(_raw(verts, faces, **meta), "point_cloud", source, fmt, backends)
        asset = IngestedAsset(kind="point_cloud", source=source, format=fmt, vertices=points, faces=np.zeros((0, 3), dtype=np.int64),
                              normals=normals, colors=colors, backends=backends, metadata=meta)
        asset.certificate = verify_asset(asset, cfg.weld_tolerance)
        return asset

    def _finish_surface(self, raw: RawMesh, kind: str, source: str, fmt: str, backends: Dict[str, str],
                        volume: Optional[np.ndarray] = None, affine: Optional[np.ndarray] = None) -> IngestedAsset:
        """Validate, weld, compact and certify a surface, then run automatic UV and tetrahedral synthesis."""
        cfg = self.config
        v, f = raw["vertices"], raw["faces"]
        attrs: Dict[str, Optional[np.ndarray]] = {key: raw[key] for key in ("uvs", "colors", "normals")}
        meta = dict(raw["meta"])
        segments = meta.pop("segments", None)
        if f.size and (f.min() < 0 or f.max() >= len(v)):
            raise IngestError(f"face index out of range in {source}")
        finite = np.isfinite(v).all(axis=1)
        if not bool(finite.all()):
            if f.size:
                f = f[finite[f].all(axis=1)]
                v = np.where(finite[:, None], v, 0.0)
            else:
                v = v[finite]
                attrs = {key: (None if a is None else a[finite]) for key, a in attrs.items()}
        if f.size:
            diagonal = float(np.linalg.norm(np.ptp(v, axis=0)))
            keep, f = weld_vertices(v, f, cfg.weld_tolerance * diagonal, attrs["uvs"])
            v = v[keep]
            attrs = {key: (None if a is None else a[keep]) for key, a in attrs.items()}
            if f.size:
                _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
                f = f[np.sort(first)]
                tri = v[f]
                f = f[np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 0.0]
            v, f, attrs = compact_mesh(v, f, attrs)
        if f.size == 0 and segments is None and volume is None:
            raise IngestError(f"no valid triangles remain after cleaning {source}")
        f = np.ascontiguousarray(f.reshape(-1, 3), dtype=np.int64)
        v = np.ascontiguousarray(v, dtype=np.float64)
        normals = attrs["normals"]
        if f.size:
            if normals is not None and bool(np.isfinite(normals).all()):
                length = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = normals / np.where(length > 1.0e-30, length, 1.0)
            else:
                normals = vertex_normals(v, f)
        asset = IngestedAsset(kind=kind, source=source, format=fmt, vertices=v, faces=f, normals=normals, colors=attrs["colors"],
                              uvs=attrs["uvs"], volume=volume, affine=affine,
                              segments=None if segments is None else np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3),
                              backends=dict(backends), metadata=meta)
        if f.size and cfg.auto_uv and asset.uvs is None:
            self.unwrap_uv(asset)
        if f.size and cfg.auto_tet:
            try:
                self.tetrahedralize(asset)
            except IngestError as exc:
                asset.metadata["tet_error"] = str(exc)
        asset.certificate = verify_asset(asset, cfg.weld_tolerance)
        asset.metadata["watertight"] = bool(asset.certificate.watertight)
        return asset


_DEFAULT_INGESTOR: Optional[UniversalIngestor] = None


def get_ingestor(**overrides: Any) -> UniversalIngestor:
    """Shared default ingestor, or a fresh one when configuration overrides are given."""
    global _DEFAULT_INGESTOR
    if overrides:
        return UniversalIngestor(**overrides)
    if _DEFAULT_INGESTOR is None:
        _DEFAULT_INGESTOR = UniversalIngestor()
    return _DEFAULT_INGESTOR


def ingest(path: PathLike, **overrides: Any) -> IngestedAsset:
    """Ingest any supported mesh, point cloud, medical volume or CAD asset in one call."""
    return get_ingestor(**overrides).ingest(path)


__all__ = [
    "CAD_EXTENSIONS", "IngestCertificate", "IngestConfig", "IngestError", "IngestedAsset", "MESH_EXTENSIONS", "POINT_EXTENSIONS",
    "UniversalIngestor", "UnsupportedFormatError", "VOLUME_EXTENSIONS", "box_projection_unwrap", "compact_mesh", "csg_boolean",
    "deduplicate_points", "edge_manifold_stats", "estimate_point_normals", "extract_isosurface", "get_ingestor", "ingest",
    "ingest_backends", "marching_tetrahedra", "otsu_threshold", "position_welded_surface", "reconstruct_surface",
    "supported_formats", "synthesize_tetrahedra", "triangulate_polygons", "unwrap_uv_atlas", "verify_asset", "vertex_normals",
    "weld_vertices", "winding_number",
]
