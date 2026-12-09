"""Direct native OpenUSD exporter: pxr backend plus an exact USDA text fallback for pxr-less hosts."""
from __future__ import annotations

import math
import re
import struct
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdSkel, Vt
    _PXR = True
except Exception:  # pxr is optional locally; the USDA text writer is the fallback
    Gf = Sdf = Usd = UsdGeom = UsdPhysics = UsdShade = UsdSkel = Vt = None
    _PXR = False

MAX_JOINTS = 64
TOP_K = 4
_EPS = 1e-12
_ID4 = np.array([1.0, 0.0, 0.0, 0.0])


class USDPackagerError(RuntimeError):
    """Raised when an asset package cannot be exported as valid OpenUSD."""


# ----------------------------------------------------------------------------------------------
# numpy / quaternion helpers (quaternions are wxyz, USD matrices are row-vector 4x4)
# ----------------------------------------------------------------------------------------------
def _np(x: Any, dtype: Any = None) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    return a.astype(dtype, copy=False) if dtype is not None else a


def _ident(name: Any) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name)) or "_"
    return "_" + s if s[0].isdigit() else s


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), _EPS)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_norm(q: np.ndarray) -> np.ndarray:
    return _unit(q)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.concatenate([np.zeros_like(v[..., :1]), v], -1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


def quat_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc unit quaternion rotating unit vectors a onto b (handles antiparallel)."""
    d = np.sum(a * b, -1, keepdims=True)
    q = np.concatenate([1.0 + d, np.cross(a, b)], -1)
    flip = (1.0 + d[..., 0]) < 1e-9
    if np.any(flip):
        ref = np.where(np.abs(a[..., :1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        ax = _unit(np.cross(a, ref))
        q = np.where(flip[..., None], np.concatenate([np.zeros_like(d), ax], -1), q)
    return quat_norm(q)


def trs_matrices(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(quat_norm(q), -1, 0)
    r = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))
    m = np.zeros(q.shape[:-1] + (4, 4))
    m[..., :3, :3] = np.swapaxes(r, -1, -2)
    m[..., 3, :3] = t
    m[..., 3, 3] = 1.0
    return m


# ----------------------------------------------------------------------------------------------
# in-memory USD scene model (backend neutral)
# ----------------------------------------------------------------------------------------------
@dataclass
class UsdAttr:
    type: str
    value: Any = None
    samples: Optional[Dict[float, Any]] = None
    connect: Optional[str] = None
    uniform: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UsdPrim:
    path: str
    type: str
    attrs: Dict[str, UsdAttr] = field(default_factory=dict)
    rels: Dict[str, List[str]] = field(default_factory=dict)
    api: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    children: List["UsdPrim"] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    def child(self, name: str, type_name: str, **meta: Any) -> "UsdPrim":
        c = UsdPrim(f"{self.path}/{name}", type_name, meta=dict(meta))
        if any(k.path == c.path for k in self.children):
            raise USDPackagerError(f"duplicate prim {c.path}")
        self.children.append(c)
        return c

    def set(self, name: str, type_name: str, value: Any = None, *, uniform: bool = False,
            connect: Optional[str] = None, samples: Optional[Dict[float, Any]] = None, **meta: Any) -> UsdAttr:
        a = self.attrs[name] = UsdAttr(type_name, value, samples, connect, uniform, meta)
        return a

    def walk(self) -> Iterator["UsdPrim"]:
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class UsdScene:
    root: UsdPrim
    layer: Dict[str, Any]
    stats: Dict[str, int] = field(default_factory=dict)
    humanoid: Optional["HumanoidMap"] = None
    certificate: Optional["SkeletonCertificate"] = None

    def walk(self) -> Iterator[UsdPrim]:
        return self.root.walk()


# ----------------------------------------------------------------------------------------------
# USDA text emitter (exact fallback)
# ----------------------------------------------------------------------------------------------
def _meta_val(v: Any) -> str:
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"' if isinstance(v, str) else repr(v)


def _scalar(base: str, v: Any) -> str:
    if base == "bool":
        return "1" if v else "0"
    if base in ("string", "token"):
        return _meta_val(str(v))
    if base == "asset":
        return f"@{v}@"
    if base.startswith(("int", "uint")):
        return str(int(v))
    return repr(float(v)) if base.startswith(("double", "matrix", "quatd")) else "%.9g" % float(v)


def _fmt(type_name: str, v: Any) -> str:
    arr = type_name.endswith("[]")
    base = type_name[:-2] if arr else type_name

    def el(x: Any) -> str:
        if isinstance(x, (str, bytes)) or np.ndim(x) == 0:
            return _scalar(base, x)
        return "(" + ", ".join(el(y) for y in x) + ")"

    return "[" + ", ".join(el(x) for x in v) + "]" if arr else el(v)


def _emit_attr(name: str, a: UsdAttr, ind: str, out: List[str]) -> None:
    head = f"{'custom ' if name.startswith('noosura:') else ''}{'uniform ' if a.uniform else ''}{a.type} {name}"
    if a.samples is not None:
        out.append(f"{ind}{head}.timeSamples = {{")
        out += [f"{ind}    {t:.10g}: {_fmt(a.type, v)}," for t, v in sorted(a.samples.items(), key=lambda kv: kv[0])]
        out.append(f"{ind}}}")
    else:
        body = "" if a.value is None else f" = {_fmt(a.type, a.value)}"
        if a.meta:
            out += [f"{ind}{head}{body} (", *[f"{ind}    {k} = {_meta_val(v)}" for k, v in a.meta.items()], f"{ind})"]
        elif a.value is not None or a.connect is None:
            out.append(f"{ind}{head}{body}")
    if a.connect:
        out.append(f"{ind}{head}.connect = <{a.connect}>")


def _emit_prim(p: UsdPrim, ind: str, out: List[str]) -> None:
    meta = [f'kind = "{p.meta["kind"]}"'] if "kind" in p.meta else []
    if p.api:
        meta.append("prepend apiSchemas = [" + ", ".join(f'"{a}"' for a in p.api) + "]")
    head = f'{ind}def {p.type} "{p.name}"'
    out += [head + " (", *[f"{ind}    {m}" for m in meta], f"{ind})"] if meta else [head]
    out.append(ind + "{")
    i2 = ind + "    "
    for n, a in p.attrs.items():
        _emit_attr(n, a, i2, out)
    for n, ts in p.rels.items():
        tgt = "" if not ts else " = " + (f"<{ts[0]}>" if len(ts) == 1 else "[" + ", ".join(f"<{t}>" for t in ts) + "]")
        out.append(f"{i2}rel {n}{tgt}")
    for c in p.children:
        _emit_prim(c, i2, out)
    out.append(ind + "}")


def emit_usda(scene: UsdScene) -> str:
    """Serialise a UsdScene to USDA text (valid for .usd/.usda consumers)."""
    lines = ["#usda 1.0", "("] + [f"    {k} = {_meta_val(v)}" for k, v in scene.layer.items()] + [")", ""]
    _emit_prim(scene.root, "", lines)
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------
# pxr emitter (native OpenUSD)
# ----------------------------------------------------------------------------------------------
_VT_ARRAYS: Dict[str, Tuple[str, Any, int]] = {
    "float": ("FloatArray", np.float32, 1), "int": ("IntArray", np.int32, 1), "float2": ("Vec2fArray", np.float32, 2),
    "texCoord2f": ("Vec2fArray", np.float32, 2), "int3": ("Vec3iArray", np.int32, 3), "int4": ("Vec4iArray", np.int32, 4),
    **{k: ("Vec3fArray", np.float32, 3) for k in ("float3", "point3f", "normal3f", "vector3f", "color3f")},
}
_GF_SCALAR = {"float2": "Vec2f", "texCoord2f": "Vec2f", "float4": "Vec4f", "double3": "Vec3d",
              **{k: "Vec3f" for k in ("float3", "point3f", "normal3f", "vector3f", "color3f")}}


def _gf_quat(q: np.ndarray) -> Any:
    return Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3])))


def _vt(t: str, v: Any) -> Any:
    if t.endswith("[]"):
        base = t[:-2]
        if base in ("token", "string"):
            return (Vt.TokenArray if base == "token" else Vt.StringArray)([str(x) for x in v])
        if base == "quatf":
            return Vt.QuatfArray([_gf_quat(q) for q in np.asarray(v, np.float64)])
        if base == "matrix4d":
            return Vt.Matrix4dArray([Gf.Matrix4d(m.tolist()) for m in np.asarray(v, np.float64)])
        cls, dt, k = _VT_ARRAYS[base]
        a = np.ascontiguousarray(np.asarray(v), dtype=dt)
        a = a.reshape(-1) if k == 1 else a.reshape(-1, k)
        try:
            return getattr(Vt, cls).FromNumpy(a)
        except Exception:
            return getattr(Vt, cls)(a.tolist() if k == 1 else [getattr(Gf, cls[:-5])(*r) for r in a.tolist()])
    if t == "asset":
        return Sdf.AssetPath(str(v))
    if t == "quatf":
        return _gf_quat(np.asarray(v, np.float64))
    if t == "matrix4d":
        return Gf.Matrix4d(np.asarray(v, np.float64).tolist())
    if t in _GF_SCALAR:
        return getattr(Gf, _GF_SCALAR[t])(*[float(x) for x in v])
    return {"int": int, "uint": int, "float": float, "double": float, "bool": bool}.get(t, str)(v)


def _pxr_types() -> Dict[str, Any]:
    spec = {"SkelRoot": (UsdSkel, "Root"), "Skeleton": (UsdSkel, "Skeleton"), "SkelAnimation": (UsdSkel, "Animation"),
            "BlendShape": (UsdSkel, "BlendShape"), "Mesh": (UsdGeom, "Mesh"), "BasisCurves": (UsdGeom, "BasisCurves"),
            "Xform": (UsdGeom, "Xform"), "Scope": (UsdGeom, "Scope"), "Capsule": (UsdGeom, "Capsule"),
            "TetMesh": (UsdGeom, "TetMesh"), "Material": (UsdShade, "Material"), "Shader": (UsdShade, "Shader"),
            "PhysicsScene": (UsdPhysics, "Scene"), "PhysicsSphericalJoint": (UsdPhysics, "SphericalJoint")}
    return {k: getattr(m, c) for k, (m, c) in spec.items() if m is not None and hasattr(m, c)}


def _emit_pxr(scene: UsdScene, path: Path) -> None:
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    lay, types = scene.layer, _pxr_types()
    UsdGeom.SetStageUpAxis(stage, lay["upAxis"])
    UsdGeom.SetStageMetersPerUnit(stage, lay["metersPerUnit"])
    stage.SetTimeCodesPerSecond(lay["timeCodesPerSecond"])
    stage.SetFramesPerSecond(lay["framesPerSecond"])
    stage.SetStartTimeCode(lay["startTimeCode"])
    stage.SetEndTimeCode(lay["endTimeCode"])
    for p in scene.walk():
        cls = types.get(p.type)
        prim = cls.Define(stage, p.path).GetPrim() if cls else stage.DefinePrim(p.path, p.type)
        if "kind" in p.meta:
            Usd.ModelAPI(prim).SetKind(p.meta["kind"])
        for a in p.api:
            try:
                prim.AddAppliedSchema(a)
            except Exception:
                prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=list(p.api)))
        for n, a in p.attrs.items():
            sdf = Sdf.ValueTypeNames.Find(a.type)
            if not sdf:
                raise USDPackagerError(f"unknown Sdf type {a.type} for {p.path}.{n}")
            at = prim.CreateAttribute(n, sdf, n.startswith("noosura:"), Sdf.VariabilityUniform if a.uniform else Sdf.VariabilityVarying)
            if a.value is not None:
                at.Set(_vt(a.type, a.value))
            for t, v in (a.samples or {}).items():
                at.Set(_vt(a.type, v), Usd.TimeCode(float(t)))
            for k, v in a.meta.items():
                at.SetMetadata(k, v)
            if a.connect:
                at.AddConnection(Sdf.Path(a.connect))
        for n, ts in p.rels.items():
            prim.CreateRelationship(n).SetTargets([Sdf.Path(t) for t in ts])
    stage.SetDefaultPrim(stage.GetPrimAtPath(scene.root.path))
    stage.GetRootLayer().Save()


# ----------------------------------------------------------------------------------------------
# textures (stdlib PNG writer, no imaging dependency)
# ----------------------------------------------------------------------------------------------
def _u8(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a >> 8).astype(np.uint8)
    return np.rint(np.clip(a.astype(np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)


def write_png(path: Path, arr: Any) -> None:
    """Write an [H,W]|[H,W,2|3|4] float/uint8/uint16 array as an 8-bit PNG."""
    a = _u8(_np(arr))
    if a.ndim not in (2, 3):
        raise USDPackagerError("texture must be [H,W] or [H,W,C]")
    h, w = a.shape[:2]
    ctype = {1: 0, 2: 4, 3: 2, 4: 6}[1 if a.ndim == 2 else a.shape[2]]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1)], 1).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


_MAPS = ("Albedo", "Normal", "Roughness", "Metallic", "AO")


def _write_textures(tex: Mapping[str, Any], directory: Path, cap: int = 0) -> Dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    out: Dict[str, str] = {}
    for k in _MAPS:
        if tex.get(k) is None:
            continue
        a = _np(tex[k])
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        s = -(-max(a.shape[:2]) // cap) if cap and max(a.shape[:2]) > cap else 1
        write_png(directory / f"{k}.png", a[::s, ::s])
        out[k] = f"./{directory.name}/{k}.png"
    if tex.get("Spectral_LUT") is not None:
        np.save(directory / "Spectral_LUT.npy", _np(tex["Spectral_LUT"], np.float32))
        out["Spectral_LUT"] = f"./{directory.name}/Spectral_LUT.npy"
    return out


# ----------------------------------------------------------------------------------------------
# humanoid retargeting maps (UE5 Manny/Quinn + Unity HumanBodyBones)
# ----------------------------------------------------------------------------------------------
_FINGERS = (("Thumb", "thumb"), ("Index", "index"), ("Middle", "middle"), ("Ring", "ring"), ("Little", "pinky"))
_SEGS = ("Proximal", "Intermediate", "Distal")
_CENTRAL_UE5 = {"Hips": "pelvis", "Spine": "spine_01", "Chest": "spine_02", "UpperChest": "spine_03", "Neck": "neck_01", "Head": "head"}
_SIDED_UE5 = {"Shoulder": "clavicle", "UpperArm": "upperarm", "LowerArm": "lowerarm", "Hand": "hand", "UpperLeg": "thigh",
              "LowerLeg": "calf", "Foot": "foot", "Toes": "ball",
              **{f"{f}{s}": f"{u}_{i:02d}" for f, u in _FINGERS for i, s in enumerate(_SEGS, 1)}}
UE5_MANNEQUIN_MAP: Dict[str, str] = {**_CENTRAL_UE5, **{f"{S}{p}": f"{u}_{s}" for S, s in (("Left", "l"), ("Right", "r")) for p, u in _SIDED_UE5.items()}}
UNITY_HUMANOID_BONES: Tuple[str, ...] = tuple(list(_CENTRAL_UE5) + ["Jaw"] + [f"{S}{p}" for S in ("Left", "Right") for p in (*_SIDED_UE5, "Eye")])
UNITY_REQUIRED_BONES: Tuple[str, ...] = ("Hips", "Spine", "Head") + tuple(
    f"{S}{p}" for S in ("Left", "Right") for p in ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand"))
_NOISE = {"mixamorig", "armature", "bip01", "bip001", "skel", "def", "jnt"}


def _build_alias() -> Dict[Tuple[bool, str], str]:
    names = {"Hips": ("hips", "pelvis", "hip"), "Spine": ("spine", "spine01"), "Chest": ("chest", "spine1", "spine02"),
             "UpperChest": ("upperchest", "spine2", "spine03"), "Neck": ("neck", "neck1", "neck01"), "Head": ("head",), "Jaw": ("jaw",),
             "Shoulder": ("shoulder", "clavicle"), "UpperArm": ("upperarm", "arm"), "LowerArm": ("lowerarm", "forearm"), "Hand": ("hand",),
             "UpperLeg": ("upperleg", "thigh", "upleg"), "LowerLeg": ("lowerleg", "calf", "leg", "shin"), "Foot": ("foot",),
             "Toes": ("toes", "toe", "toebase", "ball"), "Eye": ("eye",)}
    for f, u in _FINGERS:
        for i, s in enumerate(_SEGS, 1):
            names[f"{f}{s}"] = tuple(dict.fromkeys(
                [f"{f.lower()}{s.lower()}", f"{u}{i}", f"{u}0{i}", f"hand{f.lower()}{i}", f"hand{u}{i}", f"{f.lower()}{i}"]))
    sided = set(_SIDED_UE5) | {"Eye"}
    table: Dict[Tuple[bool, str], str] = {}
    for part, alts in names.items():
        for a in alts:
            table.setdefault((part in sided, a), part)
    return table


_ALIAS = _build_alias()


def _split_side(name: Any) -> Tuple[Optional[str], str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name).split(":")[-1])
    toks = [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t and t not in _NOISE]
    side = next((("l" if t in ("l", "left") else "r") for t in toks if t in ("l", "left", "r", "right")), None)
    return side, "".join(t for t in toks if t not in ("l", "left", "r", "right"))


@dataclass
class HumanoidMap:
    unity: Dict[str, str]
    ue5: Dict[str, str]
    missing: List[str]

    @property
    def ok(self) -> bool:
        return not self.missing


def resolve_humanoid_bones(joint_names: Any) -> HumanoidMap:
    """Map arbitrary joint names to Unity HumanBodyBones (joint->bone) and UE5 Manny/Quinn names."""
    found: Dict[str, str] = {}
    for jn in joint_names:
        side, base = _split_side(jn)
        part = _ALIAS.get((side is not None, base))
        if part is not None:
            found.setdefault(part if side is None else ("Left" if side == "l" else "Right") + part, jn)
    return HumanoidMap({j: k for k, j in found.items()}, {found[k]: v for k, v in UE5_MANNEQUIN_MAP.items() if k in found},
                       [b for b in UNITY_REQUIRED_BONES if b not in found])


# ----------------------------------------------------------------------------------------------
# HoTT-style skeleton path contract and rig preparation
# ----------------------------------------------------------------------------------------------
@dataclass
class SkeletonCertificate:
    joint_count: int
    within_limit: bool
    acyclic: bool
    single_root: bool
    contractible: bool
    finite: bool
    unit_quaternions: bool
    max_depth: int
    min_bone_length: float

    @property
    def ok(self) -> bool:
        return all((self.within_limit, self.acyclic, self.single_root, self.contractible, self.finite, self.unit_quaternions))


def _depths(parents: np.ndarray) -> Tuple[np.ndarray, bool]:
    j = len(parents)
    cur, depth = np.arange(j), np.zeros(j, np.int64)
    for _ in range(j + 1):
        alive = cur >= 0
        depth += alive
        cur = np.where(alive, parents[np.maximum(cur, 0)], -1)
    return depth, bool(np.all(cur < 0))


def verify_skeleton_paths(parents: Any, heads: Any, rotations: Any = None, max_joints: int = MAX_JOINTS) -> SkeletonCertificate:
    """Tree == contractible path space: unique root, acyclic parent map, E = J-1, unit rotations, finite heads."""
    p, h = _np(parents, np.int64).ravel(), _np(heads, np.float64).reshape(-1, 3)
    j = len(p)
    if j == 0 or p.max() >= j or p.min() < -1 or h.shape[0] != j:
        return SkeletonCertificate(j, False, False, False, False, False, False, 0, 0.0)
    depth, acyclic = _depths(p)
    roots, edges = int(np.sum(p < 0)), int(np.sum(p >= 0))
    step = np.linalg.norm(h - h[np.maximum(p, 0)], axis=-1)[p >= 0]
    q_ok = rotations is None or bool(np.allclose(np.linalg.norm(_np(rotations, np.float64), axis=-1), 1.0, atol=1e-3))
    return SkeletonCertificate(j, 0 < j <= max_joints, acyclic, roots == 1, acyclic and roots == 1 and edges == j - 1,
                               bool(np.all(np.isfinite(h))), q_ok, int(depth.max() - 1) if acyclic else 0,
                               float(step.min()) if step.size else 0.0)


@dataclass
class _Rig:
    raw: List[str]
    names: List[str]
    paths: List[str]
    parents: np.ndarray
    heads: np.ndarray
    tails: np.ndarray
    local_q: np.ndarray
    world_q: np.ndarray
    sel: np.ndarray
    new_index: np.ndarray
    radius: np.ndarray
    masses: np.ndarray
    cert: SkeletonCertificate


def _compact(parents: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    j = len(parents)
    keep = np.flatnonzero(mask)
    pos = -np.ones(j, np.int64)
    pos[keep] = np.arange(len(keep))
    anc = np.arange(j)
    for _ in range(j):
        act = np.where(anc >= 0, mask[np.maximum(anc, 0)], True)
        anc = np.where(act, anc, parents[np.maximum(anc, 0)])
    raw = np.where(anc >= 0, pos[np.maximum(anc, 0)], -1)
    new_parents = np.where(parents[keep] >= 0, raw[np.maximum(parents[keep], 0)], -1)
    return keep, new_parents, np.where(raw >= 0, raw, 0)


def _default_tails(heads: np.ndarray, parents: np.ndarray) -> np.ndarray:
    tails, first = heads.copy(), -np.ones(len(parents), np.int64)
    for j in range(len(parents) - 1, -1, -1):
        if parents[j] >= 0:
            first[parents[j]] = j
    for j in range(len(parents)):
        if first[j] >= 0:
            tails[j] = heads[first[j]]
        elif parents[j] >= 0:
            tails[j] = heads[j] + 0.5 * (heads[j] - heads[parents[j]])
        else:
            tails[j] = heads[j] + np.array([0.0, 0.1, 0.0])
    return tails


def _prepare_rig(pkg: "USDAssetPackage", cfg: "USDPackagerConfig") -> Optional[_Rig]:
    if pkg.bone_heads is None:
        return None
    heads0 = _np(pkg.bone_heads, np.float64).reshape(-1, 3)
    j0 = len(heads0)
    if pkg.joint_parents is None:
        raise USDPackagerError("joint_parents is required when bone_heads is given")
    par = _np(pkg.joint_parents, np.int64).ravel()
    if len(par) != j0 or par.max() >= j0:
        raise USDPackagerError("joint_parents must be [J] with entries < J")
    mask = np.ones(j0, bool) if pkg.joint_mask is None else _np(pkg.joint_mask).astype(bool).ravel()
    keep, par1, remap = _compact(par, mask)
    depth, acyclic = _depths(par1)
    if not acyclic:
        raise USDPackagerError("joint hierarchy contains a cycle")
    order = np.argsort(depth, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    parents = np.where(par1[order] >= 0, inv[np.maximum(par1[order], 0)], -1)
    sel, j = keep[order], len(keep)
    raw_all = list(pkg.joint_names) if pkg.joint_names is not None else [f"joint_{i}" for i in range(j0)]
    raw = [str(raw_all[i]) for i in sel]
    seen: Dict[str, int] = {}
    names = []
    for r in raw:
        n = _ident(r)
        seen[n] = seen.get(n, -1) + 1
        names.append(n if seen[n] == 0 else f"{n}_{seen[n]}")
    paths: List[str] = []
    for i in range(j):
        paths.append(names[i] if parents[i] < 0 else f"{paths[parents[i]]}/{names[i]}")
    heads = heads0[sel]
    tails = _np(pkg.bone_tails, np.float64).reshape(-1, 3)[sel] if pkg.bone_tails is not None else _default_tails(heads, parents)
    lq = np.tile(_ID4, (j, 1)) if pkg.joint_rotations is None else quat_norm(_np(pkg.joint_rotations, np.float64).reshape(-1, 4)[sel])
    wq = lq.copy()
    for i in range(j):
        if parents[i] >= 0:
            wq[i] = quat_mul(wq[parents[i]], lq[i])
    radius = np.full(j0, cfg.default_bone_radius) if pkg.bone_radius is None else np.broadcast_to(_np(pkg.bone_radius, np.float64).ravel(), (j0,))
    masses = np.ones(j0) if pkg.joint_masses is None else _np(pkg.joint_masses, np.float64).ravel()[:j0]
    cert = verify_skeleton_paths(parents, heads, lq, cfg.max_joints)
    if not cert.ok:
        raise USDPackagerError(f"skeleton path contract failed: {cert}")
    return _Rig(raw, names, paths, parents, heads, tails, lq, wq, sel, inv[remap], np.maximum(radius[sel], 1e-4),
                np.maximum(masses[sel], 1e-6), cert)


def _skel_matrices(rig: _Rig) -> Tuple[np.ndarray, np.ndarray]:
    pp = np.maximum(rig.parents, 0)
    lt = np.where((rig.parents >= 0)[:, None], quat_rotate(quat_conj(rig.world_q[pp]), rig.heads - rig.heads[pp]), rig.heads)
    return trs_matrices(rig.world_q, rig.heads), trs_matrices(rig.local_q, lt)


def _fill_skeleton(skel: UsdPrim, rig: _Rig, anim_path: Optional[str]) -> HumanoidMap:
    bind, rest = _skel_matrices(rig)
    skel.api.append("SkelBindingAPI")
    skel.set("joints", "token[]", rig.paths, uniform=True)
    skel.set("jointNames", "token[]", rig.names, uniform=True)
    skel.set("bindTransforms", "matrix4d[]", bind, uniform=True)
    skel.set("restTransforms", "matrix4d[]", rest, uniform=True)
    if anim_path:
        skel.rels["skel:animationSource"] = [anim_path]
    hm, by = resolve_humanoid_bones(rig.raw), dict(zip(rig.raw, rig.paths))
    for key, table in (("unity", hm.unity), ("ue5", hm.ue5)):
        skel.set(f"noosura:retarget:{key}:joints", "string[]", [by[k] for k in table])
        skel.set(f"noosura:retarget:{key}:bones", "string[]", list(table.values()))
    skel.set("noosura:hott:contractible", "bool", rig.cert.contractible)
    skel.set("noosura:hott:maxDepth", "int", rig.cert.max_depth)
    skel.set("noosura:hott:jointCount", "int", rig.cert.joint_count)
    return hm


# ----------------------------------------------------------------------------------------------
# mesh, skinning, blendshapes
# ----------------------------------------------------------------------------------------------
def _polygons(faces: Any, nv: int) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(faces, tuple) and len(faces) == 2:
        counts, idx = _np(faces[0], np.int64).ravel(), _np(faces[1], np.int64).ravel()
    elif isinstance(faces, (list, tuple)):
        counts = np.array([len(f) for f in faces], np.int64)
        idx = np.concatenate([np.asarray(f, np.int64).ravel() for f in faces]) if len(faces) else np.zeros(0, np.int64)
    else:
        f = _np(faces, np.int64)
        if f.ndim != 2 or f.shape[1] < 3:
            raise USDPackagerError("faces must be [F,3|4], a ragged list, or (counts, indices)")
        counts, idx = np.full(f.shape[0], f.shape[1], np.int64), f.ravel()
    if counts.size == 0 or counts.min() < 3 or counts.sum() != idx.size or idx.min() < 0 or idx.max() >= nv:
        raise USDPackagerError("invalid face topology")
    return counts, idx


def vertex_normals(points: np.ndarray, counts: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals from triangle/quad/n-gon fans."""
    start, tris = np.concatenate([[0], np.cumsum(counts)[:-1]]), []
    for k in np.unique(counts):
        s = start[counts == k]
        tris += [np.stack([idx[s], idx[s + j], idx[s + j + 1]], 1) for j in range(1, int(k) - 1)]
    t = np.concatenate(tris)
    fn = np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]])
    n = np.stack([sum(np.bincount(t[:, c], weights=fn[:, a], minlength=len(points)) for c in range(3)) for a in range(3)], 1)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > _EPS, n / np.maximum(ln, _EPS), np.array([0.0, 1.0, 0.0]))


def _top4(si: np.ndarray, sw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    o = np.argsort(-sw, axis=1, kind="stable")[:, :TOP_K]
    si, sw = np.take_along_axis(si, o, 1), np.take_along_axis(sw, o, 1)
    pad = TOP_K - si.shape[1]
    return (np.pad(si, ((0, 0), (0, pad))), np.pad(sw, ((0, 0), (0, pad)))) if pad > 0 else (si, sw)


def _skin(pkg: "USDAssetPackage", rig: _Rig, nv: int) -> Tuple[np.ndarray, np.ndarray]:
    if pkg.skin_indices is None or pkg.skin_weights is None:
        raise USDPackagerError("skin_indices and skin_weights are required with a skeleton")
    si, sw = _np(pkg.skin_indices, np.int64).reshape(nv, -1), np.clip(_np(pkg.skin_weights, np.float64).reshape(nv, -1), 0.0, None)
    if si.shape != sw.shape or not np.all(np.isfinite(sw)):
        raise USDPackagerError("skin_indices/skin_weights must be matching finite [V,K]")
    si, sw = _top4(si, sw)
    si = rig.new_index[np.clip(si, 0, len(rig.new_index) - 1)]
    for k in range(1, TOP_K):
        for j in range(k):
            dup = (si[:, k] == si[:, j]) & (sw[:, k] > 0)
            sw[:, j] += np.where(dup, sw[:, k], 0.0)
            sw[:, k] = np.where(dup, 0.0, sw[:, k])
    si, sw = _top4(si, sw)
    tot = sw.sum(1, keepdims=True)
    empty = tot[:, 0] < 1e-12
    sw = np.where(empty[:, None], np.array([1.0, 0.0, 0.0, 0.0]), sw / np.maximum(tot, 1e-12))
    return np.where(sw > 0, si, 0), sw


def _build_mesh(geo: UsdPrim, pkg: "USDAssetPackage", pts: np.ndarray, flow: Optional[np.ndarray], counts: np.ndarray,
                idx: np.ndarray, rig: Optional[_Rig], skel_path: Optional[str]) -> UsdPrim:
    nv, mesh = len(pts), geo.child(_ident(pkg.name), "Mesh")
    n = vertex_normals(pts, counts, idx) if pkg.normals is None or flow is not None else _unit(_np(pkg.normals, np.float64).reshape(nv, 3))
    mesh.set("points", "point3f[]", pts)
    mesh.set("faceVertexCounts", "int[]", counts)
    mesh.set("faceVertexIndices", "int[]", idx)
    mesh.set("normals", "normal3f[]", n, interpolation="vertex")
    mesh.set("extent", "float3[]", np.stack([pts.min(0), pts.max(0)]))
    mesh.set("subdivisionScheme", "token", "none", uniform=True)
    mesh.set("orientation", "token", "rightHanded", uniform=True)
    if pkg.uvs is not None:
        uv = _np(pkg.uvs, np.float64).reshape(-1, 2)
        if len(uv) not in (nv, len(idx)):
            raise USDPackagerError("uvs must be per-vertex [V,2] or per-corner [sum(counts),2]")
        mesh.set("primvars:st", "texCoord2f[]", uv, interpolation="vertex" if len(uv) == nv else "faceVarying")
    if flow is not None:
        mesh.set("primvars:noosura:flow", "vector3f[]", flow, interpolation="vertex")
    if rig is not None:
        si, sw = _skin(pkg, rig, nv)
        mesh.api.append("SkelBindingAPI")
        mesh.set("primvars:skel:jointIndices", "int[]", si.ravel(), interpolation="vertex", elementSize=TOP_K)
        mesh.set("primvars:skel:jointWeights", "float[]", sw.ravel(), interpolation="vertex", elementSize=TOP_K)
        mesh.set("primvars:skel:geomBindTransform", "matrix4d", np.eye(4))
        mesh.rels["skel:skeleton"] = [skel_path]
    return mesh


def _build_blendshapes(mesh: UsdPrim, pkg: "USDAssetPackage", nv: int) -> List[str]:
    names: List[str] = []
    paths: List[str] = []
    for prefix, shapes in (("facs_", pkg.facs_shapes), ("bulge_", pkg.bulge_shapes)):
        for key, off in shapes.items():
            o = _np(off, np.float64).reshape(-1, 3)
            if o.shape[0] != nv or not np.all(np.isfinite(o)):
                raise USDPackagerError(f"blendshape {key} must be a finite [V,3] offset array")
            nz, name = np.flatnonzero(np.abs(o).max(axis=1) > 1e-9), _ident(prefix + str(key))
            name = name if name not in names else f"{name}_{len(names)}"
            b = mesh.child(name, "BlendShape")
            b.set("offsets", "vector3f[]", o[nz])
            b.set("pointIndices", "int[]", nz)
            names.append(name)
            paths.append(b.path)
    if names:
        if "SkelBindingAPI" not in mesh.api:
            mesh.api.append("SkelBindingAPI")
        mesh.set("skel:blendShapes", "token[]", names, uniform=True)
        mesh.rels["skel:blendShapeTargets"] = paths
    return names


# ----------------------------------------------------------------------------------------------
# Hill-muscle tendons
# ----------------------------------------------------------------------------------------------
def _nearest_bone(p: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    d = tails - heads
    t = np.clip(np.einsum("mjk,jk->mj", p[:, None] - heads[None], d) / np.maximum((d * d).sum(1), _EPS), 0.0, 1.0)
    return np.linalg.norm(p[:, None] - (heads[None] + t[..., None] * d[None]), axis=-1).argmin(1)


def hill_state(origin: np.ndarray, insertion: np.ndarray, params: np.ndarray) -> Dict[str, np.ndarray]:
    """Isometric Hill musculotendon state (Gaussian f_L, Thelen passive f_PE, pennation cos)."""
    fmax, lopt, lslack, pen, act, _ = params.T
    vec = insertion - origin
    lmt = np.linalg.norm(vec, axis=1)
    lt = np.minimum(lslack, 0.5 * lmt)
    cosp = np.cos(np.clip(pen, 0.0, 1.2))
    lf = (lmt - lt) / cosp
    ln = lf / np.maximum(lopt, _EPS)
    fl = np.exp(-(((ln - 1.0) / 0.45) ** 2))
    fpe = np.where(ln > 1.0, (np.exp(4.0 * (ln - 1.0) / 0.6) - 1.0) / (math.exp(4.0) - 1.0), 0.0)
    return {"dir": vec / np.maximum(lmt, _EPS)[:, None], "tendon": lt, "fiber": lf, "norm": ln,
            "force": fmax * cosp * (np.clip(act, 0.0, 1.0) * fl + fpe)}


def _build_muscles(geo: UsdPrim, pkg: "USDAssetPackage", rig: _Rig, skel_path: str) -> int:
    if pkg.muscle_origins is None or pkg.muscle_insertions is None or pkg.muscle_params is None:
        return 0
    o, i = (_np(x, np.float64).reshape(-1, 3) for x in (pkg.muscle_origins, pkg.muscle_insertions))
    prm = _np(pkg.muscle_params, np.float64).reshape(len(o), 6)
    st, oj, ij = hill_state(o, i, prm), _nearest_bone(o, rig.heads, rig.tails), _nearest_bone(i, rig.heads, rig.tails)
    bone = None if pkg.muscle_bone is None else rig.new_index[np.clip(_np(pkg.muscle_bone, np.int64).ravel(), 0, len(rig.new_index) - 1)]
    mus = geo.child("Muscles", "Scope")
    for k in range(len(o)):
        m, r = mus.child(f"muscle_{k:03d}", "BasisCurves"), max(float(prm[k, 5]), 1e-4)
        u, lt = st["dir"][k], st["tendon"][k]
        m.set("type", "token", "linear", uniform=True)
        m.set("curveVertexCounts", "int[]", [4])
        m.set("points", "point3f[]", np.stack([o[k], o[k] + u * lt, i[k] - u * lt, i[k]]))
        m.set("widths", "float[]", [r, 2 * r, 2 * r, r], interpolation="vertex")
        m.api.append("SkelBindingAPI")
        m.set("primvars:skel:jointIndices", "int[]", [oj[k], oj[k], ij[k], ij[k]], interpolation="vertex", elementSize=1)
        m.set("primvars:skel:jointWeights", "float[]", [1.0] * 4, interpolation="vertex", elementSize=1)
        m.set("primvars:skel:geomBindTransform", "matrix4d", np.eye(4))
        m.rels["skel:skeleton"] = [skel_path]
        for n, v in (("fMax", prm[k, 0]), ("optimalFiberLength", prm[k, 1]), ("tendonSlack", prm[k, 2]), ("pennation", prm[k, 3]),
                     ("activation", prm[k, 4]), ("tendonLength", lt), ("fiberLength", st["fiber"][k]),
                     ("normalizedFiberLength", st["norm"][k]), ("force", st["force"][k])):
            m.set(f"noosura:hill:{n}", "float", float(v))
        m.set("noosura:hill:originJoint", "string", rig.paths[int(oj[k])])
        m.set("noosura:hill:insertionJoint", "string", rig.paths[int(ij[k])])
        if bone is not None:
            m.set("noosura:hill:primaryBone", "string", rig.paths[int(bone[k])])
    return len(o)


# ----------------------------------------------------------------------------------------------
# 360 fps SkelAnimation
# ----------------------------------------------------------------------------------------------
def _animation_pose(pkg: "USDAssetPackage", rig: _Rig) -> Tuple[np.ndarray, np.ndarray]:
    pos = _np(pkg.animation_positions, np.float64)
    if pos.ndim != 3 or pos.shape[1] != len(rig.new_index) or pos.shape[2] != 3 or not np.all(np.isfinite(pos)):
        raise USDPackagerError("animation_positions must be finite [T,J,3]")
    p, par = pos[:, rig.sel], rig.parents
    nt, nj = p.shape[:2]
    wq = np.empty((nt, nj, 4))
    if pkg.animation_rotations is not None:
        lq = quat_norm(_np(pkg.animation_rotations, np.float64)[:, rig.sel])
        for j in range(nj):
            wq[:, j] = lq[:, j] if par[j] < 0 else quat_mul(wq[:, par[j]], lq[:, j])
    else:
        first, swing = -np.ones(nj, np.int64), np.empty((nt, nj, 4))
        for j in range(nj - 1, -1, -1):
            if par[j] >= 0:
                first[par[j]] = j
        for j in range(nj):
            c = first[j]
            if c >= 0:
                a = _unit(rig.heads[c] - rig.heads[j])
                swing[:, j] = quat_from_to(np.broadcast_to(a, (nt, 3)), _unit(p[:, c] - p[:, j]))
            else:
                swing[:, j] = swing[:, par[j]] if par[j] >= 0 else _ID4
            wq[:, j] = quat_mul(swing[:, j], rig.world_q[j])
        pp = np.maximum(par, 0)
        lq = np.where((par >= 0)[None, :, None], quat_mul(quat_conj(wq[:, pp]), wq), wq)
    lq = np.where(lq[..., :1] < 0, -lq, lq)
    pp = np.maximum(par, 0)
    trans = np.where((par >= 0)[None, :, None], quat_rotate(quat_conj(wq[:, pp]), p - p[:, pp]), p)
    return trans, lq


def _build_animation(geo: UsdPrim, pkg: "USDAssetPackage", rig: _Rig, shapes: List[str], frames: int) -> None:
    trans, lq = _animation_pose(pkg, rig)
    anim = geo.child("Animation", "SkelAnimation")
    anim.set("joints", "token[]", rig.paths, uniform=True)
    anim.set("translations", "float3[]", samples={float(t): trans[t] for t in range(frames)})
    anim.set("rotations", "quatf[]", samples={float(t): lq[t] for t in range(frames)})
    if shapes and pkg.blendshape_weights is not None:
        w = _np(pkg.blendshape_weights, np.float64).reshape(frames, -1)
        if w.shape[1] != len(shapes):
            raise USDPackagerError("blendshape_weights must be [T, num_blendshapes]")
        anim.set("blendShapes", "token[]", shapes, uniform=True)
        anim.set("blendShapeWeights", "float[]", samples={float(t): w[t] for t in range(frames)})


# ----------------------------------------------------------------------------------------------
# materials: UsdPreviewSurface + MaterialX OpenPBR over 4K spectral/PBR maps
# ----------------------------------------------------------------------------------------------
_MAP_SPEC = {  # key: (preview input, preview out, preview type, sRGB, mtlx input, mtlx node, mtlx type)
    "Albedo": ("diffuseColor", "rgb", "color3f", True, "base_color", "ND_image_color3", "color3f"),
    "Roughness": ("roughness", "r", "float", False, "specular_roughness", "ND_image_float", "float"),
    "Metallic": ("metallic", "r", "float", False, "base_metalness", "ND_image_float", "float"),
    "AO": ("occlusion", "r", "float", False, None, None, None),
    "Normal": ("normal", "rgb", "normal3f", False, "geometry_normal", "ND_image_vector3", "float3"),
}
_MAP_DEFAULT = {"diffuseColor": ("color3f", (0.8, 0.8, 0.8)), "roughness": ("float", 0.5), "metallic": ("float", 0.0)}


def _build_material(looks: UsdPrim, tex: Mapping[str, str], wavelengths: Any) -> str:
    mat = looks.child("Skin", "Material")
    rd = mat.child("stReader", "Shader")
    rd.set("info:id", "token", "UsdPrimvarReader_float2", uniform=True)
    rd.set("inputs:varname", "string", "st")
    rd.set("outputs:result", "float2")
    pv, mx, tc = mat.child("PreviewSurface", "Shader"), mat.child("OpenPBR", "Shader"), mat.child("mtlxTexcoord", "Shader")
    pv.set("info:id", "token", "UsdPreviewSurface", uniform=True)
    pv.set("inputs:useSpecularWorkflow", "int", 0)
    pv.set("outputs:surface", "token")
    mx.set("info:id", "token", "ND_open_pbr_surface_surfaceshader", uniform=True)
    mx.set("inputs:base_weight", "float", 1.0)
    mx.set("outputs:out", "token")
    tc.set("info:id", "token", "ND_texcoord_vector2", uniform=True)
    tc.set("outputs:out", "float2")
    for key, (pin, pout, pty, srgb, min_, mnode, mty) in _MAP_SPEC.items():
        if key not in tex:
            if pin in _MAP_DEFAULT:
                pv.set(f"inputs:{pin}", *_MAP_DEFAULT[pin])
            continue
        t = mat.child(f"tex{key}", "Shader")
        t.set("info:id", "token", "UsdUVTexture", uniform=True)
        t.set("inputs:file", "asset", tex[key])
        t.set("inputs:st", "float2", connect=f"{rd.path}.outputs:result")
        t.set("inputs:sourceColorSpace", "token", "sRGB" if srgb else "raw")
        t.set("inputs:wrapS", "token", "repeat")
        t.set("inputs:wrapT", "token", "repeat")
        if key == "Normal":
            t.set("inputs:scale", "float4", (2.0, 2.0, 2.0, 1.0))
            t.set("inputs:bias", "float4", (-1.0, -1.0, -1.0, 0.0))
        t.set(f"outputs:{pout}", "float3" if pout == "rgb" else "float")
        pv.set(f"inputs:{pin}", pty, connect=f"{t.path}.outputs:{pout}")
        if min_ is None:
            continue
        n = mat.child(f"mtlx{key}", "Shader")
        n.set("info:id", "token", mnode, uniform=True)
        n.set("inputs:file", "asset", tex[key])
        n.set("inputs:texcoord", "float2", connect=f"{tc.path}.outputs:out")
        n.set("outputs:out", mty)
        src = n
        if key == "Normal":
            src = mat.child("mtlxNormalMap", "Shader")
            src.set("info:id", "token", "ND_normalmap", uniform=True)
            src.set("inputs:in", "float3", connect=f"{n.path}.outputs:out")
            src.set("outputs:out", "float3")
        mx.set(f"inputs:{min_}", mty, connect=f"{src.path}.outputs:out")
    mat.set("outputs:surface", "token", connect=f"{pv.path}.outputs:surface")
    mat.set("outputs:mtlx:surface", "token", connect=f"{mx.path}.outputs:out")
    if "Spectral_LUT" in tex:
        mat.set("noosura:spectral:lut", "asset", tex["Spectral_LUT"])
    if wavelengths is not None:
        mat.set("noosura:spectral:wavelengths", "float[]", _np(wavelengths, np.float32).ravel())
    return mat.path


# ----------------------------------------------------------------------------------------------
# UsdPhysics colliders / joints and tet-mesh destruction attributes
# ----------------------------------------------------------------------------------------------
def _build_physics(root: UsdPrim, mesh: UsdPrim, pkg: "USDAssetPackage", rig: Optional[_Rig], cfg: "USDPackagerConfig") -> None:
    phys = root.child("Physics", "Scope")
    sc = phys.child("Scene", "PhysicsScene")
    up = np.array([0.0, 1.0, 0.0] if pkg.up_axis == "Y" else [0.0, 0.0, 1.0])
    sc.set("physics:gravityDirection", "float3", -up)
    sc.set("physics:gravityMagnitude", "float", cfg.gravity / pkg.unit_scale_m)
    mesh.api += ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    mesh.set("physics:collisionEnabled", "bool", False)
    mesh.set("physics:approximation", "token", "convexDecomposition", uniform=True)
    if rig is None:
        return
    bodies, joints = phys.child("Bones", "Scope"), phys.child("Joints", "Scope")
    d = rig.tails - rig.heads
    length, mid = np.linalg.norm(d, axis=1), 0.5 * (rig.heads + rig.tails)
    q = quat_from_to(np.tile([0.0, 1.0, 0.0], (len(length), 1)), d / np.maximum(length, _EPS)[:, None])
    paths: List[str] = []
    for j, name in enumerate(rig.names):
        c, r = bodies.child(name, "Capsule"), float(rig.radius[j])
        paths.append(c.path)
        c.api += ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMassAPI"]
        c.set("axis", "token", "Y", uniform=True)
        c.set("radius", "double", r)
        c.set("height", "double", max(float(length[j]) - 2.0 * r, 1e-4))
        c.set("xformOpOrder", "token[]", ["xformOp:translate", "xformOp:orient"], uniform=True)
        c.set("xformOp:translate", "double3", mid[j])
        c.set("xformOp:orient", "quatf", q[j])
        c.set("visibility", "token", "invisible")
        c.set("physics:rigidBodyEnabled", "bool", True)
        c.set("physics:kinematicEnabled", "bool", bool(rig.parents[j] < 0))
        c.set("physics:collisionEnabled", "bool", True)
        c.set("physics:mass", "float", float(rig.masses[j]))
    for j in np.flatnonzero(rig.parents >= 0):
        p = int(rig.parents[j])
        jt = joints.child(rig.names[j], "PhysicsSphericalJoint")
        jt.rels["physics:body0"], jt.rels["physics:body1"] = [paths[p]], [paths[j]]
        jt.set("physics:localPos0", "point3f", quat_rotate(quat_conj(q[p]), rig.heads[j] - mid[p]))
        jt.set("physics:localRot0", "quatf", _ID4)
        jt.set("physics:localPos1", "point3f", quat_rotate(quat_conj(q[j]), rig.heads[j] - mid[j]))
        jt.set("physics:localRot1", "quatf", quat_mul(quat_conj(q[j]), q[p]))
        jt.set("physics:axis", "token", "Y")
        jt.set("physics:coneAngle0Limit", "float", cfg.cone_degrees)
        jt.set("physics:coneAngle1Limit", "float", cfg.cone_degrees)
        jt.set("physics:jointEnabled", "bool", True)
        jt.set("physics:collisionEnabled", "bool", False)


_TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])  # outward for positively oriented tets


def _build_tets(root: UsdPrim, pkg: "USDAssetPackage") -> int:
    x, t = _np(pkg.tet_vertices, np.float64).reshape(-1, 3), _np(pkg.tets, np.int64).reshape(-1, 4).copy()
    if t.size == 0 or t.min() < 0 or t.max() >= len(x) or not np.all(np.isfinite(x)):
        raise USDPackagerError("tets must be non-empty [T,4] indices into finite tet_vertices")
    a, b, c, d = (x[t[:, k]] for k in range(4))
    sv = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0
    t[sv < 0] = t[sv < 0][:, [0, 2, 1, 3]]
    vol = np.abs(sv)
    if np.any(vol <= 0.0):
        raise USDPackagerError("degenerate (zero-volume) tetrahedra")
    ori = t[:, _TET_FACES]
    key = np.sort(ori, axis=2).reshape(-1, 3)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    same = inv[order][1:] == inv[order][:-1]
    f0, f1 = order[:-1][same], order[1:][same]
    nbr = -np.ones(len(t) * 4, np.int64)
    nbr[f0], nbr[f1] = f1 // 4, f0 // 4
    bnd = (cnt[inv] == 1).reshape(-1, 4)
    eps = pkg.fracture_stretch - 1.0
    if eps <= 0.0:
        raise USDPackagerError("fracture_stretch must exceed 1")
    psi = 0.5 * pkg.young_modulus * eps * eps
    dm = root.child("Destruction", "Scope").child("TetMesh", "TetMesh")
    dm.set("points", "point3f[]", x)
    dm.set("tetVertexIndices", "int4[]", t)
    dm.set("surfaceFaceVertexIndices", "int3[]", ori[bnd])
    pre = "noosura:destruction:"
    dm.set(pre + "tetVolume", "float[]", vol)
    dm.set(pre + "mass", "float[]", pkg.density * vol)
    dm.set(pre + "fractureEnergy", "float[]", psi * vol)
    dm.set(pre + "centroid", "point3f[]", (a + b + c + d) / 4.0)
    dm.set(pre + "neighbors", "int4[]", nbr.reshape(-1, 4))
    dm.set(pre + "onSurface", "int[]", bnd.any(1).astype(np.int64))
    dm.set(pre + "density", "float", float(pkg.density))
    dm.set(pre + "youngModulus", "float", float(pkg.young_modulus))
    dm.set(pre + "fractureStretch", "float", float(pkg.fracture_stretch))
    return len(t)


# ----------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------
@dataclass
class UsdCheck:
    name: str
    passed: bool
    message: str = ""


@dataclass
class USDValidationReport:
    path: str
    backend: str
    checks: List[UsdCheck]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def failures(self) -> List[UsdCheck]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> str:
        bad = "; ".join(f"{c.name}: {c.message}" for c in self.failures())
        return f"{self.backend}: {len(self.checks) - len(self.failures())}/{len(self.checks)} checks passed" + (f" | {bad}" if bad else "")


def validate_scene(scene: UsdScene, *, base_dir: Any = None, max_joints: int = MAX_JOINTS, atol: float = 1e-4) -> List[UsdCheck]:
    """Backend-neutral semantic validation of the scene model (topology, skinning, hierarchy, references, assets)."""
    out: List[UsdCheck] = []

    def chk(name: str, ok: Any, msg: Any = "") -> None:
        out.append(UsdCheck(name, bool(ok), "" if ok else str(msg)))

    idx = {p.path: p for p in scene.walk()}

    def val(p: UsdPrim, n: str) -> Any:
        a = p.attrs.get(n)
        return None if a is None else a.value

    bad = [f"{p.path}.{n}" for p in idx.values() for n, ts in p.rels.items() for t in ts if t not in idx]
    bad += [f"{p.path}.{n}" for p in idx.values() for n, a in p.attrs.items() if a.connect and a.connect.split(".")[0] not in idx]
    chk("references_resolve", not bad, bad[:5])
    missing: List[str] = []
    for p in idx.values():
        if base_dir is not None:
            missing += [str(a.value) for a in p.attrs.values() if a.type == "asset" and a.value and not (Path(base_dir) / str(a.value)).exists()]
        if p.type == "Mesh":
            pts, c, i = (np.asarray(val(p, n)) for n in ("points", "faceVertexCounts", "faceVertexIndices"))
            chk(f"mesh_topology:{p.name}", c.min() >= 3 and c.sum() == i.size and i.min() >= 0 and i.max() < len(pts), "indices out of range")
            chk(f"mesh_finite:{p.name}", np.all(np.isfinite(pts)), "non-finite points")
            ji = val(p, "primvars:skel:jointIndices")
            if ji is not None:
                sk = idx.get((p.rels.get("skel:skeleton") or [""])[0])
                nj, ji = (len(val(sk, "joints")) if sk else 0), np.asarray(ji)
                w = np.asarray(val(p, "primvars:skel:jointWeights"), np.float64)
                chk(f"skin_layout:{p.name}", ji.size == len(pts) * TOP_K == w.size and p.attrs["primvars:skel:jointIndices"].meta.get("elementSize") == TOP_K, "need elementSize=4 per vertex")
                chk(f"skin_range:{p.name}", ji.min() >= 0 and ji.max() < nj, "joint index out of range")
                chk(f"skin_weights:{p.name}", w.min() >= 0 and w.size % TOP_K == 0 and np.abs(w.reshape(-1, TOP_K).sum(1) - 1.0).max() <= atol, "weights must be >=0 and sum to 1")
        elif p.type == "Skeleton":
            jn = list(val(p, "joints"))
            pos, n = {j: k for k, j in enumerate(jn)}, len(jn)
            chk("skeleton_joint_limit", 0 < n <= max_joints, f"{n} joints")
            chk("skeleton_hierarchy", len(pos) == n and all("/" not in j or pos.get(j.rsplit("/", 1)[0], n) < k for k, j in enumerate(jn)), "joints must be unique and parent-first")
            chk("skeleton_transforms", len(val(p, "bindTransforms")) == n == len(val(p, "restTransforms")) and np.all(np.isfinite(val(p, "bindTransforms"))), "bind/rest transform mismatch")
        elif p.type == "SkelAnimation":
            q, t = (np.stack(list(p.attrs[k].samples.values())) for k in ("rotations", "translations"))
            chk("animation_unit_quaternions", np.abs(np.linalg.norm(q, axis=-1) - 1.0).max() <= 1e-3, "non-unit quaternion")
            chk("animation_shapes", q.shape[1] == len(val(p, "joints")) == t.shape[1] and np.isfinite(t).all(), "animation shape mismatch")
        elif p.type == "BlendShape":
            o, pi = np.asarray(val(p, "offsets")), np.asarray(val(p, "pointIndices"))
            nv = len(val(idx[p.path.rsplit("/", 1)[0]], "points"))
            chk(f"blendshape:{p.name}", len(o) == len(pi) and np.isfinite(o).all() and (pi.size == 0 or (pi.min() >= 0 and pi.max() < nv)), "invalid sparse offsets")
        elif p.type == "TetMesh":
            tv, vol = np.asarray(val(p, "tetVertexIndices")), np.asarray(val(p, "noosura:destruction:tetVolume"))
            chk("tetmesh_valid", tv.min() >= 0 and tv.max() < len(val(p, "points")) and (vol > 0).all(), "invalid tetrahedra")
    if base_dir is not None:
        chk("assets_exist", not missing, missing[:5])
    return out


def _validate_text(p: Path, max_joints: int) -> List[UsdCheck]:
    raw = p.read_bytes()
    if raw[:8] == b"PXR-USDC":
        return [UsdCheck("binary_crate", False, "crate files need pxr to validate")]
    text = raw.decode("utf-8", "replace")
    stack: List[str] = []
    paths, refs, pend, in_ts, balanced = set(), [], None, False, True
    for ln in text.splitlines():
        s = ln.strip()
        if in_ts:
            in_ts = s != "}"
            continue
        if s.endswith(".timeSamples = {"):
            in_ts = True
            continue
        m = re.match(r'def (\w+) "([^"]+)"', s)
        if m:
            pend = m.group(2)
        elif s == "{" and pend is not None:
            stack.append(pend)
            paths.add("/" + "/".join(stack))
            pend = None
        elif s == "}":
            balanced &= bool(stack)
            stack and stack.pop()
        refs += [r.split(".")[0] for r in re.findall(r"<(/[^>]+)>", s)]
    counts = [m.group(1).count('"') // 2 for m in re.finditer(r"token\[\] joints = \[(.*?)\]", text)]
    return [UsdCheck("usda_header", text.startswith("#usda 1.0")), UsdCheck("braces_balanced", balanced and not stack and not in_ts),
            UsdCheck("references_resolve", all(r in paths for r in refs), "dangling reference"),
            UsdCheck("joint_limit", all(0 < c <= max_joints for c in counts), f"joint arrays {counts}")]


def _validate_pxr(p: Path, max_joints: int) -> List[UsdCheck]:
    try:
        stage = Usd.Stage.Open(str(p))
        out = [UsdCheck("stage_opens", bool(stage)), UsdCheck("default_prim", bool(stage.GetDefaultPrim())),
               UsdCheck("up_axis", UsdGeom.GetStageUpAxis(stage) in ("Y", "Z")), UsdCheck("time_codes", stage.GetTimeCodesPerSecond() > 0)]
        roots = [x for x in stage.Traverse() if x.IsA(UsdSkel.Root)]
        cache = UsdSkel.Cache()
        for r in roots:
            cache.Populate(UsdSkel.Root(r), Usd.PrimDefaultPredicate)
            for prim in Usd.PrimRange(r):
                if prim.IsA(UsdSkel.Skeleton):
                    q = cache.GetSkelQuery(UsdSkel.Skeleton(prim))
                    n = len(q.GetJointOrder())
                    out.append(UsdCheck(f"skel_joints:{prim.GetName()}", 0 < n <= max_joints, f"{n} joints"))
                    out.append(UsdCheck(f"skel_parent_first:{prim.GetName()}", all(q.GetTopology().GetParent(k) < k for k in range(n)), "joint order"))
                elif prim.IsA(UsdGeom.Mesh) and UsdSkel.BindingAPI(prim).GetJointIndicesPrimvar():
                    b = UsdSkel.BindingAPI(prim)
                    ji, w = np.asarray(b.GetJointIndicesPrimvar().Get()), np.asarray(b.GetJointWeightsPrimvar().Get(), np.float64)
                    npts = len(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    out.append(UsdCheck(f"skin_element_size:{prim.GetName()}", b.GetJointIndicesPrimvar().GetElementSize() == TOP_K and ji.size == npts * TOP_K, "elementSize"))
                    out.append(UsdCheck(f"skin_normalised:{prim.GetName()}", np.abs(w.reshape(-1, TOP_K).sum(1) - 1.0).max() <= 1e-4, "weights"))
        out.append(UsdCheck("skel_root", bool(roots), "no SkelRoot"))
        errs = [m for m in (stage.GetPrimAtPath(str(x.GetPath())) for x in stage.Traverse()) if not m]
        out.append(UsdCheck("prims_valid", not errs))
        return out
    except Exception as exc:
        return [UsdCheck("pxr_validation", False, f"{type(exc).__name__}: {exc}")]


def validate_usd(path: Any, *, scene: Optional[UsdScene] = None, force_fallback: bool = False, max_joints: int = MAX_JOINTS) -> USDValidationReport:
    """Validate an exported file (pxr stage queries or USDA structure) plus, when given, the scene model."""
    p = Path(path)
    use_pxr = _PXR and not force_fallback
    checks = [UsdCheck("file_exists", p.is_file(), str(p))]
    if p.is_file():
        checks += (_validate_pxr if use_pxr else _validate_text)(p, max_joints)
    if scene is not None:
        checks += validate_scene(scene, base_dir=p.parent, max_joints=max_joints)
    return USDValidationReport(str(p), "pxr" if use_pxr else "text", checks)


# ----------------------------------------------------------------------------------------------
# public package / packager API
# ----------------------------------------------------------------------------------------------
@dataclass
class USDPackagerConfig:
    root_name: str = "Asset"
    max_joints: int = MAX_JOINTS
    gravity: float = 9.81
    cone_degrees: float = 60.0
    default_bone_radius: float = 0.02
    write_textures: bool = True
    max_texture_res: int = 0
    physics: bool = True
    force_fallback: bool = False


@dataclass
class USDAssetPackage:
    name: str
    vertices: Any
    faces: Any
    flow: Any = None
    flow_scale: float = 1.0
    normals: Any = None
    uvs: Any = None
    tet_vertices: Any = None
    tets: Any = None
    density: float = 1000.0
    young_modulus: float = 1.0e6
    fracture_stretch: float = 1.5
    joint_names: Any = None
    joint_parents: Any = None
    joint_mask: Any = None
    joint_rotations: Any = None
    bone_heads: Any = None
    bone_tails: Any = None
    bone_radius: Any = None
    joint_masses: Any = None
    skin_indices: Any = None
    skin_weights: Any = None
    muscle_origins: Any = None
    muscle_insertions: Any = None
    muscle_params: Any = None
    muscle_bone: Any = None
    facs_shapes: Mapping[str, Any] = field(default_factory=dict)
    bulge_shapes: Mapping[str, Any] = field(default_factory=dict)
    blendshape_weights: Any = None
    textures: Mapping[str, Any] = field(default_factory=dict)
    spectral_wavelengths: Any = None
    animation_positions: Any = None
    animation_rotations: Any = None
    fps: float = 360.0
    up_axis: str = "Y"
    unit_scale_m: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


_BUNDLE_FIELDS = ("name", "vertices", "faces", "uvs", "joint_names", "joint_parents", "joint_mask", "joint_rotations", "bone_heads",
                  "bone_tails", "joint_masses", "skin_indices", "skin_weights", "muscle_origins", "muscle_insertions", "muscle_params",
                  "muscle_bone", "animation_positions")


def package_from_bundle(bundle: Any, *, spectral: Any = None, **fields: Any) -> USDAssetPackage:
    """Build a USDAssetPackage from an AssetBundle (duck-typed) and an optional SpectralPBRResult."""
    d: Dict[str, Any] = {n: getattr(bundle, n, None) for n in _BUNDLE_FIELDS}
    tex = dict(getattr(bundle, "textures", None) or {})
    if spectral is not None:
        tex.update(dict(getattr(spectral, "maps", {}) or {}))
        d["spectral_wavelengths"] = getattr(spectral, "wavelengths", None)
    up = str(getattr(bundle, "up_axis", "Y") or "Y").strip("+").upper()[:1]
    d.update(name=d["name"] or "asset", textures=tex, fps=float(getattr(bundle, "fps", 360.0) or 360.0), up_axis=up if up in ("Y", "Z") else "Y",
             unit_scale_m=float(getattr(bundle, "unit_scale_m", 1.0) or 1.0), metadata=dict(getattr(bundle, "metadata", None) or {}))
    d.update(fields)
    return USDAssetPackage(**d)


@dataclass
class USDExportResult:
    path: str
    backend: str
    scene: UsdScene
    textures: Dict[str, str]
    validation: USDValidationReport
    stats: Dict[str, int]

    @property
    def ok(self) -> bool:
        return self.validation.passed


class USDPackager:
    """Builds and writes a rigged, skinned, textured, physics-ready OpenUSD asset."""

    def __init__(self, config: Optional[USDPackagerConfig] = None, **overrides: Any) -> None:
        self.config = replace(config or USDPackagerConfig(), **overrides)

    def build_scene(self, pkg: USDAssetPackage, textures: Optional[Mapping[str, str]] = None) -> UsdScene:
        cfg, tex = self.config, dict(textures or {})
        v = _np(pkg.vertices, np.float64).reshape(-1, 3)
        if v.shape[0] == 0 or not np.all(np.isfinite(v)):
            raise USDPackagerError("vertices must be a non-empty finite [V,3] array")
        counts, idx = _polygons(pkg.faces, len(v))
        flow = None if pkg.flow is None else _np(pkg.flow, np.float64).reshape(-1, 3)
        if flow is not None and flow.shape != v.shape:
            raise USDPackagerError("flow must match vertices [V,3]")
        pts = v if flow is None else v + float(pkg.flow_scale) * flow
        rig = _prepare_rig(pkg, cfg)
        frames = 0 if rig is None or pkg.animation_positions is None else int(_np(pkg.animation_positions).shape[0])
        fps = float(pkg.fps)
        root = UsdPrim("/" + _ident(cfg.root_name), "Xform", meta={"kind": "component"})
        scene = UsdScene(root, {"defaultPrim": root.name, "upAxis": pkg.up_axis, "metersPerUnit": float(pkg.unit_scale_m),
                                "timeCodesPerSecond": fps, "framesPerSecond": fps, "startTimeCode": 0.0, "endTimeCode": float(max(frames - 1, 0))})
        geo = root.child("Rig", "SkelRoot") if rig else root.child("Geometry", "Xform")
        skel_path = f"{geo.path}/Skeleton"
        if rig:
            scene.humanoid = _fill_skeleton(geo.child("Skeleton", "Skeleton"), rig, f"{geo.path}/Animation" if frames else None)
            scene.certificate = rig.cert
        mesh = _build_mesh(geo, pkg, pts, flow, counts, idx, rig, skel_path)
        shapes = _build_blendshapes(mesh, pkg, len(v))
        muscles = _build_muscles(geo, pkg, rig, skel_path) if rig else 0
        if frames:
            _build_animation(geo, pkg, rig, shapes, frames)
        mat = _build_material(root.child("Looks", "Scope"), tex, pkg.spectral_wavelengths)
        mesh.api.append("MaterialBindingAPI")
        mesh.rels["material:binding"] = [mat]
        if cfg.physics:
            _build_physics(root, mesh, pkg, rig, cfg)
        tets = _build_tets(root, pkg) if pkg.tets is not None and pkg.tet_vertices is not None else 0
        scene.stats = {"vertices": len(v), "faces": len(counts), "joints": len(rig.names) if rig else 0, "muscles": muscles,
                       "blendshapes": len(shapes), "frames": frames, "tets": tets, "textures": len(tex)}
        return scene

    def export(self, pkg: USDAssetPackage, path: Any) -> USDExportResult:
        cfg, out = self.config, Path(path)
        use_pxr = _PXR and not cfg.force_fallback
        if not use_pxr and out.suffix.lower() == ".usdc":
            out = out.with_suffix(".usda")
        out.parent.mkdir(parents=True, exist_ok=True)
        tex = _write_textures(pkg.textures, out.parent / f"{out.stem}_textures", cfg.max_texture_res) if cfg.write_textures and pkg.textures else {}
        scene = self.build_scene(pkg, tex)
        if use_pxr:
            _emit_pxr(scene, out)
        else:
            out.write_text(emit_usda(scene), encoding="utf-8")
        report = validate_usd(out, scene=scene, force_fallback=not use_pxr, max_joints=cfg.max_joints)
        return USDExportResult(str(out), report.backend, scene, tex, report, scene.stats)

    def validate(self, path: Any, scene: Optional[UsdScene] = None) -> USDValidationReport:
        return validate_usd(path, scene=scene, force_fallback=self.config.force_fallback, max_joints=self.config.max_joints)


def export_usd(package: USDAssetPackage, path: Any, **overrides: Any) -> USDExportResult:
    """Export a USDAssetPackage to .usd/.usdc/.usda (text fallback writes .usda when pxr is absent)."""
    return USDPackager(**overrides).export(package, path)


def is_pxr_available() -> bool:
    return _PXR


def usd_backends() -> Dict[str, Any]:
    return {"pxr": _PXR, "fallback": "usda-text", "tetmesh": bool(_PXR and hasattr(UsdGeom, "TetMesh")),
            "pxr_version": ".".join(map(str, Usd.GetVersion())) if _PXR else None}


__all__ = [
    "USDPackagerError", "USDPackagerConfig", "USDAssetPackage", "USDPackager", "USDExportResult", "USDValidationReport", "UsdCheck",
    "UsdScene", "UsdPrim", "UsdAttr", "SkeletonCertificate", "HumanoidMap", "export_usd", "package_from_bundle", "validate_usd",
    "validate_scene", "emit_usda", "write_png", "verify_skeleton_paths", "resolve_humanoid_bones", "hill_state", "vertex_normals",
    "quat_mul", "quat_conj", "quat_rotate", "quat_from_to", "trs_matrices", "is_pxr_available", "usd_backends",
    "UE5_MANNEQUIN_MAP", "UNITY_HUMANOID_BONES", "UNITY_REQUIRED_BONES", "MAX_JOINTS", "TOP_K",
]
