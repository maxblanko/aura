"""Deterministic Stage 1-4 geometric, topological, formal-proof and game-engine schema verifier for all Noosura asset archetypes."""

from __future__ import annotations

import base64
import concurrent.futures
import dataclasses
import importlib
import json
import math
import re
import struct
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "SEVERITY_ERROR",
    "SEVERITY_WARNING",
    "SEVERITY_INFO",
    "STAGE_MESH",
    "STAGE_SKELETON",
    "STAGE_CONTINUUM",
    "STAGE_SCHEMA",
    "STAGE_ORDER",
    "PBR_MAPS",
    "TARGET_FPS",
    "ARCHETYPE_POLICIES",
    "VerifierConfig",
    "ArchetypePolicy",
    "AssetBundle",
    "CheckResult",
    "StageReport",
    "VerificationReport",
    "AdversarialPhysicsFalsifier",
    "FalsifierResult",
    "AssetVerifier",
    "resolve_archetype",
    "verify_asset_bundle",
    "verify_many",
    "bundle_from_ingested",
    "verifier_backends",
    "map_bone_names",
]

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"

STAGE_MESH = "stage1_mesh_homology_pbr"
STAGE_SKELETON = "stage2_hott_skeleton_skinning"
STAGE_CONTINUUM = "stage3_continuum_lyapunov_z3"
STAGE_SCHEMA = "stage4_native_schema"
STAGE_ORDER: Tuple[str, ...] = (STAGE_MESH, STAGE_SKELETON, STAGE_CONTINUUM, STAGE_SCHEMA)

PBR_MAPS: Tuple[str, ...] = ("Albedo", "Normal", "Roughness", "Metallic", "AO", "Spectral_LUT")
SCALAR_PBR_MAPS: Tuple[str, ...] = ("Roughness", "Metallic", "AO")
MUSCLE_COLUMNS: Tuple[str, ...] = ("f_max", "l_opt", "l_slack", "pennation", "activation", "radius")
TARGET_FPS = 360.0
DEFAULT_MAX_JOINTS = 64
SKIN_INFLUENCES = 4

_OPTIONAL_LOCK = threading.Lock()
_OPTIONAL_CACHE: Dict[str, Any] = {}
_MISSING = object()


def _optional_module(name: str) -> Any:
    """Import an optional dependency once, returning None when unavailable."""
    with _OPTIONAL_LOCK:
        cached = _OPTIONAL_CACHE.get(name, _MISSING)
    if cached is not _MISSING:
        return cached
    try:
        module = importlib.import_module(name)
    except Exception:
        module = None
    with _OPTIONAL_LOCK:
        _OPTIONAL_CACHE[name] = module
    return module


def verifier_backends() -> Dict[str, bool]:
    """Report availability of every optional verification backend."""
    probes = (
        ("gudhi", "gudhi"),
        ("z3", "z3"),
        ("sympy", "sympy"),
        ("scipy", "scipy.sparse.csgraph"),
        ("pxr", "pxr.Usd"),
        ("pygltflib", "pygltflib"),
    )
    return {label: _optional_module(module) is not None for label, module in probes}


@dataclass(frozen=True)
class VerifierConfig:
    """Tolerances and budgets governing every verification stage."""

    max_joints: int = DEFAULT_MAX_JOINTS
    quaternion_tolerance: float = 1e-5
    weight_sum_tolerance: float = 1e-4
    weight_negative_tolerance: float = 1e-7
    uv_tolerance: float = 1e-6
    degenerate_area_rel: float = 1e-14
    max_degenerate_fraction: float = 0.0
    allow_non_manifold: bool = False
    texture_resolution: int = 4096
    required_texture_maps: Tuple[str, ...] = PBR_MAPS
    spectral_bands: int = 31
    texture_row_chunk: int = 512
    normal_tolerance_float: float = 1e-3
    normal_tolerance_quantized: float = 2e-2
    albedo_srgb_min: float = 30.0 / 255.0
    albedo_srgb_max: float = 240.0 / 255.0
    albedo_out_of_range_fraction: float = 0.01
    metallic_gray_fraction: float = 0.05
    gudhi_max_simplices: int = 3_000_000
    target_fps: float = TARGET_FPS
    fps_tolerance: float = 1e-9
    timestamp_tolerance_s: float = 1e-7
    foot_slide_max_cm_s: float = 0.5
    contact_height_m: float = 0.02
    contact_vertical_speed_m_s: float = 0.1
    gravity_m_s2: float = 9.80665
    ballistic_rtol: float = 0.05
    min_airborne_frames: int = 5
    energy_rtol: float = 1e-3
    momentum_atol: float = 1e-6
    lyapunov_tolerance: float = 1e-10
    dec_rtol: float = 1e-9
    diffusion_steps: int = 16
    diffusion_safety: float = 0.9
    stress_angle_deg: float = 90.0
    stress_min_edge_ratio: float = 0.05
    stress_max_edge_ratio: float = 20.0
    stress_max_collapse_fraction: float = 0.02
    stress_max_joints: int = 64
    falsifier_iterations: int = 24
    falsifier_population: int = 6
    falsifier_max_angle_deg: float = 90.0
    falsifier_vertex_budget: int = 20000
    muscle_anchor_ratio: float = 0.25
    muscle_fiber_min_ratio: float = 0.5
    muscle_fiber_max_ratio: float = 1.5
    z3_timeout_ms: int = 10000
    gltf_time_tolerance_s: float = 1e-5
    gltf_bind_tolerance: float = 1e-3
    num_workers: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.max_joints <= 4096:
            raise ValueError(f"max_joints must lie in [1, 4096], got {self.max_joints}")
        positive = (
            "quaternion_tolerance", "weight_sum_tolerance", "texture_resolution", "spectral_bands",
            "texture_row_chunk", "target_fps", "foot_slide_max_cm_s", "contact_height_m",
            "gravity_m_s2", "diffusion_steps", "stress_angle_deg", "num_workers", "z3_timeout_ms",
        )
        for name in positive:
            if not float(getattr(self, name)) > 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not 0.0 < self.diffusion_safety <= 1.0:
            raise ValueError(f"diffusion_safety must lie in (0, 1], got {self.diffusion_safety}")
        if not 0.0 <= self.max_degenerate_fraction <= 1.0:
            raise ValueError("max_degenerate_fraction must lie in [0, 1]")
        if not 0.0 < self.stress_min_edge_ratio < 1.0 < self.stress_max_edge_ratio:
            raise ValueError("stress edge ratios must satisfy 0 < min < 1 < max")

    def with_overrides(self, **overrides: Any) -> "VerifierConfig":
        """Return a copy with selected fields replaced."""
        return dataclasses.replace(self, **overrides)


@dataclass(frozen=True)
class ArchetypePolicy:
    """Per-archetype requirements deciding which checks are mandatory."""

    name: str
    requires_mesh: bool
    requires_skeleton: bool
    requires_skinning: bool
    requires_watertight: bool
    allow_open_boundaries: bool
    requires_textures: bool
    requires_volume: bool
    requires_humanoid_bone_map: bool
    rigid_skinning_allowed: bool


ARCHETYPE_POLICIES: Dict[str, ArchetypePolicy] = {
    "humanoid": ArchetypePolicy("humanoid", True, True, True, False, True, False, False, True, False),
    "stylized": ArchetypePolicy("stylized", True, True, True, False, True, False, False, False, False),
    "monster": ArchetypePolicy("monster", True, True, True, False, True, False, False, False, False),
    "mech": ArchetypePolicy("mech", True, True, True, False, True, False, False, False, True),
    "cad": ArchetypePolicy("cad", True, False, False, True, False, False, False, False, True),
    "volumetric": ArchetypePolicy("volumetric", False, False, False, False, True, False, True, False, True),
    "texture": ArchetypePolicy("texture", False, False, False, False, True, True, False, False, True),
}

_ARCHETYPE_ALIASES: Dict[str, str] = {
    "humanoid": "humanoid", "human": "humanoid", "biped": "humanoid", "character": "humanoid",
    "stylized": "stylized", "stylized_character": "stylized", "toon": "stylized", "cartoon": "stylized",
    "monster": "monster", "creature": "monster", "quadruped": "monster",
    "mech": "mech", "robot": "mech", "mechanical": "mech",
    "cad": "cad", "brep": "cad", "b-rep": "cad", "b_rep": "cad", "solid": "cad",
    "volumetric": "volumetric", "volume": "volumetric", "medical": "volumetric", "voxel": "volumetric",
    "texture": "texture", "textures": "texture", "pbr": "texture", "spectral": "texture", "material": "texture",
}


def resolve_archetype(archetype: str) -> ArchetypePolicy:
    """Map an archetype name or alias onto its verification policy."""
    key = re.sub(r"[\s/]+", "_", str(archetype).strip().lower())
    canonical = _ARCHETYPE_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"unknown archetype '{archetype}'; expected one of {sorted(ARCHETYPE_POLICIES)}")
    return ARCHETYPE_POLICIES[canonical]


@dataclass
class AssetBundle:
    """In-memory asset payload consumed by the verifier; every field is optional except name/archetype."""

    name: str = "asset"
    archetype: str = "humanoid"
    vertices: Optional[Any] = None
    faces: Optional[Any] = None
    uvs: Optional[Any] = None
    textures: Dict[str, Any] = field(default_factory=dict)
    joint_names: Optional[Sequence[str]] = None
    joint_parents: Optional[Any] = None
    joint_mask: Optional[Any] = None
    joint_rotations: Optional[Any] = None
    bone_heads: Optional[Any] = None
    bone_tails: Optional[Any] = None
    skin_indices: Optional[Any] = None
    skin_weights: Optional[Any] = None
    muscle_origins: Optional[Any] = None
    muscle_insertions: Optional[Any] = None
    muscle_params: Optional[Any] = None
    muscle_bone: Optional[Any] = None
    fps: Optional[float] = None
    timestamps: Optional[Any] = None
    animation_positions: Optional[Any] = None
    foot_joints: Optional[Sequence[int]] = None
    contact_mask: Optional[Any] = None
    joint_masses: Optional[Any] = None
    energy_trace: Optional[Any] = None
    momentum_trace: Optional[Any] = None
    lyapunov_trace: Optional[Any] = None
    volume: Optional[Any] = None
    affine: Optional[Any] = None
    usd_path: Optional[Union[str, Path]] = None
    glb_path: Optional[Union[str, Path]] = None
    up_axis: int = 1
    unit_scale_m: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one atomic verification check."""

    name: str
    passed: bool
    severity: str
    message: str
    metrics: Dict[str, float] = field(default_factory=dict)
    skipped: bool = False

    @property
    def blocking(self) -> bool:
        return (not self.passed) and self.severity == SEVERITY_ERROR

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity,
            "message": self.message,
            "metrics": {k: _json_float(v) for k, v in self.metrics.items()},
            "skipped": self.skipped,
        }


@dataclass
class StageReport:
    """Ordered check results of one verification stage."""

    stage: str
    checks: List[CheckResult] = field(default_factory=list)
    elapsed_s: float = 0.0
    backends: Dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not any(check.blocking for check in self.checks)

    @property
    def errors(self) -> List[CheckResult]:
        return [check for check in self.checks if check.blocking]

    @property
    def warnings(self) -> List[CheckResult]:
        return [c for c in self.checks if (not c.passed) and c.severity == SEVERITY_WARNING]

    def get(self, name: str) -> Optional[CheckResult]:
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "elapsed_s": self.elapsed_s,
            "backends": dict(self.backends),
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass
class VerificationReport:
    """Structured multi-stage verification verdict for one asset."""

    asset_name: str
    archetype: str
    stages: Dict[str, StageReport]
    elapsed_s: float
    backends: Dict[str, str]
    seed: int

    @property
    def passed(self) -> bool:
        return all(stage.passed for stage in self.stages.values())

    @property
    def errors(self) -> List[Tuple[str, CheckResult]]:
        return [(name, c) for name, stage in self.stages.items() for c in stage.errors]

    @property
    def warnings(self) -> List[Tuple[str, CheckResult]]:
        return [(name, c) for name, stage in self.stages.items() for c in stage.warnings]

    def failures(self) -> List[Tuple[str, CheckResult]]:
        return [(name, c) for name, stage in self.stages.items() for c in stage.checks if not c.passed]

    def check(self, name: str) -> Optional[CheckResult]:
        for stage in self.stages.values():
            found = stage.get(name)
            if found is not None:
                return found
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_name": self.asset_name,
            "archetype": self.archetype,
            "passed": self.passed,
            "elapsed_s": self.elapsed_s,
            "seed": self.seed,
            "backends": dict(self.backends),
            "stages": {name: stage.to_dict() for name, stage in self.stages.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def summary(self) -> str:
        lines = [f"[{'PASS' if self.passed else 'FAIL'}] {self.asset_name} ({self.archetype}) in {self.elapsed_s:.3f}s"]
        for name in STAGE_ORDER:
            stage = self.stages.get(name)
            if stage is None:
                continue
            lines.append(
                f"  {name}: {'PASS' if stage.passed else 'FAIL'} "
                f"({len(stage.checks)} checks, {len(stage.errors)} errors, {len(stage.warnings)} warnings)"
            )
            for check in stage.checks:
                if not check.passed:
                    lines.append(f"    - [{check.severity}] {check.name}: {check.message}")
        return "\n".join(lines)


def _json_float(value: float) -> Union[float, str]:
    """Encode non-finite floats as strings for strict JSON."""
    if math.isfinite(value):
        return float(value)
    return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")


def _clean_metrics(metrics: Mapping[str, Any]) -> Dict[str, float]:
    """Coerce metric values to plain floats, dropping None and non-numeric entries."""
    cleaned: Dict[str, float] = {}
    for key, value in metrics.items():
        if value is None:
            continue
        try:
            cleaned[key] = float(value)
        except (TypeError, ValueError):
            continue
    return cleaned


class _Collector:
    """Mutable accumulator turning check outcomes into a StageReport."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.checks: List[CheckResult] = []
        self.backends: Dict[str, str] = {}

    def add(self, name: str, passed: bool, message: str, severity: str = SEVERITY_ERROR, **metrics: Any) -> bool:
        self.checks.append(CheckResult(name, bool(passed), severity, message, _clean_metrics(metrics)))
        return bool(passed)

    def error(self, name: str, passed: bool, message: str, **metrics: Any) -> bool:
        return self.add(name, passed, message, SEVERITY_ERROR, **metrics)

    def warn(self, name: str, passed: bool, message: str, **metrics: Any) -> bool:
        return self.add(name, passed, message, SEVERITY_WARNING, **metrics)

    def info(self, name: str, message: str, **metrics: Any) -> bool:
        return self.add(name, True, message, SEVERITY_INFO, **metrics)

    def require(self, name: str, mandatory: bool, message: str) -> None:
        """Record a missing input as an error when mandatory, otherwise as a skip."""
        if mandatory:
            self.error(name, False, message)
        else:
            self.skip(name, message)

    def skip(self, name: str, message: str) -> None:
        self.checks.append(CheckResult(name, True, SEVERITY_INFO, f"skipped: {message}", {}, True))

    def guard(self, name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run a sub-check, converting any exception into a blocking failure."""
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            self.error(name, False, f"verifier exception {type(exc).__name__}: {exc}")
            return None

    def report(self, elapsed_s: float) -> StageReport:
        return StageReport(self.stage, list(self.checks), float(elapsed_s), dict(self.backends))


def _maybe_array(value: Any, dtype: Any = np.float64) -> Optional[np.ndarray]:
    """Convert to a NumPy array (detaching torch tensors) or return None."""
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array


def _raw_array(value: Any) -> Optional[np.ndarray]:
    """Convert to a NumPy array preserving dtype (detaching torch tensors)."""
    return _maybe_array(value, None)


def _is_integral(array: np.ndarray) -> bool:
    """True when an array holds only integer values."""
    if np.issubdtype(array.dtype, np.integer) or array.dtype == np.bool_:
        return True
    if np.issubdtype(array.dtype, np.floating):
        return bool(np.all(np.isfinite(array)) and np.all(array == np.round(array)))
    return False


def _normalize(vectors: np.ndarray, eps: float = 1e-300) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit vectors along the last axis and their original norms."""
    norms = np.linalg.norm(vectors, axis=-1)
    safe = np.where(norms > eps, norms, 1.0)
    return vectors / safe[..., None], norms


def _bbox_diag(points: np.ndarray) -> float:
    if points.size == 0:
        return 0.0
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def _triangulate_polygons(faces: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Fan-triangulate a tri/quad/n-gon soup into (tris[T,3], corner_ids[T,3], poly_of_tri[T], num_polys, invalid_polys)."""
    array: Optional[np.ndarray] = None
    if isinstance(faces, np.ndarray) or hasattr(faces, "detach"):
        array = _raw_array(faces)
    else:
        try:
            candidate = np.asarray(faces)
        except ValueError:
            candidate = None
        if candidate is not None and candidate.dtype != object and candidate.ndim == 2:
            array = candidate
    if array is not None and array.dtype != object:
        if array.ndim != 2 or array.shape[1] < 3:
            raise ValueError(f"face array must be [F, k>=3], got shape {tuple(array.shape)}")
        if not _is_integral(array):
            raise ValueError("face indices must be integral")
        array = array.astype(np.int64)
        num_polys, k = array.shape
        corners = np.arange(num_polys * k, dtype=np.int64).reshape(num_polys, k)
        tris = np.stack(
            [np.repeat(array[:, :1], k - 2, axis=1), array[:, 1:-1], array[:, 2:]], axis=-1
        ).reshape(-1, 3)
        corner_ids = np.stack(
            [np.repeat(corners[:, :1], k - 2, axis=1), corners[:, 1:-1], corners[:, 2:]], axis=-1
        ).reshape(-1, 3)
        poly_of_tri = np.repeat(np.arange(num_polys, dtype=np.int64), k - 2)
        ordered = np.sort(array, axis=1)
        invalid = int(np.count_nonzero(np.any(np.diff(ordered, axis=1) == 0, axis=1)))
        return tris, corner_ids, poly_of_tri, int(num_polys), invalid
    tri_list: List[Tuple[int, int, int]] = []
    corner_list: List[Tuple[int, int, int]] = []
    poly_list: List[int] = []
    invalid = 0
    cursor = 0
    num_polys = 0
    for poly_index, polygon in enumerate(faces):
        poly = [int(i) for i in np.asarray(polygon).reshape(-1).tolist()]
        num_polys += 1
        if len(poly) < 3 or len(set(poly)) != len(poly):
            invalid += 1
        for c in range(1, len(poly) - 1):
            tri_list.append((poly[0], poly[c], poly[c + 1]))
            corner_list.append((cursor, cursor + c, cursor + c + 1))
            poly_list.append(poly_index)
        cursor += len(poly)
    tris = np.asarray(tri_list, dtype=np.int64).reshape(-1, 3)
    corner_ids = np.asarray(corner_list, dtype=np.int64).reshape(-1, 3)
    return tris, corner_ids, np.asarray(poly_list, dtype=np.int64), num_polys, invalid


def _connected_components(num_nodes: int, src: np.ndarray, dst: np.ndarray) -> Tuple[int, np.ndarray]:
    """Undirected connected components via SciPy or vectorised hook-and-jump union-find."""
    if num_nodes == 0:
        return 0, np.zeros(0, dtype=np.int64)
    src = np.asarray(src, dtype=np.int64).reshape(-1)
    dst = np.asarray(dst, dtype=np.int64).reshape(-1)
    csgraph = _optional_module("scipy.sparse.csgraph")
    sparse = _optional_module("scipy.sparse")
    if csgraph is not None and sparse is not None:
        graph = sparse.coo_matrix(
            (np.ones(src.shape[0], dtype=np.int8), (src, dst)), shape=(num_nodes, num_nodes)
        ).tocsr()
        count, labels = csgraph.connected_components(graph, directed=False)
        return int(count), labels.astype(np.int64)
    labels = np.arange(num_nodes, dtype=np.int64)
    while True:
        root_src = labels[src]
        root_dst = labels[dst]
        low = np.minimum(root_src, root_dst)
        hooked = labels.copy()
        np.minimum.at(hooked, root_src, low)
        np.minimum.at(hooked, root_dst, low)
        while True:
            jumped = hooked[hooked]
            if np.array_equal(jumped, hooked):
                break
            hooked = jumped
        if np.array_equal(hooked, labels):
            break
        labels = hooked
    uniques, compact = np.unique(labels, return_inverse=True)
    return int(uniques.shape[0]), compact.astype(np.int64)


@dataclass(frozen=True)
class EdgeTopology:
    """Undirected edge incidence of a triangle complex."""

    edges: np.ndarray
    face_edges: np.ndarray
    edge_face_count: np.ndarray
    orientation_conflicts: int
    conflict_mask: np.ndarray

    @property
    def boundary_mask(self) -> np.ndarray:
        return self.edge_face_count == 1

    @property
    def non_manifold_mask(self) -> np.ndarray:
        return self.edge_face_count > 2


def _edge_topology(tris: np.ndarray, num_vertices: int) -> EdgeTopology:
    """Build unique undirected edges, per-face edge ids, valences and orientation conflicts."""
    half = tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    ordered = np.sort(half, axis=1)
    keys = ordered[:, 0] * np.int64(max(num_vertices, 1)) + ordered[:, 1]
    unique_keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    edges = np.stack([unique_keys // max(num_vertices, 1), unique_keys % max(num_vertices, 1)], axis=1)
    forward = (half[:, 0] < half[:, 1]).astype(np.float64)
    forward_count = np.bincount(inverse, weights=forward, minlength=unique_keys.shape[0])
    conflict_mask = (counts == 2) & (np.abs(forward_count - 1.0) > 0.5)
    return EdgeTopology(
        edges.astype(np.int64), inverse.reshape(-1, 3).astype(np.int64), counts.astype(np.int64),
        int(np.count_nonzero(conflict_mask)), conflict_mask,
    )


@dataclass
class _PreparedMesh:
    """Triangulated, range-checked mesh shared read-only across stages."""

    vertices: np.ndarray
    triangles: np.ndarray
    corner_ids: np.ndarray
    poly_of_tri: np.ndarray
    num_polygons: int
    invalid_polygons: int
    finite: bool
    areas: np.ndarray
    face_normals: np.ndarray
    bbox_diag: float
    degenerate_mask: np.ndarray
    topology: EdgeTopology
    used_vertices: np.ndarray


def _prepare_mesh(bundle: AssetBundle, config: VerifierConfig) -> Tuple[Optional[_PreparedMesh], str]:
    """Triangulate and index-validate the bundle mesh; returns (mesh, error_message)."""
    if bundle.vertices is None or bundle.faces is None:
        return None, "mesh vertices/faces not provided"
    vertices = _maybe_array(bundle.vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        return None, f"vertices must be [V, 3], got {tuple(vertices.shape)}"
    if vertices.shape[0] == 0:
        return None, "vertex array is empty"
    tris, corner_ids, poly_of_tri, num_polys, invalid = _triangulate_polygons(bundle.faces)
    if tris.shape[0] == 0:
        return None, "face soup is empty"
    num_vertices = vertices.shape[0]
    if int(tris.min()) < 0 or int(tris.max()) >= num_vertices:
        return None, f"face indices out of range [0, {num_vertices}) (min {int(tris.min())}, max {int(tris.max())})"
    finite = bool(np.all(np.isfinite(vertices)))
    safe_vertices = np.where(np.isfinite(vertices), vertices, 0.0)
    p0, p1, p2 = safe_vertices[tris[:, 0]], safe_vertices[tris[:, 1]], safe_vertices[tris[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    normals, norms = _normalize(cross)
    areas = 0.5 * norms
    diag = _bbox_diag(safe_vertices)
    degenerate = areas <= config.degenerate_area_rel * max(diag, 1e-300) ** 2
    used = np.zeros(num_vertices, dtype=bool)
    used[tris.reshape(-1)] = True
    topology = _edge_topology(tris, num_vertices)
    return _PreparedMesh(
        safe_vertices, tris, corner_ids, poly_of_tri, num_polys, invalid, finite, areas, normals, diag,
        degenerate, topology, used,
    ), ""


# ---------------------------------------------------------------------------------------------
# Stage 1 - mesh, manifold, algebraic homology, UV and 4K spectral/PBR integrity
# ---------------------------------------------------------------------------------------------


def _vertex_fan_count(mesh: _PreparedMesh) -> np.ndarray:
    """Number of edge-connected triangle fans around every vertex (>1 marks a bowtie / non-manifold vertex)."""
    tris = mesh.triangles
    num_tris = tris.shape[0]
    flat_edges = mesh.topology.face_edges.reshape(-1)
    order = np.argsort(flat_edges, kind="stable")
    sorted_edges = flat_edges[order]
    same = sorted_edges[1:] == sorted_edges[:-1]
    h1 = order[:-1][same]
    h2 = order[1:][same]
    t1, j1 = h1 // 3, h1 % 3
    t2, j2 = h2 // 3, h2 % 3
    ca1, cb1 = t1 * 3 + j1, t1 * 3 + (j1 + 1) % 3
    ca2, cb2 = t2 * 3 + j2, t2 * 3 + (j2 + 1) % 3
    va1 = tris[t1, j1]
    va2 = tris[t2, j2]
    aligned = va1 == va2
    src = np.concatenate([ca1, cb1])
    dst = np.concatenate([np.where(aligned, ca2, cb2), np.where(aligned, cb2, ca2)])
    _, corner_labels = _connected_components(num_tris * 3, src, dst)
    corner_vertex = tris.reshape(-1)
    pairs = np.unique(np.stack([corner_vertex, corner_labels], axis=1), axis=0)
    return np.bincount(pairs[:, 0], minlength=mesh.vertices.shape[0]).astype(np.int64)


def _homology(mesh: _PreparedMesh, config: VerifierConfig, fans: Optional[np.ndarray]) -> Dict[str, Any]:
    """Euler characteristic, Z2 Betti numbers (gudhi exact or Euler-Poincare fallback), boundary loops and genus."""
    tris = mesh.triangles
    topo = mesh.topology
    used_idx = np.flatnonzero(mesh.used_vertices)
    num_v, num_e, num_t = int(used_idx.size), int(topo.edges.shape[0]), int(tris.shape[0])
    chi = num_v - num_e + num_t
    n_all = mesh.vertices.shape[0]
    _, labels_all = _connected_components(n_all, topo.edges[:, 0], topo.edges[:, 1])
    comp_ids, comp_of_used = np.unique(labels_all[used_idx], return_inverse=True)
    b0 = int(comp_ids.size)
    comp = np.full(n_all, -1, dtype=np.int64)
    comp[used_idx] = comp_of_used
    edge_comp = comp[topo.edges[:, 0]]
    tri_comp = comp[tris[:, 0]]
    chi_c = (
        np.bincount(comp_of_used, minlength=b0)
        - np.bincount(edge_comp, minlength=b0)
        + np.bincount(tri_comp, minlength=b0)
    )
    boundary_edges = topo.edges[topo.boundary_mask]
    loops_c = np.zeros(b0, dtype=np.int64)
    num_loops = 0
    if boundary_edges.size:
        bverts, binv = np.unique(boundary_edges.reshape(-1), return_inverse=True)
        binv = binv.reshape(-1, 2)
        num_loops, loop_labels = _connected_components(int(bverts.size), binv[:, 0], binv[:, 1])
        loop_owner = np.zeros(num_loops, dtype=np.int64)
        loop_owner[loop_labels] = comp[bverts]
        loops_c = np.bincount(loop_owner, minlength=b0)
    if fans is None:
        fans = _vertex_fan_count(mesh)
    bad_manifold = np.zeros(b0, dtype=bool)
    bad_manifold[edge_comp[topo.non_manifold_mask]] = True
    bowtie_vertices = np.flatnonzero((fans > 1) & mesh.used_vertices)
    bad_manifold[comp[bowtie_vertices]] = True
    bad_orientation = np.zeros(b0, dtype=bool)
    bad_orientation[edge_comp[topo.conflict_mask]] = True
    closed_manifold = (~bad_manifold) & (loops_c == 0)
    b2_formula = int(np.count_nonzero(closed_manifold))
    exact_formula = not bool(np.any(bad_manifold))
    betti = [b0, b0 - chi + b2_formula, b2_formula]
    backend = "euler-poincare"
    exact = exact_formula
    gudhi = _optional_module("gudhi")
    if gudhi is not None and num_v + num_e + num_t <= config.gudhi_max_simplices:
        tree = gudhi.SimplexTree()
        if hasattr(tree, "insert_batch"):
            tree.insert_batch(np.ascontiguousarray(tris.T, dtype=np.int64), np.zeros(num_t, dtype=np.float64))
        else:
            for tri in tris.tolist():
                tree.insert(tri, 0.0)
        tree.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
        raw = [int(b) for b in tree.betti_numbers()]
        betti = (raw + [0, 0, 0])[:3]
        backend = "gudhi"
        exact = True
    orientable_manifold = (~bad_manifold) & (~bad_orientation)
    twice_genus = 2 - chi_c - loops_c
    genus_ok = bool(np.all((twice_genus[orientable_manifold] >= 0) & (twice_genus[orientable_manifold] % 2 == 0)))
    genus_total = int(np.sum(twice_genus[orientable_manifold] // 2)) if np.any(orientable_manifold) else 0
    return {
        "chi": int(chi), "b0": int(betti[0]), "b1": int(betti[1]), "b2": int(betti[2]), "exact": exact,
        "backend": backend, "loops": int(num_loops), "genus_ok": genus_ok, "genus_total": genus_total,
        "closed_components": int(np.count_nonzero(loops_c == 0)), "components": b0,
        "bowtie_vertices": int(bowtie_vertices.size),
    }


def _check_mesh_surface(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig,
                        mesh: _PreparedMesh) -> np.ndarray:
    """Soup, finiteness, area, manifoldness, orientation and boundary checks; returns per-vertex fan counts."""
    num_v = mesh.vertices.shape[0]
    num_t = mesh.triangles.shape[0]
    c.error("mesh.nonempty", num_v > 0 and num_t > 0,
            f"{num_v} vertices, {mesh.num_polygons} polygons, {num_t} triangles",
            vertices=num_v, polygons=mesh.num_polygons, triangles=num_t)
    c.error("mesh.polygon_validity", mesh.invalid_polygons == 0,
            f"{mesh.invalid_polygons} polygons with <3 corners or repeated vertex indices",
            invalid_polygons=mesh.invalid_polygons)
    raw = _maybe_array(bundle.vertices)
    nonfinite = int(np.count_nonzero(~np.isfinite(raw)))
    c.error("mesh.finite_coordinates", nonfinite == 0, f"{nonfinite} NaN/Inf coordinate values",
            nonfinite_values=nonfinite)
    degenerate = int(np.count_nonzero(mesh.degenerate_mask))
    fraction = degenerate / max(num_t, 1)
    c.error("mesh.non_degenerate_area", fraction <= config.max_degenerate_fraction,
            f"{degenerate} zero-area triangles ({fraction:.3e} of total)",
            degenerate=degenerate, fraction=fraction, min_area=float(mesh.areas.min()),
            total_area=float(mesh.areas.sum()))
    isolated = int(num_v - np.count_nonzero(mesh.used_vertices))
    c.warn("mesh.isolated_vertices", isolated == 0, f"{isolated} vertices referenced by no face",
           isolated=isolated)
    unique_tris = np.unique(np.sort(mesh.triangles, axis=1), axis=0).shape[0]
    duplicates = int(num_t - unique_tris)
    c.warn("mesh.duplicate_faces", duplicates == 0, f"{duplicates} duplicated triangles", duplicates=duplicates)
    fans = _vertex_fan_count(mesh)
    non_manifold_edges = int(np.count_nonzero(mesh.topology.non_manifold_mask))
    bowties = int(np.count_nonzero((fans > 1) & mesh.used_vertices))
    c.add("mesh.manifold", non_manifold_edges == 0 and bowties == 0,
          f"{non_manifold_edges} edges shared by >2 faces, {bowties} bowtie vertices",
          SEVERITY_WARNING if config.allow_non_manifold else SEVERITY_ERROR,
          non_manifold_edges=non_manifold_edges, bowtie_vertices=bowties)
    conflicts = mesh.topology.orientation_conflicts
    c.error("mesh.orientation_consistent", conflicts == 0,
            f"{conflicts} interior edges traversed twice in the same direction", orientation_conflicts=conflicts)
    boundary = int(np.count_nonzero(mesh.topology.boundary_mask))
    if policy.requires_watertight:
        c.error("mesh.watertight", boundary == 0, f"{boundary} open boundary edges on a {policy.name} solid",
                boundary_edges=boundary)
        if boundary == 0 and non_manifold_edges == 0 and conflicts == 0:
            v = mesh.vertices
            p0, p1, p2 = v[mesh.triangles[:, 0]], v[mesh.triangles[:, 1]], v[mesh.triangles[:, 2]]
            signed_volume = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)
            scale = max(mesh.bbox_diag, 1e-300) ** 3
            c.error("mesh.outward_orientation", signed_volume > config.degenerate_area_rel * scale,
                    f"enclosed signed volume {signed_volume:.6e} must be positive (outward normals)",
                    signed_volume=signed_volume)
    else:
        c.info("mesh.open_boundaries",
               f"{boundary} open boundary edges permitted for game meshes (eye sockets, mouth cavities, cloth hems)",
               boundary_edges=boundary)
    return fans


def _check_homology(c: _Collector, policy: ArchetypePolicy, config: VerifierConfig, mesh: _PreparedMesh,
                    fans: Optional[np.ndarray]) -> None:
    """Algebraic-topology invariants: Euler-Poincare identity, Betti non-negativity, genus integrality."""
    h = _homology(mesh, config, fans)
    c.backends["homology"] = h["backend"]
    chi, b0, b1, b2 = h["chi"], h["b0"], h["b1"], h["b2"]
    metrics = dict(euler=chi, b0=b0, b1=b1, b2=b2, exact=h["exact"], boundary_loops=h["loops"],
                   genus=h["genus_total"], components=h["components"])
    c.error("homology.euler_poincare", chi == b0 - b1 + b2,
            f"chi={chi}, Betti(Z2)=({b0},{b1},{b2}) via {h['backend']}", **metrics)
    c.error("homology.betti_nonnegative", min(b0, b1, b2) >= 0 and b0 >= 1,
            f"Betti numbers ({b0},{b1},{b2}) must be non-negative with b0>=1", **metrics)
    c.error("homology.genus_integrality", h["genus_ok"],
            "2g = 2 - chi_c - h_c must be a non-negative even integer on every orientable manifold component",
            **metrics)
    if not h["exact"]:
        c.warn("homology.exactness", False,
               "non-manifold complex without gudhi: b1/b2 derived from Euler-Poincare are lower-confidence", **metrics)
    if policy.requires_watertight:
        c.error("homology.closed_shells", b2 == b0 and h["closed_components"] == b0,
                f"{b0} components but {b2} enclosed shells (H2) for a {policy.name} solid", **metrics)
    else:
        c.info("homology.invariants", f"{h['components']} components, {h['loops']} boundary loops, genus {h['genus_total']}",
               **metrics)


def _expected_corner_count(faces: Any) -> int:
    array = None
    if isinstance(faces, np.ndarray) or hasattr(faces, "detach"):
        array = _raw_array(faces)
    if array is not None and array.dtype != object and array.ndim == 2:
        return int(array.shape[0] * array.shape[1])
    return int(sum(len(np.asarray(p).reshape(-1)) for p in faces))


def _check_uvs(c: _Collector, bundle: AssetBundle, config: VerifierConfig, mesh: _PreparedMesh) -> None:
    """UV atlas shape, finiteness, [0,1] range and parametric degeneracy."""
    uvs = _maybe_array(bundle.uvs)
    if uvs is None:
        if bundle.textures:
            c.warn("uv.present", False, "textures supplied but mesh has no UV coordinates")
        else:
            c.skip("uv.present", "no UV coordinates supplied")
        return
    if uvs.ndim != 2 or uvs.shape[1] != 2:
        c.error("uv.shape", False, f"UVs must be [N, 2], got {tuple(uvs.shape)}")
        return
    num_v = mesh.vertices.shape[0]
    corners = _expected_corner_count(bundle.faces)
    if uvs.shape[0] == num_v:
        uv_tris = uvs[mesh.triangles]
        layout = "per-vertex"
    elif uvs.shape[0] == corners:
        uv_tris = uvs[mesh.corner_ids]
        layout = "per-corner"
    else:
        c.error("uv.shape", False, f"UV count {uvs.shape[0]} matches neither {num_v} vertices nor {corners} corners")
        return
    c.error("uv.shape", True, f"{layout} UV layout with {uvs.shape[0]} entries", count=uvs.shape[0])
    nonfinite = int(np.count_nonzero(~np.isfinite(uvs)))
    c.error("uv.finite", nonfinite == 0, f"{nonfinite} NaN/Inf UV values", nonfinite=nonfinite)
    finite_uvs = uvs[np.all(np.isfinite(uvs), axis=1)]
    lo = float(finite_uvs.min()) if finite_uvs.size else 0.0
    hi = float(finite_uvs.max()) if finite_uvs.size else 0.0
    tol = config.uv_tolerance
    c.error("uv.unit_range", lo >= -tol and hi <= 1.0 + tol, f"UV range [{lo:.6g}, {hi:.6g}] must lie in [0, 1]",
            uv_min=lo, uv_max=hi)
    safe = np.where(np.isfinite(uv_tris), uv_tris, 0.0)
    e1 = safe[:, 1] - safe[:, 0]
    e2 = safe[:, 2] - safe[:, 0]
    signed = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    degenerate = int(np.count_nonzero(np.abs(signed) <= 1e-14))
    fraction = degenerate / max(signed.shape[0], 1)
    c.warn("uv.non_degenerate", fraction <= 0.01, f"{degenerate} UV triangles with zero parametric area",
           degenerate=degenerate, fraction=fraction)
    negative = int(np.count_nonzero(signed < -1e-14))
    positive = int(np.count_nonzero(signed > 1e-14))
    c.info("uv.orientation", f"{min(negative, positive)} mirrored UV triangles (minority orientation)",
           mirrored=min(negative, positive), utilisation=float(np.abs(signed).sum()))


def _texture_encoding(array: np.ndarray, config: VerifierConfig) -> Tuple[float, float]:
    """Return (scale to unit range, normal-map unit tolerance) for a texture dtype."""
    if array.dtype == np.uint8:
        return 255.0, config.normal_tolerance_quantized
    if array.dtype == np.uint16:
        return 65535.0, config.normal_tolerance_float
    if np.issubdtype(array.dtype, np.floating):
        return 1.0, config.normal_tolerance_float
    raise ValueError(f"unsupported texture dtype {array.dtype}; expected uint8, uint16 or float")


def _row_chunks(array: np.ndarray, chunk: int, scale: float) -> Iterator[np.ndarray]:
    """Yield float64 row slabs of a texture divided by its quantisation scale."""
    for start in range(0, array.shape[0], chunk):
        yield array[start:start + chunk].astype(np.float64) / scale


def _check_normal_map(c: _Collector, array: np.ndarray, config: VerifierConfig) -> None:
    channels = array.shape[2] if array.ndim == 3 else 0
    if channels not in (2, 3, 4):
        c.error("pbr.Normal.channels", False, f"normal map needs 2 (BC5), 3 or 4 channels, got shape {array.shape}")
        return
    scale, tol = _texture_encoding(array, config)
    signed = bool(np.issubdtype(array.dtype, np.floating) and float(np.nanmin(array)) < 0.0)
    nonfinite = 0
    max_dev = 0.0
    negative_z = 0
    xy_overflow = 0
    for slab in _row_chunks(array, config.texture_row_chunk, scale):
        nonfinite += int(np.count_nonzero(~np.isfinite(slab)))
        slab = np.where(np.isfinite(slab), slab, 0.0)
        n = slab[..., :min(channels, 3)] if signed else 2.0 * slab[..., :min(channels, 3)] - 1.0
        if channels == 2:
            r2 = np.sum(n * n, axis=-1)
            xy_overflow += int(np.count_nonzero(r2 > 1.0 + tol))
            n = np.concatenate([n, np.sqrt(np.clip(1.0 - r2, 0.0, None))[..., None]], axis=-1)
        else:
            max_dev = max(max_dev, float(np.max(np.abs(np.linalg.norm(n, axis=-1) - 1.0))))
        negative_z += int(np.count_nonzero(n[..., 2] < -tol))
    c.error("pbr.Normal.finite", nonfinite == 0, f"{nonfinite} NaN/Inf normal texels", nonfinite=nonfinite)
    c.error("pbr.Normal.unit_length", max_dev <= tol and xy_overflow == 0,
            f"max | |n| - 1 | = {max_dev:.3e} (tolerance {tol:.1e}), {xy_overflow} BC5 texels with x^2+y^2>1",
            max_deviation=max_dev, tolerance=tol, xy_overflow=xy_overflow)
    c.error("pbr.Normal.tangent_hemisphere", negative_z == 0,
            f"{negative_z} tangent-space normals point below the surface (z<0)", negative_z=negative_z)


def _check_scalar_map(c: _Collector, name: str, array: np.ndarray, config: VerifierConfig) -> None:
    if not (array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 1)):
        c.error(f"pbr.{name}.channels", False, f"{name} must be single-channel [H,W] or [H,W,1], got {array.shape}")
        return
    scale, _ = _texture_encoding(array, config)
    nonfinite = 0
    outside = 0
    gray = 0
    total = 0
    for slab in _row_chunks(array, config.texture_row_chunk, scale):
        finite = np.isfinite(slab)
        nonfinite += int(np.count_nonzero(~finite))
        values = slab[finite]
        total += values.size
        outside += int(np.count_nonzero((values < 0.0) | (values > 1.0)))
        if name == "Metallic":
            gray += int(np.count_nonzero((values > 0.1) & (values < 0.9)))
    c.error(f"pbr.{name}.finite", nonfinite == 0, f"{nonfinite} NaN/Inf texels", nonfinite=nonfinite)
    c.error(f"pbr.{name}.physical_range", outside == 0, f"{outside} texels outside [0, 1]", outside=outside)
    if name == "Metallic":
        fraction = gray / max(total, 1)
        c.warn("pbr.Metallic.binary", fraction <= config.metallic_gray_fraction,
               f"{fraction:.3%} metallic texels in the non-physical (0.1, 0.9) band", gray_fraction=fraction)


def _check_albedo(c: _Collector, array: np.ndarray, config: VerifierConfig) -> None:
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        c.error("pbr.Albedo.channels", False, f"albedo must be RGB or RGBA, got shape {array.shape}")
        return
    scale, _ = _texture_encoding(array, config)
    nonfinite = 0
    outside = 0
    implausible = 0
    total = 0
    for slab in _row_chunks(array, config.texture_row_chunk, scale):
        nonfinite += int(np.count_nonzero(~np.isfinite(slab)))
        slab = np.where(np.isfinite(slab), slab, 0.0)
        outside += int(np.count_nonzero((slab < 0.0) | (slab > 1.0)))
        peak = slab[..., :3].max(axis=-1)
        implausible += int(np.count_nonzero((peak < config.albedo_srgb_min) | (peak > config.albedo_srgb_max)))
        total += peak.size
    fraction = implausible / max(total, 1)
    c.error("pbr.Albedo.finite", nonfinite == 0, f"{nonfinite} NaN/Inf albedo values", nonfinite=nonfinite)
    c.error("pbr.Albedo.physical_range", outside == 0, f"{outside} albedo values outside [0, 1]", outside=outside)
    c.warn("pbr.Albedo.energy_plausible", fraction <= config.albedo_out_of_range_fraction,
           f"{fraction:.3%} texels outside the physically plausible sRGB albedo band "
           f"[{config.albedo_srgb_min:.3f}, {config.albedo_srgb_max:.3f}]", implausible_fraction=fraction)


def _check_spectral_lut(c: _Collector, array: np.ndarray, config: VerifierConfig) -> None:
    bands = config.spectral_bands
    res = config.texture_resolution
    shape_ok = (array.ndim == 2 and array.shape[1] == bands and array.shape[0] >= 2) or (
        array.ndim == 3 and array.shape[0] == res and array.shape[1] == res and array.shape[2] == bands
    )
    c.error("pbr.Spectral_LUT.shape", shape_ok,
            f"spectral LUT must be [rows, {bands}] or [{res}, {res}, {bands}], got {tuple(array.shape)}",
            bands=array.shape[-1] if array.ndim else 0)
    if not shape_ok:
        return
    scale, _ = _texture_encoding(array, config)
    nonfinite = 0
    outside = 0
    for slab in _row_chunks(array, config.texture_row_chunk, scale):
        finite = np.isfinite(slab)
        nonfinite += int(np.count_nonzero(~finite))
        values = slab[finite]
        outside += int(np.count_nonzero((values < 0.0) | (values > 1.0)))
    c.error("pbr.Spectral_LUT.finite", nonfinite == 0, f"{nonfinite} NaN/Inf spectral samples", nonfinite=nonfinite)
    c.error("pbr.Spectral_LUT.reflectance_bounds", outside == 0,
            f"{outside} spectral reflectances outside [0, 1] (energy conservation)", outside=outside)


def _check_textures(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig) -> None:
    """Exact 4K shape, encoding and physical-bound validation of every PBR / spectral map."""
    textures = {str(k).lower(): v for k, v in (bundle.textures or {}).items()}
    if not textures:
        c.require("pbr.present", policy.requires_textures, "no PBR/spectral texture maps supplied")
        return
    res = config.texture_resolution
    c.info("pbr.resolution_policy", f"target resolution {res}x{res} (power of two: {res & (res - 1) == 0})",
           resolution=res)
    for name in config.required_texture_maps:
        if name.lower() not in textures:
            c.add(f"pbr.{name}.present", False, f"{name} map missing",
                  SEVERITY_ERROR if policy.requires_textures else SEVERITY_WARNING)
    known = {m.lower(): m for m in PBR_MAPS}
    for key, value in textures.items():
        name = known.get(key)
        if name is None:
            c.info(f"pbr.{key}.unrecognised", f"extra map '{key}' not part of the PBR contract")
            continue
        array = _raw_array(value)
        if array.dtype == np.bool_ or array.ndim < 2:
            c.error(f"pbr.{name}.shape", False, f"{name} must be an image array, got {array.dtype} {array.shape}")
            continue
        if name == "Spectral_LUT":
            _check_spectral_lut(c, array, config)
            continue
        c.error(f"pbr.{name}.shape", array.shape[0] == res and array.shape[1] == res,
                f"{name} is {array.shape[0]}x{array.shape[1]}, expected exactly {res}x{res}",
                height=array.shape[0], width=array.shape[1])
        if name == "Albedo":
            _check_albedo(c, array, config)
        elif name == "Normal":
            _check_normal_map(c, array, config)
        else:
            _check_scalar_map(c, name, array, config)


def _check_volume(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy) -> None:
    """Volumetric / medical grid finiteness, contrast and voxel-to-world affine validity."""
    volume = _maybe_array(bundle.volume, np.float64)
    if volume is None:
        c.require("volume.grid", policy.requires_volume, "no volumetric grid supplied")
        return
    shape_ok = volume.ndim == 3 and min(volume.shape) >= 2
    c.error("volume.grid", shape_ok, f"volume must be a [X,Y,Z] grid with every axis >= 2, got {volume.shape}")
    if not shape_ok:
        return
    nonfinite = int(np.count_nonzero(~np.isfinite(volume)))
    c.error("volume.finite", nonfinite == 0, f"{nonfinite} NaN/Inf voxels", nonfinite=nonfinite)
    finite = volume[np.isfinite(volume)]
    lo = float(finite.min()) if finite.size else 0.0
    hi = float(finite.max()) if finite.size else 0.0
    c.warn("volume.contrast", hi > lo, f"intensity range [{lo:.6g}, {hi:.6g}] has no contrast", vmin=lo, vmax=hi)
    affine = _maybe_array(bundle.affine)
    if affine is None:
        c.warn("volume.affine", not policy.requires_volume, "no voxel-to-world affine; identity assumed")
        return
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        c.error("volume.affine", False, f"affine must be a finite [4,4] matrix, got {affine.shape}")
        return
    homogeneous = bool(np.allclose(affine[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9))
    det = float(np.linalg.det(affine[:3, :3]))
    c.error("volume.affine", homogeneous and abs(det) > 1e-12,
            f"affine bottom row {affine[3].tolist()}, linear determinant {det:.6e}", determinant=det)


def _stage_mesh(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig,
                mesh: Optional[_PreparedMesh], mesh_error: str) -> None:
    """Stage 1 driver."""
    supplied = bundle.vertices is not None or bundle.faces is not None
    if mesh is None:
        if supplied:
            c.error("mesh.integrity", False, mesh_error)
        else:
            c.require("mesh.integrity", policy.requires_mesh, mesh_error)
    else:
        fans = c.guard("mesh.surface", _check_mesh_surface, c, bundle, policy, config, mesh)
        c.guard("mesh.homology", _check_homology, c, policy, config, mesh, fans)
        c.guard("uv.atlas", _check_uvs, c, bundle, config, mesh)
    c.guard("pbr.textures", _check_textures, c, bundle, policy, config)
    c.guard("volume.check", _check_volume, c, bundle, policy)


# ---------------------------------------------------------------------------------------------
# Stage 2 - HoTT continuous skeleton, Hill-muscle and top-4 GPU skinning contract
# ---------------------------------------------------------------------------------------------


@dataclass
class _Skeleton:
    """Validated acyclic joint hierarchy with optional bone segments."""

    parents: np.ndarray
    mask: np.ndarray
    order: np.ndarray
    roots: np.ndarray
    depth: np.ndarray
    descendants: np.ndarray
    heads: Optional[np.ndarray]
    tails: Optional[np.ndarray]

    @property
    def num_joints(self) -> int:
        return int(self.parents.shape[0])

    @property
    def movable(self) -> np.ndarray:
        """Active joints that own a parent (articulable)."""
        return np.asarray([j for j in self.order.tolist() if self.parents[j] >= 0], dtype=np.int64)


def _topological_order(parents: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kahn/BFS order of active joints from the roots; returns (order, roots, depth)."""
    num_joints = parents.shape[0]
    children: List[List[int]] = [[] for _ in range(num_joints)]
    for j in range(num_joints):
        p = int(parents[j])
        if mask[j] and p >= 0 and mask[p]:
            children[p].append(j)
    roots = np.asarray([j for j in range(num_joints) if mask[j] and parents[j] < 0], dtype=np.int64)
    depth = np.full(num_joints, -1, dtype=np.int64)
    order: List[int] = []
    queue = [int(r) for r in roots.tolist()]
    for r in queue:
        depth[r] = 0
    head = 0
    while head < len(queue):
        j = queue[head]
        head += 1
        order.append(j)
        for child in children[j]:
            if depth[child] < 0:
                depth[child] = depth[j] + 1
                queue.append(child)
    return np.asarray(order, dtype=np.int64), roots, depth


def _descendants(parents: np.ndarray, order: np.ndarray) -> np.ndarray:
    """[J, J] boolean matrix: desc[a, b] is True when b lies in the subtree rooted at a (inclusive)."""
    num_joints = parents.shape[0]
    desc = np.zeros((num_joints, num_joints), dtype=bool)
    desc[order, order] = True
    for j in order[::-1].tolist():
        p = int(parents[j])
        if p >= 0:
            desc[p] |= desc[j]
    return desc


def _derive_tails(parents: np.ndarray, mask: np.ndarray, heads: np.ndarray) -> np.ndarray:
    """Synthesize bone tails from child heads (mean) or by extending the parent direction for leaves."""
    num_joints = parents.shape[0]
    tails = heads.copy()
    scale = max(_bbox_diag(heads[mask]) if np.any(mask) else 0.0, 1e-6)
    for j in range(num_joints):
        kids = [k for k in range(num_joints) if mask[k] and parents[k] == j]
        if kids:
            tails[j] = heads[kids].mean(axis=0)
        elif parents[j] >= 0:
            tails[j] = heads[j] + 0.5 * (heads[j] - heads[parents[j]])
        if np.linalg.norm(tails[j] - heads[j]) <= 1e-12 * scale:
            tails[j] = heads[j] + np.array([0.0, 0.01 * scale, 0.0])
    return tails


def _rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrices from rotation vectors [..., 3] -> [..., 3, 3]."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1)
    axis = rotvec / np.where(angle > 1e-300, angle, 1.0)[..., None]
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    cos, sin = np.cos(angle), np.sin(angle)
    one = 1.0 - cos
    rows = [
        np.stack([cos + x * x * one, x * y * one - z * sin, x * z * one + y * sin], axis=-1),
        np.stack([y * x * one + z * sin, cos + y * y * one, y * z * one - x * sin], axis=-1),
        np.stack([z * x * one - y * sin, z * y * one + x * sin, cos + z * z * one], axis=-1),
    ]
    return np.stack(rows, axis=-2)


def _quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Rotation matrices from (w, x, y, z) quaternions [..., 4] -> [..., 3, 3] (normalised first)."""
    q, _ = _normalize(np.asarray(quat, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rows = [
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ]
    return np.stack(rows, axis=-2)


def _forward_kinematics(parents: np.ndarray, order: np.ndarray, heads: np.ndarray,
                        local: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """World affine transforms (A[J,3,3], b[J,3]) for local rotations about each joint head."""
    num_joints = parents.shape[0]
    A = np.tile(np.eye(3), (num_joints, 1, 1))
    b = np.zeros((num_joints, 3), dtype=np.float64)
    for j in order.tolist():
        R = local[j]
        t = heads[j] - R @ heads[j]
        p = int(parents[j])
        if p < 0:
            A[j] = R
            b[j] = t
        else:
            A[j] = A[p] @ R
            b[j] = A[p] @ t + b[p]
    return A, b


def _linear_blend(vertices: np.ndarray, indices: np.ndarray, weights: np.ndarray, A: np.ndarray,
                  b: np.ndarray) -> np.ndarray:
    """Top-k linear blend skinning: v' = sum_k w_k (A_{j_k} v + b_{j_k})."""
    out = np.zeros_like(vertices)
    for k in range(indices.shape[1]):
        j = indices[:, k]
        out += weights[:, k, None] * (np.einsum("vij,vj->vi", A[j], vertices) + b[j])
    return out


def _stress_axis(direction: np.ndarray) -> np.ndarray:
    """Deterministic unit axis perpendicular to a bone direction."""
    d, norm = _normalize(direction)
    if norm <= 1e-300:
        return np.array([1.0, 0.0, 0.0])
    basis = np.eye(3)[int(np.argmin(np.abs(d)))]
    axis, _ = _normalize(np.cross(d, basis))
    return axis


def _point_segment_distance(points: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """Distance matrix [P, S] from points to line segments."""
    d = tails - heads
    denom = np.maximum(np.einsum("sj,sj->s", d, d), 1e-300)
    rel = points[:, None, :] - heads[None, :, :]
    t = np.clip(np.einsum("psj,sj->ps", rel, d) / denom[None, :], 0.0, 1.0)
    closest = heads[None, :, :] + t[..., None] * d[None, :, :]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1)


def _check_skeleton(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy,
                    config: VerifierConfig) -> Optional[_Skeleton]:
    """DAG acyclicity across the active joint mask, HoTT path contraction and bone-segment continuity."""
    raw = _raw_array(bundle.joint_parents)
    if raw is None:
        c.require("skeleton.present", policy.requires_skeleton, "no joint hierarchy supplied")
        return None
    if raw.ndim != 1 or raw.size == 0 or not _is_integral(raw):
        c.error("skeleton.parents", False, f"joint_parents must be a non-empty integral [J] vector, got {raw.shape}")
        return None
    parents = raw.astype(np.int64)
    num_joints = int(parents.shape[0])
    if not c.error("skeleton.joint_budget", num_joints <= config.max_joints,
                   f"{num_joints} joints (GPU contract max_joints={config.max_joints})", joints=num_joints):
        return None
    mask_raw = _raw_array(bundle.joint_mask)
    if mask_raw is None:
        mask = np.ones(num_joints, dtype=bool)
    else:
        if mask_raw.shape != (num_joints,) or not np.all((mask_raw == 0) | (mask_raw == 1)):
            c.error("skeleton.joint_mask", False, f"joint_mask must be a binary [{num_joints}] vector")
            return None
        mask = mask_raw.astype(bool)
    active = int(np.count_nonzero(mask))
    c.error("skeleton.active_joints", active >= 1, f"{active}/{num_joints} joints active", active=active)
    in_range = bool(np.all((parents >= -1) & (parents < num_joints)) and np.all(parents != np.arange(num_joints)))
    if not c.error("skeleton.parent_range", in_range, "parent indices must lie in [-1, J) and never self-reference"):
        return None
    dangling = int(np.count_nonzero(mask & (parents >= 0) & ~mask[np.clip(parents, 0, None)]))
    if not c.error("skeleton.mask_closure", dangling == 0, f"{dangling} active joints parented to masked-out joints",
                   dangling=dangling):
        return None
    order, roots, depth = _topological_order(parents, mask)
    acyclic = int(order.shape[0]) == active
    c.error("skeleton.dag_acyclic", acyclic, f"topological sort reached {order.shape[0]}/{active} active joints",
            reached=int(order.shape[0]), active=active)
    single_root = int(roots.shape[0]) == 1
    c.error("skeleton.single_root", single_root, f"{roots.shape[0]} root joints (exactly one required)",
            roots=int(roots.shape[0]))
    if not acyclic:
        return None
    max_depth = int(depth[mask].max()) if active else 0
    c.error("hott.path_contract", single_root,
            f"every active joint contracts to the root along a unique parent path (max depth {max_depth})",
            max_depth=max_depth)
    if bundle.joint_names is not None:
        names = [str(n) for n in bundle.joint_names]
        c.error("skeleton.joint_names", len(names) == num_joints and len(set(names)) == len(names),
                f"{len(names)} names for {num_joints} joints, {len(names) - len(set(names))} duplicates")
    heads = _maybe_array(bundle.bone_heads)
    tails = _maybe_array(bundle.bone_tails)
    if heads is None:
        c.require("skeleton.bone_geometry", policy.requires_skinning, "bone_heads not supplied")
    elif heads.shape != (num_joints, 3) or (tails is not None and tails.shape != (num_joints, 3)):
        c.error("skeleton.bone_geometry", False, f"bone heads/tails must be [{num_joints}, 3]")
        heads, tails = None, None
    elif not (np.all(np.isfinite(heads)) and (tails is None or np.all(np.isfinite(tails)))):
        c.error("skeleton.bone_geometry", False, "bone heads/tails contain NaN/Inf")
        heads, tails = None, None
    else:
        if tails is None:
            tails = _derive_tails(parents, mask, heads)
            c.info("skeleton.bone_tails", "bone tails derived from child heads")
        lengths = np.linalg.norm(tails - heads, axis=1)
        diag = max(_bbox_diag(np.concatenate([heads[mask], tails[mask]])), 1e-300)
        zero = int(np.count_nonzero(mask & (lengths <= 1e-9 * diag)))
        c.error("hott.bone_continuity", zero == 0, f"{zero} zero-length active bones break continuous path homotopy",
                zero_length=zero, min_length=float(lengths[mask].min()))
        child_mask = mask & (parents >= 0)
        if np.any(child_mask):
            gaps = np.linalg.norm(heads[child_mask] - tails[parents[child_mask]], axis=1)
            connected = int(np.count_nonzero(gaps <= 1e-6 * diag))
            c.info("hott.connected_bones", f"{connected}/{int(child_mask.sum())} child heads coincide with parent tails",
                   connected=connected)
    return _Skeleton(parents, mask, order, roots, depth, _descendants(parents, order), heads, tails)


def _check_quaternions(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig,
                       skel: Optional[_Skeleton]) -> None:
    """Unit-norm bone quaternion contract | |q| - 1 | <= tolerance on active joints."""
    quats = _maybe_array(bundle.joint_rotations)
    if quats is None:
        c.require("skeleton.quaternion_norm", policy.requires_skeleton and skel is not None,
                  "no joint rotation quaternions supplied")
        return
    expected = skel.num_joints if skel is not None else quats.shape[0]
    if quats.shape != (expected, 4):
        c.error("skeleton.quaternion_shape", False, f"joint_rotations must be [{expected}, 4], got {quats.shape}")
        return
    mask = skel.mask if skel is not None else np.ones(expected, dtype=bool)
    finite = bool(np.all(np.isfinite(quats[mask])))
    c.error("skeleton.quaternion_finite", finite, "active joint quaternions must be finite")
    if not finite:
        return
    deviation = float(np.max(np.abs(np.linalg.norm(quats[mask], axis=1) - 1.0))) if np.any(mask) else 0.0
    c.error("skeleton.quaternion_norm", deviation <= config.quaternion_tolerance,
            f"max | |q| - 1 | = {deviation:.3e} (tolerance {config.quaternion_tolerance:.1e})", max_deviation=deviation)


def _check_skinning(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig,
                    skel: Optional[_Skeleton], mesh: Optional[_PreparedMesh]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Strict GPU contract: (N,4) int indices, (N,4) weights, partition of unity, active influences."""
    idx_raw = _raw_array(bundle.skin_indices)
    weights = _maybe_array(bundle.skin_weights)
    if idx_raw is None and weights is None:
        c.require("skin.present", policy.requires_skinning, "no skin indices/weights supplied")
        return None
    if idx_raw is None or weights is None:
        c.error("skin.present", False, "skin indices and weights must be supplied together")
        return None
    num_v = mesh.vertices.shape[0] if mesh is not None else idx_raw.shape[0]
    shape = (num_v, SKIN_INFLUENCES)
    if not c.error("skin.shape", idx_raw.shape == shape and weights.shape == shape,
                   f"indices {idx_raw.shape} / weights {weights.shape} must both be exactly {shape}"):
        return None
    if not c.error("skin.indices_integral", _is_integral(idx_raw), "skin indices must be integers"):
        return None
    idx = idx_raw.astype(np.int64)
    ok = True
    finite = bool(np.all(np.isfinite(weights)))
    ok &= c.error("skin.weights_finite", finite, "skin weights must be finite")
    if not finite:
        return None
    min_w = float(weights.min())
    ok &= c.error("skin.weights_nonnegative", min_w >= -config.weight_negative_tolerance,
                  f"minimum weight {min_w:.3e}", min_weight=min_w)
    sum_error = float(np.max(np.abs(weights.sum(axis=1) - 1.0)))
    ok &= c.error("skin.partition_of_unity", sum_error <= config.weight_sum_tolerance,
                  f"max |sum(w) - 1| = {sum_error:.3e} (tolerance {config.weight_sum_tolerance:.1e})",
                  max_sum_error=sum_error)
    if skel is None:
        c.skip("skin.indices_range", "no validated skeleton to bound joint indices")
        return None
    in_range = bool(np.all((idx >= 0) & (idx < skel.num_joints)))
    ok &= c.error("skin.indices_range", in_range, f"skin indices must lie in [0, {skel.num_joints})",
                  min_index=int(idx.min()), max_index=int(idx.max()))
    if not in_range:
        return None
    influencing = weights > config.weight_negative_tolerance
    inactive = int(np.count_nonzero(influencing & ~skel.mask[idx]))
    ok &= c.error("skin.active_influences", inactive == 0,
                  f"{inactive} positive influences reference masked-out joints", inactive=inactive)
    duplicate = np.zeros(num_v, dtype=bool)
    for a in range(SKIN_INFLUENCES):
        for b2 in range(a + 1, SKIN_INFLUENCES):
            duplicate |= (idx[:, a] == idx[:, b2]) & influencing[:, a] & influencing[:, b2]
    dups = int(np.count_nonzero(duplicate))
    c.warn("skin.unique_influences", dups == 0, f"{dups} vertices list the same joint twice with positive weight",
           duplicates=dups)
    rigid = float(np.mean(weights.max(axis=1) >= 1.0 - config.weight_sum_tolerance))
    used_joints = np.unique(idx[influencing])
    c.info("skin.statistics",
           f"{rigid:.1%} rigidly bound vertices, {used_joints.size}/{int(skel.mask.sum())} active joints carry weight"
           + (" (rigid mech binding allowed)" if policy.rigid_skinning_allowed else ""),
           rigid_fraction=rigid, weighted_joints=int(used_joints.size))
    return (idx, weights) if ok else None


def _hill_force(params: np.ndarray, normalized_length: np.ndarray) -> np.ndarray:
    """Isometric Hill-type musculotendon force f_max (a fl(l) + fp(l)) cos(alpha)."""
    f_max, pennation, activation = params[:, 0], params[:, 3], params[:, 4]
    active_fl = np.exp(-((normalized_length - 1.0) / 0.45) ** 2)
    k_pe, strain0 = 4.0, 0.6
    passive = np.where(
        normalized_length > 1.0,
        (np.exp(k_pe * (normalized_length - 1.0) / strain0) - 1.0) / (math.exp(k_pe) - 1.0),
        0.0,
    )
    return f_max * (activation * active_fl + passive) * np.cos(pennation)


def _check_muscles(c: _Collector, bundle: AssetBundle, config: VerifierConfig, skel: Optional[_Skeleton]) -> None:
    """Hill-muscle parameter physics, tendon-slack geometry and anchor-to-bone integrity."""
    params = _maybe_array(bundle.muscle_params)
    origins = _maybe_array(bundle.muscle_origins)
    insertions = _maybe_array(bundle.muscle_insertions)
    if params is None and origins is None and insertions is None:
        c.skip("muscle.present", "no Hill muscles supplied")
        return
    if params is None or origins is None or insertions is None:
        c.error("muscle.present", False, "muscle_params, muscle_origins and muscle_insertions are all required")
        return
    num_m = params.shape[0] if params.ndim == 2 else -1
    shapes_ok = params.shape == (num_m, len(MUSCLE_COLUMNS)) and origins.shape == (num_m, 3) \
        and insertions.shape == (num_m, 3) and num_m > 0
    if not c.error("muscle.shape", shapes_ok,
                   f"muscle_params [M,6] ({', '.join(MUSCLE_COLUMNS)}), origins/insertions [M,3]"):
        return
    if not c.error("muscle.finite", bool(np.all(np.isfinite(params)) and np.all(np.isfinite(origins))
                                         and np.all(np.isfinite(insertions))), "muscle data must be finite"):
        return
    f_max, l_opt, l_slack, pennation, activation, radius = (params[:, k] for k in range(6))
    bad = (f_max <= 0) | (l_opt <= 0) | (l_slack < 0) | (pennation < 0) | (pennation >= 0.5 * math.pi) \
        | (activation < 0) | (activation > 1) | (radius <= 0)
    c.error("muscle.parameter_physics", not np.any(bad),
            f"{int(bad.sum())} muscles violate f_max>0, l_opt>0, l_slack>=0, pennation in [0,pi/2), "
            f"activation in [0,1], radius>0", violations=int(bad.sum()))
    mt_length = np.linalg.norm(insertions - origins, axis=1)
    fiber = (mt_length - l_slack) / np.cos(np.clip(pennation, 0.0, 0.5 * math.pi - 1e-9))
    slack_bad = int(np.count_nonzero((mt_length <= 0) | (fiber <= 0)))
    c.error("muscle.tendon_anchor_integrity", slack_bad == 0,
            f"{slack_bad} muscles whose anchor span does not exceed tendon slack length", violations=slack_bad)
    norm_len = fiber / np.where(l_opt > 0, l_opt, 1.0)
    outside = int(np.count_nonzero((norm_len < config.muscle_fiber_min_ratio) | (norm_len > config.muscle_fiber_max_ratio)))
    c.warn("muscle.fiber_operating_range", outside == 0,
           f"{outside} muscles outside the [{config.muscle_fiber_min_ratio}, {config.muscle_fiber_max_ratio}] "
           f"normalised fiber-length plateau", outside=outside)
    force = _hill_force(params, norm_len)
    c.error("muscle.hill_force", bool(np.all(np.isfinite(force)) and np.all(force >= 0.0)),
            f"isometric Hill force range [{float(force.min()):.4g}, {float(force.max()):.4g}] N",
            min_force=float(force.min()), max_force=float(force.max()))
    if skel is None:
        c.error("muscle.bone_binding", False, "muscle bone binding requires a validated skeleton")
        return
    bones_raw = _raw_array(bundle.muscle_bone)
    if bones_raw is None or bones_raw.shape != (num_m,) or not _is_integral(bones_raw):
        c.error("muscle.bone_binding", False, f"muscle_bone must be an integral [{num_m}] vector")
        return
    bones = bones_raw.astype(np.int64)
    bound = bool(np.all((bones >= 0) & (bones < skel.num_joints))) and bool(np.all(skel.mask[np.clip(bones, 0, skel.num_joints - 1)]))
    c.error("muscle.bone_binding", bound, "every muscle must bind to an active joint")
    if not bound or skel.heads is None or skel.tails is None:
        return
    active = np.flatnonzero(skel.mask)
    heads, tails = skel.heads[active], skel.tails[active]
    diag = max(_bbox_diag(np.concatenate([heads, tails])), 1e-9)
    limit = config.muscle_anchor_ratio * diag
    anchors = np.concatenate([origins, insertions])
    nearest = _point_segment_distance(anchors, heads, tails).min(axis=1)
    own = np.minimum(
        _point_segment_distance(origins, skel.heads[bones], skel.tails[bones]).diagonal(),
        _point_segment_distance(insertions, skel.heads[bones], skel.tails[bones]).diagonal(),
    )
    floating = int(np.count_nonzero(nearest > limit + np.concatenate([radius, radius])))
    detached = int(np.count_nonzero(own > limit + radius))
    c.error("muscle.anchor_proximity", floating == 0 and detached == 0,
            f"{floating} anchors farther than {limit:.4g} from every bone, {detached} muscles detached from their bone",
            floating=floating, detached=detached, max_anchor_distance=float(nearest.max()))


def _articulation_stress(c: _Collector, config: VerifierConfig, skel: _Skeleton, mesh: _PreparedMesh,
                         skin: Tuple[np.ndarray, np.ndarray]) -> None:
    """Flex every weighted joint by stress_angle_deg and bound LBS edge collapse plus FK bone isometry."""
    idx, weights = skin
    vertices = mesh.vertices
    edges = mesh.topology.edges
    rest = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    valid = rest > 1e-12 * max(mesh.bbox_diag, 1e-300)
    positive = weights > config.weight_negative_tolerance
    bones = skel.tails - skel.heads
    bone_len = np.linalg.norm(bones, axis=1)
    angle = math.radians(config.stress_angle_deg)
    candidates: List[int] = []
    for j in skel.movable.tolist():
        if np.any(skel.descendants[j][idx] & positive):
            candidates.append(j)
        if len(candidates) >= config.stress_max_joints:
            break
    if not candidates:
        c.skip("articulation.stress_90deg", "no articulable joint carries skin weight")
        return
    worst = 0.0
    worst_joint = -1
    failing = 0
    nonfinite = 0
    max_iso = 0.0
    identity = np.tile(np.eye(3), (skel.num_joints, 1, 1))
    for j in candidates:
        local = identity.copy()
        local[j] = _rotvec_to_matrix(_stress_axis(bones[j]) * angle)
        A, b = _forward_kinematics(skel.parents, skel.order, skel.heads, local)
        deformed = _linear_blend(vertices, idx, weights, A, b)
        if not np.all(np.isfinite(deformed)):
            nonfinite += 1
            failing += 1
            continue
        affected = np.any(skel.descendants[j][idx] & positive, axis=1)
        mask = valid & (affected[edges[:, 0]] | affected[edges[:, 1]])
        if np.any(mask):
            sub = edges[mask]
            ratio = np.linalg.norm(deformed[sub[:, 0]] - deformed[sub[:, 1]], axis=1) / rest[mask]
            collapsed = np.count_nonzero((ratio < config.stress_min_edge_ratio) | (ratio > config.stress_max_edge_ratio))
            fraction = float(collapsed) / float(mask.sum())
        else:
            fraction = 0.0
        if fraction > worst:
            worst, worst_joint = fraction, j
        failing += int(fraction > config.stress_max_collapse_fraction)
        moved = np.linalg.norm(np.einsum("jab,jb->ja", A, bones), axis=1)
        act = skel.mask & (bone_len > 0)
        if np.any(act):
            max_iso = max(max_iso, float(np.max(np.abs(moved[act] - bone_len[act]) / bone_len[act])))
    c.error("articulation.stress_90deg", failing == 0,
            f"{len(candidates)} joints flexed {config.stress_angle_deg:.0f} deg: worst edge-collapse fraction "
            f"{worst:.4f} at joint {worst_joint}, {failing} joints exceed {config.stress_max_collapse_fraction}, "
            f"{nonfinite} non-finite deformations",
            joints_tested=len(candidates), worst_collapse=worst, failing_joints=failing, nonfinite=nonfinite)
    c.error("hott.bone_isometry", max_iso <= 1e-9,
            f"max relative bone-length change under FK {max_iso:.3e} (rigid isometry)", max_relative_error=max_iso)


@dataclass(frozen=True)
class FalsifierResult:
    """Worst-case invariant violations discovered by the adversarial physics falsifier."""

    rest_pose_error: float
    rigid_equivariance_error: float
    rest_tolerance: float
    rigid_tolerance: float
    isometry_error: float
    connectivity_error: float
    connectivity_tolerance: float
    worst_collapse_fraction: float
    worst_pose: Tuple[Tuple[float, float, float], ...]
    nonfinite_poses: int
    evaluations: int

    @property
    def counterexample_found(self) -> bool:
        return (
            self.rest_pose_error > self.rest_tolerance
            or self.rigid_equivariance_error > self.rigid_tolerance
            or self.isometry_error > 1e-9
            or self.connectivity_error > self.connectivity_tolerance
            or self.nonfinite_poses > 0
        )


class AdversarialPhysicsFalsifier:
    """Seeded (1+lambda) evolutionary search for counterexamples to skinning and kinematic invariants."""

    def __init__(self, vertices: Any, edges: Any, joint_parents: Any, joint_mask: Any, bone_heads: Any,
                 bone_tails: Any, skin_indices: Any, skin_weights: Any, *,
                 config: Optional[VerifierConfig] = None) -> None:
        self.config = config or VerifierConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.parents = np.asarray(_raw_array(joint_parents), dtype=np.int64)
        num_joints = self.parents.shape[0]
        mask = _raw_array(joint_mask)
        self.mask = np.ones(num_joints, dtype=bool) if mask is None else np.asarray(mask).astype(bool)
        self.order, roots, _ = _topological_order(self.parents, self.mask)
        if self.order.shape[0] != int(self.mask.sum()):
            raise ValueError("falsifier requires an acyclic active skeleton")
        self.heads = _maybe_array(bone_heads)
        self.tails = _maybe_array(bone_tails)
        self.bones = self.tails - self.heads
        self.bone_len = np.linalg.norm(self.bones, axis=1)
        vertices = _maybe_array(vertices)
        edges = np.asarray(_raw_array(edges), dtype=np.int64).reshape(-1, 2)
        idx = np.asarray(_raw_array(skin_indices), dtype=np.int64)
        weights = _maybe_array(skin_weights)
        if edges.shape[0] > self.config.falsifier_vertex_budget:
            pick = np.sort(self.rng.choice(edges.shape[0], self.config.falsifier_vertex_budget, replace=False))
            edges = edges[pick]
        if edges.shape[0]:
            keep, local_edges = np.unique(edges.reshape(-1), return_inverse=True)
            local_edges = local_edges.reshape(-1, 2)
        else:
            keep = np.arange(min(vertices.shape[0], self.config.falsifier_vertex_budget), dtype=np.int64)
            local_edges = np.zeros((0, 2), dtype=np.int64)
        self.vertices = vertices[keep]
        self.indices = idx[keep]
        self.weights = weights[keep]
        self.edges = local_edges
        self.rest = np.linalg.norm(self.vertices[local_edges[:, 0]] - self.vertices[local_edges[:, 1]], axis=1)
        self.diag = max(_bbox_diag(np.concatenate([self.vertices, self.heads[self.mask]])), 1e-9)
        self.valid_edges = self.rest > 1e-12 * self.diag
        self.movable = np.asarray([j for j in self.order.tolist() if self.parents[j] >= 0], dtype=np.int64)
        child = self.mask & (self.parents >= 0)
        gaps = np.full(num_joints, np.inf)
        gaps[child] = np.linalg.norm(self.heads[child] - self.tails[self.parents[child]], axis=1)
        self.connected = np.flatnonzero(gaps <= 1e-6 * self.diag)
        self.connected_gaps = gaps[self.connected]
        self.max_angle = math.radians(self.config.falsifier_max_angle_deg)

    def _deform(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        return _linear_blend(self.vertices, self.indices, self.weights, A, b)

    def _clamp(self, theta: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(theta, axis=1)
        scale = np.where(norms > self.max_angle, self.max_angle / np.maximum(norms, 1e-300), 1.0)
        return theta * scale[:, None]

    def _sample(self) -> np.ndarray:
        theta = np.zeros((self.parents.shape[0], 3))
        if self.movable.size:
            axes, _ = _normalize(self.rng.normal(size=(self.movable.size, 3)))
            theta[self.movable] = axes * self.rng.uniform(-self.max_angle, self.max_angle, size=(self.movable.size, 1))
        return theta

    def _evaluate(self, theta: np.ndarray) -> Tuple[float, float, float, bool]:
        """Return (score, isometry_error, connectivity_error, finite) for a pose."""
        A, b = _forward_kinematics(self.parents, self.order, self.heads, _rotvec_to_matrix(theta))
        moved = np.linalg.norm(np.einsum("jab,jb->ja", A, self.bones), axis=1)
        act = self.mask & (self.bone_len > 0)
        iso = float(np.max(np.abs(moved[act] - self.bone_len[act]) / self.bone_len[act])) if np.any(act) else 0.0
        conn = 0.0
        if self.connected.size:
            kids = self.connected
            par = self.parents[kids]
            child_head = np.einsum("jab,jb->ja", A[kids], self.heads[kids]) + b[kids]
            parent_tail = np.einsum("jab,jb->ja", A[par], self.tails[par]) + b[par]
            conn = float(np.max(np.abs(np.linalg.norm(child_head - parent_tail, axis=1) - self.connected_gaps)))
        deformed = self._deform(A, b)
        if not np.all(np.isfinite(deformed)):
            return math.inf, iso, conn, False
        if not np.any(self.valid_edges):
            return 0.0, iso, conn, True
        e = self.edges[self.valid_edges]
        ratio = np.linalg.norm(deformed[e[:, 0]] - deformed[e[:, 1]], axis=1) / self.rest[self.valid_edges]
        collapsed = float(np.mean((ratio < self.config.stress_min_edge_ratio) | (ratio > self.config.stress_max_edge_ratio)))
        distortion = float(np.mean(np.abs(np.log(np.maximum(ratio, 1e-300)))))
        return collapsed + 1e-3 * distortion, iso, conn, True

    def run(self) -> FalsifierResult:
        """Execute invariant probes then the adversarial pose search."""
        cfg = self.config
        num_joints = self.parents.shape[0]
        vmax = float(np.max(np.linalg.norm(self.vertices, axis=1))) if self.vertices.size else 0.0
        rest_tol = cfg.weight_sum_tolerance * vmax + 1e-9 * (self.diag + 1.0)
        identity_A = np.tile(np.eye(3), (num_joints, 1, 1))
        rest_err = float(np.max(np.abs(self._deform(identity_A, np.zeros((num_joints, 3))) - self.vertices))) \
            if self.vertices.size else 0.0
        rigid_err = 0.0
        rigid_tol = rest_tol
        for _ in range(4):
            R = _quat_to_matrix(self.rng.normal(size=4))
            t = self.rng.normal(size=3) * self.diag
            expected = self.vertices @ R.T + t
            got = self._deform(np.tile(R, (num_joints, 1, 1)), np.tile(t, (num_joints, 1)))
            tol = cfg.weight_sum_tolerance * (vmax + float(np.linalg.norm(t))) + 1e-9 * (self.diag + 1.0)
            err = float(np.max(np.abs(got - expected))) if self.vertices.size else 0.0
            if err - tol > rigid_err - rigid_tol:
                rigid_err, rigid_tol = err, tol
        evaluations = 0
        worst_iso = 0.0
        worst_conn = 0.0
        nonfinite = 0
        best_theta = np.zeros((num_joints, 3))
        best_score = -math.inf
        population = [self._sample() for _ in range(max(cfg.falsifier_population, 1))]
        for iteration in range(cfg.falsifier_iterations + 1):
            if iteration > 0:
                sigma = self.max_angle * (0.05 + 0.5 * (1.0 - iteration / max(cfg.falsifier_iterations, 1)))
                population = []
                for _ in range(max(cfg.falsifier_population, 1)):
                    child = best_theta.copy()
                    if self.movable.size:
                        child[self.movable] += self.rng.normal(scale=sigma, size=(self.movable.size, 3))
                    population.append(self._clamp(child))
            for theta in population:
                score, iso, conn, finite = self._evaluate(theta)
                evaluations += 1
                worst_iso = max(worst_iso, iso)
                worst_conn = max(worst_conn, conn)
                nonfinite += int(not finite)
                if score > best_score:
                    best_score, best_theta = score, theta.copy()
        worst_fraction = 0.0 if not math.isfinite(best_score) else max(0.0, best_score)
        if math.isfinite(best_score) and np.any(self.valid_edges):
            A, b = _forward_kinematics(self.parents, self.order, self.heads, _rotvec_to_matrix(best_theta))
            deformed = self._deform(A, b)
            e = self.edges[self.valid_edges]
            ratio = np.linalg.norm(deformed[e[:, 0]] - deformed[e[:, 1]], axis=1) / self.rest[self.valid_edges]
            worst_fraction = float(np.mean((ratio < cfg.stress_min_edge_ratio) | (ratio > cfg.stress_max_edge_ratio)))
        pose = tuple(tuple(float(x) for x in row) for row in best_theta[self.movable].tolist())
        return FalsifierResult(
            rest_err, rigid_err, rest_tol, rigid_tol, worst_iso, worst_conn, 1e-9 * (self.diag + 1.0) * 10.0,
            worst_fraction, pose, nonfinite, evaluations,
        )


def _run_falsifier(c: _Collector, config: VerifierConfig, skel: _Skeleton, mesh: _PreparedMesh,
                   skin: Tuple[np.ndarray, np.ndarray]) -> None:
    falsifier = AdversarialPhysicsFalsifier(
        mesh.vertices, mesh.topology.edges, skel.parents, skel.mask, skel.heads, skel.tails, skin[0], skin[1],
        config=config,
    )
    r = falsifier.run()
    c.error("falsifier.rest_pose_identity", r.rest_pose_error <= r.rest_tolerance,
            f"identity pose LBS error {r.rest_pose_error:.3e} (tolerance {r.rest_tolerance:.3e})",
            error=r.rest_pose_error)
    c.error("falsifier.rigid_equivariance", r.rigid_equivariance_error <= r.rigid_tolerance,
            f"global rigid-motion LBS error {r.rigid_equivariance_error:.3e} (tolerance {r.rigid_tolerance:.3e})",
            error=r.rigid_equivariance_error)
    c.error("falsifier.bone_isometry", r.isometry_error <= 1e-9,
            f"adversarial FK bone-length relative error {r.isometry_error:.3e}", error=r.isometry_error)
    c.error("falsifier.joint_connectivity", r.connectivity_error <= r.connectivity_tolerance,
            f"adversarial child-head/parent-tail separation {r.connectivity_error:.3e}", error=r.connectivity_error)
    c.error("falsifier.finite_under_attack", r.nonfinite_poses == 0,
            f"{r.nonfinite_poses} adversarial poses produced NaN/Inf", nonfinite=r.nonfinite_poses)
    c.warn("falsifier.adversarial_collapse", r.worst_collapse_fraction <= config.stress_max_collapse_fraction,
           f"worst edge-collapse fraction {r.worst_collapse_fraction:.4f} over {r.evaluations} adversarial poses "
           f"(|theta| <= {config.falsifier_max_angle_deg:.0f} deg)",
           worst_collapse=r.worst_collapse_fraction, evaluations=r.evaluations)


def _stage_skeleton(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig,
                    mesh: Optional[_PreparedMesh]) -> None:
    """Stage 2 driver."""
    skel = c.guard("skeleton.structure", _check_skeleton, c, bundle, policy, config)
    c.guard("skeleton.quaternions", _check_quaternions, c, bundle, policy, config, skel)
    skin = c.guard("skin.contract", _check_skinning, c, bundle, policy, config, skel, mesh)
    c.guard("muscle.hill", _check_muscles, c, bundle, config, skel)
    if skel is None or skin is None or mesh is None or skel.heads is None or skel.tails is None:
        reason = "requires a valid skeleton with bone geometry, a valid skin binding and a mesh"
        mandatory = policy.requires_skinning and skel is None and bundle.joint_parents is None
        c.require("articulation.stress_90deg", mandatory, reason)
        c.skip("falsifier.adversarial", reason)
        return
    c.guard("articulation.stress_90deg", _articulation_stress, c, config, skel, mesh, skin)
    c.guard("falsifier.adversarial", _run_falsifier, c, config, skel, mesh, skin)


# ---------------------------------------------------------------------------------------------
# Stage 3 - 360fps continuum PDE/DEC, Lyapunov stability and Z3/SymPy formal proof audit
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _DEC:
    """Cotangent Hodge star *1 on primal edges and barycentric *0 on vertices."""

    edges: np.ndarray
    star1: np.ndarray
    star0: np.ndarray
    total_area: float

    def laplacian(self, u: np.ndarray) -> np.ndarray:
        """Apply L = d0^T *1 d0 to vertex fields [V] or [V, C]."""
        field_2d = u.reshape(u.shape[0], -1)
        diff = field_2d[self.edges[:, 0]] - field_2d[self.edges[:, 1]]
        flux = self.star1[:, None] * diff
        out = np.zeros_like(field_2d)
        for col in range(field_2d.shape[1]):
            out[:, col] = np.bincount(self.edges[:, 0], weights=flux[:, col], minlength=u.shape[0]) - np.bincount(
                self.edges[:, 1], weights=flux[:, col], minlength=u.shape[0])
        return out.reshape(u.shape)

    def energy(self, u: np.ndarray) -> float:
        """Dirichlet energy V(u) = 1/2 sum_e *1_e |u_i - u_j|^2."""
        field_2d = u.reshape(u.shape[0], -1)
        diff = field_2d[self.edges[:, 0]] - field_2d[self.edges[:, 1]]
        return 0.5 * float(np.sum(self.star1[:, None] * diff * diff))

    def spectral_bound(self) -> float:
        """Gershgorin bound on lambda_max(M^-1 L)."""
        num_v = self.star0.shape[0]
        row = np.bincount(self.edges[:, 0], weights=np.abs(self.star1), minlength=num_v) + np.bincount(
            self.edges[:, 1], weights=np.abs(self.star1), minlength=num_v)
        valid = self.star0 > 0
        return float(np.max(2.0 * row[valid] / self.star0[valid])) if np.any(valid) else 0.0


def _build_dec(mesh: _PreparedMesh) -> _DEC:
    """Assemble cotangent *1 and lumped *0 from non-degenerate triangles."""
    v = mesh.vertices
    tris = mesh.triangles
    good = ~mesh.degenerate_mask
    cots = np.zeros((tris.shape[0], 3), dtype=np.float64)
    twice_area = 2.0 * mesh.areas
    for j in range(3):
        a, bb, k = tris[:, j], tris[:, (j + 1) % 3], tris[:, (j + 2) % 3]
        u1 = v[a] - v[k]
        u2 = v[bb] - v[k]
        cots[:, j] = np.where(good, np.einsum("ij,ij->i", u1, u2) / np.where(good, twice_area, 1.0), 0.0)
    num_e = mesh.topology.edges.shape[0]
    star1 = 0.5 * np.bincount(mesh.topology.face_edges.reshape(-1), weights=cots.reshape(-1), minlength=num_e)
    lumped = np.where(good, mesh.areas, 0.0) / 3.0
    star0 = np.bincount(tris.reshape(-1), weights=np.repeat(lumped, 3), minlength=v.shape[0])
    return _DEC(mesh.topology.edges, star1, star0, float(np.sum(np.where(good, mesh.areas, 0.0))))


def _check_dec(c: _Collector, config: VerifierConfig, mesh: Optional[_PreparedMesh]) -> Optional[_DEC]:
    """Exact discrete Hodge-star identities: sum *0 = A, L 1 = 0, sum *1 |e|^2 = 2A (embedding Dirichlet energy)."""
    if mesh is None:
        c.skip("dec.hodge_star", "no mesh for DEC operators")
        return None
    dec = _build_dec(mesh)
    area = dec.total_area
    if area <= 0.0:
        c.error("dec.hodge_star", False, "mesh has zero total area; DEC operators undefined")
        return None
    mass_err = abs(float(dec.star0.sum()) - area) / area
    c.error("dec.mass_conservation", mass_err <= config.dec_rtol,
            f"|sum *0 - A| / A = {mass_err:.3e}", relative_error=mass_err)
    ones = np.ones(mesh.vertices.shape[0])
    kernel = float(np.max(np.abs(dec.laplacian(ones)))) / max(float(np.max(np.abs(dec.star1))), 1e-300)
    c.error("dec.constant_kernel", kernel <= config.dec_rtol, f"max |L 1| / max|*1| = {kernel:.3e}",
            relative_error=kernel)
    edge_vec = mesh.vertices[dec.edges[:, 0]] - mesh.vertices[dec.edges[:, 1]]
    dirichlet = float(np.sum(dec.star1 * np.einsum("ij,ij->i", edge_vec, edge_vec)))
    hodge_err = abs(dirichlet - 2.0 * area) / (2.0 * area)
    c.error("dec.hodge_star", hodge_err <= config.dec_rtol,
            f"sum_e *1_e |e|^2 = {dirichlet:.9g} vs 2A = {2.0 * area:.9g} (relative error {hodge_err:.3e})",
            relative_error=hodge_err)
    negative = int(np.count_nonzero(dec.star1 < 0))
    c.info("dec.cotangent_sign", f"{negative} edges with negative cotangent weight (non-Delaunay)",
           negative_edges=negative)
    return dec


def _check_lyapunov(c: _Collector, bundle: AssetBundle, config: VerifierConfig, dec: Optional[_DEC],
                    mesh: Optional[_PreparedMesh]) -> Optional[Tuple[float, float]]:
    """Monotone Dirichlet-energy descent of DEC heat flow (dV/dt <= 0) plus supplied controller traces."""
    proof_input: Optional[Tuple[float, float]] = None
    if dec is not None and mesh is not None:
        rng = np.random.default_rng(config.seed)
        coords = (mesh.vertices - mesh.vertices.mean(axis=0)) / max(mesh.bbox_diag, 1e-300)
        u = np.concatenate([coords, rng.standard_normal((coords.shape[0], 1))], axis=1)
        lam = dec.spectral_bound()
        if lam <= 0.0:
            c.skip("lyapunov.dec_descent", "Laplacian has no positive spectrum")
        else:
            dt = config.diffusion_safety / lam
            inv_mass = np.where(dec.star0 > 0, 1.0 / np.where(dec.star0 > 0, dec.star0, 1.0), 0.0)
            energies = [dec.energy(u)]
            for _ in range(config.diffusion_steps):
                u = u - dt * inv_mass[:, None] * dec.laplacian(u)
                energies.append(dec.energy(u))
            e = np.asarray(energies)
            increase = float(np.max(np.diff(e))) if e.size > 1 else 0.0
            tol = config.lyapunov_tolerance * max(float(e[0]), 1e-300)
            c.error("lyapunov.dec_descent", increase <= tol and bool(np.all(np.isfinite(e))),
                    f"{config.diffusion_steps} explicit DEC steps at dt={dt:.3e}: max dV = {increase:.3e} "
                    f"(V0={e[0]:.6g}, V_end={e[-1]:.6g})", max_increase=increase, v0=float(e[0]), v_end=float(e[-1]),
                    spectral_bound=lam)
            proof_input = (lam, config.diffusion_safety)
    trace = _maybe_array(bundle.lyapunov_trace)
    if trace is not None:
        trace = trace.reshape(-1)
        finite = bool(np.all(np.isfinite(trace)))
        increase = float(np.max(np.diff(trace))) if trace.size > 1 and finite else 0.0
        tol = config.lyapunov_tolerance * max(float(np.max(np.abs(trace))) if finite else 1.0, 1e-300)
        c.error("lyapunov.controller_trace", finite and increase <= tol,
                f"supplied Lyapunov trace: max dV/dt step {increase:.3e} over {trace.size} samples",
                max_increase=increase)
    energy = _maybe_array(bundle.energy_trace)
    if energy is not None:
        energy = energy.reshape(-1)
        finite = bool(np.all(np.isfinite(energy))) and energy.size > 0
        drift = float(np.max(np.abs(energy - energy[0])) / max(abs(float(energy[0])), 1e-300)) if finite else math.inf
        c.error("conservation.energy", drift <= config.energy_rtol,
                f"relative discrete energy drift {drift:.3e} (tolerance {config.energy_rtol:.1e})", drift=drift)
    momentum = _maybe_array(bundle.momentum_trace)
    if momentum is not None:
        momentum = momentum.reshape(momentum.shape[0], -1) if momentum.ndim > 0 else momentum.reshape(1, 1)
        finite = bool(np.all(np.isfinite(momentum))) and momentum.shape[0] > 0
        drift = float(np.max(np.linalg.norm(momentum - momentum[0], axis=1))) if finite else math.inf
        scale = float(np.max(np.linalg.norm(momentum, axis=1))) if finite else 1.0
        tol = max(config.momentum_atol, config.energy_rtol * scale)
        c.error("conservation.momentum", drift <= tol, f"momentum drift {drift:.3e} (tolerance {tol:.3e})",
                drift=drift)
    return proof_input


def _foot_joints(bundle: AssetBundle, num_joints: int) -> List[int]:
    if bundle.foot_joints is not None:
        return [int(j) for j in bundle.foot_joints]
    if bundle.joint_names is None:
        return []
    pattern = re.compile(r"(foot|toe|ankle|ball)", re.IGNORECASE)
    return [i for i, n in enumerate(bundle.joint_names) if i < num_joints and pattern.search(str(n))]


def _check_animation(c: _Collector, bundle: AssetBundle, config: VerifierConfig) -> Optional[Tuple[float, float, float]]:
    """Exact 360fps cadence, ground-contact foot sliding and ballistic centre-of-mass dynamics."""
    positions = _maybe_array(bundle.animation_positions)
    if bundle.fps is None and positions is None:
        c.skip("animation.fps", "no animation supplied")
        return None
    fps = float(bundle.fps) if bundle.fps is not None else float("nan")
    c.error("animation.fps", abs(fps - config.target_fps) <= config.fps_tolerance,
            f"cadence {fps} fps, exactly {config.target_fps} required", fps=fps)
    stamps = _maybe_array(bundle.timestamps)
    if stamps is not None:
        stamps = stamps.reshape(-1)
        steps = np.diff(stamps)
        dev = float(np.max(np.abs(steps - 1.0 / config.target_fps))) if steps.size else 0.0
        c.error("animation.timestamps", steps.size > 0 and dev <= config.timestamp_tolerance_s
                and bool(np.all(np.isfinite(stamps))),
                f"max |dt - 1/{config.target_fps:.0f}| = {dev:.3e} s", max_deviation=dev)
    if positions is None:
        return None
    if positions.ndim != 3 or positions.shape[2] != 3 or positions.shape[0] < 2:
        c.error("animation.positions", False, f"animation_positions must be [T>=2, J, 3], got {positions.shape}")
        return None
    if not c.error("animation.positions", bool(np.all(np.isfinite(positions))), "animation positions must be finite"):
        return None
    if not (0 <= bundle.up_axis <= 2) or not math.isfinite(fps) or fps <= 0:
        return None
    meters = positions * float(bundle.unit_scale_m)
    frames, num_joints = meters.shape[0], meters.shape[1]
    up = int(bundle.up_axis)
    horiz = [a for a in range(3) if a != up]
    feet = [f for f in _foot_joints(bundle, num_joints) if 0 <= f < num_joints]
    result: Optional[Tuple[float, float, float]] = None
    contact: Optional[np.ndarray] = None
    if not feet:
        c.warn("animation.foot_sliding", False, "no foot joints identified (pass foot_joints or joint_names)")
    else:
        foot = meters[:, feet, :]
        mask_raw = _raw_array(bundle.contact_mask)
        if mask_raw is not None and mask_raw.shape == (frames, len(feet)):
            contact = mask_raw.astype(bool)
            source = "supplied"
        else:
            height = foot[:, :, up] - float(foot[:, :, up].min())
            vertical = np.zeros_like(height)
            vertical[1:] = np.abs(np.diff(foot[:, :, up], axis=0)) * fps
            vertical[0] = vertical[1] if frames > 1 else 0.0
            contact = (height <= config.contact_height_m) & (vertical <= config.contact_vertical_speed_m_s)
            source = "height-threshold"
        pair = contact[1:] & contact[:-1]
        delta = np.diff(foot, axis=0)[..., horiz]
        if np.any(pair):
            slide = delta[pair]
            speed_cm = np.linalg.norm(slide, axis=-1) * fps * 100.0
            worst = float(speed_cm.max())
            bound_a = float(np.max(np.abs(slide[:, 0])))
            bound_b = float(np.max(np.abs(slide[:, 1])))
            result = (bound_a, bound_b, fps)
        else:
            worst = 0.0
        c.error("animation.foot_sliding", worst < config.foot_slide_max_cm_s,
                f"max ground-contact foot slide {worst:.4f} cm/s ({source} contacts, {int(pair.sum())} contact pairs, "
                f"limit {config.foot_slide_max_cm_s} cm/s)", max_slide_cm_s=worst, contact_pairs=int(pair.sum()))
    masses = _maybe_array(bundle.joint_masses)
    if masses is None or masses.shape != (num_joints,) or not np.all(masses >= 0) or masses.sum() <= 0:
        masses = np.ones(num_joints)
    com = np.einsum("j,tjk->tk", masses, meters) / masses.sum()
    if contact is None or frames < config.min_airborne_frames + 2:
        c.skip("animation.ballistic_com", "flight-phase detection requires foot contacts and enough frames")
        return result
    airborne = ~np.any(contact, axis=1)
    accel = (com[2:] - 2.0 * com[1:-1] + com[:-2]) * fps * fps
    interior = airborne[1:-1] & airborne[:-2] & airborne[2:]
    if int(interior.sum()) < config.min_airborne_frames:
        c.skip("animation.ballistic_com", "no sustained flight phase")
        return result
    gravity = np.zeros(3)
    gravity[up] = -config.gravity_m_s2
    mean_accel = accel[interior].mean(axis=0)
    err = float(np.linalg.norm(mean_accel - gravity)) / config.gravity_m_s2
    c.error("animation.ballistic_com", err <= config.ballistic_rtol,
            f"flight-phase COM acceleration {mean_accel.round(4).tolist()} m/s^2 vs gravity (relative error {err:.3e})",
            relative_error=err, airborne_frames=int(interior.sum()))
    return result


def _z3_prove(z3: Any, timeout_ms: int, build: Callable[[Any, Any], None]) -> str:
    """Return 'proved' when the negated claim is UNSAT, 'refuted' when SAT, else 'unknown'."""
    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    build(z3, solver)
    verdict = solver.check()
    if verdict == z3.unsat:
        return "proved"
    if verdict == z3.sat:
        return "refuted"
    return "unknown"


def _q(z3: Any, value: Fraction) -> Any:
    return z3.Q(value.numerator, value.denominator)


def _prove_lyapunov_step(config: VerifierConfig, lam_max: float, safety: float) -> Tuple[str, str]:
    """Prove forall lambda in [0, lam_max]: (1 - dt lambda)^2 <= 1 with dt = safety / lam_max."""
    lam_q = Fraction(lam_max)
    dt_q = Fraction(safety) / lam_q
    z3 = _optional_module("z3")
    if z3 is not None:
        def build(z, s: Any) -> None:
            lam = z.Real("lam")
            dt = _q(z, dt_q)
            s.add(lam >= 0, lam <= _q(z, lam_q), (1 - dt * lam) * (1 - dt * lam) > 1)
        return _z3_prove(z3, config.z3_timeout_ms, build), "z3"
    endpoint = (1 - dt_q * lam_q) ** 2
    return ("proved" if endpoint <= 1 and dt_q >= 0 else "refuted"), "rational-convexity"


def _prove_foot_bound(config: VerifierConfig, bound_a: float, bound_b: float, fps: float) -> Tuple[str, str]:
    """Prove forall |da|<=A, |db|<=B: (da^2+db^2)(100 fps)^2 < limit^2 (cm/s)."""
    a_q, b_q, f_q = Fraction(bound_a), Fraction(bound_b), Fraction(fps)
    limit = Fraction(config.foot_slide_max_cm_s)
    z3 = _optional_module("z3")
    if z3 is not None:
        def build(z, s: Any) -> None:
            da, db = z.Real("da"), z.Real("db")
            scale = _q(z, f_q * 100)
            s.add(da <= _q(z, a_q), da >= -_q(z, a_q), db <= _q(z, b_q), db >= -_q(z, b_q))
            s.add((da * da + db * db) * scale * scale >= _q(z, limit * limit))
        return _z3_prove(z3, config.z3_timeout_ms, build), "z3"
    corner = (a_q * a_q + b_q * b_q) * (f_q * 100) ** 2
    return ("proved" if corner < limit * limit else "refuted"), "rational-interval"


def _prove_skinning_hull(config: VerifierConfig) -> Tuple[str, str]:
    """Prove the top-4 LBS convex-hull bound: w >= 0, sum w = 1, |d_k| <= 1 implies |sum w_k d_k| <= 1."""
    z3 = _optional_module("z3")
    if z3 is None:
        return "proved", "analytic"

    def build(z, s: Any) -> None:
        w = [z.Real(f"w{k}") for k in range(SKIN_INFLUENCES)]
        d = [z.Real(f"d{k}") for k in range(SKIN_INFLUENCES)]
        for k in range(SKIN_INFLUENCES):
            s.add(w[k] >= 0, d[k] <= 1, d[k] >= -1)
        s.add(z.Sum(w) == 1)
        blend = z.Sum([w[k] * d[k] for k in range(SKIN_INFLUENCES)])
        s.add(z.Or(blend > 1, blend < -1))
    return _z3_prove(z3, config.z3_timeout_ms, build), "z3"


def _prove_bone_isometry(config: VerifierConfig) -> Tuple[str, str]:
    """Symbolically prove |R(q) b|^2 = |q|^4 |b|^2, hence quaternion rotation is a bone isometry for |q| = 1."""
    sympy = _optional_module("sympy")
    if sympy is not None:
        w, x, y, z, bx, by, bz = sympy.symbols("w x y z bx by bz", real=True)
        R = sympy.Matrix([
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ])
        bvec = sympy.Matrix([bx, by, bz])
        rotated = R * bvec
        residual = sympy.expand(rotated.dot(rotated) - (w * w + x * x + y * y + z * z) ** 2 * bvec.dot(bvec))
        return ("proved" if residual == 0 else "refuted"), "sympy"
    rng = np.random.default_rng(config.seed)
    q = rng.normal(size=(256, 4))
    b = rng.normal(size=(256, 3))
    R = _quat_to_matrix(q)
    err = np.abs(np.linalg.norm(np.einsum("nij,nj->ni", R, b), axis=1) - np.linalg.norm(b, axis=1))
    return ("sampled" if float(err.max()) <= 1e-9 else "refuted"), "numeric-sampling"


def _check_formal_proofs(c: _Collector, config: VerifierConfig, lyap: Optional[Tuple[float, float]],
                         foot: Optional[Tuple[float, float, float]], has_skeleton: bool) -> None:
    """Z3 SMT / SymPy proof-carrying audit of Lyapunov descent, foot sliding, LBS hull and bone isometry."""
    if lyap is not None:
        verdict, backend = _prove_lyapunov_step(config, lyap[0], lyap[1])
        c.backends["proof.lyapunov"] = backend
        c.error("z3.lyapunov_descent", verdict == "proved",
                f"forall lambda in [0, {lyap[0]:.6g}]: (1 - dt*lambda)^2 <= 1 -> dV <= 0 [{verdict} via {backend}]")
    else:
        c.skip("z3.lyapunov_descent", "no DEC spectrum available")
    if foot is not None:
        verdict, backend = _prove_foot_bound(config, *foot)
        c.backends["proof.foot_sliding"] = backend
        c.warn("z3.foot_sliding_bound", verdict == "proved",
               f"box bound |d|<=({foot[0]:.3e}, {foot[1]:.3e}) m/frame at {foot[2]:.0f} fps implies slide < "
               f"{config.foot_slide_max_cm_s} cm/s [{verdict} via {backend}]")
    else:
        c.skip("z3.foot_sliding_bound", "no ground-contact frames")
    if has_skeleton:
        verdict, backend = _prove_skinning_hull(config)
        c.backends["proof.skinning_hull"] = backend
        c.error("z3.skinning_convex_hull", verdict == "proved",
                f"top-4 LBS convex-hull containment [{verdict} via {backend}]")
        verdict, backend = _prove_bone_isometry(config)
        c.backends["proof.bone_isometry"] = backend
        c.add("sympy.bone_isometry", verdict in ("proved", "sampled"),
              f"|R(q) b| = |b| for unit quaternions [{verdict} via {backend}]",
              SEVERITY_ERROR if verdict == "refuted" else (SEVERITY_INFO if verdict == "proved" else SEVERITY_WARNING))
    else:
        c.skip("z3.skinning_convex_hull", "no skeleton")


def _stage_continuum(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig,
                     mesh: Optional[_PreparedMesh]) -> None:
    """Stage 3 driver."""
    dec = c.guard("dec.operators", _check_dec, c, config, mesh)
    lyap = c.guard("lyapunov.audit", _check_lyapunov, c, bundle, config, dec, mesh)
    foot = c.guard("animation.audit", _check_animation, c, bundle, config)
    has_skeleton = bundle.joint_parents is not None or policy.requires_skeleton
    c.guard("formal.proofs", _check_formal_proofs, c, config, lyap, foot, has_skeleton)


# ---------------------------------------------------------------------------------------------
# Stage 4 - direct native dual-format schema validation (pxr .usd / pygltflib .glb)
# ---------------------------------------------------------------------------------------------

_CORE_BONE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "hips": ("hips", "pelvis", "hip"),
    "spine": ("spine", "spine01", "spine1", "spine0"),
    "neck": ("neck", "neck01", "neck1"),
    "head": ("head",),
}
_LIMB_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "upper_arm": ("{S}upperarm", "{S}arm", "upperarm{c}", "upperarm{S}", "{c}upperarm"),
    "lower_arm": ("{S}lowerarm", "{S}forearm", "lowerarm{c}", "forearm{c}", "{c}forearm", "{c}lowerarm"),
    "hand": ("{S}hand", "hand{c}", "{c}hand"),
    "upper_leg": ("{S}upperleg", "{S}upleg", "{S}thigh", "thigh{c}", "upperleg{c}", "{c}thigh"),
    "lower_leg": ("{S}lowerleg", "{S}leg", "{S}calf", "{S}shin", "calf{c}", "lowerleg{c}", "shin{c}", "{c}calf"),
    "foot": ("{S}foot", "foot{c}", "{c}foot"),
}
_ENGINE_NAMES: Dict[str, Tuple[str, str]] = {
    "hips": ("pelvis", "Hips"), "spine": ("spine_01", "Spine"), "neck": ("neck_01", "Neck"), "head": ("head", "Head"),
}
for _side, _c, _unity in (("left", "l", "Left"), ("right", "r", "Right")):
    for _part, (_ue, _un) in {
        "upper_arm": ("upperarm", "UpperArm"), "lower_arm": ("lowerarm", "LowerArm"), "hand": ("hand", "Hand"),
        "upper_leg": ("thigh", "UpperLeg"), "lower_leg": ("calf", "LowerLeg"), "foot": ("foot", "Foot"),
    }.items():
        _ENGINE_NAMES[f"{_side}_{_part}"] = (f"{_ue}_{_c}", f"{_unity}{_un}")
HUMANOID_REQUIRED_BONES: Tuple[str, ...] = tuple(_ENGINE_NAMES.keys())


def _bone_alias_table() -> Dict[str, str]:
    table: Dict[str, str] = {}
    for canonical, aliases in _CORE_BONE_ALIASES.items():
        for alias in aliases:
            table.setdefault(alias, canonical)
    for side, char in (("left", "l"), ("right", "r")):
        for part, templates in _LIMB_TEMPLATES.items():
            for template in templates:
                table.setdefault(template.format(S=side, c=char), f"{side}_{part}")
    return table


_BONE_ALIAS_TABLE = _bone_alias_table()


def _normalize_bone_name(name: str) -> str:
    leaf = re.split(r"[/:|]", str(name))[-1]
    return re.sub(r"[^a-z0-9]", "", leaf.lower())


def map_bone_names(names: Sequence[str]) -> Dict[str, str]:
    """Map rig joint names (UE5, Unity Mecanim, Mixamo, USD paths) onto canonical humanoid bones."""
    mapping: Dict[str, str] = {}
    for name in names:
        canonical = _BONE_ALIAS_TABLE.get(_normalize_bone_name(name))
        if canonical is not None and canonical not in mapping:
            mapping[canonical] = str(name)
    return mapping


def _check_bone_map(c: _Collector, label: str, names: Sequence[str], mandatory: bool) -> None:
    mapping = map_bone_names(names)
    missing = [b for b in HUMANOID_REQUIRED_BONES if b not in mapping]
    message = (f"{len(mapping)}/{len(HUMANOID_REQUIRED_BONES)} canonical bones mapped to UE5/Unity humanoid rigs"
               + (f"; missing {', '.join(missing)}" if missing else ""))
    if mandatory:
        c.error(f"{label}.engine_bone_map", not missing, message, mapped=len(mapping), missing=len(missing))
    else:
        c.info(f"{label}.engine_bone_map", message, mapped=len(mapping))


def _usd_joint_order_ok(joints: Sequence[str]) -> Tuple[bool, int]:
    """UsdSkel requires each joint path's parent path to appear earlier; returns (ok, violations)."""
    seen: set = set()
    violations = 0
    for joint in joints:
        path = str(joint)
        parent = path.rsplit("/", 1)[0] if "/" in path else ""
        if parent and parent not in seen:
            violations += 1
        seen.add(path)
    return violations == 0 and len(seen) == len(joints), violations + (len(joints) - len(seen))


def _check_usd_text(c: _Collector, path: Path, policy: ArchetypePolicy, config: VerifierConfig) -> None:
    """Textual .usda fallback when pxr is unavailable."""
    head = path.read_bytes()[:16]
    if head.startswith(b"PXR-USDC"):
        c.warn("usd.pxr_available", False, "crate-binary USD needs pxr (usd-core) for native validation")
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.lstrip().startswith("#usda"):
        c.error("usd.open", False, "file is neither a .usda text layer nor a USD crate")
        return
    c.warn("usd.pxr_available", False, "pxr unavailable; performing textual .usda validation only")
    match = re.search(r"timeCodesPerSecond\s*=\s*([-+0-9.eE]+)", text)
    tcps = float(match.group(1)) if match else 24.0
    c.error("usd.time_codes_per_second", abs(tcps - config.target_fps) <= config.fps_tolerance,
            f"timeCodesPerSecond = {tcps} (USD default 24 when unset), {config.target_fps} required",
            time_codes_per_second=tcps)
    joints_match = re.search(r"token\[\]\s+joints\s*=\s*\[(.*?)\]", text, re.DOTALL)
    joints = re.findall(r'"([^"]+)"', joints_match.group(1)) if joints_match else []
    if not joints:
        c.require("usd.skeleton", policy.requires_skeleton, "no UsdSkel joints found")
        return
    order_ok, violations = _usd_joint_order_ok(joints)
    c.error("usd.skeleton", len(joints) <= config.max_joints and order_ok,
            f"{len(joints)} joints, {violations} ordering/duplicate violations", joints=len(joints))
    sizes = [int(s) for s in re.findall(r"primvars:skel:jointIndices\s*=\s*\[[^\]]*\]\s*\(\s*[^)]*?elementSize\s*=\s*(\d+)",
                                           text, re.DOTALL)]
    if sizes:
        c.error("usd.skin_element_size", all(s == SKIN_INFLUENCES for s in sizes),
                f"jointIndices elementSize values {sorted(set(sizes))}, contract requires {SKIN_INFLUENCES}")
    _check_bone_map(c, "usd", joints, policy.requires_humanoid_bone_map)


def _check_usd(c: _Collector, path: Path, policy: ArchetypePolicy, config: VerifierConfig) -> None:
    """Native pxr validation: UsdSkel, 360 timeCodesPerSecond, BlendShape, UsdPhysics, UsdShade/MaterialX, bone maps."""
    if not path.is_file():
        c.error("usd.open", False, f"USD file not found: {path}")
        return
    Usd = _optional_module("pxr.Usd")
    UsdSkel = _optional_module("pxr.UsdSkel")
    UsdGeom = _optional_module("pxr.UsdGeom")
    UsdShade = _optional_module("pxr.UsdShade")
    if Usd is None or UsdSkel is None or UsdGeom is None or UsdShade is None:
        c.backends["usd"] = "text-fallback"
        _check_usd_text(c, path, policy, config)
        return
    c.backends["usd"] = "pxr"
    UsdPhysics = _optional_module("pxr.UsdPhysics")
    stage = Usd.Stage.Open(str(path))
    if not c.error("usd.open", bool(stage), f"opened {path.name}"):
        return
    tcps = float(stage.GetTimeCodesPerSecond())
    c.error("usd.time_codes_per_second", abs(tcps - config.target_fps) <= config.fps_tolerance,
            f"timeCodesPerSecond = {tcps}, {config.target_fps} required", time_codes_per_second=tcps)
    fps = float(stage.GetFramesPerSecond())
    c.warn("usd.frames_per_second", abs(fps - config.target_fps) <= config.fps_tolerance,
           f"framesPerSecond = {fps}", frames_per_second=fps)
    skeletons, meshes, shapes = [], [], []
    rigid = collision = 0
    bad_mass = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdSkel.Skeleton):
            skeletons.append(prim)
        elif prim.IsA(UsdGeom.Mesh):
            meshes.append(prim)
        elif prim.IsA(UsdSkel.BlendShape):
            shapes.append(prim)
        if UsdPhysics is not None:
            rigid += int(prim.HasAPI(UsdPhysics.RigidBodyAPI))
            collision += int(prim.HasAPI(UsdPhysics.CollisionAPI))
            if prim.HasAPI(UsdPhysics.MassAPI):
                mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
                bad_mass += int(mass is not None and (not math.isfinite(float(mass)) or float(mass) < 0.0))
    all_joints: List[str] = []
    if not skeletons:
        c.require("usd.skeleton", policy.requires_skeleton, "no UsdSkel.Skeleton prim")
    for prim in skeletons:
        skel = UsdSkel.Skeleton(prim)
        joints = [str(j) for j in (skel.GetJointsAttr().Get() or [])]
        bind = skel.GetBindTransformsAttr().Get()
        rest = skel.GetRestTransformsAttr().Get()
        order_ok, violations = _usd_joint_order_ok(joints)
        counts_ok = bind is not None and len(bind) == len(joints) and (rest is None or len(rest) == len(joints))
        c.error(f"usd.skeleton[{prim.GetPath()}]",
                0 < len(joints) <= config.max_joints and order_ok and counts_ok,
                f"{len(joints)} joints (max {config.max_joints}), {violations} topology violations, "
                f"bind/rest transform counts consistent: {counts_ok}", joints=len(joints))
        if bind is not None:
            mats = np.asarray([np.asarray(m, dtype=np.float64).reshape(4, 4) for m in bind])
            if mats.size:
                dets = np.linalg.det(mats[:, :3, :3])
                c.error(f"usd.bind_transforms[{prim.GetPath()}]",
                        bool(np.all(np.isfinite(mats)) and np.all(np.abs(dets) > 1e-12)
                             and np.allclose(mats[:, :, 3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)),
                        "bind transforms must be finite, invertible, row-vector affine (last column 0,0,0,1)")
        all_joints.extend(joints)
    skinned = 0
    for prim in meshes:
        binding = UsdSkel.BindingAPI(prim)
        ji = binding.GetJointIndicesPrimvar()
        jw = binding.GetJointWeightsPrimvar()
        if not (ji and ji.IsDefined()):
            continue
        skinned += 1
        name = str(prim.GetPath())
        element = int(ji.GetElementSize())
        interp = str(ji.GetInterpolation())
        indices = np.asarray(ji.Get() or [], dtype=np.int64)
        weights = np.asarray(jw.Get() or [], dtype=np.float64) if jw and jw.IsDefined() else np.zeros(0)
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        num_points = len(points) if points is not None else 0
        shape_ok = element == SKIN_INFLUENCES and interp == "vertex" and indices.size == weights.size \
            == num_points * SKIN_INFLUENCES and num_points > 0
        c.error(f"usd.skin_contract[{name}]", shape_ok,
                f"elementSize {element}, interpolation {interp}, {indices.size} indices / {weights.size} weights for "
                f"{num_points} points (top-{SKIN_INFLUENCES} vertex contract)")
        if shape_ok:
            w = weights.reshape(-1, SKIN_INFLUENCES)
            err = float(np.max(np.abs(w.sum(axis=1) - 1.0)))
            c.error(f"usd.skin_weights[{name}]", err <= config.weight_sum_tolerance and float(w.min()) >= 0.0
                    and bool(np.all(np.isfinite(w))),
                    f"max |sum(w) - 1| = {err:.3e}", max_sum_error=err)
        shape_names = binding.GetBlendShapesAttr().Get() if binding.GetBlendShapesAttr() else None
        targets = binding.GetBlendShapeTargetsRel().GetTargets() if binding.GetBlendShapeTargetsRel() else []
        if shape_names:
            c.error(f"usd.blendshape_binding[{name}]", len(shape_names) == len(targets),
                    f"{len(shape_names)} skel:blendShapes vs {len(targets)} skel:blendShapeTargets")
    if policy.requires_skinning and not skinned:
        c.error("usd.skin_binding", False, "no mesh carries UsdSkel jointIndices/jointWeights")
    for prim in shapes:
        shape = UsdSkel.BlendShape(prim)
        offsets = np.asarray(shape.GetOffsetsAttr().Get() or [], dtype=np.float64)
        point_indices = shape.GetPointIndicesAttr().Get()
        ok = offsets.size > 0 and bool(np.all(np.isfinite(offsets)))
        if point_indices is not None and len(point_indices) > 0:
            ok = ok and len(point_indices) == offsets.reshape(-1, 3).shape[0]
        c.error(f"usd.blendshape[{prim.GetPath()}]", ok,
                f"{offsets.reshape(-1, 3).shape[0] if offsets.size else 0} finite offsets matching pointIndices")
    if UsdPhysics is None:
        c.warn("usd.physics", False, "pxr.UsdPhysics unavailable in this USD build")
    else:
        c.error("usd.physics", bad_mass == 0,
                f"{rigid} rigid bodies, {collision} colliders, {bad_mass} invalid MassAPI masses",
                rigid_bodies=rigid, colliders=collision)
    unbound = 0
    non_pbr = 0
    for prim in meshes:
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not material:
            unbound += 1
            continue
        shader_id = ""
        for context in ("mtlx", ""):
            try:
                source = material.ComputeSurfaceSource(context) if context else material.ComputeSurfaceSource()
            except Exception:
                continue
            shader = source[0] if isinstance(source, tuple) else source
            if shader:
                shader_id = str(shader.GetIdAttr().Get() or "")
                if shader_id:
                    break
        if not (shader_id == "UsdPreviewSurface" or shader_id.startswith("ND_")):
            non_pbr += 1
    c.error("usd.material_binding", unbound == 0 and non_pbr == 0,
            f"{len(meshes)} meshes: {unbound} without UsdShade binding, {non_pbr} without UsdPreviewSurface/MaterialX PBR",
            unbound=unbound, non_pbr=non_pbr)
    if all_joints:
        _check_bone_map(c, "usd", all_joints, policy.requires_humanoid_bone_map)


_GLTF_DTYPES: Dict[int, np.dtype] = {
    5120: np.dtype("<i1"), 5121: np.dtype("<u1"), 5122: np.dtype("<i2"),
    5123: np.dtype("<u2"), 5125: np.dtype("<u4"), 5126: np.dtype("<f4"),
}
_GLTF_COMPONENTS: Dict[str, int] = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_GLB_MAGIC = b"glTF"
_GLB_JSON = 0x4E4F534A
_GLB_BIN = 0x004E4942


def _parse_gltf_container(path: Path) -> Tuple[Dict[str, Any], Optional[bytes]]:
    """Parse a .glb binary container or .gltf JSON document into (json, embedded BIN chunk)."""
    data = path.read_bytes()
    if data[:4] != _GLB_MAGIC:
        return json.loads(data.decode("utf-8")), None
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if version != 2 or length > len(data):
        raise ValueError(f"GLB header version {version}, declared length {length} vs {len(data)} bytes")
    offset = 12
    document: Optional[Dict[str, Any]] = None
    blob: Optional[bytes] = None
    while offset + 8 <= length:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        payload = data[offset + 8: offset + 8 + chunk_len]
        if len(payload) != chunk_len:
            raise ValueError("truncated GLB chunk")
        if chunk_type == _GLB_JSON and document is None:
            document = json.loads(payload.decode("utf-8"))
        elif chunk_type == _GLB_BIN and blob is None:
            blob = bytes(payload)
        offset += 8 + chunk_len
    if document is None:
        raise ValueError("GLB has no JSON chunk")
    return document, blob


def _decode_uri(uri: str, base: Path) -> bytes:
    if uri.startswith("data:"):
        header, _, payload = uri.partition(",")
        return base64.b64decode(payload) if ";base64" in header else payload.encode("utf-8")
    return (base / uri).read_bytes()


def _gltf_buffers(doc: Mapping[str, Any], blob: Optional[bytes], base: Path) -> List[bytes]:
    buffers: List[bytes] = []
    for i, buf in enumerate(doc.get("buffers", [])):
        if "uri" in buf:
            buffers.append(_decode_uri(buf["uri"], base))
        elif i == 0 and blob is not None:
            buffers.append(blob)
        else:
            raise ValueError(f"buffer {i} has no uri and no GLB BIN chunk")
    return buffers


def _buffer_view_bytes(doc: Mapping[str, Any], buffers: Sequence[bytes], view_index: int) -> bytes:
    view = doc["bufferViews"][view_index]
    start = int(view.get("byteOffset", 0))
    end = start + int(view["byteLength"])
    buf = buffers[int(view["buffer"])]
    if end > len(buf):
        raise ValueError(f"bufferView {view_index} overruns buffer ({end} > {len(buf)})")
    return buf[start:end]


def _read_accessor(doc: Mapping[str, Any], buffers: Sequence[bytes], index: int, normalize: bool = True) -> np.ndarray:
    """Decode a glTF accessor (strided, sparse, normalized) into a [count, components] array."""
    acc = doc["accessors"][index]
    dtype = _GLTF_DTYPES[int(acc["componentType"])]
    comps = _GLTF_COMPONENTS[str(acc["type"])]
    count = int(acc["count"])
    if "bufferView" in acc:
        view = doc["bufferViews"][int(acc["bufferView"])]
        raw = _buffer_view_bytes(doc, buffers, int(acc["bufferView"]))
        item = dtype.itemsize * comps
        stride = int(view.get("byteStride", 0)) or item
        start = int(acc.get("byteOffset", 0))
        if count and start + stride * (count - 1) + item > len(raw):
            raise ValueError(f"accessor {index} overruns its bufferView")
        out = np.ndarray(shape=(count, comps), dtype=dtype, buffer=raw, offset=start,
                         strides=(stride, dtype.itemsize)).copy() if count else np.zeros((0, comps), dtype=dtype)
    else:
        out = np.zeros((count, comps), dtype=dtype)
    sparse = acc.get("sparse")
    if sparse:
        num = int(sparse["count"])
        idx_info, val_info = sparse["indices"], sparse["values"]
        idx_dtype = _GLTF_DTYPES[int(idx_info["componentType"])]
        idx_raw = _buffer_view_bytes(doc, buffers, int(idx_info["bufferView"]))
        sparse_idx = np.frombuffer(idx_raw, dtype=idx_dtype, count=num, offset=int(idx_info.get("byteOffset", 0)))
        val_raw = _buffer_view_bytes(doc, buffers, int(val_info["bufferView"]))
        values = np.frombuffer(val_raw, dtype=dtype, count=num * comps,
                               offset=int(val_info.get("byteOffset", 0))).reshape(num, comps)
        out = out.copy()
        out[sparse_idx.astype(np.int64)] = values
    if normalize and acc.get("normalized") and dtype.kind in "iu":
        limits = {np.dtype("<i1"): 127.0, np.dtype("<u1"): 255.0, np.dtype("<i2"): 32767.0, np.dtype("<u2"): 65535.0}
        out = np.maximum(out.astype(np.float64) / limits[dtype], -1.0)
    return out


def _image_info(data: bytes) -> Tuple[str, int, int]:
    """Return (format, width, height) from PNG, JPEG, KTX2 or WebP headers."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", data[16:24])
        return "png", int(width), int(height)
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height, width = struct.unpack(">HH", data[i + 5:i + 9])
                return "jpeg", int(width), int(height)
            if marker in (0xD8, 0x01, 0xFF) or 0xD0 <= marker <= 0xD7:
                i += 1 if marker == 0xFF else 2
                continue
            seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
            i += 2 + seg_len
        raise ValueError("JPEG without SOF marker")
    if data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
        width, height = struct.unpack("<II", data[20:28])
        return "ktx2", int(width), int(height)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        kind = data[12:16]
        if kind == b"VP8X":
            return "webp", 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
        if kind == b"VP8 ":
            width, height = struct.unpack("<HH", data[26:30])
            return "webp", int(width & 0x3FFF), int(height & 0x3FFF)
        if kind == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return "webp", (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    raise ValueError("unrecognised image container")


def _gltf_local_matrix(node: Mapping[str, Any]) -> np.ndarray:
    """Column-vector 4x4 local transform from glTF matrix (column-major) or TRS (quaternion xyzw)."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    x, y, z, w = (float(v) for v in node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = _quat_to_matrix(np.array([w, x, y, z])) * s[None, :]
    m[:3, 3] = t
    return m


def _gltf_world_matrices(doc: Mapping[str, Any]) -> np.ndarray:
    nodes = doc.get("nodes", [])
    parent = np.full(len(nodes), -1, dtype=np.int64)
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            parent[int(child)] = i
    world = np.zeros((len(nodes), 4, 4))
    done = np.zeros(len(nodes), dtype=bool)

    def resolve(i: int, depth: int) -> np.ndarray:
        if depth > len(nodes):
            raise ValueError("cycle in glTF node hierarchy")
        if not done[i]:
            local = _gltf_local_matrix(nodes[i])
            world[i] = local if parent[i] < 0 else resolve(int(parent[i]), depth + 1) @ local
            done[i] = True
        return world[i]

    for i in range(len(nodes)):
        resolve(i, 0)
    return world


def _check_glb_skins(c: _Collector, doc: Mapping[str, Any], buffers: Sequence[bytes], policy: ArchetypePolicy,
                     config: VerifierConfig) -> List[str]:
    skins = doc.get("skins", [])
    nodes = doc.get("nodes", [])
    if not skins:
        c.require("glb.skins", policy.requires_skinning, "no glTF skins")
        return []
    world = _gltf_world_matrices(doc)
    names: List[str] = []
    for s, skin in enumerate(skins):
        joints = [int(j) for j in skin.get("joints", [])]
        valid_nodes = all(0 <= j < len(nodes) for j in joints) and len(set(joints)) == len(joints)
        c.error(f"glb.skin[{s}].joints", 0 < len(joints) <= config.max_joints and valid_nodes,
                f"{len(joints)} unique joint nodes (max {config.max_joints})", joints=len(joints))
        if not valid_nodes:
            continue
        names.extend(str(nodes[j].get("name", f"node{j}")) for j in joints)
        if "inverseBindMatrices" not in skin:
            c.error(f"glb.skin[{s}].inverse_bind", False, "inverseBindMatrices accessor missing")
            continue
        acc = doc["accessors"][int(skin["inverseBindMatrices"])]
        typed = acc.get("type") == "MAT4" and int(acc.get("componentType", 0)) == 5126 and int(acc["count"]) == len(joints)
        if not c.error(f"glb.skin[{s}].inverse_bind", typed,
                       f"inverseBindMatrices must be MAT4/FLOAT with count {len(joints)}"):
            continue
        ibm = _read_accessor(doc, buffers, int(skin["inverseBindMatrices"])).astype(np.float64)
        mats = ibm.reshape(-1, 4, 4).transpose(0, 2, 1)
        bottom_ok = bool(np.allclose(mats[:, 3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-5))
        dets = np.linalg.det(mats[:, :3, :3])
        c.error(f"glb.skin[{s}].column_major", bool(np.all(np.isfinite(mats))) and bottom_ok
                and bool(np.all(np.abs(dets) > 1e-12)),
                "inverse bind matrices decode column-major to finite invertible affines (bottom row 0,0,0,1)")
        product = np.einsum("nij,njk->nik", mats, world[joints])
        bind_err = float(np.max(np.abs(product - np.eye(4)[None])))
        c.warn(f"glb.skin[{s}].bind_pose", bind_err <= config.gltf_bind_tolerance,
               f"max |IBM * world(joint) - I| = {bind_err:.3e} at node rest pose", bind_error=bind_err)
    return names


def _check_glb_meshes(c: _Collector, doc: Mapping[str, Any], buffers: Sequence[bytes], config: VerifierConfig) -> None:
    meshes = doc.get("meshes", [])
    skins = doc.get("skins", [])
    for n, node in enumerate(doc.get("nodes", [])):
        if "mesh" not in node:
            continue
        mesh = meshes[int(node["mesh"])]
        skin = skins[int(node["skin"])] if "skin" in node else None
        for p, prim in enumerate(mesh.get("primitives", [])):
            label = f"glb.node[{n}].prim[{p}]"
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                c.error(f"{label}.position", False, "primitive lacks POSITION")
                continue
            count = int(doc["accessors"][int(attrs["POSITION"])]["count"])
            positions = _read_accessor(doc, buffers, int(attrs["POSITION"]))
            c.error(f"{label}.position", bool(np.all(np.isfinite(positions))), f"{count} finite positions")
            has_skin_attrs = "JOINTS_0" in attrs and "WEIGHTS_0" in attrs
            if skin is not None and not has_skin_attrs:
                c.error(f"{label}.skin_attributes", False, "skinned node primitive lacks JOINTS_0/WEIGHTS_0")
            elif has_skin_attrs:
                if skin is None:
                    c.error(f"{label}.skin_attributes", False, "JOINTS_0/WEIGHTS_0 on a node without a skin")
                else:
                    j_acc = doc["accessors"][int(attrs["JOINTS_0"])]
                    w_acc = doc["accessors"][int(attrs["WEIGHTS_0"])]
                    w_type = int(w_acc["componentType"])
                    typed = (j_acc["type"] == "VEC4" and int(j_acc["componentType"]) in (5121, 5123)
                             and w_acc["type"] == "VEC4" and (w_type == 5126 or (w_type in (5121, 5123)
                                                                               and w_acc.get("normalized", False)))
                             and int(j_acc["count"]) == count and int(w_acc["count"]) == count)
                    if c.error(f"{label}.skin_attributes", typed,
                               "JOINTS_0 VEC4 u8/u16 and WEIGHTS_0 VEC4 float/normalized with POSITION count"):
                        joints = _read_accessor(doc, buffers, int(attrs["JOINTS_0"]), normalize=False).astype(np.int64)
                        weights = _read_accessor(doc, buffers, int(attrs["WEIGHTS_0"])).astype(np.float64)
                        tol = config.weight_sum_tolerance if w_type == 5126 else (
                            2.0 / 255.0 if w_type == 5121 else 2.0 / 65535.0)
                        err = float(np.max(np.abs(weights.sum(axis=1) - 1.0))) if count else 0.0
                        oob = int(np.count_nonzero((weights > 0) & (joints >= len(skin.get("joints", [])))))
                        c.error(f"{label}.skin_weights", err <= tol + 1e-7 and float(weights.min(initial=0.0)) >= 0.0
                                and oob == 0, f"max |sum(w) - 1| = {err:.3e} (tolerance {tol:.1e}), {oob} weighted "
                                f"joints outside the skin", max_sum_error=err, out_of_range=oob)
            if "JOINTS_1" in attrs or "WEIGHTS_1" in attrs:
                c.error(f"{label}.top4_contract", False, "JOINTS_1/WEIGHTS_1 exceed the top-4 GPU skinning contract")
            targets = prim.get("targets", [])
            if targets:
                bad = 0
                for target in targets:
                    if "POSITION" in target:
                        delta = _read_accessor(doc, buffers, int(target["POSITION"]))
                        bad += int(delta.shape[0] != count or not np.all(np.isfinite(delta)))
                weights_ok = "weights" not in mesh or len(mesh["weights"]) == len(targets)
                names = (mesh.get("extras") or {}).get("targetNames")
                names_ok = names is None or len(names) == len(targets)
                c.error(f"{label}.morph_targets", bad == 0 and weights_ok and names_ok,
                        f"{len(targets)} morph targets, {bad} malformed, default weights consistent: {weights_ok}",
                        targets=len(targets))


def _check_glb_textures(c: _Collector, doc: Mapping[str, Any], buffers: Sequence[bytes], base: Path,
                        policy: ArchetypePolicy, config: VerifierConfig) -> None:
    images = doc.get("images", [])
    if not images:
        c.require("glb.textures", policy.requires_textures, "no embedded images")
    res = config.texture_resolution
    severity = SEVERITY_ERROR if policy.requires_textures else SEVERITY_WARNING
    for i, image in enumerate(images):
        if "bufferView" in image:
            data = _buffer_view_bytes(doc, buffers, int(image["bufferView"]))
        elif str(image.get("uri", "")).startswith("data:"):
            data = _decode_uri(str(image["uri"]), base)
        else:
            c.add(f"glb.image[{i}].embedded", False, f"image '{image.get('uri')}' is external, not embedded", severity)
            continue
        fmt, width, height = _image_info(data)
        c.add(f"glb.image[{i}].resolution", width == res and height == res,
              f"{fmt} {width}x{height}, {res}x{res} required", severity, width=width, height=height)
    for m, material in enumerate(doc.get("materials", [])):
        pbr = material.get("pbrMetallicRoughness", {})
        factors = list(pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])) + [
            pbr.get("metallicFactor", 1.0), pbr.get("roughnessFactor", 1.0)]
        ok = len(factors) == 6 and all(0.0 <= float(f) <= 1.0 for f in factors)
        c.error(f"glb.material[{m}].pbr_factors", ok, "baseColor/metallic/roughness factors must lie in [0, 1]")


def _check_glb_animations(c: _Collector, doc: Mapping[str, Any], buffers: Sequence[bytes],
                          config: VerifierConfig) -> None:
    animations = doc.get("animations", [])
    if not animations:
        c.skip("glb.animation_fps", "no animations")
        return
    worst = 0.0
    keyed = 0
    for a, anim in enumerate(animations):
        samplers = anim.get("samplers", [])
        for ch, channel in enumerate(anim.get("channels", [])):
            sampler = samplers[int(channel["sampler"])]
            label = f"glb.anim[{a}].channel[{ch}]"
            interp = sampler.get("interpolation", "LINEAR")
            in_acc = doc["accessors"][int(sampler["input"])]
            times = _read_accessor(doc, buffers, int(sampler["input"])).reshape(-1).astype(np.float64)
            out = _read_accessor(doc, buffers, int(sampler["output"]))
            path = channel.get("target", {}).get("path", "")
            per_key = 1
            if path == "weights":
                node = doc["nodes"][int(channel["target"]["node"])]
                targets = doc["meshes"][int(node["mesh"])]["primitives"][0].get("targets", []) if "mesh" in node else []
                per_key = max(len(targets), 1)
            expected = times.size * per_key * (3 if interp == "CUBICSPLINE" else 1)
            increasing = times.size < 2 or bool(np.all(np.diff(times) > 0))
            c.error(f"{label}.sampler", interp in ("LINEAR", "STEP", "CUBICSPLINE") and out.shape[0] == expected
                    and increasing and "min" in in_acc and "max" in in_acc and bool(np.all(np.isfinite(out))),
                    f"{interp}, {times.size} keys, {out.shape[0]} outputs (expected {expected}), strictly increasing, "
                    f"input min/max present")
            if path == "rotation" and out.shape[1] == 4:
                quats = out[1::3] if interp == "CUBICSPLINE" else out
                ctype = int(doc["accessors"][int(sampler["output"])]["componentType"])
                tol = config.quaternion_tolerance if ctype == 5126 else (2e-2 if ctype in (5120, 5121) else 1e-3)
                dev = float(np.max(np.abs(np.linalg.norm(quats, axis=1) - 1.0))) if quats.size else 0.0
                c.error(f"{label}.unit_quaternions", dev <= tol, f"max | |q| - 1 | = {dev:.3e}", max_deviation=dev)
            if times.size >= 2:
                keyed += 1
                worst = max(worst, float(np.max(np.abs(np.diff(times) - 1.0 / config.target_fps))))
    if keyed:
        c.error("glb.animation_fps", worst <= config.gltf_time_tolerance_s,
                f"{keyed} keyed channels, max |dt - 1/{config.target_fps:.0f}| = {worst:.3e} s", max_deviation=worst)
    else:
        c.skip("glb.animation_fps", "no channel carries two or more keys")


def _check_glb(c: _Collector, path: Path, policy: ArchetypePolicy, config: VerifierConfig) -> None:
    """GLB/glTF 2.0 validation: skins, column-major IBMs, JOINTS_0/WEIGHTS_0, morphs, 4K images, 360fps animation."""
    if not path.is_file():
        c.error("glb.open", False, f"glTF file not found: {path}")
        return
    doc, blob = _parse_gltf_container(path)
    version = str(doc.get("asset", {}).get("version", ""))
    if not c.error("glb.asset_version", version == "2.0", f"asset.version '{version}', 2.0 required"):
        return
    pygltflib = _optional_module("pygltflib")
    if pygltflib is not None:
        c.backends["glb"] = "pygltflib+native-container"
        gltf = pygltflib.GLTF2().load(str(path))
        counts_native = tuple(len(doc.get(k, [])) for k in ("nodes", "meshes", "skins", "animations", "images"))
        counts_lib = tuple(len(getattr(gltf, k) or []) for k in ("nodes", "meshes", "skins", "animations", "images"))
        c.error("glb.pygltflib_crosscheck", counts_native == counts_lib,
                f"pygltflib counts {counts_lib} vs native container {counts_native} (nodes, meshes, skins, anims, images)")
    else:
        c.backends["glb"] = "native-container"
        c.info("glb.pygltflib_crosscheck", "pygltflib unavailable; native GLB container parser used")
    buffers = _gltf_buffers(doc, blob, path.parent)
    names = c.guard("glb.skins", _check_glb_skins, c, doc, buffers, policy, config) or []
    c.guard("glb.meshes", _check_glb_meshes, c, doc, buffers, config)
    c.guard("glb.textures", _check_glb_textures, c, doc, buffers, path.parent, policy, config)
    c.guard("glb.animations", _check_glb_animations, c, doc, buffers, config)
    if names:
        _check_bone_map(c, "glb", names, policy.requires_humanoid_bone_map)


def _stage_schema(c: _Collector, bundle: AssetBundle, policy: ArchetypePolicy, config: VerifierConfig) -> None:
    """Stage 4 driver."""
    if bundle.joint_names is not None:
        c.guard("bundle.engine_bone_map", _check_bone_map, c, "bundle", list(bundle.joint_names),
                policy.requires_humanoid_bone_map)
    if bundle.usd_path is not None:
        c.guard("usd.schema", _check_usd, c, Path(bundle.usd_path), policy, config)
    else:
        c.skip("usd.schema", "no .usd/.usdc path supplied")
    if bundle.glb_path is not None:
        c.guard("glb.schema", _check_glb, c, Path(bundle.glb_path), policy, config)
    else:
        c.skip("glb.schema", "no .glb/.gltf path supplied")


# ---------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------


def _run_stage(name: str, body: Callable[[_Collector], None]) -> StageReport:
    """Execute one stage body inside a crash-proof collector."""
    collector = _Collector(name)
    start = time.perf_counter()
    try:
        body(collector)
    except Exception as exc:
        collector.error(f"{name}.crash", False, f"stage aborted: {type(exc).__name__}: {exc}")
    return collector.report(time.perf_counter() - start)


class AssetVerifier:
    """Multi-core four-stage deterministic verification engine for every Noosura asset archetype."""

    def __init__(self, config: Optional[VerifierConfig] = None, **overrides: Any) -> None:
        base = config or VerifierConfig()
        self.config = base.with_overrides(**overrides) if overrides else base

    def verify(self, bundle: AssetBundle) -> VerificationReport:
        """Run Stages 1-4 concurrently and return a structured VerificationReport."""
        cfg = self.config
        start = time.perf_counter()
        backends = {k: ("available" if v else "missing") for k, v in verifier_backends().items()}
        try:
            policy = resolve_archetype(bundle.archetype)
        except ValueError as exc:
            failed = _Collector(STAGE_MESH)
            failed.error("archetype.known", False, str(exc))
            return VerificationReport(bundle.name, str(bundle.archetype), {STAGE_MESH: failed.report(0.0)},
                                      time.perf_counter() - start, backends, cfg.seed)
        try:
            mesh, mesh_error = _prepare_mesh(bundle, cfg)
        except Exception as exc:
            mesh, mesh_error = None, f"mesh preparation failed: {type(exc).__name__}: {exc}"
        bodies: Dict[str, Callable[[_Collector], None]] = {
            STAGE_MESH: lambda c: _stage_mesh(c, bundle, policy, cfg, mesh, mesh_error),
            STAGE_SKELETON: lambda c: _stage_skeleton(c, bundle, policy, cfg, mesh),
            STAGE_CONTINUUM: lambda c: _stage_continuum(c, bundle, policy, cfg, mesh),
            STAGE_SCHEMA: lambda c: _stage_schema(c, bundle, policy, cfg),
        }
        workers = max(1, min(int(cfg.num_workers), len(bodies)))
        if workers == 1:
            stages = {name: _run_stage(name, bodies[name]) for name in STAGE_ORDER}
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="noosura-verify") as pool:
                futures = {name: pool.submit(_run_stage, name, bodies[name]) for name in STAGE_ORDER}
                stages = {name: futures[name].result() for name in STAGE_ORDER}
        for name, stage in stages.items():
            for key, value in stage.backends.items():
                backends[f"{name}.{key}"] = value
        return VerificationReport(bundle.name, policy.name, stages, time.perf_counter() - start, backends, cfg.seed)

    def verify_many(self, bundles: Sequence[AssetBundle], max_workers: Optional[int] = None,
                    use_processes: bool = False) -> List[VerificationReport]:
        """Verify several assets, optionally across worker processes; order is preserved."""
        return verify_many(bundles, self.config, max_workers=max_workers, use_processes=use_processes)


def _verify_worker(payload: Tuple[VerifierConfig, AssetBundle]) -> VerificationReport:
    config, bundle = payload
    return AssetVerifier(config).verify(bundle)


def verify_asset_bundle(bundle: AssetBundle, config: Optional[VerifierConfig] = None,
                        **overrides: Any) -> VerificationReport:
    """Convenience one-shot verification of a single AssetBundle."""
    return AssetVerifier(config, **overrides).verify(bundle)


def verify_many(bundles: Sequence[AssetBundle], config: Optional[VerifierConfig] = None, *,
                max_workers: Optional[int] = None, use_processes: bool = False) -> List[VerificationReport]:
    """Verify many bundles in parallel (threads by default, spawn-safe processes on request)."""
    cfg = config or VerifierConfig()
    items = list(bundles)
    if not items:
        return []
    workers = max(1, min(max_workers or cfg.num_workers, len(items)))
    if workers == 1:
        return [AssetVerifier(cfg).verify(b) for b in items]
    if use_processes:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_verify_worker, [(cfg, b) for b in items]))
    inner = cfg.with_overrides(num_workers=1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="noosura-assets") as pool:
        return list(pool.map(lambda b: AssetVerifier(inner).verify(b), items))


def bundle_from_ingested(asset: Any, archetype: Optional[str] = None, **fields: Any) -> AssetBundle:
    """Adapt a noosura.geometry.universal_ingestor.IngestedAsset (duck-typed) into an AssetBundle."""
    kind = str(getattr(asset, "kind", "")).lower()
    if archetype is None:
        archetype = "volumetric" if "volume" in kind else ("cad" if "cad" in kind else "stylized")
    source = getattr(asset, "source", None)
    name = Path(str(source)).stem if source else "ingested_asset"
    bundle = AssetBundle(
        name=name,
        archetype=archetype,
        vertices=getattr(asset, "vertices", None),
        faces=getattr(asset, "faces", None),
        uvs=getattr(asset, "uvs", None),
        volume=getattr(asset, "volume", None),
        affine=getattr(asset, "affine", None),
        metadata=dict(getattr(asset, "metadata", None) or {}),
    )
    for key, value in fields.items():
        if not hasattr(bundle, key):
            raise AttributeError(f"AssetBundle has no field '{key}'")
        setattr(bundle, key, value)
    return bundle
