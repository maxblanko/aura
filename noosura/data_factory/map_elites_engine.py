"""MAP-Elites quality-diversity illumination with counterfactual failure mining and verifier-gated self-play."""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

try:
    from scipy.stats import qmc as _scipy_qmc
except Exception as _qmc_exc:  # noqa: BLE001
    _scipy_qmc = None
    _QMC_IMPORT_ERROR: Optional[BaseException] = _qmc_exc
else:
    _QMC_IMPORT_ERROR = None

try:
    from noosura.verifiers.asset_verifier import AssetBundle, AssetVerifier
except Exception as _verifier_exc:  # noqa: BLE001
    AssetBundle = None
    AssetVerifier = None
    _VERIFIER_IMPORT_ERROR: Optional[BaseException] = _verifier_exc
else:
    _VERIFIER_IMPORT_ERROR = None


__all__ = [
    "DESCRIPTOR_NAMES",
    "MapElitesError",
    "UnverifiedSampleError",
    "ParameterSpace",
    "BehaviorSpace",
    "QuasiRandomStream",
    "default_parameter_space",
    "default_behavior_space",
    "blue_noise_select",
    "quasi_random_genomes",
    "reflect_unit",
    "iso_line_dd",
    "genome_digest",
    "VerificationSeal",
    "GateVerdict",
    "VerifierGate",
    "Elite",
    "InsertOutcome",
    "MAPElitesArchive",
    "FailureRecord",
    "CounterfactualProposal",
    "CounterfactualFailureMiner",
    "CandidateGenerator",
    "RigGeneratorConfig",
    "ProceduralRig",
    "ProceduralRigGenerator",
    "build_procedural_rig",
    "describe_asset",
    "DifficultyWeights",
    "structural_difficulty",
    "DiscountedUCB",
    "SelfPlayConfig",
    "GenerationStats",
    "TrainingSample",
    "SelfPlayReport",
    "VerifierGatedSelfPlayEngine",
    "qmc_backend",
]


_EPS = 1e-12
DESCRIPTOR_NAMES: Tuple[str, ...] = ("joint_count", "mass_ratio", "spectral_complexity", "cross_domain_coupling")

STATUS_NEW = "new"
STATUS_IMPROVED = "improved"
STATUS_DOMINATED = "dominated"

EMITTER_INIT = "sobol_init"
EMITTER_SOBOL = "sobol"
EMITTER_MUTATION = "mutation"
EMITTER_COUNTERFACTUAL = "counterfactual"
SELF_PLAY_EMITTERS: Tuple[str, ...] = (EMITTER_SOBOL, EMITTER_MUTATION, EMITTER_COUNTERFACTUAL)


class MapElitesError(RuntimeError):
    """Raised on illumination-engine contract violations."""


class UnverifiedSampleError(MapElitesError):
    """Raised when a sample without a valid verifier seal reaches the archive."""


def qmc_backend() -> str:
    """Name of the quasi-Monte Carlo backend available in this interpreter."""
    return "scipy-sobol" if _scipy_qmc is not None else "halton-cp"


def genome_digest(genome: Any) -> str:
    """SHA-256 digest of a float64 genome's exact bit pattern."""
    g = np.ascontiguousarray(np.asarray(genome, dtype=np.float64).reshape(-1))
    return hashlib.sha256(g.tobytes()).hexdigest()


def _genome_seed(genome: Any) -> int:
    """Deterministic 63-bit RNG seed derived from a genome digest."""
    return int.from_bytes(bytes.fromhex(genome_digest(genome))[:8], "little") & 0x7FFFFFFFFFFFFFFF


def _first_primes(count: int) -> List[int]:
    """First `count` primes by trial division."""
    primes: List[int] = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % p for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def _radical_inverse(indices: np.ndarray, base: int) -> np.ndarray:
    """Van der Corput radical inverse of integer indices in the given base."""
    idx = np.asarray(indices, dtype=np.int64).copy()
    result = np.zeros(idx.shape, dtype=np.float64)
    scale = 1.0 / base
    while np.any(idx > 0):
        result += scale * (idx % base)
        idx //= base
        scale /= base
    return result


def _make_sobol(dim: int, scramble: bool, seed: int) -> Any:
    """Construct a SciPy Sobol engine across the `seed` -> `rng` keyword migration."""
    generator = np.random.default_rng(seed)
    try:
        return _scipy_qmc.Sobol(d=dim, scramble=scramble, rng=generator)
    except TypeError:
        return _scipy_qmc.Sobol(d=dim, scramble=scramble, seed=generator)


class QuasiRandomStream:
    """Stateful scrambled Sobol stream with a Cranley-Patterson-rotated Halton fallback."""

    def __init__(self, dim: int, *, seed: int = 0, scramble: bool = True, force_fallback: bool = False) -> None:
        if int(dim) <= 0:
            raise ValueError("QuasiRandomStream dim must be positive")
        self.dim = int(dim)
        self.seed = int(seed)
        self._position = 0
        self._sampler: Any = None
        self.backend = "halton-cp"
        if _scipy_qmc is not None and not force_fallback:
            try:
                self._sampler = _make_sobol(self.dim, scramble, self.seed)
                self.backend = "scipy-sobol"
            except Exception:  # noqa: BLE001
                self._sampler = None
                self.backend = "halton-cp"
        rng = np.random.default_rng(self.seed + 0x5EED)
        self._shift = rng.random(self.dim)
        self._primes = np.asarray(_first_primes(self.dim), dtype=np.int64)

    @property
    def position(self) -> int:
        """Number of points drawn so far."""
        return self._position

    def draw(self, n: int) -> np.ndarray:
        """Draw the next `n` low-discrepancy points in [0, 1]^dim."""
        n = int(n)
        if n <= 0:
            return np.zeros((0, self.dim), dtype=np.float64)
        if self._sampler is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                points = np.asarray(self._sampler.random(n), dtype=np.float64)
        else:
            indices = np.arange(self._position + 1, self._position + n + 1, dtype=np.int64)
            points = np.empty((n, self.dim), dtype=np.float64)
            for k in range(self.dim):
                points[:, k] = np.mod(_radical_inverse(indices, int(self._primes[k])) + self._shift[k], 1.0)
        self._position += n
        return np.clip(points, 0.0, 1.0)


def blue_noise_select(points: np.ndarray, k: int, *, seed: int = 0) -> np.ndarray:
    """Greedy farthest-point (max-min) subsample giving a blue-noise spectrum; returns indices."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError("blue_noise_select expects a [N, D] array")
    n = pts.shape[0]
    k = int(k)
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = np.empty(k, dtype=np.int64)
    chosen[0] = int(rng.integers(n))
    dist = np.sum((pts - pts[chosen[0]]) ** 2, axis=1)
    for i in range(1, k):
        nxt = int(np.argmax(dist))
        chosen[i] = nxt
        dist = np.minimum(dist, np.sum((pts - pts[nxt]) ** 2, axis=1))
    return chosen


def quasi_random_genomes(
    stream: QuasiRandomStream, n: int, *, oversample: int = 4, blue_noise: bool = True, seed: int = 0
) -> np.ndarray:
    """Gap-free [n, dim] genome seeding: Sobol pool optionally thinned to blue noise by farthest-point selection."""
    n = int(n)
    if n <= 0:
        return np.zeros((0, stream.dim), dtype=np.float64)
    if not blue_noise or int(oversample) <= 1:
        return stream.draw(n)
    pool = stream.draw(n * int(oversample))
    idx = blue_noise_select(pool, n, seed=seed)
    return pool[np.sort(idx)]


def reflect_unit(x: Any) -> np.ndarray:
    """Reflect values into [0, 1] (mirror boundary preserves local mutation symmetry)."""
    y = np.mod(np.asarray(x, dtype=np.float64), 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


def iso_line_dd(
    parents: np.ndarray, partners: np.ndarray, rng: np.random.Generator, *, sigma_iso: float, sigma_line: float
) -> np.ndarray:
    """Iso+LineDD variation: x + s_iso N(0,I) + s_line N(0,1)(y - x), reflected into the unit cube."""
    x = np.atleast_2d(np.asarray(parents, dtype=np.float64))
    y = np.atleast_2d(np.asarray(partners, dtype=np.float64))
    if x.shape != y.shape:
        raise ValueError(f"iso_line_dd shape mismatch {x.shape} vs {y.shape}")
    iso = rng.standard_normal(x.shape) * float(sigma_iso)
    line = rng.standard_normal((x.shape[0], 1)) * float(sigma_line)
    return reflect_unit(x + iso + line * (y - x))


@dataclass(frozen=True)
class ParameterSpace:
    """Named box-bounded generator parameters; genomes live in the unit hypercube."""

    names: Tuple[str, ...]
    lows: Tuple[float, ...]
    highs: Tuple[float, ...]
    integer: Tuple[bool, ...] = ()
    log_scale: Tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        d = len(self.names)
        if d == 0:
            raise ValueError("ParameterSpace needs at least one dimension")
        if len(set(self.names)) != d:
            raise ValueError("ParameterSpace names must be unique")
        if len(self.lows) != d or len(self.highs) != d:
            raise ValueError("ParameterSpace lows/highs length mismatch")
        if not self.integer:
            object.__setattr__(self, "integer", (False,) * d)
        if not self.log_scale:
            object.__setattr__(self, "log_scale", (False,) * d)
        if len(self.integer) != d or len(self.log_scale) != d:
            raise ValueError("ParameterSpace integer/log_scale length mismatch")
        for name, lo, hi, lg in zip(self.names, self.lows, self.highs, self.log_scale):
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise ValueError(f"parameter {name!r} needs finite low < high")
            if lg and lo <= 0.0:
                raise ValueError(f"log-scale parameter {name!r} needs a positive lower bound")

    @property
    def dim(self) -> int:
        """Genome dimensionality."""
        return len(self.names)

    def decode(self, unit: Any) -> Dict[str, float]:
        """Map a unit-cube genome to named physical parameter values."""
        u = np.clip(np.asarray(unit, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if u.shape[0] != self.dim:
            raise ValueError(f"genome has {u.shape[0]} entries, expected {self.dim}")
        out: Dict[str, float] = {}
        for i, name in enumerate(self.names):
            lo, hi = float(self.lows[i]), float(self.highs[i])
            if self.integer[i]:
                lo_i, hi_i = math.ceil(lo), math.floor(hi)
                raw = (lo_i - 0.5) + float(u[i]) * (hi_i - lo_i + 1.0)
                out[name] = float(min(max(int(math.floor(raw + 0.5)), lo_i), hi_i))
            elif self.log_scale[i]:
                out[name] = float(math.exp(math.log(lo) + float(u[i]) * (math.log(hi) - math.log(lo))))
            else:
                out[name] = float(lo + float(u[i]) * (hi - lo))
        return out

    def encode(self, values: Mapping[str, float]) -> np.ndarray:
        """Inverse of `decode` (integer parameters map to their bin centres)."""
        u = np.empty(self.dim, dtype=np.float64)
        for i, name in enumerate(self.names):
            lo, hi = float(self.lows[i]), float(self.highs[i])
            v = float(values[name])
            if self.integer[i]:
                lo_i, hi_i = math.ceil(lo), math.floor(hi)
                u[i] = (min(max(round(v), lo_i), hi_i) - lo_i + 0.5) / (hi_i - lo_i + 1.0)
            elif self.log_scale[i]:
                u[i] = (math.log(min(max(v, lo), hi)) - math.log(lo)) / (math.log(hi) - math.log(lo))
            else:
                u[i] = (min(max(v, lo), hi) - lo) / (hi - lo)
        return np.clip(u, 0.0, 1.0)


@dataclass(frozen=True)
class BehaviorSpace:
    """Multi-dimensional behavioural grid over which one elite per niche is retained."""

    names: Tuple[str, ...]
    lows: Tuple[float, ...]
    highs: Tuple[float, ...]
    bins: Tuple[int, ...]

    def __post_init__(self) -> None:
        d = len(self.names)
        if d == 0 or len(self.lows) != d or len(self.highs) != d or len(self.bins) != d:
            raise ValueError("BehaviorSpace names/lows/highs/bins must share a non-zero length")
        for name, lo, hi, b in zip(self.names, self.lows, self.highs, self.bins):
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise ValueError(f"behaviour axis {name!r} needs finite low < high")
            if int(b) < 1:
                raise ValueError(f"behaviour axis {name!r} needs at least one bin")

    @property
    def dim(self) -> int:
        """Number of behavioural descriptors."""
        return len(self.names)

    @property
    def num_cells(self) -> int:
        """Total niche count of the grid."""
        return int(np.prod(np.asarray(self.bins, dtype=np.int64)))

    def normalize(self, descriptor: Any) -> np.ndarray:
        """Descriptor scaled to [0, 1] per axis (clipped)."""
        d = np.asarray(descriptor, dtype=np.float64).reshape(-1)
        if d.shape[0] != self.dim:
            raise ValueError(f"descriptor has {d.shape[0]} entries, expected {self.dim}")
        if not np.all(np.isfinite(d)):
            raise ValueError("descriptor contains non-finite values")
        lo = np.asarray(self.lows, dtype=np.float64)
        hi = np.asarray(self.highs, dtype=np.float64)
        return np.clip((d - lo) / (hi - lo), 0.0, 1.0)

    def cell_index(self, descriptor: Any) -> Tuple[int, ...]:
        """Grid cell coordinates of a descriptor."""
        z = self.normalize(descriptor)
        bins = np.asarray(self.bins, dtype=np.int64)
        idx = np.minimum(np.floor(z * bins).astype(np.int64), bins - 1)
        return tuple(int(i) for i in idx)

    def flat_index(self, cell: Sequence[int]) -> int:
        """Row-major flat index of a grid cell."""
        return int(np.ravel_multi_index(tuple(int(c) for c in cell), tuple(int(b) for b in self.bins)))

    def cell_center(self, cell: Sequence[int]) -> np.ndarray:
        """Descriptor-space centre of a grid cell."""
        lo = np.asarray(self.lows, dtype=np.float64)
        hi = np.asarray(self.highs, dtype=np.float64)
        bins = np.asarray(self.bins, dtype=np.float64)
        return lo + (np.asarray(cell, dtype=np.float64) + 0.5) / bins * (hi - lo)


def default_parameter_space(min_joints: int = 4, max_joints: int = 64) -> ParameterSpace:
    """Generator parameters for procedural articulated rigs (topology, geometry, mass, dynamics)."""
    if min_joints < 2 or max_joints <= min_joints:
        raise ValueError("need 2 <= min_joints < max_joints")
    return ParameterSpace(
        names=(
            "joint_count",
            "branching",
            "bone_length",
            "length_jitter",
            "curl",
            "mass_log10_ratio",
            "mass_volume_coupling",
            "radius_scale",
            "ring_segments",
            "angular_speed",
            "damping",
            "pose_twist",
        ),
        lows=(float(min_joints), 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.08, 5.0, 0.0, 0.0, 0.0),
        highs=(float(max_joints), 1.0, 0.40, 0.60, 1.20, 3.0, 1.0, 0.35, 12.0, 6.0, 2.0, math.pi / 2.0),
        integer=(True, False, False, False, False, False, False, False, True, False, False, False),
        log_scale=(False, False, True, False, False, False, False, False, False, False, False, False),
    )


def default_behavior_space(
    min_joints: int = 4, max_joints: int = 64, bins: Tuple[int, int, int, int] = (8, 6, 6, 5)
) -> BehaviorSpace:
    """Joint count x log10 mass ratio x spectral complexity x cross-domain coupling grid."""
    if max_joints <= min_joints:
        raise ValueError("max_joints must exceed min_joints")
    return BehaviorSpace(
        names=DESCRIPTOR_NAMES,
        lows=(float(min_joints), 0.0, 0.0, 0.0),
        highs=(float(max_joints), 3.0, 1.0, 1.0),
        bins=tuple(int(b) for b in bins),
    )


@dataclass(frozen=True)
class VerificationSeal:
    """HMAC proof-carrying token binding a genome digest to a passed verifier verdict."""

    genome_digest: str
    verdict_digest: str
    mac: str
    issued_at: float


@dataclass
class GateVerdict:
    """Outcome of one strict verification; `seal` is set iff the verifier passed the sample."""

    passed: bool
    genome_digest: str
    summary: str
    failing_checks: Tuple[str, ...]
    warnings: int
    errors: int
    elapsed_s: float
    report: Any = None
    seal: Optional[VerificationSeal] = None
    exception: Optional[str] = None


def _report_field(report: Any, name: str) -> Any:
    """Read a field/property/zero-arg method from a report object or mapping."""
    value = report.get(name) if isinstance(report, Mapping) else getattr(report, name, None)
    if callable(value):
        try:
            value = value()
        except Exception:  # noqa: BLE001
            value = None
    return value


def _report_passed(report: Any) -> bool:
    """Strict pass predicate: only an explicit boolean True counts as verified."""
    if isinstance(report, (bool, np.bool_)):
        return bool(report)
    value = _report_field(report, "passed")
    return bool(value) if isinstance(value, (bool, np.bool_)) else False


def _report_count(report: Any, name: str) -> int:
    """Count of errors/warnings whether exposed as an int or a collection."""
    if isinstance(report, (bool, np.bool_)):
        return 0
    value = _report_field(report, name)
    if value is None:
        return 0
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    try:
        return len(value)
    except TypeError:
        return 0


def _report_failing_checks(report: Any) -> Tuple[str, ...]:
    """Sorted unique names of failed checks."""
    if isinstance(report, (bool, np.bool_)):
        return () if bool(report) else ("verifier_rejected",)
    failures = _report_field(report, "failures")
    names: List[str] = []
    if failures is not None and not isinstance(failures, (str, bytes)):
        try:
            for item in failures:
                if isinstance(item, str):
                    names.append(item)
                elif isinstance(item, Mapping):
                    names.append(str(item.get("name", item)))
                else:
                    names.append(str(getattr(item, "name", item)))
        except TypeError:
            names = []
    return tuple(sorted(set(names)))


def _report_summary(report: Any) -> str:
    """Bounded human-readable report summary."""
    summary = None if isinstance(report, (bool, np.bool_)) else _report_field(report, "summary")
    text = str(summary) if summary is not None else repr(report)
    return text[:2000]


class VerifierGate:
    """Strict formal verification gate; the only minter of seals accepted by the archive."""

    def __init__(self, verify_fn: Callable[[Any], Any], *, key: Optional[bytes] = None, name: str = "custom") -> None:
        if not callable(verify_fn):
            raise TypeError("verify_fn must be callable")
        self._verify_fn = verify_fn
        self._key = bytes(key) if key is not None else secrets.token_bytes(32)
        if len(self._key) < 16:
            raise ValueError("seal key must be at least 16 bytes")
        self.name = str(name)
        self._lock = threading.Lock()
        self.calls = 0
        self.passes = 0
        self.exceptions = 0
        self.total_time_s = 0.0

    @classmethod
    def from_asset_verifier(cls, config: Any = None, *, key: Optional[bytes] = None, **overrides: Any) -> "VerifierGate":
        """Gate backed by `noosura.verifiers.asset_verifier.AssetVerifier.verify`."""
        if AssetVerifier is None:
            raise MapElitesError(f"noosura.verifiers.asset_verifier unavailable: {_VERIFIER_IMPORT_ERROR!r}")
        verifier = AssetVerifier(config, **overrides)
        return cls(verifier.verify, key=key, name="asset_verifier")

    def _mac(self, g_digest: str, v_digest: str) -> str:
        """HMAC-SHA256 over the (genome, verdict, PASS) triple."""
        return hmac.new(self._key, f"{g_digest}|{v_digest}|PASS".encode("utf-8"), hashlib.sha256).hexdigest()

    def evaluate(self, genome: Any, payload: Any) -> GateVerdict:
        """Verify one payload; exceptions are rejections, never passes."""
        g_digest = genome_digest(genome)
        start = time.perf_counter()
        try:
            report = self._verify_fn(payload)
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - start
            with self._lock:
                self.calls += 1
                self.exceptions += 1
                self.total_time_s += elapsed
            return GateVerdict(
                passed=False,
                genome_digest=g_digest,
                summary=f"verifier exception: {type(exc).__name__}: {exc}"[:2000],
                failing_checks=("verifier_exception",),
                warnings=0,
                errors=1,
                elapsed_s=elapsed,
                report=None,
                seal=None,
                exception=repr(exc),
            )
        elapsed = time.perf_counter() - start
        passed = _report_passed(report)
        failing = _report_failing_checks(report)
        if not passed and not failing:
            failing = ("verifier_rejected",)
        summary = _report_summary(report)
        v_digest = hashlib.sha256(f"{passed}|{'|'.join(failing)}|{summary}".encode("utf-8")).hexdigest()
        seal = None
        if passed:
            seal = VerificationSeal(g_digest, v_digest, self._mac(g_digest, v_digest), time.time())
        with self._lock:
            self.calls += 1
            self.passes += int(passed)
            self.total_time_s += elapsed
        return GateVerdict(
            passed=passed,
            genome_digest=g_digest,
            summary=summary,
            failing_checks=failing,
            warnings=_report_count(report, "warnings"),
            errors=_report_count(report, "errors"),
            elapsed_s=elapsed,
            report=report,
            seal=seal,
        )

    def authenticate(self, genome: Any, seal: Optional[VerificationSeal]) -> bool:
        """True iff `seal` was minted by this gate for exactly this genome."""
        if not isinstance(seal, VerificationSeal):
            return False
        if not hmac.compare_digest(genome_digest(genome), seal.genome_digest):
            return False
        return hmac.compare_digest(self._mac(seal.genome_digest, seal.verdict_digest), seal.mac)

    def stats(self) -> Dict[str, float]:
        """Call counts, pass rate and mean latency."""
        with self._lock:
            calls = max(self.calls, 1)
            return {
                "calls": float(self.calls),
                "passes": float(self.passes),
                "exceptions": float(self.exceptions),
                "pass_rate": self.passes / calls,
                "mean_latency_s": self.total_time_s / calls,
            }


@dataclass
class Elite:
    """Verified, sealed occupant of one behavioural niche."""

    genome: np.ndarray
    descriptor: np.ndarray
    cell: Tuple[int, ...]
    difficulty: float
    seal: VerificationSeal
    summary: str
    generation: int
    emitter: str
    payload: Any = None


@dataclass(frozen=True)
class InsertOutcome:
    """Result of an archive insertion attempt."""

    status: str
    cell: Tuple[int, ...]
    qd_delta: float
    previous_difficulty: Optional[float] = None

    @property
    def accepted(self) -> bool:
        """True when the candidate now occupies its niche."""
        return self.status in (STATUS_NEW, STATUS_IMPROVED)


class MAPElitesArchive:
    """Grid archive keeping strictly the highest-difficulty verified elite per behavioural niche."""

    def __init__(
        self,
        behavior_space: BehaviorSpace,
        *,
        authenticator: Callable[[np.ndarray, Optional[VerificationSeal]], bool],
        keep_payloads: bool = False,
        tie_tolerance: float = 1e-12,
    ) -> None:
        self.behavior_space = behavior_space
        self._authenticator = authenticator
        self.keep_payloads = bool(keep_payloads)
        self.tie_tolerance = float(tie_tolerance)
        self._elites: Dict[int, Elite] = {}
        self._lock = threading.RLock()
        self._version = 0
        self._cache_version = -1
        self._cache_elites: List[Elite] = []
        self._cache_genomes: Optional[np.ndarray] = None
        self.insertions = 0
        self.improvements = 0
        self.dominated = 0
        self.unverified_rejections = 0
        self.dropped_on_load = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._elites)

    @property
    def coverage(self) -> float:
        """Fraction of niches holding an elite."""
        return len(self) / float(self.behavior_space.num_cells)

    @property
    def qd_score(self) -> float:
        """Sum of elite difficulties (quality-diversity score)."""
        with self._lock:
            return float(sum(e.difficulty for e in self._elites.values()))

    def get(self, cell: Sequence[int]) -> Optional[Elite]:
        """Elite occupying `cell`, if any."""
        with self._lock:
            return self._elites.get(self.behavior_space.flat_index(cell))

    def _snapshot(self) -> Tuple[List[Elite], Optional[np.ndarray]]:
        """Cached (elites ordered by flat index, stacked genomes)."""
        with self._lock:
            if self._cache_version != self._version:
                keys = sorted(self._elites)
                self._cache_elites = [self._elites[k] for k in keys]
                self._cache_genomes = np.stack([e.genome for e in self._cache_elites]) if keys else None
                self._cache_version = self._version
            return list(self._cache_elites), self._cache_genomes

    def elites(self) -> List[Elite]:
        """All elites ordered by flat niche index."""
        return self._snapshot()[0]

    def try_insert(
        self,
        genome: Any,
        descriptor: Any,
        difficulty: float,
        seal: Optional[VerificationSeal],
        *,
        summary: str = "",
        generation: int = 0,
        emitter: str = "",
        payload: Any = None,
    ) -> InsertOutcome:
        """Insert a sealed sample; raises UnverifiedSampleError for any unsealed or forged sample."""
        g = np.array(genome, dtype=np.float64).reshape(-1)
        d = np.array(descriptor, dtype=np.float64).reshape(-1)
        diff = float(difficulty)
        if not self._authenticator(g, seal):
            with self._lock:
                self.unverified_rejections += 1
            raise UnverifiedSampleError(f"sample {genome_digest(g)[:16]} carries no valid verifier seal")
        if not (math.isfinite(diff) and np.all(np.isfinite(g)) and np.all(np.isfinite(d))):
            raise ValueError("elite genome/descriptor/difficulty must be finite")
        cell = self.behavior_space.cell_index(d)
        key = self.behavior_space.flat_index(cell)
        with self._lock:
            incumbent = self._elites.get(key)
            previous = None if incumbent is None else incumbent.difficulty
            if incumbent is None:
                status, delta = STATUS_NEW, diff
            elif diff > incumbent.difficulty + self.tie_tolerance:
                status, delta = STATUS_IMPROVED, diff - incumbent.difficulty
            else:
                self.dominated += 1
                return InsertOutcome(STATUS_DOMINATED, cell, 0.0, previous)
            self._elites[key] = Elite(
                genome=g,
                descriptor=d,
                cell=cell,
                difficulty=diff,
                seal=seal,
                summary=str(summary),
                generation=int(generation),
                emitter=str(emitter),
                payload=payload if self.keep_payloads else None,
            )
            self._version += 1
            if status == STATUS_NEW:
                self.insertions += 1
            else:
                self.improvements += 1
        return InsertOutcome(status, cell, float(delta), previous)

    def sample(self, n: int, rng: np.random.Generator, *, temperature: float = 0.0) -> List[Elite]:
        """Draw elites uniformly (temperature <= 0) or by softmax(difficulty / temperature)."""
        elites, _ = self._snapshot()
        if not elites or int(n) <= 0:
            return []
        if temperature <= 0.0:
            idx = rng.integers(0, len(elites), size=int(n))
        else:
            scores = np.asarray([e.difficulty for e in elites], dtype=np.float64) / float(temperature)
            scores -= scores.max()
            probs = np.exp(scores)
            probs /= probs.sum()
            idx = rng.choice(len(elites), size=int(n), p=probs)
        return [elites[int(i)] for i in idx]

    def nearest(self, genome: Any, k: int = 1) -> List[Elite]:
        """The k elites closest to `genome` in genome space."""
        elites, genomes = self._snapshot()
        if genomes is None or int(k) <= 0:
            return []
        g = np.asarray(genome, dtype=np.float64).reshape(1, -1)
        dist = np.sum((genomes - g) ** 2, axis=1)
        order = np.argsort(dist, kind="stable")[: int(k)]
        return [elites[int(i)] for i in order]

    def genome_matrix(self) -> np.ndarray:
        """[N, D] elite genomes."""
        _, genomes = self._snapshot()
        return np.zeros((0, 0), dtype=np.float64) if genomes is None else genomes.copy()

    def descriptor_matrix(self) -> np.ndarray:
        """[N, K] elite descriptors."""
        elites, _ = self._snapshot()
        if not elites:
            return np.zeros((0, self.behavior_space.dim), dtype=np.float64)
        return np.stack([e.descriptor for e in elites])

    def stats(self) -> Dict[str, float]:
        """Size, coverage, QD-score and counters."""
        elites, _ = self._snapshot()
        diffs = np.asarray([e.difficulty for e in elites], dtype=np.float64)
        return {
            "size": float(len(elites)),
            "num_cells": float(self.behavior_space.num_cells),
            "coverage": len(elites) / float(self.behavior_space.num_cells),
            "qd_score": float(diffs.sum()) if diffs.size else 0.0,
            "max_difficulty": float(diffs.max()) if diffs.size else 0.0,
            "mean_difficulty": float(diffs.mean()) if diffs.size else 0.0,
            "insertions": float(self.insertions),
            "improvements": float(self.improvements),
            "dominated": float(self.dominated),
            "unverified_rejections": float(self.unverified_rejections),
        }

    def save(self, path: Any) -> str:
        """Persist elites and seals (not payloads) to a compressed .npz; returns the written path."""
        elites, genomes = self._snapshot()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "names": list(self.behavior_space.names),
            "lows": list(self.behavior_space.lows),
            "highs": list(self.behavior_space.highs),
            "bins": list(self.behavior_space.bins),
        }
        arrays: Dict[str, np.ndarray] = {
            "genomes": np.zeros((0, 0), dtype=np.float64) if genomes is None else genomes,
            "descriptors": self.descriptor_matrix(),
            "difficulties": np.asarray([e.difficulty for e in elites], dtype=np.float64),
            "generations": np.asarray([e.generation for e in elites], dtype=np.int64),
            "emitters": np.asarray([e.emitter for e in elites], dtype=str),
            "summaries": np.asarray([e.summary for e in elites], dtype=str),
            "seal_genome": np.asarray([e.seal.genome_digest for e in elites], dtype=str),
            "seal_verdict": np.asarray([e.seal.verdict_digest for e in elites], dtype=str),
            "seal_mac": np.asarray([e.seal.mac for e in elites], dtype=str),
            "seal_issued": np.asarray([e.seal.issued_at for e in elites], dtype=np.float64),
            "meta": np.asarray(json.dumps(meta)),
        }
        np.savez_compressed(str(target), **arrays)
        return str(target) if str(target).endswith(".npz") else str(target) + ".npz"

    @classmethod
    def load(
        cls,
        path: Any,
        behavior_space: BehaviorSpace,
        *,
        authenticator: Callable[[np.ndarray, Optional[VerificationSeal]], bool],
        keep_payloads: bool = False,
    ) -> "MAPElitesArchive":
        """Restore an archive, re-authenticating every seal and dropping any that fail."""
        archive = cls(behavior_space, authenticator=authenticator, keep_payloads=keep_payloads)
        with np.load(str(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if tuple(meta["names"]) != tuple(behavior_space.names):
                raise MapElitesError(f"archive behaviour axes {meta['names']} != {list(behavior_space.names)}")
            genomes = np.asarray(data["genomes"], dtype=np.float64)
            descriptors = np.asarray(data["descriptors"], dtype=np.float64)
            difficulties = np.asarray(data["difficulties"], dtype=np.float64)
            generations = np.asarray(data["generations"], dtype=np.int64)
            emitters = [str(s) for s in data["emitters"]]
            summaries = [str(s) for s in data["summaries"]]
            seal_genome = [str(s) for s in data["seal_genome"]]
            seal_verdict = [str(s) for s in data["seal_verdict"]]
            seal_mac = [str(s) for s in data["seal_mac"]]
            seal_issued = np.asarray(data["seal_issued"], dtype=np.float64)
        for i in range(difficulties.shape[0]):
            seal = VerificationSeal(seal_genome[i], seal_verdict[i], seal_mac[i], float(seal_issued[i]))
            try:
                archive.try_insert(
                    genomes[i],
                    descriptors[i],
                    float(difficulties[i]),
                    seal,
                    summary=summaries[i],
                    generation=int(generations[i]),
                    emitter=emitters[i],
                )
            except (UnverifiedSampleError, ValueError):
                archive.dropped_on_load += 1
        return archive


KIND_BISECT = "bisect"
KIND_BOUNDARY = "boundary_jitter"
KIND_AXIS_FLIP = "axis_flip"
KIND_LOCAL = "local"

SOURCE_VERIFIER = "verifier"
SOURCE_MODEL = "model"
SOURCE_GENERATOR = "generator"
SOURCE_COUNTERFACTUAL = "counterfactual"


@dataclass(eq=False)
class FailureRecord:
    """Captured verifier rejection or model failure with its anchor->failure bisection bracket."""

    failure_id: int
    genome: np.ndarray
    source: str
    severity: float
    failing_checks: Tuple[str, ...]
    generation: int
    digest: str
    anchor: Optional[np.ndarray] = None
    t_pass: float = 0.0
    t_fail: float = 1.0
    probes: int = 0
    resolved: bool = False
    hits: int = 1
    counterfactuals_verified: int = 0
    axis_repairs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    @property
    def bracket_width(self) -> float:
        """Width of the [t_pass, t_fail] boundary bracket along the anchor->failure segment."""
        return float(self.t_fail - self.t_pass)

    def point(self, t: float) -> np.ndarray:
        """Genome at parameter t on the segment anchor (t=0, verified) -> failure (t=1, rejected)."""
        if self.anchor is None:
            return self.genome.copy()
        return np.clip(self.anchor + float(t) * (self.genome - self.anchor), 0.0, 1.0)


@dataclass(eq=False)
class CounterfactualProposal:
    """A counterfactual probe genome tied to the failure it interrogates."""

    genome: np.ndarray
    failure_id: int
    kind: str
    t: float = float("nan")
    axis: int = -1


class CounterfactualFailureMiner:
    """Captures failures and proposes counterfactual probes that localise and straddle failure boundaries."""

    def __init__(
        self,
        dim: int,
        *,
        capacity: int = 4096,
        bisect_tolerance: float = 1.0 / 64.0,
        max_probes: int = 12,
        local_sigma: float = 0.04,
        boundary_sigma: float = 0.02,
        axis_flip_fraction: float = 0.3,
        recency_halflife: float = 50.0,
        child_decay: float = 0.5,
        min_severity: float = 0.05,
        nonfinite_severity: float = 4.0,
    ) -> None:
        if int(dim) <= 0 or int(capacity) <= 0:
            raise ValueError("dim and capacity must be positive")
        self.dim = int(dim)
        self.capacity = int(capacity)
        self.bisect_tolerance = float(bisect_tolerance)
        self.max_probes = int(max_probes)
        self.local_sigma = float(local_sigma)
        self.boundary_sigma = float(boundary_sigma)
        self.axis_flip_fraction = float(axis_flip_fraction)
        self.recency_halflife = max(float(recency_halflife), _EPS)
        self.child_decay = float(child_decay)
        self.min_severity = float(min_severity)
        self.nonfinite_severity = float(nonfinite_severity)
        self._records: Dict[int, FailureRecord] = {}
        self._by_digest: Dict[str, int] = {}
        self._next_id = 0
        self._lock = threading.RLock()
        self.axis_repair_counts = np.zeros(self.dim, dtype=np.float64)
        self.axis_trials = np.zeros(self.dim, dtype=np.float64)
        self.check_histogram: Dict[str, int] = {}
        self.source_counts: Dict[str, int] = {}
        self.total_recorded = 0
        self.evicted = 0
        self.proposed = 0
        self.verified_counterfactuals = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def _priority(self, rec: FailureRecord, generation: int) -> float:
        """Severity x recency decay x unresolved bonus x recurrence bonus."""
        age = max(int(generation) - rec.generation, 0)
        decay = 0.5 ** (age / self.recency_halflife)
        unresolved = 1.0 if not rec.resolved else 0.5
        return float(rec.severity * decay * unresolved * (1.0 + 0.1 * min(rec.hits, 10)))

    def _evict(self, generation: int) -> None:
        """Drop lowest-priority records beyond capacity (lock held by caller)."""
        while len(self._records) > self.capacity:
            victim = min(self._records.values(), key=lambda r: (self._priority(r, generation), -r.failure_id))
            del self._records[victim.failure_id]
            self._by_digest.pop(victim.digest, None)
            self.evicted += 1

    def record_failure(
        self,
        genome: Any,
        *,
        source: str = SOURCE_VERIFIER,
        severity: float = 1.0,
        failing_checks: Sequence[str] = (),
        generation: int = 0,
    ) -> int:
        """Capture a failure genome; duplicates merge (max severity, union of checks). Returns failure id."""
        g = np.clip(np.array(genome, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if g.shape[0] != self.dim:
            raise ValueError(f"failure genome has {g.shape[0]} entries, expected {self.dim}")
        sev = float(severity)
        if not math.isfinite(sev):
            sev = self.nonfinite_severity
        sev = max(sev, self.min_severity)
        checks = tuple(sorted({str(c) for c in failing_checks}))
        digest = genome_digest(g)
        with self._lock:
            self.total_recorded += 1
            self.source_counts[str(source)] = self.source_counts.get(str(source), 0) + 1
            for c in checks:
                self.check_histogram[c] = self.check_histogram.get(c, 0) + 1
            existing = self._by_digest.get(digest)
            if existing is not None and existing in self._records:
                rec = self._records[existing]
                rec.severity = max(rec.severity, sev)
                rec.hits += 1
                rec.generation = max(rec.generation, int(generation))
                rec.failing_checks = tuple(sorted(set(rec.failing_checks) | set(checks)))
                return existing
            fid = self._next_id
            self._next_id += 1
            self._records[fid] = FailureRecord(
                failure_id=fid,
                genome=g,
                source=str(source),
                severity=sev,
                failing_checks=checks,
                generation=int(generation),
                digest=digest,
                axis_repairs=np.zeros(self.dim, dtype=np.float64),
            )
            self._by_digest[digest] = fid
            self._evict(int(generation))
            return fid

    def record_model_failures(
        self, genomes: Any, losses: Any, *, threshold: float, generation: int = 0
    ) -> List[int]:
        """Capture training-time model failures (loss > threshold or non-finite) as mining targets."""
        G = np.atleast_2d(np.asarray(genomes, dtype=np.float64))
        L = np.asarray(losses, dtype=np.float64).reshape(-1)
        if G.shape[0] != L.shape[0]:
            raise ValueError("genomes and losses must have the same length")
        thr = max(float(threshold), _EPS)
        ids: List[int] = []
        for g, loss in zip(G, L):
            if not math.isfinite(float(loss)):
                ids.append(
                    self.record_failure(
                        g, source=SOURCE_MODEL, severity=self.nonfinite_severity,
                        failing_checks=("model_nonfinite",), generation=generation,
                    )
                )
            elif float(loss) > thr:
                ids.append(
                    self.record_failure(
                        g, source=SOURCE_MODEL, severity=float(loss) / thr,
                        failing_checks=("model_loss",), generation=generation,
                    )
                )
        return ids

    def attach_anchors(self, archive: MAPElitesArchive) -> int:
        """Pair each unanchored verifier failure with its nearest verified elite; returns #attached."""
        with self._lock:
            pending = [r for r in self._records.values() if r.anchor is None and r.source != SOURCE_MODEL]
        attached = 0
        for rec in pending:
            near = archive.nearest(rec.genome, 1)
            if not near:
                break
            anchor = near[0].genome
            with self._lock:
                if rec.anchor is not None:
                    continue
                if float(np.max(np.abs(anchor - rec.genome))) < 1e-12:
                    rec.resolved = True
                    continue
                rec.anchor = anchor.copy()
                rec.t_pass, rec.t_fail, rec.probes, rec.resolved = 0.0, 1.0, 0, False
                attached += 1
        return attached

    def propose(self, n: int, rng: np.random.Generator, *, generation: int = 0) -> List[CounterfactualProposal]:
        """Priority-sampled counterfactual probes: bisection, boundary jitter, single-axis flips, local moves."""
        n = int(n)
        with self._lock:
            recs = list(self._records.values())
        if not recs or n <= 0:
            return []
        pr = np.asarray([self._priority(r, generation) for r in recs], dtype=np.float64)
        total = float(pr.sum())
        probs = pr / total if total > 0.0 and math.isfinite(total) else np.full(len(recs), 1.0 / len(recs))
        picks = rng.choice(len(recs), size=n, p=probs)
        pending_bisect: set = set()
        proposals: List[CounterfactualProposal] = []
        for i in picks:
            rec = recs[int(i)]
            with self._lock:
                anchor = None if rec.anchor is None else rec.anchor.copy()
                t_pass, t_fail, resolved = rec.t_pass, rec.t_fail, rec.resolved
            if rec.source == SOURCE_MODEL or anchor is None:
                g = reflect_unit(rec.genome + rng.standard_normal(self.dim) * self.local_sigma)
                proposals.append(CounterfactualProposal(g, rec.failure_id, KIND_LOCAL))
                continue
            direction = rec.genome - anchor
            if not resolved and rec.failure_id not in pending_bisect:
                pending_bisect.add(rec.failure_id)
                t = 0.5 * (t_pass + t_fail)
                g = np.clip(anchor + t * direction, 0.0, 1.0)
                proposals.append(CounterfactualProposal(g, rec.failure_id, KIND_BISECT, t=t))
                continue
            differing = np.flatnonzero(np.abs(direction) > 1e-9)
            if differing.size > 0 and rng.random() < self.axis_flip_fraction:
                axis = int(rng.choice(differing))
                g = rec.genome.copy()
                g[axis] = anchor[axis]
                proposals.append(CounterfactualProposal(g, rec.failure_id, KIND_AXIS_FLIP, axis=axis))
                continue
            norm = float(np.linalg.norm(direction))
            unit = direction / max(norm, _EPS)
            width = max(t_fail - t_pass, self.bisect_tolerance)
            t = float(np.clip(0.5 * (t_pass + t_fail) + rng.uniform(-1.0, 1.0) * width, 0.0, 1.0))
            noise = rng.standard_normal(self.dim) * self.boundary_sigma
            noise -= float(noise @ unit) * unit
            g = reflect_unit(anchor + t * direction + noise)
            proposals.append(CounterfactualProposal(g, rec.failure_id, KIND_BOUNDARY, t=t))
        with self._lock:
            self.proposed += len(proposals)
        return proposals

    def observe(
        self,
        proposal: CounterfactualProposal,
        passed: bool,
        *,
        failing_checks: Sequence[str] = (),
        generation: int = 0,
    ) -> None:
        """Fold a probe verdict back: tighten brackets, credit repairing axes, spawn child failures."""
        spawn_severity = 0.0
        with self._lock:
            if passed:
                self.verified_counterfactuals += 1
            rec = self._records.get(proposal.failure_id)
            if rec is None:
                return
            if passed:
                rec.counterfactuals_verified += 1
            if proposal.kind == KIND_BISECT and rec.anchor is not None:
                if passed:
                    rec.t_pass = max(rec.t_pass, float(proposal.t))
                else:
                    rec.t_fail = min(rec.t_fail, float(proposal.t))
                rec.probes += 1
                if rec.bracket_width <= self.bisect_tolerance or rec.probes >= self.max_probes:
                    rec.resolved = True
            elif proposal.kind == KIND_AXIS_FLIP and 0 <= proposal.axis < self.dim:
                self.axis_trials[proposal.axis] += 1.0
                if passed:
                    self.axis_repair_counts[proposal.axis] += 1.0
                    rec.axis_repairs[proposal.axis] += 1.0
            elif proposal.kind == KIND_LOCAL and passed and rec.anchor is None and rec.source != SOURCE_MODEL:
                rec.anchor = np.array(proposal.genome, dtype=np.float64).reshape(-1)
                rec.t_pass, rec.t_fail, rec.probes, rec.resolved = 0.0, 1.0, 0, False
            if not passed and proposal.kind in (KIND_BOUNDARY, KIND_LOCAL):
                spawn_severity = rec.severity * self.child_decay
        if spawn_severity >= self.min_severity:
            self.record_failure(
                proposal.genome,
                source=SOURCE_COUNTERFACTUAL,
                severity=spawn_severity,
                failing_checks=failing_checks,
                generation=generation,
            )

    def failures(self) -> List[FailureRecord]:
        """Snapshot of live failure records ordered by id."""
        with self._lock:
            return [self._records[k] for k in sorted(self._records)]

    def has_targets(self) -> bool:
        """True when at least one failure is available for counterfactual probing."""
        return len(self) > 0

    def boundary_points(self) -> np.ndarray:
        """[R, D] verified-side boundary estimates of all anchored failures."""
        with self._lock:
            pts = [r.point(r.t_pass) for r in self._records.values() if r.anchor is not None]
        return np.stack(pts) if pts else np.zeros((0, self.dim), dtype=np.float64)

    def axis_sensitivity(self) -> np.ndarray:
        """Per-genome-axis repair rate of single-axis counterfactual flips."""
        with self._lock:
            return self.axis_repair_counts / np.maximum(self.axis_trials, 1.0)

    def stats(self) -> Dict[str, Any]:
        """Failure-buffer statistics."""
        with self._lock:
            recs = list(self._records.values())
            anchored = [r for r in recs if r.anchor is not None]
            top = sorted(self.check_histogram.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            return {
                "active": len(recs),
                "anchored": len(anchored),
                "resolved": sum(1 for r in recs if r.resolved),
                "mean_bracket_width": float(np.mean([r.bracket_width for r in anchored])) if anchored else 1.0,
                "total_recorded": self.total_recorded,
                "evicted": self.evicted,
                "proposed": self.proposed,
                "verified_counterfactuals": self.verified_counterfactuals,
                "sources": dict(self.source_counts),
                "top_failing_checks": dict(top),
            }


@runtime_checkable
class CandidateGenerator(Protocol):
    """Decodes unit-cube genomes into verifiable payloads and measures their behaviour descriptors."""

    parameter_space: ParameterSpace

    def decode(self, genome: np.ndarray) -> Any:
        """Deterministically build a verifiable payload from a genome."""

    def describe(self, genome: np.ndarray, payload: Any) -> np.ndarray:
        """Behaviour descriptor vector of a decoded payload."""


@dataclass(frozen=True)
class RigGeneratorConfig:
    """Procedural rig generator settings."""

    archetype: str = "monster"
    min_joints: int = 4
    max_joints: int = 64
    animation_frames: int = 32
    animation_fps: float = 360.0
    emit_dynamics: bool = True
    density: float = 1000.0
    name_prefix: str = "qd_rig"


@dataclass(eq=False)
class ProceduralRig:
    """Closed-prism skinned skeleton with damped rigid-spin dynamics traces."""

    name: str
    params: Dict[str, float]
    seed: int
    vertices: np.ndarray
    faces: np.ndarray
    joint_names: List[str]
    joint_parents: np.ndarray
    joint_mask: np.ndarray
    joint_rotations: np.ndarray
    bone_heads: np.ndarray
    bone_tails: np.ndarray
    skin_indices: np.ndarray
    skin_weights: np.ndarray
    joint_masses: np.ndarray
    fps: Optional[float] = None
    timestamps: Optional[np.ndarray] = None
    animation_positions: Optional[np.ndarray] = None
    energy_trace: Optional[np.ndarray] = None
    momentum_trace: Optional[np.ndarray] = None
    lyapunov_trace: Optional[np.ndarray] = None

    def bundle_fields(self, archetype: str) -> Dict[str, Any]:
        """Keyword arguments for `AssetBundle` (optional dynamics omitted when absent)."""
        out: Dict[str, Any] = {
            "name": self.name,
            "archetype": str(archetype),
            "vertices": self.vertices,
            "faces": self.faces,
            "joint_names": list(self.joint_names),
            "joint_parents": self.joint_parents,
            "joint_mask": self.joint_mask,
            "joint_rotations": self.joint_rotations,
            "bone_heads": self.bone_heads,
            "bone_tails": self.bone_tails,
            "skin_indices": self.skin_indices,
            "skin_weights": self.skin_weights,
            "joint_masses": self.joint_masses,
            "metadata": {"generator": "procedural_rig", "seed": int(self.seed), "params": dict(self.params)},
        }
        if self.animation_positions is not None:
            out["fps"] = float(self.fps) if self.fps is not None else None
            out["timestamps"] = self.timestamps
            out["animation_positions"] = self.animation_positions
            out["energy_trace"] = self.energy_trace
            out["momentum_trace"] = self.momentum_trace
            out["lyapunov_trace"] = self.lyapunov_trace
        return out

    def to_bundle(self, archetype: str) -> Any:
        """Materialise as `noosura.verifiers.asset_verifier.AssetBundle`."""
        if AssetBundle is None:
            raise MapElitesError(f"noosura.verifiers.asset_verifier unavailable: {_VERIFIER_IMPORT_ERROR!r}")
        kwargs = self.bundle_fields(archetype)
        if dataclasses.is_dataclass(AssetBundle):
            allowed = {f.name for f in dataclasses.fields(AssetBundle) if f.init}
            kwargs = {k: v for k, v in kwargs.items() if k in allowed}
        return AssetBundle(**kwargs)


def _orthonormal_frame(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unit (u, v) with u x v = d for unit d."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(float(d[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, helper)
    u /= max(float(np.linalg.norm(u)), _EPS)
    v = np.cross(d, u)
    return u, v


def _rodrigues(vec: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotate `vec` about unit `axis` by `angle` radians."""
    c, s = math.cos(angle), math.sin(angle)
    return vec * c + np.cross(axis, vec) * s + axis * float(axis @ vec) * (1.0 - c)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc unit wxyz quaternion rotating unit `a` onto unit `b`."""
    dot = float(a @ b)
    if dot < -1.0 + 1e-9:
        u, _ = _orthonormal_frame(a)
        return np.array([0.0, u[0], u[1], u[2]], dtype=np.float64)
    c = np.cross(a, b)
    q = np.array([1.0 + dot, c[0], c[1], c[2]], dtype=np.float64)
    return q / float(np.linalg.norm(q))


def _pad_influences(used: Sequence[int], num_joints: int) -> List[int]:
    """Four distinct joint indices: `used` first, then the smallest unused indices."""
    out = [int(u) for u in used]
    candidate = 0
    while len(out) < 4:
        if candidate not in out:
            out.append(candidate)
        candidate += 1
    if max(out) >= num_joints:
        raise ValueError("not enough joints for four distinct influences")
    return out


def build_procedural_rig(
    params: Mapping[str, float], *, seed: int, config: Optional[RigGeneratorConfig] = None, name: str = "qd_rig"
) -> ProceduralRig:
    """Deterministic articulated rig: random tree skeleton, closed prism per bone, blended skin, mass field, dynamics."""
    cfg = config or RigGeneratorConfig()
    rng = np.random.default_rng(int(seed))
    J = int(min(max(int(round(float(params["joint_count"]))), cfg.min_joints, 4), cfg.max_joints))
    branching = float(params["branching"])
    bone_length = float(params["bone_length"])
    jitter = float(params["length_jitter"])
    curl = float(params["curl"])
    S = max(int(round(float(params["ring_segments"]))), 3)

    parents = np.full(J, -1, dtype=np.int64)
    for j in range(1, J):
        parents[j] = int(rng.integers(0, j)) if (j > 1 and rng.random() < branching) else j - 1

    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    lengths = np.clip(bone_length * np.exp(jitter * rng.standard_normal(J)), 0.25 * bone_length, 4.0 * bone_length)
    dirs = np.zeros((J, 3), dtype=np.float64)
    heads = np.zeros((J, 3), dtype=np.float64)
    tails = np.zeros((J, 3), dtype=np.float64)
    dirs[0] = up
    tails[0] = lengths[0] * up
    for j in range(1, J):
        p = int(parents[j])
        base = dirs[p]
        u, v = _orthonormal_frame(base)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        axis = math.cos(phi) * u + math.sin(phi) * v
        angle = curl * (0.5 + 0.5 * rng.random()) * (1.5 if p != j - 1 else 1.0)
        d = _rodrigues(base, axis, angle)
        dirs[j] = d / max(float(np.linalg.norm(d)), _EPS)
        heads[j] = tails[p]
        tails[j] = heads[j] + lengths[j] * dirs[j]

    radii = float(params["radius_scale"]) * lengths
    theta = 2.0 * math.pi * np.arange(S, dtype=np.float64) / S
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    per = 2 * S + 2
    k = np.arange(S, dtype=np.int64)
    k1 = (k + 1) % S
    local_faces = np.concatenate(
        [
            np.stack([k, k1, S + k1], axis=1),
            np.stack([k, S + k1, S + k], axis=1),
            np.stack([np.full(S, 2 * S, dtype=np.int64), k1, k], axis=1),
            np.stack([np.full(S, 2 * S + 1, dtype=np.int64), S + k, S + k1], axis=1),
        ],
        axis=0,
    )
    vertices = np.zeros((J * per, 3), dtype=np.float64)
    faces = np.zeros((J * 4 * S, 3), dtype=np.int64)
    skin_idx = np.zeros((J * per, 4), dtype=np.int64)
    skin_w = np.zeros((J * per, 4), dtype=np.float64)
    head_local = np.concatenate([np.arange(S), [2 * S]]).astype(np.int64)
    tail_local = np.concatenate([np.arange(S, 2 * S), [2 * S + 1]]).astype(np.int64)
    for j in range(J):
        off = j * per
        u, v = _orthonormal_frame(dirs[j])
        ring = cos_t[:, None] * u[None, :] + sin_t[:, None] * v[None, :]
        vertices[off : off + S] = heads[j] + radii[j] * ring
        vertices[off + S : off + 2 * S] = tails[j] + radii[j] * ring
        vertices[off + 2 * S] = heads[j]
        vertices[off + 2 * S + 1] = tails[j]
        faces[j * 4 * S : (j + 1) * 4 * S] = local_faces + off
        p = int(parents[j])
        if p >= 0:
            skin_idx[off + head_local] = _pad_influences([j, p], J)
            skin_w[off + head_local] = [0.5, 0.5, 0.0, 0.0]
        else:
            skin_idx[off + head_local] = _pad_influences([j], J)
            skin_w[off + head_local] = [1.0, 0.0, 0.0, 0.0]
        skin_idx[off + tail_local] = _pad_influences([j], J)
        skin_w[off + tail_local] = [1.0, 0.0, 0.0, 0.0]

    twist = float(params["pose_twist"])
    rotations = np.zeros((J, 4), dtype=np.float64)
    for j in range(J):
        q = _quat_from_to(up, dirs[j])
        phi = twist * rng.uniform(-1.0, 1.0)
        qt = np.array([math.cos(0.5 * phi), *(math.sin(0.5 * phi) * dirs[j])], dtype=np.float64)
        q = _quat_mul(qt, q)
        q /= float(np.linalg.norm(q))
        rotations[j] = -q if q[0] < 0.0 else q

    volumes = math.pi * radii**2 * lengths
    kappa = float(params["mass_volume_coupling"])
    log_rand = rng.random(J) * float(params["mass_log10_ratio"]) * math.log(10.0)
    log_vol = np.log(volumes / volumes.mean())
    log_m = (1.0 - kappa) * log_rand + kappa * log_vol
    masses = cfg.density * float(volumes.mean()) * np.exp(log_m - log_m.mean())

    rig = ProceduralRig(
        name=str(name),
        params={k_: float(v_) for k_, v_ in params.items()},
        seed=int(seed),
        vertices=vertices,
        faces=faces,
        joint_names=[f"joint_{j:03d}" for j in range(J)],
        joint_parents=parents,
        joint_mask=np.ones(J, dtype=bool),
        joint_rotations=rotations,
        bone_heads=heads,
        bone_tails=tails,
        skin_indices=skin_idx,
        skin_weights=skin_w,
        joint_masses=masses,
    )
    if cfg.emit_dynamics:
        T = max(int(cfg.animation_frames), 2)
        fps = float(cfg.animation_fps)
        t = np.arange(T, dtype=np.float64) / fps
        omega0 = float(params["angular_speed"])
        gamma = float(params["damping"])
        if gamma > 1e-9:
            angle_t = omega0 / gamma * (1.0 - np.exp(-gamma * t))
            omega_t = omega0 * np.exp(-gamma * t)
        else:
            angle_t = omega0 * t
            omega_t = np.full(T, omega0, dtype=np.float64)
        com = (masses[:, None] * heads).sum(axis=0) / masses.sum()
        rx = heads[:, 0] - com[0]
        rz = heads[:, 2] - com[2]
        c, s = np.cos(angle_t)[:, None], np.sin(angle_t)[:, None]
        anim = np.empty((T, J, 3), dtype=np.float64)
        anim[:, :, 0] = com[0] + c * rx[None, :] + s * rz[None, :]
        anim[:, :, 1] = heads[None, :, 1]
        anim[:, :, 2] = com[2] - s * rx[None, :] + c * rz[None, :]
        vel_x = omega_t[:, None] * (-s * rx[None, :] + c * rz[None, :])
        vel_z = omega_t[:, None] * (-c * rx[None, :] - s * rz[None, :])
        inertia = float((masses * (rx**2 + rz**2)).sum())
        energy = 0.5 * inertia * omega_t**2
        momentum = np.stack(
            [(masses[None, :] * vel_x).sum(axis=1), np.zeros(T), (masses[None, :] * vel_z).sum(axis=1)], axis=1
        )
        rig.fps = fps
        rig.timestamps = t
        rig.animation_positions = anim
        rig.energy_trace = energy
        rig.momentum_trace = momentum
        rig.lyapunov_trace = energy.copy()
    return rig


def _asset_attr(obj: Any, name: str) -> Optional[np.ndarray]:
    """Fetch an array-like attribute (NumPy or torch) from an asset object or mapping."""
    value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    try:
        return np.asarray(value)
    except Exception:  # noqa: BLE001
        return None


def _spectral_complexity(parents: np.ndarray, lengths: Optional[np.ndarray], bins: int = 8) -> float:
    """Normalised histogram entropy of the length-weighted skeleton Laplacian spectrum."""
    J = int(parents.shape[0])
    if J < 3:
        return 0.0
    W = np.zeros((J, J), dtype=np.float64)
    for c, p in enumerate(parents.astype(np.int64)):
        if 0 <= p < J and p != c:
            w = 1.0 / max(float(lengths[c]), 1e-9) if lengths is not None else 1.0
            W[c, p] = W[p, c] = max(W[c, p], w)
    L = np.diag(W.sum(axis=1)) - W
    lam = np.linalg.eigvalsh(L)
    lam_max = float(lam.max())
    if lam_max <= _EPS:
        return 0.0
    nz = lam[lam > 1e-9 * lam_max] / lam_max
    if nz.size < 2:
        return 0.0
    hist, _ = np.histogram(nz, bins=int(bins), range=(0.0, 1.0 + 1e-12))
    p = hist[hist > 0].astype(np.float64) / float(hist.sum())
    entropy = float(-(p * np.log(p)).sum())
    return float(np.clip(entropy / math.log(min(int(bins), int(nz.size))), 0.0, 1.0))


def _cross_domain_coupling(
    vertices: Optional[np.ndarray],
    skin_idx: Optional[np.ndarray],
    skin_w: Optional[np.ndarray],
    heads: Optional[np.ndarray],
    tails: Optional[np.ndarray],
    masses: Optional[np.ndarray],
) -> float:
    """Positive correlation between log joint mass and log skinned geometric volume proxy."""
    if any(x is None for x in (vertices, skin_idx, skin_w, heads, tails, masses)):
        return 0.0
    V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    idx = np.asarray(skin_idx, dtype=np.int64)
    w = np.asarray(skin_w, dtype=np.float64)
    H = np.asarray(heads, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(tails, dtype=np.float64).reshape(-1, 3)
    m = np.asarray(masses, dtype=np.float64).reshape(-1)
    J = m.shape[0]
    if J < 3 or H.shape[0] != J or T.shape[0] != J or idx.shape != w.shape or idx.ndim != 2 or idx.shape[0] != V.shape[0]:
        return 0.0
    valid = (idx >= 0) & (idx < J) & (w > 0.0)
    vi, ki = np.nonzero(valid)
    if vi.size == 0:
        return 0.0
    j = idx[vi, ki]
    ww = w[vi, ki]
    a = H[j]
    ab = T[j] - a
    t = np.clip(((V[vi] - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), _EPS), 0.0, 1.0)
    d2 = ((V[vi] - (a + t[:, None] * ab)) ** 2).sum(axis=1)
    num = np.bincount(j, weights=ww * d2, minlength=J)
    den = np.bincount(j, weights=ww, minlength=J)
    lens = np.linalg.norm(T - H, axis=1)
    ok = (den > 0.0) & (num > 0.0) & (lens > 0.0) & (m > 0.0) & np.isfinite(m)
    if int(ok.sum()) < 3:
        return 0.0
    g = np.log(lens[ok] * num[ok] / den[ok])
    lm = np.log(m[ok])
    if float(g.std()) < 1e-12 or float(lm.std()) < 1e-12:
        return 0.0
    r = float(np.corrcoef(g, lm)[0, 1])
    return float(np.clip(r, 0.0, 1.0)) if math.isfinite(r) else 0.0


def describe_asset(payload: Any) -> np.ndarray:
    """[4] descriptor: joint count, log10 mass ratio, spectral complexity, cross-domain coupling."""
    parents = _asset_attr(payload, "joint_parents")
    names = payload.get("joint_names") if isinstance(payload, Mapping) else getattr(payload, "joint_names", None)
    if parents is None:
        J = len(names) if names is not None else 0
        parents = np.full(J, -1, dtype=np.int64)
    parents = np.asarray(parents, dtype=np.int64).reshape(-1)
    J = int(parents.shape[0])
    mask = _asset_attr(payload, "joint_mask")
    joint_count = float(np.count_nonzero(np.asarray(mask).reshape(-1))) if mask is not None and mask.size == J else float(J)
    masses = _asset_attr(payload, "joint_masses")
    mass_ratio = 0.0
    if masses is not None:
        mv = np.asarray(masses, dtype=np.float64).reshape(-1)
        mv = mv[np.isfinite(mv) & (mv > 0.0)]
        if mv.size >= 2:
            mass_ratio = float(math.log10(float(mv.max()) / float(mv.min())))
    heads = _asset_attr(payload, "bone_heads")
    tails = _asset_attr(payload, "bone_tails")
    lengths = None
    if heads is not None and tails is not None and heads.shape == tails.shape and heads.reshape(-1, 3).shape[0] == J:
        lengths = np.linalg.norm(np.asarray(tails, dtype=np.float64).reshape(-1, 3) - np.asarray(heads, dtype=np.float64).reshape(-1, 3), axis=1)
    spectral = _spectral_complexity(parents, lengths)
    coupling = _cross_domain_coupling(
        _asset_attr(payload, "vertices"),
        _asset_attr(payload, "skin_indices"),
        _asset_attr(payload, "skin_weights"),
        heads,
        tails,
        masses,
    )
    return np.array([joint_count, mass_ratio, spectral, coupling], dtype=np.float64)


class ProceduralRigGenerator:
    """Default candidate generator: procedural articulated rigs decoded to `AssetBundle`s."""

    def __init__(self, config: Optional[RigGeneratorConfig] = None) -> None:
        self.config = config or RigGeneratorConfig()
        self.parameter_space = default_parameter_space(self.config.min_joints, self.config.max_joints)

    def build(self, genome: Any) -> ProceduralRig:
        """Deterministic rig for a genome (seed = genome digest)."""
        g = np.asarray(genome, dtype=np.float64).reshape(-1)
        params = self.parameter_space.decode(g)
        return build_procedural_rig(
            params, seed=_genome_seed(g), config=self.config, name=f"{self.config.name_prefix}_{genome_digest(g)[:12]}"
        )

    def decode(self, genome: Any) -> Any:
        """Genome -> `AssetBundle`."""
        return self.build(genome).to_bundle(self.config.archetype)

    def describe(self, genome: Any, payload: Any) -> np.ndarray:
        """Behaviour descriptor measured from the decoded asset itself."""
        return describe_asset(payload)


@dataclass(frozen=True)
class DifficultyWeights:
    """Weights of the structural difficulty functional."""

    joint_count: float = 0.30
    mass_ratio: float = 0.25
    spectral_complexity: float = 0.20
    cross_domain_coupling: float = 0.15
    verifier_warnings: float = 0.10
    model_loss: float = 0.50
    warning_saturation: int = 5


def structural_difficulty(
    normalized_descriptor: Any,
    *,
    warnings_count: int = 0,
    model_loss: Optional[float] = None,
    weights: Optional[DifficultyWeights] = None,
) -> float:
    """Difficulty = weighted normalised descriptors + verifier-margin warnings + tanh(model loss)."""
    w = weights or DifficultyWeights()
    z = np.clip(np.asarray(normalized_descriptor, dtype=np.float64).reshape(-1), 0.0, 1.0)
    axis_w = np.array([w.joint_count, w.mass_ratio, w.spectral_complexity, w.cross_domain_coupling], dtype=np.float64)
    base = float(axis_w @ z) if z.size == 4 else float(z.mean() * axis_w.sum()) if z.size else 0.0
    sat = max(int(w.warning_saturation), 1)
    warn = w.verifier_warnings * min(max(int(warnings_count), 0), sat) / sat
    model = 0.0
    if model_loss is not None:
        loss = float(model_loss)
        model = w.model_loss if not math.isfinite(loss) else w.model_loss * math.tanh(max(loss, 0.0))
    return float(base + warn + model)


class DiscountedUCB:
    """Discounted UCB1 allocator over candidate emitters (non-stationary self-play rewards)."""

    def __init__(self, arms: Sequence[str], *, discount: float = 0.9, exploration: float = 1.0) -> None:
        if not arms:
            raise ValueError("DiscountedUCB needs at least one arm")
        if not 0.0 < float(discount) <= 1.0:
            raise ValueError("discount must lie in (0, 1]")
        self.arms: Tuple[str, ...] = tuple(arms)
        self.discount = float(discount)
        self.exploration = float(exploration)
        self.counts: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.rewards: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.total_pulls: Dict[str, int] = {a: 0 for a in self.arms}

    def mean(self, arm: str) -> float:
        """Discounted mean reward of an arm."""
        n = self.counts[arm]
        return self.rewards[arm] / n if n > _EPS else 0.0

    def allocate(self, batch: int, available: Sequence[str]) -> Dict[str, int]:
        """Split `batch` slots across available arms by sequential virtual-count UCB."""
        avail = [a for a in self.arms if a in set(available)]
        if not avail:
            raise ValueError("no available arms")
        alloc = {a: 0 for a in self.arms}
        virtual = {a: self.counts[a] for a in avail}
        for _ in range(max(int(batch), 0)):
            total = sum(virtual.values())
            best, best_score = avail[0], -math.inf
            for a in avail:
                n = virtual[a]
                if n <= _EPS:
                    score = math.inf
                else:
                    score = self.mean(a) + self.exploration * math.sqrt(2.0 * math.log(max(total, 1.0) + 1.0) / n)
                if score > best_score:
                    best, best_score = a, score
            alloc[best] += 1
            virtual[best] += 1.0
        return alloc

    def update(self, rewards_by_arm: Mapping[str, Sequence[float]]) -> None:
        """Discount history, then add this round's per-arm rewards."""
        for a in self.arms:
            self.counts[a] *= self.discount
            self.rewards[a] *= self.discount
        for a, rs in rewards_by_arm.items():
            if a in self.counts and len(rs) > 0:
                self.counts[a] += float(len(rs))
                self.rewards[a] += float(sum(rs))
                self.total_pulls[a] += len(rs)

    def state(self) -> Dict[str, Dict[str, float]]:
        """Per-arm discounted counts, means and lifetime pulls."""
        return {a: {"count": self.counts[a], "mean": self.mean(a), "pulls": float(self.total_pulls[a])} for a in self.arms}


@dataclass(frozen=True)
class SelfPlayConfig:
    """Verifier-gated self-play hyper-parameters."""

    seed: int = 0
    initial_samples: int = 256
    blue_noise: bool = True
    blue_noise_oversample: int = 4
    batch_size: int = 32
    iterations: int = 50
    sigma_iso: float = 0.08
    sigma_line: float = 0.2
    sigma_min: float = 0.005
    sigma_max: float = 0.5
    target_success: float = 0.2
    selection_temperature: float = 0.0
    counterfactual_capacity: int = 4096
    bisect_tolerance: float = 1.0 / 64.0
    max_probes: int = 12
    local_sigma: float = 0.04
    boundary_sigma: float = 0.02
    bandit_discount: float = 0.9
    bandit_exploration: float = 1.0
    max_workers: int = 1
    keep_payloads: bool = False
    model_failure_threshold: float = 1.0
    force_qmc_fallback: bool = False
    seal_key: Optional[bytes] = None
    difficulty: DifficultyWeights = field(default_factory=DifficultyWeights)


@dataclass
class GenerationStats:
    """Per-generation self-play telemetry."""

    generation: int
    evaluated: int
    verified: int
    inserted_new: int
    improved: int
    dominated: int
    rejected: int
    generator_errors: int
    descriptor_errors: int
    coverage: float
    qd_score: float
    max_difficulty: float
    sigma_iso: float
    allocation: Dict[str, int]
    mean_reward: Dict[str, float]
    active_failures: int
    elapsed_s: float


@dataclass(eq=False)
class TrainingSample:
    """Verified elite materialised for model training."""

    genome: np.ndarray
    payload: Any
    descriptor: np.ndarray
    difficulty: float
    cell: Tuple[int, ...]
    genome_digest: str


def _json_default(obj: Any) -> Any:
    """JSON encoder fallback for NumPy scalars/arrays and tuples."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


@dataclass
class SelfPlayReport:
    """Summary of an illumination run."""

    generations: List[GenerationStats]
    archive: Dict[str, float]
    gate: Dict[str, float]
    miner: Dict[str, Any]
    bandit: Dict[str, Dict[str, float]]
    qmc_backend: str
    total_evaluations: int
    elapsed_s: float

    def to_dict(self) -> Dict[str, Any]:
        """Plain-dict form."""
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """JSON form."""
        return json.dumps(self.to_dict(), indent=indent, default=_json_default)


@dataclass(eq=False)
class _Proposal:
    """Candidate genome tagged with its emitter."""

    genome: np.ndarray
    emitter: str
    counterfactual: Optional[CounterfactualProposal] = None


@dataclass(eq=False)
class _Evaluation:
    """Decode + gate + describe result for one proposal."""

    proposal: _Proposal
    verdict: Optional[GateVerdict]
    payload: Any
    descriptor: Optional[np.ndarray]
    difficulty: float
    model_loss: Optional[float]
    error_source: Optional[str]
    error: str


def _release_accelerator_memory() -> None:
    """Return cached CUDA blocks to the driver after a job (no-op on CPU)."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        return


class VerifierGatedSelfPlayEngine:
    """Adversarial co-evolution of QMC/mutation/counterfactual generators against a strict verifier gate."""

    def __init__(
        self,
        generator: Optional[Any] = None,
        gate: Optional[VerifierGate] = None,
        *,
        config: Optional[SelfPlayConfig] = None,
        behavior_space: Optional[BehaviorSpace] = None,
        model_loss_fn: Optional[Callable[[np.ndarray, Any], float]] = None,
        verifier_config: Any = None,
        **verifier_overrides: Any,
    ) -> None:
        self.config = config or SelfPlayConfig()
        cfg = self.config
        self.generator = generator if generator is not None else ProceduralRigGenerator()
        for attr in ("parameter_space", "decode", "describe"):
            if not hasattr(self.generator, attr):
                raise TypeError(f"generator lacks required attribute {attr!r}")
        self.gate = gate if gate is not None else VerifierGate.from_asset_verifier(
            verifier_config, key=cfg.seal_key, **verifier_overrides
        )
        if behavior_space is None:
            gen_cfg = getattr(self.generator, "config", None)
            behavior_space = default_behavior_space(
                min_joints=int(getattr(gen_cfg, "min_joints", 4)), max_joints=int(getattr(gen_cfg, "max_joints", 64))
            )
        self.behavior_space = behavior_space
        self.dim = int(self.generator.parameter_space.dim)
        self.archive = MAPElitesArchive(
            self.behavior_space, authenticator=self.gate.authenticate, keep_payloads=cfg.keep_payloads
        )
        self.miner = CounterfactualFailureMiner(
            self.dim,
            capacity=cfg.counterfactual_capacity,
            bisect_tolerance=cfg.bisect_tolerance,
            max_probes=cfg.max_probes,
            local_sigma=cfg.local_sigma,
            boundary_sigma=cfg.boundary_sigma,
        )
        self.stream = QuasiRandomStream(self.dim, seed=cfg.seed, force_fallback=cfg.force_qmc_fallback)
        self.bandit = DiscountedUCB(SELF_PLAY_EMITTERS, discount=cfg.bandit_discount, exploration=cfg.bandit_exploration)
        self.rng = np.random.default_rng(cfg.seed)
        self.sigma_iso = float(cfg.sigma_iso)
        self.generation = 0
        self.total_evaluations = 0
        self.history: List[GenerationStats] = []
        self._model_loss_fn = model_loss_fn
        self._initialized = False
        self._elapsed_total = 0.0
        self._executor: Optional[ThreadPoolExecutor] = None

    def __enter__(self) -> "VerifierGatedSelfPlayEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Shut down worker threads and release accelerator caches."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        _release_accelerator_memory()

    def _evaluate(self, proposal: _Proposal) -> _Evaluation:
        """Decode, gate and (if verified) describe and score one proposal."""
        g = proposal.genome
        try:
            payload = self.generator.decode(g)
        except Exception as exc:  # noqa: BLE001
            return _Evaluation(proposal, None, None, None, 0.0, None, SOURCE_GENERATOR, f"{type(exc).__name__}: {exc}")
        verdict = self.gate.evaluate(g, payload)
        if not verdict.passed:
            return _Evaluation(proposal, verdict, None, None, 0.0, None, None, "")
        loss: Optional[float] = None
        if self._model_loss_fn is not None:
            try:
                loss = float(self._model_loss_fn(g, payload))
            except Exception:  # noqa: BLE001
                loss = float("inf")
        try:
            descriptor = np.asarray(self.generator.describe(g, payload), dtype=np.float64).reshape(-1)
            z = self.behavior_space.normalize(descriptor)
            difficulty = structural_difficulty(
                z, warnings_count=verdict.warnings, model_loss=loss, weights=self.config.difficulty
            )
        except Exception as exc:  # noqa: BLE001
            return _Evaluation(proposal, verdict, None, None, 0.0, loss, "descriptor", f"{type(exc).__name__}: {exc}")
        return _Evaluation(proposal, verdict, payload, descriptor, difficulty, loss, None, "")

    def _evaluate_all(self, proposals: List[_Proposal]) -> List[_Evaluation]:
        """Evaluate proposals, threaded when max_workers > 1 (verifier must be thread-safe)."""
        if self.config.max_workers > 1 and len(proposals) > 1:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers, thread_name_prefix="map-elites")
            return list(self._executor.map(self._evaluate, proposals))
        return [self._evaluate(p) for p in proposals]

    def _propose(self, emitter: str, n: int) -> List[_Proposal]:
        """Draw `n` candidates from one emitter."""
        if n <= 0:
            return []
        if emitter == EMITTER_SOBOL:
            return [_Proposal(g, EMITTER_SOBOL) for g in self.stream.draw(n)]
        if emitter == EMITTER_MUTATION:
            parents = self.archive.sample(n, self.rng, temperature=self.config.selection_temperature)
            partners = self.archive.sample(n, self.rng)
            if not parents:
                return []
            children = iso_line_dd(
                np.stack([e.genome for e in parents]),
                np.stack([e.genome for e in partners]),
                self.rng,
                sigma_iso=self.sigma_iso,
                sigma_line=self.config.sigma_line,
            )
            return [_Proposal(g, EMITTER_MUTATION) for g in children]
        if emitter == EMITTER_COUNTERFACTUAL:
            return [
                _Proposal(cf.genome, EMITTER_COUNTERFACTUAL, cf)
                for cf in self.miner.propose(n, self.rng, generation=self.generation)
            ]
        raise ValueError(f"unknown emitter {emitter!r}")

    def _process(self, ev: _Evaluation, counters: Dict[str, int]) -> float:
        """Route one evaluation to archive / miner and return its emitter reward."""
        p = ev.proposal
        cf = p.counterfactual
        gen = self.generation
        if ev.error_source == SOURCE_GENERATOR or ev.verdict is None:
            counters["rejected"] += 1
            counters["generator_errors"] += 1
            if cf is not None:
                self.miner.observe(cf, False, failing_checks=("generator_error",), generation=gen)
            else:
                self.miner.record_failure(
                    p.genome, source=SOURCE_GENERATOR, severity=1.0, failing_checks=("generator_error",), generation=gen
                )
            return 0.0
        verdict = ev.verdict
        if not verdict.passed:
            counters["rejected"] += 1
            if cf is not None:
                self.miner.observe(cf, False, failing_checks=verdict.failing_checks, generation=gen)
            else:
                self.miner.record_failure(
                    p.genome,
                    source=SOURCE_VERIFIER,
                    severity=1.0 + 0.25 * min(verdict.errors, 8),
                    failing_checks=verdict.failing_checks,
                    generation=gen,
                )
            return 0.0
        counters["verified"] += 1
        if cf is not None:
            self.miner.observe(cf, True, generation=gen)
        if ev.model_loss is not None and (
            not math.isfinite(ev.model_loss) or ev.model_loss > self.config.model_failure_threshold
        ):
            self.miner.record_model_failures(
                p.genome[None, :], [ev.model_loss], threshold=self.config.model_failure_threshold, generation=gen
            )
        if ev.error_source == "descriptor" or ev.descriptor is None:
            counters["descriptor_errors"] += 1
            return 0.0
        outcome = self.archive.try_insert(
            p.genome,
            ev.descriptor,
            ev.difficulty,
            verdict.seal,
            summary=verdict.summary[:500],
            generation=gen,
            emitter=p.emitter,
            payload=ev.payload,
        )
        if outcome.status == STATUS_NEW:
            counters["inserted_new"] += 1
            return 1.0
        if outcome.status == STATUS_IMPROVED:
            counters["improved"] += 1
            prev = abs(outcome.previous_difficulty or 0.0)
            return 0.5 + 0.5 * math.tanh(outcome.qd_delta / max(prev, 1e-6))
        counters["dominated"] += 1
        return 0.05

    def _run_proposals(self, proposals: List[_Proposal], allocation: Dict[str, int]) -> GenerationStats:
        """Evaluate a batch, update archive/miner/bandit/step-size, and log a generation."""
        start = time.perf_counter()
        evaluations = self._evaluate_all(proposals)
        counters = {k: 0 for k in ("verified", "inserted_new", "improved", "dominated", "rejected", "generator_errors", "descriptor_errors")}
        rewards: Dict[str, List[float]] = {}
        mutation_accepts = 0
        mutation_total = 0
        for ev in evaluations:
            before = counters["inserted_new"] + counters["improved"]
            r = self._process(ev, counters)
            rewards.setdefault(ev.proposal.emitter, []).append(r)
            if ev.proposal.emitter == EMITTER_MUTATION:
                mutation_total += 1
                mutation_accepts += int(counters["inserted_new"] + counters["improved"] > before)
        self.bandit.update({k: v for k, v in rewards.items() if k in SELF_PLAY_EMITTERS})
        if mutation_total > 0:
            ps = mutation_accepts / mutation_total
            tgt = min(max(self.config.target_success, 1e-3), 1.0 - 1e-3)
            self.sigma_iso = float(
                np.clip(self.sigma_iso * math.exp((ps - tgt) / (1.0 - tgt) / 3.0), self.config.sigma_min, self.config.sigma_max)
            )
        self.total_evaluations += len(evaluations)
        astats = self.archive.stats()
        elapsed = time.perf_counter() - start
        self._elapsed_total += elapsed
        stats = GenerationStats(
            generation=self.generation,
            evaluated=len(evaluations),
            verified=counters["verified"],
            inserted_new=counters["inserted_new"],
            improved=counters["improved"],
            dominated=counters["dominated"],
            rejected=counters["rejected"],
            generator_errors=counters["generator_errors"],
            descriptor_errors=counters["descriptor_errors"],
            coverage=astats["coverage"],
            qd_score=astats["qd_score"],
            max_difficulty=astats["max_difficulty"],
            sigma_iso=self.sigma_iso,
            allocation=dict(allocation),
            mean_reward={k: float(np.mean(v)) for k, v in rewards.items() if v},
            active_failures=len(self.miner),
            elapsed_s=elapsed,
        )
        self.history.append(stats)
        self.generation += 1
        return stats

    def initialize(self) -> GenerationStats:
        """Seed the archive with blue-noise-thinned scrambled Sobol genomes."""
        cfg = self.config
        genomes = quasi_random_genomes(
            self.stream, cfg.initial_samples, oversample=cfg.blue_noise_oversample, blue_noise=cfg.blue_noise, seed=cfg.seed
        )
        stats = self._run_proposals([_Proposal(g, EMITTER_INIT) for g in genomes], {EMITTER_INIT: int(genomes.shape[0])})
        self._initialized = True
        return stats

    def step(self, batch_size: Optional[int] = None) -> GenerationStats:
        """One self-play generation: bandit-allocated Sobol / Iso+LineDD / counterfactual candidates through the gate."""
        if not self._initialized:
            self.initialize()
        batch = int(batch_size if batch_size is not None else self.config.batch_size)
        self.miner.attach_anchors(self.archive)
        available = [EMITTER_SOBOL]
        if len(self.archive) > 0:
            available.append(EMITTER_MUTATION)
        if self.miner.has_targets():
            available.append(EMITTER_COUNTERFACTUAL)
        allocation = self.bandit.allocate(batch, available)
        proposals: List[_Proposal] = []
        for arm in SELF_PLAY_EMITTERS:
            proposals.extend(self._propose(arm, allocation[arm]))
        return self._run_proposals(proposals, allocation)

    def run(
        self,
        iterations: Optional[int] = None,
        *,
        callback: Optional[Callable[[GenerationStats], Optional[bool]]] = None,
        time_budget_s: Optional[float] = None,
        target_coverage: Optional[float] = None,
    ) -> SelfPlayReport:
        """Closed-loop illumination; callback returning True, time budget or target coverage stops early."""
        iters = int(iterations if iterations is not None else self.config.iterations)
        start = time.perf_counter()
        try:
            if not self._initialized:
                stats = self.initialize()
                if callback is not None and callback(stats) is True:
                    return self.report()
            for _ in range(iters):
                if time_budget_s is not None and time.perf_counter() - start >= float(time_budget_s):
                    break
                stats = self.step()
                if callback is not None and callback(stats) is True:
                    break
                if target_coverage is not None and self.archive.coverage >= float(target_coverage):
                    break
        finally:
            _release_accelerator_memory()
        return self.report()

    def record_model_failures(self, genomes: Any, losses: Any, threshold: Optional[float] = None) -> List[int]:
        """Training-loop hook: mine counterfactuals around samples the model failed on."""
        thr = self.config.model_failure_threshold if threshold is None else float(threshold)
        return self.miner.record_model_failures(genomes, losses, threshold=thr, generation=self.generation)

    def sample_training_batch(
        self, n: int, *, temperature: float = 0.25, reverify: bool = False
    ) -> List[TrainingSample]:
        """Difficulty-weighted verified elites (payload re-decoded deterministically when not cached)."""
        out: List[TrainingSample] = []
        for e in self.archive.sample(int(n), self.rng, temperature=temperature):
            payload = e.payload if e.payload is not None else self.generator.decode(e.genome)
            if reverify:
                verdict = self.gate.evaluate(e.genome, payload)
                if not verdict.passed:
                    self.miner.record_failure(
                        e.genome,
                        source=SOURCE_VERIFIER,
                        severity=2.0,
                        failing_checks=tuple(verdict.failing_checks) + ("nondeterministic_reverify",),
                        generation=self.generation,
                    )
                    continue
            out.append(TrainingSample(e.genome.copy(), payload, e.descriptor.copy(), e.difficulty, e.cell, e.seal.genome_digest))
        return out

    def save(self, path: Any) -> str:
        """Persist the sealed archive (requires the same gate key to reload)."""
        return self.archive.save(path)

    def load_archive(self, path: Any) -> int:
        """Replace the archive from disk, re-authenticating every seal; returns #elites dropped."""
        self.archive = MAPElitesArchive.load(
            path, self.behavior_space, authenticator=self.gate.authenticate, keep_payloads=self.config.keep_payloads
        )
        if len(self.archive) > 0:
            self._initialized = True
        return self.archive.dropped_on_load

    def report(self) -> SelfPlayReport:
        """Snapshot of run telemetry."""
        return SelfPlayReport(
            generations=list(self.history),
            archive=self.archive.stats(),
            gate=self.gate.stats(),
            miner=self.miner.stats(),
            bandit=self.bandit.state(),
            qmc_backend=self.stream.backend,
            total_evaluations=self.total_evaluations,
            elapsed_s=self._elapsed_total,
        )
