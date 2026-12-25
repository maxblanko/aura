"""Hardware resilience profiler for NOOSURA_CORE (Part 1 of 19).

This module turns raw hardware facts into a validated, immutable
:class:`HardwareProfile` that every later subsystem consumes.

Design
------
* **Constructive Type Theory (Curry-Howard).**  Every dataclass in this module
  carries a table of algebraic propositions.  ``__post_init__`` evaluates the
  whole table, so the mere *existence* of an instance is a proof term for the
  conjunction of its propositions (positive batch sizes, valid precision
  strings, ``1 <= max_joints <= 64``, precision/capability coherence, ...).
  A refuted proposition raises :class:`InvariantViolation`; an ill-typed
  profile therefore cannot be constructed at all.
* **Pure decision core, impure edge.**  All probing of the real machine happens
  in :meth:`HardwareSnapshot.capture`.  Mode detection, precision negotiation
  and the VRAM guard are pure functions of a snapshot, which makes every
  execution mode verifiable on a CPU-only workstation.
* **Fallback contract.**  ``bfloat16`` on Ampere/Hopper+ (capability >= 8.0),
  ``float16`` + ``GradScaler`` on Volta/Turing (V100/T4), ``float32`` on
  CPU/MPS and on pre-Volta GPUs.  Context managers degrade to exact no-ops when
  the profiled accelerator is not physically present in the running process.

Run ``python -m noosura.hardware_manager.device_profiler`` for the built-in
self-verification suite.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import importlib
import math
import os
import subprocess
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Callable, ContextManager, Iterator, Mapping, NamedTuple, Optional, Sequence

import torch

try:
    import psutil
except ImportError:  # psutil is optional: the os-level probe below is the fallback path.
    psutil = None

__all__ = [
    "BF16_MIN_CAPABILITY",
    "DeviceProfiler",
    "FORCE_MODE_ENV",
    "FP16_MIN_CAPABILITY",
    "GuardedSizes",
    "HardwareProfile",
    "HardwareSnapshot",
    "InvariantViolation",
    "MAX_JOINTS",
    "MIN_JOINTS",
    "MODE_APPLE_MPS",
    "MODE_KAGGLE_T4",
    "MODE_PRESETS",
    "MODE_RUNPOD_FSDP",
    "MODE_RUNPOD_SINGLE",
    "MODE_TINY_LOCAL",
    "MemoryReading",
    "ModePreset",
    "VALID_DEVICE_TYPES",
    "VALID_MODES",
    "VALID_PRECISIONS",
    "VALID_SHARDING_STRATEGIES",
    "VRAM_GUARD_THRESHOLD_BYTES",
    "get_device_profiler",
    "get_hardware_profile",
    "negotiate_precision",
    "query_device_memory",
    "query_system_memory",
    "scale_for_free_memory",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

GIB: int = 1024 ** 3
VRAM_GUARD_THRESHOLD_BYTES: int = 8 * GIB
MIN_GUARD_SCALE: float = 1.0 / 64.0

MIN_JOINTS: int = 1
MAX_JOINTS: int = 64

MIN_N_POINTS: int = 256
N_POINTS_QUANTUM: int = 64
MIN_PBR_TILE_SIZE: int = 32

MODE_TINY_LOCAL: str = "tiny_local"
MODE_APPLE_MPS: str = "apple_mps"
MODE_KAGGLE_T4: str = "kaggle_t4"
MODE_RUNPOD_SINGLE: str = "runpod_single"
MODE_RUNPOD_FSDP: str = "runpod_fsdp"

VALID_MODES: tuple[str, ...] = (
    MODE_TINY_LOCAL,
    MODE_APPLE_MPS,
    MODE_KAGGLE_T4,
    MODE_RUNPOD_SINGLE,
    MODE_RUNPOD_FSDP,
)
VALID_PRECISIONS: tuple[str, ...] = ("bfloat16", "float16", "float32")
VALID_DEVICE_TYPES: tuple[str, ...] = ("cpu", "mps", "cuda")
VALID_SHARDING_STRATEGIES: tuple[str, ...] = ("NO_SHARD", "FULL_SHARD")
VALID_HOST_PLATFORMS: tuple[str, ...] = ("local", "kaggle", "runpod")

BF16_MIN_CAPABILITY: tuple[int, int] = (8, 0)
FP16_MIN_CAPABILITY: tuple[int, int] = (7, 0)

FORCE_MODE_ENV: str = "NOOSURA_FORCE_MODE"

_MODE_DEVICE_TYPE: Mapping[str, str] = {
    MODE_TINY_LOCAL: "cpu",
    MODE_APPLE_MPS: "mps",
    MODE_KAGGLE_T4: "cuda",
    MODE_RUNPOD_SINGLE: "cuda",
    MODE_RUNPOD_FSDP: "cuda",
}

_PRECISION_DTYPES: Mapping[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

_FUSED_SDPA_PLAN: tuple[str, ...] = ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH")
_MATH_SDPA_PLAN: tuple[str, ...] = ("MATH",)

# --------------------------------------------------------------------------- #
# Curry-Howard proposition machinery
# --------------------------------------------------------------------------- #


class InvariantViolation(AssertionError, ValueError):
    """A proposition required to construct a value was refuted.

    Subclasses both ``AssertionError`` (it is a failed algebraic assertion) and
    ``ValueError`` (it is caused by an invalid argument), so callers may catch
    either.  Unlike a bare ``assert`` it is never stripped by ``python -O``.
    """


Proposition = tuple[str, Callable[[Any], bool]]


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_positive_int(value: Any) -> bool:
    return _is_strict_int(value) and value >= 1


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _is_capability(value: Any) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and all(_is_strict_int(part) and part >= 0 for part in value)
    )


def _implies(antecedent: bool, consequent: bool) -> bool:
    return (not antecedent) or bool(consequent)


def _iff(left: bool, right: bool) -> bool:
    return bool(left) == bool(right)


def _prove_all(subject: Any, propositions: Sequence[Proposition]) -> tuple[str, ...]:
    """Evaluate every proposition against ``subject``; return the proven statements.

    Raises :class:`InvariantViolation` at the first refuted (or undecidable)
    proposition, so a successfully returned tuple is a complete certificate.
    """
    proven: list[str] = []
    kind = type(subject).__name__
    for statement, predicate in propositions:
        try:
            holds = bool(predicate(subject))
        except Exception as exc:
            raise InvariantViolation(
                f"{kind}: proposition '{statement}' is undecidable for {subject!r} "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        if not holds:
            raise InvariantViolation(f"{kind}: proposition '{statement}' is refuted by {subject!r}")
        proven.append(statement)
    return tuple(proven)


# --------------------------------------------------------------------------- #
# Memory readings
# --------------------------------------------------------------------------- #

_MEMORY_PROPOSITIONS: tuple[Proposition, ...] = (
    ("total_bytes is an integer >= 1", lambda m: _is_positive_int(m.total_bytes)),
    (
        "0 <= free_bytes <= total_bytes",
        lambda m: _is_strict_int(m.free_bytes) and 0 <= m.free_bytes <= m.total_bytes,
    ),
    ("source is a non-empty string", lambda m: _is_non_empty_str(m.source)),
)


@dataclass(frozen=True)
class MemoryReading:
    """Free/total bytes of one memory pool and the probe that produced them."""

    free_bytes: int
    total_bytes: int
    source: str

    def __post_init__(self) -> None:
        _prove_all(self, _MEMORY_PROPOSITIONS)

    @property
    def free_gib(self) -> float:
        return self.free_bytes / GIB

    @property
    def total_gib(self) -> float:
        return self.total_bytes / GIB


def _query_system_memory_os() -> tuple[int, int]:
    """Return ``(available, total)`` system RAM in bytes using only the stdlib."""
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(status.ullAvailPhys), int(status.ullTotalPhys)

    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    total = int(os.sysconf("SC_PHYS_PAGES")) * page_size

    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024, total
    except OSError:
        pass  # No procfs (macOS / BSD): continue with the next probe.

    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * page_size, total
    except (ValueError, OSError):
        pass  # SC_AVPHYS_PAGES is not defined on Darwin: continue with vm_stat.

    try:
        report = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, timeout=5.0, check=True
        ).stdout
        reclaimable_pages = 0
        for line in report.splitlines():
            label, _, value = line.partition(":")
            if label.strip() in ("Pages free", "Pages inactive", "Pages speculative"):
                reclaimable_pages += int(value.strip().rstrip("."))
        if reclaimable_pages > 0:
            return reclaimable_pages * page_size, total
    except (OSError, ValueError, subprocess.SubprocessError):
        pass  # vm_stat unavailable: fall through to the conservative bound.

    # No availability probe exists on this platform.  Report half of physical
    # RAM: a deliberately conservative figure that keeps the guard engaged.
    return total // 2, total


def query_system_memory() -> MemoryReading:
    """System RAM via ``psutil``; clean fallback to the stdlib ``os`` probe."""
    if psutil is not None:
        try:
            stats = psutil.virtual_memory()
            total = int(stats.total)
            return MemoryReading(min(int(stats.available), total), total, "psutil")
        except (OSError, RuntimeError, AttributeError, InvariantViolation):
            pass  # psutil could not read this platform: use the os probe.
    available, total = _query_system_memory_os()
    return MemoryReading(max(0, min(available, total)), total, "os")


def _cuda_is_usable() -> bool:
    try:
        return bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0
    except (RuntimeError, AssertionError):
        return False


def _mps_is_usable() -> bool:
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    try:
        return bool(backend.is_available()) and bool(backend.is_built())
    except (RuntimeError, AttributeError):
        return False


def query_device_memory(device_type: str = "cpu", device_index: int = 0) -> MemoryReading:
    """Live free/total memory of the pool backing ``device_type``.

    CUDA devices are read with ``torch.cuda.mem_get_info``.  CPU and MPS
    (unified memory) - and any CUDA query that fails - fall back to system RAM.
    """
    if device_type == "cuda" and _cuda_is_usable() and 0 <= device_index < torch.cuda.device_count():
        try:
            free, total = torch.cuda.mem_get_info(device_index)
            total = int(total)
            return MemoryReading(max(0, min(int(free), total)), total, "cuda.mem_get_info")
        except (RuntimeError, AssertionError, ValueError, InvariantViolation):
            pass  # Driver refused the query: fall back to system RAM below.
    return query_system_memory()


# --------------------------------------------------------------------------- #
# Pure negotiation / guard functions
# --------------------------------------------------------------------------- #


def negotiate_precision(
    device_type: str,
    compute_capability: tuple[int, int] = (0, 0),
    bf16_supported: bool = False,
) -> tuple[str, bool]:
    """Return ``(precision, use_grad_scaler)`` for a device.

    * CPU / MPS                         -> ``float32``, no scaler
    * CUDA, capability >= 8.0 and bf16  -> ``bfloat16``, no scaler (Ampere/Hopper+)
    * CUDA, capability >= 7.0           -> ``float16`` + ``GradScaler`` (Volta/Turing)
    * CUDA, capability <  7.0           -> ``float32``, no scaler (no tensor cores)

    The capability gate is applied on top of ``torch.cuda.is_bf16_supported()``
    because recent PyTorch reports *emulated* bf16 as supported on T4/V100.
    """
    if device_type not in VALID_DEVICE_TYPES:
        raise InvariantViolation(f"device_type {device_type!r} is not one of {VALID_DEVICE_TYPES}")
    if not _is_capability(tuple(compute_capability)):
        raise InvariantViolation(f"compute_capability {compute_capability!r} is not a (major, minor) pair")
    capability = (int(compute_capability[0]), int(compute_capability[1]))
    if device_type != "cuda":
        return "float32", False
    if bf16_supported and capability >= BF16_MIN_CAPABILITY:
        return "bfloat16", False
    if capability >= FP16_MIN_CAPABILITY:
        return "float16", True
    return "float32", False


class GuardedSizes(NamedTuple):
    """Workload sizes after the VRAM guard, plus the applied scale in ``(0, 1]``."""

    batch_size: int
    n_points: int
    pbr_tile_size: int
    scale: float


def _floor_power_of_two(value: int) -> int:
    return 1 << (value.bit_length() - 1) if value >= 1 else 1


def scale_for_free_memory(
    free_bytes: int,
    batch_size: int,
    n_points: int,
    pbr_tile_size: int,
    threshold_bytes: int = VRAM_GUARD_THRESHOLD_BYTES,
) -> GuardedSizes:
    """Dynamic OOM guard: shrink workload sizes when ``free_bytes < threshold_bytes``.

    With ``s = free / threshold`` (clamped to ``[1/64, 1)``):

    * ``batch_size``    scales linearly:           ``max(1, floor(batch * s))``
    * ``n_points``      scales linearly, quantised to multiples of 64, floor 256
    * ``pbr_tile_size`` scales with ``sqrt(s)`` (tile memory is quadratic in the
      side length), rounded down to a power of two, floor 32

    Floors never exceed the requested value, results never exceed the requested
    value, and every result is monotone non-decreasing in ``free_bytes``.
    """
    if not (_is_strict_int(free_bytes) and free_bytes >= 0):
        raise InvariantViolation(f"free_bytes must be an integer >= 0, got {free_bytes!r}")
    for label, value in (
        ("batch_size", batch_size),
        ("n_points", n_points),
        ("pbr_tile_size", pbr_tile_size),
        ("threshold_bytes", threshold_bytes),
    ):
        if not _is_positive_int(value):
            raise InvariantViolation(f"{label} must be an integer >= 1, got {value!r}")

    if free_bytes >= threshold_bytes:
        return GuardedSizes(batch_size, n_points, pbr_tile_size, 1.0)

    scale = max(free_bytes / threshold_bytes, MIN_GUARD_SCALE)
    scaled_batch = max(1, int(batch_size * scale))
    points_floor = min(n_points, MIN_N_POINTS)
    scaled_points = max(points_floor, (int(n_points * scale) // N_POINTS_QUANTUM) * N_POINTS_QUANTUM)
    tile_floor = min(pbr_tile_size, MIN_PBR_TILE_SIZE)
    scaled_tile = max(tile_floor, _floor_power_of_two(int(pbr_tile_size * math.sqrt(scale))))
    return GuardedSizes(scaled_batch, scaled_points, scaled_tile, scale)


# --------------------------------------------------------------------------- #
# Mode presets
# --------------------------------------------------------------------------- #

_PRESET_PROPOSITIONS: tuple[Proposition, ...] = (
    ("batch_size is an integer >= 1", lambda p: _is_positive_int(p.batch_size)),
    ("n_points is an integer >= 1", lambda p: _is_positive_int(p.n_points)),
    ("pbr_tile_size is an integer >= 1", lambda p: _is_positive_int(p.pbr_tile_size)),
    (
        "1 <= max_joints <= 64",
        lambda p: _is_strict_int(p.max_joints) and MIN_JOINTS <= p.max_joints <= MAX_JOINTS,
    ),
)


@dataclass(frozen=True)
class ModePreset:
    """Default (pre-guard) workload sizes of one execution mode."""

    batch_size: int
    n_points: int
    pbr_tile_size: int
    max_joints: int

    def __post_init__(self) -> None:
        _prove_all(self, _PRESET_PROPOSITIONS)


MODE_PRESETS: Mapping[str, ModePreset] = {
    MODE_TINY_LOCAL: ModePreset(batch_size=2, n_points=512, pbr_tile_size=64, max_joints=24),
    MODE_APPLE_MPS: ModePreset(batch_size=4, n_points=2048, pbr_tile_size=128, max_joints=64),
    MODE_KAGGLE_T4: ModePreset(batch_size=8, n_points=8192, pbr_tile_size=256, max_joints=64),
    MODE_RUNPOD_SINGLE: ModePreset(batch_size=16, n_points=16384, pbr_tile_size=512, max_joints=64),
    MODE_RUNPOD_FSDP: ModePreset(batch_size=16, n_points=32768, pbr_tile_size=512, max_joints=64),
}

# --------------------------------------------------------------------------- #
# Hardware snapshot (raw facts)
# --------------------------------------------------------------------------- #

_SNAPSHOT_PROPOSITIONS: tuple[Proposition, ...] = (
    ("cuda_available is a bool", lambda s: isinstance(s.cuda_available, bool)),
    ("mps_available is a bool", lambda s: isinstance(s.mps_available, bool)),
    ("bf16_supported is a bool", lambda s: isinstance(s.bf16_supported, bool)),
    ("is_live is a bool", lambda s: isinstance(s.is_live, bool)),
    ("gpu_names are non-empty strings", lambda s: all(_is_non_empty_str(n) for n in s.gpu_names)),
    (
        "compute_capabilities are (major, minor) pairs",
        lambda s: all(_is_capability(c) for c in s.compute_capabilities),
    ),
    ("gpu_memory entries are MemoryReading", lambda s: all(isinstance(m, MemoryReading) for m in s.gpu_memory)),
    ("system_memory is a MemoryReading", lambda s: isinstance(s.system_memory, MemoryReading)),
    (
        "len(gpu_names) == len(compute_capabilities) == len(gpu_memory)",
        lambda s: len(s.gpu_names) == len(s.compute_capabilities) == len(s.gpu_memory),
    ),
    ("cuda_available <=> len(gpu_names) >= 1", lambda s: _iff(s.cuda_available, len(s.gpu_names) >= 1)),
    ("bf16_supported => cuda_available", lambda s: _implies(s.bf16_supported, s.cuda_available)),
    ("host_platform in VALID_HOST_PLATFORMS", lambda s: s.host_platform in VALID_HOST_PLATFORMS),
)


def _detect_host_platform(env: Mapping[str, str]) -> str:
    if env.get("KAGGLE_KERNEL_RUN_TYPE") or env.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if env.get("RUNPOD_POD_ID"):
        return "runpod"
    return "local"


def _probe_bf16_supported() -> bool:
    """Native (non-emulated) bf16 support of the current CUDA device."""
    try:
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            return bool(torch.cuda.is_bf16_supported())
    except (RuntimeError, AssertionError):
        return False


@dataclass(frozen=True, kw_only=True)
class HardwareSnapshot:
    """Raw, undecided hardware facts.  ``capture()`` probes the real machine."""

    cuda_available: bool
    mps_available: bool
    system_memory: MemoryReading
    gpu_names: tuple[str, ...] = ()
    compute_capabilities: tuple[tuple[int, int], ...] = ()
    gpu_memory: tuple[MemoryReading, ...] = ()
    bf16_supported: bool = False
    host_platform: str = "local"
    is_live: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "gpu_names", tuple(self.gpu_names))
        object.__setattr__(
            self,
            "compute_capabilities",
            tuple(tuple(capability) for capability in self.compute_capabilities),
        )
        object.__setattr__(self, "gpu_memory", tuple(self.gpu_memory))
        _prove_all(self, _SNAPSHOT_PROPOSITIONS)

    @property
    def gpu_count(self) -> int:
        return len(self.gpu_names)

    @classmethod
    def capture(cls, env: Optional[Mapping[str, str]] = None) -> "HardwareSnapshot":
        """Probe the live process: CUDA devices, MPS, memory pools and host."""
        environment = os.environ if env is None else env
        system_memory = query_system_memory()
        names: list[str] = []
        capabilities: list[tuple[int, int]] = []
        memory: list[MemoryReading] = []
        bf16 = False
        if _cuda_is_usable():
            for index in range(torch.cuda.device_count()):
                names.append(str(torch.cuda.get_device_name(index)) or f"cuda:{index}")
                major, minor = torch.cuda.get_device_capability(index)
                capabilities.append((int(major), int(minor)))
                memory.append(query_device_memory("cuda", index))
            bf16 = _probe_bf16_supported()
        return cls(
            cuda_available=len(names) > 0,
            mps_available=_mps_is_usable(),
            system_memory=system_memory,
            gpu_names=tuple(names),
            compute_capabilities=tuple(capabilities),
            gpu_memory=tuple(memory),
            bf16_supported=bf16,
            host_platform=_detect_host_platform(environment),
            is_live=True,
        )

    @classmethod
    def simulate(
        cls,
        gpus: Sequence[tuple[str, tuple[int, int], float, float]] = (),
        *,
        mps_available: bool = False,
        bf16_supported: Optional[bool] = None,
        system_free_gib: float = 16.0,
        system_total_gib: float = 32.0,
        host_platform: str = "local",
    ) -> "HardwareSnapshot":
        """Describe a machine by hand: ``gpus`` = ``(name, capability, free_gib, total_gib)``.

        ``bf16_supported=None`` infers native bf16 from the capabilities
        (all devices >= 8.0), matching what real drivers report.
        """
        names = tuple(str(gpu[0]) for gpu in gpus)
        capabilities = tuple((int(gpu[1][0]), int(gpu[1][1])) for gpu in gpus)
        memory = tuple(
            MemoryReading(int(float(gpu[2]) * GIB), int(float(gpu[3]) * GIB), "simulated") for gpu in gpus
        )
        if bf16_supported is None:
            bf16_supported = len(capabilities) > 0 and min(capabilities) >= BF16_MIN_CAPABILITY
        return cls(
            cuda_available=len(names) > 0,
            mps_available=bool(mps_available),
            system_memory=MemoryReading(
                int(system_free_gib * GIB), int(system_total_gib * GIB), "simulated"
            ),
            gpu_names=names,
            compute_capabilities=capabilities,
            gpu_memory=memory,
            bf16_supported=bool(bf16_supported),
            host_platform=host_platform,
            is_live=False,
        )


# --------------------------------------------------------------------------- #
# Hardware profile (validated decisions)
# --------------------------------------------------------------------------- #

_PROFILE_PROPOSITIONS: tuple[Proposition, ...] = (
    # -- membership / typing propositions -------------------------------------
    ("mode in VALID_MODES", lambda p: isinstance(p.mode, str) and p.mode in VALID_MODES),
    (
        "device_type in VALID_DEVICE_TYPES",
        lambda p: isinstance(p.device_type, str) and p.device_type in VALID_DEVICE_TYPES,
    ),
    (
        "precision in VALID_PRECISIONS",
        lambda p: isinstance(p.precision, str) and p.precision in VALID_PRECISIONS,
    ),
    (
        "sharding_strategy in VALID_SHARDING_STRATEGIES",
        lambda p: isinstance(p.sharding_strategy, str) and p.sharding_strategy in VALID_SHARDING_STRATEGIES,
    ),
    ("host_platform in VALID_HOST_PLATFORMS", lambda p: p.host_platform in VALID_HOST_PLATFORMS),
    ("device_name is a non-empty string", lambda p: _is_non_empty_str(p.device_name)),
    ("memory_source is a non-empty string", lambda p: _is_non_empty_str(p.memory_source)),
    ("use_grad_scaler is a bool", lambda p: isinstance(p.use_grad_scaler, bool)),
    # -- positivity / boundedness propositions --------------------------------
    ("batch_size is an integer >= 1", lambda p: _is_positive_int(p.batch_size)),
    ("n_points is an integer >= 1", lambda p: _is_positive_int(p.n_points)),
    ("pbr_tile_size is an integer >= 1", lambda p: _is_positive_int(p.pbr_tile_size)),
    (
        "1 <= max_joints <= 64",
        lambda p: _is_strict_int(p.max_joints) and MIN_JOINTS <= p.max_joints <= MAX_JOINTS,
    ),
    ("gpu_count is an integer >= 0", lambda p: _is_strict_int(p.gpu_count) and p.gpu_count >= 0),
    ("device_index is an integer >= 0", lambda p: _is_strict_int(p.device_index) and p.device_index >= 0),
    (
        "compute_capability is a (major, minor) pair of integers >= 0",
        lambda p: _is_capability(p.compute_capability),
    ),
    ("total_memory_bytes is an integer >= 1", lambda p: _is_positive_int(p.total_memory_bytes)),
    (
        "0 <= free_memory_bytes <= total_memory_bytes",
        lambda p: _is_strict_int(p.free_memory_bytes) and 0 <= p.free_memory_bytes <= p.total_memory_bytes,
    ),
    (
        "0 < vram_guard_scale <= 1",
        lambda p: isinstance(p.vram_guard_scale, float) and 0.0 < p.vram_guard_scale <= 1.0,
    ),
    # -- cross-field (algebraic) propositions ---------------------------------
    ("device_type == device bound to mode", lambda p: p.device_type == _MODE_DEVICE_TYPE[p.mode]),
    ("device_type == 'cuda' <=> gpu_count >= 1", lambda p: _iff(p.device_type == "cuda", p.gpu_count >= 1)),
    ("mode == 'runpod_fsdp' <=> gpu_count >= 2", lambda p: _iff(p.mode == MODE_RUNPOD_FSDP, p.gpu_count >= 2)),
    (
        "sharding_strategy == 'FULL_SHARD' <=> mode == 'runpod_fsdp'",
        lambda p: _iff(p.sharding_strategy == "FULL_SHARD", p.mode == MODE_RUNPOD_FSDP),
    ),
    ("device_type != 'cuda' => device_index == 0", lambda p: _implies(p.device_type != "cuda", p.device_index == 0)),
    (
        "device_type != 'cuda' => compute_capability == (0, 0)",
        lambda p: _implies(p.device_type != "cuda", p.compute_capability == (0, 0)),
    ),
    (
        "device_type in {'cpu', 'mps'} => precision == 'float32'",
        lambda p: _implies(p.device_type in ("cpu", "mps"), p.precision == "float32"),
    ),
    (
        "precision == 'bfloat16' => device_type == 'cuda' and compute_capability >= (8, 0)",
        lambda p: _implies(
            p.precision == "bfloat16",
            p.device_type == "cuda" and p.compute_capability >= BF16_MIN_CAPABILITY,
        ),
    ),
    (
        "precision == 'float16' => device_type == 'cuda' and compute_capability >= (7, 0)",
        lambda p: _implies(
            p.precision == "float16",
            p.device_type == "cuda" and p.compute_capability >= FP16_MIN_CAPABILITY,
        ),
    ),
    ("use_grad_scaler <=> precision == 'float16'", lambda p: _iff(p.use_grad_scaler, p.precision == "float16")),
    (
        "device_type == 'cpu' => vram_guard_scale == 1",
        lambda p: _implies(p.device_type == "cpu", p.vram_guard_scale == 1.0),
    ),
)


@dataclass(frozen=True, kw_only=True)
class HardwareProfile:
    """Immutable, proof-carrying execution profile.

    An instance exists only if every proposition in ``_PROFILE_PROPOSITIONS``
    holds; see :meth:`proof_certificate`.

    ``batch_size`` is per device; ``gpu_count`` is the number of CUDA devices
    the job spans (0 on CPU/MPS, 1 in single-GPU modes, >= 2 under FSDP).
    """

    mode: str
    device_type: str
    precision: str
    use_grad_scaler: bool
    sharding_strategy: str
    batch_size: int
    n_points: int
    pbr_tile_size: int
    max_joints: int
    gpu_count: int
    device_index: int
    device_name: str
    compute_capability: tuple[int, int]
    total_memory_bytes: int
    free_memory_bytes: int
    memory_source: str
    vram_guard_scale: float
    host_platform: str

    def __post_init__(self) -> None:
        if isinstance(self.compute_capability, list):
            object.__setattr__(self, "compute_capability", tuple(self.compute_capability))
        if _is_strict_int(self.vram_guard_scale):
            object.__setattr__(self, "vram_guard_scale", float(self.vram_guard_scale))
        _prove_all(self, _PROFILE_PROPOSITIONS)

    # -- derived views --------------------------------------------------------

    @property
    def device(self) -> torch.device:
        """The profiled device (may not exist in this process for simulated profiles)."""
        if self.device_type == "cuda" and isinstance(self.device_index, int):
            return torch.device("cuda", self.device_index)
        return torch.device(self.device_type)

    @property
    def torch_dtype(self) -> torch.dtype:
        return _PRECISION_DTYPES[self.precision]

    @property
    def autocast_enabled(self) -> bool:
        return self.precision != "float32"

    @property
    def is_distributed(self) -> bool:
        return self.mode == MODE_RUNPOD_FSDP

    @property
    def global_batch_size(self) -> int:
        return self.batch_size * max(1, self.gpu_count)

    @property
    def vram_guard_active(self) -> bool:
        return self.vram_guard_scale < 1.0

    @property
    def free_memory_gib(self) -> float:
        return self.free_memory_bytes / GIB

    @property
    def total_memory_gib(self) -> float:
        return self.total_memory_bytes / GIB

    # -- proof / serialisation ------------------------------------------------

    def proof_certificate(self) -> tuple[str, ...]:
        """Re-check and return every proposition this instance is a proof of."""
        return _prove_all(self, _PROFILE_PROPOSITIONS)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dictionary (tuples become lists)."""
        payload = dataclasses.asdict(self)
        payload["compute_capability"] = list(self.compute_capability)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HardwareProfile":
        """Inverse of :meth:`to_dict`; every invariant is re-proven on construction."""
        names = {item.name for item in dataclasses.fields(cls)}
        unknown = sorted(set(payload) - names)
        if unknown:
            raise InvariantViolation(f"HardwareProfile.from_dict: unknown fields {unknown}")
        values = dict(payload)
        if "compute_capability" in values:
            values["compute_capability"] = tuple(values["compute_capability"])
        return cls(**values)

    def summary(self) -> str:
        guard = f"{self.vram_guard_scale:.3f}" if self.vram_guard_active else "off"
        return (
            f"mode={self.mode} device={self.device} name='{self.device_name}' "
            f"cap={self.compute_capability[0]}.{self.compute_capability[1]} gpus={self.gpu_count} "
            f"precision={self.precision} grad_scaler={self.use_grad_scaler} "
            f"sharding={self.sharding_strategy} batch={self.batch_size} n_points={self.n_points} "
            f"pbr_tile={self.pbr_tile_size} max_joints={self.max_joints} "
            f"mem={self.free_memory_gib:.2f}/{self.total_memory_gib:.2f}GiB[{self.memory_source}] "
            f"guard={guard} host={self.host_platform}"
        )


# --------------------------------------------------------------------------- #
# SDPA kernel selection
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def _sdpa_kernel_context(plan: Sequence[str]) -> Iterator[tuple[str, ...]]:
    """Enable the SDPA backends named in ``plan`` (``MATH`` is always retained).

    Uses ``torch.nn.attention.sdpa_kernel`` when present, the legacy
    ``torch.backends.cuda.sdp_kernel`` on older PyTorch, and otherwise leaves
    the dispatcher untouched (which is the reference math path).
    """
    requested = tuple(dict.fromkeys(tuple(plan) + _MATH_SDPA_PLAN))
    try:
        attention = importlib.import_module("torch.nn.attention")
    except ImportError:
        attention = None
    sdpa_kernel = getattr(attention, "sdpa_kernel", None)
    backend_enum = getattr(attention, "SDPBackend", None)

    if sdpa_kernel is not None and backend_enum is not None:
        active = tuple(name for name in requested if hasattr(backend_enum, name))
        with sdpa_kernel([getattr(backend_enum, name) for name in active]):
            yield active
        return

    legacy_kernel = getattr(torch.backends.cuda, "sdp_kernel", None)
    if legacy_kernel is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            legacy_context = legacy_kernel(
                enable_flash="FLASH_ATTENTION" in requested,
                enable_math=True,
                enable_mem_efficient="EFFICIENT_ATTENTION" in requested,
            )
        with legacy_context:
            yield tuple(
                name for name in requested if name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH")
            )
        return

    yield _MATH_SDPA_PLAN


# --------------------------------------------------------------------------- #
# Device profiler engine
# --------------------------------------------------------------------------- #


class DeviceProfiler:
    """Detects the execution mode and serves resilience primitives for it.

    Parameters
    ----------
    snapshot:
        Hardware facts to decide on.  ``None`` probes the live machine (and
        honours the ``NOOSURA_FORCE_MODE`` environment variable).
    batch_size, n_points, pbr_tile_size, max_joints:
        Optional overrides of the mode preset (pre-guard values).
    device_index:
        CUDA device used by the single-GPU modes.
    force_mode:
        Pin a mode (for example ``"tiny_local"`` for CPU pytest on a GPU box).
        The mode must be realisable on the snapshot.
    vram_guard_threshold_bytes:
        Free-memory threshold below which workload sizes are scaled down.
    """

    def __init__(
        self,
        snapshot: Optional[HardwareSnapshot] = None,
        *,
        batch_size: Optional[int] = None,
        n_points: Optional[int] = None,
        pbr_tile_size: Optional[int] = None,
        max_joints: Optional[int] = None,
        device_index: int = 0,
        force_mode: Optional[str] = None,
        vram_guard_threshold_bytes: int = VRAM_GUARD_THRESHOLD_BYTES,
    ) -> None:
        for label, value in (
            ("batch_size", batch_size),
            ("n_points", n_points),
            ("pbr_tile_size", pbr_tile_size),
        ):
            if value is not None and not _is_positive_int(value):
                raise InvariantViolation(f"{label} override must be an integer >= 1, got {value!r}")
        if max_joints is not None and not (
            _is_strict_int(max_joints) and MIN_JOINTS <= max_joints <= MAX_JOINTS
        ):
            raise InvariantViolation(
                f"max_joints override must satisfy {MIN_JOINTS} <= max_joints <= {MAX_JOINTS}, got {max_joints!r}"
            )
        if not (_is_strict_int(device_index) and device_index >= 0):
            raise InvariantViolation(f"device_index must be an integer >= 0, got {device_index!r}")
        if not _is_positive_int(vram_guard_threshold_bytes):
            raise InvariantViolation(
                f"vram_guard_threshold_bytes must be an integer >= 1, got {vram_guard_threshold_bytes!r}"
            )
        if snapshot is not None and not isinstance(snapshot, HardwareSnapshot):
            raise InvariantViolation(f"snapshot must be a HardwareSnapshot, got {type(snapshot).__name__}")

        if snapshot is None:
            snapshot = HardwareSnapshot.capture()
            if force_mode is None:
                force_mode = os.environ.get(FORCE_MODE_ENV) or None
        if force_mode is not None and force_mode not in VALID_MODES:
            raise InvariantViolation(f"force_mode {force_mode!r} is not one of {VALID_MODES}")

        self._snapshot: HardwareSnapshot = snapshot
        self._batch_size = batch_size
        self._n_points = n_points
        self._pbr_tile_size = pbr_tile_size
        self._max_joints = max_joints
        self._device_index = device_index
        self._force_mode = force_mode
        self._threshold_bytes = vram_guard_threshold_bytes
        self._profile: HardwareProfile = self._build_profile()

    # -- decisions ------------------------------------------------------------

    @property
    def snapshot(self) -> HardwareSnapshot:
        return self._snapshot

    @staticmethod
    def detect_mode(
        snapshot: HardwareSnapshot,
        force_mode: Optional[str] = None,
        device_index: int = 0,
    ) -> str:
        """Map hardware facts to one of :data:`VALID_MODES`.

        * no accelerator                       -> ``tiny_local``
        * Apple MPS                            -> ``apple_mps``
        * one CUDA GPU, Kaggle host or < 8.0   -> ``kaggle_t4``
        * one CUDA GPU, capability >= 8.0      -> ``runpod_single``
        * two or more CUDA GPUs                -> ``runpod_fsdp`` (``FULL_SHARD``)
        """
        if force_mode is not None:
            if force_mode not in VALID_MODES:
                raise InvariantViolation(f"force_mode {force_mode!r} is not one of {VALID_MODES}")
            realisable = (
                force_mode == MODE_TINY_LOCAL
                or (force_mode == MODE_APPLE_MPS and snapshot.mps_available)
                or (
                    force_mode in (MODE_KAGGLE_T4, MODE_RUNPOD_SINGLE)
                    and snapshot.cuda_available
                    and device_index < snapshot.gpu_count
                )
                or (force_mode == MODE_RUNPOD_FSDP and snapshot.gpu_count >= 2)
            )
            if not realisable:
                raise InvariantViolation(
                    f"force_mode {force_mode!r} is not realisable: cuda_gpus={snapshot.gpu_count}, "
                    f"mps={snapshot.mps_available}, device_index={device_index}"
                )
            return force_mode

        if snapshot.cuda_available:
            if snapshot.gpu_count >= 2:
                return MODE_RUNPOD_FSDP
            if device_index >= snapshot.gpu_count:
                raise InvariantViolation(
                    f"device_index {device_index} is out of range for {snapshot.gpu_count} CUDA device(s)"
                )
            capability = snapshot.compute_capabilities[device_index]
            if snapshot.host_platform == "kaggle" or capability < BF16_MIN_CAPABILITY:
                return MODE_KAGGLE_T4
            return MODE_RUNPOD_SINGLE
        if snapshot.mps_available:
            return MODE_APPLE_MPS
        return MODE_TINY_LOCAL

    def _build_profile(self) -> HardwareProfile:
        snapshot = self._snapshot
        mode = self.detect_mode(snapshot, self._force_mode, self._device_index)
        device_type = _MODE_DEVICE_TYPE[mode]
        preset = MODE_PRESETS[mode]

        batch_size = preset.batch_size if self._batch_size is None else self._batch_size
        n_points = preset.n_points if self._n_points is None else self._n_points
        pbr_tile_size = preset.pbr_tile_size if self._pbr_tile_size is None else self._pbr_tile_size
        max_joints = preset.max_joints if self._max_joints is None else self._max_joints

        if device_type == "cuda":
            if mode == MODE_RUNPOD_FSDP:
                active = tuple(range(snapshot.gpu_count))
                device_index = 0
            else:
                active = (self._device_index,)
                device_index = self._device_index
            # Heterogeneous clusters are bounded by their weakest member.
            capability = min(snapshot.compute_capabilities[index] for index in active)
            memory = min((snapshot.gpu_memory[index] for index in active), key=lambda item: item.free_bytes)
            device_name = ", ".join(sorted({snapshot.gpu_names[index] for index in active}))
            gpu_count = len(active)
        elif device_type == "mps":
            capability = (0, 0)
            memory = snapshot.system_memory
            device_name = "Apple MPS"
            gpu_count = 0
            device_index = 0
        else:
            capability = (0, 0)
            memory = snapshot.system_memory
            device_name = "cpu"
            gpu_count = 0
            device_index = 0

        precision, use_grad_scaler = negotiate_precision(device_type, capability, snapshot.bf16_supported)

        if device_type == "cpu":
            # tiny_local is already the minimal footprint and must stay
            # deterministic for pytest; RAM is reported but never rescales it.
            sizes = GuardedSizes(batch_size, n_points, pbr_tile_size, 1.0)
        else:
            sizes = scale_for_free_memory(
                memory.free_bytes, batch_size, n_points, pbr_tile_size, self._threshold_bytes
            )

        return HardwareProfile(
            mode=mode,
            device_type=device_type,
            precision=precision,
            use_grad_scaler=use_grad_scaler,
            sharding_strategy="FULL_SHARD" if mode == MODE_RUNPOD_FSDP else "NO_SHARD",
            batch_size=sizes.batch_size,
            n_points=sizes.n_points,
            pbr_tile_size=sizes.pbr_tile_size,
            max_joints=max_joints,
            gpu_count=gpu_count,
            device_index=device_index,
            device_name=device_name,
            compute_capability=capability,
            total_memory_bytes=memory.total_bytes,
            free_memory_bytes=memory.free_bytes,
            memory_source=memory.source,
            vram_guard_scale=sizes.scale,
            host_platform=snapshot.host_platform,
        )

    def profile(self, refresh: bool = False) -> HardwareProfile:
        """Return the profile.  ``refresh=True`` re-probes live memory first,
        so the VRAM guard tracks the current free memory between jobs."""
        if refresh:
            if self._snapshot.is_live:
                self._snapshot = HardwareSnapshot.capture()
            self._profile = self._build_profile()
        return self._profile

    # -- runtime bindings -----------------------------------------------------

    def is_runtime_live(self) -> bool:
        """True when the profiled device physically exists in this process."""
        profile = self._profile
        if profile.device_type == "cuda":
            return _cuda_is_usable() and profile.device_index < torch.cuda.device_count()
        if profile.device_type == "mps":
            return _mps_is_usable()
        return True

    def runtime_device(self) -> torch.device:
        """The profiled device, or CPU when that device is absent (simulated profiles)."""
        return self._profile.device if self.is_runtime_live() else torch.device("cpu")

    def query_memory(self) -> MemoryReading:
        """Live free/total memory of the runtime device (system RAM on CPU/MPS)."""
        device = self.runtime_device()
        return query_device_memory(device.type, device.index or 0)

    def make_grad_scaler(self) -> Any:
        """A ``GradScaler`` that is enabled exactly when the profile runs ``float16``
        on a live CUDA device; otherwise a transparent pass-through scaler."""
        device_type = self.runtime_device().type
        enabled = self._profile.use_grad_scaler and device_type == "cuda"
        amp_scaler = getattr(torch.amp, "GradScaler", None)
        if amp_scaler is not None:
            return amp_scaler(device_type if device_type == "cuda" else "cpu", enabled=enabled)
        return torch.cuda.amp.GradScaler(enabled=enabled)

    def fsdp_sharding_strategy(self) -> Any:
        """``torch.distributed.fsdp.ShardingStrategy`` member for this profile
        (``FULL_SHARD`` in ``runpod_fsdp`` mode, ``NO_SHARD`` otherwise)."""
        fsdp = importlib.import_module("torch.distributed.fsdp")
        return fsdp.ShardingStrategy[self._profile.sharding_strategy]

    # -- context managers -----------------------------------------------------

    def sdpa_backend_plan(self, prefer_fused: bool = True) -> tuple[str, ...]:
        """Ordered SDPA backends for the runtime device; always ends in ``MATH``."""
        if prefer_fused and self.runtime_device().type == "cuda":
            return _FUSED_SDPA_PLAN
        return _MATH_SDPA_PLAN

    @contextlib.contextmanager
    def sdpa_safe_context(self, prefer_fused: bool = True) -> Iterator[tuple[str, ...]]:
        """Scope ``scaled_dot_product_attention`` to kernels that cannot fail.

        On live CUDA the fused kernels (flash, memory-efficient) are enabled
        with the math kernel kept as the guaranteed fallback; on CPU/MPS only
        the math kernel is selected.  Yields the active backend names and
        restores the previous global kernel flags on exit, including on error.
        """
        with _sdpa_kernel_context(self.sdpa_backend_plan(prefer_fused)) as active:
            yield active

    def autocast_context(self, enabled: bool = True) -> ContextManager[Any]:
        """``torch.autocast`` at the negotiated precision.

        Disabled (an exact no-op) for ``float32`` profiles, when
        ``enabled=False``, or when the profiled accelerator is not live.
        """
        profile = self._profile
        if enabled and profile.autocast_enabled and self.is_runtime_live() and profile.device_type == "cuda":
            return torch.autocast(device_type="cuda", dtype=profile.torch_dtype, enabled=True)
        return torch.autocast(device_type="cpu", enabled=False)

    def reclaim_memory(self) -> dict[str, int]:
        """Post-job cleanup: Python GC, then ``torch.cuda.empty_cache()`` (or the
        MPS equivalent).  Returns before/after free-memory statistics."""
        before = self.query_memory()
        collected = gc.collect()
        if _cuda_is_usable():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        elif _mps_is_usable() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        after = self.query_memory()
        return {
            "gc_collected": int(collected),
            "free_before_bytes": before.free_bytes,
            "free_after_bytes": after.free_bytes,
            "reclaimed_bytes": max(0, after.free_bytes - before.free_bytes),
        }

    @contextlib.contextmanager
    def job_context(self, prefer_fused: bool = True) -> Iterator[HardwareProfile]:
        """Run one job under the safe SDPA kernels and always reclaim memory after it."""
        try:
            with self.sdpa_safe_context(prefer_fused):
                yield self._profile
        finally:
            self.reclaim_memory()

    def describe(self) -> str:
        origin = "live" if self._snapshot.is_live else "simulated"
        return f"DeviceProfiler[{origin}] {self._profile.summary()}"

    def __repr__(self) -> str:
        return f"<{self.describe()}>"


# --------------------------------------------------------------------------- #
# Process-wide default profiler
# --------------------------------------------------------------------------- #

_DEFAULT_PROFILER: Optional[DeviceProfiler] = None


def get_device_profiler(refresh: bool = False) -> DeviceProfiler:
    """Process-wide live :class:`DeviceProfiler` (created on first use)."""
    global _DEFAULT_PROFILER
    if _DEFAULT_PROFILER is None:
        _DEFAULT_PROFILER = DeviceProfiler()
    elif refresh:
        _DEFAULT_PROFILER.profile(refresh=True)
    return _DEFAULT_PROFILER


def get_hardware_profile(refresh: bool = False) -> HardwareProfile:
    """Profile of the process-wide live profiler."""
    return get_device_profiler(refresh=refresh).profile()


# --------------------------------------------------------------------------- #
# Self-verification suite
# --------------------------------------------------------------------------- #


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _expect_violation(action: Callable[[], Any], label: str) -> None:
    try:
        action()
    except InvariantViolation:
        return
    raise AssertionError(f"expected InvariantViolation for: {label}")


def _valid_profile_kwargs() -> dict[str, Any]:
    return DeviceProfiler(HardwareSnapshot.simulate()).profile().to_dict()


def _check_live_profile() -> str:
    profiler = DeviceProfiler()
    profile = profiler.profile()
    forced = os.environ.get(FORCE_MODE_ENV)
    if forced:
        _expect(profile.mode == forced, f"live mode {profile.mode} ignores {FORCE_MODE_ENV}={forced}")
    elif torch.cuda.is_available():
        _expect(profile.device_type == "cuda", "CUDA is available but the live profile is not CUDA")
    elif _mps_is_usable():
        _expect(profile.mode == MODE_APPLE_MPS, "MPS is available but mode is not apple_mps")
    else:
        _expect(profile.mode == MODE_TINY_LOCAL, f"CPU-only host resolved to {profile.mode}")
        _expect(profile.precision == "float32" and not profile.use_grad_scaler, "CPU must be float32")
    _expect(profiler.is_runtime_live(), "live profile must bind to a live device")
    _expect(len(profile.proof_certificate()) == len(_PROFILE_PROPOSITIONS), "incomplete proof certificate")
    refreshed = profiler.profile(refresh=True)
    _expect(refreshed.mode == profile.mode, "refresh changed the detected mode")
    _expect(get_hardware_profile().mode == profile.mode, "default profiler disagrees with a fresh one")
    return profile.summary()


def _check_tiny_local() -> str:
    profile = DeviceProfiler(HardwareSnapshot.simulate()).profile()
    preset = MODE_PRESETS[MODE_TINY_LOCAL]
    _expect(profile.mode == MODE_TINY_LOCAL and profile.device == torch.device("cpu"), "expected CPU tiny_local")
    _expect(profile.precision == "float32" and profile.torch_dtype is torch.float32, "CPU precision")
    _expect(not profile.use_grad_scaler and not profile.autocast_enabled, "CPU must not scale/autocast")
    _expect(profile.sharding_strategy == "NO_SHARD" and profile.gpu_count == 0, "CPU sharding/gpu_count")
    _expect(
        (profile.batch_size, profile.n_points, profile.pbr_tile_size, profile.max_joints)
        == (preset.batch_size, preset.n_points, preset.pbr_tile_size, preset.max_joints),
        "tiny_local must equal its preset",
    )
    starved = DeviceProfiler(HardwareSnapshot.simulate(system_free_gib=0.5, system_total_gib=8.0)).profile()
    _expect(starved.batch_size == preset.batch_size and not starved.vram_guard_active, "tiny_local is fixed")
    return f"{profile.precision}, batch={profile.batch_size}, n_points={profile.n_points}"


def _check_apple_mps() -> str:
    roomy = DeviceProfiler(HardwareSnapshot.simulate(mps_available=True, system_free_gib=24.0)).profile()
    _expect(roomy.mode == MODE_APPLE_MPS and roomy.device == torch.device("mps"), "expected apple_mps")
    _expect(roomy.precision == "float32" and not roomy.use_grad_scaler, "MPS must be float32 without scaler")
    _expect(roomy.gpu_count == 0 and roomy.sharding_strategy == "NO_SHARD", "MPS gpu_count/sharding")
    _expect(not roomy.vram_guard_active and roomy.batch_size == MODE_PRESETS[MODE_APPLE_MPS].batch_size, "MPS preset")
    tight = DeviceProfiler(
        HardwareSnapshot.simulate(mps_available=True, system_free_gib=2.0, system_total_gib=8.0)
    ).profile()
    _expect(tight.vram_guard_active and tight.batch_size == 1 and tight.n_points == 512, "MPS unified guard")
    return f"float32, guard at 2GiB -> batch={tight.batch_size}, n_points={tight.n_points}, tile={tight.pbr_tile_size}"


def _check_kaggle_t4() -> str:
    t4 = DeviceProfiler(
        HardwareSnapshot.simulate([("Tesla T4", (7, 5), 14.5, 15.0)], host_platform="kaggle")
    ).profile()
    _expect(t4.mode == MODE_KAGGLE_T4 and t4.device == torch.device("cuda", 0), "expected kaggle_t4")
    _expect(t4.precision == "float16" and t4.use_grad_scaler and t4.torch_dtype is torch.float16, "T4 fp16")
    _expect(t4.sharding_strategy == "NO_SHARD" and t4.gpu_count == 1 and not t4.vram_guard_active, "T4 layout")
    v100 = DeviceProfiler(HardwareSnapshot.simulate([("Tesla V100-SXM2-16GB", (7, 0), 15.5, 16.0)])).profile()
    _expect(v100.mode == MODE_KAGGLE_T4 and v100.precision == "float16" and v100.use_grad_scaler, "V100 fp16")
    emulated = DeviceProfiler(
        HardwareSnapshot.simulate([("Tesla T4", (7, 5), 14.5, 15.0)], bf16_supported=True)
    ).profile()
    _expect(emulated.precision == "float16", "emulated bf16 on Turing must still negotiate float16")
    p100 = DeviceProfiler(HardwareSnapshot.simulate([("Tesla P100-PCIE-16GB", (6, 0), 15.5, 16.0)])).profile()
    _expect(p100.precision == "float32" and not p100.use_grad_scaler, "pre-Volta must be float32")
    return "T4/V100 -> float16+GradScaler, emulated bf16 rejected, P100 -> float32"


def _check_runpod_single() -> str:
    a100 = DeviceProfiler(HardwareSnapshot.simulate([("NVIDIA A100-SXM4-80GB", (8, 0), 78.0, 80.0)])).profile()
    _expect(a100.mode == MODE_RUNPOD_SINGLE and a100.precision == "bfloat16", "A100 must be bf16 runpod_single")
    _expect(not a100.use_grad_scaler and a100.torch_dtype is torch.bfloat16, "bf16 needs no scaler")
    h100 = DeviceProfiler(HardwareSnapshot.simulate([("NVIDIA H100 80GB HBM3", (9, 0), 79.0, 80.0)])).profile()
    _expect(h100.mode == MODE_RUNPOD_SINGLE and h100.precision == "bfloat16", "H100 must be bf16")
    no_bf16 = DeviceProfiler(
        HardwareSnapshot.simulate([("NVIDIA RTX A5000", (8, 6), 23.0, 24.0)], bf16_supported=False)
    ).profile()
    _expect(no_bf16.precision == "float16" and no_bf16.use_grad_scaler, "bf16 probe False must fall to fp16")
    kaggle_host = DeviceProfiler(
        HardwareSnapshot.simulate([("NVIDIA L4", (8, 9), 22.0, 22.5)], host_platform="kaggle")
    ).profile()
    _expect(kaggle_host.mode == MODE_KAGGLE_T4 and kaggle_host.precision == "bfloat16", "Kaggle host routing")
    return "A100/H100 -> bfloat16 (no scaler), failed bf16 probe -> float16"


def _check_runpod_fsdp() -> str:
    quad = DeviceProfiler(
        HardwareSnapshot.simulate([("NVIDIA H100 80GB HBM3", (9, 0), 79.0, 80.0)] * 4, host_platform="runpod")
    )
    profile = quad.profile()
    _expect(profile.mode == MODE_RUNPOD_FSDP and profile.sharding_strategy == "FULL_SHARD", "expected FSDP")
    _expect(profile.gpu_count == 4 and profile.is_distributed, "FSDP must span all GPUs")
    _expect(profile.global_batch_size == 4 * profile.batch_size, "global batch = per-device batch * gpus")
    _expect(profile.precision == "bfloat16" and not profile.use_grad_scaler, "Hopper FSDP must be bf16")
    _expect(quad.fsdp_sharding_strategy().name == "FULL_SHARD", "torch ShardingStrategy.FULL_SHARD")
    dual_t4 = DeviceProfiler(
        HardwareSnapshot.simulate([("Tesla T4", (7, 5), 14.5, 15.0)] * 2, host_platform="kaggle")
    ).profile()
    _expect(dual_t4.mode == MODE_RUNPOD_FSDP and dual_t4.precision == "float16" and dual_t4.use_grad_scaler,
            "T4 x2 must be FSDP with float16 + GradScaler")
    mixed = DeviceProfiler(
        HardwareSnapshot.simulate(
            [("NVIDIA A100-SXM4-80GB", (8, 0), 70.0, 80.0), ("Tesla T4", (7, 5), 4.0, 15.0)],
            bf16_supported=True,
        )
    ).profile()
    _expect(mixed.precision == "float16" and mixed.compute_capability == (7, 5), "weakest GPU bounds precision")
    _expect(mixed.free_memory_bytes == 4 * GIB and mixed.vram_guard_scale == 0.5, "weakest GPU bounds memory")
    single = DeviceProfiler(HardwareSnapshot.simulate([("NVIDIA A100-SXM4-80GB", (8, 0), 78.0, 80.0)]))
    _expect(single.fsdp_sharding_strategy().name == "NO_SHARD", "single GPU must be NO_SHARD")
    return f"4x H100 -> FULL_SHARD bf16 global_batch={profile.global_batch_size}; T4 x2 -> FULL_SHARD fp16"


def _check_vram_guard() -> str:
    def t4_profile(free_gib: float) -> HardwareProfile:
        return DeviceProfiler(HardwareSnapshot.simulate([("Tesla T4", (7, 5), free_gib, 15.0)])).profile()

    preset = MODE_PRESETS[MODE_KAGGLE_T4]
    for free_gib in (8.0, 12.0, 15.0):
        roomy = t4_profile(free_gib)
        _expect(
            (roomy.batch_size, roomy.n_points, roomy.pbr_tile_size, roomy.vram_guard_scale)
            == (preset.batch_size, preset.n_points, preset.pbr_tile_size, 1.0),
            f"guard must be inactive at {free_gib} GiB free",
        )
    half = t4_profile(4.0)
    _expect(half.vram_guard_scale == 0.5, "4 GiB free must give scale 0.5")
    _expect((half.batch_size, half.n_points, half.pbr_tile_size) == (4, 4096, 128), "scale 0.5 sizes")
    empty = t4_profile(0.0)
    _expect((empty.batch_size, empty.n_points, empty.pbr_tile_size) == (1, MIN_N_POINTS, MIN_PBR_TILE_SIZE),
            "zero free memory must clamp to the floors")
    _expect(empty.vram_guard_scale == MIN_GUARD_SCALE, "scale must clamp to MIN_GUARD_SCALE")

    previous = scale_for_free_memory(0, 16, 16384, 512)
    for step in range(1, 129):
        current = scale_for_free_memory(step * VRAM_GUARD_THRESHOLD_BYTES // 128, 16, 16384, 512)
        _expect(
            current.batch_size >= previous.batch_size
            and current.n_points >= previous.n_points
            and current.pbr_tile_size >= previous.pbr_tile_size
            and current.scale >= previous.scale,
            f"guard is not monotone at step {step}",
        )
        _expect(1 <= current.batch_size <= 16 and 1 <= current.n_points <= 16384, "guard left its bounds")
        _expect(current.pbr_tile_size & (current.pbr_tile_size - 1) == 0, "tile must stay a power of two")
        previous = current
    _expect(previous == GuardedSizes(16, 16384, 512, 1.0), "full memory must restore the request exactly")

    tiny = scale_for_free_memory(GIB, 1, 100, 16)
    _expect(tiny == GuardedSizes(1, 100, 16, 0.125), "floors must never exceed the requested sizes")
    custom = DeviceProfiler(
        HardwareSnapshot.simulate([("NVIDIA A100-SXM4-80GB", (8, 0), 12.0, 80.0)]),
        vram_guard_threshold_bytes=24 * GIB,
        batch_size=64,
    ).profile()
    _expect(custom.vram_guard_scale == 0.5 and custom.batch_size == 32, "custom threshold and override")
    _expect_violation(lambda: scale_for_free_memory(-1, 8, 8192, 256), "negative free bytes")
    _expect_violation(lambda: scale_for_free_memory(GIB, 0, 8192, 256), "zero batch")
    return f"4GiB -> batch={half.batch_size}, n_points={half.n_points}, tile={half.pbr_tile_size}; monotone over 129 levels"


def _check_invariants() -> str:
    base = _valid_profile_kwargs()
    _expect(HardwareProfile.from_dict(base) == HardwareProfile.from_dict(dict(base)), "from_dict determinism")
    refutations: list[tuple[str, dict[str, Any]]] = [
        ("batch_size = 0", {"batch_size": 0}),
        ("batch_size = -4", {"batch_size": -4}),
        ("batch_size = True", {"batch_size": True}),
        ("batch_size = 2.0", {"batch_size": 2.0}),
        ("n_points = 0", {"n_points": 0}),
        ("pbr_tile_size = -1", {"pbr_tile_size": -1}),
        ("precision = float64", {"precision": "float64"}),
        ("precision = FLOAT32", {"precision": "FLOAT32"}),
        ("precision = None", {"precision": None}),
        ("max_joints = 0", {"max_joints": 0}),
        ("max_joints = 65", {"max_joints": 65}),
        ("max_joints = 8.0", {"max_joints": 8.0}),
        ("mode = unknown", {"mode": "colab"}),
        ("mode/device mismatch", {"device_type": "cuda"}),
        ("float16 on cpu", {"precision": "float16", "use_grad_scaler": True}),
        ("bfloat16 on cpu", {"precision": "bfloat16"}),
        ("scaler without float16", {"use_grad_scaler": True}),
        ("FULL_SHARD outside fsdp", {"sharding_strategy": "FULL_SHARD"}),
        ("gpu_count on cpu", {"gpu_count": 1}),
        ("free > total", {"free_memory_bytes": base["total_memory_bytes"] + 1}),
        ("total = 0", {"total_memory_bytes": 0, "free_memory_bytes": 0}),
        ("guard scale = 0", {"vram_guard_scale": 0.0}),
        ("guard scale > 1", {"vram_guard_scale": 1.5}),
        ("capability on cpu", {"compute_capability": (7, 5)}),
        ("device_index on cpu", {"device_index": 1}),
        ("empty device name", {"device_name": ""}),
    ]
    for label, patch in refutations:
        _expect_violation(lambda patch=patch: HardwareProfile.from_dict({**base, **patch}), label)

    cuda = DeviceProfiler(HardwareSnapshot.simulate([("Tesla T4", (7, 5), 14.5, 15.0)])).profile().to_dict()
    _expect_violation(lambda: HardwareProfile.from_dict({**cuda, "precision": "bfloat16", "use_grad_scaler": False}),
                      "bfloat16 on capability 7.5")
    _expect_violation(lambda: HardwareProfile.from_dict({**cuda, "use_grad_scaler": False}), "float16 without scaler")
    _expect_violation(lambda: HardwareProfile.from_dict({**cuda, "gpu_count": 2}), "two GPUs outside fsdp")
    _expect_violation(lambda: HardwareProfile.from_dict({**cuda, "unknown_field": 1}), "unknown field")

    for joints in (MIN_JOINTS, MAX_JOINTS):
        _expect(HardwareProfile.from_dict({**base, "max_joints": joints}).max_joints == joints, "joint boundary")
        _expect(DeviceProfiler(HardwareSnapshot.simulate(), max_joints=joints).profile().max_joints == joints,
                "joint override boundary")
    for bad_joints in (0, 65, -1, True):
        _expect_violation(lambda bad=bad_joints: DeviceProfiler(HardwareSnapshot.simulate(), max_joints=bad),
                          f"max_joints override {bad_joints!r}")
    _expect_violation(lambda: DeviceProfiler(HardwareSnapshot.simulate(), batch_size=0), "batch override 0")
    _expect_violation(lambda: MemoryReading(2, 1, "x"), "free > total reading")
    _expect_violation(lambda: ModePreset(1, 1, 1, 65), "preset joints 65")
    _expect_violation(
        lambda: HardwareSnapshot(cuda_available=True, mps_available=False, system_memory=MemoryReading(1, 2, "x")),
        "cuda without devices",
    )
    _expect_violation(lambda: negotiate_precision("tpu"), "unknown device type")

    profile = HardwareProfile.from_dict(base)
    try:
        profile.batch_size = 99  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        frozen = True
    else:
        frozen = False
    _expect(frozen, "HardwareProfile must be immutable")
    violation = InvariantViolation("x")
    _expect(isinstance(violation, AssertionError) and isinstance(violation, ValueError), "violation hierarchy")
    for mode, preset in MODE_PRESETS.items():
        _expect(mode in VALID_MODES and MIN_JOINTS <= preset.max_joints <= MAX_JOINTS, f"preset {mode}")
    _expect(set(MODE_PRESETS) == set(VALID_MODES), "every mode needs a preset")
    return f"{len(refutations) + 13} ill-typed constructions refuted, {len(_PROFILE_PROPOSITIONS)} propositions proven"


def _check_forced_modes() -> str:
    gpu_box = HardwareSnapshot.simulate(
        [("NVIDIA A100-SXM4-80GB", (8, 0), 78.0, 80.0), ("NVIDIA A100-SXM4-80GB", (8, 0), 6.0, 80.0)]
    )
    forced_cpu = DeviceProfiler(gpu_box, force_mode=MODE_TINY_LOCAL).profile()
    _expect(forced_cpu.mode == MODE_TINY_LOCAL and forced_cpu.precision == "float32", "forced tiny_local")
    second = DeviceProfiler(gpu_box, force_mode=MODE_RUNPOD_SINGLE, device_index=1).profile()
    _expect(second.device == torch.device("cuda", 1) and second.gpu_count == 1, "forced single on cuda:1")
    _expect(second.vram_guard_scale == 0.75 and second.batch_size == 12, "guard must read the selected device")
    _expect(DeviceProfiler(gpu_box).profile().mode == MODE_RUNPOD_FSDP, "unforced dual GPU must be FSDP")
    cpu_box = HardwareSnapshot.simulate()
    for mode in (MODE_APPLE_MPS, MODE_KAGGLE_T4, MODE_RUNPOD_SINGLE, MODE_RUNPOD_FSDP):
        _expect_violation(lambda mode=mode: DeviceProfiler(cpu_box, force_mode=mode), f"force {mode} on CPU box")
    _expect_violation(lambda: DeviceProfiler(cpu_box, force_mode="warp_drive"), "unknown forced mode")
    _expect_violation(lambda: DeviceProfiler(gpu_box, force_mode=MODE_KAGGLE_T4, device_index=2), "index out of range")
    return "tiny_local pinned on a GPU box; unrealisable modes rejected"


def _check_serialisation() -> str:
    import json

    count = 0
    for snapshot in (
        HardwareSnapshot.simulate(),
        HardwareSnapshot.simulate(mps_available=True),
        HardwareSnapshot.simulate([("Tesla T4", (7, 5), 3.0, 15.0)]),
        HardwareSnapshot.simulate([("NVIDIA H100 80GB HBM3", (9, 0), 79.0, 80.0)] * 2),
    ):
        profile = DeviceProfiler(snapshot).profile()
        restored = HardwareProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
        _expect(restored == profile and hash(restored) == hash(profile), f"JSON round trip for {profile.mode}")
        _expect(profile.mode in profile.summary(), "summary must name the mode")
        count += 1
    return f"{count} profiles survive a JSON round trip"


def _check_memory_queries() -> str:
    reading = query_system_memory()
    _expect(reading.total_bytes > 0 and 0 <= reading.free_bytes <= reading.total_bytes, "system memory reading")
    os_free, os_total = _query_system_memory_os()
    _expect(0 <= os_free <= os_total and os_total > 0, "os fallback reading")
    if psutil is not None:
        _expect(reading.source == "psutil", "psutil must be the primary probe")
        _expect(abs(os_total - reading.total_bytes) <= 0.05 * reading.total_bytes, "psutil and os totals disagree")
    cpu_reading = query_device_memory("cpu")
    _expect(cpu_reading.source in ("psutil", "os"), "CPU query must use system RAM")
    cuda_reading = query_device_memory("cuda", 0)
    if torch.cuda.is_available():
        _expect(cuda_reading.source == "cuda.mem_get_info", "live CUDA must use mem_get_info")
    else:
        _expect(cuda_reading.source in ("psutil", "os"), "absent CUDA must fall back to system RAM")
    _expect(query_device_memory("cuda", 9999).total_bytes > 0, "out-of-range CUDA index must fall back")
    return f"{reading.free_gib:.2f}/{reading.total_gib:.2f}GiB via {reading.source}; os fallback {os_total / GIB:.2f}GiB"


def _sdp_flags() -> tuple[bool, bool, bool]:
    return (
        bool(torch.backends.cuda.flash_sdp_enabled()),
        bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        bool(torch.backends.cuda.math_sdp_enabled()),
    )


def _check_sdpa_context() -> str:
    live = DeviceProfiler()
    device = live.runtime_device()
    generator = torch.Generator().manual_seed(1234)
    query, key, value = (torch.randn(2, 4, 16, 8, generator=generator).to(device) for _ in range(3))
    reference = torch.softmax(query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1]), dim=-1) @ value

    flags_before = _sdp_flags()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for prefer_fused in (True, False):
            with live.sdpa_safe_context(prefer_fused=prefer_fused) as active:
                _expect(active[-1] == "MATH", "MATH must be the final fallback kernel")
                _expect(torch.backends.cuda.math_sdp_enabled(), "math kernel must be enabled in scope")
                output = torch.nn.functional.scaled_dot_product_attention(query, key, value)
            _expect(torch.allclose(output, reference, atol=1e-4, rtol=1e-4), "SDPA deviates from reference")
            _expect(_sdp_flags() == flags_before, "SDPA kernel flags were not restored")
        try:
            with live.sdpa_safe_context():
                raise KeyError("probe")
        except KeyError:
            _expect(_sdp_flags() == flags_before, "SDPA kernel flags leaked after an exception")
        simulated = DeviceProfiler(HardwareSnapshot.simulate([("Tesla T4", (7, 5), 14.5, 15.0)]))
        if not torch.cuda.is_available():
            _expect(simulated.sdpa_backend_plan() == _MATH_SDPA_PLAN, "absent CUDA must plan MATH only")
        with simulated.sdpa_safe_context() as active:
            _expect("MATH" in active, "simulated profile must keep the math kernel")
            simulated_out = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        _expect(torch.allclose(simulated_out, reference, atol=1e-4, rtol=1e-4), "simulated SDPA deviates")
    max_error = float((output - reference).abs().max())
    return f"kernels={'+'.join(live.sdpa_backend_plan())} on {device}, max |err|={max_error:.2e}, flags restored"


def _check_autocast_and_training() -> str:
    live = DeviceProfiler()
    profile = live.profile()
    device = live.runtime_device()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        torch.manual_seed(7)
        model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        scaler = live.make_grad_scaler()
        _expect(scaler.is_enabled() == (profile.use_grad_scaler and device.type == "cuda"), "scaler enablement")
        inputs = torch.randn(64, 8, device=device)
        targets = torch.sin(inputs.sum(dim=1, keepdim=True))
        losses: list[float] = []
        with live.job_context() as job_profile:
            _expect(job_profile is profile, "job_context must yield the profile")
            for _ in range(40):
                optimizer.zero_grad(set_to_none=True)
                with live.autocast_context():
                    prediction = model(inputs)
                    loss = torch.nn.functional.mse_loss(prediction.float(), targets)
                if profile.autocast_enabled and device.type == "cuda":
                    _expect(prediction.dtype is profile.torch_dtype, "autocast dtype mismatch")
                else:
                    _expect(prediction.dtype is torch.float32, "disabled autocast must stay float32")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
        _expect(all(math.isfinite(item) for item in losses), "training produced a non-finite loss")
        _expect(losses[-1] < 0.5 * losses[0], f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}")

        with live.autocast_context(enabled=False):
            _expect(model(inputs).dtype is torch.float32, "autocast(enabled=False) must be a no-op")

        for gpus in ([("Tesla T4", (7, 5), 14.5, 15.0)], [("NVIDIA H100 80GB HBM3", (9, 0), 79.0, 80.0)] * 2):
            simulated = DeviceProfiler(HardwareSnapshot.simulate(gpus))
            if torch.cuda.is_available():
                continue
            _expect(not simulated.is_runtime_live(), "simulated CUDA must not be live on a CPU host")
            _expect(simulated.runtime_device() == torch.device("cpu"), "simulated runtime device must be CPU")
            _expect(not simulated.make_grad_scaler().is_enabled(), "scaler must be disabled without live CUDA")
            with simulated.autocast_context():
                _expect(model(inputs).dtype is torch.float32, "simulated autocast must degrade to float32")
    return f"{len(losses)} optimiser steps on {device}: loss {losses[0]:.4f} -> {losses[-1]:.4f}"


def _check_reclaim_memory() -> str:
    live = DeviceProfiler()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stats = live.reclaim_memory()
        _expect(set(stats) == {"gc_collected", "free_before_bytes", "free_after_bytes", "reclaimed_bytes"},
                "reclaim statistics keys")
        _expect(all(_is_strict_int(item) and item >= 0 for item in stats.values()), "reclaim statistics values")

        calls: list[int] = []
        original = live.reclaim_memory

        def counting_reclaim() -> dict[str, int]:
            calls.append(1)
            return original()

        live.reclaim_memory = counting_reclaim  # type: ignore[method-assign]
        flags_before = _sdp_flags()
        try:
            with live.job_context():
                raise RuntimeError("simulated job failure")
        except RuntimeError:
            _expect(len(calls) == 1, "job_context must reclaim memory after a failed job")
        with live.job_context():
            torch.zeros(4, 4, device=live.runtime_device()).sum()
        _expect(len(calls) == 2 and _sdp_flags() == flags_before, "job_context must reclaim after every job")
        DeviceProfiler(HardwareSnapshot.simulate([("Tesla T4", (7, 5), 14.5, 15.0)])).reclaim_memory()
    return f"gc_collected={stats['gc_collected']}, free_after={stats['free_after_bytes'] / GIB:.2f}GiB"


def _run_self_verification() -> int:
    checks: tuple[tuple[str, Callable[[], str]], ...] = (
        ("live hardware profile", _check_live_profile),
        ("mode tiny_local (CPU)", _check_tiny_local),
        ("mode apple_mps", _check_apple_mps),
        ("mode kaggle_t4 (Volta/Turing)", _check_kaggle_t4),
        ("mode runpod_single (Ampere/Hopper)", _check_runpod_single),
        ("mode runpod_fsdp (FULL_SHARD)", _check_runpod_fsdp),
        ("dynamic VRAM OOM guard", _check_vram_guard),
        ("Curry-Howard invariants", _check_invariants),
        ("forced modes", _check_forced_modes),
        ("serialisation round trip", _check_serialisation),
        ("memory queries (psutil / os)", _check_memory_queries),
        ("sdpa_safe_context", _check_sdpa_context),
        ("autocast_context + GradScaler training", _check_autocast_and_training),
        ("reclaim_memory + job_context", _check_reclaim_memory),
    )
    print(f"device_profiler self-verification (torch {torch.__version__}, python {sys.version.split()[0]})")
    failures = 0
    for name, check in checks:
        try:
            detail = check()
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"[PASS] {name}: {detail}")
    passed = len(checks) - failures
    print(f"RESULT: {passed}/{len(checks)} checks passed" + ("" if failures == 0 else f", {failures} FAILED"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_run_self_verification())
