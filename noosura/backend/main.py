"""Noosura production FastAPI backend: R2 presigned uploads, firewall-screened ingestion, Ray/NATS studio jobs, ZK-attested downloads."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import hmac
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, AsyncIterator, Dict, List, Mapping, Optional
from urllib.parse import quote, urlsplit

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from noosura import __version__
from noosura.ai_models.runtime_shields import FirewallViolation, ByzantineImmuneFirewall, release_vram, verify_attestation
from noosura.backend.ray_nats_worker import NoosuraWorkerService, WorkerConfig

log = logging.getLogger("noosura.backend")

# Default TorchInductor cache directory inside the container (RunPod Serverless has no
# /runpod-volume without a Network Volume); FlashBoot snapshots this path so warm boots
# skip recompiling the 4K studio kernels.
_DEFAULT_TORCH_CACHE = "/opt/noosura_cache/torch_cache" if os.name == "posix" else str(Path(tempfile.gettempdir()) / "noosura_torch_cache")

# Runtime device-patch guard: wraps noosura.architecture.active_inference_lagrangian.build_rig once per process.
_noosura_patched = False


def _patch_build_rig_device() -> bool:
    """Shim ``active_inference_lagrangian.build_rig`` at runtime.

    The stock function builds a boolean ``torch.eye(n)`` on CPU while ``positions``
    may arrive on ``cuda:0``, so ``dist.masked_fill(eye, ...)`` raises
    ``RuntimeError: expected self and mask to be on the same device``.  We are not
    allowed to edit ``noosura/architecture``, so we wrap it here: move the inputs to
    CPU, compute, then hand the resulting ``ArticulatedRig`` back on the original
    CUDA device (``device`` is forwarded unchanged so the final ``.to(device)`` lands
    on ``cuda:0``).
    """
    global _noosura_patched
    if _noosura_patched:
        return True
    try:
        import torch as _torch
        from noosura.architecture import active_inference_lagrangian as _ail
    except Exception:
        return False
    _original_build_rig = _ail.build_rig

    def _safe_build_rig(positions, masses=None, feet=None, *, cutoff=0.8, min_degree=3, stiffness=1.5e4,
                        floor=0.0, device=None, dtype=None):
        if dtype is None:
            dtype = _torch.float64
        target = device
        if target is None:
            for src in (positions, masses, feet):
                if isinstance(src, _torch.Tensor) and src.device.type == "cuda":
                    target = src.device
                    break

        def _cpu(x):
            return x.detach().cpu() if isinstance(x, _torch.Tensor) and x.device.type != "cpu" else x

        return _original_build_rig(_cpu(positions), _cpu(masses), _cpu(feet),
                                   cutoff=cutoff, min_degree=min_degree, stiffness=stiffness,
                                   floor=floor, device=target, dtype=dtype)

    _ail.build_rig = _safe_build_rig
    _noosura_patched = True
    return True


TERMINAL = frozenset({"completed", "failed", "rejected"})
ACTIVE = frozenset({"queued", "processing"})
FORMATS: Dict[str, tuple] = {"usd": ("model/vnd.usd", ".usdc"), "glb": ("model/gltf-binary", ".glb"), "attestation": ("application/json", ".zk.json")}
RESULT_KEYS = ("name", "status", "stages", "verified", "attestation_ok", "r2_keys", "suite_etag", "compiled", "precision", "elapsed_s", "summary")
RESULT_SUFFIXES = frozenset({".usd", ".usda", ".usdc", ".usdz", ".glb", ".json"})
OVERRIDE_SPEC: Dict[str, type] = {
    "archetype": str, "up_axis": str, "clip": str, "character_height_m": float, "total_mass_kg": float, "continuum_frames": int,
    "texture_resolution": int, "max_joints": int, "seed": int, "enable_quads": bool, "enable_continuum": bool,
    "enable_planning": bool, "enable_motion": bool, "enable_evo": bool, "require_verified": bool,
}
OVERRIDE_BOUNDS = {"character_height_m": (0.01, 100.0), "total_mass_kg": (1e-3, 1e6), "continuum_frames": (1, 3600),
                   "texture_resolution": (16, 4096), "max_joints": (1, 64), "seed": (0, 2**31 - 1)}
STATIC_EXTS = frozenset({".obj", ".ply", ".stl", ".off", ".glb", ".fbx", ".usd", ".usda", ".usdc", ".usdz", ".step", ".stp", ".iges", ".igs",
                         ".nii", ".gz", ".vdb", ".npy", ".npz", ".xyz", ".pcd", ".las", ".laz", ".dae", ".3mf", ".abc", ".vtk", ".vtu",
                         ".mha", ".nrrd", ".tif", ".tiff", ".json"})
_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")
_KEY_RE = re.compile(r"[A-Za-z0-9._/\-]{1,512}")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{1,32}")
_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class _InputError(Exception):
    """Client asset is unreadable or violates a hard input limit."""


def _as_dict(obj: Any) -> Dict[str, Any]:
    """Coerce Mapping / dataclass / to_dict() object into a plain dict."""
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    fn = getattr(obj, "to_dict", None)
    return dict(fn()) if callable(fn) else dict(getattr(obj, "__dict__", {}))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    return str(o)


def _scrub(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _scrub(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_scrub(v) for v in o]
    return o


def _jsonable(o: Any) -> Any:
    """Round-trip through JSON so numpy / paths / NaNs never reach the wire."""
    return _scrub(json.loads(json.dumps(o, default=_json_default)))


def _float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _verdict(exc: BaseException) -> Dict[str, Any]:
    v = getattr(exc, "verdict", None)
    try:
        summary = str(v.summary())[:500]
    except Exception:
        summary = str(exc)[:500]
    return {"error": "firewall_rejected", "rule_id": str(getattr(v, "rule_id", "") or ""),
            "codes": [str(c) for c in (getattr(v, "codes", None) or ())], "summary": summary}


def _firewall_http(exc: BaseException) -> HTTPException:
    return HTTPException(422, _verdict(exc))


@lru_cache(maxsize=1)
def _allowed_exts() -> frozenset:
    exts = set(STATIC_EXTS)
    try:
        from noosura.geometry.universal_ingestor import supported_formats
        raw = supported_formats()
        names: List[Any] = []
        for item in (list(raw.keys()) + list(raw.values())) if isinstance(raw, Mapping) else list(raw):
            names.extend(item if isinstance(item, (list, tuple, set, frozenset)) else [item])
        for n in names:
            n = str(n).lower().strip()
            if n and len(n) <= 8:
                exts.add(n if n.startswith(".") else "." + n)
    except Exception as exc:
        log.debug("supported_formats unavailable: %s", exc)
    return frozenset(exts)


def safe_filename(raw: Any) -> str:
    """Strip directories / unsafe characters and enforce the format allow-list (415 otherwise)."""
    base = _NAME_RE.sub("_", PurePosixPath(str(raw or "").replace("\\", "/")).name).lstrip(".")[:128]
    ext = "." + base.rsplit(".", 1)[1].lower() if "." in base else ""
    if not base or ext not in _allowed_exts():
        raise HTTPException(415, {"error": "unsupported_format", "extension": ext})
    return base


def _job_name(raw: Any, default: str) -> str:
    name = _NAME_RE.sub("_", str(raw or "")).strip("._-")[:64]
    return name or _NAME_RE.sub("_", Path(default).stem).strip("._-")[:64] or "asset"


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _parse_obj(path: Path) -> tuple:
    """Fast OBJ reader (fan-triangulated) used to feed the firewall without a full ingest."""
    verts: List[tuple] = []
    faces: List[tuple] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("v "):
                    p = line.split()
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
                elif line.startswith("f "):
                    n = len(verts)
                    idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                    idx = [i - 1 if i > 0 else n + i for i in idx]
                    faces.extend((idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1))
    except (ValueError, IndexError) as exc:
        raise _InputError(f"malformed OBJ: {exc}"[:300]) from exc
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3), np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def _release_gpu() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            release_vram(torch.device("cuda", torch.cuda.current_device()))
    except Exception as exc:
        log.debug("release_vram skipped: %s", exc)


def _arch_for_capability(cap: tuple) -> str:
    """Map a CUDA (major, minor) compute capability to a marketing architecture name."""
    major, minor = cap[0], cap[1]
    if (major, minor) >= (10, 0):
        return "Blackwell"
    if (major, minor) >= (9, 0):
        return "Hopper"
    if (major, minor) >= (8, 9):
        return "Ada"
    if major >= 8:
        return "Ampere"
    if major >= 7:
        return "Volta/Turing"
    return f"sm_{major}{minor}"


def _cuda_warmup() -> None:
    """Prime the CUDA context and warm the TF32/inductor/autocast code paths at boot (non-fatal)."""
    import torch
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    # Choose the mixed-precision dtype by architecture: bfloat16 on sm_80+ (Ampere/Ada/Hopper), else float16.
    cap = torch.cuda.get_device_capability(device)
    amp_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    # Forward + backward pass under autocast with grad enabled, so the full matmul kernel
    # family (TF32 + AMP) is JIT-warmed and cached before the first mesh arrives.
    try:
        with torch.enable_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            a = torch.randn(512, 512, device=device, requires_grad=True)
            b = torch.randn(512, 512, device=device)
            loss = torch.matmul(a, b).sum()
            loss.backward()
        torch.cuda.synchronize()
    except Exception as exc:
        log.debug("autocast warmup skipped: %s", exc)
    # Compile a trivial kernel under autocast so TorchInductor caches its kernels into
    # TORCHINDUCTOR_CACHE_DIR at boot (before any payload arrives).
    try:
        compiled = torch.compile(lambda x: x * 2.0)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            compiled(torch.randn(256, device=device))
        torch.cuda.synchronize()
    except Exception as exc:
        log.debug("inductor warmup compile skipped: %s", exc)
    torch.cuda.empty_cache()


def _studio_pipeline_warmup(svc: Any) -> None:
    """Lightweight real-pipeline warmup: run a tiny 8-vertex/12-triangle cube through the actual
    StudioAutomator once at boot, under enable_grad + autocast, so the genuine studio TorchInductor
    kernels (PBR/continuum/planning/motion/evo) compile into TORCHINDUCTOR_CACHE_DIR before the
    first user request. Non-fatal: any failure must never block startup."""
    import torch
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(device)
    amp_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    tmp_obj = None
    try:
        # Minimal unit cube (8 vertices, 12 triangles) - small enough to keep every stage fast
        # yet large enough to exercise the full ingest -> export code path.
        cube_obj = (
            "v -0.5 -0.5 -0.5\nv  0.5 -0.5 -0.5\nv  0.5  0.5 -0.5\nv -0.5  0.5 -0.5\n"
            "v -0.5 -0.5  0.5\nv  0.5 -0.5  0.5\nv  0.5  0.5  0.5\nv -0.5  0.5  0.5\n"
            "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n"
            "f 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n"
        )
        tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        fd, tmp_obj = tempfile.mkstemp(prefix="noosura_warmup_", suffix=".obj", dir=tmp_dir)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(cube_obj)
        # The executor's produce() already wraps enable_grad + autocast internally; re-entering
        # here keeps parity with the worker path and is harmless.
        with torch.enable_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            svc.local.executor.produce(tmp_obj, name="warmup_cube", overrides={})
        torch.cuda.synchronize()
        log.info("studio pipeline warmup complete (kernels cached in %s)",
                 os.environ.get("TORCHINDUCTOR_CACHE_DIR", _DEFAULT_TORCH_CACHE))
    except Exception as exc:
        log.debug("studio pipeline warmup skipped: %s", exc)
    finally:
        if tmp_obj:
            with contextlib.suppress(OSError):
                os.unlink(tmp_obj)
        torch.cuda.empty_cache()


@lru_cache(maxsize=1)
def _device_status() -> Dict[str, Any]:
    """Resolve accelerator status (cuda vs cpu) once per process for /healthz."""
    try:
        import torch
        if torch.cuda.is_available():
            return {"device": "cuda", "name": torch.cuda.get_device_name(0), "count": torch.cuda.device_count()}
        return {"device": "cpu", "count": 0}
    except Exception as exc:
        return {"device": "cpu", "error": str(exc)[:100]}


@dataclasses.dataclass(frozen=True)
class S3Env:
    """R2 / S3 settings from environment with dependency-free SigV4 query presigning."""
    endpoint: str
    access: str
    secret: str
    bucket: str
    region: str

    @classmethod
    def from_env(cls) -> "S3Env":
        def env(*keys: str) -> str:
            return next((os.environ[k].strip() for k in keys if os.environ.get(k, "").strip()), "")
        acct = env("R2_ACCOUNT_ID")
        ep = env("R2_ENDPOINT_URL", "NOOSURA_S3_ENDPOINT") or (f"https://{acct}.r2.cloudflarestorage.com" if acct else "")
        if ep and "://" not in ep:
            ep = "https://" + ep
        return cls(ep.rstrip("/"), env("R2_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"), env("R2_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"),
                   env("R2_BUCKET_NAME", "NOOSURA_S3_BUCKET") or "noosura-dataset", env("R2_REGION", "AWS_REGION", "AWS_DEFAULT_REGION") or "auto")

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint and self.access and self.secret and self.bucket)

    def presign(self, method: str, key: str, expires: int, *, bucket: str = "", extra: Optional[Dict[str, str]] = None) -> str:
        if not self.enabled:
            raise RuntimeError("object storage is not configured")
        parts = urlsplit(self.endpoint)
        path = quote(f"/{bucket or self.bucket}/{key}", safe="/-_.~")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        day = stamp[:8]
        scope = f"{day}/{self.region}/s3/aws4_request"
        params = {"X-Amz-Algorithm": "AWS4-HMAC-SHA256", "X-Amz-Credential": f"{self.access}/{scope}", "X-Amz-Date": stamp,
                  "X-Amz-Expires": str(int(expires)), "X-Amz-SignedHeaders": "host", **(extra or {})}
        query = "&".join(f"{quote(k, safe='-_.~')}={quote(str(v), safe='-_.~')}" for k, v in sorted(params.items()))
        canonical = "\n".join([method, path, query, f"host:{parts.netloc}", "", "host", "UNSIGNED-PAYLOAD"])
        to_sign = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()])
        k = ("AWS4" + self.secret).encode()
        for part in (day, self.region, "s3", "aws4_request"):
            k = hmac.new(k, part.encode(), hashlib.sha256).digest()
        sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
        return f"{parts.scheme}://{parts.netloc}{path}?{query}&X-Amz-Signature={sig}"


def split_s3_uri(uri: str, default_bucket: str) -> tuple:
    """`s3://bucket/key` -> (bucket, key); bare keys use the default bucket."""
    if uri.startswith("s3://"):
        bucket, _, key = uri[5:].partition("/")
        return bucket, key
    return default_bucket, uri.lstrip("/")


@dataclasses.dataclass
class Job:
    """One mesh-processing job; persisted as JSON so status survives restarts."""
    job_id: str
    name: str
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = ""
    key: str = ""
    created: float = dataclasses.field(default_factory=time.time)
    updated: float = dataclasses.field(default_factory=time.time)
    files: Dict[str, str] = dataclasses.field(default_factory=dict)
    artifacts: Dict[str, str] = dataclasses.field(default_factory=dict)
    result: Dict[str, Any] = dataclasses.field(default_factory=dict)
    attestation: Optional[Dict[str, Any]] = None
    error: str = ""
    error_codes: List[str] = dataclasses.field(default_factory=list)
    backend: str = ""
    worker: str = ""
    attempts: int = 0
    subs: List[asyncio.Queue] = dataclasses.field(default_factory=list, repr=False, metadata={"skip": True})

    def disk(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if not f.metadata.get("skip")}

    @classmethod
    def from_disk(cls, data: Mapping[str, Any]) -> "Job":
        names = {f.name for f in dataclasses.fields(cls) if not f.metadata.get("skip")}
        return cls(**{k: v for k, v in data.items() if k in names})

    def artifact(self, fmt: str) -> str:
        for k, v in self.artifacts.items():
            if k.lower() == fmt:
                return v
        return next((v for k, v in self.artifacts.items() if fmt in k.lower()), "")

    def local(self, fmt: str) -> Optional[Path]:
        p = self.files.get(fmt)
        return Path(p) if p and Path(p).is_file() else None

    def formats(self) -> List[str]:
        return [f for f in FORMATS if self.local(f) or self.artifact(f)]

    def public(self, full: bool = True) -> Dict[str, Any]:
        end = self.updated if self.status in TERMINAL else time.time()
        d: Dict[str, Any] = {
            "job_id": self.job_id, "status": self.status, "stage": self.stage, "progress": round(self.progress, 4), "message": self.message,
            "name": self.name, "ok": self.status == "completed", "created_at": self.created, "updated_at": self.updated,
            "elapsed_s": round(max(0.0, end - self.created), 3), "error": self.error or None, "error_codes": self.error_codes,
            "backend": self.backend, "worker": self.worker, "attempts": self.attempts,
        }
        if self.key:
            d["key"] = self.key
        if full:
            fmts = self.formats() if self.status == "completed" else []
            d.update({"formats": fmts, "downloads": {f: f"/api/v1/mesh/{self.job_id}/download?fmt={f}" for f in fmts},
                      "artifacts": self.artifacts, "result": self.result, "attestation": self.attestation,
                      "zk_verified": bool(self.attestation and self.attestation.get("verified"))})
        return d


class PresignRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    filename: str = Field(validation_alias=AliasChoices("filename", "file_name", "fileName", "name"), min_length=1, max_length=512)
    content_type: Optional[str] = Field(None, validation_alias=AliasChoices("content_type", "contentType", "type"), max_length=128)
    size: Optional[int] = Field(None, ge=0, validation_alias=AliasChoices("size", "file_size", "content_length"))


class ProcessR2Request(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    key: str = Field(validation_alias=AliasChoices("key", "r2_key", "object_key", "object"), min_length=1, max_length=1024)
    job_id: Optional[str] = Field(None, validation_alias=AliasChoices("job_id", "jobId", "task_id"), max_length=64)
    name: Optional[str] = Field(None, max_length=128)
    overrides: Optional[Any] = Field(None, validation_alias=AliasChoices("overrides", "options", "params"))


class Backend:
    """Process-wide state: worker service, firewall, job table and storage paths."""

    def __init__(self) -> None:
        env = os.environ.get
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", _DEFAULT_TORCH_CACHE)
        self.root = Path(env("NOOSURA_DATA_DIR") or Path(tempfile.gettempdir()) / "noosura_backend")
        self.uploads, self.jobs_dir = self.root / "uploads", self.root / "jobs"
        self.max_bytes = int(env("NOOSURA_MAX_UPLOAD_BYTES") or 512 << 20)
        self.job_timeout = float(env("NOOSURA_JOB_TIMEOUT_S") or 1800)
        self.ttl = float(env("NOOSURA_JOB_TTL_S") or 86400)
        self.max_active = int(env("NOOSURA_MAX_ACTIVE_JOBS") or 64)
        self.sync_http = (env("NOOSURA_SYNC_HTTP") or "").lower() in ("1", "true", "yes")
        self.token = (env("NOOSURA_API_TOKEN") or "").strip()
        self.up_ttl, self.down_ttl = int(env("NOOSURA_PRESIGN_UPLOAD_S") or 900), int(env("NOOSURA_PRESIGN_DOWNLOAD_S") or 3600)
        self.prefixes = tuple(p.strip().lstrip("/").rstrip("/") + "/" for p in (env("NOOSURA_UPLOAD_PREFIX") or "uploads/").split(",") if p.strip()) or ("uploads/",)
        self.s3 = S3Env.from_env()
        self.firewall = ByzantineImmuneFirewall()
        self.fw_lock = threading.Lock()
        self.service: Optional[NoosuraWorkerService] = None
        self.worker_error = ""
        self.jobs: Dict[str, Job] = {}
        self.tasks: Dict[str, asyncio.Task] = {}
        self.started = time.time()

    # ------------------------------------------------------------------ lifecycle
    @contextlib.asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncIterator[None]:
        # Guard against VRAM fragmentation while rasterizing 4K texture maps.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # Cache compiled TorchInductor FX graphs and autotune decisions across restarts
        # (set before any torch import) so 4K kernels skip recompilation on warm boots.
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", _DEFAULT_TORCH_CACHE)
        for d in (self.uploads, self.jobs_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not _noosura_patched:
            try:
                _patch_build_rig_device()
            except Exception as exc:
                log.warning("build_rig device patch failed: %s", exc)
        # Enable GPU hardware accelerators (TF32, cuDNN benchmark, high-precision matmul) for any cloud GPU.
        try:
            import torch as _torch
            _torch.set_num_threads(max(1, min(16, os.cpu_count() or 4)))
            if _torch.cuda.is_available():
                dev = _torch.cuda.current_device()
                _torch.backends.cuda.matmul.allow_tf32 = True
                _torch.backends.cudnn.allow_tf32 = True
                _torch.backends.cudnn.benchmark = True
                _torch.set_float32_matmul_precision("high")
                cap = _torch.cuda.get_device_capability(dev)
                props = _torch.cuda.get_device_properties(dev)
                log.info("CUDA accelerators enabled (TF32/cudnn.benchmark/matmul=high) on %s [%s sm_%d%d, %.1f GiB VRAM]",
                         props.name, _arch_for_capability(cap), cap[0], cap[1], props.total_memory / (1024 ** 3))
        except Exception as exc:
            log.warning("CUDA accelerator activation failed: %s", exc)
        try:
            base = WorkerConfig.from_env()
            roots = tuple(getattr(base, "input_roots", None) or ())
            roots += (str(self.uploads) if roots and isinstance(roots[0], str) else self.uploads,)
            kw: Dict[str, Any] = {"input_roots": roots}
            if (os.environ.get("NOOSURA_TINY_LOCAL") or "").lower() in ("1", "true", "yes"):
                kw["tiny"] = True
            svc = NoosuraWorkerService(base.with_overrides(**kw))
            await svc.start()
            await asyncio.to_thread(lambda: setattr(svc.local.executor, "_automator", svc.local.executor._build()))

            self.service = svc

            # Safe CUDA warmup (non-fatal): prime the CUDA context and cache inductor kernels at boot.
            try:
                await asyncio.to_thread(_cuda_warmup)
            except Exception as exc:
                log.warning("CUDA warmup skipped: %s", exc)

            # Fast real-pipeline warmup (non-fatal): run a tiny cube through the actual
            # StudioAutomator once so the genuine studio kernels compile into
            # TORCHINDUCTOR_CACHE_DIR before the first user request arrives.
            try:
                await asyncio.to_thread(_studio_pipeline_warmup, svc)
            except Exception as exc:
                log.warning("studio pipeline warmup skipped: %s", exc)
        except Exception as exc:
            self.worker_error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("worker service failed to start; running degraded")
        janitor = asyncio.create_task(self.janitor())
        try:
            yield
        finally:
            pending = [janitor, *self.tasks.values()]
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if self.service is not None:
                with contextlib.suppress(Exception):
                    await self.service.stop()

    async def janitor(self) -> None:
        while True:
            await asyncio.sleep(600)
            now = time.time()
            for rec in list(self.jobs.values()):
                if rec.status in ACTIVE or now - rec.updated < (7200 if rec.status == "awaiting_upload" else self.ttl):
                    continue
                for p in rec.files.values():
                    if Path(p).suffix.lower() in RESULT_SUFFIXES:
                        with contextlib.suppress(OSError):
                            Path(p).unlink()
                with contextlib.suppress(OSError):
                    (self.jobs_dir / f"{rec.job_id}.json").unlink()
                shutil.rmtree(self.uploads / rec.job_id, ignore_errors=True)
                self.jobs.pop(rec.job_id, None)

    # ------------------------------------------------------------------ job table
    def active_count(self) -> int:
        return sum(1 for j in self.jobs.values() if j.status in ACTIVE)

    def add(self, rec: Job) -> Job:
        if len(self.jobs) >= 5000:
            for old in sorted((j for j in self.jobs.values() if j.status in TERMINAL), key=lambda j: j.updated)[:500]:
                self.jobs.pop(old.job_id, None)
        self.jobs[rec.job_id] = rec
        return rec

    async def get(self, job_id: str) -> Optional[Job]:
        if not _ID_RE.fullmatch(job_id or ""):
            return None
        rec = self.jobs.get(job_id)
        path = self.jobs_dir / f"{job_id}.json"
        if rec is None and path.is_file():
            try:
                rec = Job.from_disk(json.loads(await asyncio.to_thread(path.read_text, "utf-8")))
            except (OSError, ValueError, TypeError):
                return None
            if rec.status in ACTIVE:
                rec.status, rec.stage, rec.error = "failed", "failed", "interrupted by server restart"
            self.jobs[job_id] = rec
        return rec

    async def persist(self, rec: Job) -> None:
        rec.updated = time.time()
        try:
            await asyncio.to_thread(_write_json, self.jobs_dir / f"{rec.job_id}.json", rec.disk())
        except OSError as exc:
            log.warning("persist failed for %s: %s", rec.job_id, exc)

    def push(self, rec: Job, msg: Dict[str, Any], force: bool = False) -> None:
        msg = _jsonable(msg)
        for q in rec.subs:
            if q.full() and force:
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(msg)

    # ------------------------------------------------------------------ auth + validation
    def token_ok(self, headers: Mapping[str, str], query: Mapping[str, str]) -> bool:
        if not self.token:
            return True
        auth = headers.get("authorization", "")
        got = auth[7:].strip() if auth.lower().startswith("bearer ") else (headers.get("x-api-key") or query.get("token") or "")
        return hmac.compare_digest(got.encode(), self.token.encode())

    def clean_overrides(self, raw: Any) -> Dict[str, Any]:
        """Whitelist, type-check and firewall-sanitize client studio overrides."""
        if raw in (None, "", {}):
            return {}
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raise HTTPException(422, {"error": "invalid_overrides"})
        if not isinstance(raw, dict):
            raise HTTPException(422, {"error": "invalid_overrides"})
        out: Dict[str, Any] = {}

        for k, typ in OVERRIDE_SPEC.items():
            if k not in raw:
                continue
            v = raw[k]
            try:
                if typ is bool:
                    if not isinstance(v, bool):
                        raise ValueError(k)
                elif typ is str:
                    if not isinstance(v, str) or not _TOKEN_RE.fullmatch(v):
                        raise ValueError(k)
                    if k == "up_axis":
                        v = v.upper()
                        if v not in ("Y", "Z"):
                            raise ValueError(k)
                else:
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                        raise ValueError(k)
                    v = typ(v)
                    lo, hi = OVERRIDE_BOUNDS.get(k, (-math.inf, math.inf))
                    if not lo <= v <= hi:
                        raise ValueError(k)
            except ValueError:
                raise HTTPException(422, {"error": "invalid_override", "key": k})
            out[k] = v
        try:
            with self.fw_lock:
                clean = self.firewall.sanitize_params(out)
        except FirewallViolation as exc:
            raise _firewall_http(exc)
        return dict(clean) if isinstance(clean, Mapping) else out

    def screen_payload(self, data: Mapping[str, Any]) -> Dict[str, Any]:
        """Firewall-sanitize an inline {vertices, faces} JSON mesh payload."""
        try:
            v = np.asarray(data.get("vertices"), dtype=np.float64)
            f = np.asarray(data.get("faces"), dtype=np.int64)
        except (TypeError, ValueError, OverflowError):
            raise HTTPException(422, {"error": "invalid_mesh"})
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] not in (3, 4):
            raise HTTPException(422, {"error": "invalid_mesh", "detail": "vertices must be [V,3] and faces [F,3|4]"})
        try:
            with self.fw_lock:
                v, f = self.firewall.sanitize_mesh(v, f)
        except FirewallViolation as exc:
            raise _firewall_http(exc)
        return {"vertices": np.asarray(v).tolist(), "faces": np.asarray(f).tolist()}

    def screen_file(self, path: Path) -> None:
        """Parse an uploaded asset and run its geometry through the Byzantine firewall (raises FirewallViolation)."""
        from noosura.geometry.universal_ingestor import IngestError, UnsupportedFormatError, ingest
        try:
            if path.suffix.lower() == ".obj":
                v, f = _parse_obj(path)
            else:
                asset = ingest(str(path), auto_uv=False, auto_tet=False)
                v, f = asset.vertices, asset.faces
        except (IngestError, UnsupportedFormatError, ValueError, IndexError, OSError) as exc:
            raise _InputError(f"unreadable asset: {exc}"[:300]) from exc
        if v is not None and f is not None and len(f) > 0:
            with self.fw_lock:
                self.firewall.sanitize_mesh(v, f)

    # ------------------------------------------------------------------ body handling
    async def save_stream(self, dest: Path, chunks: AsyncIterator[bytes]) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with open(dest, "wb") as fh:
            async for chunk in chunks:
                total += len(chunk)
                if total > self.max_bytes:
                    raise HTTPException(413, {"error": "payload_too_large", "max_bytes": self.max_bytes})
                await asyncio.to_thread(fh.write, chunk)
        if total == 0:
            raise HTTPException(400, {"error": "empty_upload"})
        return total

    async def read_body(self, request: Request) -> bytes:
        buf = bytearray()
        async for chunk in request.stream():
            buf += chunk
            if len(buf) > self.max_bytes:
                raise HTTPException(413, {"error": "payload_too_large", "max_bytes": self.max_bytes})
        return bytes(buf)

    def fetch_r2(self, key: str, dest: Path) -> None:
        url = self.s3.presign("GET", key, 300)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=60) as resp, open(dest, "wb") as fh:
                if int(resp.headers.get("Content-Length") or 0) > self.max_bytes:
                    raise _InputError("object too large")
                total = 0
                while chunk := resp.read(1 << 20):
                    total += len(chunk)
                    if total > self.max_bytes:
                        raise _InputError("object too large")
                    fh.write(chunk)
        except urllib.error.HTTPError as exc:
            raise _InputError(f"r2 object unavailable (HTTP {exc.code})") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"r2 unreachable: {exc.reason}") from exc

    # ------------------------------------------------------------------ job execution
    def launch(self, rec: Job, source: Any, overrides: Dict[str, Any], *, key: str = "", dest: Optional[Path] = None) -> None:
        task = asyncio.create_task(self.run_job(rec, source, overrides, key, dest))
        self.tasks[rec.job_id] = task
        task.add_done_callback(lambda _t, j=rec.job_id: self.tasks.pop(j, None))

    async def launch_or_await(self, rec: Job, source: Any, overrides: Dict[str, Any], *, key: str = "", dest: Optional[Path] = None) -> None:
        """In synchronous HTTP mode (NOOSURA_SYNC_HTTP=1) await the full job so the
        request stays open and RunPod's load balancer never marks the worker idle;
        otherwise fire-and-forget in a background task."""
        if self.sync_http:
            await self.run_job(rec, source, overrides, key, dest)
        else:
            self.launch(rec, source, overrides, key=key, dest=dest)

    async def stage(self, rec: Job, stage: str, progress: float) -> None:
        rec.status, rec.stage = ("queued" if stage == "queued" else "processing"), stage
        rec.progress = max(rec.progress, progress)
        log.info("job %s stage=%s progress=%.3f", rec.job_id, stage, rec.progress)
        self.push(rec, {"type": "event", "kind": "stage", "stage": stage, "progress": rec.progress, "job_id": rec.job_id})

    async def run_job(self, rec: Job, source: Any, overrides: Dict[str, Any], key: str, dest: Optional[Path]) -> None:
        pump: Optional[asyncio.Task] = None
        t0 = time.time()
        log.info("job %s START name=%r key=%r sync=%s", rec.job_id, rec.name, key or "", self.sync_http)
        try:
            await self.persist(rec)
            if key and dest is not None:
                await self.stage(rec, "download", 0.02)
                log.info("job %s downloading R2 object %s -> %s", rec.job_id, key, dest)
                await asyncio.to_thread(self.fetch_r2, key, dest)
                source = dest
                log.info("job %s download complete (%.1fs)", rec.job_id, time.time() - t0)
            await self.stage(rec, "firewall", 0.05)
            if isinstance(source, Path):
                log.info("job %s running Byzantine firewall on %s", rec.job_id, source)
                await asyncio.to_thread(self.screen_file, source)
                source = str(source)
                log.info("job %s firewall passed (%.1fs)", rec.job_id, time.time() - t0)
            if self.service is None:
                raise RuntimeError(f"worker unavailable: {self.worker_error or 'not started'}")
            log.info("job %s submitting to studio worker (device resolved in worker)", rec.job_id)
            await self.service.submit(source, name=rec.name, overrides=overrides, task_id=rec.job_id)
            await self.stage(rec, "submitted", 0.08)
            pump = asyncio.create_task(self.pump(rec))
            outcome = await self.service.wait(rec.job_id, timeout=self.job_timeout)
            await self.finish(rec, outcome)
            log.info("job %s DONE status=%s elapsed=%.1fs", rec.job_id, rec.status, time.time() - t0)
        except FirewallViolation as exc:
            info = _verdict(exc)
            log.warning("job %s firewall REJECTED: %s", rec.job_id, info["summary"])
            await self.end(rec, "rejected", info["summary"], info["codes"])
        except _InputError as exc:
            log.warning("job %s input error: %s", rec.job_id, exc)
            await self.end(rec, "rejected", str(exc), ["input_error"])
        except asyncio.TimeoutError:
            log.error("job %s timed out after %.0fs", rec.job_id, self.job_timeout)
            await self.end(rec, "failed", f"timed out after {self.job_timeout:.0f}s", ["timeout"])
        except asyncio.CancelledError:
            rec.status, rec.stage, rec.error = "failed", "failed", "cancelled by server shutdown"
            log.warning("job %s cancelled by server shutdown", rec.job_id)
            raise
        except Exception as exc:
            log.exception("job %s FAILED: %s: %s", rec.job_id, type(exc).__name__, exc)
            await self.end(rec, "failed", f"{type(exc).__name__}: {exc}", ["internal_error"])
        finally:
            if pump is not None:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
            shutil.rmtree(self.uploads / rec.job_id, ignore_errors=True)
            _release_gpu()

    async def pump(self, rec: Job) -> None:
        """Forward worker events to subscribers and fold progress into the job record."""
        try:
            async for ev in self.service.events(rec.job_id):  # type: ignore[union-attr]
                d = _jsonable(_as_dict(ev))
                kind = str(d.get("kind") or "")
                if kind in TERMINAL:
                    break
                rec.stage = str(d.get("stage") or rec.stage)
                rec.progress = max(rec.progress, min(1.0, _float(d.get("progress"))))
                rec.message = str(d.get("message") or rec.message)[:300]
                rec.worker = str(d.get("worker") or rec.worker)
                rec.attempts += 1 if kind == "retry" else 0
                self.push(rec, {"type": "event", "job_id": rec.job_id, **{k: d[k] for k in ("kind", "stage", "progress", "message", "worker", "ts") if k in d}})
        except Exception as exc:
            log.debug("event pump for %s ended: %s", rec.job_id, exc)

    def attest(self, rec: Job) -> Dict[str, Any]:
        """Load the ZK attestation sidecar emitted by the studio and re-verify it against the exported files."""
        path = rec.local("attestation")
        if path is None:
            return {"verified": False, "reasons": ["attestation_missing"]}
        try:
            att = json.loads(path.read_text("utf-8"))
            ok, reasons = verify_attestation(att, files=[str(p) for k in ("usd", "glb") if (p := rec.local(k))])
        except Exception as exc:
            return {"verified": False, "reasons": [f"verify_error: {exc}"[:200]]}
        keep = {k: att[k] for k in ("asset_digest", "commitment", "public_key", "stages", "proof", "transcript") if k in att}
        return _jsonable({"verified": bool(ok), "reasons": [str(r) for r in reasons], **keep})

    async def finish(self, rec: Job, outcome: Any) -> None:
        out = _as_dict(outcome)
        res = _as_dict(out.get("result"))
        rec.status = {"ok": "completed", "rejected": "rejected"}.get(str(out.get("status")), "failed")
        if rec.status == "completed" and out.get("ok") is False:
            rec.status = "failed"
        rec.files = {str(k): str(v) for k, v in _as_dict(res.get("files")).items() if v}
        rec.artifacts = {str(k): str(v) for k, v in _as_dict(out.get("artifacts")).items() if v}
        rec.result = _jsonable({k: res[k] for k in RESULT_KEYS if k in res})
        rec.backend, rec.worker = str(out.get("backend") or ""), str(out.get("worker") or rec.worker)
        rec.attempts = int(_float(out.get("attempts")) or rec.attempts)
        rec.error = str(out.get("error") or res.get("error") or "")[:500]
        rec.stage = rec.status
        if rec.status == "completed":
            rec.progress = 1.0
            rec.attestation = await asyncio.to_thread(self.attest, rec)
        await self.seal(rec)

    async def end(self, rec: Job, status: str, message: str, codes: Any = ()) -> None:
        rec.status, rec.stage, rec.error, rec.error_codes = status, status, message[:500], [str(c) for c in codes]
        await self.seal(rec)

    async def seal(self, rec: Job) -> None:
        await self.persist(rec)
        self.push(rec, {"type": "final", "job": rec.public()}, force=True)


def create_app(ctx: Optional[Backend] = None) -> FastAPI:
    """Build the FastAPI application (routes preserved for noosuraai.com / Cloudflare Workers)."""
    ctx = ctx or Backend()
    app = FastAPI(title="Noosura Backend", version=__version__, lifespan=ctx.lifespan)
    app.state.ctx = ctx
    origins = ["https://noosuraai.com", "https://www.noosuraai.com", *[o.strip() for o in (os.environ.get("NOOSURA_CORS_ORIGINS") or "").split(",") if o.strip()]]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_origin_regex=r"https://([a-z0-9-]+\.)?noosuraai\.com", allow_methods=["*"],
                       allow_headers=["*"], expose_headers=["Content-Disposition", "X-Noosura-Commitment", "X-Noosura-Asset-Digest", "X-Noosura-ZK-Verified"])

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        d = exc.detail
        return JSONResponse({"detail": d, "error": d.get("error") if isinstance(d, dict) else d}, status_code=exc.status_code, headers=getattr(exc, "headers", None))

    async def auth(request: Request) -> None:
        if not ctx.token_ok(request.headers, request.query_params):
            raise HTTPException(401, {"error": "unauthorized"}, headers={"WWW-Authenticate": "Bearer"})

    router = APIRouter(prefix="/api/v1/mesh", dependencies=[Depends(auth)])

    async def need(job_id: str) -> Job:
        rec = await ctx.get(job_id)
        if rec is None:
            raise HTTPException(404, {"error": "job_not_found", "job_id": job_id})
        return rec

    def need_capacity() -> None:
        if ctx.active_count() >= ctx.max_active:
            raise HTTPException(429, {"error": "too_many_active_jobs", "max_active": ctx.max_active}, headers={"Retry-After": "30"})

    # ------------------------------------------------------------------ health
    @app.get("/healthz")
    async def healthz() -> Dict[str, Any]:
        return {"status": "ok", "service": "noosura-backend", "version": __version__, "uptime_s": round(time.time() - ctx.started, 1),
                "device": _device_status(),
                "worker": "ready" if ctx.service is not None else "unavailable",
                "worker_error": ctx.worker_error or None,
                "r2": ctx.s3.enabled, "active_jobs": ctx.active_count()}

    @app.api_route("/ping", methods=["GET", "POST", "HEAD"])
    async def ping() -> Dict[str, Any]:
        return {"status": "ok", "pong": True, "ts": time.time()}

    # ------------------------------------------------------------------ mesh API
    @router.post("/presign-upload")
    async def presign_upload(body: PresignRequest) -> Dict[str, Any]:
        if not ctx.s3.enabled:
            raise HTTPException(503, {"error": "r2_not_configured", "fallback": "/api/v1/mesh/upload"})
        name = safe_filename(body.filename)
        if body.size is not None and body.size > ctx.max_bytes:
            raise HTTPException(413, {"error": "payload_too_large", "max_bytes": ctx.max_bytes})
        job_id = uuid.uuid4().hex
        key = f"{ctx.prefixes[0]}{job_id}/{name}"
        rec = ctx.add(Job(job_id=job_id, name=_job_name(None, name), status="awaiting_upload", stage="awaiting_upload", key=key))
        await ctx.persist(rec)
        url = ctx.s3.presign("PUT", key, ctx.up_ttl)
        headers = {"Content-Type": body.content_type} if body.content_type else {}
        return {"job_id": job_id, "key": key, "bucket": ctx.s3.bucket, "upload_url": url, "url": url, "method": "PUT", "headers": headers,
                "expires_in": ctx.up_ttl, "max_bytes": ctx.max_bytes}

    @router.post("/process-r2", status_code=202)
    async def process_r2(body: ProcessR2Request) -> Dict[str, Any]:
        if not ctx.s3.enabled:
            raise HTTPException(503, {"error": "r2_not_configured"})
        key = body.key.strip()
        if not _KEY_RE.fullmatch(key) or ".." in key or "//" in key or key.startswith("/") or not key.startswith(ctx.prefixes):
            raise HTTPException(422, {"error": "invalid_key", "allowed_prefixes": list(ctx.prefixes)})
        filename = safe_filename(PurePosixPath(key).name)
        overrides = ctx.clean_overrides(body.overrides)
        parts = key.split("/")
        job_id = body.job_id or (parts[-2] if len(parts) >= 3 and _ID_RE.fullmatch(parts[-2]) else uuid.uuid4().hex)
        if not _ID_RE.fullmatch(job_id):
            raise HTTPException(422, {"error": "invalid_job_id"})
        rec = await ctx.get(job_id)
        if rec is not None:
            if rec.status in ("queued", "processing", "completed"):
                # Idempotent replay: a previous presign-upload -> process-r2 already ran (or is running).
                return rec.public(full=True)
            if rec.status == "awaiting_upload" and rec.key == key:
                # Upload just landed: transition synchronously so a retry sees an active job,
                # never re-launching a duplicate task or raising a false key_mismatch.
                need_capacity()
                rec.status, rec.stage = "queued", "queued"
                rec.name = _job_name(body.name, filename) if body.name else rec.name
                rec.key = key
                await ctx.persist(rec)
                await ctx.launch_or_await(rec, None, overrides, key=key, dest=ctx.uploads / job_id / filename)
                return rec.public(full=ctx.sync_http)
            if rec.status == "awaiting_upload" and rec.key != key:
                raise HTTPException(409, {"error": "key_mismatch", "job_id": job_id})
            # Terminal (failed/rejected) job: return idempotently, never a false 409.
            return rec.public(full=False)
        need_capacity()
        rec = ctx.add(Job(job_id=job_id, name=_job_name(body.name, filename), key=key))
        await ctx.launch_or_await(rec, None, overrides, key=key, dest=ctx.uploads / job_id / filename)
        return rec.public(full=ctx.sync_http)

    @router.post("/upload", status_code=202)
    async def upload(request: Request) -> Dict[str, Any]:
        need_capacity()
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > ctx.max_bytes + (1 << 20):
            raise HTTPException(413, {"error": "payload_too_large", "max_bytes": ctx.max_bytes})
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        q = request.query_params
        job_id = uuid.uuid4().hex
        folder = ctx.uploads / job_id
        dest: Optional[Path] = None
        try:
            if ctype == "application/json":
                try:
                    data = json.loads(await ctx.read_body(request))
                except ValueError:
                    raise HTTPException(400, {"error": "invalid_json"})
                if not isinstance(data, dict):
                    raise HTTPException(400, {"error": "invalid_json"})
                source: Any = await asyncio.to_thread(ctx.screen_payload, data)
                name = _job_name(data.get("name") or q.get("name"), "payload")
                overrides = ctx.clean_overrides(data.get("overrides") or q.get("overrides"))
            else:
                if ctype == "multipart/form-data":
                    try:
                        form = await request.form()
                    except Exception as exc:
                        raise HTTPException(415, {"error": "multipart_unavailable", "detail": str(exc)[:200]})
                    up = form.get("file")
                    if up is None or not hasattr(up, "read"):
                        raise HTTPException(400, {"error": "missing_file_field", "field": "file"})
                    filename = safe_filename(getattr(up, "filename", ""))
                    dest = folder / filename

                    async def chunks() -> AsyncIterator[bytes]:
                        while chunk := await up.read(1 << 20):
                            yield chunk
                    await ctx.save_stream(dest, chunks())
                    name = _job_name(form.get("name") or q.get("name"), filename)
                    overrides = ctx.clean_overrides(form.get("overrides") or q.get("overrides"))
                    await form.close()
                else:
                    filename = safe_filename(q.get("filename") or request.headers.get("x-filename"))
                    dest = folder / filename
                    await ctx.save_stream(dest, request.stream())
                    name = _job_name(q.get("name"), filename)
                    overrides = ctx.clean_overrides(q.get("overrides"))
                source = dest
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        rec = ctx.add(Job(job_id=job_id, name=name))
        await ctx.launch_or_await(rec, source, overrides)
        return rec.public(full=ctx.sync_http)

    @router.get("/{job_id}/status")
    async def status(job_id: str) -> Dict[str, Any]:
        return (await need(job_id)).public()

    @router.get("/{job_id}/download")
    async def download(job_id: str, fmt: str = "glb", presign: bool = False):
        fmt = fmt.lower()
        if fmt not in FORMATS:
            raise HTTPException(422, {"error": "invalid_format", "allowed": list(FORMATS)})
        rec = await need(job_id)
        if rec.status != "completed":
            raise HTTPException(409 if rec.status in ACTIVE or rec.status == "awaiting_upload" else 422,
                                {"error": "job_not_completed", "status": rec.status, "message": rec.error or None, "codes": rec.error_codes})
        local, artifact = rec.local(fmt), rec.artifact(fmt)
        if not local and not artifact:
            raise HTTPException(404, {"error": "artifact_not_found", "fmt": fmt, "available": rec.formats()})
        media, default_ext = FORMATS[fmt]
        ext = local.suffix if local else (PurePosixPath(artifact).suffix or default_ext)
        filename = f"{rec.name}{'.zk.json' if fmt == 'attestation' else ext}"
        remote = None
        if artifact and ctx.s3.enabled:
            bucket, okey = split_s3_uri(artifact, ctx.s3.bucket)
            remote = ctx.s3.presign("GET", okey, ctx.down_ttl, bucket=bucket,
                                    extra={"response-content-disposition": f'attachment; filename="{filename}"', "response-content-type": media})
        att = rec.attestation or {}
        if presign:
            return {"job_id": job_id, "fmt": fmt, "filename": filename, "presigned": remote is not None, "method": "GET",
                    "url": remote or f"/api/v1/mesh/{job_id}/download?fmt={fmt}", "expires_in": ctx.down_ttl if remote else None,
                    "attestation": rec.attestation, "zk_verified": bool(att.get("verified"))}
        if not local:
            return RedirectResponse(remote, status_code=307) if remote else JSONResponse({"error": "artifact_unavailable"}, status_code=404)
        headers = {"X-Noosura-ZK-Verified": str(bool(att.get("verified"))).lower()}
        for h, k in (("X-Noosura-Commitment", "commitment"), ("X-Noosura-Asset-Digest", "asset_digest")):
            if att.get(k):
                headers[h] = str(att[k])[:256]
        return FileResponse(local, media_type=media, filename=filename, headers=headers)

    app.include_router(router)

    @app.websocket("/ws/tasks/{job_id}")
    async def ws_tasks(ws: WebSocket, job_id: str) -> None:
        if not ctx.token_ok(ws.headers, ws.query_params):
            await ws.close(code=4401)
            return
        await ws.accept()
        rec = await ctx.get(job_id)
        if rec is None:
            await ws.send_json({"type": "error", "error": "job_not_found", "job_id": job_id})
            await ws.close(code=4404)
            return
        queue: asyncio.Queue = asyncio.Queue(maxsize=256)
        rec.subs.append(queue)
        try:
            await ws.send_json(_jsonable({"type": "snapshot", "job": rec.public()}))
            if rec.status in TERMINAL:
                await ws.send_json(_jsonable({"type": "final", "job": rec.public()}))
            else:
                while True:
                    try:
                        msg = await asyncio.wait_for(queue.get(), 25)
                    except asyncio.TimeoutError:
                        await ws.send_json({"type": "ping", "ts": time.time()})
                        continue
                    await ws.send_json(msg)
                    if msg.get("type") == "final":
                        break
            with contextlib.suppress(Exception):
                await ws.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            with contextlib.suppress(ValueError):
                rec.subs.remove(queue)

    return app


app = create_app()


def main(argv: Optional[List[str]] = None) -> int:
    """Run the backend on port 8080 (override with PORT / NOOSURA_PORT)."""
    import uvicorn
    logging.basicConfig(level=os.environ.get("NOOSURA_LOG_LEVEL", "INFO"))
    port = int(os.environ.get("NOOSURA_PORT") or os.environ.get("PORT") or 8080)
    uvicorn.run(app, host=os.environ.get("HOST") or "0.0.0.0", port=port, log_level=(os.environ.get("NOOSURA_LOG_LEVEL") or "info").lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

