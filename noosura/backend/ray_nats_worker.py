"""Distributed Ray Serve + NATS JetStream worker running StudioAutomator, with an exact single-node asyncio fallback."""
from __future__ import annotations

import asyncio, concurrent.futures, contextlib, dataclasses, gc, importlib.util, json, logging, os, re, shutil, socket, sys, tempfile, threading, time, uuid
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

try:
    import boto3
    from botocore.config import Config as BotoConfig
except ImportError:
    boto3 = BotoConfig = None
try:
    import nats
    from nats.errors import TimeoutError as NatsTimeout
    from nats.js.api import AckPolicy, ConsumerConfig, RetentionPolicy, StreamConfig
    from nats.js.errors import NotFoundError as JsNotFound
except ImportError:
    nats, NatsTimeout, JsNotFound = None, asyncio.TimeoutError, LookupError

LOG = logging.getLogger("noosura.backend.ray_nats_worker")
TERMINAL = frozenset({"completed", "failed", "rejected"})
STATUS_KIND = {"ok": "completed", "rejected": "rejected", "failed": "failed"}
ALLOWED_OVERRIDES = frozenset({
    "archetype", "up_axis", "seed", "tiny", "texture_resolution", "max_joints", "clip", "character_height_m",
    "total_mass_kg", "continuum_frames", "enable_quads", "enable_continuum", "enable_planning", "enable_motion",
    "enable_evo", "require_verified"})
REJECT = frozenset({"FileNotFoundError", "PermissionError", "ValueError", "FirewallViolation", "UnsupportedFormatError", "IngestError"})
TRANSIENT = frozenset({"ConnectionError", "TimeoutError", "MemoryError", "OutOfMemoryError", "OSError"})
OUTCOME_KEYS = ("task_id", "status", "ok", "error", "elapsed_s", "artifacts", "backend", "worker", "attempts", "retryable")
TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MESH_EXTS = frozenset({".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply", ".dae", ".usd", ".usda", ".usdc", ".usdz", ".zip"})
VRAM_GUARD_GIB, MAX_EVENT_BYTES, RAY_QUEUE, TERMINAL_KEEP, CONNECT_TIMEOUT_S, RAY_APP = 8.0, 900_000, 4096, 4096, 2.0, "noosura-studio"
Event = Dict[str, Any]


def _env(*names: str, default: str = "") -> str:
    for n in names:
        if os.environ.get(n, "").strip():
            return os.environ[n].strip()
    return default


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 4096 else {"shape": list(o.shape), "dtype": str(o.dtype)}
    if isinstance(o, bytes):
        return o[:64].hex()
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    return sorted(o, key=str) if isinstance(o, (set, frozenset)) else str(o)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default, separators=(",", ":"))


def _jsonable(obj: Any) -> Any:
    return json.loads(_dumps(obj))


def _g(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _cuda_torch() -> Any:
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except Exception as exc:
        LOG.debug("torch/cuda unavailable: %s", exc)
        return None


def _resolve_device(raw: str) -> str:
    """Normalize a device selector: blank/auto/default/none fall back to CUDA when available, else CPU."""
    value = (raw or "").strip()
    if value.lower() in ("", "auto", "default", "none"):
        return "cuda" if _cuda_torch() is not None else "cpu"
    return value


def _parse_host_port(address: str) -> Tuple[str, int]:
    """Extract (host, port) from nats://host:port, ray://host:port, or host:port; ('', 0) when unparseable."""
    addr = str(address or "")
    if "://" in addr:
        addr = addr.split("://", 1)[1]
    host_port = addr.split("/", 1)[0].split("?", 1)[0]
    if host_port.startswith("["):
        if "]" not in host_port:
            return "", 0
        host = host_port[1:host_port.index("]")]
        rest = host_port[host_port.index("]") + 1:]
        port_s = rest[1:] if rest.startswith(":") else ""
    elif host_port.count(":") == 1:
        host, _, port_s = host_port.rpartition(":")
    else:
        return "", 0
    try:
        return host, int(port_s)
    except ValueError:
        return "", 0


def _tcp_reachable(address: str, timeout: float = 0.5) -> bool:
    """Cheap TCP pre-flight probe; unparseable/'auto' addresses are treated as reachable (let the client decide)."""
    if not address or str(address).strip().lower() in ("auto", "none", "local"):
        return True
    host, port = _parse_host_port(address)
    if not host or not port:
        return True
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def release_vram() -> None:
    """Collect garbage and release the CUDA cache after a job."""
    gc.collect()
    torch = _cuda_torch()
    if torch is not None:
        torch.cuda.empty_cache()


def classify_error(exc: BaseException) -> Tuple[str, bool]:
    """Map an exception to (status 'rejected'|'failed', retryable)."""
    names = {c.__name__ for c in type(exc).__mro__}
    return ("rejected", False) if names & REJECT else ("failed", bool(names & TRANSIENT))


def parse_task(d: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a task mapping -> {source, name, overrides, task_id, attempt}; raises ValueError when malformed."""
    if not isinstance(d, Mapping) or not isinstance(d.get("source"), (str, Mapping)) or not d["source"]:
        raise ValueError("task requires 'source': a path string or an inline {vertices, faces} mapping")
    ov = d.get("overrides") or {}
    if not isinstance(ov, Mapping) or set(ov) - ALLOWED_OVERRIDES:
        raise ValueError(f"'overrides' must be a mapping limited to {sorted(ALLOWED_OVERRIDES)}")
    tid = str(d.get("task_id") or uuid.uuid4().hex)
    if not TASK_ID_RE.match(tid):
        raise ValueError("task_id must match [A-Za-z0-9_-]{1,64}")
    return {"source": d["source"], "name": str(d.get("name") or ""), "overrides": dict(ov), "task_id": tid,
            "attempt": int(d.get("attempt") or 1)}


def make_event(task_id: str, kind: str, stage: str = "", progress: float = 0.0, message: str = "",
               payload: Optional[Dict[str, Any]] = None, worker: str = "") -> Event:
    """Progress event dict; terminal kinds are completed|failed|rejected and carry the outcome as payload."""
    return {"task_id": task_id, "kind": kind, "stage": stage, "progress": float(progress), "message": message,
            "payload": payload or {}, "worker": worker, "ts": time.time()}


def encode_event(ev: Event) -> bytes:
    data = _dumps(ev).encode()
    if len(data) > MAX_EVENT_BYTES:
        slim = {k: ev["payload"][k] for k in OUTCOME_KEYS if k in ev["payload"]} | {"truncated": True}
        data = _dumps({**ev, "payload": slim}).encode()
    return data


def make_outcome(task_id: str, status: str, result: Optional[Dict[str, Any]] = None, error: Optional[str] = None,
                 elapsed_s: float = 0.0, artifacts: Optional[Dict[str, str]] = None, backend: str = "asyncio", worker: str = "",
                 attempts: int = 1, retryable: bool = False) -> Dict[str, Any]:
    return _jsonable({"task_id": task_id, "status": status, "ok": status == "ok", "result": result or {}, "error": error,
                      "elapsed_s": elapsed_s, "artifacts": artifacts or {}, "backend": backend, "worker": worker,
                      "attempts": attempts, "retryable": retryable})


def terminal_event(outcome: Mapping[str, Any], worker: str) -> Event:
    return make_event(outcome["task_id"], STATUS_KIND.get(outcome["status"], "failed"), "done", 1.0 if outcome["ok"] else 0.0,
                      outcome.get("error") or "ok", dict(outcome), worker)


@dataclass
class S3Settings:
    endpoint: str = ""
    access_key: str = field(default="", repr=False)
    secret_key: str = field(default="", repr=False)
    bucket: str = ""
    prefix: str = "noosura"
    region: str = ""

    @classmethod
    def from_env(cls) -> "S3Settings":
        acct = _env("R2_ACCOUNT_ID")
        endpoint = _env("R2_ENDPOINT_URL", "NOOSURA_S3_ENDPOINT", default=f"https://{acct}.r2.cloudflarestorage.com" if acct else "")
        return cls(endpoint,
                   _env("R2_ACCESS_KEY_ID", "NOOSURA_S3_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"),
                   _env("R2_SECRET_ACCESS_KEY", "NOOSURA_S3_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY"),
                   _env("R2_BUCKET_NAME", "NOOSURA_S3_BUCKET", "AWS_S3_BUCKET"),
                   _env("NOOSURA_S3_PREFIX", default="noosura").strip("/"),
                   _env("NOOSURA_S3_REGION", "AWS_DEFAULT_REGION"))

    @property
    def configured(self) -> bool:
        return bool(self.access_key and self.secret_key and self.bucket)

    def export_environment(self) -> None:
        """Mirror aliases into the R2_* variables read by the studio's own R2Gateway."""
        for key, val in (("R2_ENDPOINT_URL", self.endpoint), ("R2_ACCESS_KEY_ID", self.access_key),
                         ("R2_SECRET_ACCESS_KEY", self.secret_key), ("R2_BUCKET_NAME", self.bucket)):
            if val:
                os.environ.setdefault(key, val)


@dataclass
class WorkerConfig:
    nats_url: str = "nats://127.0.0.1:4222"
    nats_mode: str = "auto"
    ray_mode: str = "auto"
    ray_address: str = ""
    ray_replicas: int = 1
    ray_gpus: float = -1.0
    subject_prefix: str = "noosura"
    ack_wait_s: float = 120.0
    max_deliver: int = 3
    heartbeat_s: float = 5.0
    concurrency: int = 2
    consume: bool = True
    out_dir: str = "noosura_worker_out"
    tiny: bool = False
    upload_results: bool = True
    input_roots: Tuple[str, ...] = ()
    studio_overrides: Dict[str, Any] = field(default_factory=dict)
    worker_id: str = field(default_factory=lambda: f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}")
    s3: S3Settings = field(default_factory=S3Settings.from_env)

    def __post_init__(self) -> None:
        for name in ("nats_mode", "ray_mode"):
            if getattr(self, name) not in ("auto", "on", "off"):
                raise ValueError(f"{name} must be auto|on|off, got {getattr(self, name)!r}")
        self.input_roots, self.concurrency = tuple(self.input_roots), max(1, int(self.concurrency))
        if not 0 < self.heartbeat_s < self.ack_wait_s or self.max_deliver < 1:
            raise ValueError("require 0 < heartbeat_s < ack_wait_s and max_deliver >= 1")

    @classmethod
    def from_env(cls, **overrides: Any) -> "WorkerConfig":
        env: Dict[str, Any] = dict(
            nats_url=_env("NATS_URL", "NOOSURA_NATS_URL", default="nats://127.0.0.1:4222"),
            nats_mode=_env("NOOSURA_NATS_MODE", default="auto"), ray_mode=_env("NOOSURA_RAY_MODE", default="auto"),
            ray_address=_env("NOOSURA_RAY_ADDRESS", "RAY_ADDRESS"), concurrency=int(_env("NOOSURA_WORKER_CONCURRENCY", default="2")),
            out_dir=_env("NOOSURA_WORKER_OUT_DIR", default="noosura_worker_out"),
            input_roots=tuple(p for p in _env("NOOSURA_INPUT_ROOTS").split(os.pathsep) if p))
        dev = _env("NOOSURA_DEVICE", "TORCH_DEVICE", "DEVICE", default="")
        if dev:
            so = dict(overrides.get("studio_overrides") or {})
            so.setdefault("device", _resolve_device(dev))
            overrides["studio_overrides"] = so
        return cls().with_overrides(**{**env, **overrides})

    def with_overrides(self, **kw: Any) -> "WorkerConfig":
        bad = set(kw) - {f.name for f in dataclasses.fields(self)}
        if bad:
            raise TypeError(f"unknown WorkerConfig fields: {sorted(bad)}")
        if isinstance(kw.get("s3"), Mapping):
            kw["s3"] = S3Settings(**kw["s3"])
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class EventHub:
    """Task-event fan-out: NATS core subjects when connected (cross-process), direct in-process dispatch otherwise."""

    def __init__(self, cfg: WorkerConfig) -> None:
        self.cfg, self.nc, self._sub, self._next = cfg, None, None, 0
        self._subs: Dict[int, Tuple[Optional[str], asyncio.Queue]] = {}
        self.done: "OrderedDict[str, Event]" = OrderedDict()
        self._futs: Dict[str, asyncio.Future] = {}

    @property
    def base(self) -> str:
        return f"{self.cfg.subject_prefix}.events"

    async def attach(self, nc: Any) -> None:
        self.nc = nc
        self._sub = await nc.subscribe(f"{self.base}.>", cb=self._on_message)

    async def detach(self) -> None:
        if self._sub is not None:
            with contextlib.suppress(Exception):
                await self._sub.unsubscribe()
        self._sub = self.nc = None

    async def _on_message(self, msg: Any) -> None:
        try:
            self.dispatch(json.loads(msg.data))
        except (ValueError, KeyError, TypeError) as exc:
            LOG.warning("dropped malformed event: %s", exc)

    async def publish(self, ev: Event) -> None:
        if self.nc is not None and getattr(self.nc, "is_connected", False):
            try:
                await self.nc.publish(f"{self.base}.{ev['task_id']}", encode_event(ev))
                return
            except Exception as exc:
                LOG.warning("NATS event publish failed (%s); dispatching locally", exc)
        self.dispatch(ev)

    def dispatch(self, ev: Event) -> None:
        for flt, q in list(self._subs.values()):
            if flt in (None, ev["task_id"]):
                if q.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                q.put_nowait(ev)
        if ev["kind"] in TERMINAL:
            self.done[ev["task_id"]] = ev
            while len(self.done) > TERMINAL_KEEP:
                self.done.popitem(last=False)
            fut = self._futs.pop(ev["task_id"], None)
            if fut is not None and not fut.done():
                fut.set_result(ev)

    async def stream(self, task_id: Optional[str] = None) -> AsyncIterator[Event]:
        q: asyncio.Queue = asyncio.Queue(maxsize=1024)
        key, self._next = self._next, self._next + 1
        self._subs[key] = (task_id, q)
        try:
            while True:
                ev = await q.get()
                yield ev
                if task_id is not None and ev["kind"] in TERMINAL:
                    return
        finally:
            self._subs.pop(key, None)

    async def wait(self, task_id: str, timeout: Optional[float] = None) -> Event:
        if task_id in self.done:
            return self.done[task_id]
        fut = self._futs.setdefault(task_id, asyncio.get_running_loop().create_future())
        return await asyncio.wait_for(asyncio.shield(fut), timeout)


class ObjectStore:
    """Cloudflare R2 / S3 uploader (boto3) configured from R2_* / NOOSURA_S3_* / AWS_* variables."""

    def __init__(self, s3: S3Settings) -> None:
        self.s3, self._client, self._lock = s3, None, threading.Lock()

    @property
    def reason(self) -> str:
        if boto3 is None:
            return "boto3 not installed"
        return "" if self.s3.configured else "S3/R2 credentials or bucket not set"

    @property
    def enabled(self) -> bool:
        return not self.reason

    def _c(self) -> Any:
        with self._lock:
            if self._client is None:
                self._client = boto3.client(
                    "s3", endpoint_url=self.s3.endpoint or None, aws_access_key_id=self.s3.access_key,
                    aws_secret_access_key=self.s3.secret_key, region_name=self.s3.region or "auto",
                    config=BotoConfig(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"}))
            return self._client

    def key(self, task_id: str, filename: str) -> str:
        return "/".join(p for p in (self.s3.prefix, "jobs", task_id, filename) if p)

    def uri(self, key: str) -> str:
        return f"s3://{self.s3.bucket}/{key}"

    def upload_file(self, path: Path, key: str) -> None:
        self._c().upload_file(str(path), self.s3.bucket, key)

    def put_json(self, key: str, obj: Any) -> None:
        self._c().put_object(Bucket=self.s3.bucket, Key=key, Body=_dumps(obj).encode(), ContentType="application/json")


class StudioExecutor:
    """Lazy, lock-serialised StudioAutomator wrapper with the 8 GB VRAM guard and post-job cache release."""

    def __init__(self, cfg: WorkerConfig) -> None:
        self.cfg, self._lock, self._automator = cfg, threading.Lock(), None

    def _build(self) -> Any:
        from noosura.ai_models.studio_automator import StudioAutomator
        kw: Dict[str, Any] = {"out_dir": self.cfg.out_dir, "tiny": bool(self.cfg.tiny)}
        if self.cfg.s3.bucket:
            kw["r2_bucket"] = self.cfg.s3.bucket
        so = dict(self.cfg.studio_overrides)
        # Always pass an explicit, concrete device to StudioAutomator; never empty/"auto"/"none".
        so["device"] = _resolve_device(str(so.get("device", "")))
        LOG.info("StudioAutomator device resolved to %r", so["device"])
        return StudioAutomator(**{**kw, **so})

    def produce(self, source: Any, name: str, overrides: Mapping[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._automator is None:
                LOG.info("building StudioAutomator (cold start) on device=%r",
                         _resolve_device(str(self.cfg.studio_overrides.get("device", ""))))
                self._automator = self._build()
            ov, torch = dict(overrides), _cuda_torch()
            if torch is not None:
                free_gib = torch.cuda.mem_get_info()[0] / 2 ** 30
                LOG.info("CUDA ready: %.2f GiB free", free_gib)
                if free_gib < VRAM_GUARD_GIB:
                    ov["texture_resolution"] = min(int(ov.get("texture_resolution", 4096)), 2048)
                    LOG.info("VRAM guard: <%.0f GiB free, texture_resolution capped at 2048", VRAM_GUARD_GIB)
            tmp_dir = None
            _prev_tempdir = tempfile.tempdir
            _prev_tmpdir_env = os.environ.get("TMPDIR")
            try:
                # Use /dev/shm (tmpfs) for intermediate files when available, to cut disk I/O latency.
                if os.path.isdir("/dev/shm"):
                    tmp_dir = tempfile.mkdtemp(prefix="noosura_", dir="/dev/shm")
                    tempfile.tempdir = tmp_dir
                    os.environ["TMPDIR"] = tmp_dir
                    LOG.info("using /dev/shm temp dir %r", tmp_dir)
                LOG.info("producing asset name=%r (device=%r)", name, ov.get("device", "cuda"))
                if torch is not None:
                    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    with torch.enable_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                        result = self._automator.produce(source, name=name, **ov)
                else:
                    result = self._automator.produce(source, name=name, **ov)
                LOG.info("production finished for %r", name)
                return _jsonable(result.to_dict() if hasattr(result, "to_dict") else result)
            finally:
                release_vram()
                if tmp_dir is not None:
                    with contextlib.suppress(OSError):
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                    tempfile.tempdir = _prev_tempdir
                    if _prev_tmpdir_env is None:
                        os.environ.pop("TMPDIR", None)
                    else:
                        os.environ["TMPDIR"] = _prev_tmpdir_env

    def close(self) -> None:
        with self._lock:
            automator, self._automator = self._automator, None
        if automator is not None:
            with contextlib.suppress(Exception):
                automator.close()


def _sanitize_mesh(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] not in (3, 4) or not len(faces):
        raise ValueError("inline mesh needs vertices[V,3] and faces[F,3|4]")
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("inline mesh has non-finite vertices or out-of-range face indices")
    try:
        from noosura.ai_models.runtime_shields import ByzantineImmuneFirewall
    except ImportError:
        return vertices, faces
    return ByzantineImmuneFirewall().sanitize_mesh(vertices, faces)


class TaskRunner:
    """Runs one task (source checks, studio production, artifact upload) and emits real-time progress events."""

    def __init__(self, cfg: WorkerConfig, sink: Callable[[Event], Awaitable[None]], store: Optional[ObjectStore] = None,
                 executor: Optional[StudioExecutor] = None, backend: str = "asyncio") -> None:
        self.cfg, self._sink, self.backend = cfg, sink, backend
        self.store, self.executor = store or ObjectStore(cfg.s3), executor or StudioExecutor(cfg)

    async def _emit(self, spec: Mapping[str, Any], kind: str, stage: str = "", progress: float = 0.0, message: str = "",
                    payload: Optional[Dict[str, Any]] = None) -> None:
        await self._sink(make_event(spec["task_id"], kind, stage, progress, message, payload, self.cfg.worker_id))

    def _materialize(self, source: Any, spec: Mapping[str, Any]) -> Any:
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            return self._download(source, spec)
        if isinstance(source, Mapping):
            try:
                v, f = np.asarray(source["vertices"], dtype=np.float64), np.asarray(source["faces"], dtype=np.int64)
            except KeyError as exc:
                raise ValueError(f"inline mesh is missing {exc}") from exc
            return _sanitize_mesh(v, f)
        path, roots = Path(str(source)).expanduser().resolve(), [Path(r).expanduser().resolve() for r in self.cfg.input_roots]
        if roots and not any(path == r or r in path.parents for r in roots):
            raise PermissionError(f"source outside allowed input roots: {path}")
        if not path.exists():
            raise FileNotFoundError(str(path))
        return str(path)

    def _download(self, url: str, spec: Mapping[str, Any]) -> str:
        parsed = urllib.parse.urlparse(url)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(parsed.path).name).strip("._")[:128] or "download"
        ext = Path(safe_name).suffix.lower()
        if ext not in MESH_EXTS:
            raise ValueError(f"unsupported download extension: {ext or '(none)'}")
        dest_dir = Path(self.cfg.out_dir) / "downloads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{spec['task_id']}_{safe_name}"
        request = urllib.request.Request(url, headers={"User-Agent": "noosura-worker/1.0"})
        with urllib.request.urlopen(request, timeout=120) as resp, open(dest, "wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        return str(dest)

    async def _produce(self, spec: Mapping[str, Any], source: Any, job_dir: Path, t0: float) -> Dict[str, Any]:
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", spec["name"] or spec["task_id"]).strip("._")[:64] or "asset"
        fut = asyncio.ensure_future(asyncio.to_thread(self.executor.produce, source, name, {**spec["overrides"], "out_dir": str(job_dir)}))
        try:
            while True:
                done, _ = await asyncio.wait({fut}, timeout=self.cfg.heartbeat_s)
                if done:
                    return fut.result()
                elapsed = time.perf_counter() - t0
                est_progress = min(0.85, 0.08 + 0.77 * (1.0 - (1.0 / (1.0 + elapsed / 45.0))))
                await self._emit(spec, "heartbeat", "running", round(est_progress, 3), f"running {elapsed:.0f}s", {"elapsed_s": round(elapsed, 3)})
        except asyncio.CancelledError:
            fut.add_done_callback(lambda f: f.cancelled() or f.exception())
            raise


    async def _publish(self, spec: Mapping[str, Any], result: Mapping[str, Any]) -> Dict[str, str]:
        files = {str(k): str(v) for k, v in (result.get("files") or {}).items() if v}
        artifacts = dict(files)
        if result.get("r2_keys"):
            return {**artifacts, "studio_r2_keys": _dumps(result["r2_keys"])}
        if not (self.store.enabled and self.cfg.upload_results):
            return artifacts
        await self._emit(spec, "uploading", "upload", 0.95, f"{len(files)} files")
        try:
            pending = [(label, Path(p)) for label, p in files.items() if Path(p).is_file()]

            def _upload_one(item: Tuple[str, Path]) -> Tuple[str, str]:
                label, p = item
                key = self.store.key(spec["task_id"], p.name)
                self.store.upload_file(p, key)
                return label, self.store.uri(key)

            if pending:
                # Upload the final .glb / .usdc / 4K maps concurrently instead of serially.
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    for label, uri in pool.map(_upload_one, pending):
                        artifacts[label] = uri
            manifest = self.store.key(spec["task_id"], "result.json")
            await asyncio.to_thread(self.store.put_json, manifest, {"task_id": spec["task_id"], "result": result, "artifacts": artifacts})
            artifacts["manifest"] = self.store.uri(manifest)
        except Exception as exc:
            LOG.warning("artifact upload failed for %s: %s", spec["task_id"], exc)
            artifacts["upload_error"] = f"{type(exc).__name__}: {exc}"
        return artifacts

    async def execute(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        t0, job_dir, wid = time.perf_counter(), Path(self.cfg.out_dir) / "jobs" / spec["task_id"], self.cfg.worker_id
        await self._emit(spec, "started", "start", 0.0, f"attempt {spec['attempt']} on {wid}")
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            result = await self._produce(spec, await asyncio.to_thread(self._materialize, spec["source"], spec), job_dir, t0)
            # Release the CUDA cache right after produce() and before uploading artifacts,
            # so uploads never contend with stale GPU allocations.
            _torch = _cuda_torch()
            if _torch is not None:
                _torch.cuda.empty_cache()
            stages = result.get("stages") or []
            if isinstance(stages, Mapping):
                stages = [{"name": k, **(v if isinstance(v, Mapping) else {"detail": v})} for k, v in stages.items()]
            for i, st in enumerate(stages):
                await self._emit(spec, "stage", str(_g(st, "name", f"stage{i}")), 0.1 + 0.8 * (i + 1) / len(stages), str(_g(st, "status", "")),
                                 {"elapsed_s": _g(st, "elapsed_s", 0.0), "detail": _g(st, "detail", "")})
            artifacts = await self._publish(spec, result)
            status = result.get("status") if result.get("status") in STATUS_KIND else "failed"
            error = result.get("error") or (None if status == "ok" else f"studio reported status {status!r}")
            return make_outcome(spec["task_id"], status, result, error, time.perf_counter() - t0, artifacts, self.backend, wid, spec["attempt"])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            status, retryable = classify_error(exc)
            LOG.warning("task %s %s: %s: %s", spec["task_id"], status, type(exc).__name__, exc)
            return make_outcome(spec["task_id"], status, None, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0, None,
                                self.backend, wid, spec["attempt"], retryable)


def _make_replica_class() -> type:
    """Plain class wrapped by ray.serve.deployment; one StudioAutomator per replica, events relayed through a Ray queue."""

    class StudioReplica:
        def __init__(self, cfg_dict: Dict[str, Any], queue: Any) -> None:
            self.cfg = WorkerConfig().with_overrides(**cfg_dict).with_overrides(worker_id=f"replica-{socket.gethostname()}-{os.getpid()}")
            self.queue = queue
            self.runner = TaskRunner(self.cfg, self._emit, ObjectStore(self.cfg.s3), StudioExecutor(self.cfg), backend="ray")

        def _put(self, item: Event) -> None:
            try:
                self.queue.put_nowait(item)
            except Exception as exc:
                LOG.debug("event dropped: %s", exc)

        async def _emit(self, ev: Event) -> None:
            await asyncio.to_thread(self._put, _jsonable(ev))

        async def run(self, spec_json: str) -> Dict[str, Any]:
            return await self.runner.execute(parse_task(json.loads(spec_json)))

    return StudioReplica


class RayBackend:
    """Ray Serve deployment of StudioReplica actors; progress events stream back over a ray.util.queue.Queue."""

    def __init__(self, cfg: WorkerConfig) -> None:
        self.cfg, self.handle, self._queue, self._owns_ray = cfg, None, None, False
        self._drain: Optional[asyncio.Task] = None
        self._hub: Optional[EventHub] = None

    @staticmethod
    def available() -> bool:
        try:
            return importlib.util.find_spec("ray") is not None and importlib.util.find_spec("ray.serve") is not None
        except (ImportError, ValueError):
            return False

    def _start_sync(self) -> None:
        import ray
        from ray import serve
        from ray.util.queue import Queue
        address = self.cfg.ray_address or os.environ.get("RAY_ADDRESS", "")
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, logging_level=logging.WARNING, **({"address": address} if address else {"include_dashboard": False}))
            self._owns_ray = True
        self._queue = Queue(maxsize=RAY_QUEUE)
        gpus = self.cfg.ray_gpus if self.cfg.ray_gpus >= 0 else (1.0 if _cuda_torch() is not None else 0.0)
        opts: Dict[str, Any] = {"name": "NoosuraStudio", "num_replicas": int(self.cfg.ray_replicas),
                                "ray_actor_options": {"num_cpus": 1, "num_gpus": gpus}}
        try:
            dep = serve.deployment(max_ongoing_requests=self.cfg.concurrency, **opts)(_make_replica_class())
        except TypeError:
            dep = serve.deployment(max_concurrent_queries=self.cfg.concurrency, **opts)(_make_replica_class())
        self.handle = serve.run(dep.bind(self.cfg.to_dict(), self._queue), name=RAY_APP, route_prefix=None)

    async def start(self, hub: EventHub) -> None:
        await asyncio.to_thread(self._start_sync)
        self._hub = hub
        self._drain = asyncio.ensure_future(self._drain_loop())

    async def _drain_loop(self) -> None:
        from ray.util.queue import Empty
        while True:
            try:
                await self._hub.publish(await self._queue.get_async(timeout=1.0))
            except Empty:
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("Ray event relay error: %s", exc)
                await asyncio.sleep(1.0)

    async def execute(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        payload = _dumps(spec)
        data = await asyncio.to_thread(lambda: self.handle.run.remote(payload).result())
        await asyncio.sleep(0.1)
        return data

    def _stop_sync(self) -> None:
        import ray
        from ray import serve
        with contextlib.suppress(Exception):
            serve.delete(RAY_APP)
        if self._owns_ray:
            with contextlib.suppress(Exception):
                serve.shutdown()
            ray.shutdown()

    async def stop(self) -> None:
        if self._drain is not None:
            self._drain.cancel()
            await asyncio.gather(self._drain, return_exceptions=True)
            self._drain = None
        await asyncio.to_thread(self._stop_sync)
        self.handle = None


class NoosuraWorkerService:
    """Submit/consume studio jobs over NATS JetStream + Ray Serve, degrading to in-process asyncio automatically."""

    def __init__(self, config: Optional[WorkerConfig] = None, **overrides: Any) -> None:
        base = config or WorkerConfig.from_env()
        self.cfg = base.with_overrides(**overrides) if overrides else base
        self.hub, self.store = EventHub(self.cfg), ObjectStore(self.cfg.s3)
        self.local = TaskRunner(self.cfg, self.hub.publish, self.store)
        self.nc: Any = None
        self.js: Any = None
        self.ray: Optional[RayBackend] = None
        self.notes: Dict[str, str] = {}
        self._ray_failures, self._tasks = 0, set()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._sem, self._halt = asyncio.Semaphore(self.cfg.concurrency), asyncio.Event()
        self._started = self._stopping = False

    async def __aenter__(self) -> "NoosuraWorkerService":
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.stop()

    def _spawn(self, coro: Awaitable[Any]) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def start(self) -> "NoosuraWorkerService":
        if self._started:
            return self
        self.cfg.s3.export_environment()
        await self._start_nats()
        await self._start_ray()
        for _ in range(self.cfg.concurrency):
            self._spawn(self._local_worker())
        if self.js is not None and self.cfg.consume:
            self._spawn(self._jetstream_loop())
        self._started = True
        LOG.info("worker up: %s", _dumps(self.status()))
        return self

    async def _start_nats(self) -> None:
        mode, p = self.cfg.nats_mode, self.cfg.subject_prefix
        if mode == "off" or nats is None:
            if mode == "on":
                raise RuntimeError("nats-py is not installed")
            self.notes["nats"] = "disabled" if mode == "off" else "nats-py not installed"
            return
        if mode == "auto" and not _tcp_reachable(self.cfg.nats_url):
            LOG.warning("NATS endpoint unreachable (%s); single-node asyncio fallback", self.cfg.nats_url)
            self.notes["nats"] = f"unreachable: {self.cfg.nats_url}"
            return
        try:
            self.nc = await asyncio.wait_for(nats.connect(servers=[self.cfg.nats_url], name=self.cfg.worker_id, connect_timeout=CONNECT_TIMEOUT_S,
                                                          max_reconnect_attempts=-1, reconnect_time_wait=2), timeout=2 * CONNECT_TIMEOUT_S + 1.0)
            self.js = self.nc.jetstream()
            for name, subject, extra in ((f"{p.upper()}_JOBS", f"{p}.tasks.>", {"retention": RetentionPolicy.WORK_QUEUE, "max_age": 7 * 86400.0}),
                                         (f"{p.upper()}_EVENTS", f"{p}.events.>", {"max_age": 3600.0})):
                try:
                    await self.js.stream_info(name)
                except JsNotFound:
                    await self.js.add_stream(StreamConfig(name=name, subjects=[subject], **extra))
            await self.hub.attach(self.nc)
        except Exception as exc:
            if mode == "on":
                raise
            LOG.warning("NATS unavailable (%s); single-node asyncio fallback", exc)
            self.notes["nats"] = f"unavailable: {type(exc).__name__}: {exc}"
            await self._close_nats()

    async def _close_nats(self) -> None:
        nc, self.nc, self.js = self.nc, None, None
        if nc is not None:
            with contextlib.suppress(Exception):
                await nc.drain()

    async def _start_ray(self) -> None:
        mode = self.cfg.ray_mode
        address = self.cfg.ray_address or os.environ.get("RAY_ADDRESS", "")
        if mode == "off":
            self.notes["ray"] = "disabled"
            return
        if mode == "auto" and not address:
            self.notes["ray"] = "no Ray cluster address"
            return
        if mode == "auto" and not _tcp_reachable(address):
            self.notes["ray"] = f"Ray address unreachable: {address}"
            return
        if not RayBackend.available():
            if mode == "on":
                raise RuntimeError("ray[serve] is not installed")
            self.notes["ray"] = "ray[serve] not installed"
            return
        backend = RayBackend(self.cfg)
        try:
            await backend.start(self.hub)
            self.ray = backend
        except Exception as exc:
            if mode == "on":
                raise
            LOG.warning("Ray Serve unavailable (%s); asyncio fallback", exc)
            self.notes["ray"] = f"unavailable: {type(exc).__name__}: {exc}"
            with contextlib.suppress(Exception):
                await backend.stop()

    async def submit(self, source: Any, *, name: str = "", overrides: Optional[Mapping[str, Any]] = None,
                     task_id: Optional[str] = None) -> str:
        await self.start()
        spec = parse_task({"source": source, "name": name, "overrides": overrides, "task_id": task_id})
        await self.hub.publish(make_event(spec["task_id"], "queued", "queue", 0.0, "queued", None, self.cfg.worker_id))
        if self.js is not None:
            try:
                await self.js.publish(f"{self.cfg.subject_prefix}.tasks.submit", _dumps(spec).encode(), timeout=5.0,
                                      headers={"Nats-Msg-Id": spec["task_id"]})
                return spec["task_id"]
            except Exception as exc:
                LOG.warning("JetStream publish failed (%s); queueing locally", exc)
        self._queue.put_nowait(spec)
        return spec["task_id"]

    async def wait(self, task_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Block until the terminal event; returns the outcome dict {task_id, status, ok, result, error, artifacts, ...}."""
        return {"task_id": task_id, **(await self.hub.wait(task_id, timeout))["payload"]}

    async def run(self, source: Any, *, name: str = "", overrides: Optional[Mapping[str, Any]] = None,
                  timeout: Optional[float] = None) -> Dict[str, Any]:
        return await self.wait(await self.submit(source, name=name, overrides=overrides), timeout)

    def events(self, task_id: Optional[str] = None) -> AsyncIterator[Event]:
        return self.hub.stream(task_id)

    async def _execute(self, spec: Dict[str, Any], beat: Optional[Callable[[], Awaitable[Any]]] = None) -> Dict[str, Any]:
        keepalive = self._spawn(self._beat_loop(beat)) if beat is not None else None
        try:
            if self.ray is not None:
                try:
                    outcome = await self.ray.execute(spec)
                    self._ray_failures = 0
                    return outcome
                except Exception as exc:
                    self._ray_failures += 1
                    LOG.warning("Ray execution failed (%s); local fallback (%d/3)", exc, self._ray_failures)
                    if self._ray_failures >= 3:
                        backend, self.ray = self.ray, None
                        self.notes["ray"] = "disabled after repeated failures"
                        with contextlib.suppress(Exception):
                            await backend.stop()
            return await self.local.execute(spec)
        finally:
            if keepalive is not None:
                keepalive.cancel()

    async def _beat_loop(self, beat: Callable[[], Awaitable[Any]]) -> None:
        while True:
            await asyncio.sleep(self.cfg.heartbeat_s)
            with contextlib.suppress(Exception):
                await beat()

    async def _local_worker(self) -> None:
        while True:
            spec = await self._queue.get()
            try:
                async with self._sem:
                    outcome = await self._execute(spec)
                await self.hub.publish(terminal_event(outcome, self.cfg.worker_id))
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception("local worker failed on %s", spec["task_id"])

    async def _jetstream_loop(self) -> None:
        psub = None
        while not self._stopping:
            try:
                if psub is None:
                    psub = await self.js.pull_subscribe(
                        f"{self.cfg.subject_prefix}.tasks.submit", durable=f"{self.cfg.subject_prefix}-studio-workers",
                        stream=f"{self.cfg.subject_prefix.upper()}_JOBS",
                        config=ConsumerConfig(ack_policy=AckPolicy.EXPLICIT, ack_wait=self.cfg.ack_wait_s, max_deliver=self.cfg.max_deliver))
                await self._sem.acquire()
                try:
                    msgs = await psub.fetch(1, timeout=2.0)
                except NatsTimeout:
                    self._sem.release()
                    continue
                except BaseException:
                    self._sem.release()
                    raise
                self._spawn(self._handle_msg(msgs[0]))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("JetStream fetch failed: %s", exc)
                psub = None
                await asyncio.sleep(2.0)

    async def _handle_msg(self, msg: Any) -> None:
        wid = self.cfg.worker_id
        try:
            try:
                spec = parse_task(json.loads(msg.data))
            except (ValueError, TypeError) as exc:
                LOG.warning("terminating malformed task message: %s", exc)
                await msg.term()
                return
            with contextlib.suppress(Exception):
                spec["attempt"] = max(spec["attempt"], int(msg.metadata.num_delivered))
            if spec["task_id"] in self.hub.done:
                await msg.ack()
                return
            outcome = await self._execute(spec, msg.in_progress)
            if outcome["status"] == "failed" and outcome["retryable"] and spec["attempt"] < self.cfg.max_deliver:
                await self.hub.publish(make_event(spec["task_id"], "retry", "retry", 0.0, outcome["error"] or "transient failure",
                                                  {"attempt": spec["attempt"]}, wid))
                await msg.nak(delay=min(60.0, 2.0 ** spec["attempt"]))
            else:
                await self.hub.publish(terminal_event(outcome, wid))
                await msg.ack()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception("JetStream handler failed")
            with contextlib.suppress(Exception):
                await msg.nak()
        finally:
            self._sem.release()

    def status(self) -> Dict[str, Any]:
        return {"worker_id": self.cfg.worker_id, "concurrency": self.cfg.concurrency, "consume": self.cfg.consume,
                "execution": "ray" if self.ray is not None else "asyncio",
                "transport": "nats-jetstream" if self.js is not None else "local-queue", "notes": dict(self.notes),
                "storage": {"enabled": self.store.enabled, "bucket": self.cfg.s3.bucket, "reason": self.store.reason}}

    async def serve_forever(self) -> None:
        """Start and block until `request_stop()` or cancellation (Ctrl-C)."""
        await self.start()
        await self._halt.wait()

    def request_stop(self) -> None:
        self._halt.set()

    async def stop(self) -> None:
        if not self._started:
            return
        self._stopping = True
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.ray is not None:
            with contextlib.suppress(Exception):
                await self.ray.stop()
            self.ray = None
        await self.hub.detach()
        await self._close_nats()
        await asyncio.to_thread(self.local.executor.close)
        self._started = False


def distributed_backends() -> Dict[str, Any]:
    """Report which distributed backends are importable/configured without starting anything."""
    cfg = WorkerConfig.from_env()
    store = ObjectStore(cfg.s3)
    return {"nats": {"importable": nats is not None, "url": cfg.nats_url}, "ray": {"importable": RayBackend.available(), "address": cfg.ray_address},
            "storage": {"enabled": store.enabled, "reason": store.reason, "bucket": cfg.s3.bucket, "endpoint": cfg.s3.endpoint},
            "fallback": "asyncio"}


async def run_studio_task(source: Any, *, name: str = "", overrides: Optional[Mapping[str, Any]] = None,
                          timeout: Optional[float] = None, **config_overrides: Any) -> Dict[str, Any]:
    """One-shot helper: start a service, run one job to its terminal outcome dict, shut down."""
    async with NoosuraWorkerService(**config_overrides) as svc:
        return await svc.run(source, name=name, overrides=overrides, timeout=timeout)


def main() -> int:
    """Run a long-lived worker: `python -m noosura.backend.ray_nats_worker` (config via NATS_URL, RAY_ADDRESS, R2_* env)."""
    logging.basicConfig(level=os.environ.get("NOOSURA_LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")

    async def _run() -> None:
        async with NoosuraWorkerService() as svc:
            await svc.serve_forever()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    return 0


__all__ = ["WorkerConfig", "S3Settings", "EventHub", "ObjectStore", "StudioExecutor", "TaskRunner", "RayBackend", "NoosuraWorkerService",
           "parse_task", "make_event", "make_outcome", "terminal_event", "classify_error", "release_vram", "distributed_backends",
           "run_studio_task", "main"]

if __name__ == "__main__":
    sys.exit(main())
