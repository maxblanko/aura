"""Master production orchestrator: ingest -> PBR -> topology -> rig -> physics -> motion -> verify -> USD+GLB -> R2."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import hashlib
import importlib.util
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

log = logging.getLogger("noosura.studio")

SUITE_KEY = "production/noosura_gameready_suite.pt"
STAGE_ORDER: Tuple[str, ...] = ("ingest", "pbr", "topology", "geometry", "rig", "continuum", "planning",
                                "motion", "evo", "verify", "export", "upload")
_STAGE_FLAGS = {"continuum": "enable_continuum", "planning": "enable_planning", "motion": "enable_motion",
                "evo": "enable_evo", "upload": "upload"}
_VRAM_GUARD_BYTES = 8 * 2**30
_G = 9.81


class StudioError(RuntimeError):
    """Raised when a production stage cannot honour its contract."""


@dataclass(frozen=True)
class StudioConfig:
    out_dir: str = "studio_out"
    cache_dir: str = "studio_cache"
    seed: int = 0
    archetype: str = "humanoid"
    up_axis: str = "Y"
    tiny: Optional[bool] = None
    device: str = "auto"
    texture_resolution: int = 4096
    bleed_pixels: int = 8
    max_joints: int = 64
    uv_max_faces: int = 200_000
    clip: str = "Walk"
    policy_iterations: int = 0
    character_height_m: float = 1.75
    total_mass_kg: float = 70.0
    continuum_frames: int = 8
    quad_max_faces: int = 200_000
    enable_quads: bool = True
    enable_continuum: bool = True
    enable_planning: bool = True
    enable_motion: bool = True
    enable_evo: bool = False
    evo_budget_s: float = 3.0
    apply_neural_displacement: bool = False
    require_verified: bool = True
    use_compile: bool = True
    force_fallback: bool = False
    upload: bool = True
    r2_bucket: str = "noosura-dataset"
    r2_prefix: str = "production/assets"
    suite_key: str = SUITE_KEY
    hot_reload_interval_s: float = 30.0
    trust_checkpoint: bool = False
    critical: Tuple[str, ...] = ("ingest", "pbr", "rig")

    def __post_init__(self) -> None:
        if not 1 <= self.max_joints <= 64:
            raise ValueError("max_joints must be within [1, 64]")
        if self.texture_resolution < 16 or self.continuum_frames < 0 or self.character_height_m <= 0:
            raise ValueError("invalid StudioConfig dimensions")
        if self.up_axis.upper() not in ("Y", "Z"):
            raise ValueError("up_axis must be 'Y' or 'Z'")

    def with_overrides(self, **kw: Any) -> "StudioConfig":
        return dataclasses.replace(self, **kw)

    @classmethod
    def tiny_local(cls, **kw: Any) -> "StudioConfig":
        base = dict(tiny=True, texture_resolution=512, continuum_frames=2, upload=False, use_compile=False)
        base.update(kw)
        return cls(**base)


@dataclass
class StageRecord:
    name: str
    status: str
    elapsed_s: float
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class StudioResult:
    name: str
    status: str
    stages: List[StageRecord]
    files: Dict[str, str]
    verified: bool
    attestation_ok: Optional[bool]
    r2_keys: List[str]
    suite_etag: Optional[str]
    compiled: bool
    precision: str
    elapsed_s: float
    summary: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def stage(self, name: str) -> Optional[StageRecord]:
        return next((s for s in self.stages if s.name == name), None)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["ok"] = self.ok
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str, indent=2)


@dataclass
class _Job:
    name: str
    source: Any
    cfg: StudioConfig
    seed: int
    out: Path
    v: Optional[np.ndarray] = None
    f: Optional[np.ndarray] = None
    uvs: Optional[np.ndarray] = None
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    scale: float = 1.0
    unit_m: float = 1.0
    guide: Any = None
    pbr: Any = None
    textures: Dict[str, np.ndarray] = field(default_factory=dict)
    feat: Optional[np.ndarray] = None
    topo: Optional[np.ndarray] = None
    rig: Dict[str, Any] = field(default_factory=dict)
    muscles: Dict[str, np.ndarray] = field(default_factory=dict)
    plan: Dict[str, Any] = field(default_factory=dict)
    anim: Dict[str, Any] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)
    bundle: Any = None
    report: Any = None
    files: Dict[str, str] = field(default_factory=dict)
    attestation_ok: Optional[bool] = None
    r2_keys: List[str] = field(default_factory=list)
    arena: Any = None
    tex_res: int = 512
    abort: bool = False
    rejected: bool = False


# --------------------------------------------------------------------------- helpers
def _np(x: Any, dtype: Any = None) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach()
        x = x.float() if x.is_floating_point() else x
        x = x.cpu().numpy()
    a = np.asarray(x)
    return a if dtype is None else a.astype(dtype, copy=False)


def _tt(x: Any, device: torch.device, dtype: Any = torch.float32) -> torch.Tensor:
    return torch.as_tensor(x, dtype=dtype, device=device)


def _fit_channels(a: np.ndarray, c: int) -> np.ndarray:
    k = a.shape[-1]
    if k >= c:
        return a[..., :c]
    return np.concatenate([a, np.zeros(a.shape[:-1] + (c - k,), a.dtype)], -1)


def _count(x: Any) -> int:
    return int(x) if isinstance(x, (int, np.integer)) else len(x)


def _tris(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, np.int64)
    if f.ndim != 2 or f.shape[1] not in (3, 4):
        raise StudioError(f"faces must be [F,3|4], got {f.shape}")
    return f if f.shape[1] == 3 else np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]], 0)


def _make_cfg(cls: Any, tiny: bool, **kw: Any) -> Any:
    obj = None
    if not tiny:
        with contextlib.suppress(TypeError):
            obj = cls()
    if obj is None:
        obj = cls.tiny_local() if hasattr(cls, "tiny_local") else cls()
    names = {f.name for f in dataclasses.fields(obj)} if dataclasses.is_dataclass(obj) else set()
    kw = {k: v for k, v in kw.items() if k in names}
    if not kw:
        return obj
    try:
        return dataclasses.replace(obj, **kw)
    except Exception:
        for k, v in kw.items():
            with contextlib.suppress(Exception):
                object.__setattr__(obj, k, v)
        return obj


def _first(fn: Any, variants: Sequence[Tuple[tuple, dict]]) -> Any:
    last: Optional[BaseException] = None
    for args, kwargs in variants:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - signature probing across native backends
            last = exc
    raise StudioError(f"all call variants failed: {last!r}")


def _unpack_mesh(res: Any) -> Tuple[np.ndarray, np.ndarray]:
    items = res if isinstance(res, (tuple, list)) else [getattr(res, "vertices", None), getattr(res, "faces", None)]
    nv = nf = None
    for it in items:
        if it is None or isinstance(it, (dict, str)):
            continue
        a = _np(it)
        if a.ndim == 2 and a.shape[1] == 3:
            if np.issubdtype(a.dtype, np.integer):
                nf = a.astype(np.int64) if nf is None else nf
            elif nv is None:
                nv = a.astype(np.float64)
    if nv is None or nf is None or nf.size == 0 or nf.min() < 0 or nf.max() >= len(nv):
        raise StudioError("unrecognised mesh result")
    return nv, nf


def _to_up_y(p: np.ndarray, up: str) -> np.ndarray:
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1) if up.upper() == "Z" else p


def _from_up_y(p: np.ndarray, up: str) -> np.ndarray:
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) if up.upper() == "Z" else p


def _pick_feet(pos: np.ndarray) -> List[int]:
    y = pos[:, 1]
    order = np.argsort(y)
    first = int(order[0])
    gap = 0.05 * (float(np.ptp(y)) + 1e-9)
    rest = [int(i) for i in order[1:] if abs(pos[i, 0] - pos[first, 0]) + abs(pos[i, 2] - pos[first, 2]) > gap]
    return [first] + rest[:1]


def _safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "asset"
    return s if not s[0].isdigit() else f"a_{s}"


def _vram(device: torch.device) -> Tuple[float, bool]:
    if device.type != "cuda":
        return float("inf"), False
    free, _ = torch.cuda.mem_get_info(device)
    return free / 2**30, free < _VRAM_GUARD_BYTES


def _amp(device: torch.device) -> Any:
    if device.type != "cuda":
        return contextlib.nullcontext()
    major = torch.cuda.get_device_capability(device)[0]
    return torch.autocast("cuda", dtype=torch.bfloat16 if major >= 8 else torch.float16)


def _precision_name(device: torch.device) -> str:
    if device.type != "cuda":
        return "float32"
    return "bfloat16" if torch.cuda.get_device_capability(device)[0] >= 8 else "float16"


def compile_supported(device: torch.device) -> bool:
    return (device.type == "cuda" and hasattr(torch, "compile")
            and tuple(torch.cuda.get_device_capability(device)) >= (7, 0))


def _release_device(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def derive_muscles(heads: np.ndarray, tails: np.ndarray, radius: np.ndarray, parents: np.ndarray,
                   unit_m: float = 1.0, sigma: float = 3.0e5) -> Dict[str, np.ndarray]:
    """One fusiform muscle per bone: parent bone 25% -> child bone 75%, f_max = sigma * pi r^2."""
    child = np.flatnonzero(parents >= 0)
    if child.size == 0:
        return {"origins": np.zeros((0, 3), np.float32), "insertions": np.zeros((0, 3), np.float32),
                "params": np.zeros((0, 6), np.float32), "bone": np.zeros((0,), np.int64)}
    par = parents[child]
    origin = heads[par] + 0.25 * (tails[par] - heads[par])
    insert = heads[child] + 0.75 * (tails[child] - heads[child])
    span = np.maximum(np.linalg.norm(insert - origin, axis=1), 1e-9)
    r = np.maximum(radius[child], 1e-6)
    f_max = sigma * np.pi * (r * unit_m) ** 2
    params = np.stack([f_max, 0.9 * span, 0.225 * span, np.full_like(span, 0.1), np.full_like(span, 0.05), r], 1)
    return {"origins": origin.astype(np.float32), "insertions": insert.astype(np.float32),
            "params": params.astype(np.float32), "bone": child.astype(np.int64)}


def _raster(mask: np.ndarray, tri: np.ndarray, lo: np.ndarray, size: int, chunk: int = 2048) -> None:
    if len(tri) == 0:
        return
    res, off = mask.shape[0], np.arange(size)
    for s in range(0, len(tri), chunk):
        t, l = tri[s:s + chunk], lo[s:s + chunk]
        px = (l[:, 0, None] + off[None, :])[:, None, :]
        py = (l[:, 1, None] + off[None, :])[:, :, None]

        def edge(p: np.ndarray, q: np.ndarray) -> np.ndarray:
            return ((q[:, 0] - p[:, 0])[:, None, None] * (py - p[:, 1][:, None, None])
                    - (q[:, 1] - p[:, 1])[:, None, None] * (px - p[:, 0][:, None, None]))

        e0, e1, e2 = edge(t[:, 0], t[:, 1]), edge(t[:, 1], t[:, 2]), edge(t[:, 2], t[:, 0])
        eps = 1e-9
        inside = ((e0 >= -eps) & (e1 >= -eps) & (e2 >= -eps)) | ((e0 <= eps) & (e1 <= eps) & (e2 <= eps))
        inside &= (px >= 0) & (px < res) & (py >= 0) & (py < res)
        n, yy, xx = np.nonzero(inside)
        mask[l[n, 1] + yy, l[n, 0] + xx] = True


def uv_coverage_mask(uvs: np.ndarray, faces: np.ndarray, res: int) -> np.ndarray:
    """Rasterise UV triangles into a [res,res] bool coverage mask (row = v, col = u)."""
    mask = np.zeros((res, res), bool)
    uv = np.clip(np.nan_to_num(np.asarray(uvs, np.float64)), 0.0, 1.0) * (res - 1)
    mask[np.rint(uv[:, 1]).astype(int), np.rint(uv[:, 0]).astype(int)] = True
    tri = uv[faces]
    lo = np.floor(tri.min(1)).astype(int)
    span = (np.ceil(tri.max(1)).astype(int) - lo).max(1) + 1
    small = span <= 24
    _raster(mask, tri[small], lo[small], 25)
    for t, l, s in zip(tri[~small], lo[~small], span[~small]):
        _raster(mask, t[None], l[None], int(s))
    return mask


def _resize_mask(mask: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    if mask.shape == tuple(hw):
        return mask
    ri = (np.arange(hw[0]) * mask.shape[0] // hw[0]).astype(int)
    ci = (np.arange(hw[1]) * mask.shape[1] // hw[1]).astype(int)
    return mask[np.ix_(ri, ci)]


# --------------------------------------------------------------------------- R2 + hot reload + compile
class R2Gateway:
    """Cloudflare R2 (S3 API) client with ETag probing, atomic downloads and retried uploads."""

    def __init__(self, cfg: StudioConfig) -> None:
        self.bucket, self.client = cfg.r2_bucket, None
        acct = os.environ.get("R2_ACCOUNT_ID")
        endpoint = os.environ.get("R2_ENDPOINT_URL") or (f"https://{acct}.r2.cloudflarestorage.com" if acct else None)
        key, secret = os.environ.get("R2_ACCESS_KEY_ID"), os.environ.get("R2_SECRET_ACCESS_KEY")
        if endpoint and key and secret and importlib.util.find_spec("boto3") is not None:
            import boto3
            from botocore.config import Config
            self.client = boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=key,
                                       aws_secret_access_key=secret, region_name="auto",
                                       config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}))

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def etag(self, key: str) -> Optional[str]:
        if not self.enabled:
            return None
        try:
            return str(self.client.head_object(Bucket=self.bucket, Key=key)["ETag"]).strip('"')
        except Exception as exc:  # noqa: BLE001 - missing key / transient network
            log.debug("R2 head_object(%s) failed: %r", key, exc)
            return None

    def download(self, key: str, dest: Path) -> str:
        resp = self.client.get_object(Bucket=self.bucket, Key=key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            for chunk in resp["Body"].iter_chunks(1 << 20):
                fh.write(chunk)
        return str(resp["ETag"]).strip('"')

    def upload(self, path: Path, key: str) -> str:
        ctype = {".glb": "model/gltf-binary", ".json": "application/json"}.get(path.suffix.lower(), "application/octet-stream")
        last: Optional[BaseException] = None
        for attempt in range(3):
            try:
                self.client.upload_file(str(path), self.bucket, key, ExtraArgs={"ContentType": ctype})
                return key
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(2.0 ** attempt)
        raise StudioError(f"R2 upload of {key} failed: {last!r}")


def _slice_state(payload: Any, name: str) -> Dict[str, torch.Tensor]:
    if not isinstance(payload, Mapping):
        return {}
    prefix = name + "."
    for box in (payload, payload.get("modules"), payload.get("model"), payload.get("state_dict")):
        if not isinstance(box, Mapping):
            continue
        sub = box.get(name)
        if isinstance(sub, Mapping):
            return {k: v for k, v in sub.items() if torch.is_tensor(v)}
        flat = {k[len(prefix):]: v for k, v in box.items() if isinstance(k, str) and k.startswith(prefix) and torch.is_tensor(v)}
        if flat:
            return flat
    return {}


class SuiteHotReloader:
    """Tracks the production suite checkpoint on R2 by ETag and re-applies it to live modules."""

    def __init__(self, cfg: StudioConfig, gateway: R2Gateway) -> None:
        self.cfg, self.gateway = cfg, gateway
        self.path = Path(cfg.cache_dir) / Path(cfg.suite_key).name
        self._etag_file = self.path.with_name(self.path.name + ".etag")
        self.payload: Any = None
        self.etag: Optional[str] = None
        self.version = 0
        self._last = -1e18
        self._lock = threading.RLock()
        if self.path.exists():
            with contextlib.suppress(Exception):
                self.payload = self._load(self.path)
                self.etag = self._etag_file.read_text().strip() if self._etag_file.exists() else None
                self.version = 1

    def _load(self, path: Path) -> Any:
        return torch.load(path, map_location="cpu", weights_only=not self.cfg.trust_checkpoint)

    def check(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and now - self._last < self.cfg.hot_reload_interval_s:
            return False
        with self._lock:
            self._last = now
            if not self.gateway.enabled:
                return False
            remote = self.gateway.etag(self.cfg.suite_key)
            if not remote or remote == self.etag:
                return False
            tmp = self.path.with_name(self.path.name + ".part")
            try:
                got = self.gateway.download(self.cfg.suite_key, tmp)
                payload = self._load(tmp)
                os.replace(tmp, self.path)
            except Exception as exc:  # noqa: BLE001 - keep the previous weights on any failure
                log.warning("suite hot-reload rejected: %r", exc)
                with contextlib.suppress(OSError):
                    tmp.unlink()
                return False
            self.payload, self.etag = payload, got
            self.version += 1
            self._etag_file.write_text(got)
            return True

    def apply(self, name: str, module: torch.nn.Module) -> int:
        with self._lock:
            state = _slice_state(self.payload, name)
            own = module.state_dict()
            usable = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
            if usable:
                module.load_state_dict(usable, strict=False)
            return len(usable)


class GuardedModule:
    """Compiled-with-eager-fallback callable that forwards attributes to the eager module."""

    def __init__(self, eager: Any, compiled: Any) -> None:
        self.__dict__.update(eager=eager, compiled=compiled, fallback_reason=None)

    def __call__(self, *a: Any, **k: Any) -> Any:
        if self.compiled is not None:
            try:
                mark = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
                if mark is not None:
                    mark()
                return self.compiled(*a, **k)
            except Exception as exc:  # noqa: BLE001 - inductor/cudagraph failure -> permanent eager fallback
                log.warning("torch.compile fallback to eager: %r", exc)
                self.__dict__.update(compiled=None, fallback_reason=repr(exc))
        return self.eager(*a, **k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["eager"], name)


def _eager(obj: Any) -> Any:
    return obj.__dict__["eager"] if isinstance(obj, GuardedModule) else obj


# --------------------------------------------------------------------------- orchestrator
class StudioAutomator:
    """Runs the full 10-pillar asset pipeline for one or many sources."""

    _STAGES = tuple((n, f"_s_{n}") for n in STAGE_ORDER)

    def __init__(self, config: Optional[StudioConfig] = None, **overrides: Any) -> None:
        base = config or StudioConfig()
        self.cfg = base.with_overrides(**overrides) if overrides else base
        want_cuda = self.cfg.device in ("auto", "cuda") and torch.cuda.is_available()
        if want_cuda:
            # Explicit integer index: torch.device("cuda") has index None, which
            # torch.cuda.mem_get_info / get_device_capability reject with
            # ValueError("... but got: cuda").
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")
        _, low = _vram(self.device)
        self.tiny = bool(self.cfg.tiny) if self.cfg.tiny is not None else (self.device.type != "cuda" or low)
        self.compile_ok = bool(self.cfg.use_compile and compile_supported(self.device))
        self.gateway = R2Gateway(self.cfg)
        self.reloader = SuiteHotReloader(self.cfg, self.gateway)
        self.loaded: Dict[str, int] = {}
        self._modules: Dict[str, Any] = {}
        self._acc: Any = None
        self._fw: Any = None
        self._ing: Any = None
        self._zk_key = os.environ.get("NOOSURA_ZK_KEY", "").encode() or secrets.token_bytes(32)
        Path(self.cfg.cache_dir).mkdir(parents=True, exist_ok=True)
        self.reloader.check(force=True)

    # ---- lazily built shared services
    @property
    def acc(self) -> Any:
        if self._acc is None:
            from noosura.geometry.native_accelerator import get_accelerator
            self._acc = get_accelerator(self.device, self.cfg.force_fallback)
        return self._acc

    @property
    def firewall(self) -> Any:
        if self._fw is None:
            from noosura.ai_models.runtime_shields import ByzantineImmuneFirewall
            self._fw = ByzantineImmuneFirewall()
        return self._fw

    def _ingestor(self, cfg: StudioConfig) -> Any:
        from noosura.geometry.universal_ingestor import UniversalIngestor
        return UniversalIngestor(auto_uv=True, uv_max_faces=cfg.uv_max_faces, force_fallback=cfg.force_fallback)

    def _get(self, key: str, factory: Any, *, compile_it: bool = False) -> Any:
        obj = self._modules.get(key)
        if obj is None:
            obj = factory()
            if isinstance(obj, torch.nn.Module):
                obj = obj.to(self.device).eval()
                self.loaded[key] = self.reloader.apply(key, obj)
                if compile_it and self.compile_ok:
                    try:
                        obj = GuardedModule(obj, torch.compile(obj, mode="reduce-overhead"))
                    except Exception as exc:  # noqa: BLE001
                        log.warning("torch.compile unavailable for %s: %r", key, exc)
            self._modules[key] = obj
        return obj

    def hot_reload(self, force: bool = False) -> bool:
        if not self.reloader.check(force):
            return False
        for key, mod in self._modules.items():
            if isinstance(_eager(mod), torch.nn.Module):
                self.loaded[key] = self.reloader.apply(key, _eager(mod))
        return True

    def _texture_res(self, cfg: StudioConfig) -> int:
        big = (self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
               and not _vram(self.device)[1] and not self.tiny)
        return cfg.texture_resolution if big else min(cfg.texture_resolution, 512)

    def _attestor(self, res: int, cfg: StudioConfig) -> Any:
        from noosura.ai_models.runtime_shields import ZKVerificationAttestor
        return ZKVerificationAttestor(self._zk_key, deterministic=False, seed=cfg.seed,
                                      texture_resolution=res, max_joints=cfg.max_joints)

    # ---- public API
    def produce(self, source: Any, *, name: Optional[str] = None, **overrides: Any) -> StudioResult:
        cfg = self.cfg.with_overrides(**overrides) if overrides else self.cfg
        raw = name or (Path(str(source)).stem if isinstance(source, (str, os.PathLike)) else "asset")
        nm = _safe_name(raw)
        seed = (int(hashlib.sha256(nm.encode()).hexdigest()[:8], 16) ^ cfg.seed) & 0x7FFFFFFF
        job = _Job(name=nm, source=source, cfg=cfg, seed=seed, out=Path(cfg.out_dir) / nm)
        job.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        t0, records, error = time.perf_counter(), [], None
        self.hot_reload()
        try:
            for stage, method in self._STAGES:
                if job.abort:
                    break
                flag = _STAGE_FLAGS.get(stage)
                if flag is not None and not getattr(cfg, flag):
                    records.append(StageRecord(stage, "skipped", 0.0, {"reason": f"{flag}=False"}))
                    continue
                print(f"[STAGE START] {stage}", flush=True)
                rec = self._run_stage(job, stage, getattr(self, method))
                print(f"[STAGE DONE] {stage} -> {rec.status} ({rec.elapsed_s:.2f}s)", flush=True)
                records.append(rec)

        finally:
            self._cleanup(job)
        failed_critical = [r for r in records if r.status == "failed" and r.name in cfg.critical + ("verify", "export")]
        if job.rejected:
            status = "rejected"
        elif failed_critical or job.abort or job.files.get("_done") != "export":
            status = "failed"
        else:
            status = "ok"
        if failed_critical:
            error = failed_critical[0].detail.get("error")
        files = {k: v for k, v in job.files.items() if not k.startswith("_")}
        verified = bool(job.report is not None and getattr(job.report, "passed", False))
        summary = job.report.summary() if job.report is not None and hasattr(job.report, "summary") else ""
        return StudioResult(nm, status, records, files, verified, job.attestation_ok, job.r2_keys, self.reloader.etag,
                            any(isinstance(m, GuardedModule) and m.compiled is not None for m in self._modules.values()),
                            _precision_name(self.device), time.perf_counter() - t0, summary, error)

    def produce_many(self, sources: Sequence[Any], **overrides: Any) -> List[StudioResult]:
        return [self.produce(s, **overrides) for s in sources]

    def close(self) -> None:
        for mod in self._modules.values():
            rel = getattr(_eager(mod), "release", None)
            if callable(rel):
                with contextlib.suppress(Exception):
                    rel()
        self._modules.clear()
        _release_device(self.device)

    def __enter__(self) -> "StudioAutomator":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---- stage machinery
    def _run_stage(self, job: _Job, name: str, fn: Any) -> StageRecord:
        t0 = time.perf_counter()
        try:
            detail = dict(fn(job) or {})
            status = str(detail.pop("_status", "ok"))
        except Exception as exc:  # noqa: BLE001 - stage isolation; critical stages abort the job
            log.warning("stage %s failed: %r", name, exc)
            log.debug("stage %s traceback", name, exc_info=True)
            status, detail = "failed", {"error": f"{type(exc).__name__}: {exc}"}
            if name in job.cfg.critical or name in ("verify", "export"):
                job.abort = True
        return StageRecord(name, status, time.perf_counter() - t0, detail)

    def _cleanup(self, job: _Job) -> None:
        for obj in (job.arena, job.plan.get("planner")):
            rel = getattr(obj, "release", None)
            if callable(rel):
                with contextlib.suppress(Exception):
                    rel()
        job.plan.clear()
        with contextlib.suppress(Exception):
            from noosura.ai_models.runtime_shields import release_vram
            release_vram(self.device)
        _release_device(self.device)

    @staticmethod
    def _unit(job: _Job) -> np.ndarray:
        return ((job.v - job.center) / job.scale).astype(np.float32)

    # ---- stage 1: ingest + sanitize + repair + UV + frame-field guide
    def _s_ingest(self, job: _Job) -> Dict[str, Any]:
        cfg, src, detail, uvs = job.cfg, job.source, {}, None
        if isinstance(src, (tuple, list)) and len(src) == 2:
            v, f = np.asarray(src[0], np.float64), np.asarray(src[1], np.int64)
            detail["domain"] = "arrays"
        else:
            asset = src if hasattr(src, "vertices") and hasattr(src, "faces") else self._ingestor(cfg).ingest(src)
            v, f, uvs = _np(asset.vertices, np.float64), _np(asset.faces, np.int64), getattr(asset, "uvs", None)
            detail.update(domain=str(getattr(asset, "kind", "mesh")), ingest_ok=bool(getattr(getattr(asset, "certificate", None), "ok", True)))
        v, f = self.firewall.sanitize_mesh(v, f)
        v, f = _np(v, np.float64), _tris(_np(f, np.int64))
        uvs = None if uvs is None or len(uvs) != len(v) else _np(uvs, np.float32)
        try:
            from noosura.ai_models.runtime_shields import ZeroCopyTensorArena
            job.arena = ZeroCopyTensorArena((v.nbytes + f.nbytes) * 2 + (1 << 20), device=self.device, pin_memory=False)
            job.arena.put("vertices", v, upload=False)
            job.arena.put("faces", f, upload=False)
            v, f = job.arena.numpy("vertices"), job.arena.numpy("faces")
            detail["arena"] = True
        except Exception as exc:  # noqa: BLE001 - arena is a pure optimisation
            detail["arena"] = f"unavailable: {type(exc).__name__}"
        diag = float(np.linalg.norm(np.ptp(v, axis=0))) or 1.0
        try:
            nv, nf = _first(lambda *a, **k: _unpack_mesh(self.acc.repair_and_weld(*a, **k)),
                            [((v, f), {}), ((v, f, 1e-8 * diag), {})])
            detail["repair"] = {"vertices": [len(v), len(nv)], "faces": [len(f), len(nf)]}
            uvs = uvs if len(nv) == len(v) else None
            v, f = nv, nf
        except StudioError as exc:
            detail["repair"] = f"skipped: {exc}"
        if uvs is None:
            from noosura.geometry.universal_ingestor import unwrap_uv_atlas
            vmap, f, uvs, backend = unwrap_uv_atlas(v, f, max_faces=cfg.uv_max_faces, force_fallback=cfg.force_fallback)
            v, uvs, f = v[_np(vmap, np.int64)], _np(uvs, np.float32), _np(f, np.int64)
            detail["uv_backend"] = str(backend)
        job.v, job.f, job.uvs = np.array(v, np.float64), np.array(f, np.int64), np.asarray(uvs, np.float32)
        lo, hi = job.v.min(0), job.v.max(0)
        job.center, job.scale = (lo + hi) / 2, max(float((hi - lo).max()) / 2, 1e-9)
        axis = 2 if cfg.up_axis.upper() == "Z" else 1
        job.unit_m = cfg.character_height_m / max(float(hi[axis] - lo[axis]), 1e-9)
        with contextlib.suppress(StudioError):
            job.guide = _first(self.acc.frame_field_quad_guide, [((job.v, job.f), {}),
                                                                 ((torch.as_tensor(job.v, dtype=torch.float32), torch.as_tensor(job.f)), {})])
        detail.update(vertices=len(job.v), faces=len(job.f), unit_scale_m=job.unit_m, frame_field_guide=job.guide is not None)
        return detail

    # ---- stage 2: spectral PBR + seam bleed
    def _s_pbr(self, job: _Job) -> Dict[str, Any]:
        from noosura.architecture.spectral_pbr_4k_synthesizer import SpectralPBR4KSynthesizer, SpectralPBRConfig
        cfg, res = job.cfg, self._texture_res(job.cfg)
        pcfg = _make_cfg(SpectralPBRConfig, self.tiny or res <= 512, resolution=res, seed=job.seed,
                         force_fallback=cfg.force_fallback, bleed_pixels=cfg.bleed_pixels)
        job.tex_res = int(getattr(pcfg, "resolution", res))
        synth = SpectralPBR4KSynthesizer(pcfg)
        mask = uv_coverage_mask(job.uvs, job.f, job.tex_res)
        try:
            out = synth.synthesize(job.seed, uv_mask=mask)
        except Exception as exc:  # noqa: BLE001 - synthesizer may cap resolution below the mask
            log.info("synthesize with uv_mask failed (%r); retrying unmasked", exc)
            out = synth.synthesize(job.seed)
        maps = {k: _np(v) for k, v in out.maps.items()}
        bled = 0
        for key in ("Albedo", "Normal", "Roughness", "Metallic", "AO"):
            img = maps.get(key)
            if img is None or cfg.bleed_pixels <= 0:
                continue
            m = _resize_mask(mask, img.shape[:2])
            try:
                res_img = _first(self.acc.uv_seam_bleed, [((img, m, cfg.bleed_pixels), {}), ((img, m), {})])
                res_img = _np(res_img)
                if res_img.shape == img.shape:
                    maps[key], bled = res_img.astype(img.dtype, copy=False), bled + 1
            except StudioError:
                break
        cert = synth.verify(out)
        job.pbr, job.textures = out, maps
        job.tex_res = int(maps["Albedo"].shape[0]) if "Albedo" in maps else job.tex_res
        synth.release()
        return {"resolution": job.tex_res, "maps": sorted(maps), "seam_bleed_maps": bled,
                "uv_coverage": float(mask.mean()), "certificate_ok": bool(getattr(cert, "ok", False))}

    # ---- stage 3: sheaf diffusion + MERA global code
    def _s_topology(self, job: _Job) -> Dict[str, Any]:
        from noosura.architecture.topological_sheaf_hamiltonian import (
            MERATensorNetwork, SheafLaplacianLayer, describe_topology, mesh_edges)
        from noosura.geometry.universal_ingestor import vertex_normals
        cfg, dev = job.cfg, self.device
        feat = np.concatenate([self._unit(job), vertex_normals(job.v, job.f).astype(np.float32)], 1)
        f_t = torch.as_tensor(job.f, dtype=torch.long)
        job.topo = _np(describe_topology(f_t, len(job.v), 0, 0).as_tensor(), np.float32).reshape(-1)
        edges = mesh_edges(f_t).to(dev)
        src, dst = edges[0], edges[1]
        w = torch.ones(src.numel(), device=dev)
        layer = self._get("sheaf", lambda: SheafLaplacianLayer(6, 3, 4, learn_maps=False, force_fallback=cfg.force_fallback), compile_it=True)
        x = _tt(feat, dev)[None]
        detail: Dict[str, Any] = {"edges": int(src.numel())}
        with torch.no_grad(), _amp(dev):
            y = layer(x, src, dst, w).float()
        job.feat = _np(y)[0].astype(np.float32)
        try:
            with torch.no_grad():
                tr = _eager(layer).certify(x, src, dst, w)
            detail.update(descent_monotone=bool(tr.monotone), max_energy_increase=float(tr.max_increase))
        except Exception as exc:  # noqa: BLE001
            detail["descent"] = f"uncertified: {type(exc).__name__}"
        try:
            mera = self._get("mera", lambda: MERATensorNetwork(6))
            with torch.no_grad(), _amp(dev):
                _, glob = mera(y)
            job.extras["mera_global"] = _np(glob)[0].tolist()
            detail["mera_isometry_error"] = float(_eager(mera).isometry_error())
        except Exception as exc:  # noqa: BLE001
            detail["mera"] = f"skipped: {type(exc).__name__}"
        return detail

    # ---- stage 4a: Riemannian TQFT backbone + quad retopology
    def _s_geometry(self, job: _Job) -> Dict[str, Any]:
        from noosura.architecture.riemannian_tqft_backbone import BackboneConfig, build_backbone, quad_retopology
        from noosura.geometry.universal_ingestor import vertex_normals
        cfg, dev = job.cfg, self.device
        bcfg = _make_cfg(BackboneConfig, self.tiny)
        in_ch, topo_dim = int(getattr(bcfg, "in_channels", 6)), int(getattr(bcfg, "topo_dim", 8))
        bb = self._get("backbone", lambda: build_backbone(bcfg), compile_it=True)
        base = job.feat if job.feat is not None else np.concatenate([self._unit(job), vertex_normals(job.v, job.f).astype(np.float32)], 1)
        topo = job.topo if job.topo is not None else np.zeros(topo_dim, np.float32)
        f_t = torch.as_tensor(job.f, dtype=torch.long, device=dev)
        with torch.no_grad(), _amp(dev):
            out = bb(_tt(_fit_channels(base, in_ch), dev)[None], _tt(self._unit(job), dev)[None], f_t,
                     topology=_tt(_fit_channels(topo, topo_dim), dev)[None])
        newp = _np(out.positions)[0].astype(np.float64)
        trained = self.loaded.get("backbone", 0) > 0
        applied = bool((cfg.apply_neural_displacement or trained) and np.isfinite(newp).all())
        if applied:
            job.v = newp * job.scale + job.center
        detail: Dict[str, Any] = {"displacement_applied": applied, "trained_weights": trained,
                                  "step_fraction": float(_np(out.step_fraction).mean()),
                                  "max_displacement_unit": float(np.abs(_np(out.displacement)).max())}
        if cfg.enable_quads and len(job.f) <= cfg.quad_max_faces:
            try:
                quad = quad_retopology(torch.as_tensor(job.v, dtype=torch.float32), torch.as_tensor(job.f),
                                       guide=job.guide, device=str(dev))
                job.extras["quads"] = {"num_quads": int(quad.quads.shape[0]), "ok": bool(quad.certificate.ok)}
                detail["quads"] = job.extras["quads"]
            except Exception as exc:  # noqa: BLE001 - quads are an auxiliary deliverable
                detail["quads"] = f"skipped: {type(exc).__name__}: {exc}"
        return detail

    # ---- stage 4b: skeleton net + analytic musculoskeletal skinning
    def _s_rig(self, job: _Job) -> Dict[str, Any]:
        from noosura.architecture.rigging_skinning_nets import RiggingNetConfig, RiggingSuite
        cfg, dev, s, c = job.cfg, self.device, job.scale, job.center
        rcfg = _make_cfg(RiggingNetConfig, self.tiny, max_joints=cfg.max_joints)
        suite = self._get("rigging", lambda: RiggingSuite(rcfg, parents=None, accelerator=self.acc), compile_it=True)
        v_t = _tt(job.v, dev)
        f_t = torch.as_tensor(job.f, dtype=torch.long, device=dev)
        with torch.no_grad(), _amp(dev):
            out = suite(_tt(self._unit(job), dev)[None], f_t)
        sk = out.skeleton
        heads = _np(sk.bone_heads)[0].astype(np.float64) * s + c
        tails = _np(sk.bone_tails)[0].astype(np.float64) * s + c
        joints = _np(sk.joint_pos)[0].astype(np.float64) * s + c
        radius = np.maximum(_np(sk.joint_radius)[0].astype(np.float64) * s, 1e-6)
        n = len(heads)
        parents = _np(sk.parents, np.int64).reshape(-1)[:n]
        parents = np.where(parents == np.arange(n), -1, parents)
        if n > cfg.max_joints or not (parents < np.arange(n)).all():
            raise StudioError(f"skeleton violates contract (J={n}, topological parent order required)")
        quats = _np(sk.joint_quat)[0].astype(np.float32)
        quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
        mus = derive_muscles(heads, tails, radius, parents, job.unit_m)
        detail: Dict[str, Any] = {"joints": n, "muscles": len(mus["bone"]), "joint_conf_mean": float(_np(sk.joint_conf).mean()),
                                  "trained_weights": self.loaded.get("rigging", 0) > 0}
        try:
            res = self.acc.skinning(v_t, f_t, _tt(heads, dev), _tt(tails, dev), bone_radius=_tt(radius, dev),
                                    muscle_origins=_tt(mus["origins"], dev), muscle_insertions=_tt(mus["insertions"], dev),
                                    muscle_params=_tt(mus["params"], dev), muscle_bone=_tt(mus["bone"], dev, torch.long))
            idx, wgt = _np(res.bone_indices, np.int64), _np(res.bone_weights, np.float32)
            cert = self.acc.verify_skinning(res, n, 1e-4)
            detail.update(skinning="analytic", skinning_backend=str(getattr(res, "backend", "")),
                          skinning_ok=bool(getattr(cert, "ok", True)))
        except Exception as exc:  # noqa: BLE001 - fall back to the network's own skinning head
            idx, wgt = _np(out.skinning.bone_indices, np.int64)[0], _np(out.skinning.bone_weights, np.float32)[0]
            detail.update(skinning="neural", skinning_fallback=f"{type(exc).__name__}: {exc}")
        wgt = np.maximum(wgt, 0.0)
        wgt /= np.maximum(wgt.sum(1, keepdims=True), 1e-12)
        if idx.shape != (len(job.v), 4) or idx.min() < 0 or idx.max() >= n:
            raise StudioError("skinning indices out of range")
        job.rig = dict(heads=heads, tails=tails, joint_pos=joints, radius=radius, parents=parents, quats=quats,
                       indices=idx, weights=wgt, names=["root"] + [f"joint_{i:02d}" for i in range(1, n)],
                       mask=np.ones(n, bool))
        job.muscles = mus
        return detail

    # ---- stage 5: continuum multiphysics
    def _s_continuum(self, job: _Job) -> Dict[str, Any]:
        from noosura.physics_pde.continuum_multiphysics import ContinuumConfig, ContinuumMultiphysicsEngine
        dev, mus, n = self.device, job.muscles, len(job.rig["heads"])
        ccfg = _make_cfg(ContinuumConfig, self.tiny, force_fallback=job.cfg.force_fallback)
        eng = ContinuumMultiphysicsEngine(_tt(job.v, dev), torch.as_tensor(job.f, dtype=torch.long, device=dev),
                                          muscle_origins=_tt(mus["origins"], dev), muscle_insertions=_tt(mus["insertions"], dev),
                                          muscle_params=_tt(mus["params"], dev), muscle_bone=_tt(mus["bone"], dev, torch.long),
                                          num_bones=n, config=ccfg)
        try:
            m = len(mus["bone"])
            reports = eng.run(job.cfg.continuum_frames, torch.full((m,), 0.3, device=dev) if m else None)
            last = reports[-1] if isinstance(reports, (list, tuple)) and reports else reports
            detail = {k: (float(v) if np.isscalar(v) else v) for k, v in (last.to_dict() if hasattr(last, "to_dict") else {}).items()
                      if k in ("kinetic_energy", "max_temperature", "mean_damage", "broken_fraction", "substeps", "backend")}
            detail["certificate"] = {k: float(v) for k, v in eng.certify().items()}
            job.extras["bone_load"] = _np(eng.bone_load).tolist()
            return detail
        finally:
            eng.release()

    def _anim_from_traj(self, job: _Job, traj: Any, source: str) -> Dict[str, Any]:
        pl = job.plan
        pos, vel = _np(traj.positions, np.float64), _np(traj.velocities, np.float64)
        if pos.ndim == 4:
            pos, vel = pos[0], vel[0]
        mass = pl["mass"]
        if pos.shape[1] != len(mass):
            raise StudioError(f"trajectory has {pos.shape[1]} nodes, rig has {len(mass)}")
        contact = _np(traj.contact)
        contact = (contact[0] if contact.ndim == 3 else contact) > 0.5
        world = _from_up_y(pos / pl["k"] + pl["origin"], job.cfg.up_axis)
        ke = 0.5 * (mass[None] * (vel ** 2).sum(-1)).sum(1)
        pe = (mass[None] * _G * pos[..., 1]).sum(1)
        job.anim = dict(positions=world.astype(np.float32), contact=contact, feet=np.asarray(pl["feet"], np.int64),
                        fps=float(traj.fps), energy=(ke + pe).astype(np.float32),
                        momentum=(mass[None, :, None] * vel).sum(1).astype(np.float32), masses=mass.astype(np.float32),
                        source=source)
        cert = traj.certificate
        return {"frames": int(len(world)), "source": source, "certificate_ok": bool(cert.ok),
                "foot_slide_cm_s": float(cert.foot_slide_cm_s)}

    # ---- stage 6: active-inference Lagrangian planner + symbolic law discovery
    def _s_planning(self, job: _Job) -> Dict[str, Any]:
        from noosura.architecture.active_inference_lagrangian import (
            ActiveInferenceConfig, ActiveInferenceLagrangianPlanner, build_rig, default_interventions)
        from noosura.architecture.symbolic_egraph_discovery import SymbolicConfig, SymbolicLawDiscoveryEngine
        cfg, dev, R = job.cfg, self.device, job.rig
        n = len(R["heads"])
        P = _to_up_y(R["joint_pos"], cfg.up_axis)
        k = job.unit_m
        origin = np.array([0.0, P[:, 1].min(), 0.0])
        pos = (P - origin) * k
        mass = np.zeros(n)
        np.add.at(mass, R["indices"].reshape(-1), R["weights"].reshape(-1).astype(np.float64))
        mass += 0.02 * max(float(mass.mean()), 1e-9)
        mass *= cfg.total_mass_kg / mass.sum()
        feet = _pick_feet(pos)
        bone_len = np.linalg.norm(_to_up_y(R["tails"] - R["heads"], cfg.up_axis), axis=1) * k
        cutoff = 1.5 * float(np.median(bone_len[bone_len > 0])) if (bone_len > 0).any() else 0.5
        acfg = _make_cfg(ActiveInferenceConfig, self.tiny, seed=job.seed, device=str(dev))
        rig = build_rig(_tt(pos, dev), _tt(mass, dev), torch.as_tensor(feet, dtype=torch.long, device=dev), cutoff=cutoff)
        planner = ActiveInferenceLagrangianPlanner(acfg, rig)
        job.plan = dict(planner=planner, rig=rig, k=k, origin=origin, mass=mass, feet=feet)
        state = planner.initial_state(1)
        job.plan["state"] = state
        traj = planner.run(planner.default_goal(state), default_interventions(), state)
        detail = self._anim_from_traj(job, traj, "active_inference")
        job.extras["physics"] = (float(getattr(acfg, "stiffness", 0.0)), float(getattr(acfg, "damping", 0.0)))
        com = _np(traj.com, np.float64)
        stride = max(1, len(com) // 512)
        sym = SymbolicLawDiscoveryEngine(_make_cfg(SymbolicConfig, True, seed=job.seed, force_fallback=cfg.force_fallback))
        try:
            rep = sym.discover(com[::stride], stride / float(traj.fps), ["x", "y", "z"])
            detail["law"] = {"accepted": bool(rep.accepted), "message": str(rep.message),
                             "digest": str(rep.ir.digest) if getattr(rep, "ir", None) is not None else None}
            job.extras["law_digest"] = detail["law"]["digest"]
        except Exception as exc:  # noqa: BLE001 - law discovery is advisory metadata
            detail["law"] = f"skipped: {type(exc).__name__}: {exc}"
        finally:
            sym.release()
        return detail

    # ---- stage 7: embodied motion control on the asset rig
    def _s_motion(self, job: _Job) -> Dict[str, Any]:
        from noosura.architecture.motion_embodied_4d import EmbodiedMotorController, MotionConfig
        pl = job.plan
        if not pl:
            return {"_status": "skipped", "reason": "no planner state"}
        ctl = EmbodiedMotorController(_make_cfg(MotionConfig, self.tiny), planner=pl["planner"], rig=pl["rig"])
        try:
            if job.cfg.policy_iterations > 0:
                ctl.train_policy(job.cfg.policy_iterations)
            res = ctl.control(pl["state"], clip=job.cfg.clip)
            if not bool(res.certificate_ok):
                return {"_status": "skipped", "reason": "control certificate failed; keeping planner trajectory",
                        "note": str(res.note), "fallback": bool(res.fallback)}
            detail = self._anim_from_traj(job, res.trajectory, "motion_embodied_4d")
            detail.update(clip=job.cfg.clip, fallback=bool(res.fallback), note=str(res.note))
            return detail
        finally:
            ctl.release()

    # ---- stage 8 (optional): axiomatic evolutionary proof-carrying head adaptation
    def _s_evo(self, job: _Job) -> Dict[str, Any]:
        from noosura.evo_proof_engine import axiomatic_evo_proof as evo
        if not job.anim:
            return {"_status": "skipped", "reason": "no animation"}
        dev, R = self.device, job.rig
        n = len(R["heads"])
        ecfg = _make_cfg(evo.EvoProofConfig, True, seed=job.seed, joints=n, budget_s=job.cfg.evo_budget_s,
                         force_fallback=job.cfg.force_fallback)
        fdim, modes = int(ecfg.context_dim), int(ecfg.modes)
        anim = job.anim["positions"].astype(np.float64)
        step = max(1, len(anim) // 256)
        sel = anim[::step]
        com = (job.anim["masses"][None, :, None] * sel).sum(1) / job.anim["masses"].sum()
        t = np.linspace(0.0, 1.0, len(sel))[:, None]
        harm = np.sin(np.pi * np.arange(1, fdim + 1)[None] * t)
        ctx = np.concatenate([com, job.anim["contact"][::step].astype(np.float64), harm], 1)[:, :fdim]
        tgt = (sel - R["joint_pos"][None]).reshape(len(sel), -1)
        ridge = np.linalg.solve(ctx.T @ ctx + 1e-3 * np.eye(fdim), ctx.T @ tgt)
        dense = np.zeros((len(job.v), n), np.float32)
        np.add.at(dense, (np.repeat(np.arange(len(job.v)), 4), R["indices"].reshape(-1)), R["weights"].reshape(-1))
        obs = _fit_channels(com, modes)
        dt = step / float(job.anim["fps"])
        engine = evo.AxiomaticEvoProofEngine(
            ecfg, base_head=_tt(ridge.T, dev), known_contexts=_tt(ctx, dev), rest_joints=_tt(R["joint_pos"], dev),
            parents=_tt(R["parents"], dev, torch.long), vertices=_tt(job.v, dev),
            faces=torch.as_tensor(job.f, dtype=torch.long, device=dev), skin_weights=_tt(dense, dev))
        try:
            try:
                task = evo.AdaptationTask(contexts=_tt(ctx, dev), targets=_tt(tgt, dev), obs=_tt(obs, dev),
                                          x0=_tt(obs[0], dev), v0=_tt((obs[1] - obs[0]) / dt if len(obs) > 1 else np.zeros(modes), dev))
            except Exception:  # noqa: BLE001 - engine synthesises its own task when ours is rejected
                task = None
            res = engine.adapt(task, budget_s=job.cfg.evo_budget_s)
            job.extras["evo_digest"] = str(res.digest)
            return {"accepted": bool(res.accepted), "fallback": bool(res.fallback), "reason": str(res.reason),
                    "proof_ok": bool(res.certificate.ok), "within_budget": bool(res.within_budget),
                    "generations": int(res.generations), "digest": str(res.digest), "real_task": task is not None}
        finally:
            engine.release()

    # ---- stage 9: verifier + zero-knowledge attestation gate
    def _bundle(self, job: _Job) -> Any:
        from noosura.verifiers.asset_verifier import AssetBundle
        R, A, cfg = job.rig, job.anim, job.cfg
        kw: Dict[str, Any] = dict(
            name=job.name, archetype=cfg.archetype, vertices=job.v, faces=job.f, uvs=job.uvs, textures=job.textures,
            joint_names=R["names"], joint_parents=R["parents"], joint_mask=R["mask"], joint_rotations=R["quats"],
            bone_heads=R["heads"].astype(np.float32), bone_tails=R["tails"].astype(np.float32),
            skin_indices=R["indices"], skin_weights=R["weights"],
            muscle_origins=job.muscles["origins"], muscle_insertions=job.muscles["insertions"],
            muscle_params=job.muscles["params"], muscle_bone=job.muscles["bone"],
            up_axis=cfg.up_axis, unit_scale_m=job.unit_m,
            metadata={"seed": job.seed, "suite_etag": self.reloader.etag, **{k: v for k, v in job.extras.items() if k != "physics"}})
        if A:
            fps = A["fps"]
            kw.update(fps=fps, timestamps=np.arange(len(A["positions"]), dtype=np.float64) / fps,
                      animation_positions=A["positions"], foot_joints=A["feet"], contact_mask=A["contact"],
                      joint_masses=A["masses"], energy_trace=A["energy"], momentum_trace=A["momentum"])
        return AssetBundle(**kw)

    def _s_verify(self, job: _Job) -> Dict[str, Any]:
        job.bundle = self._bundle(job)
        report = self._attestor(job.tex_res, job.cfg).verify_bundle(job.bundle)
        job.report = report
        passed = bool(report.passed)
        failures = [str(getattr(c, "name", c)) for c in (report.failures() if hasattr(report, "failures") else [])]
        detail: Dict[str, Any] = {"passed": passed, "errors": _count(report.errors), "warnings": _count(report.warnings),
                                  "failing_checks": failures[:16]}
        if not passed and job.cfg.require_verified:
            job.abort = job.rejected = True
            detail["_status"] = "rejected"
        return detail

    # ---- stage 10: simultaneous USD + GLB export and ZK attestation
    def _s_export(self, job: _Job) -> Dict[str, Any]:
        from noosura.ai_models.runtime_shields import verify_attestation, write_sidecar
        from noosura.geometry.glb_packager import export_glb, glb_package_from
        from noosura.geometry.usd_packager import export_usd, package_from_bundle
        usd_pkg = package_from_bundle(job.bundle, spectral=job.pbr)
        glb_pkg = glb_package_from(usd_pkg)
        with ThreadPoolExecutor(max_workers=2) as pool:
            fu = pool.submit(export_usd, usd_pkg, str(job.out / f"{job.name}.usdc"))
            fg = pool.submit(export_glb, glb_pkg, str(job.out / f"{job.name}.glb"))
            ures, gres = fu.result(), fg.result()
        if not (ures.ok and gres.ok):
            raise StudioError(f"export failed: usd_ok={ures.ok} glb_ok={gres.ok}")
        job.files.update(usd=str(ures.path), glb=str(gres.path))
        paths = [job.files["usd"], job.files["glb"]]
        named = {Path(p).name: p for p in paths}
        phys = job.extras.get("physics")
        base = {"report": job.report, **({"physics": phys} if phys else {})}
        att_obj = self._attestor(job.tex_res, job.cfg)
        att = _first(att_obj.attest, [((job.bundle,), {**base, "files": paths}), ((job.bundle,), {**base, "files": named})])
        side = write_sidecar(att, job.files["glb"])
        job.files["attestation"] = str(side)
        ok, reasons = _first(verify_attestation, [((att,), {"files": paths}), ((att,), {"files": named}), ((str(side),), {"files": paths})])
        job.attestation_ok = bool(ok)
        job.files["_done"] = "export"
        detail = {"usd_backend": str(ures.backend), "glb_backend": str(gres.backend), "glb_bytes": int(gres.size_bytes),
                  "attestation_ok": bool(ok), "attestation_reasons": list(reasons)[:8]}
        if not ok:
            raise StudioError(f"attestation self-check failed: {reasons}")
        return detail

    # ---- stage 11: Cloudflare R2 upload
    def _s_upload(self, job: _Job) -> Dict[str, Any]:
        if not self.gateway.enabled:
            return {"_status": "skipped", "reason": "R2 credentials / boto3 not configured"}
        prefix = f"{job.cfg.r2_prefix.strip('/')}/{job.name}"
        for key, path in job.files.items():
            if key.startswith("_"):
                continue
            job.r2_keys.append(self.gateway.upload(Path(path), f"{prefix}/{Path(path).name}"))
        return {"bucket": self.gateway.bucket, "keys": list(job.r2_keys), "suite_etag": self.reloader.etag}


# --------------------------------------------------------------------------- module-level API
def produce_asset(source: Any, **overrides: Any) -> StudioResult:
    """One-shot convenience: build an automator, produce a single asset, release everything."""
    names = {f.name for f in dataclasses.fields(StudioConfig)}
    cfg = StudioConfig(**{k: v for k, v in overrides.items() if k in names})
    with StudioAutomator(cfg) as studio:
        return studio.produce(source, name=overrides.get("name"))


def studio_backends() -> Dict[str, Any]:
    has = lambda m: importlib.util.find_spec(m) is not None  # noqa: E731
    cuda = torch.cuda.is_available()
    return {"cuda": cuda,
            "compile_supported": compile_supported(torch.device("cuda", torch.cuda.current_device())) if cuda else False,
            "boto3": has("boto3"),
            "r2_configured": bool((os.environ.get("R2_ENDPOINT_URL") or os.environ.get("R2_ACCOUNT_ID"))
                                  and os.environ.get("R2_ACCESS_KEY_ID") and os.environ.get("R2_SECRET_ACCESS_KEY")),
            "pxr": has("pxr"), "pygltflib": has("pygltflib")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="studio_automator", description="NOOSURA master production pipeline")
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--out", default="studio_out")
    ap.add_argument("--cache", default="studio_cache")
    ap.add_argument("--name", default=None)
    ap.add_argument("--clip", default="Walk")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--archetype", default="humanoid")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--evo", action="store_true")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args(argv)
    cfg = StudioConfig(out_dir=args.out, cache_dir=args.cache, clip=args.clip, seed=args.seed, archetype=args.archetype,
                       tiny=True if args.tiny else None, enable_evo=args.evo, upload=not args.no_upload,
                       use_compile=not args.no_compile)
    code = 0
    with StudioAutomator(cfg) as studio:
        for i, src in enumerate(args.sources):
            res = studio.produce(src, name=args.name if len(args.sources) == 1 else None)
            print(json.dumps({"source": src, "status": res.status, "files": res.files, "verified": res.verified,
                              "attestation_ok": res.attestation_ok, "r2_keys": res.r2_keys, "elapsed_s": round(res.elapsed_s, 3),
                              "error": res.error}, default=str))
            code |= 0 if res.ok else 1
    return code


__all__ = ["StudioConfig", "StudioAutomator", "StudioResult", "StageRecord", "StudioError", "R2Gateway",
           "SuiteHotReloader", "GuardedModule", "produce_asset", "studio_backends", "derive_muscles",
           "uv_coverage_mask", "compile_supported", "main", "STAGE_ORDER", "SUITE_KEY"]

if __name__ == "__main__":
    sys.exit(main())
