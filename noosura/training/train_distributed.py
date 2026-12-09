"""Curriculum-aware distributed trainer (CPU / single-GPU AMP / multi-GPU FSDP FULL_SHARD) with R2 spot-instance auto-resume."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import shutil
import signal
import socket
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from noosura.data_factory.graphics_generator import GENOME_DIM, TIER_SPECS, build_procedural_bundle
from noosura.training.geometric_pillars import (
    CosineCurriculum,
    GeometricPillars,
    GeometricPillarsConfig,
    kinematic_program,
)
from noosura.verifiers.asset_verifier import AssetVerifier, VerifierConfig

try:
    from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy, StateDictType
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

    _FSDP_OK = dist.is_available()
except (ImportError, AttributeError):
    _FSDP_OK = False

LOG = logging.getLogger("noosura.train")
NUM_TIERS = 5
PARTICLES = GENOME_DIM // 3
CKPT_LATEST = "checkpoint_latest.pt"


@dataclass
class TrainConfig:
    out_dir: str = "runs/noosura_gameready"
    seed: int = 1337
    total_steps: int = 20000
    batch_size: int = 64
    min_batch: int = 4
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 500
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    hidden: int = 256
    depth: int = 4
    horizon: int = 8
    substeps: int = 2
    dt: float = 0.05
    spacing: float = 1.0
    noise_base: float = 0.02
    noise_per_tier: float = 0.03
    eval_noise_mult: float = 1.5
    reg_scale: float = 1.0
    fps: int = 360
    log_every: int = 25
    eval_every: int = 500
    save_every: int = 250
    save_every_s: float = 300.0
    time_budget_s: float = 11.5 * 3600.0
    time_margin_s: float = 600.0
    eval_samples: int = 8
    eval_tex_cap: int = 256
    eval_grid_cap: int = 24
    promote_threshold: float = 0.5
    vram_guard_gb: float = 8.0
    guard_every: int = 50
    dist_timeout_min: int = 60
    use_fsdp: str = "auto"
    force_cpu: bool = False
    tiny: Optional[bool] = None
    resume: bool = True
    certify_final: bool = True
    r2_enabled: bool = True
    r2_required: bool = False
    r2_bucket: str = "noosura-dataset"
    r2_key: str = "production/noosura_gameready_suite.pt"
    r2_endpoint: str = ""

    @classmethod
    def tiny_local(cls, **overrides: Any) -> "TrainConfig":
        base = cls(
            out_dir="runs/noosura_tiny", total_steps=60, batch_size=8, min_batch=2, hidden=64, depth=2,
            warmup_steps=5, log_every=5, eval_every=30, save_every=30, save_every_s=60.0,
            eval_samples=2, eval_tex_cap=32, eval_grid_cap=12, tiny=True, time_margin_s=30.0,
        )
        return base.with_overrides(**overrides)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def with_overrides(self, **kw: Any) -> "TrainConfig":
        unknown = set(kw) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise TypeError(f"unknown TrainConfig fields: {sorted(unknown)}")
        return dataclasses.replace(self, **kw)

    def sigma(self, tier: int) -> float:
        return self.noise_base + self.noise_per_tier * (tier - 1)


@dataclass
class TrainSummary:
    step: int = 0
    total_steps: int = 0
    completed: bool = False
    stop_reason: str = ""
    resumed_from: int = 0
    tier_pass_rates: Dict[int, float] = field(default_factory=dict)
    parameter_count: int = 0
    effective_rank: float = 0.0
    mdl_compression_ratio: float = 0.0
    verified: bool = False
    skipped_steps: int = 0
    elapsed_s: float = 0.0
    precision: str = "float32"
    mode: str = "cpu"
    checkpoint: str = ""
    r2_synced: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class Batch(NamedTuple):
    genomes: torch.Tensor
    noisy: torch.Tensor
    tiers: torch.Tensor


@dataclass
class DistContext:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    precision: str = "float32"
    amp_dtype: Optional[torch.dtype] = None
    use_scaler: bool = False
    distributed: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def all_reduce(self, t: torch.Tensor, op: str = "sum") -> torch.Tensor:
        if self.distributed:
            kind = {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX, "min": dist.ReduceOp.MIN}[op]
            dist.all_reduce(t, op=kind)
        return t

    def barrier(self) -> None:
        if self.distributed:
            dist.barrier(device_ids=[self.local_rank]) if self.device.type == "cuda" else dist.barrier()

    def shutdown(self) -> None:
        if self.distributed and dist.is_initialized():
            dist.destroy_process_group()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def resolve_precision(device: torch.device) -> Tuple[str, Optional[torch.dtype], bool]:
    """bf16 on Ampere+, fp16+GradScaler on Turing/Volta, fp32 elsewhere."""
    if device.type != "cuda":
        return "float32", None, False
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) >= (8, 0) and torch.cuda.is_bf16_supported():
        return "bfloat16", torch.bfloat16, False
    if major >= 7:
        return "float16", torch.float16, True
    return "float32", None, False


def hardware_hints() -> Dict[str, Any]:
    try:
        from noosura.hardware_manager import get_hardware_profile

        prof = get_hardware_profile()
        return {k: getattr(prof, k, None) for k in ("mode", "precision", "device_type", "sharding_strategy")}
    except Exception as exc:  # optional profiler: never block training
        LOG.debug("hardware profile unavailable: %s", exc)
        return {}


def setup_context(cfg: TrainConfig) -> DistContext:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available() and not cfg.force_cpu:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available() and not cfg.force_cpu:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    distributed = world > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo", rank=rank, world_size=world,
            timeout=timedelta(minutes=cfg.dist_timeout_min),
        )
    precision, amp_dtype, scaler = resolve_precision(device)
    return DistContext(rank, world, local, device, precision, amp_dtype, scaler, distributed)


def _to_cpu(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _to_np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _scalar(v: Any, device: torch.device) -> torch.Tensor:
    t = v.detach().float() if torch.is_tensor(v) else torch.as_tensor(float(v), dtype=torch.float32, device=device)
    return t.mean()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_float(x: Any, default: float) -> float:
    if isinstance(x, (tuple, list)) and x:
        x = x[-1]
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def fp32_region(device_type: str):
    return torch.autocast(device_type, enabled=False) if device_type in ("cuda", "cpu") else contextlib.nullcontext()


def chain_force(q: torch.Tensor, k: torch.Tensor, rest: float) -> torch.Tensor:
    """Internal spring-chain forces: q[B,N,3], k[B,N-1] -> [B,N,3] (momentum and angular momentum conserving)."""
    d = q[:, 1:] - q[:, :-1]
    r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    f = k.unsqueeze(-1) * (r - rest) * d / r
    return F.pad(f, (0, 0, 0, 1)) - F.pad(f, (0, 0, 1, 0))


class SuiteNet(nn.Module):
    """Tier-conditioned genome repair + stiffness identification network with a symplectic rollout head."""

    def __init__(self, cfg: TrainConfig, state_dim: int, action_dim: int) -> None:
        super().__init__()
        h = cfg.hidden
        self.horizon, self.substeps, self.dt, self.spacing = cfg.horizon, cfg.substeps, cfg.dt, cfg.spacing
        self.inp = nn.Linear(GENOME_DIM, h)
        self.tier_embed = nn.Embedding(NUM_TIERS, h)
        self.trunk = nn.ModuleList([nn.Linear(h, h) for _ in range(cfg.depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(h) for _ in range(cfg.depth)])
        self.genome_head = nn.Linear(h, GENOME_DIM)
        self.stiff_head = nn.Linear(h, PARTICLES - 1)
        self.state_proj = nn.Linear(6 * PARTICLES, state_dim)
        self.action_head = nn.Linear(state_dim, action_dim)
        axis = torch.arange(PARTICLES, dtype=torch.float32) * cfg.spacing
        self.register_buffer("base", torch.stack([axis, torch.zeros_like(axis), torch.zeros_like(axis)], dim=-1))
        self.register_buffer("mass", 1.0 + 0.25 * torch.arange(PARTICLES, dtype=torch.float32))

    def predict(self, noisy: torch.Tensor, tiers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.inp(noisy) + self.tier_embed(tiers - 1)
        for lin, norm in zip(self.trunk, self.norms):
            x = x + F.gelu(lin(norm(x)))
        return torch.sigmoid(self.genome_head(x)), 0.25 + 2.0 * torch.sigmoid(self.stiff_head(x))

    def rollout(self, g: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Velocity-Verlet rollout from genome-derived initial positions: -> q[B,T,N,3], v[B,T,N,3]."""
        q = self.base + 0.3 * (g.reshape(-1, PARTICLES, 3) - 0.5)
        v = torch.zeros_like(q)
        m = self.mass.view(1, -1, 1)
        a = chain_force(q, k, self.spacing) / m
        qs: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for _ in range(self.horizon):
            for _ in range(self.substeps):
                vh = v + 0.5 * self.dt * a
                q = q + self.dt * vh
                a = chain_force(q, k, self.spacing) / m
                v = vh + 0.5 * self.dt * a
            qs.append(q)
            vs.append(v)
        return torch.stack(qs, 1), torch.stack(vs, 1)


class SuiteTrainingModule(nn.Module):
    """Single wrapped unit: SuiteNet + GeometricPillars so FSDP/DDP see one forward and one backward."""

    def __init__(self, cfg: TrainConfig, pcfg: GeometricPillarsConfig) -> None:
        super().__init__()
        self.pillars = GeometricPillars(pcfg)
        self.net = SuiteNet(cfg, int(pcfg.state_dim), int(pcfg.action_dim))
        self.reg_scale = float(cfg.reg_scale)
        self.holo_channels = next(
            (int(v) for v in (getattr(pcfg, n, None) for n in ("holo_channels", "holo_dim")) if isinstance(v, int) and v > 0), 3
        )
        self._disabled: set = set()

    def _regularize(self, step: int, groups: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        optional = [k for k in ("boundary", "states_actions", "trajectory") if k in groups]
        for _ in range(len(optional) + 1):
            active = {k: v for k, v in groups.items() if k not in self._disabled}
            try:
                return self.pillars.regularize(step, **active)
            except (TypeError, ValueError, RuntimeError, KeyError, IndexError) as exc:
                culprit = next((k for k in optional if k in active), None)
                if culprit is None:
                    raise
                LOG.warning("pillar regularizer rejected %r (%s: %s); disabling that group", culprit, type(exc).__name__, exc)
                self._disabled.add(culprit)
        raise RuntimeError("pillar regularizer failed with every optional group disabled")

    def forward(self, genomes: torch.Tensor, noisy: torch.Tensor, tiers: torch.Tensor, step: int = 0, mode: str = "train") -> Dict[str, Any]:
        net = self.net
        g_hat, k_hat = net.predict(noisy, tiers)
        if mode == "eval":
            return {"genome": g_hat.float()}
        dev = noisy.device
        with fp32_region(dev.type):
            g_hat, k_hat, genomes, noisy = g_hat.float(), k_hat.float(), genomes.float(), noisy.float()
            k_ref = 0.5 + 1.5 * genomes[:, : PARTICLES - 1]
            with torch.no_grad():
                q_ref, v_ref = net.rollout(noisy, k_ref)
            q, v = net.rollout(noisy, k_hat)
            genome_err = (g_hat - genomes).pow(2).mean(-1)
            dyn_err = (q - q_ref).pow(2).mean((1, 2, 3)) + 0.1 * (v - v_ref).pow(2).mean((1, 2, 3))
            per_sample = genome_err + dyn_err + 0.1 * (k_hat - k_ref).pow(2).mean(-1)
            task = per_sample.mean()
            B, T = q.shape[0], q.shape[1]
            S = net.state_proj(torch.cat([q, v], dim=-1).flatten(2))
            A = torch.tanh(net.action_head(S))
            C = self.holo_channels
            feat = F.pad(torch.cat([v, q], dim=-1).reshape(B, T * PARTICLES, 6), (0, max(0, C - 6)))[..., :C]
            ref_feat = F.pad(torch.cat([v_ref[:, -1], q_ref[:, -1]], dim=-1), (0, max(0, C - 6)))[..., :C]
            groups = {
                "model": net,
                "operators": net.trunk,
                "trajectory": (q, v, net.mass),
                "boundary": {"pos": q.reshape(B, T * PARTICLES, 3), "val": feat, "query": q_ref[:, -1], "target": ref_feat},
                "states_actions": (S, A),
            }
            reg, parts = self._regularize(step, groups)
            reg_t = reg.float().mean() if torch.is_tensor(reg) else _scalar(reg, dev)
            loss = task + self.reg_scale * reg_t
        return {
            "loss": loss, "task": task.detach(), "reg": _scalar(reg, dev), "per_sample": per_sample.detach(),
            "genome_err": genome_err.mean().detach(), "dyn_err": dyn_err.mean().detach(),
            "parts": {str(k): _scalar(val, dev) for k, val in dict(parts).items()},
        }


class R2CheckpointStore:
    """Cloudflare R2 (S3 API) object store for the production checkpoint; disabled when boto3/credentials are absent."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.bucket, self.key, self.enabled, self._client = cfg.r2_bucket, cfg.r2_key, False, None
        if not cfg.r2_enabled:
            return
        endpoint = cfg.r2_endpoint or os.environ.get("R2_ENDPOINT_URL", "")
        account = os.environ.get("R2_ACCOUNT_ID", "")
        access, secret = os.environ.get("R2_ACCESS_KEY_ID", ""), os.environ.get("R2_SECRET_ACCESS_KEY", "")
        endpoint = endpoint or (f"https://{account}.r2.cloudflarestorage.com" if account else "")
        if not (endpoint and access and secret):
            LOG.warning("R2 credentials missing (R2_ENDPOINT_URL|R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY); sync disabled")
            return
        try:
            import boto3
            from botocore.config import Config

            self._client = boto3.client(
                "s3", endpoint_url=endpoint, aws_access_key_id=access, aws_secret_access_key=secret, region_name="auto",
                config=Config(signature_version="s3v4", retries={"max_attempts": 8, "mode": "adaptive"}),
            )
            self.enabled = True
        except ImportError:
            LOG.warning("boto3 not installed; R2 sync disabled")

    def remote_step(self) -> Optional[int]:
        if not self.enabled:
            return None
        try:
            head = self._client.head_object(Bucket=self.bucket, Key=self.key)
            return int(head.get("Metadata", {}).get("step", -1))
        except Exception as exc:  # missing object / network
            LOG.info("no remote checkpoint (%s)", type(exc).__name__)
            return None

    def download(self, dest: Path) -> bool:
        tmp = dest.with_suffix(".dl")
        try:
            self._client.download_file(self.bucket, self.key, str(tmp))
            expected = self._client.head_object(Bucket=self.bucket, Key=self.key).get("Metadata", {}).get("sha256")
            if expected and _sha256(tmp) != expected:
                LOG.warning("downloaded checkpoint failed sha256 check")
                tmp.unlink(missing_ok=True)
                return False
            os.replace(tmp, dest)
            return True
        except Exception as exc:
            LOG.warning("R2 download failed: %s", exc)
            tmp.unlink(missing_ok=True)
            return False

    def upload(self, src: Path, step: int, sha: str) -> bool:
        try:
            self._client.upload_file(str(src), self.bucket, self.key, ExtraArgs={"Metadata": {"sha256": sha, "step": str(step)}})
            size = int(self._client.head_object(Bucket=self.bucket, Key=self.key)["ContentLength"])
            return size == src.stat().st_size
        except Exception as exc:
            LOG.warning("R2 upload failed: %s", exc)
            return False


class CheckpointStore:
    """Atomic local checkpoint_latest.pt with previous-generation fallback and coalesced async R2 sync."""

    def __init__(self, cfg: TrainConfig, ctx: DistContext) -> None:
        self.dir = Path(cfg.out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.latest, self.prev = self.dir / CKPT_LATEST, self.dir / "checkpoint_prev.pt"
        self.snapshot = self.dir / "checkpoint_upload.pt"
        self.r2 = R2CheckpointStore(cfg) if ctx.is_main else None
        if ctx.is_main and cfg.r2_required and not self.r2.enabled:
            raise RuntimeError("r2_required is set but R2 is unavailable")
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="r2-sync") if ctx.is_main else None
        self._future: Optional[Future] = None
        self._lock = threading.Lock()
        self.last_sync_ok = False
        self.last_sha = ""

    def write(self, payload: Dict[str, Any]) -> str:
        tmp = self.latest.with_suffix(".tmp")
        torch.save(payload, tmp)
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        if self.latest.exists():
            os.replace(self.latest, self.prev)
        os.replace(tmp, self.latest)
        return _sha256(self.latest)

    def load_valid(self) -> Optional[Dict[str, Any]]:
        for path in (self.latest, self.prev):
            if not path.exists():
                continue
            try:
                ck = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(ck, dict) and "model" in ck and "step" in ck:
                    return ck
            except Exception as exc:  # truncated or corrupt file -> try previous generation
                LOG.warning("checkpoint %s unreadable (%s)", path.name, exc)
        return None

    def prepare_resume(self) -> None:
        local = self.load_valid()
        local_step = int(local["step"]) if local else -1
        del local
        remote = self.r2.remote_step() if self.r2 and self.r2.enabled else None
        if remote is not None and remote > local_step:
            LOG.info("R2 checkpoint (step %d) newer than local (%d); downloading", remote, local_step)
            self.r2.download(self.latest)

    def sync_async(self, step: int, sha: str) -> None:
        if not (self.r2 and self.r2.enabled):
            return
        with self._lock:
            if self._future is not None and not self._future.done():
                LOG.info("previous R2 upload still running; deferring sync to next save")
                return
            shutil.copyfile(self.latest, self.snapshot)
            self._future = self._pool.submit(self._job, step, sha)

    def _job(self, step: int, sha: str) -> None:
        self.last_sync_ok = self.r2.upload(self.snapshot, step, sha)
        self.last_sha = sha if self.last_sync_ok else ""
        LOG.info("R2 sync step=%d ok=%s -> %s/%s", step, self.last_sync_ok, self.r2.bucket, self.r2.key)

    def finalize(self, step: int) -> bool:
        if not (self.r2 and self.r2.enabled):
            return False
        if self._future is not None:
            self._future.result()
        sha = _sha256(self.latest) if self.latest.exists() else ""
        if sha and sha != self.last_sha:
            self._future = None
            self.sync_async(step, sha)
            if self._future is not None:
                self._future.result()
        self._pool.shutdown(wait=True)
        return self.last_sync_ok


def _spectral_rank(W: torch.Tensor) -> Tuple[float, float]:
    s = torch.linalg.svdvals(W.float())
    p = s / s.sum().clamp_min(1e-12)
    ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum())
    return ent / max(math.log(len(s)), 1e-12), math.exp(ent)


class DistributedCurriculumTrainer:
    """Tier 1->5 curriculum trainer: pillar annealing, verifier-gated pass rates, atomic R2 auto-resume."""

    def __init__(self, cfg: TrainConfig, ctx: DistContext) -> None:
        self.cfg, self.ctx = cfg, ctx
        self.hints = hardware_hints()
        mode = str(getattr(self.hints.get("mode"), "value", self.hints.get("mode"))).lower()
        self.tiny = cfg.tiny if cfg.tiny is not None else (ctx.device.type == "cpu" or "tiny" in mode)
        base = GeometricPillarsConfig()
        pcfg = (base.tiny_local() if self.tiny else base).with_overrides(
            seed=cfg.seed + 7919 * ctx.rank, device=str(ctx.device), total_steps=cfg.total_steps
        )
        self.pcfg = pcfg
        torch.manual_seed(cfg.seed)
        self.module = SuiteTrainingModule(cfg, pcfg).to(ctx.device)
        self.param_count = sum(p.numel() for p in self.module.parameters())
        self.trainable_count = sum(p.numel() for p in self.module.parameters() if p.requires_grad)
        self.curriculum = CosineCurriculum(
            cfg.total_steps, tuple(getattr(pcfg, "early_tiers", (1, 2))), tuple(getattr(pcfg, "late_tiers", (3, 4, 5)))
        )
        self.wrapped, self.kind = self._wrap(self.module)
        self.optimizer = self._build_optimizer()
        self.scaler = None
        if ctx.use_scaler:
            self.scaler = ShardedGradScaler() if self.kind == "fsdp" else torch.amp.GradScaler("cuda")
        self.store = CheckpointStore(cfg, ctx)
        self.step, self.resumed_from, self.skipped = 0, 0, 0
        self.batch_size = cfg.batch_size
        self.pass_rates: Dict[int, float] = {}
        self.verified = False
        self.history: List[Dict[str, Any]] = []
        self.prior_elapsed = 0.0
        self.stop_reason = ""
        self._signal: Optional[int] = None
        self._acc: Dict[str, torch.Tensor] = {}
        self._acc_n = 0
        self._poet_ok = True
        self._verifiers: Dict[int, AssetVerifier] = {}
        self._t0 = self._last_save = self._last_log = time.monotonic()
        self._last_log_step = 0
        self._last_gn = float("nan")
        self._last_effective_rank = self._last_mdl = 0.0
        self._jsonl = Path(cfg.out_dir) / "metrics.jsonl"
        LOG.info(
            "mode=%s device=%s precision=%s wrap=%s world=%d params=%d tiny=%s hints=%s", "distributed" if ctx.distributed else "single",
            ctx.device, ctx.precision, self.kind, ctx.world, self.param_count, self.tiny, self.hints,
        )

    def _wrap(self, module: nn.Module) -> Tuple[nn.Module, str]:
        ctx, cfg = self.ctx, self.cfg
        if not ctx.distributed:
            return module, "none"
        if ctx.device.type == "cuda" and cfg.use_fsdp != "off" and _FSDP_OK:
            fsdp = FSDP(
                module, sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=ctx.device, use_orig_params=True,
                sync_module_states=True, limit_all_gathers=True,
            )
            return fsdp, "fsdp"
        return DDP(module, device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None, find_unused_parameters=True), "ddp"

    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay, plain = [], []
        for name, p in self.wrapped.named_parameters():
            if not p.requires_grad:
                continue
            is_decay = ".net." in f".{name}" and name.endswith("weight") and "norm" not in name and "embed" not in name
            (decay if is_decay else plain).append(p)
        groups = [{"params": decay, "weight_decay": self.cfg.weight_decay}, {"params": plain, "weight_decay": 0.0}]
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=self.cfg.lr, betas=(0.9, 0.95))

    def _lr(self, step: int) -> float:
        cfg = self.cfg
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / max(cfg.warmup_steps, 1)
        prog = (step - cfg.warmup_steps) / max(cfg.total_steps - cfg.warmup_steps, 1)
        return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0))))

    def _elapsed(self) -> float:
        return self.prior_elapsed + time.monotonic() - self._t0

    def _install_signals(self) -> None:
        def handler(signum: int, frame: Any) -> None:
            self._signal = signum

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                LOG.debug("signal %s handler not installable here", sig)

    def _guard_batch(self, requested: int) -> int:
        bs = int(requested)
        if self.ctx.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.ctx.device)
            limit = self.cfg.vram_guard_gb * 2 ** 30
            if free < limit:
                bs = max(self.cfg.min_batch, int(bs * max(0.25, free / limit)))
        t = torch.tensor([bs], device=self.ctx.device, dtype=torch.int64)
        return int(self.ctx.all_reduce(t, "min").item())

    def _make_batch(self, micro: int) -> Batch:
        cfg, B = self.cfg, self.batch_size
        gen = torch.Generator().manual_seed(cfg.seed * 7919 + self.step * 104729 + micro * 31 + self.ctx.rank)
        tiers = torch.as_tensor(self.curriculum.sample_tiers(B, self.step, gen)).long().clamp(1, NUM_TIERS).cpu()
        genomes = torch.rand(B, GENOME_DIM, generator=gen)
        if self._poet_ok:
            try:
                got = torch.as_tensor(_to_np(self.module.pillars.poet.propose(B, self.step).genomes).astype(np.float64)).float()
                n = min(B, got.shape[0])
                genomes[:n] = got[:n].reshape(n, GENOME_DIM)
            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                LOG.warning("POET proposals unavailable (%s: %s); using quasi-random genomes", type(exc).__name__, exc)
                self._poet_ok = False
        genomes = genomes.clamp(0, 1)
        sigma = cfg.noise_base + cfg.noise_per_tier * (tiers.float() - 1)
        noisy = (genomes + sigma[:, None] * torch.randn(genomes.shape, generator=gen)).clamp(0, 1)
        dev = self.ctx.device
        return Batch(genomes.to(dev), noisy.to(dev), tiers.to(dev))

    def _observe(self, batch: Batch, per_sample: torch.Tensor) -> None:
        if not self._poet_ok:
            return
        try:
            self.module.pillars.poet.observe(
                _to_np(batch.genomes).astype(np.float64), _to_np(batch.tiers).astype(np.int64), _to_np(per_sample).astype(np.float64)
            )
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            LOG.warning("POET observe failed (%s: %s); disabling mutator feedback", type(exc).__name__, exc)
            self._poet_ok = False

    def _accumulate(self, out: Dict[str, Any]) -> None:
        items = {k: out[k] for k in ("task", "reg", "genome_err", "dyn_err")}
        items.update({f"pillar/{k}": v for k, v in out["parts"].items()})
        for k, v in items.items():
            self._acc[k] = self._acc.get(k, 0.0) + v.detach().float()
        self._acc_n += 1

    def _train_step(self) -> None:
        cfg = self.cfg
        lr = self._lr(self.step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        for micro in range(cfg.grad_accum):
            batch = self._make_batch(micro)
            last = micro == cfg.grad_accum - 1
            sync = contextlib.nullcontext() if (last or not hasattr(self.wrapped, "no_sync")) else self.wrapped.no_sync()
            with sync:
                with self.ctx.autocast():
                    out = self.wrapped(batch.genomes, batch.noisy, batch.tiers, self.step)
                loss = out["loss"] / cfg.grad_accum
                (self.scaler.scale(loss) if self.scaler is not None else loss).backward()
            self._accumulate(out)
            self._observe(batch, out["per_sample"])
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        gn = self.wrapped.clip_grad_norm_(cfg.grad_clip) if self.kind == "fsdp" else nn.utils.clip_grad_norm_(self.wrapped.parameters(), cfg.grad_clip)
        self._last_gn = float(gn)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif math.isfinite(self._last_gn):
            self.optimizer.step()
        else:
            self.skipped += 1
        if self.kind == "none" and hasattr(self.module.pillars, "stiefel"):
            retract = getattr(self.module.pillars.stiefel, "retract_", None)
            if callable(retract) and math.isfinite(self._last_gn):
                retract()

    def _control(self) -> Tuple[bool, bool]:
        cfg = self.cfg
        stop = self._signal is not None or self._elapsed() - self.prior_elapsed >= cfg.time_budget_s - cfg.time_margin_s
        save = time.monotonic() - self._last_save >= cfg.save_every_s
        flags = torch.tensor([int(stop), int(save)], device=self.ctx.device, dtype=torch.int32)
        flags = self.ctx.all_reduce(flags, "max")
        return bool(flags[0]), bool(flags[1])

    def _emit(self, record: Dict[str, Any]) -> None:
        if not self.ctx.is_main:
            return
        LOG.info(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}, default=str))
        with open(self._jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def _log_train(self) -> None:
        n = max(self._acc_n, 1)
        stats = {k: float(v) / n for k, v in self._acc.items()}
        self._acc, self._acc_n = {}, 0
        now = time.monotonic()
        rate = (self.step - self._last_log_step) * self.batch_size * self.cfg.grad_accum * self.ctx.world / max(now - self._last_log, 1e-9)
        self._last_log, self._last_log_step = now, self.step
        weights = {}
        try:
            weights = {f"w_{k}": _as_float(v if not torch.is_tensor(v) else v.item(), 0.0) for k, v in dict(self.module.pillars.weights(self.step)).items()}
        except (RuntimeError, TypeError, AttributeError) as exc:
            LOG.debug("pillar weights unavailable: %s", exc)
        tw = [float(x) for x in np.asarray(_to_np(self.curriculum.tier_weights(self.step))).reshape(-1)]
        self._emit({
            "event": "train", "step": self.step, "lr": self._lr(self.step), "grad_norm": self._last_gn, "samples_per_s": rate,
            "batch_size": self.batch_size, "skipped_steps": self.skipped, "tier_weights": tw,
            "dominant_tier": int(np.argmax(tw)) + 1, "parameter_count": self.param_count, **stats, **weights,
        })

    def _verify(self, tier: int, genome: np.ndarray, idx: int) -> bool:
        cfg = self.cfg
        spec = TIER_SPECS[tier]
        tex, grid = min(int(spec.texture_res), cfg.eval_tex_cap), min(int(spec.grid_res), cfg.eval_grid_cap)
        try:
            if tex not in self._verifiers:
                self._verifiers[tex] = AssetVerifier(VerifierConfig(texture_resolution=tex, target_fps=float(cfg.fps), seed=cfg.seed))
            bundle = build_procedural_bundle(tier, genome, fps=cfg.fps, tex_res=tex, grid_res=grid, seed=cfg.seed + idx, name=f"eval_t{tier}_{idx}")
            return bool(self._verifiers[tex].verify(bundle).passed)
        except Exception as exc:  # a failing candidate counts as a verification failure
            LOG.debug("tier %d candidate %d rejected: %s: %s", tier, idx, type(exc).__name__, exc)
            return False

    def _matrix_ranks(self) -> Dict[str, float]:
        scope = FSDP.summon_full_params(self.wrapped, writeback=False, rank0_only=False) if self.kind == "fsdp" else contextlib.nullcontext()
        entropies, ranks, absolute, dense, coded = [], [], [], 0.0, 0.0
        bits = _as_float(getattr(self.pcfg, "mdl_bits", 8), 8.0)
        with scope:
            for p in self.module.net.parameters():
                if p.ndim != 2 or min(p.shape) < 2:
                    continue
                W = p.detach().clone().float()
                try:
                    ent, rank = (float(x) for x in self.module.pillars.mdl.rank_stats(W))
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    ent, rank = _spectral_rank(W)
                m, n = W.shape
                entropies.append(ent)
                ranks.append(rank / min(m, n))
                dense += 32.0 * m * n
                coded += bits * math.ceil(rank) * (m + n)
                absolute.append(rank)
        return {
            "effective_rank_mean": float(np.mean(absolute)) if absolute else 0.0,
            "effective_rank_fraction": float(np.mean(ranks)) if ranks else 0.0,
            "rank_entropy_norm": float(np.mean(entropies)) if entropies else 0.0,
            "mdl_compression_ratio": dense / max(coded, 1.0),
            "matrix_count": float(len(ranks)),
        }

    def _program_compression(self) -> float:
        try:
            progs = tuple(kinematic_program([-1] + list(range(15))))
            report = self.module.pillars.dreamcoder.extract(progs, ("kinematic",) * len(progs))
            return float(report.compression)
        except Exception as exc:  # DreamCoder library is auxiliary to the main MDL ratio
            LOG.warning("program compression unavailable (%s: %s)", type(exc).__name__, exc)
            return float("nan")

    def _certify_pillars(self) -> float:
        scope = FSDP.summon_full_params(self.wrapped, writeback=False, rank0_only=False) if self.kind == "fsdp" else contextlib.nullcontext()
        try:
            with scope:
                return float(bool(self.module.pillars.certify(self.cfg.seed).get("ok", False)))
        except Exception as exc:  # certification is diagnostic only
            LOG.warning("pillar certification failed (%s: %s)", type(exc).__name__, exc)
            return 0.0

    def evaluate(self, final: bool = False) -> Dict[str, Any]:
        cfg, ctx, n = self.cfg, self.ctx, self.cfg.eval_samples
        truth, noisy, tiers = [], [], []
        for tier in range(1, NUM_TIERS + 1):
            gen = torch.Generator().manual_seed(cfg.seed * 13 + tier)
            g = torch.rand(n, GENOME_DIM, generator=gen)
            sigma = cfg.eval_noise_mult * cfg.sigma(tier)
            truth.append(g)
            noisy.append((g + sigma * torch.randn(n, GENOME_DIM, generator=gen)).clamp(0, 1))
            tiers.append(torch.full((n,), tier, dtype=torch.long))
        truth_np = torch.cat(truth).numpy().astype(np.float64)
        noisy_t, tiers_t = torch.cat(noisy).to(ctx.device), torch.cat(tiers).to(ctx.device)
        self.wrapped.eval()
        with torch.no_grad(), ctx.autocast():
            out = self.wrapped(noisy_t, noisy_t, tiers_t, self.step, "eval")
        self.wrapped.train()
        pred = out["genome"].float().clamp(0, 1).cpu().numpy().astype(np.float64)
        counts = torch.zeros(NUM_TIERS, 3, dtype=torch.float32)
        for idx in range(NUM_TIERS * n):
            tier = idx // n + 1
            if ctx.is_main:
                counts[tier - 1, 2] += float(np.abs(pred[idx] - truth_np[idx]).mean())
            if idx % ctx.world == ctx.rank:
                counts[tier - 1, 0] += float(self._verify(tier, pred[idx], idx))
                counts[tier - 1, 1] += 1.0
        counts = ctx.all_reduce(counts.to(ctx.device)).cpu()
        rates = {t: float(counts[t - 1, 0] / max(counts[t - 1, 1], 1.0)) for t in range(1, NUM_TIERS + 1)}
        ranks = self._matrix_ranks()
        dominant = int(np.argmax(_to_np(self.curriculum.tier_weights(self.step)))) + 1
        self.pass_rates = rates
        self.verified = all(rates[t] >= cfg.promote_threshold for t in range(1, dominant + 1))
        self._last_effective_rank, self._last_mdl = ranks["effective_rank_mean"], ranks["mdl_compression_ratio"]
        record: Dict[str, Any] = {
            "event": "eval", "step": self.step, "parameter_count": self.param_count, "trainable_parameter_count": self.trainable_count,
            "program_compression_ratio": self._program_compression(), "verified": self.verified, "dominant_tier": dominant, **ranks,
        }
        for t in range(1, NUM_TIERS + 1):
            record[f"pass_rate_tier{t}"] = rates[t]
            record[f"genome_mae_tier{t}"] = float(counts[t - 1, 2] / n)
        if final and cfg.certify_final:
            record["pillars_certified"] = self._certify_pillars()
        self.history.append(record)
        self._emit(record)
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()
        return record

    def _state_dicts(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self.kind == "fsdp":
            with FSDP.state_dict_type(
                self.wrapped, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True),
            ):
                return self.wrapped.state_dict(), FSDP.optim_state_dict(self.wrapped, self.optimizer)
        return _to_cpu(self.module.state_dict()), _to_cpu(self.optimizer.state_dict())

    def _load_states(self, model_sd: Dict[str, Any], optim_sd: Optional[Dict[str, Any]]) -> None:
        if self.kind == "fsdp":
            with FSDP.state_dict_type(
                self.wrapped, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
                FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False),
            ):
                self.wrapped.load_state_dict(model_sd)
                if optim_sd:
                    self.optimizer.load_state_dict(FSDP.optim_state_dict_to_load(self.wrapped, self.optimizer, optim_sd))
            return
        self.module.load_state_dict(model_sd)
        if optim_sd:
            self.optimizer.load_state_dict(optim_sd)

    def save(self, reason: str) -> None:
        model_sd, optim_sd = self._state_dicts()
        if self.ctx.is_main:
            payload = {
                "version": 1, "step": self.step, "model": model_sd, "optimizer": optim_sd, "reason": reason, "saved_at": time.time(),
                "scaler": self.scaler.state_dict() if self.scaler is not None else None,
                "config": json.loads(json.dumps(dataclasses.asdict(self.cfg), default=str)),
                "batch_size": self.batch_size, "pass_rates": self.pass_rates, "verified": self.verified,
                "history": self.history[-64:], "elapsed_s": self._elapsed(), "skipped_steps": self.skipped,
                "parameter_count": self.param_count, "precision": self.ctx.precision,
            }
            sha = self.store.write(payload)
            self.store.sync_async(self.step, sha)
            LOG.info("checkpoint step=%d reason=%s sha256=%s", self.step, reason, sha[:12])
        self._last_save = time.monotonic()

    def resume(self) -> None:
        if not self.cfg.resume:
            return
        if self.ctx.is_main:
            self.store.prepare_resume()
        self.ctx.barrier()
        ck = self.store.load_valid()
        if ck is None:
            LOG.info("no checkpoint found; starting from step 0")
            return
        self._load_states(ck["model"], ck.get("optimizer"))
        if self.scaler is not None and ck.get("scaler"):
            self.scaler.load_state_dict(ck["scaler"])
        self.step = self.resumed_from = int(ck["step"])
        self.batch_size = min(int(ck.get("batch_size", self.cfg.batch_size)), self.cfg.batch_size)
        self.pass_rates = {int(k): float(v) for k, v in ck.get("pass_rates", {}).items()}
        self.verified = bool(ck.get("verified", False))
        self.history = list(ck.get("history", []))
        self.prior_elapsed = float(ck.get("elapsed_s", 0.0))
        self.skipped = int(ck.get("skipped_steps", 0))
        LOG.info("resumed from step %d (saved by %s, reason=%s)", self.step, ck.get("precision"), ck.get("reason"))

    def fit(self) -> TrainSummary:
        cfg, ctx = self.cfg, self.ctx
        self._install_signals()
        self.resume()
        self.wrapped.train()
        self.batch_size = self._guard_batch(self.batch_size)
        while self.step < cfg.total_steps:
            stop, save_due = self._control()
            if stop:
                self.stop_reason = "signal" if self._signal is not None else "time_budget"
                break
            try:
                self._train_step()
            except torch.cuda.OutOfMemoryError:
                if ctx.distributed:
                    LOG.error("CUDA OOM under distributed training; aborting for auto-resume with a smaller batch")
                    self.batch_size = max(cfg.min_batch, self.batch_size // 2)
                    raise
                self.optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                self.batch_size = max(cfg.min_batch, self.batch_size // 2)
                LOG.warning("CUDA OOM; retrying step %d with batch_size=%d", self.step, self.batch_size)
                continue
            self.step += 1
            if self.step % cfg.guard_every == 0:
                self.batch_size = self._guard_batch(self.batch_size)
            if self.step % cfg.log_every == 0:
                self._log_train()
            if self.step % cfg.eval_every == 0 and self.step < cfg.total_steps:
                self.evaluate()
            if save_due or self.step % cfg.save_every == 0:
                self.save("periodic")
        completed = self.step >= cfg.total_steps
        if completed:
            self.stop_reason = "completed"
            self.evaluate(final=True)
        self.save("final" if completed else f"interrupted:{self.stop_reason}")
        synced = self.store.finalize(self.step) if ctx.is_main else False
        ctx.barrier()
        try:
            self.module.pillars.release()
        except (RuntimeError, AttributeError) as exc:
            LOG.debug("pillar release skipped: %s", exc)
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()
        summary = TrainSummary(
            step=self.step, total_steps=cfg.total_steps, completed=completed, stop_reason=self.stop_reason,
            resumed_from=self.resumed_from, tier_pass_rates=dict(self.pass_rates), parameter_count=self.param_count,
            effective_rank=self._last_effective_rank, mdl_compression_ratio=self._last_mdl, verified=self.verified,
            skipped_steps=self.skipped, elapsed_s=self._elapsed(), precision=ctx.precision,
            mode=self.kind if ctx.distributed else ("cpu" if ctx.device.type == "cpu" else "single_gpu"),
            checkpoint=str(self.store.latest), r2_synced=synced,
        )
        if ctx.is_main:
            Path(cfg.out_dir, "summary.json").write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        return summary


def train_worker(cfg: TrainConfig) -> TrainSummary:
    """Run one rank: context setup, trainer, guaranteed process-group teardown."""
    ctx = setup_context(cfg)
    logging.basicConfig(level=logging.INFO if ctx.is_main else logging.WARNING, format=f"%(asctime)s [r{ctx.rank}] %(name)s: %(message)s")
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    try:
        return DistributedCurriculumTrainer(cfg, ctx).fit()
    finally:
        ctx.shutdown()


def _spawn_entry(rank: int, world: int, cfg_dict: Dict[str, Any], port: int) -> None:
    os.environ.update({"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)})
    train_worker(TrainConfig.from_dict(cfg_dict))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def train_distributed(config: Optional[TrainConfig] = None, **overrides: Any) -> TrainSummary:
    """Launch training: torchrun env -> this rank; >1 GPU -> mp.spawn FSDP FULL_SHARD; else single process."""
    cfg = (config or TrainConfig()).with_overrides(**overrides)
    if "WORLD_SIZE" in os.environ:
        return train_worker(cfg)
    gpus = 0 if cfg.force_cpu else torch.cuda.device_count()
    if gpus > 1 and cfg.use_fsdp != "off":
        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
        mp.spawn(_spawn_entry, args=(gpus, dataclasses.asdict(cfg), _free_port()), nprocs=gpus, join=True)
        data = json.loads(Path(cfg.out_dir, "summary.json").read_text(encoding="utf-8"))
        data["tier_pass_rates"] = {int(k): v for k, v in data.get("tier_pass_rates", {}).items()}
        return TrainSummary(**data)
    return train_worker(cfg)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="NOOSURA distributed curriculum trainer")
    p.add_argument("--out-dir")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--eval-every", type=int)
    p.add_argument("--save-every", type=int)
    p.add_argument("--time-budget-h", type=float)
    p.add_argument("--fsdp", choices=("auto", "on", "off"))
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-r2", action="store_true")
    a = p.parse_args(argv)
    cfg = TrainConfig.tiny_local() if a.tiny else TrainConfig()
    mapping = {
        "out_dir": a.out_dir, "total_steps": a.steps, "batch_size": a.batch_size, "lr": a.lr, "seed": a.seed,
        "eval_every": a.eval_every, "save_every": a.save_every, "use_fsdp": a.fsdp,
        "time_budget_s": a.time_budget_h * 3600.0 if a.time_budget_h else None,
    }
    flags = {"force_cpu": True if a.cpu else None, "resume": False if a.no_resume else None, "r2_enabled": False if a.no_r2 else None}
    overrides = {k: v for k, v in {**mapping, **flags}.items() if v is not None}
    summary = train_distributed(cfg, **overrides)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
