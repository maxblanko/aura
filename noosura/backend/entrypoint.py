"""Dual-mode entrypoint: RunPod Serverless handler or 24/7 uvicorn HTTP server.

Run with::

    python -m noosura.backend.entrypoint

Mode is auto-detected at startup:

* Serverless  -> ``NOOSURA_SERVERLESS`` is 1/true/yes, or ``RUNPOD_ENDPOINT_ID``
  is set and ``NOOSURA_FORCE_HTTP`` is empty.
* HTTP server -> everything else (RunPod Pods, Vast.ai, AWS/GCP, on-premise
  behind Nginx/Caddy/Cloudflare Tunnel on port 8080).
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional
import torch

_default_dev = "cuda" if torch.cuda.is_available() else "cpu"
for _k in ("DEVICE", "TORCH_DEVICE", "NOOSURA_DEVICE"):
    val = os.environ.get(_k, "").strip()
    if not val or val.lower() in ("auto", "default", "none"):
        os.environ[_k] = _default_dev

log = logging.getLogger("noosura.backend.entrypoint")


# --------------------------------------------------------------------------- mode detection
def serverless_mode() -> bool:
    """True when the process should run as a RunPod Serverless handler."""
    if (os.environ.get("NOOSURA_SERVERLESS") or "").lower() in ("1", "true", "yes"):
        return True
    return bool(os.environ.get("RUNPOD_ENDPOINT_ID")) and not os.environ.get("NOOSURA_FORCE_HTTP")


# --------------------------------------------------------------------------- shared helpers
def _s3() -> Any:
    from noosura.backend.main import S3Env
    return S3Env.from_env()


def _prefixes() -> tuple:
    env = (os.environ.get("NOOSURA_UPLOAD_PREFIX") or "uploads/").split(",")
    out = tuple(p.strip().lstrip("/").rstrip("/") + "/" for p in env if p.strip())
    return out or ("uploads/",)


def _device() -> Dict[str, Any]:
    try:
        import torch
        if torch.cuda.is_available():
            return {"device": "cuda", "name": torch.cuda.get_device_name(0), "count": torch.cuda.device_count()}
        return {"device": "cpu", "count": 0}
    except Exception as exc:
        return {"device": "cpu", "error": str(exc)[:100]}


def _r2_status() -> Dict[str, Any]:
    try:
        s3 = _s3()
        return {"enabled": s3.enabled, "bucket": s3.bucket, "endpoint": s3.endpoint}
    except Exception as exc:
        return {"enabled": False, "error": str(exc)[:200]}


def _run_async(awaitable: Any) -> Any:
    """Await an async routine from a synchronous context (fresh loop, or a worker thread if one is running)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, awaitable).result()


# --------------------------------------------------------------------------- serverless actions
def _presign_upload(inp: Dict[str, Any]) -> Dict[str, Any]:
    from noosura.backend.main import safe_filename

    s3 = _s3()
    if not s3.enabled:
        return {"ok": False, "error": "r2_not_configured"}
    raw_name = inp.get("filename") or inp.get("file_name") or inp.get("name") or "asset.obj"
    try:
        filename = safe_filename(raw_name)
    except Exception as exc:
        return {"ok": False, "error": str(getattr(exc, "detail", exc))[:200]}
    job_id = str(inp.get("job_id") or uuid.uuid4().hex)
    key = f"{_prefixes()[0]}{job_id}/{filename}"
    ttl = int(inp.get("expires_in") or os.environ.get("NOOSURA_PRESIGN_UPLOAD_S") or 900)
    url = s3.presign("PUT", key, ttl)
    headers = {"Content-Type": inp["content_type"]} if inp.get("content_type") else {}
    return {"ok": True, "job_id": job_id, "key": key, "bucket": s3.bucket, "upload_url": url, "url": url,
            "method": "PUT", "headers": headers, "expires_in": ttl}


def _download_urls(artifacts: Any, s3: Any, ttl: int) -> Dict[str, str]:
    from noosura.backend.main import split_s3_uri

    out: Dict[str, str] = {}
    if not isinstance(artifacts, dict):
        return out
    for label, val in artifacts.items():
        if not isinstance(val, str) or not val:
            continue
        low = str(label).lower()
        if "glb" in low or "gltf" in low:
            norm = "glb"
        elif any(x in low for x in ("usd", "usdc", "usda", "usdz")):
            norm = "usd"
        elif any(x in low for x in ("attest", "zk", "proof")):
            norm = "attestation"
        else:
            continue
        if val.startswith("s3://"):
            bucket, okey = split_s3_uri(val, s3.bucket)
            out[norm] = s3.presign("GET", okey, ttl, bucket=bucket)
        elif val.startswith(("http://", "https://")):
            out[norm] = val
    return out


async def _run_studio(source: Any, name: str, overrides: Dict[str, Any], job_id: str, timeout: float) -> Dict[str, Any]:
    from noosura.backend.ray_nats_worker import NoosuraWorkerService

    kw: Dict[str, Any] = {}
    if (os.environ.get("NOOSURA_TINY_LOCAL") or "").lower() in ("1", "true", "yes"):
        kw["tiny"] = True
    log.info("studio run job %s: timeout=%.0fs tiny=%s", job_id, timeout, bool(kw.get("tiny")))
    async with NoosuraWorkerService(**kw) as svc:
        await svc.submit(source, name=name, overrides=overrides, task_id=job_id)
        return await svc.wait(job_id, timeout=timeout)


def _process(inp: Dict[str, Any]) -> Dict[str, Any]:
    from noosura.backend.main import Backend

    key = inp.get("key") or inp.get("r2_key") or inp.get("object_key") or inp.get("object") or ""
    url = str(inp.get("url") or "").strip()
    inline = inp.get("mesh") or inp.get("payload")

    if not isinstance(inline, dict) or "vertices" not in inline:
        inline = inp if ("vertices" in inp and "faces" in inp) else None

    job_id = str(inp.get("job_id") or inp.get("task_id") or uuid.uuid4().hex)
    name = str(inp.get("name") or "")

    # Sanitize overrides through the same whitelist + firewall used by the HTTP API.
    backend = Backend()
    try:
        overrides = backend.clean_overrides(inp.get("overrides") or inp.get("options") or inp.get("params"))
    except Exception as exc:
        return {"ok": False, "job_id": job_id, "status": "rejected", "error": str(getattr(exc, "detail", exc))[:300]}

    s3 = _s3()

    source: Any
    if inline is not None:
        source = inline
    elif key:
        if not s3.enabled:
            return {"ok": False, "job_id": job_id, "status": "failed", "error": "r2_not_configured"}
        # Presigned GET URL is passed as an http source; the worker downloads it.
        source = s3.presign("GET", key, 600)
    elif url:
        source = url
    else:
        return {"ok": False, "job_id": job_id, "status": "rejected",
                "error": "no_source", "detail": "provide key, url, or inline vertices/faces"}

    timeout = float(inp.get("timeout") or os.environ.get("NOOSURA_JOB_TIMEOUT_S") or 1800)
    log.info("serverless process job %s: source=%s timeout=%.0fs", job_id, type(source).__name__, timeout)
    try:
        outcome = _run_async(_run_studio(source, name, overrides, job_id, timeout))
    except Exception as exc:
        log.exception("serverless job %s failed: %s", job_id, exc)
        return {"ok": False, "job_id": job_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:500]}
    log.info("serverless job %s finished: status=%s error=%s", job_id, outcome.get("status"), outcome.get("error"))

    status = {"ok": "completed", "rejected": "rejected"}.get(str(outcome.get("status")), "failed")
    artifacts = outcome.get("artifacts") or {}
    result = outcome.get("result") or {}
    downloads = _download_urls(artifacts, s3, int(os.environ.get("NOOSURA_PRESIGN_DOWNLOAD_S") or 3600))
    attestation = result.get("attestation") if isinstance(result, dict) else None
    return {
        "ok": bool(outcome.get("ok")) and status == "completed",
        "job_id": str(outcome.get("task_id") or job_id),
        "status": status,
        "artifacts": artifacts,
        "downloads": downloads,
        "result": result,
        "attestation": attestation,
        "error": outcome.get("error"),
    }


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """RunPod Serverless handler; all noosuraai.com actions live in ``job["input"]``."""
    inp = job.get("input") if isinstance(job, dict) else None
    if not isinstance(inp, dict):
        inp = job if isinstance(job, dict) else {}
    action = str(inp.get("action") or inp.get("type") or "run").strip().lower()

    if action in ("healthz", "ping"):
        return {"status": "ok", "mode": "serverless", "r2": _r2_status(), "device": _device()}

    if action == "presign-upload":
        return _presign_upload(inp)

    # action == "process-r2" / "run" / anything else (default)
    return _process(inp)


# --------------------------------------------------------------------------- entrypoint
def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=os.environ.get("NOOSURA_LOG_LEVEL", "INFO"))

    if serverless_mode():
        import runpod
        log.info("starting in RunPod Serverless mode")
        runpod.serverless.start({"handler": handler})
        return 0

    import uvicorn
    host = os.environ.get("HOST") or "0.0.0.0"
    port = int(os.environ.get("NOOSURA_PORT") or os.environ.get("PORT") or 8080)
    log.info("starting 24/7 HTTP server on %s:%s", host, port)
    uvicorn.run("noosura.backend.main:app", host=host, port=port,
                proxy_headers=True, forwarded_allow_ips="*",
                log_level=(os.environ.get("NOOSURA_LOG_LEVEL") or "info").lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
