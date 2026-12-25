"""Runtime immune shield: zero-copy arena, Byzantine immune firewall, Fiat-Shamir ZK attestor."""
from __future__ import annotations

import dataclasses, functools, hashlib, json, math, os, re, threading, time, unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

_ALIGN, VRAM_GUARD_BYTES = 64, 8 * 1024 ** 3


class ShieldError(RuntimeError): """Base class for shield failures."""
class ArenaError(ShieldError): """Arena capacity, naming or shape violation."""
class AttestationError(ShieldError): """Attestation cannot be produced or parsed."""


class FirewallViolation(ShieldError):
    """Payload blocked by the immune firewall."""

    def __init__(self, verdict: "FirewallVerdict") -> None:
        super().__init__(verdict.summary())
        self.verdict = verdict


def _np(x: Any) -> np.ndarray:
    """NumPy view of arrays/tensors (bfloat16 widened to float32)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        return (x.float() if x.dtype == torch.bfloat16 else x).numpy()
    return np.asarray(x)


def _digest_arrays(kind: str, *arrays: np.ndarray) -> str:
    """Streaming SHA-256 over dtype, shape and raw bytes."""
    h = hashlib.sha256(kind.encode())
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"|{a.dtype.str}{a.shape}|".encode())
        h.update(memoryview(a.reshape(-1).view(np.uint8)))
    return h.hexdigest()


def _sig(*parts: Any) -> str:
    """Deterministic SHA-256 signature of heterogeneous parts."""
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def release_vram(device: Any = None) -> None:
    """Post-job VRAM release."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------
# 1. Zero-copy tensor arena
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ArenaSlot:
    name: str; offset: int; nbytes: int; shape: Tuple[int, ...]; dtype: torch.dtype


class ZeroCopyTensorArena:
    """Pinned host pool mirrored by a device pool; aligned bump-allocated slots are zero-copy views."""

    def __init__(self, capacity_bytes: int = 256 * 1024 ** 2, *, device: Optional[str] = None, pin_memory: bool = True) -> None:
        dev = torch.device(device) if device else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        cap, self.guarded = int(capacity_bytes), False
        if dev.type == "cuda":
            free, _ = torch.cuda.mem_get_info(dev)
            if free < VRAM_GUARD_BYTES:
                cap, self.guarded = min(cap, int(free * 0.25)), True
        self.capacity = cap = max(_ALIGN, (cap + _ALIGN - 1) // _ALIGN * _ALIGN)
        self.device, self.pinned = dev, dev.type == "cuda" and pin_memory
        try:
            self._host = torch.empty(cap, dtype=torch.uint8, pin_memory=self.pinned)
        except RuntimeError:
            self.pinned, self._host = False, torch.empty(cap, dtype=torch.uint8)
        self._dev = self._host if dev.type == "cpu" else torch.empty(cap, dtype=torch.uint8, device=dev)
        self.shared = self._dev is self._host
        self._slots: Dict[str, ArenaSlot] = {}
        self._top = self._high = 0
        self._lock = threading.RLock()

    def alloc(self, name: str, shape: Any, dtype: Any = torch.float32) -> ArenaSlot:
        """Reserve (or idempotently re-acquire) an aligned slot; pools are never reallocated."""
        td = dtype if isinstance(dtype, torch.dtype) else torch.from_numpy(np.empty(0, dtype=np.dtype(dtype))).dtype
        shape = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        nbytes = math.prod(shape) * torch.empty((), dtype=td).element_size()
        with self._lock:
            old = self._slots.get(name)
            if old is not None:
                if (old.shape, old.dtype) == (shape, td):
                    return old
                raise ArenaError(f"slot {name!r} already holds {old.shape}/{old.dtype}")
            off = (self._top + _ALIGN - 1) // _ALIGN * _ALIGN
            if min(shape, default=0) < 0 or off + nbytes > self.capacity:
                raise ArenaError(f"cannot place {nbytes} B at offset {off} (capacity {self.capacity})")
            slot = self._slots[name] = ArenaSlot(name, off, nbytes, shape, td)
            self._top = off + nbytes
            self._high = max(self._high, self._top)
            return slot

    def _view(self, pool: torch.Tensor, name: str) -> torch.Tensor:
        s = self._slots.get(name)
        if s is None:
            raise ArenaError(f"unknown slot {name!r}")
        return pool[s.offset:s.offset + s.nbytes].view(s.dtype).reshape(s.shape)

    def host(self, name: str) -> torch.Tensor:
        return self._view(self._host, name)

    def on_device(self, name: str) -> torch.Tensor:
        return self._view(self._dev, name)

    def numpy(self, name: str) -> np.ndarray:
        """Zero-copy NumPy/Rust-ready view over the host pool."""
        return self.host(name).numpy()

    def put(self, name: str, data: Any, *, upload: bool = False) -> torch.Tensor:
        """Allocate-if-needed and copy data into the slot without touching the allocator."""
        src = data if isinstance(data, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(data))
        self.alloc(name, tuple(src.shape), src.dtype)
        self.host(name).copy_(src)
        return self.upload(name) if upload else self.host(name)

    def upload(self, name: str, *, non_blocking: bool = True) -> torch.Tensor:
        """Host -> device copy into the preallocated device slot."""
        dev = self.on_device(name)
        if not self.shared:
            dev.copy_(self.host(name), non_blocking=non_blocking and self.pinned)
        return dev

    def download(self, name: str) -> torch.Tensor:
        """Device -> host copy into the preallocated host slot."""
        if not self.shared:
            self.host(name).copy_(self.on_device(name))
        return self.host(name)

    def release(self) -> None:
        """Rewind all slots in O(1) and flush the CUDA cache."""
        with self._lock:
            self._slots, self._top = {}, 0
        release_vram(self.device)


# ------------------------------------------------------------------------------------------------
# 2. Byzantine immune firewall
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FirewallConfig:
    max_vertices: int = 8_000_000; max_faces: int = 16_000_000; max_abs_coord: float = 1e7
    max_edge_valence: int = 32; max_degenerate: float = 0.25; max_shader_bytes: int = 262144
    max_depth: int = 16; max_items: int = 262144; max_string: int = 8192
    max_array_elems: int = 1 << 28; cache_size: int = 65536


@dataclass(frozen=True)
class Finding:
    code: str; fatal: bool; detail: str


@dataclass
class SymbolicFirewallRule:
    rule_id: str; kind: str; signature: str; codes: Tuple[str, ...]; predicate: str; hits: int = 0


@dataclass(frozen=True)
class FirewallVerdict:
    allowed: bool; kind: str; digest: str; findings: Tuple[Finding, ...]
    rule_id: Optional[str] = None; cached: bool = False

    @property
    def codes(self) -> Tuple[str, ...]:
        return tuple(f.code for f in self.findings if f.fatal)

    def summary(self) -> str:
        return f"{self.kind}:{'ALLOW' if self.allowed else 'DENY'} [{','.join(self.codes)}] sig={self.digest[:12]}"


class _Overflow(Exception): """Internal resource-bound abort carrying a finding code."""


_INJECTION = tuple((n, re.compile(p, re.I)) for n, p in (
    ("path_traversal", r"(\.\./|\.\.\\|/etc/|/proc/|\b[a-z]:\\|file://|\\\\[\w.$-]+\\)"),
    ("shell_exec", r"(\bos\.system\b|\bsubprocess\b|\bpopen\b|\bshell_exec\b|/bin/(?:ba)?sh\b|\bcmd\.exe\b|\bpowershell\b)"),
    ("code_eval", r"(\beval\s*\(|\bexec\s*\(|__import__|\bimportlib\b|\bctypes\b|\bgetattr\s*\(|\bpickle\b)"),
    ("script_tag", r"(<\s*script|javascript:|\bon[a-z]+\s*=\s*[\"'])"),
    ("command_sub", r"(\$\(|`[^`]*`|\|\s*(?:sh|bash)\b|;\s*rm\s|\bunion\s+select\b|\bdrop\s+table\b)"),
    ("unbounded_loop", r"(\bwhile\s*\(\s*(?:true|1)\s*\)|\bfor\s*\(\s*;\s*;\s*\)|\basm\s*(?:volatile)?\s*\()"),
))
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _screen_text(text: str, out: List[Finding]) -> str:
    """NFKC-normalise, strip invisible/bidi (Cf) characters and scan for injection signatures."""
    if _CONTROL.search(text):
        out.append(Finding("control_chars", True, "NUL/control characters"))
    if not text.isascii():
        norm = unicodedata.normalize("NFKC", text)
        if any(unicodedata.category(c) == "Cf" for c in norm):
            out.append(Finding("hidden_unicode", True, "invisible/bidi characters"))
        text = "".join(c for c in norm if unicodedata.category(c) != "Cf")
    for name, rx in _INJECTION:
        if (m := rx.search(text)) is not None:
            out.append(Finding("injection:" + name, True, f"matched {m.group(0)[:32]!r}"))
    return text


class ByzantineImmuneFirewall:
    """Rejects poisoned meshes, shaders and parameters; blocked signatures become cached O(1) symbolic deny rules."""

    def __init__(self, config: Optional[FirewallConfig] = None, **overrides: Any) -> None:
        cfg = config or FirewallConfig()
        self.cfg = dataclasses.replace(cfg, **overrides) if overrides else cfg
        self.rules: "OrderedDict[Tuple[str, str], SymbolicFirewallRule]" = OrderedDict()
        self._lock = threading.RLock()

    def _lookup(self, kind: str, digest: str) -> Optional[FirewallVerdict]:
        with self._lock:
            rule = self.rules.get((kind, digest))
            if rule is None:
                return None
            self.rules.move_to_end((kind, digest))
            rule.hits += 1
        found = tuple(Finding(c, True, f"symbolic rule {rule.rule_id}") for c in rule.codes)
        return FirewallVerdict(False, kind, digest, found, rule.rule_id, True)

    def _finish(self, kind: str, digest: str, out: List[Finding]) -> FirewallVerdict:
        """Build the verdict; any fatal finding synthesizes a deterministic symbolic deny rule."""
        codes = tuple(sorted({f.code for f in out if f.fatal}))
        if not codes:
            return FirewallVerdict(True, kind, digest, tuple(out))
        rid = _sig(kind, digest, *codes)[:16]
        rule = SymbolicFirewallRule(rid, kind, digest, codes, f"DENY {kind}[{digest[:16]}] if " + " or ".join(codes))
        with self._lock:
            self.rules.setdefault((kind, digest), rule)
            while len(self.rules) > self.cfg.cache_size:
                self.rules.popitem(last=False)
        return FirewallVerdict(False, kind, digest, tuple(out), rid)

    def screen(self, kind: str, *payload: Any) -> FirewallVerdict:
        """Non-raising inspection; kind is 'mesh' (vertices, faces), 'shader' (source) or 'params' (obj)."""
        return {"mesh": self._mesh, "shader": self._shader, "params": self._params}[kind](*payload)[0]

    def _mesh(self, vertices: Any, faces: Any):
        cfg = self.cfg
        try:
            v, f = _np(vertices), _np(faces)
        except Exception:  # ragged or unreadable payloads are hostile by definition
            sig = _sig("mesh", "unreadable")
            return self._lookup("mesh", sig) or self._finish("mesh", sig, [Finding("dtype", True, "unreadable")]), None, None
        bad: List[Finding] = []
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] not in (3, 4):
            bad.append(Finding("shape", True, f"{v.shape}/{f.shape}"))
        if v.dtype.kind not in "fiu" or f.dtype.kind not in "iu":
            bad.append(Finding("dtype", True, f"{v.dtype}/{f.dtype}"))
        if v.size > 3 * cfg.max_vertices or f.size > 4 * cfg.max_faces:
            bad.append(Finding("size_bomb", True, f"{v.shape}/{f.shape}"))
        sig = _sig("mesh", v.dtype.str, v.shape, f.dtype.str, f.shape) if bad else _digest_arrays("mesh", v, f)
        if (hit := self._lookup("mesh", sig)) is not None:
            return hit, None, None
        if bad:
            return self._finish("mesh", sig, bad), None, None
        n, fi, vf = len(v), f.astype(np.int64, copy=False), v.astype(np.float64, copy=False)
        nbad = int((~(np.abs(vf) <= cfg.max_abs_coord).all(axis=1)).sum())
        out: List[Finding] = []
        if nbad:  # NaN/Inf poisoning or overflow-scale coordinates
            out.append(Finding("nonfinite", True, f"{nbad} poisoned vertices"))
        if ((fi < 0) | (fi >= n)).any():
            out.append(Finding("index_oob", True, "face index out of range"))
        if not out and len(fi):
            deg = np.zeros(len(fi), dtype=bool)
            for a in range(fi.shape[1]):
                for b in range(a + 1, fi.shape[1]):
                    deg |= fi[:, a] == fi[:, b]
            if deg.mean() > cfg.max_degenerate:
                out.append(Finding("degenerate", True, f"{int(deg.sum())} degenerate faces"))
            e = np.sort(np.stack([fi, np.roll(fi, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1)
            e = e[e[:, 0] != e[:, 1]]  # edge shared by > K faces covers fan, duplicate-face and valence bombs
            if len(e) and np.unique(e[:, 0] * n + e[:, 1], return_counts=True)[1].max() > cfg.max_edge_valence:
                out.append(Finding("edge_valence", True, "non-manifold edge bomb"))
        verdict = self._finish("mesh", sig, out)
        return verdict, (vf if verdict.allowed else None), (fi if verdict.allowed else None)

    def sanitize_mesh(self, vertices: Any, faces: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Return validated (vertices f64 [V,3], faces i64 [F,3|4]) or raise FirewallViolation."""
        verdict, v, f = self._mesh(vertices, faces)
        if not verdict.allowed:
            raise FirewallViolation(verdict)
        return v, f

    def _shader(self, source: Any):
        raw = bytes(source) if isinstance(source, (bytes, bytearray)) else str(source).encode("utf-8", "surrogatepass")
        digest = _sig("shader", hashlib.sha256(raw).hexdigest())
        if (hit := self._lookup("shader", digest)) is not None:
            return hit, None
        out: List[Finding] = []
        text = ""
        if len(raw) > self.cfg.max_shader_bytes:
            out.append(Finding("size_bomb", True, f"{len(raw)} bytes"))
        else:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                out.append(Finding("encoding", True, "invalid UTF-8"))
        text = _screen_text(text, out)
        verdict = self._finish("shader", digest, out)
        return verdict, (text if verdict.allowed else None)

    def sanitize_shader(self, source: Any) -> str:
        """Return the normalised shader text or raise FirewallViolation."""
        verdict, text = self._shader(source)
        if not verdict.allowed:
            raise FirewallViolation(verdict)
        return text

    def _scan(self, o: Any, st: Dict[str, Any], depth: int) -> Any:
        cfg, h, out = self.cfg, st["h"], st["out"]
        st["items"] += 1
        if st["items"] > cfg.max_items:
            raise _Overflow("item_bomb")
        if depth > cfg.max_depth:
            raise _Overflow("depth_bomb")
        if o is None or isinstance(o, (bool, np.bool_)):
            h.update(repr(o).encode())
            return o
        if isinstance(o, (int, np.integer, float, np.floating)):
            if isinstance(o, (int, np.integer)) and int(o).bit_length() > 4096:
                raise _Overflow("int_bomb")
            if isinstance(o, (float, np.floating)) and not math.isfinite(o):
                out.append(Finding("nonfinite", True, "non-finite scalar"))
            h.update(repr(o).encode() + b";")
            return o
        if isinstance(o, str):
            st["chars"] += len(o)
            if len(o) > cfg.max_string or st["chars"] > (1 << 26):
                raise _Overflow("string_bomb")
            h.update(b"s" + o.encode("utf-8", "surrogatepass") + b";")
            return _screen_text(o, out)
        if isinstance(o, (np.ndarray, torch.Tensor)):
            a = _np(o)
            if a.dtype.kind not in "fiub":
                out.append(Finding("dtype", True, f"array dtype {a.dtype}"))
            elif a.size > cfg.max_array_elems:
                raise _Overflow("size_bomb")
            else:
                h.update(_digest_arrays("a", a).encode())
                if a.dtype.kind == "f" and not np.isfinite(a).all():
                    out.append(Finding("nonfinite", True, "NaN/Inf array entries"))
            return o
        if isinstance(o, (Mapping, list, tuple)):
            if len(o) > cfg.max_items:
                raise _Overflow("item_bomb")
            h.update(b"{")
            if isinstance(o, Mapping):
                res: Any = {}
                for k in sorted(o, key=str):
                    if len(str(k)) > cfg.max_string:
                        raise _Overflow("string_bomb")
                    h.update(b"k" + str(k).encode("utf-8", "surrogatepass") + b";")
                    res[_screen_text(str(k), out)] = self._scan(o[k], st, depth + 1)
            else:
                res = [self._scan(x, st, depth + 1) for x in o]
                res = tuple(res) if isinstance(o, tuple) else res
            h.update(b"}")
            return res
        out.append(Finding("type", True, f"disallowed type {type(o).__name__}"))
        return None

    def _params(self, params: Any):
        st: Dict[str, Any] = {"h": hashlib.sha256(b"params"), "items": 0, "chars": 0, "out": []}
        clean = None
        try:
            clean = self._scan(params, st, 0)
        except _Overflow as ov:
            st["out"].append(Finding(str(ov), True, "resource bound exceeded"))
        except RecursionError:
            st["out"].append(Finding("depth_bomb", True, "recursion bound exceeded"))
        digest = st["h"].hexdigest()
        verdict = self._lookup("params", digest) or self._finish("params", digest, st["out"])
        return verdict, (clean if verdict.allowed else None)

    def sanitize_params(self, params: Any) -> Any:
        """Return a deep-cleaned copy of nested parameters (dict/list/tuple/scalars/arrays) or raise."""
        verdict, clean = self._params(params)
        if not verdict.allowed:
            raise FirewallViolation(verdict)
        return clean


# ------------------------------------------------------------------------------------------------
# 3. Zero-knowledge verification attestor (Pedersen + Schnorr Sigma proofs, Fiat-Shamir over SHA-256)
# ------------------------------------------------------------------------------------------------
_P = 2 ** 256 - 2 ** 32 - 977
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
      0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
_DOMAIN = b"noosura/zk/v1"
Point = Optional[Tuple[int, int]]


def _add(a: Point, b: Point) -> Point:
    """Affine secp256k1 point addition (None is the point at infinity)."""
    if a is None or b is None:
        return a or b
    (x1, y1), (x2, y2) = a, b
    if x1 == x2:
        if (y1 + y2) % _P == 0:
            return None
        lam = 3 * x1 * x1 * pow(2 * y1, -1, _P) % _P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, _P) % _P
    x3 = (lam * lam - x1 - x2) % _P
    return x3, (lam * (x1 - x3) - y1) % _P


def _mul(k: int, pt: Point) -> Point:
    """Scalar multiplication by double-and-add (variable time)."""
    acc: Point = None
    for bit in bin(k % _N)[2:]:
        acc = _add(acc, acc)
        if bit == "1":
            acc = _add(acc, pt)
    return acc


def _enc(pt: Point) -> str:
    return ("03" if pt[1] & 1 else "02") + f"{pt[0]:064x}"


def _dec(s: str) -> Tuple[int, int]:
    b = bytes.fromhex(s)
    x = int.from_bytes(b[1:], "big")
    rhs = (pow(x, 3, _P) + 7) % _P
    y = pow(rhs, (_P + 1) // 4, _P)
    if len(b) != 33 or b[0] not in (2, 3) or x >= _P or y * y % _P != rhs:
        raise AttestationError("invalid curve point")
    return (x, y) if (y & 1) == (b[0] & 1) else (x, _P - y)


@functools.lru_cache(maxsize=1)
def _generators() -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Validated secp256k1 G plus a hash-to-curve H with unknown discrete log relative to G."""
    if (_G[1] ** 2 - _G[0] ** 3 - 7) % _P or _add(_mul(_N - 1, _G), _G) is not None:
        raise AttestationError("curve constants failed self-check")
    for ctr in range(1 << 16):
        x = int.from_bytes(hashlib.sha256(_DOMAIN + b"/H/" + ctr.to_bytes(4, "big")).digest(), "big") % _P
        rhs = (pow(x, 3, _P) + 7) % _P
        y = pow(rhs, (_P + 1) // 4, _P)
        if y * y % _P == rhs:
            return _G, (x, y)
    raise AttestationError("hash-to-curve failed")


def _h(*parts: Any) -> bytes:
    """Length-prefixed SHA-256 (unambiguous Fiat-Shamir transcript encoding)."""
    m = hashlib.sha256()
    for p in parts:
        b = p if isinstance(p, bytes) else p.to_bytes(max(1, (p.bit_length() + 7) // 8), "big") if isinstance(p, int) else str(p).encode()
        m.update(len(b).to_bytes(4, "big") + b)
    return m.digest()


def _scalar(*parts: Any) -> int:
    return int.from_bytes(_h(*parts), "big") % (_N - 1) + 1


def _statement(a: Mapping[str, Any]) -> bytes:
    stages = [[s["name"], s["total"]] for s in a["stages"]]
    return _h(_DOMAIN, a["asset_digest"], a["transcript"], a["public_key"], f"{a['timestamp']:.6f}", json.dumps(stages))


def _fs(stmt: bytes, a: Mapping[str, Any]) -> int:
    """Fiat-Shamir challenge over statement, key, commitments and Sigma first messages."""
    pf = a["proof"]
    parts = [stmt, a["public_key"], *(s["commitment"] for s in a["stages"]), *pf["nonces"], pf["key_nonce"]]
    return int.from_bytes(_h(_DOMAIN, *parts), "big") % _N


def _asset_digest(asset: Any, files: Sequence[Any]) -> Tuple[str, Dict[str, str]]:
    """Digest exported files (streamed), else the bundle geometry."""
    if files:
        ds: Dict[str, str] = {}
        for p in files:
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            ds[Path(p).name] = h.hexdigest()
        return _sig(*(f"{k}:{ds[k]}" for k in sorted(ds))), ds
    arrays = [_np(getattr(asset, n)) for n in ("vertices", "faces") if getattr(asset, n, None) is not None]
    if not arrays:
        raise AttestationError("asset has neither exported files nor geometry to bind")
    return _digest_arrays("bundle", *arrays), {}


def prove_dissipation(stiffness: float, damping: float, *, timeout_ms: int = 2000) -> Tuple[bool, str]:
    """Prove dV/dt <= 0 for V=(k x^2+v^2)/2 under x''=-kx-cv: Z3 UNSAT, else exact rational identity."""
    if not (math.isfinite(stiffness) and math.isfinite(damping)) or stiffness <= 0 or damping < 0:
        return False, "precondition"
    k, c = Fraction(stiffness), Fraction(damping)
    if find_spec("z3") is not None:
        try:
            import z3
            x, v = z3.Reals("x v")
            kk, cc = (z3.RealVal(f"{q.numerator}/{q.denominator}") for q in (k, c))
            s = z3.Solver()
            s.set("timeout", timeout_ms)
            s.add(kk * x * v + v * (-kk * x - cc * v) > 0)
            if s.check() == z3.unsat:
                return True, "z3"
        except Exception:  # solver unavailable or inconclusive -> exact fallback below
            pass
    grid = [Fraction(i, 7) - 1 for i in range(9)]
    return all(k * x * v + v * (-k * x - c * v) + c * v * v == 0 for x in grid for v in grid), "rational"


class ZKVerificationAttestor:
    """Pedersen-commits per-stage pass counts and proves them with Schnorr Sigma proofs bound to the asset digest."""

    def __init__(self, key: Any = None, *, deterministic: bool = False, verifier_config: Any = None,
                 **verifier_overrides: Any) -> None:
        raw = key or os.environ.get("NOOSURA_ZK_KEY") or os.urandom(32)
        self._sk = _scalar(b"sk", raw if isinstance(raw, bytes) else str(raw).encode())
        _, self.H = _generators()
        self.public_key, self.deterministic = _enc(_mul(self._sk, _G)), deterministic
        self._vcfg, self._vover = verifier_config, verifier_overrides

    def verify_bundle(self, bundle: Any) -> Any:
        """Run noosura.verifiers.asset_verifier on the bundle."""
        from noosura.verifiers.asset_verifier import verify_asset_bundle
        return verify_asset_bundle(bundle, self._vcfg, **self._vover)

    @staticmethod
    def _stages(rep: Any, physics: Optional[Tuple[float, float]]) -> List[Tuple[str, List[Tuple[str, bool]]]]:
        out: List[Tuple[str, List[Tuple[str, bool]]]] = []
        for sname, st in dict(getattr(rep, "stages", None) or {}).items():
            cs = getattr(st, "checks", ())
            cs = list(cs.values()) if isinstance(cs, Mapping) else list(cs)
            items = [(str(c.name), bool(c.passed or c.skipped or not c.blocking)) for c in cs]
            if items:
                out.append((str(sname), items))
        if getattr(rep, "passed", None) is None:
            raise AttestationError("report lacks a 'passed' verdict")
        out.append(("report", [("passed", bool(rep.passed))]))
        if physics is not None:
            ok, method = prove_dissipation(*physics)
            out.append(("physics_z3", [(f"dissipation[{method}]", ok)]))
        return out

    def attest(self, asset: Any = None, *, report: Any = None, files: Sequence[Any] = (),
               physics: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        """Emit a commitment plus a non-interactive Sigma witness; refuses to attest any failing check."""
        if report is None and asset is None:
            raise AttestationError("attest needs an asset or a verification report")
        rep = report if report is not None else self.verify_bundle(asset)
        stages = self._stages(rep, physics)
        failed = [f"{s}/{n}" for s, items in stages for n, ok in items if not ok]
        if failed:
            raise AttestationError("cannot attest failing checks: " + ", ".join(failed[:8]))
        digest, ds = _asset_digest(asset, files)
        sk_b, salt = self._sk.to_bytes(32, "big"), (b"" if self.deterministic else os.urandom(32))
        att: Dict[str, Any] = {
            "version": "noosura-zk-1", "curve": "secp256k1", "asset_digest": digest, "files": ds,
            "asset_name": str(getattr(rep, "asset_name", None) or getattr(asset, "name", "asset")),
            "public_key": self.public_key, "timestamp": 0.0 if self.deterministic else round(time.time(), 6),
            "transcript": _h(*[f"{s}/{n}:{int(ok)}" for s, items in stages for n, ok in items]).hex(),
            "stages": [{"name": s, "total": len(items)} for s, items in stages]}
        stmt, blinds, ks, nonces = _statement(att), [], [], []
        for i, st in enumerate(att["stages"]):
            r, k = _scalar(b"blind", sk_b, stmt, i, salt), _scalar(b"nonce", sk_b, stmt, i, salt)
            blinds.append(r)
            ks.append(k)
            st["commitment"] = _enc(_add(_mul(st["total"], _G), _mul(r, self.H)))
            nonces.append(_enc(_mul(k, self.H)))
        kx = _scalar(b"nonce-key", sk_b, stmt, salt)
        att["proof"] = {"nonces": nonces, "key_nonce": _enc(_mul(kx, _G))}
        c = _fs(stmt, att)
        att["proof"]["responses"] = [f"{(k + c * r) % _N:064x}" for k, r in zip(ks, blinds)]
        att["proof"]["key_response"] = f"{(kx + c * self._sk) % _N:064x}"
        att["commitment"] = _h(stmt, *(s["commitment"] for s in att["stages"])).hex()
        return att


def verify_attestation(att: Any, *, files: Sequence[Any] = ()) -> Tuple[bool, Tuple[str, ...]]:
    """Publicly verify the commitment, every Sigma proof and (optionally) exported file digests -> (ok, reasons)."""
    if isinstance(att, (str, Path)):
        att = json.loads(Path(att).read_text(encoding="utf-8"))
    G, H = _generators()
    try:
        pf, stages = att["proof"], att["stages"]
        pk, rx = _dec(att["public_key"]), _dec(pf["key_nonce"])
        comms, nonces = [_dec(s["commitment"]) for s in stages], [_dec(x) for x in pf["nonces"]]
        resp, sx = [int(x, 16) for x in pf["responses"]], int(pf["key_response"], 16)
        totals, stmt = [int(s["total"]) for s in stages], _statement(att)
        c = _fs(stmt, att)
    except (KeyError, ValueError, TypeError, AttributeError, AttestationError) as exc:
        return False, (f"malformed: {exc}",)
    if not stages or not len(stages) == len(nonces) == len(resp) or any(not 0 < s < _N for s in resp + [sx] + totals):
        return False, ("malformed: lengths or ranges",)
    bad: List[str] = []
    if _h(stmt, *(s["commitment"] for s in stages)).hex() != att.get("commitment"):
        bad.append("commitment_mismatch")
    for s, t, cm, r, z in zip(stages, totals, comms, nonces, resp):
        if _mul(z, H) != _add(r, _mul(c, _add(cm, _mul(_N - t, G)))):
            bad.append(f"stage_proof_invalid:{s['name']}")
    if _mul(sx, G) != _add(rx, _mul(c, pk)):
        bad.append("key_proof_invalid")
    if files and _asset_digest(None, files)[0] != att.get("asset_digest"):
        bad.append("asset_digest_mismatch")
    return not bad, tuple(bad)


def write_sidecar(att: Mapping[str, Any], path: Any) -> Path:
    """Write the public attestation next to an exported .usd/.glb as <stem>.zk.json."""
    p = Path(path)
    p = p if p.name.endswith(".zk.json") else p.with_suffix(".zk.json")
    p.write_text(json.dumps(att, indent=2, sort_keys=True), encoding="utf-8")
    return p
