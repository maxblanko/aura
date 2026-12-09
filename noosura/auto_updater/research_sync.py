"""Self-evolving research auto-updater: license-gated ingest, synthetic verifier benchmark, atomic hot-reload."""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "ACCEPTED_LICENSES", "SOURCES", "PRIOR_ORDER", "SyncConfig", "ResearchRecord", "LicenseGate", "PriorSnapshot",
    "CycleReport", "BenchResult", "ProvenanceLedger", "HotReloader", "ResearchSync", "extract_priors", "sync_once",
]

_LOG = logging.getLogger("noosura.auto_updater.research_sync")

# ----------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------
ACCEPTED_LICENSES: Tuple[str, ...] = ("CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0", "BSD-3-Clause", "Public-Domain")
SOURCES: Tuple[str, ...] = ("arxiv", "openalex", "semantic_scholar", "objaverse_xl", "amass")
_DATASET_SOURCES = frozenset({"objaverse_xl", "amass"})

# Exact-match alias table (after normalisation); versionless "cc-by", NC/SA/ND and compound expressions are rejected.
_ALIASES: Dict[str, Tuple[str, ...]] = {
    "CC0-1.0": ("cc0", "cc0-1.0", "cc0-1", "cc-zero", "cc0-1.0-universal", "creativecommons.org/publicdomain/zero/1.0"),
    "CC-BY-4.0": ("cc-by-4.0", "cc-by-4", "ccby-4.0", "ccby4.0", "cc-by-4.0-international", "attribution-4.0-international",
                  "creativecommons.org/licenses/by/4.0"),
    "MIT": ("mit", "mit-license", "mit-licence", "opensource.org/licenses/mit"),
    "Apache-2.0": ("apache-2.0", "apache-2", "apache2", "apache-license-2.0", "apache-license,-version-2.0",
                   "apache.org/licenses/license-2.0"),
    "BSD-3-Clause": ("bsd-3-clause", "bsd-3", "3-clause-bsd", "bsd-3-clause-license", "opensource.org/licenses/bsd-3-clause"),
    "Public-Domain": ("public-domain", "publicdomain", "pdm", "cc-pdm", "creativecommons.org/publicdomain/mark/1.0"),
}
_ALIAS_INDEX: Dict[str, str] = {a: canon for canon, aliases in _ALIASES.items() for a in aliases}

PRIOR_ORDER: Tuple[str, ...] = ("mesh_topology", "differential_geometry", "skinning_rig", "spectral_rendering",
                                "fluid_physics", "vision_reconstruction")
GENOME_DIM = 2 * len(PRIOR_ORDER)  # matches graphics_generator.GENOME_DIM = 12
_PRIOR_RX: Dict[str, re.Pattern[str]] = {
    "mesh_topology": re.compile(r"\b(?:mesh\w*|manifold\w*|watertight|remesh\w*|topolog\w*|triangulat\w*|quad\w*)\b"),
    "differential_geometry": re.compile(r"\b(?:laplace\w*|laplacian\w*|curvature|geodesic\w*|riemannian|hodge|exterior calculus|conformal)\b"),
    "skinning_rig": re.compile(r"\b(?:skinning|rig|rigs|rigging|skeleton\w*|bones?|articulat\w*|motion capture|animation\w*)\b"),
    "spectral_rendering": re.compile(r"\b(?:spectral\w*|reflectance|brdf|wavelengths?|radiance|path tracing|physically[- ]based)\b"),
    "fluid_physics": re.compile(r"\b(?:navier|fluids?|turbulen\w*|vortic\w*|vortex|incompressible|reynolds|flow)\b"),
    "vision_reconstruction": re.compile(r"\b(?:reconstruct\w*|nerf|gaussian splat\w*|point clouds?|multi-view|depth|neural surface\w*)\b"),
}
# planner domain -> (base query, arXiv category)
DOMAINS: Dict[str, Tuple[str, str]] = {
    "graphics": ("physically based mesh skinning character animation", "cs.GR"),
    "vision": ("3d reconstruction point cloud neural surface", "cs.CV"),
    "differential_geometry": ("discrete laplacian curvature geodesic hodge", "cs.GR"),
    "spectral_rendering": ("spectral rendering reflectance wavelength", "cs.GR"),
    "physics": ("incompressible fluid navier stokes vortex", "physics.flu-dyn"),
}
_DOMAIN_PRIOR = {"graphics": "mesh_topology", "vision": "vision_reconstruction", "differential_geometry": "differential_geometry",
                 "spectral_rendering": "spectral_rendering", "physics": "fluid_physics"}
_SOURCE_PRIOR = {"amass": "skinning_rig", "objaverse_xl": "mesh_topology"}
_STOP = frozenset("using based approach method methods learning neural network networks novel towards toward through between "
                  "model models paper study analysis results which their these those from with that this over under into".split())
_HOSTS: Dict[str, float] = {"export.arxiv.org": 3.1, "api.openalex.org": 0.2, "api.semanticscholar.org": 1.1,
                            "datasets-server.huggingface.co": 0.3}  # allow-listed host -> min seconds between requests
_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_ID_RX = re.compile(r"(?:arxiv\.org/abs/|10\.48550/arxiv\.)(.+?)(?:v\d+)?$", re.I)
_AMASS_DEFAULT = {"id": "catalog", "title": "AMASS: Archive of Motion Capture as Surface Shapes",
                  "abstract": "motion capture skinning SMPL body model animation", "url": "https://amass.is.tue.mpg.de/",
                  "license": "MPI-AMASS-non-commercial"}


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------
def _sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def _canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _atomic_write(path: Path, data: bytes) -> None:
    """Write via temp file + fsync + os.replace so readers never observe a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _hash_arrays(*arrays: Any) -> str:
    h = hashlib.sha256()
    for a in arrays:
        try:
            arr = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
            h.update(str(arr.shape).encode("ascii"))
            h.update(arr.tobytes())
        except (TypeError, ValueError):
            h.update(repr(a).encode("utf-8"))
    return h.hexdigest()


def _clean(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _count(x: Any) -> int:
    return len(x) if hasattr(x, "__len__") else int(x or 0)


def _arxiv_id(text: str) -> str:
    m = _ARXIV_ID_RX.search(str(text or "").strip())
    return m.group(1) if m else ""


# ----------------------------------------------------------------------------------------------------------------
# Config & records
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SyncConfig:
    root: Path = field(default_factory=lambda: Path(os.environ.get("NOOSURA_RESEARCH_DIR", "research_sync_data")))
    sources: Tuple[str, ...] = SOURCES
    queries_per_cycle: int = 3
    max_per_query: int = 6
    interval_s: float = 3600.0
    http_timeout_s: float = 20.0
    http_retries: int = 2
    max_response_bytes: int = 8_000_000
    offline: bool = False
    seed: int = 1234
    explore_fraction: float = 0.2
    ema: float = 0.3
    fixture_tex_res: int = 64
    fixture_grid_res: int = 16
    fps: float = 360.0
    max_seed_genomes: int = 64
    seen_cap: int = 20000
    reload_modules: Tuple[str, ...] = ()
    amass_manifest: Optional[Path] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))
        if self.amass_manifest is not None:
            object.__setattr__(self, "amass_manifest", Path(self.amass_manifest))
        bad = sorted(set(self.sources) - set(SOURCES))
        if bad:
            raise ValueError(f"unknown research sources: {bad}; valid: {list(SOURCES)}")


@dataclass(frozen=True)
class ResearchRecord:
    source: str
    uid: str
    title: str
    abstract: str
    url: str
    license_raw: str
    domain: str
    kind: str = "paper"
    year: int = 0
    arxiv_id: str = ""

    def digest(self) -> str:
        return _sha256(_canon_json(asdict(self)))


@dataclass(frozen=True)
class QuerySpec:
    domain: str
    query: str
    category: str
    terms: Tuple[str, ...]


# ----------------------------------------------------------------------------------------------------------------
# Strict IP-clean license gate
# ----------------------------------------------------------------------------------------------------------------
class LicenseGate:
    """Accepts only CC0, CC-BY 4.0, MIT, Apache-2.0, BSD-3-Clause and Public Domain; everything else is rejected."""

    @staticmethod
    def normalize(raw: Any) -> str:
        s = str(raw or "").strip().lower()
        s = re.sub(r"^https?://(?:www\.)?", "", s)
        s = re.sub(r"/(?:legalcode|deed)(?:\.[a-z\-]+)?$", "", s).rstrip("/").strip()
        return re.sub(r"[\s_]+", "-", s)

    @classmethod
    def canonical(cls, raw: Any, *, source: str = "") -> Optional[str]:
        key = cls.normalize(raw)
        if source == "objaverse_xl" and key == "by":  # Sketchfab "by" == CC BY 4.0
            return "CC-BY-4.0"
        return _ALIAS_INDEX.get(key)

    @classmethod
    def check(cls, raw: Any, *, source: str = "") -> Tuple[bool, str]:
        canon = cls.canonical(raw, source=source)
        if canon is not None:
            return True, canon
        return False, f"license_not_accepted:{cls.normalize(raw) or 'unknown'}"


# ----------------------------------------------------------------------------------------------------------------
# HTTP + connectors
# ----------------------------------------------------------------------------------------------------------------
class HttpClient:
    """Throttled, retrying, host-allow-listed HTTPS client with a response size cap."""

    def __init__(self, cfg: SyncConfig) -> None:
        self.cfg = cfg
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _throttle(self, host: str) -> None:
        with self._lock:
            wait = self._last.get(host, 0.0) + _HOSTS[host] - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()

    def get(self, url: str, headers: Optional[Dict[str, str]] = None) -> Optional[bytes]:
        parts = urllib.parse.urlsplit(url)
        if self.cfg.offline or parts.scheme != "https" or parts.hostname not in _HOSTS:
            return None
        req = urllib.request.Request(url, headers={"User-Agent": "noosura-research-sync/0.1", "Accept": "*/*", **(headers or {})})
        for attempt in range(self.cfg.http_retries + 1):
            self._throttle(parts.hostname)
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.http_timeout_s) as resp:
                    data = resp.read(self.cfg.max_response_bytes + 1)
                return data if len(data) <= self.cfg.max_response_bytes else None
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504):
                    _LOG.warning("HTTP %s for %s", exc.code, parts.hostname)
                    return None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                _LOG.warning("network error for %s: %s", parts.hostname, exc)
            time.sleep(min(30.0, 2.0 ** (attempt + 1)))
        return None

    def get_json(self, url: str, headers: Optional[Dict[str, str]] = None) -> Any:
        data = self.get(url, headers)
        if data is None:
            return None
        try:
            return json.loads(data)
        except ValueError:
            return None

    def get_xml(self, url: str) -> Optional[ET.Element]:
        data = self.get(url)
        if data is None or b"<!ENTITY" in data.upper():
            return None
        try:
            return ET.fromstring(data)
        except ET.ParseError:
            return None


class Connectors:
    """arXiv, OpenAlex, Semantic Scholar, Objaverse-XL and AMASS metadata connectors (no payload downloads)."""

    def __init__(self, cfg: SyncConfig, http: HttpClient, cursors: Dict[str, int], known: Callable[[str], bool]) -> None:
        self.cfg, self.http, self.cursors, self.known = cfg, http, cursors, known
        self._arxiv_lic: Dict[str, str] = {}

    def fetch(self, source: str, spec: QuerySpec, limit: int) -> List[ResearchRecord]:
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}")
        return getattr(self, "_" + source)(spec, limit)

    def arxiv_license(self, aid: str) -> str:
        """Authoritative license of an arXiv paper via OAI-PMH GetRecord."""
        if aid in self._arxiv_lic:
            return self._arxiv_lic[aid]
        params = {"verb": "GetRecord", "identifier": f"oai:arXiv.org:{aid}", "metadataPrefix": "arXiv"}
        root = self.http.get_xml("https://export.arxiv.org/oai2?" + urllib.parse.urlencode(params))
        if root is None:
            return ""
        lic = ""
        for el in root.iter():
            if el.tag.rsplit("}", 1)[-1] == "license" and el.text:
                lic = el.text.strip()
                break
        self._arxiv_lic[aid] = lic
        return lic

    def _arxiv(self, spec: QuerySpec, limit: int) -> List[ResearchRecord]:
        clause = " OR ".join(f"all:{t}" for t in spec.terms)
        params = {"search_query": f"cat:{spec.category} AND ({clause})", "start": 0, "max_results": limit,
                  "sortBy": "submittedDate", "sortOrder": "descending"}
        root = self.http.get_xml("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params))
        out: List[ResearchRecord] = []
        if root is None:
            return out
        for e in root.iter(_ATOM + "entry"):
            aid = _arxiv_id(e.findtext(_ATOM + "id") or "")
            if not aid or self.known(f"arxiv:{aid}"):
                continue
            year = int((e.findtext(_ATOM + "published") or "0000")[:4] or 0)
            out.append(ResearchRecord("arxiv", f"arxiv:{aid}", _clean(e.findtext(_ATOM + "title")),
                                      _clean(e.findtext(_ATOM + "summary")), f"https://arxiv.org/abs/{aid}",
                                      self.arxiv_license(aid), spec.domain, "paper", year, aid))
        return out

    @staticmethod
    def _uninvert(idx: Any) -> str:
        if not isinstance(idx, dict):
            return ""
        slots = {int(pos): word for word, poss in idx.items() for pos in poss}
        return " ".join(slots[i] for i in sorted(slots))

    def _openalex(self, spec: QuerySpec, limit: int) -> List[ResearchRecord]:
        params = {"search": spec.query, "per-page": limit,
                  "filter": "open_access.is_oa:true,best_oa_location.license:cc0|cc-by|public-domain",
                  "select": "id,title,doi,publication_year,best_oa_location,abstract_inverted_index"}
        data = self.http.get_json("https://api.openalex.org/works?" + urllib.parse.urlencode(params, safe=":,|"))
        out: List[ResearchRecord] = []
        for w in (data or {}).get("results") or []:
            loc = w.get("best_oa_location") or {}
            aid = _arxiv_id(w.get("doi") or "") or _arxiv_id(loc.get("landing_page_url") or "")
            uid = f"arxiv:{aid}" if aid else f"openalex:{w.get('id', '')}"
            if uid.endswith(":") or self.known(uid):
                continue
            lic = self.arxiv_license(aid) if aid else str(loc.get("license") or "")
            out.append(ResearchRecord("openalex", uid, _clean(w.get("title")), self._uninvert(w.get("abstract_inverted_index")),
                                      str(loc.get("landing_page_url") or w.get("id") or ""), lic, spec.domain, "paper",
                                      int(w.get("publication_year") or 0), aid))
        return out

    def _semantic_scholar(self, spec: QuerySpec, limit: int) -> List[ResearchRecord]:
        params = {"query": spec.query, "limit": limit, "fields": "title,abstract,year,externalIds,openAccessPdf"}
        key = os.environ.get("S2_API_KEY")
        data = self.http.get_json("https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params, safe=","),
                                  {"x-api-key": key} if key else None)
        out: List[ResearchRecord] = []
        for p in (data or {}).get("data") or []:
            pdf = p.get("openAccessPdf") or {}
            if not pdf.get("url"):
                continue
            aid = _arxiv_id("arxiv.org/abs/" + str((p.get("externalIds") or {}).get("ArXiv") or ""))
            uid = f"arxiv:{aid}" if aid else f"s2:{p.get('paperId', '')}"
            if uid.endswith(":") or self.known(uid):
                continue
            lic = self.arxiv_license(aid) if aid else str(pdf.get("license") or "")
            out.append(ResearchRecord("semantic_scholar", uid, _clean(p.get("title")), _clean(p.get("abstract")),
                                      str(pdf["url"]), lic, spec.domain, "paper", int(p.get("year") or 0), aid))
        return out

    def _objaverse_xl(self, spec: QuerySpec, limit: int) -> List[ResearchRecord]:
        base, repo = "https://datasets-server.huggingface.co", "allenai/objaverse-xl"
        info = self.http.get_json(f"{base}/splits?" + urllib.parse.urlencode({"dataset": repo}))
        splits = [(s["config"], s["split"]) for s in (info or {}).get("splits") or [] if "config" in s and "split" in s]
        if not splits:
            return []
        rot = self.cursors.get("objaverse_xl:rot", 0)
        self.cursors["objaverse_xl:rot"] = rot + 1
        cfg_name, split = splits[rot % len(splits)]
        key = f"objaverse_xl:{cfg_name}:{split}"
        off = self.cursors.get(key, 0)
        rows = self.http.get_json(f"{base}/rows?" + urllib.parse.urlencode(
            {"dataset": repo, "config": cfg_name, "split": split, "offset": off, "length": limit}))
        if not rows:
            self.cursors[key] = 0
            return []
        self.cursors[key] = off + limit
        out: List[ResearchRecord] = []
        for item in rows.get("rows") or []:
            row = item.get("row") or {}
            fid = str(row.get("fileIdentifier") or "")
            uid = f"objaverse_xl:{_sha256(fid)[:24]}"
            if not fid or self.known(uid):
                continue
            out.append(ResearchRecord("objaverse_xl", uid, fid.rsplit("/", 1)[-1][:120],
                                      f"{row.get('source', '')} {row.get('fileType', '')}".strip(), fid,
                                      str(row.get("license") or ""), "graphics", "dataset"))
        return out

    def _amass(self, spec: QuerySpec, limit: int) -> List[ResearchRecord]:
        items: Any = []
        if self.cfg.amass_manifest is not None and self.cfg.amass_manifest.exists():
            try:
                items = json.loads(self.cfg.amass_manifest.read_text("utf-8"))
            except (OSError, ValueError):
                items = []
        if not isinstance(items, list) or not items:
            items = [_AMASS_DEFAULT]
        out: List[ResearchRecord] = []
        for it in [i for i in items if isinstance(i, dict)][:limit]:
            uid = f"amass:{it.get('id', 'catalog')}"
            if self.known(uid):
                continue
            out.append(ResearchRecord("amass", uid, str(it.get("title", ""))[:200], str(it.get("abstract", "")),
                                      str(it.get("url", "")), str(it.get("license", "")), "graphics", "dataset"))
        return out


# ----------------------------------------------------------------------------------------------------------------
# Self-evolving query planner
# ----------------------------------------------------------------------------------------------------------------
class QueryPlanner:
    """Bandit-style domain sampler whose weights and learned query terms adapt to benchmark yield."""

    def __init__(self, state: Dict[str, Any], cfg: SyncConfig) -> None:
        self.cfg = cfg
        self.weights: Dict[str, float] = state.setdefault("weights", {})
        self.terms: Dict[str, int] = state.setdefault("terms", {})
        for d in DOMAINS:
            self.weights.setdefault(d, 1.0)

    def plan(self, n: int, rng: np.random.Generator) -> List[QuerySpec]:
        names = list(DOMAINS)
        n = max(1, min(n, len(names)))
        w = np.array([self.weights[d] for d in names], dtype=np.float64)
        explore = rng.random() < self.cfg.explore_fraction
        picks = rng.choice(len(names), size=n, replace=False, p=None if explore else w / w.sum())
        learned = [t for t, _ in Counter(self.terms).most_common(8)]
        specs: List[QuerySpec] = []
        for i in picks:
            domain = names[int(i)]
            base, cat = DOMAINS[domain]
            toks = re.findall(r"[a-z]{3,}", base)
            if learned and rng.random() < 0.5:
                toks.append(learned[int(rng.integers(len(learned)))])
            toks = list(dict.fromkeys(toks))
            specs.append(QuerySpec(domain, " ".join(toks), cat, tuple(toks)))
        return specs

    def feedback(self, domain: str, yield_ratio: float) -> None:
        w = (1.0 - self.cfg.ema) * self.weights.get(domain, 1.0) + self.cfg.ema * (0.1 + 4.0 * float(yield_ratio))
        self.weights[domain] = float(np.clip(w, 0.05, 5.0))

    def learn(self, title: str) -> None:
        for tok in set(re.findall(r"[a-z]{5,}", title.lower())) - _STOP:
            self.terms[tok] = self.terms.get(tok, 0) + 1
        if len(self.terms) > 200:
            keep = dict(Counter(self.terms).most_common(100))
            self.terms.clear()
            self.terms.update(keep)


# ----------------------------------------------------------------------------------------------------------------
# Priors -> synthetic fixtures -> verifier benchmark
# ----------------------------------------------------------------------------------------------------------------
def extract_priors(rec: ResearchRecord) -> Dict[str, float]:
    """Score each prior domain in [0,1] from title/abstract keyword hits, with a source/domain floor of 0.25."""
    text = f"{rec.title} {rec.abstract}".lower()
    pri = {n: min(1.0, len(rx.findall(text)) / 3.0) for n, rx in _PRIOR_RX.items()}
    pri = {n: s for n, s in pri.items() if s > 0.0}
    floor = _SOURCE_PRIOR.get(rec.source) or _DOMAIN_PRIOR.get(rec.domain, PRIOR_ORDER[0])
    pri[floor] = max(pri.get(floor, 0.0), 0.25)
    return pri


def synth_genome(rec: ResearchRecord, priors: Dict[str, float], seed: int) -> np.ndarray:
    """Deterministic [12] genome in [0,1]: hash-seeded base shifted by 0.3*score on each prior's two genes."""
    rng = np.random.default_rng([int(rec.digest()[:16], 16), int(seed)])
    g = rng.uniform(0.2, 0.8, GENOME_DIM)
    for i, name in enumerate(PRIOR_ORDER):
        g[2 * i:2 * i + 2] += 0.3 * priors.get(name, 0.0)
    return np.clip(g, 0.0, 1.0)


@dataclass(frozen=True)
class BenchResult:
    status: str  # passed | failed | skipped | error
    tier: int
    genome: Tuple[float, ...]
    fixture_sha256: str = ""
    report_sha256: str = ""
    errors: int = 0
    warnings: int = 0
    failing_checks: Tuple[str, ...] = ()
    elapsed_s: float = 0.0
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class ClosedLoopBenchmark:
    """Builds a procedural fixture from a record's priors and gates it through noosura.verifiers.asset_verifier."""

    def __init__(self, cfg: SyncConfig) -> None:
        self.cfg = cfg

    def run(self, rec: ResearchRecord, priors: Dict[str, float]) -> BenchResult:
        t0 = time.perf_counter()
        genome = synth_genome(rec, priors, self.cfg.seed)
        gtuple = tuple(float(x) for x in genome)
        tier = 1 + min(4, sum(1 for s in priors.values() if s >= 0.34))
        try:
            from noosura.data_factory.graphics_generator import build_procedural_bundle
            from noosura.verifiers.asset_verifier import VerifierConfig, verify_asset_bundle
        except ImportError as exc:
            return BenchResult("skipped", tier, gtuple, detail=f"import_unavailable:{exc}")
        seed = int(rec.digest()[:8], 16)
        try:
            bundle = build_procedural_bundle(tier, genome, fps=self.cfg.fps, tex_res=self.cfg.fixture_tex_res,
                                             grid_res=self.cfg.fixture_grid_res, seed=seed, name=f"research_{rec.digest()[:12]}")
            vcfg = VerifierConfig(texture_resolution=self.cfg.fixture_tex_res, target_fps=self.cfg.fps, seed=seed, num_workers=1)
            report = verify_asset_bundle(bundle, vcfg)
            failing = tuple(sorted(str(getattr(c, "name", c)) for c in report.failures()))
            errors, warnings, ok = _count(report.errors), _count(report.warnings), bool(report.passed)
        except Exception as exc:  # third-party generator/verifier: any failure is a benchmark failure, never a crash
            return BenchResult("error", tier, gtuple, elapsed_s=time.perf_counter() - t0, detail=f"{type(exc).__name__}: {exc}")
        fixture = _hash_arrays(genome, getattr(bundle, "vertices", None), getattr(bundle, "faces", None))
        digest = _sha256(_canon_json({"passed": ok, "errors": errors, "warnings": warnings, "failing": failing}))
        if ok:
            self._save_fixture(fixture, genome, bundle)
        return BenchResult("passed" if ok else "failed", tier, gtuple, fixture, digest, errors, warnings, failing,
                           time.perf_counter() - t0)

    def _save_fixture(self, key: str, genome: np.ndarray, bundle: Any) -> None:
        try:
            buf = io.BytesIO()
            np.savez_compressed(buf, genome=genome, vertices=np.asarray(bundle.vertices, dtype=np.float64),
                                faces=np.asarray(bundle.faces, dtype=np.int64))
        except (TypeError, ValueError, AttributeError):
            return
        _atomic_write(self.cfg.root / "fixtures" / f"{key[:16]}.npz", buf.getvalue())


# ----------------------------------------------------------------------------------------------------------------
# SHA-256 hash-chained provenance ledger
# ----------------------------------------------------------------------------------------------------------------
class ProvenanceLedger:
    """Append-only JSONL ledger; each entry commits to its predecessor's SHA-256."""

    GENESIS = "0" * 64

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._seq, self._head = 0, self.GENESIS
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            for line in self.path.read_text("utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self._seq, self._head = int(rec["entry"]["seq"]) + 1, str(rec["sha256"])
                except (ValueError, KeyError, TypeError):
                    _LOG.error("provenance ledger %s is corrupt; verify() will report it", self.path)
                    break

    def append(self, kind: str, payload: Dict[str, Any]) -> str:
        with self._lock:
            entry = {"seq": self._seq, "ts": round(time.time(), 3), "kind": kind, "prev": self._head, "payload": payload}
            digest = _sha256(_canon_json(entry))
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps({"entry": json.loads(_canon_json(entry)), "sha256": digest}, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._seq, self._head = self._seq + 1, digest
            return digest

    def verify(self) -> Tuple[bool, int]:
        prev, n = self.GENESIS, 0
        if not self.path.exists():
            return True, 0
        for line in self.path.read_text("utf-8").splitlines():
            try:
                rec = json.loads(line)
                entry = rec["entry"]
                if entry["prev"] != prev or entry["seq"] != n or _sha256(_canon_json(entry)) != rec["sha256"]:
                    return False, n
            except (ValueError, KeyError, TypeError):
                return False, n
            prev, n = rec["sha256"], n + 1
        return True, n


# ----------------------------------------------------------------------------------------------------------------
# Atomic hot-reload
# ----------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PriorSnapshot:
    version: int = 0
    created: float = 0.0
    priors: Dict[str, float] = field(default_factory=dict)
    seed_genomes: Tuple[Tuple[float, ...], ...] = ()
    provenance: Tuple[str, ...] = ()
    sha256: str = ""

    def body(self) -> Dict[str, Any]:
        return {"version": self.version, "created": self.created, "priors": dict(self.priors),
                "seed_genomes": [list(g) for g in self.seed_genomes], "provenance": list(self.provenance)}

    def seal(self) -> "PriorSnapshot":
        return replace(self, sha256=_sha256(_canon_json(self.body())))

    def to_json(self) -> bytes:
        return json.dumps({**self.body(), "sha256": self.sha256}, indent=2, sort_keys=True).encode("utf-8")

    @classmethod
    def from_json(cls, data: bytes) -> "PriorSnapshot":
        raw = json.loads(data)
        snap = cls(int(raw["version"]), float(raw["created"]), {str(k): float(v) for k, v in raw["priors"].items()},
                   tuple(tuple(float(x) for x in g) for g in raw["seed_genomes"]), tuple(str(p) for p in raw["provenance"]),
                   str(raw["sha256"]))
        if snap.seal().sha256 != snap.sha256:
            raise ValueError("snapshot checksum mismatch")
        return snap


class HotReloader:
    """Atomically swaps the live PriorSnapshot (file + memory), notifies subscribers, rolls back on any failure."""

    ENV_PATH = "NOOSURA_PRIORS_PATH"

    def __init__(self, path: Path, modules: Sequence[str] = ()) -> None:
        self.path, self.modules = Path(path), tuple(modules)
        self._lock = threading.RLock()
        self._subs: List[Callable[[PriorSnapshot], None]] = []
        self._snap = self._load()
        os.environ[self.ENV_PATH] = str(self.path)

    @property
    def current(self) -> PriorSnapshot:
        return self._snap

    def subscribe(self, callback: Callable[[PriorSnapshot], None]) -> None:
        with self._lock:
            self._subs.append(callback)

    def _load(self) -> PriorSnapshot:
        try:
            return PriorSnapshot.from_json(self.path.read_bytes())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return PriorSnapshot().seal()

    def _notify(self, snap: PriorSnapshot) -> None:
        for cb in list(self._subs):
            cb(snap)
        for name in self.modules:
            mod = sys.modules.get(name)
            if mod is not None:
                importlib.reload(mod)

    def commit(self, new: PriorSnapshot) -> bool:
        with self._lock:
            prev = self._snap
            prev_bytes = self.path.read_bytes() if self.path.exists() else None
            try:
                _atomic_write(self.path, new.to_json())
                self._snap = new
                self._notify(new)
                return True
            except Exception as exc:  # subscriber/reload failure must never leave a half-applied state
                _LOG.error("hot-reload failed (%s: %s); rolling back to v%d", type(exc).__name__, exc, prev.version)
                self._snap = prev
                with suppress(OSError):
                    if prev_bytes is None:
                        self.path.unlink(missing_ok=True)
                    else:
                        _atomic_write(self.path, prev_bytes)
                with suppress(Exception):
                    self._notify(prev)
                return False


# ----------------------------------------------------------------------------------------------------------------
# Orchestrator / daemon
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class CycleReport:
    cycle: int = 0
    queries: List[str] = field(default_factory=list)
    fetched: int = 0
    duplicates: int = 0
    license_rejected: int = 0
    benchmarked: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    reloaded: bool = False
    snapshot_version: int = 0
    per_source: Dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ResearchSync:
    """Closed loop: discover -> license gate -> priors -> synthetic fixture -> verifier -> provenance -> atomic hot-reload."""

    def __init__(self, config: Optional[SyncConfig] = None, **overrides: Any) -> None:
        cfg = config or SyncConfig()
        self.config = replace(cfg, **overrides) if overrides else cfg
        root = self.config.root
        root.mkdir(parents=True, exist_ok=True)
        self._state_path = root / "state.json"
        self.state: Dict[str, Any] = self._load_state()
        self._seen: Dict[str, str] = self.state.setdefault("seen", {})
        self.http = HttpClient(self.config)
        self.connectors = Connectors(self.config, self.http, self.state.setdefault("cursors", {}), self._known)
        self.planner = QueryPlanner(self.state, self.config)
        self.benchmark = ClosedLoopBenchmark(self.config)
        self.ledger = ProvenanceLedger(root / "provenance.jsonl")
        self.reloader = HotReloader(root / "priors_current.json", self.config.reload_modules)
        self._cycle = int(self.state.get("cycle", 0))
        self._cycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- state -------------------------------------------------------------------------------------------------
    def _load_state(self) -> Dict[str, Any]:
        try:
            data = json.loads(self._state_path.read_text("utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_state(self) -> None:
        while len(self._seen) > self.config.seen_cap:
            del self._seen[next(iter(self._seen))]
        self.state["cycle"] = self._cycle
        _atomic_write(self._state_path, _canon_json(self.state).encode("utf-8"))

    def _known(self, uid: str) -> bool:
        return uid in self._seen

    # -- public API --------------------------------------------------------------------------------------------
    def current_priors(self) -> PriorSnapshot:
        return self.reloader.current

    def subscribe(self, callback: Callable[[PriorSnapshot], None]) -> None:
        self.reloader.subscribe(callback)

    def verify_ledger(self) -> Tuple[bool, int]:
        return self.ledger.verify()

    def run_cycle(self) -> CycleReport:
        with self._cycle_lock:
            t0 = time.perf_counter()
            self._cycle += 1
            rep = CycleReport(cycle=self._cycle)
            rng = np.random.default_rng([self.config.seed, self._cycle])
            specs = self.planner.plan(self.config.queries_per_cycle, rng)
            rep.queries = [f"{s.domain}:{s.query}" for s in specs]
            wins: List[Tuple[Dict[str, float], BenchResult]] = []
            fetched_d: Counter[str] = Counter()
            passed_d: Counter[str] = Counter()
            for rec in self._collect(specs, rep):
                fetched_d[rec.domain] += 1
                outcome = self._process(rec, rep)
                if outcome is not None:
                    wins.append(outcome)
                    passed_d[rec.domain] += 1
            for domain, n in fetched_d.items():
                self.planner.feedback(domain, passed_d[domain] / n)
            if wins:
                snap = self._build_snapshot(wins)
                rep.reloaded = self.reloader.commit(snap)
                self.ledger.append("hot_reload", {"version": snap.version, "snapshot_sha256": snap.sha256,
                                                  "committed": rep.reloaded, "fixtures": [r.fixture_sha256 for _, r in wins]})
            rep.snapshot_version = self.reloader.current.version
            rep.elapsed_s = time.perf_counter() - t0
            self._save_state()
            return rep

    def start_daemon(self) -> threading.Thread:
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop.clear()
        self._thread = threading.Thread(target=self.run_forever, name="noosura-research-sync", daemon=True)
        self._thread.start()
        return self._thread

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def run_forever(self, max_cycles: Optional[int] = None) -> None:
        done = 0
        while not self._stop.is_set():
            try:
                self.run_cycle()
            except Exception:  # daemon must survive any single-cycle failure
                _LOG.exception("research sync cycle failed")
            done += 1
            if max_cycles is not None and done >= max_cycles:
                break
            self._stop.wait(self.config.interval_s)

    # -- internals ---------------------------------------------------------------------------------------------
    def _collect(self, specs: List[QuerySpec], rep: CycleReport) -> List[ResearchRecord]:
        sources = self.config.sources
        jobs = [(s, spec) for spec in specs for s in sources if s not in _DATASET_SOURCES]
        jobs += [(s, specs[0]) for s in sources if s in _DATASET_SOURCES and specs]
        out: List[ResearchRecord] = []
        uids: set[str] = set()
        for src, spec in jobs:
            try:
                recs = self.connectors.fetch(src, spec, self.config.max_per_query)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                _LOG.warning("connector %s failed: %s: %s", src, type(exc).__name__, exc)
                continue
            for r in recs:
                if r.uid in uids:
                    rep.duplicates += 1
                    continue
                uids.add(r.uid)
                out.append(r)
                rep.per_source[src] = rep.per_source.get(src, 0) + 1
        rep.fetched = len(out)
        return out

    def _process(self, rec: ResearchRecord, rep: CycleReport) -> Optional[Tuple[Dict[str, float], BenchResult]]:
        digest = rec.digest()
        ok, verdict = LicenseGate.check(rec.license_raw, source=rec.source)
        self.ledger.append("license", {"uid": rec.uid, "source": rec.source, "record_sha256": digest, "url": rec.url,
                                       "license_raw": rec.license_raw, "accepted": ok, "verdict": verdict})
        if not ok:
            rep.license_rejected += 1
            if rec.license_raw.strip():  # unknown license may be a transient lookup failure: retry next cycle
                self._seen[rec.uid] = digest[:16]
            return None
        priors = extract_priors(rec)
        res = self.benchmark.run(rec, priors)
        rep.benchmarked += 1
        self.ledger.append("benchmark", {"uid": rec.uid, "record_sha256": digest, "license": verdict, "priors": priors,
                                         "status": res.status, "tier": res.tier, "fixture_sha256": res.fixture_sha256,
                                         "report_sha256": res.report_sha256, "errors": res.errors, "warnings": res.warnings,
                                         "failing": list(res.failing_checks), "detail": res.detail[:200]})
        if res.status == "skipped":
            rep.skipped += 1
            return None
        self._seen[rec.uid] = digest[:16]
        if res.passed:
            rep.passed += 1
            self.planner.learn(rec.title)
            return priors, res
        rep.failed += 1
        return None

    def _build_snapshot(self, wins: List[Tuple[Dict[str, float], BenchResult]]) -> PriorSnapshot:
        prev, ema = self.reloader.current, self.config.ema
        merged = dict(prev.priors)
        for name in PRIOR_ORDER:
            scores = [p[name] for p, _ in wins if name in p]
            if scores:
                merged[name] = round((1.0 - ema) * merged.get(name, 0.0) + ema * float(np.mean(scores)), 6)
        genomes = (prev.seed_genomes + tuple(tuple(round(g, 6) for g in r.genome) for _, r in wins))[-self.config.max_seed_genomes:]
        prov = (prev.provenance + tuple(r.fixture_sha256 for _, r in wins))[-256:]
        return PriorSnapshot(prev.version + 1, time.time(), merged, genomes, prov).seal()


def sync_once(**overrides: Any) -> CycleReport:
    """Run a single research-sync cycle with config overrides and return its report."""
    return ResearchSync(**overrides).run_cycle()
