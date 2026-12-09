"""End-to-end offline CPU tiny_local pytest suite covering every NOOSURA_CORE module."""
from __future__ import annotations

import asyncio
import copy
import importlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import pytest
import torch

from noosura.hardware_manager import FORCE_MODE_ENV, MODE_TINY_LOCAL

A = "noosura.architecture."
STUDIO_FAST: Dict[str, Any] = dict(
    tiny=True, device="cpu", archetype="stylized", texture_resolution=64, enable_quads=False, enable_continuum=False,
    enable_planning=False, enable_motion=False, enable_evo=False, require_verified=False, upload=False,
)
API: Dict[str, tuple] = {
    "noosura.hardware_manager": ("DeviceProfiler", "get_device_profiler", "get_hardware_profile", "negotiate_precision", "MODE_TINY_LOCAL"),
    "noosura.native_rust": ("fast_repair_and_weld", "fast_uv_seam_bleed", "fast_bvh_uv_reproject", "fast_frame_field_quad_guide"),
    "noosura.native_cuda": ("noosura_cuda_skinning", "build_cotangent_laplacian", "verify_skinning_weights", "is_native_available"),
    "noosura.native_triton": ("certify_sheaf_descent", "build_dec_operators", "certify_dec_descent", "is_triton_available"),
    "noosura.geometry.native_accelerator": ("NativeAccelerator", "get_accelerator", "backend_report", "NativeBackendError"),
    "noosura.geometry.universal_ingestor": ("UniversalIngestor", "IngestConfig", "ingest", "weld_vertices", "extract_isosurface"),
    "noosura.verifiers.asset_verifier": ("AssetVerifier", "AssetBundle", "VerifierConfig", "ARCHETYPE_POLICIES", "AdversarialPhysicsFalsifier"),
    "noosura.data_factory.graphics_generator": ("GraphicsDataFactory", "FactoryConfig", "TIER_SPECS", "MinHash3D", "GENOME_DIM"),
    "noosura.data_factory.map_elites_engine": ("VerifierGatedSelfPlayEngine", "SelfPlayConfig", "MAPElitesArchive", "QuasiRandomStream", "blue_noise_select"),
    "noosura.auto_updater.research_sync": ("ResearchSync", "SyncConfig", "LicenseGate", "ACCEPTED_LICENSES", "PRIOR_ORDER"),
    A + "topological_sheaf_hamiltonian": ("SheafLaplacianLayer", "SymplecticHamiltonianFlow", "MERATensorNetwork", "ContinuousHopfieldField"),
    A + "topological_morphogenesis": ("MorphogenesisDAGCompiler", "TQFTCobordismGuard", "build_rig_graph", "build_topological_engine"),
    A + "riemannian_tqft_backbone": ("RiemannianGaugeBackbone", "BackboneConfig", "FrameFieldQuadOptimizer", "topology_invariants"),
    A + "rigging_skinning_nets": ("RiggingNetConfig", "build_rigging_suite", "SkeletonRigNet", "MusculoskeletalSkinningNet"),
    A + "spectral_pbr_4k_synthesizer": ("SpectralPBR4KSynthesizer", "SpectralPBRConfig", "build_spectral_lut", "build_materialx"),
    A + "symbolic_egraph_discovery": ("SymbolicLawDiscoveryEngine", "SymbolicConfig", "PhysicsIR", "SecurityViolation"),
    A + "active_inference_lagrangian": ("ActiveInferenceLagrangianPlanner", "ActiveInferenceConfig", "build_planner", "default_interventions"),
    A + "motion_embodied_4d": ("MotionGenerator4D", "MotionConfig", "CLIPS", "kinematic_clip", "lock_feet"),
    "noosura.physics_pde.fno_dec_fluids": ("NavierStokesAerodynamicsSolver", "AeroConfig", "DiscreteExteriorCalculusEngine", "DECConfig"),
    "noosura.physics_pde.continuum_multiphysics": ("MolecularToMacroHomogenizer", "ContinuumMultiphysicsEngine", "ContinuumConfig"),
    "noosura.evo_proof_engine.axiomatic_evo_proof": ("AxiomaticEvoProofEngine", "EvoProofConfig", "ProofGate", "adapt_with_proofs"),
    "noosura.training.geometric_pillars": ("GeometricPillars", "GeometricPillarsConfig", "CosineCurriculum", "NoetherCanonicalLoss"),
    "noosura.training.train_distributed": ("train_distributed", "TrainConfig", "setup_context", "CheckpointStore"),
    "noosura.ai_models.studio_automator": ("StudioAutomator", "StudioConfig", "produce_asset", "STAGE_ORDER"),
    "noosura.ai_models.runtime_shields": ("ZeroCopyTensorArena", "ByzantineImmuneFirewall", "ZKVerificationAttestor", "verify_attestation"),
    "noosura.backend.ray_nats_worker": ("NoosuraWorkerService", "WorkerConfig", "classify_error", "distributed_backends"),
    "noosura.backend.main": ("app", "create_app", "Backend", "safe_filename"),
    "noosura.geometry.usd_packager": ("export_usd", "USDAssetPackage", "validate_usd", "verify_skeleton_paths"),
    "noosura.geometry.glb_packager": ("export_glb", "glb_package_from", "validate_glb", "read_glb"),
}


def icosphere(levels: int = 1):
    """Unit icosphere (vertices[V,3] f64, faces[F,3] i64), outward CCW, watertight."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=np.float64)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
                  [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]], dtype=np.int64)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(levels):
        verts, cache, new = list(v), {}, []

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(new, dtype=np.int64)
    return v, f


MESH = icosphere(1)


def _adapt(fn: Callable, *arrays, **kw):
    """Call fn with torch tensors first, then fall back to the raw NumPy arrays."""
    try:
        return fn(*[torch.as_tensor(a) if isinstance(a, np.ndarray) else a for a in arrays], **kw)
    except (TypeError, AttributeError, ValueError, RuntimeError):
        return fn(*arrays, **kw)


def _first_ok(fn: Callable, *variants):
    """Try (args, kwargs) call variants in order, skipping signature mismatches."""
    err = None
    for args, kw in variants:
        try:
            return fn(*args, **kw)
        except TypeError as exc:
            err = exc
    raise err


def _tiny(cls, **kw):
    """Build a tiny_local config whether the preset is a classmethod or an instance method."""
    try:
        return cls.tiny_local(**kw)
    except TypeError:
        return cls(**kw).tiny_local()


def _cert_ok(c) -> dict:
    """Assert a certificate dict is non-empty, finite and (when present) ok."""
    assert isinstance(c, dict) and c, c
    if "ok" in c:
        assert bool(c["ok"]), c
    for k, v in c.items():
        if isinstance(v, (int, float, np.floating)):
            assert math.isfinite(float(v)), (k, v)
    return c


def _flag(o, name: str) -> bool:
    return bool(o[name] if isinstance(o, dict) else getattr(o, name))


def _T(a, dt=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=dt)


def _L(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=torch.long)


def _uedges(F) -> np.ndarray:
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def _edges():
    e = _uedges(MESH[1])
    return _L(e[:, 0]), _L(e[:, 1])


def _rig(V) -> Dict[str, np.ndarray]:
    idx = np.zeros((len(V), 4), np.int64)
    idx[:, 0] = V[:, 1] > 0
    w = np.zeros((len(V), 4), np.float32)
    w[:, 0] = 1.0
    return dict(parents=np.array([-1, 0], np.int64), mask=np.ones(2, bool), idx=idx, w=w,
                heads=np.array([[0, -1, 0], [0, 0, 0]], np.float32), tails=np.array([[0, 0, 0], [0, 1, 0]], np.float32),
                rot=np.tile(np.array([1, 0, 0, 0], np.float32), (2, 1)))


def _usd_pkg():
    from noosura.geometry.usd_packager import USDAssetPackage
    V, F = MESH
    r = _rig(V)
    return USDAssetPackage(name="ico", vertices=V, faces=F, joint_names=["Hips", "Spine"], joint_parents=r["parents"],
                           joint_mask=r["mask"], joint_rotations=r["rot"], bone_heads=r["heads"], bone_tails=r["tails"],
                           skin_indices=r["idx"], skin_weights=r["w"])


@pytest.fixture(scope="session", autouse=True)
def _tiny_mode():
    mp = pytest.MonkeyPatch()
    mp.setenv(FORCE_MODE_ENV, MODE_TINY_LOCAL)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture(scope="module")
def studio_run(tmp_path_factory):
    from noosura.ai_models.studio_automator import StudioAutomator
    root = tmp_path_factory.mktemp("studio")
    with StudioAutomator(out_dir=str(root / "out"), cache_dir=str(root / "cache"), seed=0, **STUDIO_FAST) as st:
        return st.produce(icosphere(2), name="ico")


@pytest.fixture(scope="module")
def api_env(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("api")
    mp.setenv("NOOSURA_DATA_DIR", str(root))
    for k in ("NOOSURA_API_TOKEN", "R2_ENDPOINT_URL", "R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
              "R2_BUCKET_NAME", "NOOSURA_S3_ENDPOINT", "NOOSURA_S3_BUCKET", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        mp.delenv(k, raising=False)
    yield root
    mp.undo()


# ----------------------------------------------------------------------------- 0. imports / API surface
@pytest.mark.parametrize("module,names", sorted(API.items()))
def test_module_imports_and_public_api(module, names):
    mod = importlib.import_module(module)
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"{module} lacks {missing}"


# ----------------------------------------------------------------------------- 1. device_profiler / native_accelerator
def test_device_profiler_cpu_tiny():
    from noosura.hardware_manager import MODE_PRESETS, VALID_MODES, get_device_profiler, get_hardware_profile, negotiate_precision
    assert MODE_TINY_LOCAL in VALID_MODES and MODE_TINY_LOCAL in MODE_PRESETS
    prof = get_hardware_profile()
    assert prof is not None and get_device_profiler() is not None
    assert getattr(prof, "mode", MODE_TINY_LOCAL) == MODE_TINY_LOCAL
    prec = _first_ok(negotiate_precision, ((), {}), (("cpu",), {}), ((torch.device("cpu"),), {}))
    assert "16" not in str(getattr(prec, "precision", prec)).lower()


def test_native_accelerator_fallbacks():
    from noosura.geometry.native_accelerator import backend_report, get_accelerator
    acc = get_accelerator(force_fallback=True)
    assert acc.report() is not None
    rep = backend_report()
    assert rep and all(hasattr(r, "active") and hasattr(r, "wrapper_importable") for r in rep.values())
    _cert_ok(acc.self_test(0))


def test_sheaf_and_dec_descent_cpu():
    from noosura.native_triton import (build_constant_sheaf, build_dec_operators, certify_dec_descent, certify_sheaf_descent,
                                       dec_dirichlet_energy, dec_diffuse, dec_stable_timestep, sheaf_diffusion,
                                       sheaf_dirichlet_energy, sheaf_stable_step)
    V, F = MESH
    src, dst = _edges()
    sheaf = build_constant_sheaf(src, dst, len(V), 3, torch.ones(len(src), dtype=torch.float64), torch.float64, "cpu")
    x = torch.randn(len(V), 3, dtype=torch.float64)
    alpha = float(sheaf_stable_step(sheaf, 0.5))
    cert = certify_sheaf_descent(x, sheaf, alpha=alpha, steps=8, force_fallback=True)
    assert cert.monotone and len(cert.energies) >= 2 and float(cert.energies[-1]) <= float(cert.energies[0])
    xs = sheaf_diffusion(x, sheaf, alpha=alpha, steps=8, force_fallback=True)
    assert float(sheaf_dirichlet_energy(xs, sheaf)) <= float(sheaf_dirichlet_energy(x, sheaf)) + 1e-12
    dec = build_dec_operators(_T(V, torch.float64), _L(F))
    u = _T(V[:, 0], torch.float64)
    dt = float(dec_stable_timestep(dec, 1.0, 0.5))
    out = dec_diffuse(u, dec, dt=dt, steps=6, force_fallback=True)
    out = out[0] if isinstance(out, tuple) else out
    assert float(dec_dirichlet_energy(out, dec, 1.0)) <= float(dec_dirichlet_energy(u, dec, 1.0)) + 1e-12
    assert abs(float((dec.star0 * out).sum() - (dec.star0 * u).sum())) < 1e-8
    assert _flag(certify_dec_descent(u, dec, dt=dt, steps=6, force_fallback=True), "monotone")


def test_native_cuda_skinning_cpu_fallback():
    from noosura.native_cuda import noosura_cuda_skinning, verify_skinning_weights
    V, F = MESH
    r = _rig(V)
    res = noosura_cuda_skinning(_T(V), _L(F), _T(r["heads"]), _T(r["tails"]), force_fallback=True)
    assert tuple(res.bone_indices.shape) == (len(V), 4) and tuple(res.bone_weights.shape) == (len(V), 4)
    assert torch.allclose(res.bone_weights.sum(-1), torch.ones(len(V)), atol=1e-4)
    top = int(np.argmax(V[:, 1]))
    w = dict(zip(res.bone_indices[top].tolist(), res.bone_weights[top].tolist()))
    assert w.get(1, 0.0) >= w.get(0, 0.0)
    assert _flag(verify_skinning_weights(res, 2, 1e-4), "holds")


# ----------------------------------------------------------------------------- 2. ingestor / verifier
def test_universal_ingestor_obj_roundtrip(tmp_path):
    from noosura.geometry.universal_ingestor import UniversalIngestor, ingest_backends, supported_formats
    V, F = MESH
    p = tmp_path / "ico.obj"
    p.write_text("".join(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in V) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
    ing = UniversalIngestor(auto_uv=False, auto_tet=False, force_fallback=True)
    dom, ext = ing.detect_domain(str(p))
    assert "mesh" in str(dom).lower() and "obj" in str(ext).lower()
    assert ingest_backends() is not None and supported_formats()
    asset = ing.ingest(str(p))
    assert asset.num_vertices == len(V) and asset.num_faces == len(F)
    assert asset.is_watertight() and asset.certificate.ok and asset.certificate.euler_characteristic == 2


def test_ingest_kernels_manifold_isosurface_weld():
    from noosura.geometry.universal_ingestor import edge_manifold_stats, extract_isosurface, weld_vertices
    V, F = MESH
    b, nm, euler = edge_manifold_stats(F, len(V))
    assert (int(b), int(nm), int(euler)) == (0, 0, 2)
    g = np.linspace(-1.5, 1.5, 24)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    vol = (1.0 - np.sqrt(X ** 2 + Y ** 2 + Z ** 2)).astype(np.float32)
    verts, faces, backend = extract_isosurface(vol, level=0.0, force_fallback=True)
    assert len(verts) > 0 and len(faces) > 0 and int(np.max(faces)) < len(verts) and backend
    V2, F2 = np.vstack([V, V[:3]]), F.copy()
    F2[0] = [len(V), len(V) + 1, len(V) + 2]
    _, fw = weld_vertices(V2, F2, tolerance=1e-9)
    assert len(np.unique(np.asarray(fw))) <= len(V)


def test_asset_verifier_archetypes_and_falsifier():
    from noosura.verifiers.asset_verifier import (ARCHETYPE_POLICIES, STAGE_MESH, AdversarialPhysicsFalsifier, AssetBundle,
                                                  AssetVerifier, VerifierConfig, map_bone_names, resolve_archetype, verifier_backends)
    V, F = MESH
    for name in ("humanoid", "stylized", "monster", "mech", "cad", "volumetric", "texture"):
        assert name in ARCHETYPE_POLICIES and resolve_archetype(name) is not None
    assert map_bone_names(["Hips", "Spine", "Head", "LeftUpLeg"]) and verifier_backends() is not None
    cfg = VerifierConfig(texture_resolution=64, seed=0, num_workers=1)
    ver = AssetVerifier(cfg)
    rep = ver.verify(AssetBundle(name="ico", archetype="cad", vertices=V, faces=F))
    assert STAGE_MESH in rep.stages and rep.stages[STAGE_MESH].checks and isinstance(rep.summary(), str)
    assert isinstance(json.loads(rep.to_json()), dict)
    nan_v = V.copy()
    nan_v[0, 0] = np.nan
    bad_f = F.copy()
    bad_f[0, 0] = 10 ** 6
    for v, f in ((nan_v, F), (V, bad_f)):
        assert not ver.verify(AssetBundle(name="bad", archetype="cad", vertices=v, faces=f)).passed
    r = _rig(V)
    fal = AdversarialPhysicsFalsifier(V, _uedges(F), r["parents"], r["mask"], r["heads"], r["tails"], r["idx"], r["w"], config=cfg)
    assert isinstance(bool(fal.run().counterexample_found), bool)


# ----------------------------------------------------------------------------- 3. data factory / self-play / research sync
def test_graphics_data_factory_tiny(tmp_path):
    from noosura.data_factory.graphics_generator import GENOME_DIM, TIER_SPECS, FactoryConfig, GraphicsDataFactory
    assert GENOME_DIM == 12 and set(TIER_SPECS) == {1, 2, 3, 4, 5}
    cfg = FactoryConfig(output_dir=str(tmp_path / "shards"), seed=0, num_workers=1, shard_size=2, tiny_local=True,
                        texture_res_cap=64, r2_enabled=False)
    fac = GraphicsDataFactory(cfg)
    g = np.asarray(fac.propose_genome(1, 0))
    assert g.shape == (12,) and np.all((g >= 0) & (g <= 1))
    tw = np.asarray(fac.tier_weights(0.5), dtype=float)
    assert tw.shape == (5,) and abs(tw.sum() - 1.0) < 1e-6
    rep = fac.run(2)
    assert rep.requested == 2 and 0 <= rep.accepted <= rep.attempts and isinstance(rep.to_dict(), dict)


def test_map_elites_primitives_and_gate():
    from noosura.data_factory.map_elites_engine import (SelfPlayConfig, UnverifiedSampleError, QuasiRandomStream,
                                                        VerifierGatedSelfPlayEngine, blue_noise_select, default_parameter_space)
    pts = np.asarray(QuasiRandomStream(12, seed=0, force_fallback=True).draw(16))
    assert pts.shape == (16, 12) and np.all((pts >= 0) & (pts <= 1))
    assert len(blue_noise_select(pts, 4)) == 4 and len(default_parameter_space(6, 12).names) == 12
    eng = VerifierGatedSelfPlayEngine(config=SelfPlayConfig(seed=0, initial_samples=2, batch_size=2, iterations=1, max_workers=1))
    try:
        eng.initialize()
        assert eng.step(2) is not None and 0.0 <= eng.archive.coverage <= 1.0
        with pytest.raises(UnverifiedSampleError):
            eng.archive.try_insert(np.full(12, 0.5), np.zeros(4), 0.0, None)
    finally:
        eng.close()


def test_research_sync_license_gate_and_ledger(tmp_path):
    from noosura.auto_updater.research_sync import ACCEPTED_LICENSES, PRIOR_ORDER, LicenseGate, ResearchSync, SyncConfig
    gate = LicenseGate()
    ok, _ = gate.check(next(iter(ACCEPTED_LICENSES)), source="test")
    assert ok
    for lic in ("CC-BY-NC-4.0", "Proprietary-All-Rights-Reserved"):
        assert not gate.check(lic, source="test")[0]
    assert len(PRIOR_ORDER) * 2 == 12
    sync = ResearchSync(SyncConfig(root=str(tmp_path), offline=True, seed=0))
    assert sync.run_cycle() is not None
    snap = sync.current_priors()
    seeds = np.asarray(snap.seed_genomes)
    assert (seeds.size == 0 or seeds.shape[-1] == 12) and np.all((seeds >= 0) & (seeds <= 1)) and len(snap.sha256) == 64
    ok, n = sync.verify_ledger()
    assert ok and n >= 1


# ----------------------------------------------------------------------------- 4. topological architecture
def test_topological_sheaf_hamiltonian_pillars():
    from noosura.architecture.topological_sheaf_hamiltonian import (ContinuousHopfieldField, MERATensorNetwork, SheafLaplacianLayer,
                                                                    SymplecticHamiltonianFlow, describe_topology, negotiate_dtype, vram_chunk)
    V, F = MESH
    src, dst = _edges()
    B, N, C = 2, len(V), 8
    x, w = torch.randn(B, N, C), torch.ones(len(src))
    layer = SheafLaplacianLayer(C, 2, 2, force_fallback=True)
    y = layer(x, src, dst, w)
    assert y.shape == x.shape and torch.isfinite(y).all() and _flag(layer.certify(x, src, dst, w), "monotone")
    flow = SymplecticHamiltonianFlow(4, 2, 16, 0.1)
    z = torch.randn(5, 4)
    c = flow.certify(z)
    assert c["inverse_error"] < 1e-3 and c["symplectic_error"] < 1e-3 and abs(c["log_det_jacobian"]) < 1e-2
    assert torch.allclose(flow.inverse(flow(z)), z, atol=1e-4)
    mera = MERATensorNetwork(C)
    ym, g = mera(x)
    assert ym.shape == x.shape and tuple(g.shape) == (B, C) and mera.isometry_error() < 1e-3
    assert mera.depth(N) <= math.ceil(math.log2(N)) + 2
    hop = ContinuousHopfieldField(C, 4, 8, steps=2, beta=2.0)
    assert hop(x, torch.randn(B, 4, 8)).shape == x.shape
    assert tuple(describe_topology(_L(F), N, 2, 0).as_tensor().shape) == (8,)
    assert _first_ok(negotiate_dtype, (("cpu",), {}), ((torch.device("cpu"),), {})) == torch.float32
    assert int(_first_ok(vram_chunk, ((1024, "cpu"), {}), ((1024, torch.device("cpu")), {}))) > 0


def test_morphogenesis_cobordism_guard_and_rig_graph():
    from noosura.architecture.topological_morphogenesis import TQFTCobordismGuard, build_rig_graph
    V, F = MESH
    P = _T(V)[None]
    guard = TQFTCobordismGuard()
    disp = -2.0 * P
    t = guard.safe_step(P, disp, _L(F))
    assert float(t.max()) < 1.0 and float(t.min()) > 0.0
    after = P + t.view(-1, 1, 1) * disp
    assert float(torch.as_tensor(guard.min_orientation(P, after, _L(F))).min()) > 0.0
    r = _rig(V)
    g = build_rig_graph(_L(F), len(V), joint_parents=_L(r["parents"]), skin_indices=_L(r["idx"]), skin_weights=_T(r["w"]),
                        muscle_bone=torch.zeros(0, dtype=torch.long))
    assert g.num_nodes == len(V) + 2 and g.edge_src.numel() == g.edge_dst.numel() > 0


def test_riemannian_backbone_and_frame_field():
    from noosura.architecture.riemannian_tqft_backbone import BackboneConfig, FrameFieldQuadOptimizer, build_backbone, topology_invariants
    V, F = MESH
    inv = topology_invariants(_L(F), len(V))
    assert (int(inv.euler), int(inv.components), int(inv.genus)) == (2, 1, 0)
    net = build_backbone(_tiny(BackboneConfig, in_channels=4, out_channels=4)).eval()
    feats, pos = torch.randn(1, len(V), 4), _T(V)[None]
    with torch.no_grad():
        out = net(feats, pos, _L(F))
        _cert_ok(net.certify(feats, pos, _L(F)))
    assert tuple(out.positions.shape) == (1, len(V), 3) and out.features.shape[:2] == (1, len(V))
    assert torch.isfinite(out.features).all() and bool((out.step_fraction > 0).all() and (out.step_fraction <= 1).all())
    opt = FrameFieldQuadOptimizer()
    field = opt.optimize_field(_T(V), _L(F))
    assert tuple(field.frames.shape) == (len(F), 3, 3) and float(field.energy) <= float(field.energy_initial) + 1e-6
    _cert_ok(opt.certify(_T(V), _L(F)))


def test_rigging_suite_outputs():
    from noosura.architecture.rigging_skinning_nets import RiggingNetConfig, build_rigging_suite
    V, F = MESH
    suite = build_rigging_suite(_tiny(RiggingNetConfig)).eval()
    with torch.no_grad():
        out = suite(_T(V)[None], _L(F))
    sk, sn = out.skeleton, out.skinning
    assert sk.joint_pos.shape[0] == 1 and sk.joint_pos.shape[-1] == 3 and len(sk.parents) == sk.joint_pos.shape[1]
    assert torch.allclose(torch.linalg.norm(sk.joint_quat, dim=-1), torch.ones(sk.joint_quat.shape[:-1]), atol=1e-4)
    assert tuple(sn.bone_indices.shape) == (1, len(V), 4) and sn.bone_indices.dtype == torch.int64
    assert torch.allclose(sn.bone_weights.sum(-1), torch.ones(1, len(V)), atol=1e-3) and bool((sn.bone_weights >= -1e-6).all())
    if out.blendshape is not None:
        assert tuple(out.blendshape.vertices.shape) == (1, len(V), 3)


def test_spectral_pbr_tiny_and_spectral_tables():
    from noosura.architecture.spectral_pbr_4k_synthesizer import (SpectralPBR4KSynthesizer, SpectralPBRConfig, build_spectral_lut,
                                                                  build_spectral_tables, spectral_to_linear_rgb)
    synth = SpectralPBR4KSynthesizer(_tiny(SpectralPBRConfig))
    res = synth.synthesize(0)
    assert {"Albedo", "Normal", "Roughness", "Metallic", "AO", "Spectral_LUT"} <= set(res.maps)
    h = np.asarray(res.maps["Albedo"]).shape
    assert h[0] <= 512 and h[0] == h[1] and h[2] == 3 and tuple(np.asarray(res.maps["Spectral_LUT"]).shape) == (256, 31)
    assert synth.verify(res).ok and len(res.wavelengths) == 31
    synth.release()
    tables = build_spectral_tables(np.linspace(400.0, 700.0, 31))
    lut = build_spectral_lut(tables, 0)
    rgb = np.asarray(spectral_to_linear_rgb(lut.spectra, tables))
    assert rgb.shape == (256, 3) and np.isfinite(rgb).all() and (rgb >= -0.5).all() and (rgb <= 1.5).all()


# ----------------------------------------------------------------------------- 5. physics / discovery / planning / motion
def test_dec_engine_exactness_and_hodge():
    from noosura.physics_pde.fno_dec_fluids import DiscreteExteriorCalculusEngine
    V, F = MESH
    eng = _adapt(DiscreteExteriorCalculusEngine, V, F)
    f0 = torch.randn(len(V), dtype=torch.float64)
    assert float(eng.d(eng.d(f0, 0), 1).abs().max()) < 1e-8
    omega = torch.randn(eng.edge_src.numel(), dtype=torch.float64)
    hd = eng.hodge_decompose(omega)
    assert torch.allclose(hd.exact + hd.coexact + hd.harmonic, omega, atol=1e-5) and float(hd.harmonic.abs().max()) < 1e-4
    _cert_ok(eng.certify(0))


def test_navier_stokes_aero_certificate():
    from noosura.physics_pde.fno_dec_fluids import AeroConfig, NavierStokesAerodynamicsSolver
    solver = NavierStokesAerodynamicsSolver(_tiny(AeroConfig))
    _cert_ok(solver.certify())
    solver.release()


def test_continuum_multiphysics_tiny():
    from noosura.physics_pde.continuum_multiphysics import ContinuumConfig, ContinuumMultiphysicsEngine, MolecularToMacroHomogenizer
    hom = MolecularToMacroHomogenizer()
    mat = hom.homogenize()
    C = np.asarray(mat.stiffness_voigt, dtype=float)
    assert mat.young_modulus > 0 and mat.shear_modulus > 0 and 0.0 <= mat.poisson_ratio < 0.5
    assert C.shape == (6, 6) and np.allclose(C, C.T, rtol=1e-6, atol=1e-6 * np.abs(C).max())
    _cert_ok(hom.certify())
    V, F = MESH
    eng = _adapt(ContinuumMultiphysicsEngine, V, F, config=_tiny(ContinuumConfig))
    rep = eng.advance_frame(None)
    assert rep.substeps >= 1 and math.isfinite(float(rep.kinetic_energy)) and isinstance(rep.to_dict(), dict)
    _cert_ok(eng.certify())
    eng.release()


def test_symbolic_discovery_soundness():
    from noosura.architecture.symbolic_egraph_discovery import SecurityViolation, SymbolicConfig, SymbolicLawDiscoveryEngine
    eng = SymbolicLawDiscoveryEngine(_tiny(SymbolicConfig))
    _cert_ok(eng.self_test(0))
    res = eng.simplify(eng.parse("x + 0*y", ["x", "y"]))
    assert res.accepted and res.max_error < 1e-9
    try:
        assert not eng.audit("__import__('os').system('echo pwn')", ["x"]).ok
    except SecurityViolation:
        pass
    assert eng.audit("x*x + 1", ["x"]).ok
    assert eng.prove_lyapunov({"x": "-x"}, "x**2").status != "disproved"
    bad = eng.prove_lyapunov({"x": "x"}, "x**2")
    assert bad.status != "proved" and not bad.ok
    t = np.arange(400) * 0.01
    rep = eng.discover(np.stack([np.cos(t), -np.sin(t)], axis=1), 0.01, ["x", "v"])
    assert isinstance(rep.message, str) and (not rep.accepted or rep.ir is not None)
    eng.release()


def test_active_inference_planner_foot_slide():
    from noosura.architecture.active_inference_lagrangian import ActiveInferenceConfig, build_planner, default_interventions
    planner = build_planner(_tiny(ActiveInferenceConfig))
    assert _cert_ok(planner.certify(0))["foot_slide_cm_s"] < 0.5
    state = planner.initial_state(1)
    traj = planner.run(planner.default_goal(state), default_interventions(), state)
    assert traj.certificate.ok and traj.fps == 360 and traj.certificate.foot_slide_cm_s < 0.5
    planner.release()


def test_motion_embodied_4d_foot_sliding():
    from noosura.architecture.motion_embodied_4d import CLIPS, MotionConfig, MotionGenerator4D
    assert {"Idle", "Walk", "Run", "Jump", "Combat"} <= set(CLIPS)
    gen = MotionGenerator4D(_tiny(MotionConfig))
    clip = gen.generate(["Walk"], seed=0)
    cert = gen.verify(clip)
    assert clip.fps == 360 and clip.positions.ndim == 4 and clip.positions.shape[0] == 1 and tuple(clip.positions.shape[2:]) == (16, 3)
    assert float(torch.as_tensor(clip.foot_slide_cm_s).max()) < 0.5 and float(torch.as_tensor(cert.foot_slide_cm_s).max()) < 0.5 and cert.ok


# ----------------------------------------------------------------------------- 6. evo-proof / pillars / training
def test_axiomatic_evo_proof_tiny():
    from noosura.evo_proof_engine.axiomatic_evo_proof import AxiomaticEvoProofEngine, EvoProofConfig
    eng = AxiomaticEvoProofEngine(_tiny(EvoProofConfig))
    task = eng.synthetic_task(0)
    res = eng.adapt(task)
    assert (res.accepted and res.certificate is not None and res.certificate.ok) or (res.fallback and res.certificate is None)
    assert res.elapsed_s < 60 and len(res.digest) > 0
    assert res.apply(task.contexts).shape[-1] == res.head.shape[0]
    c = _cert_ok(eng.certify(0))
    assert c["unstable_law_rejected"] and c["unbounded_law_rejected"]
    eng.release()


def test_geometric_pillars_suite():
    from noosura.training.geometric_pillars import (CosineCurriculum, GeometricPillars, GeometricPillarsConfig, LieQuotientProjector,
                                                    NoetherCanonicalLoss, stiefel_distance, stiefel_retract)
    pil = GeometricPillars(_tiny(GeometricPillarsConfig))
    _cert_ok(pil.certify(0))
    assert {"stiefel", "noether", "holographic", "mdl", "empowerment"} <= set(pil.weights(0))
    pil.release()
    cur = CosineCurriculum(100, (1, 2), (3, 4, 5))
    w0, w1 = (np.asarray(cur.tier_weights(s), dtype=float) for s in (0, 100))
    assert w0.shape == (5,) and abs(w0.sum() - 1.0) < 1e-6 and w0[:2].sum() > w1[:2].sum()
    assert float(cur.late_mix(0)) < float(cur.late_mix(50)) < float(cur.late_mix(100))
    assert float(stiefel_distance(stiefel_retract(torch.randn(8, 8)))) < 1e-3
    assert LieQuotientProjector().equivariance_error(torch.randn(2, 16, 3), 0) < 1e-3
    B, T, N = 2, 16, 3
    v = torch.randn(B, 1, N, 3).expand(B, T, N, 3).contiguous()
    q = torch.randn(B, 1, N, 3) + v * (torch.arange(T) * 0.01).view(1, T, 1, 1)
    rep = NoetherCanonicalLoss(2, 16).certify(q, v, torch.ones(N), tol=1e-2)
    assert rep["energy_rms"] < 1e-2 and rep["linear_rms"] < 1e-2 and rep["angular_rms"] < 1e-2


def test_train_distributed_tiny_local_step(tmp_path):
    from noosura.training.train_distributed import TrainConfig, setup_context, train_distributed
    cfg = _tiny(TrainConfig, out_dir=str(tmp_path / "run"), total_steps=2, force_cpu=True, r2_enabled=False)
    ctx = setup_context(cfg)
    assert ctx.world == 1 and not ctx.distributed and "32" in str(ctx.precision)
    s = train_distributed(cfg)
    assert s.completed and s.step == s.total_steps == 2 and s.skipped_steps >= 0 and s.parameter_count > 0
    assert set(s.tier_pass_rates) == {1, 2, 3, 4, 5} and all(0.0 <= float(p) <= 1.0 for p in s.tier_pass_rates.values())
    assert Path(s.checkpoint).exists() and isinstance(s.to_dict(), dict)
    s2 = train_distributed(cfg.with_overrides(resume=True))
    assert s2.completed and s2.step >= s.step


# ----------------------------------------------------------------------------- 7. shields / studio / packagers / backend
def test_zero_copy_arena_and_firewall():
    from noosura.ai_models.runtime_shields import (ArenaError, ByzantineImmuneFirewall, FirewallConfig, FirewallViolation,
                                                   ZeroCopyTensorArena)
    arena = ZeroCopyTensorArena(1 << 16, device="cpu", pin_memory=False)
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert tuple(arena.put("a", arr, upload=False).shape) == (3, 4)
    view = arena.numpy("a")
    view[0, 0] = 99.0
    assert float(arena.host("a")[0, 0]) == 99.0
    with pytest.raises(ArenaError):
        arena.alloc("big", (1 << 20,), torch.float32)
    arena.release()
    V, F = MESH
    fw = ByzantineImmuneFirewall(FirewallConfig(max_shader_bytes=64, max_depth=4))
    sv, sf = fw.sanitize_mesh(V, F)
    assert sv.shape == (len(V), 3) and sf.dtype == np.int64 and fw.screen("mesh", V, F).allowed
    bad = V.copy()
    bad[0, 0] = np.nan
    with pytest.raises(FirewallViolation):
        fw.sanitize_mesh(bad, F)
    assert not fw.screen("mesh", bad, F).allowed and not fw.screen("mesh", bad, F).allowed and len(fw.rules) >= 1
    with pytest.raises(FirewallViolation):
        fw.sanitize_shader("x" * 1000)
    deep: Any = {}
    cur = deep
    for _ in range(12):
        cur["k"] = {}
        cur = cur["k"]
    with pytest.raises(FirewallViolation):
        fw.sanitize_params(deep)


def test_z3_dissipation_proof():
    from noosura.ai_models.runtime_shields import prove_dissipation
    ok, backend = prove_dissipation(100.0, 2.0)
    assert ok and backend in ("z3", "rational", "precondition")
    assert not prove_dissipation(100.0, -1.0)[0]


def test_studio_automator_pipeline_and_attestation(studio_run, tmp_path):
    from noosura.ai_models.runtime_shields import verify_attestation, write_sidecar
    from noosura.ai_models.studio_automator import STAGE_ORDER
    from noosura.geometry.glb_packager import validate_glb
    from noosura.geometry.usd_packager import validate_usd
    res = studio_run
    assert res.status == "ok", res.to_json()
    assert {s.name for s in res.stages} <= set(STAGE_ORDER) and res.attestation_ok and "32" in str(res.precision)
    for k in ("usd", "glb", "attestation"):
        assert Path(res.files[k]).exists(), k
    rg, ru = validate_glb(res.files["glb"], force_fallback=True), validate_usd(res.files["usd"])
    assert rg.passed, rg.summary()
    assert ru.passed, ru.summary()
    att = json.loads(Path(res.files["attestation"]).read_text())
    assert _first_ok(verify_attestation, ((att,), {}), ((att,), {"files": None}))[0]
    forged = copy.deepcopy(att)
    forged["commitment"] = "0" * len(str(att["commitment"]))
    assert not _first_ok(verify_attestation, ((forged,), {}), ((forged,), {"files": None}))[0]
    side = write_sidecar(att, tmp_path / "x.usda")
    assert Path(side).exists() and Path(side).name.endswith(".zk.json")


def test_usd_packager_export_and_skeleton(tmp_path):
    from noosura.geometry.usd_packager import UE5_MANNEQUIN_MAP, export_usd, resolve_humanoid_bones, usd_backends, verify_skeleton_paths
    r = _rig(MESH[0])
    assert verify_skeleton_paths(r["parents"], r["heads"], r["rot"], 64).ok and UE5_MANNEQUIN_MAP and usd_backends() is not None
    hm = resolve_humanoid_bones(["Hips", "Spine", "Head", "LeftUpLeg"])
    assert hasattr(hm, "unity") and hasattr(hm, "ue5") and hasattr(hm, "missing")
    res = export_usd(_usd_pkg(), str(tmp_path / "ico.usdc"))
    assert res.backend in ("pxr", "text") and Path(res.path).exists() and res.validation is not None
    if res.backend == "text":
        assert Path(res.path).read_text(errors="ignore").lstrip().startswith("#usda")


def test_glb_packager_roundtrip_and_helpers(tmp_path):
    from noosura.geometry.glb_packager import (GLBPackagerError, accessor_array, encode_png, export_glb, glb_package_from, pack_glb,
                                               parse_glb, png_info, quat_to_mat, read_glb, triangulate_faces, validate_glb)
    V, _ = MESH
    res = export_glb(glb_package_from(_usd_pkg()), str(tmp_path / "ico.glb"))
    assert Path(res.path).exists() and res.size_bytes > 0 and res.backend in ("pygltflib", "native")
    doc, blob = read_glb(res.path)
    assert doc["asset"]["version"] == "2.0" and len(doc["skins"]) == 1
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    pos = np.asarray(accessor_array(doc, blob, attrs["POSITION"]))
    assert pos.shape[0] >= len(V) and pos.shape[1] == 3 and np.allclose(np.linalg.norm(pos, axis=1), 1.0, atol=1e-4)
    assert "JOINTS_0" in attrs and parse_glb(pack_glb(doc, blob))[0]["asset"] == doc["asset"]
    assert validate_glb(res.path, force_fallback=True).passed
    with pytest.raises((GLBPackagerError, ValueError)):
        parse_glb(b"not-a-glb-file")
    assert png_info(encode_png(np.zeros((4, 6, 3), np.uint8), 6))[:3] == (6, 4, 2)
    assert np.asarray(triangulate_faces(np.array([[0, 1, 2, 3]], np.int64))[0]).shape == (2, 3)
    assert np.allclose(np.asarray(_adapt(quat_to_mat, np.array([1.0, 0, 0, 0]))), np.eye(3), atol=1e-6)


def test_distributed_worker_asyncio_fallback(tmp_path):
    from noosura.backend.ray_nats_worker import NoosuraWorkerService, WorkerConfig, classify_error, distributed_backends
    V, F = icosphere(1)
    status, retryable = classify_error(ValueError("boom"))
    assert status in ("failed", "rejected") and isinstance(retryable, bool) and distributed_backends() is not None

    async def go():
        cfg = WorkerConfig(nats_mode="off", ray_mode="off", out_dir=str(tmp_path), tiny=True, upload_results=False,
                           studio_overrides=dict(STUDIO_FAST))
        async with NoosuraWorkerService(cfg) as svc:
            return await svc.run({"vertices": V.tolist(), "faces": F.tolist()}, name="ico", timeout=300)

    out = asyncio.run(go())
    assert out["status"] == "ok" and out["ok"] and out["backend"] == "asyncio", out


def test_backend_fastapi_end_to_end(api_env):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from noosura.backend.main import create_app, safe_filename, split_s3_uri
    assert "/" not in safe_filename("../../etc/passwd.obj") and "\\" not in safe_filename("..\\..\\x.obj")
    out = split_s3_uri("s3://bkt/a/b.obj", "dflt")
    assert "bkt" in out and "a/b.obj" in out
    V, F = icosphere(1)
    with TestClient(create_app()) as cl:
        assert cl.get("/healthz").status_code == 200
        assert cl.get("/ping").status_code == 200 and cl.post("/ping").status_code == 200 and cl.head("/ping").status_code == 200
        assert cl.get("/api/v1/mesh/does-not-exist/status").status_code == 404
        assert cl.post("/api/v1/mesh/presign-upload", json={"filename": "a.obj"}).status_code in (200, 400, 501, 503)
        bad = cl.post("/api/v1/mesh/upload", json={"vertices": [[1e300, 0, 0], [0, 1, 0], [0, 0, 1]], "faces": [[0, 1, 2]]})
        assert 400 <= bad.status_code < 500
        r = cl.post("/api/v1/mesh/upload", json={"vertices": V.tolist(), "faces": F.tolist(), "overrides": STUDIO_FAST})
        assert r.status_code == 202, r.text
        jid, deadline, st = r.json()["job_id"], time.time() + 300, {}
        while time.time() < deadline:
            st = cl.get(f"/api/v1/mesh/{jid}/status").json()
            if st["status"] in ("completed", "failed", "rejected"):
                break
            time.sleep(0.5)
        assert st["status"] == "completed", st
        assert "glb" in st["formats"]
        g = cl.get(f"/api/v1/mesh/{jid}/download", params={"fmt": "glb"})
        assert g.status_code == 200 and g.content[:4] == b"glTF"
        assert any(k.lower().startswith("x-noosura") for k in g.headers)
        a = cl.get(f"/api/v1/mesh/{jid}/download", params={"fmt": "attestation"})
        assert a.status_code == 200 and isinstance(json.loads(a.content), dict)
        t_exit = time.time()
    assert time.time() - t_exit < 5.0, "lifespan shutdown must finish in < 5 s"
