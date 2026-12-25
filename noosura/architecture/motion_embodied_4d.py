"""4D spatio-temporal rectified flow (3D+time geometry, muscles, 360 fps clips) + embodied DRL / active-inference motor controller."""
from __future__ import annotations
import contextlib
import copy
import dataclasses
import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
__all__ = [
    "CLIPS", "CLIP_SPECS", "FRAME_RATE", "JOINT_NAMES", "PARENTS", "FEET", "MUSCLES", "MotionConfig", "MotionClip", "ClipCertificate",
    "kinematic_clip", "lock_feet", "foot_slide_cm_s", "MotionCodec", "FlowVelocityNet", "RectifiedFlow4D", "MotionGenerator4D",
    "TerrainBatch", "apply_terrain", "EmbodiedBalanceEnv", "BalancePolicy", "EmbodiedMotorController", "ControlResult",
    "SynthesisResult", "synthesize_embodied", "guarded_batch", "release_vram",
]
CLIPS: Tuple[str, ...] = ("Idle", "Walk", "Run", "Jump", "Combat")
NULL_CLIP = len(CLIPS)
FRAME_RATE = 360.0
ENV_DIM = 3
JOINT_NAMES = ("pelvis", "spine", "chest", "head", "l_shoulder", "l_elbow", "l_hand", "r_shoulder", "r_elbow", "r_hand",
               "l_hip", "l_knee", "l_foot", "r_hip", "r_knee", "r_foot")
PARENTS = (-1, 0, 1, 2, 2, 4, 5, 2, 7, 8, 0, 10, 11, 0, 13, 14)
FEET = (12, 15)
NUM_JOINTS = len(PARENTS)
MUSCLES = ((4, 6), (7, 9), (10, 12), (13, 15), (0, 11), (0, 14), (2, 5), (2, 8), (0, 12), (0, 15), (2, 6), (2, 9))
NUM_MUSCLES = len(MUSCLES)

class ClipSpec(NamedTuple):
    freq: float; hip: float; knee: float; speed: float; arm: float; bob: float; jump: float; twist: float; guard: float

CLIP_SPECS: Dict[str, ClipSpec] = {
    "Idle": ClipSpec(0.3, 0.02, 0.02, 0.0, 0.05, 0.004, 0.0, 0.02, 0.0),
    "Walk": ClipSpec(1.0, 0.42, 0.65, 1.4, 0.35, 0.015, 0.0, 0.06, 0.0),
    "Run": ClipSpec(1.4, 0.75, 1.3, 3.6, 0.9, 0.04, 0.0, 0.12, 0.0),
    "Jump": ClipSpec(0.9, 0.5, 1.1, 0.6, 0.3, 0.0, 0.45, 0.0, 0.0),
    "Combat": ClipSpec(1.2, 0.12, 0.3, 0.0, 0.8, 0.012, 0.0, 0.55, 1.1),
}

@dataclass
class MotionConfig:
    seed: int = 0; fps: float = FRAME_RATE; frames: int = 360; hidden: int = 192; layers: int = 6; kernel: int = 5; modes: int = 6
    steps: int = 24; guidance: float = 1.5; p_uncond: float = 0.1; smooth_weight: float = 0.02; lr: float = 2e-4
    batch: int = 8; dataset_size: int = 64; train_steps: int = 400; up_axis: int = 1; contact_thr: float = 0.03
    lock_ramp_s: float = 0.08; slide_max_cm_s: float = 0.5; device: str = "auto"; tiny: bool = False
    drl_hidden: int = 128; drl_envs: int = 16; drl_horizon: int = 16; drl_iters: int = 50; ppo_epochs: int = 4; ppo_clip: float = 0.2
    gamma: float = 0.97; gae_lambda: float = 0.95; drl_lr: float = 3e-4; max_speed: float = 1.5; world_steps: int = 0
    planner_overrides: Optional[Dict[str, Any]] = None
    def __post_init__(self) -> None:
        self.hidden += self.hidden % 2
    @classmethod
    def tiny_local(cls, **kw: Any) -> "MotionConfig":
        base = dict(frames=72, hidden=64, layers=2, modes=4, steps=8, batch=4, dataset_size=16, train_steps=30, tiny=True, device="cpu",
                    drl_hidden=64, drl_envs=4, drl_horizon=6, drl_iters=4, ppo_epochs=2)
        base.update(kw)
        return cls(**base)
    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        dev = torch.device(self.device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return dev

def _axes(up: int) -> Tuple[int, int, int]:
    lat, fwd = [a for a in (0, 1, 2) if a != up]
    return lat, up, fwd

def to_axes(c: torch.Tensor, up: int) -> torch.Tensor:
    inv = [0, 0, 0]
    for i, a in enumerate(_axes(up)):
        inv[a] = i
    return c[..., inv]

def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    s = x.clamp(0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)

def _precision(device: torch.device) -> Tuple[Optional[torch.dtype], bool]:
    if device.type != "cuda":
        return None, False
    return (torch.bfloat16, False) if torch.cuda.get_device_capability(device)[0] >= 8 else (torch.float16, True)

def _autocast(device: torch.device):
    dt, _ = _precision(device)
    return torch.autocast("cuda", dtype=dt) if dt is not None else contextlib.nullcontext()

def guarded_batch(requested: int, device: torch.device) -> int:
    if device.type != "cuda":
        return requested
    free, _ = torch.cuda.mem_get_info(device)
    return requested if free >= 8 * 2**30 else max(1, int(requested * free / (8 * 2**30)))

def release_vram(device: Optional[torch.device] = None) -> None:
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.empty_cache()

def _randn(shape: Sequence[int], device: torch.device, seed: Optional[int] = None) -> torch.Tensor:
    if seed is None:
        return torch.randn(*shape, device=device)
    return torch.randn(*shape, generator=torch.Generator().manual_seed(int(seed))).to(device)

def env_vector(gravity: float, slope: float, bump: float) -> torch.Tensor:
    return torch.tensor([gravity / 9.81 - 1.0, slope * 5.0, bump * 25.0], dtype=torch.float32)

def _random_env(n: int, g: Optional[torch.Generator] = None) -> torch.Tensor:
    return torch.stack([torch.rand(n, generator=g) * 1.2 - 0.6, (torch.rand(n, generator=g) - 0.5) * 2.0, torch.rand(n, generator=g)], -1)

# ----------------------------------------------------------------------------- kinematic prior and foot lock
def kinematic_clip(clip: str, frames: int, fps: float = FRAME_RATE, *, gravity: float = 9.81, slope: float = 0.0, bump: float = 0.0,
                   phase: float = 0.0, up_axis: int = 1, contact_thr: float = 0.03) -> Dict[str, torch.Tensor]:
    """Procedural reference clip on uneven terrain: positions[T,16,3], contact[T,2] bool, clearance[T,2]."""
    sp = CLIP_SPECS[clip]
    t = torch.arange(frames, dtype=torch.float32) / fps
    ones = torch.ones(frames)
    gs = math.sqrt(max(gravity, 1e-3) / 9.81)
    ph = 2 * math.pi * sp.freq * gs * t + phase
    def v3(a, b, c):
        return torch.stack([a * ones, b * ones, c * ones], -1)
    u = (sp.freq * gs * t + phase / (2 * math.pi)) % 1.0
    crouch = torch.sin(math.pi * u / 0.3).pow(2) * (u < 0.3)
    wf = ((u - 0.3) / 0.5).clamp(0, 1)
    fly = ((u >= 0.3) & (u < 0.8)).float()
    arc, tuck = sp.jump * 4 * wf * (1 - wf) * fly, torch.sin(math.pi * wf) * fly
    lean = 0.04 * sp.speed + 0.5 * math.atan(slope)
    twist = sp.twist * torch.sin(ph)
    rel: List[Any] = [None] * NUM_JOINTS
    rel[0] = v3(0.0, 0.0, 0.0)
    rel[1] = v3(0.0, 0.12 * math.cos(lean), 0.12 * math.sin(lean))
    rel[2] = rel[1] + v3(0.0, 0.2 * math.cos(1.4 * lean), 0.2 * math.sin(1.4 * lean))
    rel[3] = rel[2] + v3(0.0, 0.26 * math.cos(lean), 0.26 * math.sin(lean))
    for s in (0, 1):
        sg, pl, pa = 1.0 - 2.0 * s, ph + math.pi * s, ph + math.pi * (1 - s)
        if sp.jump > 0:
            hip, knee = sp.hip * (crouch + tuck), sp.knee * (crouch + tuck) + 0.05
        else:
            hip, knee = sp.hip * torch.sin(pl), sp.knee * torch.relu(torch.cos(pl)) + 0.05
        al = hip - knee
        rel[10 + 3 * s] = v3(sg * 0.1, -0.05, 0.0)
        rel[11 + 3 * s] = rel[10 + 3 * s] + v3(0.0, -0.45 * torch.cos(hip), 0.45 * torch.sin(hip))
        rel[12 + 3 * s] = rel[11 + 3 * s] + v3(0.0, -0.46 * torch.cos(al), 0.46 * torch.sin(al))
        beta = sp.guard + sp.arm * torch.sin(pa)
        gam = beta + 0.35 + sp.guard * 0.9 * (1 - torch.relu(torch.sin(pa)))
        rel[4 + 3 * s] = rel[2] + v3(sg * 0.2 * torch.cos(twist), 0.17, -sg * 0.2 * torch.sin(twist))
        rel[5 + 3 * s] = rel[4 + 3 * s] + v3(0.0, -0.3 * torch.cos(beta), 0.3 * torch.sin(beta))
        rel[6 + 3 * s] = rel[5 + 3 * s] + v3(0.0, -0.28 * torch.cos(gam), 0.28 * torch.sin(gam))
    R = torch.stack(rel, 1)
    rx, rz = 0.015 * torch.sin(0.5 * ph), sp.speed * t
    foot = R[:, list(FEET)]
    f_lat, f_fwd = rx[:, None] + foot[..., 0], rz[:, None] + foot[..., 2]
    floor = slope * f_fwd + bump * torch.sin(7.0 * f_fwd) * torch.cos(5.0 * f_lat)
    ry = (floor - foot[..., 1]).max(-1).values + sp.bob * torch.sin(ph).pow(2) + arc
    P = R + torch.stack([rx, ry, rz], -1)[:, None]
    clear = P[:, list(FEET), 1] - floor
    return {"positions": to_axes(P, up_axis), "contact": clear < contact_thr, "clearance": clear}

def lock_feet(P: torch.Tensor, contact: torch.Tensor, *, feet: Sequence[int] = FEET, parents: Sequence[int] = PARENTS, ramp: int = 29,
              knee_share: float = 0.5) -> torch.Tensor:
    """Pin each stance foot to its contact-segment anchor (zero slide), blending corrections out over `ramp` frames."""
    B, T = P.shape[:2]
    dt, dev = P.dtype, P.device
    out = P.clone()
    idx = torch.arange(T, device=dev).expand(B, T)
    for fi, f in enumerate(feet):
        c, pos = contact[..., fi].bool(), P[:, :, f]
        seg = (c & ~torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1]], 1)).long().cumsum(1) * c.long()
        e3 = seg[..., None].expand(-1, -1, 3)
        sums = torch.zeros(B, T + 1, 3, dtype=dt, device=dev).scatter_add_(1, e3, pos * c[..., None].to(dt))
        cnt = torch.zeros(B, T + 1, dtype=dt, device=dev).scatter_add_(1, seg, c.to(dt))
        anchor = (sums / cnt.clamp_min(1.0)[..., None]).gather(1, e3)
        delta = torch.where(c[..., None], anchor - pos, torch.zeros_like(pos))
        prev = torch.where(c, idx, torch.full_like(idx, -1)).cummax(1).values
        nxt = torch.where(c, idx, torch.full_like(idx, 2 * T)).flip(1).cummin(1).values.flip(1)
        wp = _smoothstep(1 - (idx - prev).to(dt) / ramp) * (prev >= 0).to(dt)
        wn = _smoothstep(1 - (nxt - idx).to(dt) / ramp) * (nxt < T).to(dt)
        dp = delta.gather(1, prev.clamp(0, T - 1)[..., None].expand(-1, -1, 3))
        dn = delta.gather(1, nxt.clamp(0, T - 1)[..., None].expand(-1, -1, 3))
        corr = (wp[..., None] * dp + wn[..., None] * dn) / (wp + wn).clamp_min(1.0)[..., None]
        corr = torch.where(c[..., None], delta, corr)
        out[:, :, f] += corr
        out[:, :, parents[f]] += knee_share * corr
    return out

def foot_slide_cm_s(P: torch.Tensor, contact: torch.Tensor, *, feet: Sequence[int] = FEET, up_axis: int = 1, fps: float = FRAME_RATE) -> torch.Tensor:
    """Mean horizontal foot speed over consecutive contact frames, cm/s, per clip [B]."""
    d = (P[:, 1:, list(feet)] - P[:, :-1, list(feet)])[..., [a for a in range(3) if a != up_axis]].norm(dim=-1)
    both = (contact[:, 1:] & contact[:, :-1]).to(d.dtype)
    return (d * both).sum((1, 2)) * fps * 100.0 / both.sum((1, 2)).clamp_min(1.0)

# ----------------------------------------------------------------------------- codec: 3D + time + muscles + deformation <-> latent
def proxy_body(up_axis: int) -> Tuple[torch.Tensor, ...]:
    P = kinematic_clip("Idle", 2, up_axis=up_axis)["positions"][0]
    child = torch.arange(1, NUM_JOINTS).repeat_interleave(20)
    parent = torch.tensor(PARENTS)[child]
    s = torch.linspace(0, 1, 5).repeat_interleave(4).repeat(NUM_JOINTS - 1)
    off = 0.05 * torch.eye(3)[[i for i in range(3) if i != up_axis]]
    off = torch.cat([off, -off]).repeat(5 * (NUM_JOINTS - 1), 1)
    return P, P[child] + s[:, None] * (P[parent] - P[child]) + off, child, parent, s

def deformation_basis(verts: torch.Tensor, modes: int) -> torch.Tensor:
    u = (verts - verts.min(0).values) / (verts.max(0).values - verts.min(0).values).clamp_min(1e-6)
    fr = torch.stack(torch.meshgrid(*[torch.arange(3)] * 3, indexing="ij"), -1).reshape(-1, 3).float()
    f = fr[fr.norm(dim=-1).argsort(stable=True)[1:modes + 1]]
    return torch.cos(math.pi * f @ u.T)

@dataclass
class MotionClip:
    positions: torch.Tensor; contact: torch.Tensor; muscle_activation: torch.Tensor; deformation: torch.Tensor
    fps: float = FRAME_RATE; clip_ids: Optional[torch.Tensor] = None; foot_slide_cm_s: Optional[torch.Tensor] = None

@dataclass
class ClipCertificate:
    finite: bool; foot_slide_cm_s: float; bone_error: float; contact_fraction: float; ok: bool

class MotionCodec(nn.Module):
    """Latent layout: pelvis[3] | root-relative joints[(J-1)*3] | muscle act[M] in [-1,1] | deformation coeffs[3*modes] | contact[F] in +-1."""
    def __init__(self, cfg: MotionConfig):
        super().__init__()
        self.cfg, self.modes, self.nf = cfg, max(1, min(cfg.modes, 26)), len(FEET)
        self.kd = self.modes * 3
        self.dim = NUM_JOINTS * 3 + NUM_MUSCLES + self.kd + self.nf
        P, verts, child, parent, s = proxy_body(cfg.up_axis)
        g = torch.Generator().manual_seed(cfg.seed)
        for name, val in (("rest_pos", P), ("vertices", verts), ("v_child", child), ("v_parent", parent), ("v_s", s),
                          ("basis", deformation_basis(verts, self.modes)), ("pairs", torch.tensor(MUSCLES)),
                          ("coupling", torch.randn(NUM_MUSCLES, self.kd, generator=g) * 0.012)):
            self.register_buffer(name, val)
    def derive(self, P: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fps = self.cfg.fps
        ln = (P[:, :, self.pairs[:, 0]] - P[:, :, self.pairs[:, 1]]).norm(dim=-1)
        lm = ln.mean(1, keepdim=True).clamp_min(1e-6)
        vel = -torch.gradient(ln, spacing=1.0 / fps, dim=1)[0] / lm
        act = torch.sigmoid(12.0 * (lm - ln) / lm + 0.6 * vel)
        drive, k = (act - 0.5) @ self.coupling, 1.0 - math.exp(-1.0 / (fps * 0.03))
        out, st = [], drive[:, 0]
        for i in range(drive.shape[1]):
            st = st + k * (drive[:, i] - st)
            out.append(st)
        return act, torch.stack(out, 1)
    def encode(self, P: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
        shift = P[:, :1, 0].clone()
        shift[..., self.cfg.up_axis] = 0.0
        P = P - shift[:, :, None]
        act, coeff = self.derive(P)
        rel = (P[:, :, 1:] - P[:, :, :1]).flatten(2)
        return torch.cat([P[:, :, 0], rel, act * 2 - 1, coeff, contact.to(P.dtype) * 2 - 1], -1)
    def displacement(self, coeff: torch.Tensor) -> torch.Tensor:
        return torch.einsum("btmc,mv->btvc", coeff.unflatten(-1, (self.modes, 3)), self.basis)
    def decode(self, z: torch.Tensor, clip_ids: Optional[torch.Tensor] = None) -> MotionClip:
        J, M = NUM_JOINTS, NUM_MUSCLES
        o = 3 + (J - 1) * 3
        pel, rel = z[..., :3], z[..., 3:o].unflatten(-1, (J - 1, 3))
        P = torch.cat([pel[:, :, None], pel[:, :, None] + rel], 2)
        act = ((z[..., o:o + M] + 1) * 0.5).clamp(0, 1)
        coeff, contact = z[..., o + M:o + M + self.kd], z[..., o + M + self.kd:] > 0
        return MotionClip(P, contact, act, self.displacement(coeff), self.cfg.fps, clip_ids)
    def mesh_sequence(self, clip: MotionClip) -> torch.Tensor:
        """Proxy body vertices [B,T,V,3]: bone-translation skinning + muscle-driven deformation."""
        P, s = clip.positions, self.v_s[:, None]
        move = (1 - s) * (P[:, :, self.v_child] - self.rest_pos[self.v_child]) + s * (P[:, :, self.v_parent] - self.rest_pos[self.v_parent])
        return self.vertices + move + clip.deformation

# ----------------------------------------------------------------------------- rectified flow
def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    a = t[:, None] * 1000.0 * torch.exp(-math.log(1e4) * torch.arange(half, device=t.device) / half)[None]
    return torch.cat([a.sin(), a.cos()], -1)

class SpatioTemporalBlock(nn.Module):
    """AdaLN-zero block: dilated depthwise temporal conv + channel (joint/muscle/mode) MLP."""
    def __init__(self, h: int, kernel: int, dilation: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(h, elementwise_affine=False), nn.LayerNorm(h, elementwise_affine=False)
        self.mod = nn.Linear(h, 6 * h)
        self.dw = nn.Conv1d(h, h, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation, groups=h)
        self.pw = nn.Linear(h, h)
        self.mlp = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(), nn.Linear(4 * h, h))
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, b1, g1, s2, b2, g2 = self.mod(F.silu(c))[:, None].chunk(6, -1)
        y = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.pw(F.gelu(self.dw(y.transpose(1, 2)).transpose(1, 2)))
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)

class FlowVelocityNet(nn.Module):
    """v_theta(x_tau, tau | clip, terrain/gravity) over [B,T,D] motion latents."""
    def __init__(self, dim: int, cfg: MotionConfig):
        super().__init__()
        h = cfg.hidden
        self.h = h
        self.inp, self.pos = nn.Linear(dim, h), nn.Linear(16, h)
        self.t_mlp = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        self.clip = nn.Embedding(len(CLIPS) + 1, h)
        self.env = nn.Sequential(nn.Linear(ENV_DIM, h), nn.SiLU(), nn.Linear(h, h))
        self.blocks = nn.ModuleList(SpatioTemporalBlock(h, cfg.kernel, 2 ** (i % 6)) for i in range(cfg.layers))
        self.norm, self.out = nn.LayerNorm(h), nn.Linear(h, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
    def forward(self, x: torch.Tensor, tau: torch.Tensor, clip: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        u = torch.linspace(0, 1, x.shape[1], device=x.device)[:, None]
        k = torch.arange(1, 9, device=x.device)[None] * 2 * math.pi
        c = self.t_mlp(timestep_embedding(tau, self.h)) + self.clip(clip) + self.env(env)
        hdn = self.inp(x) + self.pos(torch.cat([torch.sin(k * u), torch.cos(k * u)], -1))[None]
        for blk in self.blocks:
            hdn = blk(hdn, c)
        return self.out(self.norm(hdn))

class RectifiedFlow4D(nn.Module):
    """Rectified flow x_t=(1-t)x0+t x1, target v=x1-x0, classifier-free guidance, Heun sampler, reflow pairs."""
    def __init__(self, dim: int, cfg: MotionConfig):
        super().__init__()
        self.cfg, self.dim, self.net = cfg, dim, FlowVelocityNet(dim, cfg)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
    def fit_normalizer(self, x: torch.Tensor) -> None:
        self.mean.copy_(x.mean((0, 1)))
        self.std.copy_(x.std((0, 1)).clamp_min(1e-3))
    def velocity(self, x, tau, clip, env, scale: float = 1.0) -> torch.Tensor:
        vc = self.net(x, tau, clip, env).float()
        if scale == 1.0:
            return vc
        vu = self.net(x, tau, torch.full_like(clip, NULL_CLIP), env).float()
        return vu + scale * (vc - vu)
    def loss(self, x1_raw, clip, env, x0: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x1 = (x1_raw - self.mean) / self.std
        B, dev = x1.shape[0], x1.device
        x0 = torch.randn_like(x1) if x0 is None else x0
        tau = torch.sigmoid(torch.randn(B, device=dev))
        clip = torch.where(torch.rand(B, device=dev) < self.cfg.p_uncond, torch.full_like(clip, NULL_CLIP), clip)
        t = tau[:, None, None]
        xt = (1 - t) * x0 + t * x1
        pred = self.net(xt, tau, clip, env).float()
        mse = F.mse_loss(pred, x1 - x0)
        x1h = xt + (1 - t) * pred
        smooth = ((x1h[:, 2:] - 2 * x1h[:, 1:-1] + x1h[:, :-2]).pow(2).mean((1, 2)) * tau.pow(2)).mean()
        return mse + self.cfg.smooth_weight * smooth, {"mse": mse.detach(), "smooth": smooth.detach()}
    @torch.no_grad()
    def sample(self, clip, env, *, frames: int, steps: Optional[int] = None, scale: Optional[float] = None,
               noise: Optional[torch.Tensor] = None, heun: bool = True) -> torch.Tensor:
        B, steps = clip.shape[0], steps or self.cfg.steps
        scale = self.cfg.guidance if scale is None else scale
        x = torch.randn(B, frames, self.dim, device=clip.device) if noise is None else noise
        ts = torch.linspace(0, 1, steps + 1).tolist()
        for i in range(steps):
            dt = ts[i + 1] - ts[i]
            v0 = self.velocity(x, torch.full((B,), ts[i], device=x.device), clip, env, scale)
            if heun and i < steps - 1:
                v1 = self.velocity(x + dt * v0, torch.full((B,), ts[i + 1], device=x.device), clip, env, scale)
                v0 = 0.5 * (v0 + v1)
            x = x + dt * v0
        return x * self.std + self.mean

class MotionGenerator4D:
    """Trains/samples coupled 3D+time geometry, muscle contraction and 360 fps clips; zero-slide foot lock on every output."""
    def __init__(self, config: Optional[MotionConfig] = None, **overrides: Any):
        self.cfg = replace(config or MotionConfig(), **overrides)
        self.device = self.cfg.resolve_device()
        torch.manual_seed(self.cfg.seed)
        self.codec = MotionCodec(self.cfg).to(self.device)
        self.flow = RectifiedFlow4D(self.codec.dim, self.cfg).to(self.device)
        self.ramp = max(1, int(self.cfg.lock_ramp_s * self.cfg.fps))
    def lock(self, P: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
        return lock_feet(P, contact, ramp=self.ramp)
    def build_dataset(self, n: Optional[int] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        cfg, n = self.cfg, n or self.cfg.dataset_size
        g = torch.Generator().manual_seed(cfg.seed if seed is None else seed)
        ids, envs = torch.randint(len(CLIPS), (n,), generator=g), _random_env(n, g)
        lat = []
        for i in range(n):
            e = envs[i]
            d = kinematic_clip(CLIPS[int(ids[i])], cfg.frames, cfg.fps, gravity=9.81 * (1 + float(e[0])), slope=float(e[1]) / 5.0,
                               bump=float(e[2]) / 25.0, phase=float(torch.rand(1, generator=g)) * 2 * math.pi, up_axis=cfg.up_axis,
                               contact_thr=cfg.contact_thr)
            P, c = d["positions"][None].to(self.device), d["contact"][None].to(self.device)
            lat.append(self.codec.encode(self.lock(P, c), c))
        return {"latent": torch.cat(lat), "clip": ids.to(self.device), "env": envs.to(self.device)}
    def _optimize(self, steps: int, draw, lr: float) -> Dict[str, float]:
        dev, (_, use_scaler) = self.device, _precision(self.device)
        opt = torch.optim.AdamW(self.flow.parameters(), lr=lr, weight_decay=1e-2)
        scaler, hist = torch.amp.GradScaler("cuda", enabled=use_scaler), []
        self.flow.train()
        for _ in range(steps):
            with _autocast(dev):
                loss, _ = self.flow.loss(*draw())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(self.flow.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            hist.append(float(loss.detach()))
        self.flow.eval()
        release_vram(dev)
        tail = hist[-max(1, len(hist) // 5):]
        return {"loss_first": hist[0], "loss_last": hist[-1], "loss_tail_mean": sum(tail) / len(tail), "steps": float(len(hist))}
    def fit(self, steps: Optional[int] = None, data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        data = data or self.build_dataset()
        self.flow.fit_normalizer(data["latent"])
        gen, N, B = torch.Generator().manual_seed(self.cfg.seed), data["latent"].shape[0], guarded_batch(self.cfg.batch, self.device)
        def draw():
            i = torch.randint(0, N, (B,), generator=gen).to(self.device)
            return data["latent"][i], data["clip"][i], data["env"][i], None
        return self._optimize(steps or self.cfg.train_steps, draw, self.cfg.lr)
    @torch.no_grad()
    def generate(self, clips: Sequence[Union[str, int]], *, gravity: float = 9.81, slope: float = 0.0, bump: float = 0.0,
                 steps: Optional[int] = None, scale: Optional[float] = None, seed: Optional[int] = None, lock: bool = True) -> MotionClip:
        cfg, dev = self.cfg, self.device
        ids = torch.tensor([CLIPS.index(c) if isinstance(c, str) else int(c) for c in clips], device=dev)
        env = env_vector(gravity, slope, bump).to(dev)[None].expand(len(ids), -1)
        z = self.flow.sample(ids, env, frames=cfg.frames, steps=steps, scale=scale, noise=_randn((len(ids), cfg.frames, self.codec.dim), dev, seed))
        mc = self.codec.decode(z, ids)
        if lock:
            mc.positions = self.lock(mc.positions, mc.contact)
        mc.foot_slide_cm_s = foot_slide_cm_s(mc.positions, mc.contact, up_axis=cfg.up_axis, fps=cfg.fps)
        return mc
    def verify(self, clip: MotionClip) -> ClipCertificate:
        P, cfg = clip.positions, self.cfg
        finite = bool(torch.isfinite(P).all() and torch.isfinite(clip.deformation).all())
        slide = float(foot_slide_cm_s(P, clip.contact, up_axis=cfg.up_axis, fps=cfg.fps).max())
        par = torch.tensor(PARENTS[1:], device=P.device)
        rest = (self.codec.rest_pos[1:] - self.codec.rest_pos[par]).norm(dim=-1)
        berr = float(((P[:, :, 1:] - P[:, :, par]).norm(dim=-1) / rest - 1).abs().max())
        return ClipCertificate(finite, slide, berr, float(clip.contact.float().mean()), finite and slide < cfg.slide_max_cm_s)
    def certify(self, seed: int = 0) -> Dict[str, float]:
        cfg, dev = self.cfg, self.device
        d = kinematic_clip("Walk", cfg.frames, cfg.fps, up_axis=cfg.up_axis, contact_thr=cfg.contact_thr)
        P, c = d["positions"][None].to(dev), d["contact"][None].to(dev)
        raw, locked = (foot_slide_cm_s(x, c, up_axis=cfg.up_axis, fps=cfg.fps).max() for x in (P, self.lock(P, c)))
        cert = self.verify(self.generate(["Idle", "Walk"], steps=2, seed=seed))
        return {"slide_raw_cm_s": float(raw), "slide_locked_cm_s": float(locked), "generated_slide_cm_s": cert.foot_slide_cm_s,
                "ok": float(float(locked) < cfg.slide_max_cm_s and cert.ok)}

# ----------------------------------------------------------------------------- embodied DRL + active inference
def _ail():
    from noosura.architecture import active_inference_lagrangian as ail
    return ail

def _fields(obj: Any) -> List[str]:
    if dataclasses.is_dataclass(obj):
        return [f.name for f in dataclasses.fields(obj)]
    return list(obj._fields) if hasattr(obj, "_fields") else list(vars(obj))

def _evolve(obj: Any, **kw: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return dataclasses.replace(obj, **kw)
    if hasattr(obj, "_replace"):
        return obj._replace(**kw)
    new = copy.copy(obj)
    for k, v in kw.items():
        setattr(new, k, v)
    return new

def _tensor_fields(obj: Any) -> List[str]:
    return [n for n in _fields(obj) if torch.is_tensor(getattr(obj, n))]

def _merge(a: Any, b: Any, mask: torch.Tensor) -> Any:
    kw = {n: torch.where(mask.view(-1, *[1] * (getattr(a, n).dim() - 1)), getattr(b, n), getattr(a, n)) for n in _tensor_fields(a) if getattr(a, n).dim() > 0}
    return _evolve(a, **kw)

@dataclass
class TerrainBatch:
    gravity_scale: torch.Tensor; slope: torch.Tensor; bump: torch.Tensor; wind: torch.Tensor
    @classmethod
    def uniform(cls, batch: int, gravity_scale: float = 1.0, slope: float = 0.0, bump: float = 0.0, wind: float = 0.0) -> "TerrainBatch":
        return cls(*[torch.full((batch,), float(x)) for x in (gravity_scale, slope, bump, wind)])
    @classmethod
    def sample(cls, batch: int, generator: Optional[torch.Generator] = None, difficulty: float = 1.0) -> "TerrainBatch":
        r, d = (lambda: torch.rand(batch, generator=generator)), float(difficulty)
        return cls(1.0 + d * (r() - 0.6), (r() - 0.5) * 0.4 * d, r() * 0.03 * d, r() * 0.4 * d)

def apply_terrain(env: Any, terrain: TerrainBatch, up_axis: int = 1) -> Any:
    """Variable gravity magnitude, slope as gravity tilt about a horizontal axis, cross-slope wind, neutral contact gate."""
    g = env.gravity
    dev, dt = g.device, g.dtype
    mag = g.norm(dim=-1, keepdim=True)
    fb = torch.zeros(3, device=dev, dtype=dt)
    fb[up_axis] = -1.0
    gd = torch.where(mag > 1e-3, g / mag.clamp_min(1e-6), fb.expand_as(g))
    h = F.normalize(torch.cross(gd, torch.eye(3, device=dev, dtype=dt)[gd.abs().argmin(-1)], dim=-1), dim=-1)
    ang = terrain.slope.to(dev, dt)[:, None]
    gd = gd * torch.cos(ang) + h * torch.sin(ang)
    return _evolve(env, gravity=gd * 9.81 * terrain.gravity_scale.to(dev, dt)[:, None], wind=h * terrain.wind.to(dev, dt)[:, None],
                   gate=torch.ones_like(env.gate))

class TaskSpec(NamedTuple):
    goal_dir: torch.Tensor; speed: torch.Tensor; ref_height: torch.Tensor; bump: torch.Tensor

class EmbodiedBalanceEnv:
    """Vectorised balance/locomotion environment on the planner's Lagrangian dynamics (macro-steps at 360 fps)."""
    def __init__(self, planner: Any, cfg: MotionConfig, ai_cfg: Any):
        self.planner, self.dyn, self.cfg, self.ai = planner, planner.dynamics, cfg, ai_cfg
        self.masses = torch.as_tensor(planner.rig.masses, dtype=torch.float32)
        self.feet = torch.as_tensor(planner.rig.feet, dtype=torch.long)
        self.K = int(ai_cfg.num_actions)
    def make_env(self, batch: int, terrain: TerrainBatch) -> Any:
        env = self.dyn.make_env([_ail().default_interventions()[0]] * batch)
        return apply_terrain(env, terrain, self.cfg.up_axis)
    def com(self, x: torch.Tensor) -> torch.Tensor:
        m = self.masses.to(x.device, x.dtype)
        return (x * m[None, :, None]).sum(1) / m.sum()
    @staticmethod
    def up(env: Any) -> torch.Tensor:
        return -F.normalize(env.gravity, dim=-1)
    def height(self, q: torch.Tensor, env: Any) -> torch.Tensor:
        return ((self.com(q) - q[:, self.feet.to(q.device)].mean(1)) * self.up(env)).sum(-1)
    def make_task(self, state: Any, env: Any, goal_dir: torch.Tensor, speed: torch.Tensor, bump: torch.Tensor) -> TaskSpec:
        up = self.up(env)
        gd = goal_dir - (goal_dir * up).sum(-1, keepdim=True) * up
        return TaskSpec(F.normalize(gd, dim=-1), speed, self.height(state.q, env).clamp_min(0.1), bump)
    def reset(self, batch: int, terrain: TerrainBatch, generator: Optional[torch.Generator] = None) -> Tuple[Any, Any, TaskSpec]:
        state, env = self.planner.initial_state(batch), self.make_env(batch, terrain)
        dev, dt = state.q.device, state.q.dtype
        d = torch.randn(batch, 3, generator=generator).to(dev, dt)
        speed = (torch.rand(batch, generator=generator) * self.cfg.max_speed).to(dev, dt)
        return state, env, self.make_task(state, env, d, speed, terrain.bump.to(dev, dt))
    def observe(self, state: Any, env: Any, task: TaskSpec) -> torch.Tensor:
        q, v = state.q, state.v
        h = self.height(q, env) / task.ref_height
        parts = [((q - self.com(q)[:, None]) / task.ref_height[:, None, None]).flatten(1), (v / 2).flatten(1), self.com(v) / 2,
                 state.contact.to(q.dtype), self.up(env), task.goal_dir, task.speed[:, None], (h - 1)[:, None],
                 env.gravity.norm(dim=-1, keepdim=True) / 9.81]
        return torch.nan_to_num(torch.cat(parts, -1)).float()
    def step(self, state: Any, env: Any, task: TaskSpec, w: torch.Tensor, w_prev: torch.Tensor):
        with torch.enable_grad():
            s2, frames, _ = self.dyn.macro_step(state, env, w.to(state.q.dtype), True)
        s2 = _evolve(s2, **{n: getattr(s2, n).detach() for n in _tensor_fields(s2)})
        q0, q1, up = state.q, s2.q, self.up(env)
        fps = float(self.ai.fps)
        dt = float(self.ai.macro_frames) / fps
        frames = frames.detach() if torch.is_tensor(frames) else torch.stack([q0, q1], 1)
        feet = self.feet.to(q0.device)
        lean = F.cosine_similarity(self.com(q1) - q1[:, feet].mean(1), up, dim=-1)
        dp = self.com(q1) - self.com(q0)
        vf = ((dp - (dp * up).sum(-1, keepdim=True) * up) * task.goal_dir).sum(-1) / dt
        dfp = frames[:, 1:, feet] - frames[:, :-1, feet]
        dfp = dfp - (dfp * up[:, None, None]).sum(-1, keepdim=True) * up[:, None, None]
        cm = s2.contact.to(q0.dtype)[:, None, :]
        slide = (dfp.norm(dim=-1) * fps * 100.0 * cm).sum((1, 2)) / (dfp.shape[1] * cm.sum((1, 2))).clamp_min(1.0)
        h1 = self.height(q1, env)
        rew = (0.4 * torch.exp(-((vf - task.speed) / (0.4 + 0.3 * task.speed)).pow(2)) + 0.3 * lean.clamp_min(0).pow(2)
               + 0.3 * torch.exp(-((h1 / task.ref_height - 1) / 0.25).pow(2)) - torch.relu(slide - self.cfg.slide_max_cm_s) / 50.0
               - 0.05 * (w - 1.0 / self.K).pow(2).sum(-1) - 0.1 * (w - w_prev).pow(2).sum(-1))
        done = (lean < 0.5) | (h1 < 0.35 * task.ref_height) | ~torch.isfinite(rew)
        s2 = _evolve(s2, v=s2.v + torch.randn_like(s2.v[:, :1]) * (3.0 * task.bump)[:, None, None])
        return s2, torch.nan_to_num(rew).float(), done, {"foot_slide_cm_s": float(slide.mean()), "lean": float(lean.mean()), "speed": float(vf.mean())}

class BalancePolicy(nn.Module):
    """Actor-critic: logit-normal policy over primitive mixture weights w = softmax(z), w in the simplex."""
    def __init__(self, obs_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(obs_dim, elementwise_affine=False)
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mu, self.value = nn.Linear(hidden, act_dim), nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        nn.init.normal_(self.mu.weight, std=0.01)
        nn.init.zeros_(self.mu.bias)
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.body(self.norm(obs))
        return self.mu(h), self.value(h).squeeze(-1)
    def _logp(self, mu: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return (-0.5 * ((z - mu) / self.log_std.exp()).pow(2) - self.log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
    def evaluate(self, obs: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, val = self(obs)
        return self._logp(mu, z), (self.log_std + 0.5 * math.log(2 * math.pi * math.e)).sum().expand(obs.shape[0]), val
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        mu, val = self(obs)
        z = mu if deterministic else mu + self.log_std.exp() * torch.randn_like(mu)
        return F.softmax(z, -1), z, self._logp(mu, z), val

def _gae(rew: torch.Tensor, val: torch.Tensor, last: torch.Tensor, done: torch.Tensor, gamma: float, lam: float):
    adv, g = torch.zeros_like(rew), torch.zeros_like(last)
    for t in reversed(range(rew.shape[0])):
        nv, nt = (last if t == rew.shape[0] - 1 else val[t + 1]), 1.0 - done[t]
        g = rew[t] + gamma * nv * nt - val[t] + gamma * lam * nt * g
        adv[t] = g
    return adv, adv + val

@dataclass
class ControlResult:
    trajectory: Any; weights: torch.Tensor; scores: Dict[str, float]; selected: str; certificate_ok: bool; fallback: bool
    note: str = ""; up: Optional[torch.Tensor] = None; direction: Optional[torch.Tensor] = None

class EmbodiedMotorController:
    """DRL (PPO) self-balancing actor seeds the active-inference planner (free-energy refinement, verified 360 fps emission)."""
    def __init__(self, config: Optional[MotionConfig] = None, *, planner: Any = None, rig: Any = None, **overrides: Any):
        ail = _ail()
        self.cfg = replace(config or MotionConfig(), **overrides)
        self.ai_cfg = ail.ActiveInferenceConfig.tiny_local() if self.cfg.tiny else ail.ActiveInferenceConfig()
        for k, v in {"seed": self.cfg.seed, **(self.cfg.planner_overrides or {})}.items():
            try:
                setattr(self.ai_cfg, k, v)
            except AttributeError:
                continue
        self.planner = planner or ail.ActiveInferenceLagrangianPlanner(self.ai_cfg, rig or ail.biped_rig())
        self.ai_cfg = getattr(planner, "cfg", None) or getattr(planner, "config", None) or self.ai_cfg if planner is not None else self.ai_cfg
        if self.cfg.world_steps > 0:
            self.planner.train_world_model(self.cfg.world_steps)
        self.env = EmbodiedBalanceEnv(self.planner, self.cfg, self.ai_cfg)
        state, env, task = self.env.reset(1, TerrainBatch.uniform(1))
        obs = self.env.observe(state, env, task)
        self.device = obs.device
        self.policy = BalancePolicy(obs.shape[-1], self.env.K, self.cfg.drl_hidden).to(self.device)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.drl_lr)
    def train_policy(self, iterations: Optional[int] = None) -> Dict[str, float]:
        c, n = self.cfg, iterations or self.cfg.drl_iters
        B, H, K = c.drl_envs, c.drl_horizon, self.env.K
        gen, stats = torch.Generator().manual_seed(c.seed + 1), {}
        for it in range(n):
            terrain = TerrainBatch.sample(B, gen, difficulty=min(1.0, (it + 1) / max(n, 1)))
            state0, env, task = self.env.reset(B, terrain, gen)
            state, w_prev = state0, torch.full((B, K), 1.0 / K, device=self.device)
            obs, buf, infos = self.env.observe(state, env, task), {k: [] for k in ("obs", "z", "lp", "val", "rew", "done")}, []
            for _ in range(H):
                with torch.no_grad():
                    w, z, lp, val = self.policy.act(obs)
                state, rew, done, info = self.env.step(state, env, task, w, w_prev)
                for k, x in zip(buf, (obs, z, lp, val, rew.to(self.device), done.to(self.device).float())):
                    buf[k].append(x)
                infos.append(info)
                state, w_prev = _merge(state, state0, done), w
                obs = self.env.observe(state, env, task)
            with torch.no_grad():
                last = self.policy(obs)[1]
            T = {k: torch.stack(v) for k, v in buf.items()}
            adv, ret = _gae(T["rew"], T["val"], last, T["done"], c.gamma, c.gae_lambda)
            fl = {k: v.flatten(0, 1) for k, v in T.items() if k in ("obs", "z", "lp")}
            adv_f, ret_f = ((adv - adv.mean()) / (adv.std() + 1e-6)).flatten(), ret.flatten()
            for _ in range(c.ppo_epochs):
                for ch in torch.randperm(adv_f.numel(), generator=gen).split(max(adv_f.numel() // 2, 1)):
                    ch = ch.to(self.device)
                    lp, ent, val = self.policy.evaluate(fl["obs"][ch], fl["z"][ch])
                    ratio = torch.exp(lp - fl["lp"][ch])
                    pg = -torch.min(ratio * adv_f[ch], ratio.clamp(1 - c.ppo_clip, 1 + c.ppo_clip) * adv_f[ch]).mean()
                    loss = pg + 0.5 * F.mse_loss(val, ret_f[ch]) - 0.01 * ent.mean()
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                    self.opt.step()
            stats = {"reward": float(T["rew"].mean()), "fall_rate": float(T["done"].mean()), "loss": float(loss.detach()),
                     "foot_slide_cm_s": sum(i["foot_slide_cm_s"] for i in infos) / len(infos), "iterations": float(it + 1)}
        release_vram(self.device)
        return stats
    def rollout_policy(self, state: Any, env: Any, task: TaskSpec) -> torch.Tensor:
        ws, w_prev = [], torch.full((1, self.env.K), 1.0 / self.env.K, device=self.device)
        for _ in range(int(self.ai_cfg.horizon)):
            with torch.no_grad():
                w = self.policy.act(self.env.observe(state, env, task), deterministic=True)[0]
            ws.append(w[0])
            state = self.env.step(state, env, task, w, w_prev)[0]
            w_prev = w
        return torch.stack(ws)
    def control(self, state: Any = None, *, clip: str = "Walk", terrain: Optional[TerrainBatch] = None,
                direction: Optional[torch.Tensor] = None, source: str = "drl+active-inference") -> ControlResult:
        ail, pl = _ail(), self.planner
        state = state if state is not None else pl.initial_state(1)
        terrain = terrain or TerrainBatch.uniform(1)
        env = self.env.make_env(1, terrain)
        dev, dt = state.q.device, state.q.dtype
        com, g0 = self.env.com(state.q), pl.default_goal(state)
        d = com.new_tensor(direction).reshape(1, 3) if direction is not None else g0.target.reshape(-1, 3)[:1].to(dev, dt) - com
        d = d if float(d.norm()) > 1e-6 else torch.ones(1, 3, device=dev, dtype=dt)
        speed = com.new_full((1,), min(CLIP_SPECS[clip].speed, self.cfg.max_speed))
        task = self.env.make_task(state, env, d, speed, terrain.bump.to(dev, dt))
        horizon_s = float(self.ai_cfg.horizon) * float(self.ai_cfg.macro_frames) / float(self.ai_cfg.fps)
        tgt = (com[0] + task.goal_dir[0] * speed[0] * horizon_s).to(g0.target.device, g0.target.dtype).reshape(g0.target.shape)
        goal = _evolve(g0, target=tgt)
        w_drl = self.rollout_policy(state, env, task).to(dt)
        w, sel, scores, traj, ok, note = torch.full_like(w_drl, 1.0 / w_drl.shape[1]), "neutral", {}, None, False, ""
        try:
            cands = torch.stack([w_drl, w])
            rew, cost = pl.evaluate_sequences(cands, state, env, goal)
            sc = (rew - cost).reshape(-1)
            best = int(sc.argmax())
            w, sel = cands[best], ("drl", "neutral")[best]
            wr = pl.refine(w, state, env, goal)[0].detach().to(dt)
            rew2, cost2 = pl.evaluate_sequences(torch.stack([w, wr]), state, env, goal)
            sc2 = (rew2 - cost2).reshape(-1)
            if float(sc2[1]) > float(sc2[0]):
                w, sel = wr, sel + "+refined"
            scores = {"drl": float(sc[0]), "neutral": float(sc[1]), "selected": float(sc2.max())}
            traj = pl.emit(w, state, env, source)
            ok = bool(traj.certificate.ok)
        except Exception as exc:
            note = f"candidate path failed: {type(exc).__name__}: {exc}"
        fb = not ok
        if fb:
            traj = pl.run(goal, ail.default_interventions()[:1], state)
            ok, sel = bool(traj.certificate.ok), "planner-fallback"
        return ControlResult(traj, w, scores, sel, ok, fb, note, self.env.up(env)[0], task.goal_dir[0])
    def certify(self, seed: int = 0) -> Dict[str, float]:
        res = self.control(clip="Walk", terrain=TerrainBatch.uniform(1, 0.6, 0.1, 0.01))
        cert = res.trajectory.certificate
        out = {"trajectory_ok": float(bool(cert.ok)), "foot_slide_cm_s": float(cert.foot_slide_cm_s), "fallback": float(res.fallback),
               "policy_finite": float(all(bool(torch.isfinite(p).all()) for p in self.policy.parameters()))}
        out["planner_ok"] = float(self.planner.certify(seed).get("ok", 0.0))
        out["ok"] = float(out["trajectory_ok"] > 0 and out["foot_slide_cm_s"] < self.cfg.slide_max_cm_s and out["policy_finite"] > 0)
        return out
    def release(self) -> None:
        self.planner.release()
        release_vram(self.device)

@dataclass
class SynthesisResult:
    clip: MotionClip; control: ControlResult; certificate: ClipCertificate; ok: bool

def synthesize_embodied(clip: str = "Walk", *, gravity_scale: float = 1.0, slope: float = 0.0, bump: float = 0.0, seed: Optional[int] = None,
                        generator: Optional[MotionGenerator4D] = None, controller: Optional[EmbodiedMotorController] = None,
                        config: Optional[MotionConfig] = None) -> SynthesisResult:
    """Flow clip + DRL/active-inference trajectory under identical gravity/terrain; ok iff both foot slides < 0.5 cm/s."""
    gen = generator or MotionGenerator4D(config)
    ctl = controller or EmbodiedMotorController(gen.cfg)
    mc = gen.generate([clip], gravity=9.81 * gravity_scale, slope=slope, bump=bump, seed=seed)
    res = ctl.control(clip=clip, terrain=TerrainBatch.uniform(1, gravity_scale, math.atan(slope), bump))
    cert = gen.verify(mc)
    return SynthesisResult(mc, res, cert, bool(cert.ok and res.certificate_ok))
