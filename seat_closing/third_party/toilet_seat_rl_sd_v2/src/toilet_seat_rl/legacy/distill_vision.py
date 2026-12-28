"""Distil a state-based PPO teacher into a vision policy (arm RealSense RGB + proprioception) with DAgger.

    .venv/bin/python distill_vision.py --teacher runs/v3_real/best.pt --exp-name vis_v1

The student sees only what the real robot has: the arm RealSense colour image (OpenCV intrinsics of the LeRobot stream,
scaled to 128x96, the current and the previous frame) and its own joint state (qpos, qvel and the FK tool pose). It never
sees the seat angle or the toilet pose. Data come from the student's own rollouts (DAgger; the teacher drives with
probability beta, decayed to 0) labelled with the teacher's deterministic action; there are no human demonstrations.
Images are kept in a CPU ring buffer (uint8). Checkpoints: runs/<exp>/student_best.pt / student_last.pt.
"""
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
from toilet_seat_rl.checkpoints import atomic_save, fixed_evaluation_noise
import torch.nn as nn
import torch.nn.functional as F
import tyro

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toilet_seat_env as T  # noqa: E402
from train_ppo import Agent  # noqa: E402
from toilet_seat_rl.auxiliary import ReleaseTargets

PROPRIO = slice(0, 23)          # qpos 7, qvel 7, tip_pos 3, tip_rot6 6 (robot-only; the same layout in state mode)
# NB: a controller with state (use_target=True, e.g. pd_joint_target_delta_pos or a lag controller exposing get_state)
# inserts agent.controller.* right after qvel and shifts every index below; check_layout() refuses that.
def check_layout(env):
    """Check robot-only proprio inputs; return named state fields for the release targets."""
    u = env.unwrapped
    od = u.get_obs(u.get_info(), unflattened=True)
    names = []
    def walk(d, pre=''):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + k + '.')
            elif torch.is_tensor(v):
                names.extend([pre + k] * (v.shape[-1] if v.ndim > 1 else 1))
    walk(od)
    want = ['agent.qpos'] * 7 + ['agent.qvel'] * 7 + ['extra.tip_pos'] * 3 + ['extra.tip_rot6'] * 6
    assert names[:23] == want, f'obs[0:23] is not the student proprio layout: {sorted(set(names[:23]))}'
    return names


@dataclass
class Args:
    teacher: str = 'runs/v2_g095/best.pt'
    exp_name: str = 'vis_v1'
    num_envs: int = 128
    num_eval_envs: int = 64
    img_w: int = 128
    img_h: int = 96
    steps_per_iter: int = 40
    iters: int = 400
    buffer: int = 120_000
    batch: int = 256
    grad_steps: int = 60
    lr: float = 3e-4
    beta0: float = 1.0
    beta_decay_iters: int = 30
    eval_freq: int = 20
    env_kwargs: Optional[str] = None
    """JSON env kwargs; default = the teacher's training kwargs"""
    seed: int = 1
    out_dir: str = 'runs'
    eval_env_kwargs: Optional[str] = None
    """JSON merged over the env kwargs for the EVAL env only (e.g. '{"toilets": "heldout_fresh"}')"""
    init_student: Optional[str] = None
    """warm-start the student from this checkpoint (e.g. continue with visual domain randomisation)"""
    depth: bool = False
    """add the RealSense depth (0-2 m as uint8) as a 4th channel per frame"""
    band: bool = False
    """use the robot's colourised depth (0.35-0.45 m band, 3 channels, realsense_band.py) instead of metric depth:
    6 channels per frame (RGB + band); rendered at 2x and resized like on the robot"""
    bands: str = '0.35-0.45'
    """with --band: comma-separated depth bands, each a 3-channel colourised image, e.g. '0.35-0.45,0.45-1.5'"""
    no_rgb: bool = False
    """with --band: drop the RGB image (depth bands only)"""
    first_frame: bool = False
    """also feed the episode's FIRST frame (observe pose, whole toilet in view) and the joint angles at that moment:
    a memory of the toilet's geometry once the blade is close and the lip is out of view"""
    hook_weight: float = 3.0
    """extra loss weight for samples in the hook window (blade face < 6 cm from the hook point, seat < 5 deg)"""
    lr_min: float = 1e-5
    """cosine decay of the learning rate from lr to lr_min over the iterations"""
    aux_weight: float = 0.0
    """> 0: predict ten named release-task targets from visual/proprio features; never inputs to the actor."""
    aux_proprio: bool = True
    """Condition auxiliary targets in robot coordinates on the available proprio features."""
    depth_noise: str = 'v1'
    """with --band: depth-noise model, 'v1' = realsense_band.realistic_depth (hand-set), 'v3' = realistic_depth_v3
    (fitted to real robot D435 frames, runs/real_vs_sim/)"""
    max_episode_steps: Optional[int] = None
    """time limit of the train and eval envs (default: the env's registered one; the lag env needs ~600)"""
    keep_student_norm: bool = True
    """with init_student: keep its proprio scaling (p_mean / p_std, what the robot server applies) instead of copying
    the new teacher's RunningNorm, which a lag fine-tune changes (qvel)"""
    qvel_scale_dr: Optional[str] = None
    """'lo,hi': scale the student's qvel input (training batches only) by U(lo, hi) per sample, e.g. '0.5,1.1' if the
    sim's qvel per command still differs from the robot's (robot qvel/15 ~ 0.27 c_{k-1})"""


def widen_student_aux_input(source, own):
    source=dict(source)
    old,new=source.get('aux.0.weight'),own.get('aux.0.weight')
    if old is not None and new is not None and old.shape[1]==256 and new.shape[1]==384:
        source['aux.0.weight']=F.pad(old,(0,128))
    return source


class Student(nn.Module):
    def __init__(self, proprio_dim, act_dim, in_ch=6, hw=(96, 128), aux_dim=0,aux_proprio=False):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, in_ch, *hw)).shape[-1]
        self.img_fc = nn.Sequential(nn.Linear(n, 256), nn.ReLU())
        self.prop_fc = nn.Sequential(nn.Linear(proprio_dim, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(384, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, act_dim))
        self.register_buffer('p_mean', torch.zeros(proprio_dim))
        self.register_buffer('p_std', torch.ones(proprio_dim))
        self.aux_proprio=aux_proprio
        self.aux = nn.Sequential(nn.Linear(384 if aux_proprio else 256, 256), nn.ReLU(), nn.Linear(256, aux_dim)) if aux_dim else None

    @staticmethod
    def checkpoint_aux_proprio(checkpoint):
        weight=checkpoint['student'].get('aux.0.weight')
        return weight is not None and weight.shape[1]==384

    def forward_all(self, img_u8, proprio):
        x = img_u8.float() / 255.0 - 0.5
        f = self.img_fc(self.cnn(x))
        features=torch.cat([f, self.prop_fc((proprio - self.p_mean) / self.p_std)], -1)
        a = self.head(features)
        return a, (self.aux(features if self.aux_proprio else f) if self.aux is not None else None)

    def forward(self, img_u8, proprio):
        return self.forward_all(img_u8, proprio)[0]


def augment(img, cpf=3, rgb=True):
    """img (B, k*cpf, H, W) uint8 on GPU (k frames of RGB[D]) -> brightness/contrast/colour jitter on RGB, noise and
    holes on depth, and a small random shift (the same for both frames)."""
    B, C, H, W = img.shape
    x = img.float().view(B, C // cpf, cpf, H, W)
    gain = 1 + 0.25 * (torch.rand(B, 1, 1, 1, 1, device=img.device) * 2 - 1)
    bias = 20 * (torch.rand(B, 1, 1, 1, 1, device=img.device) * 2 - 1)
    col = 1 + 0.08 * (torch.rand(B, 1, 3, 1, 1, device=img.device) * 2 - 1)
    if rgb:
        x[:, :, :3] = (x[:, :, :3] * gain + bias) * col      # RGB only (always the first 3 channels of a frame)
    if cpf == 4 and rgb:                                            # RealSense-like depth: noise + dropout holes
        d = x[:, :, 3]
        d = d + 0.3 * torch.randn_like(d) * (d > 0)            # ~2 mm: D435 noise at 0.4 m
        holes = torch.rand(B, 1, H // 8, W // 8, device=img.device) < 0.04
        d = torch.where(F.interpolate(holes.float(), size=(H, W), mode='nearest').bool().expand_as(d), torch.zeros_like(d), d)
        x[:, :, 3] = d
    x = x.view(B, C, H, W)
    # per-sample shift of +-1 px (the same for all frames of a sample): a few mm at the lip, below the needed precision
    pad = 1
    x = F.pad(x, (pad, pad, pad, pad), mode='replicate')
    dx = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    dy = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    iy = (torch.arange(H, device=img.device)[None, :] + dy[:, None])            # (B, H)
    ix = (torch.arange(W, device=img.device)[None, :] + dx[:, None])            # (B, W)
    x = x[torch.arange(B, device=img.device)[:, None, None, None], torch.arange(C, device=img.device)[None, :, None, None],
          iy[:, None, :, None], ix[:, None, None, :]]
    return x.clamp(0, 255).round().to(torch.uint8)


IMG = dict(band=False, out_hw=None, bands=((0.35, 0.45),), rgb=True, noise='v1')   # set once per process: configure_images()


def parse_bands(s):
    return tuple(tuple(float(v) for v in b.split('-')) for b in str(s or '0.35-0.45').split(','))


def img_layout(a):
    """Channel groups of one frame for student args a (dataclass or dict): [('rgb', 3)] [+ bands | + depth]."""
    g = (lambda k, d=None: a.get(k, d)) if isinstance(a, dict) else (lambda k, d=None: getattr(a, k, d))
    out = [] if (g('band') and g('no_rgb')) else [('rgb', 3)]
    if g('band'):
        out += [(f'band:{lo:g}-{hi:g}', 3) for lo, hi in parse_bands(g('bands'))]
    elif g('depth'):
        out += [('depth', 1)]
    return out


def configure_images(band, out_hw, envs=(), bands='0.35-0.45', rgb=True, noise='v1'):
    """Switch get_img to the colourised-depth band(s) (and register the envs' dark-part ids for realistic holes);
    noise = the depth-noise model ('v1' or 'v3', see realsense_band)."""
    IMG.update(band=bool(band), out_hw=tuple(out_hw), bands=parse_bands(bands), rgb=bool(rgb), noise=noise or 'v1')
    if band:
        import realsense_band as RB
        for e in envs:
            if not rgb:
                from toilet_seat_rl.depth import DepthProcessor
                e.unwrapped.depth_processor = DepthProcessor(e,out_hw,parse_bands(bands),noise)
            else:
                RB.prepare(e)


def get_img(obs, depth=False, band=None, out_hw=None, env=None):
    """(N, C, H, W) uint8: RGB (3); + metric depth 0..2 m -> 0..255 (depth=True, 4); or + the robot's colourised
    0.35-0.45 m depth band (band=True, 6; the env renders at 2x and this resizes to out_hw)."""
    if env is not None and hasattr(env.unwrapped,'depth_processor'):
        return env.unwrapped.depth_processor.frame(obs)
    band = IMG['band'] if band is None else band
    if band:
        import realsense_band as RB
        return RB.band_frame(obs, out_hw or IMG['out_hw'], bands=IMG['bands'], rgb=IMG['rgb'], noise=IMG['noise'])
    sd = obs['sensor_data']['arm_realsense']
    rgb = sd['rgb'].permute(0, 3, 1, 2)
    if not depth:
        return rgb.contiguous()
    d = sd['depth'].permute(0, 3, 1, 2).float()                 # mm (int16)
    d8 = torch.clamp(d * (255.0 / 2000.0), 0, 255).round().to(torch.uint8)
    return torch.cat([rgb, d8], 1).contiguous()


def make_env(args, kw, n, env_id='ToiletSeatUp-v1', control_mode='pd_joint_delta_pos'):
    band = getattr(args, 'band', False)
    obs_mode = 'state+rgb+depth+segmentation' if band else ('state+rgb+depth' if getattr(args, 'depth', False) else 'state+rgb')
    if band and getattr(args,'no_rgb',False):
        obs_mode = 'state+depth+segmentation'
    cam = (2 * args.img_w, 2 * args.img_h) if band else (args.img_w, args.img_h)
    sim = dict(gpu_memory_config=dict(found_lost_pairs_capacity=2 ** 24, max_rigid_contact_count=2 ** 20,
                                      max_rigid_patch_count=2 ** 19, collision_stack_size=2 ** 27,
                                      temp_buffer_capacity=2 ** 23))
    tmax = getattr(args, 'max_episode_steps', None)
    if isinstance(kw.get('stall'), dict):            # JSON lists -> tuples (STALL_DEFAULTS ranges are unpacked)
        kw = dict(kw, stall={k: tuple(v) if isinstance(v, list) else v for k, v in kw['stall'].items()})
    env = gym.make(env_id, num_envs=n, obs_mode=obs_mode, sim_backend='physx_cuda',
                   control_mode=control_mode, arm_camera=True, camera_size=cam,
                   sim_config=sim, max_episode_steps=tmax, **kw)
    env.unwrapped.su_tmax = tmax or gym.registry[env_id].max_episode_steps     # read by evaluate()
    return env


class TeacherAsStudent(nn.Module):
    def __init__(self, teacher, t_dim=None):
        super().__init__()
        self.t = teacher
        self.t_dim = t_dim
        self.obs = None

    def forward(self, img, prop):
        return self.t.act(self.obs['state'][:, :self.t_dim])


@torch.no_grad()
@fixed_evaluation_noise
def evaluate(student, env, seed=4321, depth=False):
    u = env.unwrapped
    n, Tmax = u.num_envs, getattr(u, 'su_tmax', None) or gym.registry[u.spec.id].max_episode_steps
    obs, info = env.reset(seed=seed)
    img = get_img(obs, depth, env=env)
    prev = img.clone()
    first, q0 = img.clone(), obs['state'][:, 0:7].clone()
    ff = getattr(student, 'first_frame', False)
    done = torch.zeros(n, dtype=torch.bool, device=u.device)
    succ = torch.zeros(n, device=u.device)
    fail = torch.zeros(n, device=u.device)
    fail_stall = torch.zeros(n, device=u.device)      # failures with the arm at a partition / the door leaf
    max_th = torch.zeros(n, device=u.device)
    side = torch.zeros(n, device=u.device)            # blade face y at the first blade-seat contact (+ = toilet +y)
    t_end = torch.zeros(n, device=u.device)
    guard = torch.zeros(n, device=u.device)           # episodes with a step the robot's streaming guard would reject
    for t in range(Tmax):
        if isinstance(student, TeacherAsStudent):
            student.obs = obs
        a = student(torch.cat([img, prev] + ([first] if ff else []), 1),
                    torch.cat([obs['state'][:, PROPRIO]] + ([q0] if ff else []), 1))
        obs, r, term, trunc, info = env.step(a)
        prev, img = img, get_img(obs, depth, env=env)
        live = ~done
        max_th = torch.where(live, torch.maximum(max_th, info['closing_progress']), max_th)
        side = torch.where(live & (side == 0) & (info['blade_seat_force'] > 0.5), torch.sign(info['face'][:, 1]), side)
        if 'guard_violation' in info:
            guard = torch.where(live, torch.maximum(guard, info['guard_violation'].float()), guard)
        end = live & (term | (t == Tmax - 1))
        t_end[end] = t + 1
        succ[end] = info['success'][end].float()
        fail[end] = info['fail'][end].float()
        if 'stall_clearance' in info:
            fail_stall[end] = (info['fail'][end] & (info['stall_clearance'][end] < 0.01)).float()
        done |= end
        if done.all():
            break
    res = dict(success=succ.mean().item(), fail=fail.mean().item(), max_theta_deg=(max_th.mean() * 180 / np.pi).item(),
               side_plus=(side > 0).float().mean().item(), side_minus=(side < 0).float().mean().item(),
               len_success=t_end[succ > 0].median().item() if (succ > 0).any() else float('nan'))
    if getattr(u, 'stall', None) is not None:
        res['fail_stall'] = fail_stall.mean().item()
    if getattr(u, 'arm_stream', None) is not None:
        res['guard'] = guard.mean().item()
    return res


def main(args: Args):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out_dir, args.exp_name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda')
    ck = torch.load(args.teacher, map_location=dev, weights_only=False)
    targs = ck.get('args', {})
    kw = json.loads(targs.get('env_kwargs', '{}'))
    kw.update(json.loads(args.env_kwargs or '{}'))
    env_id = targs.get('env_id', 'ToiletSeatUp-v1')
    cmode = targs.get('control_mode', 'pd_joint_delta_pos')
    env = make_env(args, kw, args.num_envs, env_id, cmode)
    ekw = dict(kw)
    ekw.update(json.loads(args.eval_env_kwargs or '{}'))
    eval_env = make_env(args, ekw, args.num_eval_envs, env_id, cmode)
    configure_images(args.band, (args.img_h, args.img_w), (env, eval_env), args.bands, not args.no_rgb, args.depth_noise)
    u = env.unwrapped
    obs, info = env.reset(seed=args.seed)
    obs_dim = obs['state'].shape[-1]
    act_dim = env.action_space.shape[-1]
    layout_names = check_layout(env)
    # the teacher reads its own first t_dim obs dims (obs appended after its training, e.g. stall_obs, are not its input)
    t_dim = ck['agent']['norm.mean'].shape[0] if targs.get('norm_obs', True) else obs_dim
    assert t_dim <= obs_dim, f'teacher expects {t_dim} obs dims, the env gives {obs_dim} (stall_obs / lag obs missing?)'
    teacher = Agent(t_dim, act_dim, targs.get('hidden', 256), norm_obs=targs.get('norm_obs', True)).to(dev)
    teacher.load_state_dict(ck['agent'])
    teacher.eval()
    t_act = lambda st: teacher.act(st[:, :t_dim])
    lay = img_layout(args)
    cpf = sum(c for _, c in lay)
    aux_tgt = ReleaseTargets.from_env(env,layout_names) if args.aux_weight>0 else None
    aux_dim = aux_tgt.dim if aux_tgt is not None else 0
    nfr = 3 if args.first_frame else 2
    pdim = PROPRIO.stop - PROPRIO.start + (7 if args.first_frame else 0)
    student = Student(pdim, act_dim, in_ch=nfr * cpf, hw=(args.img_h, args.img_w), aux_dim=aux_dim,aux_proprio=args.aux_proprio).to(dev)
    student.first_frame = args.first_frame
    if targs.get('norm_obs', True):              # proprio scaling from the teacher's running statistics
        idx_p = list(range(PROPRIO.start, PROPRIO.stop)) + (list(range(0, 7)) if args.first_frame else [])
        student.p_mean.copy_(teacher.norm.mean[idx_p])
        student.p_std.copy_(torch.sqrt(teacher.norm.var[idx_p] + 1e-8).clamp(min=1e-3))
    if args.init_student:
        sd = torch.load(args.init_student, map_location=dev, weights_only=False)['student']
        own = student.state_dict()                 # load what fits (the first conv / aux head may differ in shape)
        sd=widen_student_aux_input(sd,own)
        fit = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        w_old, w_new = sd.get('cnn.0.weight'), own['cnn.0.weight']
        old_lay = img_layout(torch.load(args.init_student, map_location='cpu', weights_only=False)['args'])
        if w_old is not None and old_lay != lay:      # channel layout changed (even if the shape did not): remap
            fit.pop('cnn.0.weight', None)
            ocpf, nfr = sum(c for _, c in old_lay), w_new.shape[1] // cpf
            off = lambda L: {n: sum(c for _, c in L[:k]) for k, (n, _) in enumerate(L)}
            oo, no = off(old_lay), off(lay)
            w = torch.zeros_like(w_new)            # same-named channel groups carried over per frame, new ones start at 0
            for fr in range(min(2, nfr)):
                for name, c in lay:
                    if name in oo:
                        w[:, fr * cpf + no[name]:fr * cpf + no[name] + c] = w_old[:, fr * ocpf + oo[name]:fr * ocpf + oo[name] + c]
            print('init conv1 groups carried over:', [n for n, _ in lay if n in oo], 'new:', [n for n, _ in lay if n not in oo], flush=True)
            fit['cnn.0.weight'] = w
            fit['cnn.0.bias'] = sd['cnn.0.bias']
        student.load_state_dict(fit, strict=False)
        print(f'init_student: loaded {len(fit)}/{len(own)} tensors', flush=True)
        if aux_dim and not all(k in fit for k in ('aux.2.weight', 'aux.2.bias')):
            print('WARNING: the aux head was not carried over (shape change): it starts untrained', flush=True)
        if args.keep_student_norm and 'p_mean' in fit:
            print('init_student: keeping its proprio scaling (p_mean / p_std)', flush=True)
        elif targs.get('norm_obs', True):          # keep the CURRENT teacher's proprio scaling
            idx_p = list(range(PROPRIO.start, PROPRIO.stop)) + (list(range(0, 7)) if args.first_frame else [])
            student.p_mean.copy_(teacher.norm.mean[idx_p])
            student.p_std.copy_(torch.sqrt(teacher.norm.var[idx_p] + 1e-8).clamp(min=1e-3))
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    tev = evaluate(TeacherAsStudent(teacher, t_dim), eval_env, depth=args.depth)
    print('teacher in the vision env:', json.dumps(tev), flush=True)
    with open(os.path.join(out, 'args.json'), 'w') as f:
        json.dump(asdict(args) | dict(env_kwargs_used=kw, env_id=env_id, control_mode=cmode, teacher_obs_dim=t_dim,
                                      env_obs_dim=obs_dim), f, indent=1)
    log = open(os.path.join(out, 'metrics.jsonl'), 'a')
    log.write(json.dumps(dict(teacher_eval=tev)) + '\n')

    H, W = args.img_h, args.img_w
    B_img = torch.zeros(args.buffer, nfr * cpf, H, W, dtype=torch.uint8).pin_memory()
    B_aux = torch.zeros(args.buffer, max(aux_dim, 1), dtype=torch.float16)
    B_prop = torch.zeros(args.buffer, pdim)
    B_act = torch.zeros(args.buffer, act_dim)
    B_w = torch.ones(args.buffer)
    w_cur = torch.ones(u.num_envs, device=dev)
    size, ptr = 0, 0
    img = get_img(obs, args.depth, env=env)
    prev = img.clone()
    first, q0 = img.clone(), obs['state'][:, 0:7].clone()
    best = (-1.0,-1.0)
    t0 = time.time()
    for it in range(1, args.iters + 1):
        beta = max(0.0, args.beta0 * (1 - (it - 1) / max(1, args.beta_decay_iters)))
        # ---- rollout (student acts; teacher with prob. beta per env and step), teacher labels
        with torch.no_grad():
            for t in range(args.steps_per_iter):
                s_in = torch.cat([img, prev] + ([first] if args.first_frame else []), 1)
                prop = torch.cat([obs['state'][:, PROPRIO]] + ([q0] if args.first_frame else []), 1)
                a_t = torch.clamp(t_act(obs['state']), -1, 1)
                a_s = student(s_in, prop)
                use_t = torch.rand(u.num_envs, 1, device=dev) < beta
                a = torch.where(use_t, a_t, a_s)
                n = u.num_envs
                idx = (torch.arange(n) + ptr) % args.buffer
                B_img[idx] = s_in.cpu()
                B_prop[idx] = prop.cpu()
                B_act[idx] = a_t.cpu()
                B_w[idx] = w_cur.cpu()
                if aux_dim:
                    B_aux[idx] = aux_tgt(obs['state']).half().cpu()
                ptr = (ptr + n) % args.buffer
                size = min(size + n, args.buffer)
                obs, r, term, trunc, info = env.step(a)
                done = term | trunc
                w_cur = 1 + args.hook_weight * ((info['d_hook'] < 0.06) & (info['closing_progress'] < 5 * np.pi / 180)).float()
                w_cur = torch.where(done, torch.ones_like(w_cur), w_cur)
                if done.any():                                          # ManiSkill raw env: reset finished envs
                    ids = torch.nonzero(done).flatten()
                    obs, _ = env.reset(options=dict(env_idx=ids))
                new = get_img(obs, args.depth, env=env)
                prev = torch.where(done[:, None, None, None], new, img)
                img = new
                first = torch.where(done[:, None, None, None], img, first)
                q0 = torch.where(done[:, None], obs['state'][:, 0:7], q0)
        # ---- train on the aggregated data
        tl, tl_bc, tl_aux = 0.0, 0.0, 0.0
        qv_dr = [float(v) for v in args.qvel_scale_dr.split(',')] if args.qvel_scale_dr else None
        lr_it = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + np.cos(np.pi * (it - 1) / max(1, args.iters - 1)))
        for gr in opt.param_groups:
            gr['lr'] = lr_it
        for g in range(args.grad_steps):
            j = torch.randint(0, size, (args.batch,))
            x = augment(B_img[j].to(dev, non_blocking=True), cpf, rgb=not args.no_rgb)
            pj = B_prop[j].to(dev)
            if qv_dr:                                 # robustness to the sim / robot qvel-per-command mismatch
                pj[:, 7:14] *= qv_dr[0] + (qv_dr[1] - qv_dr[0]) * torch.rand(len(pj), 1, device=dev)
            pred, aux = student.forward_all(x, pj)
            wj = B_w[j].to(dev)
            l_bc = ((pred - B_act[j].to(dev)) ** 2).mean(-1).mul(wj).sum() / wj.sum()
            loss = l_bc
            if aux_dim:
                l_aux = F.mse_loss(aux, B_aux[j].to(dev).float())
                loss = loss + args.aux_weight * l_aux
                tl_aux += l_aux.item()
            tl_bc += l_bc.item()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            tl += loss.item()
        g = max(1, args.grad_steps)
        rec = dict(it=it, beta=round(beta, 3), loss=tl / g, bc=tl_bc / g, aux=tl_aux / g, buffer=size,
                   t=round(time.time() - t0))
        if it % args.eval_freq == 0 or it == args.iters:
            ev = evaluate(student, eval_env, depth=args.depth)
            rec['eval'] = ev
            meta = dict(student=student.state_dict(), optimizer=opt.state_dict(),
                        rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),
                        args=asdict(args), env_kwargs=kw, env_id=env_id, control_mode=cmode,
                        it=it, eval=ev, aux_dim=aux_dim, max_episode_steps=args.max_episode_steps,
                        **(aux_tgt.meta() if aux_tgt is not None else {}))
            atomic_save(meta, os.path.join(out, 'student_last.pt'))
            if (ev['success'],-ev['fail']) >= best:
                best = (ev['success'],-ev['fail'])
                atomic_save(meta, os.path.join(out, 'student_best.pt'))
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if it % 5 == 0 or 'eval' in rec:
            print(json.dumps(rec), flush=True)
    env.close()
    eval_env.close()


if __name__ == '__main__':
    main(tyro.cli(Args))
