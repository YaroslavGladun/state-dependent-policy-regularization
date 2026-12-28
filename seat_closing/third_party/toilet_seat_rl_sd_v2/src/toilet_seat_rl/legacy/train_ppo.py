"""PPO (GPU, state observations) for ToiletSeatUp-v1, from scratch - no demonstrations.

    .venv/bin/python train_ppo.py --exp-name su_v1 --num-envs 1024 --total-timesteps 30000000
    .venv/bin/python train_ppo.py --evaluate --checkpoint runs/su_v1/best.pt --num-eval-envs 256

Built on baselines/ppo/ppo_min.py (same algorithm and defaults as ManiSkill's ppo.py) with, for this task:
  - failures (forbidden contact) are true terminal states: no bootstrap; success / time limit bootstrap V(final obs)
  - running observation normalisation (stored in the checkpoint)
  - evaluation = the FIRST episode of every eval env (no bias toward short episodes): success / fail / tipped rates,
    max seat angle, time to success; best checkpoint by eval success (then by fewer failures)
Metrics: stdout + runs/<exp>/metrics.jsonl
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
from toilet_seat_rl.checkpoints import atomic_save
import torch.nn as nn
import tyro

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toilet_seat_env  # noqa: E402,F401  (registers ToiletSeatUp-v1)
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv  # noqa: E402


@dataclass
class Args:
    env_id: str = 'ToiletSeatUp-v1'
    control_mode: str = 'pd_joint_delta_pos'
    env_kwargs: str = '{}'
    """JSON dict of extra env kwargs (e.g. '{"base_yaw_noise": 5}')"""
    num_envs: int = 1024
    num_eval_envs: int = 128
    num_steps: int = 50
    total_timesteps: int = 30_000_000
    gamma: float = 0.9
    gae_lambda: float = 0.9
    learning_rate: float = 3e-4
    anneal_lr: bool = False
    update_epochs: int = 4
    num_minibatches: int = 32
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.001
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = 0.1
    reward_scale: float = 1.0
    hidden: int = 256
    norm_obs: bool = True
    init_logstd: float = -0.5
    eval_freq: int = 20
    """evaluate every N iterations"""
    seed: int = 1
    out_dir: str = 'runs'
    exp_name: Optional[str] = None
    checkpoint: Optional[str] = None
    """initial weights (fine-tuning / evaluation)"""
    resume_training: bool = False
    episodic: bool = False
    """Do not bootstrap success or horizon termination for the finite-horizon objective."""
    reset_critic: bool = False
    critic_warmup_iters: int = 0
    evaluate: bool = False
    penalty_ramp: Optional[str] = None
    """'start,end' env steps: the env's realism penalties / retreat requirement ramp linearly from 0 to 1 (eval: 1)"""
    eval_env_kwargs: Optional[str] = None
    """JSON dict merged over env_kwargs for the eval env only (e.g. other toilets)"""
    reset_logstd: Optional[float] = None
    """after loading a checkpoint, set the policy log-std to this value (re-exploration for a new task distribution)"""
    norm_freeze_first: int = 0
    """keep the RunningNorm mean / var of the first N obs dims at the checkpoint's values (71: the vision student's aux
    target obs[23:71] and the robot's done-rule constants, BLADE_TO_SEAT mean / std of obs[35], stay valid)"""


def mlp(inp, out, hidden, out_gain=np.sqrt(2)):
    def lin(i, o, g=np.sqrt(2)):
        layer = nn.Linear(i, o)
        nn.init.orthogonal_(layer.weight, g)
        nn.init.zeros_(layer.bias)
        return layer
    return nn.Sequential(lin(inp, hidden), nn.Tanh(), lin(hidden, hidden), nn.Tanh(), lin(hidden, hidden), nn.Tanh(),
                         lin(hidden, out, out_gain))


class RunningNorm(nn.Module):
    """Running mean/std z-scoring; dims in `fixed` (already bounded O(1) features) pass through unchanged."""
    def __init__(self, dim, clip=10.0, fixed=None):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(1e-4))
        self.register_buffer('fixed', torch.zeros(dim, dtype=torch.bool) if fixed is None else fixed.clone())
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        z = torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)
        return torch.where(self.fixed, x, z)


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, init_logstd=-0.5, norm_obs=True, fixed=None):
        super().__init__()
        self.norm = RunningNorm(obs_dim, fixed=fixed) if norm_obs else nn.Identity()
        self.critic = mlp(obs_dim, 1, hidden, 1.0)
        self.actor_mean = mlp(obs_dim, act_dim, hidden, 0.01 * np.sqrt(2))
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), init_logstd))

    def value(self, x):
        return self.critic(self.norm(x)).squeeze(-1)

    def dist(self, x):
        mean = self.actor_mean(self.norm(x))
        return torch.distributions.Normal(mean, self.actor_logstd.expand_as(mean).exp())

    def act(self, x):
        return self.actor_mean(self.norm(x))


def obs_fixed_mask(env):
    """Flattened-obs mask of the env's NO_NORM_KEYS (same recursion order as ManiSkill's flatten_state_dict)."""
    u = env.unwrapped
    obs = u.get_obs(u.get_info(), unflattened=True)
    keys = set(getattr(u, 'NO_NORM_KEYS', ()))
    mask = []

    def walk(d):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v)
            elif torch.is_tensor(v):
                mask.extend([k in keys] * (v.shape[-1] if v.ndim > 1 else 1))
    walk(obs)
    return torch.tensor(mask, dtype=torch.bool)


@torch.no_grad()
def widen_state_dict(agent, sd, env):
    """Load a checkpoint trained on the first d0 obs dims into an agent with more inputs: the new first-layer columns
    are zero (the policy and value are exactly the old ones at the start), the old dims keep their normaliser stats,
    the new dims get mean / var of the env's reset observations. Old dims that were (nearly) constant in the old task
    (v8: the hinge height) are re-initialised the same way, and the shared count is capped at 2M samples so the
    statistics follow the new task distribution within ~40 iterations."""
    d0 = sd['norm.mean'].shape[0]
    own = agent.state_dict()
    for k, v in sd.items():
        if k in ('norm.fixed',):
            continue
        if k.endswith('0.weight') and v.shape[1] == d0 and own[k].shape[1] > d0:
            w = torch.zeros_like(own[k])
            w[:, :d0] = v
            own[k] = w
        elif k in ('norm.mean', 'norm.var'):
            own[k][:d0] = v
        else:
            own[k] = v
    if d0==88 and own['norm.mean'].numel()==96 and getattr(env.unwrapped,'collision_observations',False):
        own['norm.mean'][d0:]=0;own['norm.var'][d0:]=1
        own['norm.fixed'][:d0]=sd['norm.fixed'];own['norm.fixed'][d0:]=True
        agent.load_state_dict(own)
        print('Appended eight explicitly scaled release-geometry features; original policy and normalizer preserved',flush=True)
        return
    obs, _ = env.reset(seed=4321)
    own['norm.mean'][d0:] = obs[:, d0:].mean(0)
    own['norm.var'][d0:] = obs[:, d0:].var(0, unbiased=False).clamp(min=1e-6)
    degen = torch.nonzero(own['norm.var'][:d0] < 1e-8).flatten()
    if len(degen):
        own['norm.mean'][degen] = obs[:, degen].mean(0)
        own['norm.var'][degen] = obs[:, degen].var(0, unbiased=False).clamp(min=1e-6)
        print(f'widen: re-initialised normaliser stats of constant old dims {degen.tolist()}', flush=True)
    own['norm.count'] = torch.clamp(own['norm.count'], max=2e6)
    agent.load_state_dict(own)
    print(f'widened checkpoint: obs {d0} -> {own["norm.mean"].shape[0]} (new input weights = 0)', flush=True)


def make_env(args, n, eval_env=False, **extra):
    kw = json.loads(args.env_kwargs)
    if eval_env and args.eval_env_kwargs:
        kw.update(json.loads(args.eval_env_kwargs))
    kw.update(extra)
    return gym.make(args.env_id, num_envs=n, obs_mode='state', sim_backend='physx_cuda', render_mode=None,
                    control_mode=args.control_mode, **kw)


@torch.no_grad()
def evaluate(agent, env, deterministic=True, seed=12345):
    """First episode of every env. env = raw ManiSkill env (no auto-reset wrapper)."""
    u = env.unwrapped
    n, T = u.num_envs, gym.registry[u.spec.id].max_episode_steps or 200
    obs, info = env.reset(seed=seed)
    done = torch.zeros(n, dtype=torch.bool, device=u.device)
    res = {k: torch.zeros(n, device=u.device) for k in ('success', 'fail', 'tipped', 'max_theta', 'len', 'ret')}
    for t in range(T):
        a = agent.act(obs) if deterministic else agent.dist(obs).sample()
        obs, r, term, trunc, info = env.step(a)
        live = ~done
        res['ret'] += r * live
        res['max_theta'] = torch.where(live, torch.maximum(res['max_theta'], info['closing_progress']), res['max_theta'])
        res['tipped'] = torch.where(live, torch.maximum(res['tipped'], info['tipped'].float()), res['tipped'])
        end = live & (term | (t == T - 1))
        res['success'][end] = info['success'][end].float()
        res['fail'][end] = info['fail'][end].float()
        res['len'][end] = t + 1
        if 'guard_violation' in info:           # the robot's streaming step guard would have rejected a step
            res.setdefault('guard', torch.zeros(n, device=u.device))
            res['guard'] = torch.where(live, torch.maximum(res['guard'], info['guard_violation'].float()), res['guard'])
        done |= end
        if done.all():
            break
    out = {k: v.mean().item() for k, v in res.items()}
    out['max_theta_deg'] = out.pop('max_theta') * 180 / np.pi
    s = res['success'] > 0
    out['len_success'] = res['len'][s].mean().item() if s.any() else float('nan')
    return out


def main(args: Args):
    if args.reset_critic and args.resume_training:
        raise ValueError('A critic reset requires weight transfer with a fresh optimizer')
    run = args.exp_name or f'su_{int(time.time())}'
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out_dir, run)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda')
    eval_env = make_env(args, args.num_eval_envs, eval_env=True)
    obs_dim = int(np.prod(eval_env.single_observation_space.shape)) if hasattr(eval_env, 'single_observation_space') \
        else eval_env.observation_space.shape[-1]
    act_dim = eval_env.action_space.shape[-1]
    eval_env.reset(seed=0)
    fixed = obs_fixed_mask(eval_env)
    assert len(fixed) == obs_dim, (len(fixed), obs_dim)
    print(f'obs {obs_dim} (un-normalised dims: {int(fixed.sum())}), act {act_dim}', flush=True)
    agent = Agent(obs_dim, act_dim, args.hidden, args.init_logstd, args.norm_obs, fixed).to(dev)
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
        sd = ck['agent'] if 'agent' in ck else ck
        if sd['norm.mean'].shape[0] < obs_dim:
            widen_state_dict(agent, sd, eval_env)
        else:
            agent.load_state_dict(sd)
        if args.reset_logstd is not None:
            with torch.no_grad():
                agent.actor_logstd.fill_(args.reset_logstd)
    k_fz = args.norm_freeze_first if (args.checkpoint and args.norm_obs) else 0
    if args.reset_critic:
        nn.init.zeros_(agent.critic[-1].weight)
        nn.init.zeros_(agent.critic[-1].bias)
    if k_fz:
        fz_mean, fz_var = agent.norm.mean[:k_fz].clone(), agent.norm.var[:k_fz].clone()
    if args.evaluate:
        print(json.dumps(evaluate(agent, eval_env)))
        return
    envs = ManiSkillVectorEnv(make_env(args, args.num_envs), args.num_envs, ignore_terminations=False,
                              record_metrics=True)
    with open(os.path.join(out, 'args.json'), 'w') as f:
        json.dump(asdict(args), f, indent=1)
    log = open(os.path.join(out, 'metrics.jsonl'), 'a')
    opt = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    if args.resume_training and args.checkpoint:
        opt.load_state_dict(ck['optimizer'])
        for group in opt.param_groups:
            group['lr'] = args.learning_rate

    N, T = args.num_envs, args.num_steps
    batch = N * T
    mb = batch // args.num_minibatches
    iters = max(1, args.total_timesteps // batch)
    B_obs = torch.zeros(T, N, obs_dim, device=dev)
    B_act = torch.zeros(T, N, act_dim, device=dev)
    B_logp, B_rew, B_val, B_done, B_fval = (torch.zeros(T, N, device=dev) for _ in range(5))
    obs, _ = envs.reset(seed=args.seed)
    if args.resume_training and args.checkpoint:
        torch.set_rng_state(ck['rng_cpu'].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in ck['rng_cuda']])
        if 'rng_numpy' in ck:np.random.set_state(ck['rng_numpy'])
    ep_max_theta = torch.zeros(N, device=dev)
    ep_tipped = torch.zeros(N, device=dev)
    gstep, t0, best = (ck['step'] if args.resume_training and args.checkpoint else 0), time.time(), None
    start_step = gstep
    first_it = gstep // batch + 1

    def save(name, it, ev=None):
        atomic_save(dict(agent=agent.state_dict(), optimizer=opt.state_dict(), args=asdict(args), it=it, step=gstep, eval=ev,
                        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),rng_numpy=np.random.get_state()),
                   os.path.join(out, name))

    for it in range(first_it, iters + 1):
        if it == first_it or it % args.eval_freq == 1 or it == iters:
            ev = evaluate(agent, eval_env)
            print(f'[eval it {it} step {gstep}] ' + ' '.join(f'{k}={v:.3f}' for k, v in ev.items()), flush=True)
            log.write(json.dumps(dict(it=it, step=gstep, eval=ev)) + '\n')
            log.flush()
            key = (ev['success'], -ev['fail'], -ev['len_success'] if np.isfinite(ev['len_success']) else -float('inf'))
            if best is None or key > best:
                best = key
                save('best.pt', it, ev)
            save('last.pt', it, ev)
        if args.penalty_ramp:
            a0, a1 = (float(v) for v in args.penalty_ramp.split(','))
            envs.unwrapped.penalty_scale = float(np.clip((gstep - a0) / max(a1 - a0, 1.0), 0.0, 1.0))
        if args.anneal_lr:
            opt.param_groups[0]['lr'] = args.learning_rate * (1 - (it - 1) / iters)
        t_roll = time.time()
        B_fval.zero_()
        ep = {}
        with torch.no_grad():
            for t in range(T):
                if args.norm_obs:
                    agent.norm.update(obs)
                    if k_fz:
                        agent.norm.mean[:k_fz], agent.norm.var[:k_fz] = fz_mean, fz_var
                B_obs[t] = obs
                d = agent.dist(obs)
                a = d.sample()
                B_act[t], B_logp[t], B_val[t] = a, d.log_prob(a).sum(-1), agent.value(obs)
                obs, rew, term, trunc, info = envs.step(a)
                done = term | trunc
                B_rew[t] = rew * args.reward_scale
                B_done[t] = done.float()
                if '_final_info' in info:
                    m = info['_final_info']
                    fi = info['final_info']
                    ep_max_theta = torch.maximum(ep_max_theta, fi['closing_progress'])
                    ep_tipped = torch.maximum(ep_tipped, fi['tipped'].float())
                    boot = m & ~fi['fail'] & (not args.episodic)
                    if boot.any():
                        B_fval[t, boot] = agent.value(info['final_observation'][boot])
                    for k, v in fi['episode'].items():
                        ep.setdefault(k, []).append(v[m].float())
                    ep.setdefault('max_theta_deg', []).append(ep_max_theta[m] * 180 / np.pi)
                    ep.setdefault('tipped', []).append(ep_tipped[m])
                    ep_max_theta[m] = 0
                    ep_tipped[m] = 0
                    live_ = ~m
                    ep_max_theta[live_] = torch.maximum(ep_max_theta[live_], info['closing_progress'][live_])
                    ep_tipped[live_] = torch.maximum(ep_tipped[live_], info['tipped'][live_].float())
                else:
                    ep_max_theta = torch.maximum(ep_max_theta, info['closing_progress'])
                    ep_tipped = torch.maximum(ep_tipped, info['tipped'].float())
            next_val = agent.value(obs)
        gstep += batch
        roll_s = time.time() - t_roll
        with torch.no_grad():
            adv = torch.zeros_like(B_rew)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else B_val[t + 1]
                nv = (1 - B_done[t]) * nv + B_fval[t]
                delta = B_rew[t] + args.gamma * nv - B_val[t]
                last = delta + args.gamma * args.gae_lambda * (1 - B_done[t]) * last
                adv[t] = last
            ret = adv + B_val
        f_obs, f_act, f_logp = B_obs.reshape(batch, -1), B_act.reshape(batch, -1), B_logp.reshape(batch)
        f_adv, f_ret = adv.reshape(batch), ret.reshape(batch)
        t_upd = time.time()
        stop = False
        for _ in range(args.update_epochs):
            perm = torch.randperm(batch, device=dev)
            for s in range(0, batch, mb):
                i = perm[s:s + mb]
                d = agent.dist(f_obs[i])
                logp = d.log_prob(f_act[i]).sum(-1)
                ratio = (logp - f_logp[i]).exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (logp - f_logp[i])).mean()
                a_ = f_adv[i]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                vl = 0.5 * ((agent.value(f_obs[i]) - f_ret[i]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                warming_critic = it-first_it < args.critic_warmup_iters
                loss = args.vf_coef*vl if warming_critic else pg + args.vf_coef * vl - args.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
                if args.target_kl is not None and approx_kl > args.target_kl:
                    stop = True
                    break
            if stop:
                break
        upd_s = time.time() - t_upd
        tr = {k: torch.cat(v).mean().item() for k, v in ep.items() if v}
        sps = (gstep - start_step) / (time.time() - t0)
        rec = dict(it=it, step=gstep, sps=round(sps), rollout_fps=round(batch / roll_s), update_s=round(upd_s, 2),
                   value_loss=vl.item(), policy_loss=pg.item(), approx_kl=approx_kl.item(),
                   std=agent.actor_logstd.exp().mean().item(), rew_mean=B_rew.mean().item(), train=tr,
                   penalty_scale=getattr(envs.unwrapped, 'penalty_scale', 1.0))
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if it % 5 == 0 or it == 1:
            print(f'it {it}/{iters} step {gstep} SPS {sps:.0f} rew {B_rew.mean().item():.3f} std {rec["std"]:.3f} '
                  + ' '.join(f'{k}={tr[k]:.3f}' for k in ('success_once', 'fail_once', 'max_theta_deg', 'tipped',
                                                          'episode_len') if k in tr), flush=True)
    save('final.pt', iters)
    print('done; best eval (success, -fail) =', best, flush=True)
    envs.close()
    eval_env.close()


if __name__ == '__main__':
    main(tyro.cli(Args))
