"""Shared benchmark interface. Object state is never included in visual inputs."""
import hashlib
import json
import os
import random
import signal
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
import mani_skill.envs
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device('cuda')
STOP = False
STATE_DIM, PROPRIO_DIM, ACTION_DIM, IMAGE_SIZE = 42, 28, 4, 128


def stop_handler(signum, frame):
    global STOP
    STOP = True


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)


class PickCubeResetObservation(gym.ObservationWrapper):
    """Clear stale GPU grasp contacts at PickCube's open-gripper reset only.

    Teleporting actors on reset leaves cached contacts from the prior episode.
    The standard PickCube reset places the cube away from the open fingers.
    No physics step, action, reward, horizon, or post-step contact is changed.
    """
    def observation(self, obs):
        reset = self.unwrapped.elapsed_steps == 0
        if isinstance(obs, torch.Tensor):
            assert obs.shape[-1] == STATE_DIM
            obs = obs.clone()
            obs[:, 18] = torch.where(reset, 0., obs[:, 18])
        else:
            obs = {**obs, 'extra': dict(obs['extra'])}
            grasp = obs['extra']['is_grasped']
            obs['extra']['is_grasped'] = torch.where(reset, 0, grasp).to(grasp.dtype)
        return obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if 'is_grasped' in info:
            info = dict(info)
            grasp = info['is_grasped']
            info['is_grasped'] = torch.where(self.unwrapped.elapsed_steps == 0, 0, grasp).to(grasp.dtype)
        return self.observation(obs), info


def make_env(n=64, visual=False, metrics=True):
    e = gym.make('PickCube-v1', num_envs=n, obs_mode='depth' if visual else 'state',
                 control_mode='pd_ee_delta_pos', sim_backend='gpu', render_backend='gpu',
                 reward_mode='normalized_dense', reconfiguration_freq=0,
                 sensor_configs={'width': IMAGE_SIZE, 'height': IMAGE_SIZE})
    return ManiSkillVectorEnv(PickCubeResetObservation(e), ignore_terminations=True, record_metrics=metrics)


def state_from_env(e):
    u = e.unwrapped
    tcp, obj, goal = u.agent.tcp_pose, u.cube.pose, u.goal_site.pose.p
    return torch.cat([u.agent.robot.get_qpos(), u.agent.robot.get_qvel(),
                      (u.agent.is_grasping(u.cube) & (u.elapsed_steps > 0)).float()[:, None], tcp.raw_pose,
                      goal, obj.raw_pose, obj.p - tcp.p, goal - obj.p], dim=-1)


def visual_inputs(obs):
    # Deliberately exclude extra.is_grasped, object pose, relative object/goal pose.
    p = torch.cat([obs['agent']['qpos'], obs['agent']['qvel'],
                   obs['extra']['tcp_pose'], obs['extra']['goal_pos']], -1)
    d = obs['sensor_data']['base_camera']['depth'].permute(0, 3, 1, 2).contiguous()
    assert p.shape[-1] == PROPRIO_DIM
    return d, p


def depth_float(d):
    # SAPIEN's integer depth is in millimetres; zero denotes invalid depth.
    x = d.float() * .001
    return torch.where(x > 0, ((x - .2) / 1.8).clamp(0, 1), torch.ones_like(x))


def fingerprint(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def atomic_save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp); os.replace(tmp, path)


class Logger:
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start = time.monotonic()

    def log(self, **row):
        row['wall_seconds'] = round(time.monotonic() - self.start, 3)
        with self.path.open('a') as f: f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)


def layer(n, m, std=np.sqrt(2)):
    z = nn.Linear(n, m)
    nn.init.orthogonal_(z.weight, std); nn.init.zeros_(z.bias)
    return z


def mlp(n, m, output_std=.01):
    return nn.Sequential(layer(n, 256), nn.Tanh(), layer(256, 256), nn.Tanh(),
                         layer(256, 256), nn.Tanh(), layer(256, m, output_std))


class StateAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(STATE_DIM, ACTION_DIM)
        self.critic = mlp(STATE_DIM, 1, 1.)
        self.logstd = nn.Parameter(torch.full((1, ACTION_DIM), -.5))

    def act(self, x): return self.actor(x).clamp(-1, 1)

    def sample(self, x, action=None):
        mean = self.actor(x)
        dist = torch.distributions.Normal(mean, self.logstd.exp().expand_as(mean))
        if action is None: action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).flatten()


def load_state(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    net = StateAgent().to(DEVICE)
    net.load_state_dict(ck['model'])
    net.eval()
    return net


@torch.no_grad()
def evaluate_state(net, env, batch_seeds=(100000, 100001)):
    """Development only. Test evaluations are isolated in evaluate.py."""
    rows = []
    # Evaluating must not change training's random stream.
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    training = net.training; net.eval()
    for seed in batch_seeds:
        obs, _ = env.reset(seed=seed)
        ever = torch.zeros(env.num_envs, device=DEVICE, dtype=torch.bool)
        ret = torch.zeros(env.num_envs, device=DEVICE)
        for _ in range(50):
            obs, r, _, trunc, info = env.step(net.act(obs))
            info = info.get('final_info', info)
            ever |= info['success']; ret += r
        rows.append({'success_once': ever.float().mean().item(),
                     'success_at_end': info['success'].float().mean().item(),
                     'return': ret.mean().item()})
    torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state(gpu_rng)
    net.train(training)
    return {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
