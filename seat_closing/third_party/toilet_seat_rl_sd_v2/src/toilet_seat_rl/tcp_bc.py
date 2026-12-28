"""CPU behavioral pretraining of a six- or seven-action TCP state teacher.

Labels describe the *nominal command* FK(q + joint_delta * joint_action), relative
to FK(q), not measured motion after streaming lag. With source_tip_speed_cap set,
joint_action first passes through the source environment's nominal TCP limiter,
because the collector saves the expert command before that limiter runs.
Randomized gain is deliberately
not multiplied into the label: the unchanged streaming controller applies it
once after TCPActionAdapter reconstructs the joint action. Reconstruction errors
are audited because the six-action interface cannot reproduce a seventh-joint
nullspace choice, and its Cartesian action bounds can clip expert commands.

Only successful episodes provide imitation data. Validation splits whole source
episodes before selecting phases; a low validation loss is NOT rollout success.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from toilet_seat_rl.checkpoints import atomic_save
from toilet_seat_rl.tcp_control import TCPActionAdapter, rotation_vector

ROOT = Path(__file__).resolve().parents[2]
PHASES = ('approach', 'pre', 'engage', 'push', 'retreat', 'hold')


def _summary(x):
    x = torch.as_tensor(x).float()
    return dict(mean=float(x.mean()), median=float(x.median()),
                p95=float(torch.quantile(x, .95)), maximum=float(x.max()))


def split_dataset(paths, phases=('push', 'retreat'), validation_fraction=.2, seed=0):
    """Return CPU rows and immutable file/row episode identities for each split."""
    if not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction must be strictly between zero and one')
    if phases == 'all' or list(phases) == ['all']:
        phase_ids = set(range(len(PHASES)))
    else:
        phase_ids = {PHASES.index(p) for p in phases}
    if not phase_ids:
        raise ValueError('At least one phase must be selected')
    batches, episodes, sources = [], [], []
    for fi, path in enumerate(paths):
        path = Path(path)
        batch = torch.load(path, map_location='cpu', weights_only=False)
        frames = batch['frames']
        if frames['obs'].ndim != 3 or frames['obs'].shape[-1] != 96:
            raise ValueError(f'{path}: expected (time, env, 96) observations')
        if frames['q'].shape[-1] != 7 or frames['joint_action'].shape != frames['q'].shape:
            raise ValueError(f'{path}: expected seven joints and commands')
        batches.append(batch)
        sources.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            total_episodes=len(batch['success']), successful_episodes=int(batch['success'].sum())))
        for row in torch.where(batch['success'])[0].tolist():
            if batch['outcomes'][row] != 'success':
                raise ValueError('Success mask and recorded outcome disagree')
            episodes.append(dict(file=fi, row=row, seed=int(batch['initial']['seed'])))
    if len(episodes) < 2:
        raise ValueError('At least two successful source episodes needed for a trajectory split')
    order = np.random.default_rng(seed).permutation(len(episodes))
    nval = max(1, min(len(episodes)-1, round(len(episodes)*validation_fraction)))
    val_ids = set(order[:nval].tolist())
    parts = {name: {k: [] for k in ('obs', 'q', 'joint_action', 'episode_id', 'phase')}
             for name in ('train', 'validation')}
    split_manifest = {name: [] for name in parts}
    for episode_id, ep in enumerate(episodes):
        name = 'validation' if episode_id in val_ids else 'train'
        batch = batches[ep['file']]; f = batch['frames']; row = ep['row']
        phase = f['phase'][:, row]
        selected = torch.zeros_like(phase, dtype=torch.bool)
        for p in phase_ids:
            selected |= phase == p
        selected &= f['alive'][:, row].bool()
        selected &= torch.arange(len(phase)) < int(batch['ends'][row])
        count = int(selected.sum())
        split_manifest[name].append(dict(episode_id=episode_id, **ep, rows=count))
        if not count:
            continue
        for k in ('obs', 'q', 'joint_action'):
            data = f[k][selected, row].float()
            if not torch.isfinite(data).all():
                raise ValueError(f'Nonfinite {k} in a successful demonstration')
            parts[name][k].append(data)
        parts[name]['phase'].append(phase[selected].long())
        parts[name]['episode_id'].append(torch.full((count,), episode_id, dtype=torch.long))
    for name in parts:
        if not parts[name]['obs']:
            raise ValueError(f'No selected phase rows in {name}; change collection or split, not frame-level splitting')
        parts[name] = {k: torch.cat(values) for k, values in parts[name].items()}
    return parts, dict(sources=sources, episodes=split_manifest, phases=[PHASES[i] for i in sorted(phase_ids)],
                       seed=seed, validation_fraction=validation_fraction)


def limit_source_joint_actions(q, joint_action, adapter, tip_speed_cap):
    """Exactly the source env's nominal limiter; never apply streaming gain/lag."""
    if tip_speed_cap <= 0:
        raise ValueError('source_tip_speed_cap must be positive')
    action = joint_action.clamp(-1, 1)
    J = adapter.chain.jacobian(q)[:, :3]
    speed = (J @ (action*adapter.joint_delta).unsqueeze(-1)).squeeze(-1).norm(dim=-1)*adapter.control_freq
    scale = (tip_speed_cap/(speed+1e-9)).clamp(max=1.)
    return action*scale[:, None], scale


@torch.no_grad()
def command_labels(q, joint_action, adapter, chunk_size=2048, source_tip_speed_cap=None):
    """Convert expert nominal commands and audit their bounded TCP reconstruction."""
    labels, raw_labels, positions, rotations, joint_differences, source_scales = [], [], [], [], [], []
    for start in range(0, len(q), chunk_size):
        qi = q[start:start+chunk_size].to(adapter.device)
        ji = joint_action[start:start+chunk_size].to(adapter.device)
        if source_tip_speed_cap is not None:
            ji, source_scale = limit_source_joint_actions(qi, ji, adapter, source_tip_speed_cap)
        else:
            source_scale = torch.ones(len(qi), device=qi.device)
        source_scales.append(source_scale.cpu())
        current = adapter.pose(qi)
        target = adapter.pose(qi + adapter.joint_delta*ji)
        raw = torch.cat([(target[:, :3, 3]-current[:, :3, 3])/adapter.translation_step,
                         rotation_vector(target[:, :3, :3] @ current[:, :3, :3].transpose(-1, -2))/adapter.rotation_step], -1)
        translation = raw[:, :3]/raw[:, :3].norm(dim=-1, keepdim=True).clamp_min(1.)
        rotation = raw[:, 3:]/raw[:, 3:].norm(dim=-1, keepdim=True).clamp_min(1.)
        bounded = torch.cat([translation, rotation], -1)
        if adapter.action_dim == 7:
            primary = TCPActionAdapter.delta_action(adapter, qi, bounded)
            scalar = (((ji-primary)*adapter.joint_delta)*adapter.nullspace_basis(qi)).sum(-1, keepdim=True)/adapter.nullspace_step
            raw = torch.cat([raw, scalar], -1)
            bounded = torch.cat([bounded, scalar.clamp(-1, 1)], -1)
        reconstructed = adapter.delta_action(qi, bounded)
        achieved = adapter.pose(qi + adapter.joint_delta*reconstructed)
        positions.append((target[:, :3, 3]-achieved[:, :3, 3]).norm(dim=-1).cpu()*1000)
        rotations.append(rotation_vector(target[:, :3, :3] @ achieved[:, :3, :3].transpose(-1, -2)).norm(dim=-1).cpu()*180/math.pi)
        joint_differences.append((ji-reconstructed).abs().amax(-1).cpu())
        labels.append(bounded.cpu()); raw_labels.append(raw.cpu())
    raw = torch.cat(raw_labels)
    translation_clips = raw[:, :3].norm(dim=-1) > 1.+1e-6
    rotation_clips = raw[:, 3:6].norm(dim=-1) > 1.+1e-6
    nullspace_clips = raw[:, 6].abs() > 1.+1e-6 if raw.shape[-1] == 7 else torch.zeros_like(rotation_clips)
    scales = torch.cat(source_scales)
    report = dict(rows=len(raw), source_tip_speed_cap=source_tip_speed_cap,
        source_action_limited_fraction=float((scales<1.).float().mean()),
        source_action_scale=_summary(scales),
        action_dim=adapter.action_dim,
        any_norm_clip_fraction=float((translation_clips|rotation_clips|nullspace_clips).float().mean()),
        translation_norm_clip_fraction=float(translation_clips.float().mean()),
        rotation_norm_clip_fraction=float(rotation_clips.float().mean()),
        nullspace_clip_fraction=float(nullspace_clips.float().mean()),
        any_component_clip_fraction=float((raw.abs().amax(-1)>1.+1e-6).float().mean()),
        nominal_fk_position_residual_mm=_summary(torch.cat(positions)),
        nominal_fk_rotation_residual_deg=_summary(torch.cat(rotations)),
        reconstructed_joint_action_max_error=_summary(torch.cat(joint_differences)),
        semantics=('Nominal FK(q + joint_delta * '+('source_tip_limited_joint_action' if source_tip_speed_cap is not None else 'raw_joint_action')+
                   '), no gain and no lag; FK residual is not simulator rollout error.'))
    return torch.cat(labels), report


@torch.no_grad()
def fit_normalization(agent, observations, variance_floor=1e-4):
    """Training trajectories only; near-constant dimensions keep unit scale."""
    mean = observations.mean(0)
    var = observations.var(0, unbiased=False)
    agent.norm.mean.copy_(mean)
    agent.norm.var.copy_(torch.where(var >= variance_floor, var, torch.ones_like(var)))
    agent.norm.count.fill_(len(observations))


@torch.no_grad()
def evaluate_bc(agent, observations, labels, batch_size=4096):
    sq = torch.zeros(labels.shape[-1]); absolute = torch.zeros(labels.shape[-1]); outside = 0
    for i in range(0, len(observations), batch_size):
        predicted = agent.act(observations[i:i+batch_size])
        error = predicted-labels[i:i+batch_size]
        sq += error.square().sum(0); absolute += error.abs().sum(0)
        out_of_bounds = (predicted[:, :3].norm(dim=-1)>1) | (predicted[:, 3:6].norm(dim=-1)>1)
        if labels.shape[-1] == 7:
            out_of_bounds |= predicted[:, 6].abs()>1
        outside += int(out_of_bounds.sum())
    return dict(mse=float(sq.sum()/labels.numel()), mae_per_axis=(absolute/len(labels)).tolist(),
                translation_mse=float(sq[:3].sum()/(3*len(labels))),
                rotation_mse=float(sq[3:6].sum()/(3*len(labels))),
                nullspace_mse=float(sq[6]/len(labels)) if labels.shape[-1] == 7 else None,
                prediction_outside_norm_bounds_fraction=outside/len(labels))


@hydra.main(version_base='1.3', config_path='../../configs', config_name='tcp_bc')
def main(cfg: DictConfig):
    from toilet_seat_rl.tcp_ppo import Agent
    torch.set_num_threads(int(cfg.threads)); torch.manual_seed(int(cfg.seed)); np.random.seed(int(cfg.seed))
    out = ROOT/'outputs'/str(cfg.name)
    if out.exists():
        raise ValueError(f'{out} exists; use a fresh experiment name')
    paths = sorted({Path(p) for pattern in cfg.sources for p in glob.glob(str(ROOT/pattern))})
    if not paths:
        raise ValueError('No demonstration files match sources')
    phases = OmegaConf.to_container(cfg.phases) if not isinstance(cfg.phases, str) else cfg.phases
    parts, manifest = split_dataset(paths, phases, cfg.validation_fraction, cfg.seed)
    adapter_kw = OmegaConf.to_container(cfg.adapter, resolve=True)
    adapter_constructor_kw = dict(adapter_kw)
    use_nullspace = bool(adapter_constructor_kw.pop('nullspace_action', False))
    if use_nullspace:
        from toilet_seat_rl.tcp_nullspace import TCPNullspaceActionAdapter
        adapter = TCPNullspaceActionAdapter(device='cpu', **adapter_constructor_kw)
    else:
        adapter = TCPActionAdapter(device='cpu', **adapter_constructor_kw)
    source_cap = cfg.get('source_tip_speed_cap')
    recon = {}
    for name, data in parts.items():
        data['labels'], recon[name] = command_labels(data['q'], data['joint_action'], adapter,
                                                    source_tip_speed_cap=source_cap)
    manifest['label_contract'] = dict(source_tip_speed_cap=source_cap,
        joint_delta=adapter.joint_delta, control_freq=adapter.control_freq, gain_applied=False,
        action_dim=adapter.action_dim, nullspace_step=getattr(adapter, 'nullspace_step', None),
        observed_lagged_motion_used=False, semantics=recon['train']['semantics'])
    out.mkdir(parents=True)
    OmegaConf.save(cfg, out/'resolved.yaml')
    (out/'dataset_split.json').write_text(json.dumps(manifest, indent=2))
    (out/'label_reconstruction.json').write_text(json.dumps(recon, indent=2))
    agent = Agent(96, adapter.action_dim, hidden=int(cfg.hidden), init_logstd=float(cfg.init_logstd)).cpu()
    fit_normalization(agent, parts['train']['obs'], cfg.normalization_variance_floor)
    opt = torch.optim.Adam(agent.actor_mean.parameters(), lr=float(cfg.learning_rate))
    metadata = dict(stage='offline_bc', source='successful scripted trajectories', action_frame='robot_base',
        adapter=adapter_kw, effective_adapter=dict(translation_step=adapter.translation_step, rotation_step=adapter.rotation_step,
            joint_delta=adapter.joint_delta, tip_speed_cap=adapter.tip_speed_cap, max_joint_action=adapter.max_joint_action),
        normalization='fixed, fitted on training episodes only', critic='random initialization; requires PPO fitting',
        observation_contract='96 privileged state features; not deployment depth student',
        label_semantics=recon['train']['semantics'], label_contract=manifest['label_contract'],
        sources=manifest['sources'])
    args = OmegaConf.to_container(cfg, resolve=True)
    start = time.monotonic(); best = float('inf'); best_step = 0
    ntrain = len(parts['train']['obs'])
    def save(filename, step, metrics):
        atomic_save(dict(kind='tcp_state_teacher', agent=agent.state_dict(), args=args,
                        action_dim=adapter.action_dim, observation_dim=96, it=step, step=step,
                        metadata=metadata, bc_metrics=metrics), out/filename)
    with (out/'metrics.jsonl').open('w') as log:
        for step in range(int(cfg.max_steps)+1):
            if step:
                selected = torch.randint(ntrain, (int(cfg.batch_size),))
                predictions = agent.act(parts['train']['obs'][selected])
                loss = (predictions-parts['train']['labels'][selected]).square().mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.actor_mean.parameters(), 1.)
                opt.step()
            if step % int(cfg.eval_every) == 0 or step == int(cfg.max_steps):
                metrics = {name: evaluate_bc(agent, data['obs'], data['labels']) for name, data in parts.items()}
                record = dict(step=step, elapsed_s=time.monotonic()-start, **metrics)
                log.write(json.dumps(record)+'\n'); log.flush(); print(json.dumps(record), flush=True)
                if metrics['validation']['mse'] < best:
                    best, best_step = metrics['validation']['mse'], step
                    save('best.pt', step, metrics)
                save('last.pt', step, metrics)
    report = dict(complete=True, best_step=best_step, best_validation_mse=best,
        rows={name: len(data['obs']) for name, data in parts.items()},
        episodes={name: len(ids) for name, ids in manifest['episodes'].items()},
        elapsed_s=time.monotonic()-start, reconstruction=recon,
        checkpoint_sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest(),
        purpose='Offline BC candidate only; no rollout success claim and no qualified student.')
    (out/'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
