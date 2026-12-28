"""Depth-only recurrent DAgger for a frozen six/seven-action TCP state teacher.

The existing RealSense simulator, DepthProcessor, depth-band preprocessing and
CNN/GRU are reused. Privileged state is consumed only by label builders. Replay
separates teacher/geometry labels from actor inputs: depth, 23 robot values,
executed previous actions and memory.
Contact-start training/evaluation is developmental and cannot qualify a policy.
"""
from __future__ import annotations

from collections import deque
import hashlib
import io
import json
import math
from pathlib import Path
import signal
import time
from types import SimpleNamespace
import zipfile

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from toilet_seat_rl.checkpoints import atomic_save, fixed_evaluation_noise
from toilet_seat_rl.auxiliary import ReleaseTargets
from toilet_seat_rl.env import ROOT
from toilet_seat_rl.stall_env import HORIZON
from toilet_seat_rl.stall_protocol import environment_kwargs
from toilet_seat_rl.stall_recurrent import RecurrentDepthStudent
from toilet_seat_rl.stall_seq_dagger import valid_mask
from toilet_seat_rl.tcp_env import TCPActionWrapper
from toilet_seat_rl.tcp_ppo import Agent
from distill_vision import Student, augment, check_layout, configure_images, make_env

KIND = 'tcp_recurrent_depth'


def checkpoint_bytes(path):
    raw = Path(path).read_bytes()
    return torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False), hashlib.sha256(raw).hexdigest()


from toilet_seat_rl.tcp_action_contract import (
    action_contract, effective_adapter_config, canonical_action_contract,
)


def model_spec(spec):
    """Old non-auxiliary checkpoints retain their original actor architecture."""
    result = dict(spec)
    result.setdefault('aux_dim', 0)
    result.setdefault('aux_proprio', True)
    if int(result['aux_dim']) not in (0, ReleaseTargets.dim):
        raise ValueError('aux_dim must be0 or the10 named ReleaseTargets fields')
    return result


def validate_student_warm_start(checkpoint, spec, desired_contract):
    if checkpoint.get('kind') != KIND:
        raise ValueError(f'Warm start requires {KIND}')
    previous, desired = model_spec(checkpoint['model']), model_spec(spec)
    old_dim, new_dim = int(previous.pop('aux_dim')), int(desired.pop('aux_dim'))
    old_prop, new_prop = previous.pop('aux_proprio'), desired.pop('aux_proprio')
    adding_aux = old_dim == 0 and new_dim == ReleaseTargets.dim
    if (previous != desired or canonical_action_contract(checkpoint) != desired_contract or
            (old_dim != new_dim and not adding_aux) or (old_dim == new_dim != 0 and old_prop != new_prop)):
        raise ValueError('Warm-start student model/effective action contract differs from this run')
    return adding_aux


def warm_start_student(checkpoint, spec, desired_contract, device='cpu'):
    """Only a newly added auxiliary head may be missing from old weights."""
    adding_aux = validate_student_warm_start(checkpoint, spec, desired_contract)
    student = build_student(spec, desired_contract[0], device=device)
    allowed = {name for name in student.state_dict() if name.startswith('aux.')} if adding_aux else set()
    missing = student.load_state_dict(checkpoint['student'], strict=False)
    if set(missing.missing_keys) != allowed or missing.unexpected_keys:
        raise ValueError(f'Warm-start missing keys must be exactly new auxiliary head keys: {missing}')
    return student


def load_teacher(path, device):
    ck, digest = checkpoint_bytes(path)
    if ck.get('kind') != 'tcp_state_teacher':
        raise ValueError('Student labels require a frozen tcp_state_teacher checkpoint')
    dim, _ = action_contract(ck)
    teacher = Agent(int(ck['observation_dim']), dim, hidden=int(ck['args'].get('hidden', 256)),
                    norm_obs=bool(ck['args'].get('norm_obs', True))).to(device)
    teacher.load_state_dict(ck['agent']); teacher.eval(); teacher.requires_grad_(False)
    return teacher, ck, digest


def build_student(spec, action_dim, teacher=None, device='cpu'):
    if action_dim not in (6, 7):
        raise ValueError('TCP student supports six Cartesian or seven Cartesian+null actions')
    spec = model_spec(spec)
    base = Student(23, action_dim, in_ch=12, hw=(int(spec['img_h']), int(spec['img_w'])),
                   aux_dim=int(spec['aux_dim']), aux_proprio=bool(spec['aux_proprio']))
    if teacher is not None and hasattr(teacher.norm, 'mean'):
        # Only robot dimensions set scaling; fixed teacher fields remain raw.
        fixed = teacher.norm.fixed[:23].cpu()
        with torch.no_grad():
            base.p_mean.copy_(torch.where(fixed, 0., teacher.norm.mean[:23].cpu()))
            base.p_std.copy_(torch.where(fixed, 1., teacher.norm.var[:23].cpu().add(1e-8).sqrt().clamp_min(1e-3)))
    return RecurrentDepthStudent(base, action_dim, hidden=int(spec['hidden'])).to(device)


def load_tcp_student(checkpoint, device='cpu'):
    ck = checkpoint_bytes(checkpoint)[0] if isinstance(checkpoint, (str, Path)) else checkpoint
    if ck.get('kind') != KIND:
        raise ValueError(f'Expected {KIND}')
    dim, _ = action_contract(ck)
    student = build_student(ck['model'], dim, device=device)
    student.load_state_dict(ck['student']); student.eval()
    return student


class RecurrentMemory:
    """Runtime memory follows the action actually passed to the TCP wrapper.

``predict`` never assumes its proposal was executed: mixed-policy DAgger calls
``executed`` with the teacher/student action selected for that control step.
Rows marked start repeat their current depth and zero h/a before prediction.
"""
    def __init__(self, student, n, device):
        self.student = student
        self.h = student.initial(n, device)
        self.a_prev = torch.zeros(n, student.act_dim, device=device)
        self.previous = None

    @torch.no_grad()
    def predict(self, frame, proprio, start):
        if proprio.shape != (len(frame), 23):
            raise ValueError('Actor proprio must contain exactly 23 robot-only values')
        if frame.dtype != torch.uint8 or frame.ndim != 4 or frame.shape[1] != 6:
            raise ValueError('Actor frame must contain six uint8 depth-band channels')
        start = start.to(device=frame.device, dtype=torch.bool)
        keep = (~start).to(self.h.dtype)[:, None]
        self.h = self.h*keep; self.a_prev = self.a_prev*keep
        previous = frame if self.previous is None else torch.where(start[:, None, None, None], frame, self.previous)
        action, _, self.h = self.student.step(torch.cat([frame, previous], 1), proprio, self.a_prev, self.h)
        self.previous = frame.clone()
        return action.clamp(-1, 1)

    def executed(self, action):
        if action.shape != self.a_prev.shape:
            raise ValueError('Executed action must match the checkpoint TCP action dimension')
        self.a_prev = action.detach().clamp(-1, 1).clone()


class SequenceReplay:
    """Bounded CPU chunks; optional privileged geometry is a target label only."""
    FIELDS = frozenset(('frames', 'previous0', 'proprio', 'a_prev', 'labels', 'start', 'h0'))

    def __init__(self, capacity, aux_dim=0):
        if int(aux_dim) not in (0, ReleaseTargets.dim):
            raise ValueError('Replay supports only the named10-field auxiliary target schema')
        self.aux_dim = int(aux_dim)
        self.fields = self.FIELDS | ({'aux_targets'} if aux_dim else set())
        self.chunks = deque(maxlen=int(capacity))

    def add(self, chunk):
        if set(chunk) != self.fields:
            raise ValueError('Replay fields must match the depth-only sequence contract')
        if self.aux_dim:
            expected = (*chunk['frames'].shape[:2], self.aux_dim)
            if chunk['aux_targets'].shape != expected or not torch.isfinite(chunk['aux_targets']).all():
                raise ValueError('Auxiliary targets must be finite(T,N,10) labels, never actor input state')
        self.chunks.append({k: v.detach().cpu().clone() for k, v in chunk.items()})

    def sample(self, batch_size, device, augment_images=True):
        selected = torch.randint(len(self.chunks), (batch_size,))
        pieces = []
        for index in selected.tolist():
            chunk = self.chunks[index]; row = int(torch.randint(chunk['frames'].shape[1], ()))
            pieces.append({k: (v[row] if k in ('previous0', 'h0') else v[:, row]) for k, v in chunk.items()})
        batch = {k: torch.stack([p[k] for p in pieces], 0 if k in ('previous0', 'h0') else 1).to(device)
                 for k in self.fields}
        frames, start = batch['frames'], batch['start']
        before = torch.cat([batch['previous0'][None], frames[:-1]], 0)
        previous = torch.where(start[:, :, None, None, None], frames, before)
        images = torch.cat([frames, previous], 2)
        if augment_images:
            images = augment(images.flatten(0, 1), cpf=6, rgb=False).view_as(images)
        batch['images'] = images
        return batch


def sequence_losses(student, batch, burn_in, aux_weight=0.):
    if aux_weight < 0: raise ValueError('Auxiliary loss weight must be nonnegative')
    prediction, auxiliary = student.unroll(batch['images'], batch['proprio'], batch['a_prev'], batch['h0'], batch['start'])
    mask = valid_mask(batch['start'], burn_in).float()
    action_loss = ((prediction-batch['labels']).square().mean(-1)*mask).sum()/mask.sum().clamp_min(1.)
    aux_loss = torch.zeros((), device=prediction.device)
    if aux_weight:
        if auxiliary is None or 'aux_targets' not in batch or auxiliary.shape != batch['aux_targets'].shape:
            raise ValueError('Auxiliary supervision requires the10-field head and matching target labels')
        aux_loss = ((auxiliary-batch['aux_targets']).square().mean(-1)*mask).sum()/mask.sum().clamp_min(1.)
    return action_loss+aux_weight*aux_loss, action_loss, aux_loss


def train_batch(student, optimizer, batch, burn_in, max_grad_norm=1., aux_weight=0., return_metrics=False):
    loss, action_loss, aux_loss = sequence_losses(student, batch, burn_in, aux_weight)
    optimizer.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm); optimizer.step()
    values = dict(loss=float(loss.detach()), action_loss=float(action_loss.detach()), auxiliary_loss=float(aux_loss.detach()))
    return values if return_metrics else values['loss']


def camera_env(n, kwargs, adapter, spec, fast_kinematics=False):
    cam = SimpleNamespace(band=True, no_rgb=True, depth=False, img_w=int(spec['img_w']),
                          img_h=int(spec['img_h']), max_episode_steps=HORIZON)
    raw = make_env(cam, kwargs, n, env_id='StallSeatTCP-v0')
    env = TCPActionWrapper(raw, **adapter)
    configure_images(True, (cam.img_h, cam.img_w), (env,), spec['bands'], False, spec['depth_noise'])
    if fast_kinematics:
        from toilet_seat_rl.tcp_fast_kinematics import install
        install(env)
    return env


def environment_contract(teacher_ck, overrides, physics_seed):
    kw = environment_kwargs(physics_seed)
    kw.update(teacher_ck['metadata'].get('env_kwargs', {}))
    kw.update(dict(overrides)); kw['physics_seed'] = int(physics_seed)
    kw['qvel_obs'] = 'diff'
    # Observation shape belongs to the frozen teacher; never silently slice.
    if 'collision_observations' not in teacher_ck['metadata'].get('env_kwargs', {}) and 'collision_observations' not in overrides:
        kw['collision_observations'] = int(teacher_ck['observation_dim']) == 96
    return kw


@fixed_evaluation_noise
@torch.no_grad()
def evaluate_policy(policy, env, seed, *, student=False, horizon=HORIZON):
    """First attempt per row, all failures/timeouts retained; no fallback."""
    obs, info = env.reset(seed=seed); u = env.unwrapped; n = u.num_envs
    check_layout(env)
    done = torch.zeros(n, dtype=torch.bool, device=u.device)
    start = torch.ones_like(done); success = done.clone(); contact = done.clone(); guard = done.clone()
    steps = torch.full((n,), horizon, dtype=torch.long, device=u.device)
    held, side = u._held.clone(), u._side.clone()
    memory = RecurrentMemory(policy, n, u.device) if student else None
    for t in range(horizon):
        if student:
            action = memory.predict(u.depth_processor.frame(obs), obs['state'][:, :23], start)
            start.zero_()
        else:
            action = policy.act(obs['state']).clamp(-1, 1)
        action = torch.where(done[:, None], torch.zeros_like(action), action)
        if student: memory.executed(action)
        obs, _, term, trunc, info = env.step(action)
        end = ~done & (term | trunc | (t == horizon-1))
        success[end] = info['success'][end] & ~info['fail'][end]
        contact[end] = info['forbidden_contact'][end]; guard[end] = info['guard_violation'][end]
        steps[end] = t+1; done |= end
        if bool(done.all()): break
    def group(mask):
        count = int(mask.sum())
        return dict(episodes=count, successes=int(success[mask].sum()),
                    success_rate=float(success[mask].float().mean()) if count else None)
    capped = torch.where(success, steps, horizon).float()/15
    return dict(episodes=n, successes=int(success.sum()), success_rate=float(success.float().mean()),
                forbidden_contacts=int(contact.sum()), guards=int(guard.sum()),
                timeouts=int((~success & ~contact & ~guard).sum()),
                median_success_seconds=float((steps[success].float()/15).median()) if success.any() else None,
                mean_deadline_capped_seconds=float(capped.mean()),
                by_group={name: group(mask) for name, mask in [('free', ~held), ('held', held),
                          ('right', side > 0), ('left', side < 0)]},
                developmental=True, qualification=False)


def selection_key(result):
    groups = [result['by_group'][m]['success_rate'] for m in ('free', 'held') if result['by_group'][m]['episodes']]
    return min(groups), result['success_rate'], -result['forbidden_contacts']-result['guards'], -result['mean_deadline_capped_seconds']


def beta_for(iteration, schedule):
    progress = max(0, iteration-int(schedule['hold_iters']))/max(1, int(schedule['decay_iters']))
    return float(schedule['initial'])*(1-min(1., progress))


@hydra.main(version_base='1.3', config_path='../../configs', config_name='tcp_student')
def main(cfg: DictConfig):
    if not cfg.teacher:
        raise ValueError('teacher=... must name a competent TCP state checkpoint')
    if cfg.model.bands != '0.35-0.45,0.45-1.5':
        raise ValueError('This student retains the tested two-band, 12-channel depth contract')
    tcfg = OmegaConf.to_container(cfg.training, resolve=True)
    if not 0 <= int(tcfg['burn_in']) < int(tcfg['steps_per_iter']):
        raise ValueError('burn_in must be below chunk length')
    if min(int(tcfg[k]) for k in ('num_envs', 'num_eval_envs', 'iters', 'keep_iters', 'batch_chunks', 'grad_steps', 'eval_freq')) <= 0:
        raise ValueError('Positive rollout, replay, update and evaluation sizes required')
    torch.set_num_threads(int(cfg.threads)); torch.manual_seed(int(cfg.seed)); np.random.seed(int(cfg.seed))
    device = torch.device(str(cfg.device)); teacher, teacher_ck, digest = load_teacher(cfg.teacher, device)
    action_dim, adapter = action_contract(teacher_ck)
    spec = model_spec(OmegaConf.to_container(cfg.model, resolve=True))
    aux_weight = float(tcfg.get('aux_weight', 0.))
    if aux_weight < 0 or (aux_weight > 0 and not spec['aux_dim']):
        raise ValueError('Positive auxiliary weight requires model.aux_dim=10')
    out = ROOT/'outputs'/str(cfg.name)
    if out.exists(): raise ValueError(f'{out} exists; choose a new experiment name')
    out.mkdir(parents=True); OmegaConf.save(cfg, out/'resolved.yaml')
    teacher_input = Path(cfg.teacher).read_bytes()
    if hashlib.sha256(teacher_input).hexdigest() != digest:
        raise RuntimeError('Teacher checkpoint changed while initializing the student run')
    (out/'teacher_input.pt').write_bytes(teacher_input)
    source_files = list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').rglob('*.yaml'))+[ROOT/'uv.lock', ROOT/'pyproject.toml']
    with zipfile.ZipFile(out/'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in source_files: archive.write(path, path.relative_to(ROOT))
    train_kw = environment_contract(teacher_ck, OmegaConf.to_container(cfg.environment_overrides), cfg.physics_seed)
    eval_kw = dict(train_kw, **OmegaConf.to_container(cfg.evaluation.environment_overrides))
    eval_kw['physics_seed'] = int(cfg.evaluation.physics_seed)
    provenance = dict(teacher_path=str(Path(cfg.teacher).resolve()), teacher_sha256=digest,
        input_checkpoint_sha256=checkpoint_bytes(cfg.checkpoint)[1] if cfg.checkpoint else None,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        contact_library_sha256=hashlib.sha256(Path(train_kw['contact_library']).read_bytes()).hexdigest() if train_kw.get('contact_library') else None)
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2))
    student = build_student(spec, action_dim, teacher, device)
    if cfg.checkpoint:
        initial, _ = checkpoint_bytes(cfg.checkpoint)
        student = warm_start_student(initial, spec, canonical_action_contract(teacher_ck, train_kw), device)
        student.train()
    optimizer = torch.optim.Adam(student.parameters(), lr=float(tcfg['lr']))
    fast = bool(cfg.get('fast_kinematics', False))
    async_eval = bool(tcfg.get('async_eval', False)); evaluator = None
    env = val = None
    stop = {'signal': None}; old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, lambda value, frame: stop.update(signal=int(value)))
    completed = steps = 0; latest = teacher_eval = None; best = None; aux_spec = None
    def status(phase, **extra):
        (out/'status.json').write_text(json.dumps(dict(phase=phase, iteration=completed, steps=steps,
            teacher_sha256=digest, **extra), indent=2))
    metadata = dict(adapter=adapter, env_id='StallSeatTCP-v0', env_kwargs=train_kw, evaluation_env_kwargs=eval_kw,
        teacher_sha256=digest, teacher_checkpoint=str(cfg.teacher),
        actor_inputs='depth/current+previous, robot-only proprio23, executed previous TCP action, recurrent hidden',
        privileged_data='teacher actions and optional named geometry targets are labels only; excluded from actor inputs',
        auxiliary_supervision=dict(weight=aux_weight, dim=spec['aux_dim'],
            semantics='ReleaseTargets labels supervise encoder features; never concatenated into actor inputs'),
        recurrent_training='stored rollout h0 with burn-in; non-start h0 can be stale after weight updates',
        qualification=False, stage='depth-only sequence DAgger development')
    def save(name):
        atomic_save(dict(kind=KIND, student=student.state_dict(), model=spec, action_dim=action_dim,
            metadata=metadata, provenance=provenance, iteration=completed, steps=steps, eval=latest,
            aux_spec=aux_spec,
            teacher_eval=teacher_eval, optimizer=optimizer.state_dict(), stop_signal=stop['signal'],
            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []), out/name)
    try:
        status('building_camera_environments')
        env = camera_env(int(tcfg['num_envs']), train_kw, adapter, spec, fast_kinematics=fast)
        if not async_eval:
            val = camera_env(int(tcfg['num_eval_envs']), eval_kw, adapter, spec, fast_kinematics=fast)
        obs, info = env.reset(seed=int(cfg.seed)); u = env.unwrapped; layout = check_layout(env)
        targets = ReleaseTargets.from_env(env, layout) if spec['aux_dim'] else None
        aux_spec = targets.spec if targets is not None else None
        if obs['state'].shape[-1] != int(teacher_ck['observation_dim']) or env.adapter.action_dim != action_dim:
            raise ValueError('Camera environment and teacher observation/action schemas differ')
        metadata['effective_adapter'] = effective_adapter_config(env.adapter)
        replay = SequenceReplay(int(tcfg['keep_iters']), spec['aux_dim']); memory = RecurrentMemory(student, u.num_envs, device)
        image = u.depth_processor.frame(obs); start = torch.ones(u.num_envs, dtype=torch.bool, device=device)
        if async_eval:
            # Out-of-process evaluation (tcp_async_eval): same evaluator, cohort and seeds; it owns best.pt.
            from toilet_seat_rl.tcp_async_eval import AsyncEvaluator
            evaluator = AsyncEvaluator(out, dict(kind='student', env_kwargs=eval_kw, adapter=adapter, model=spec,
                num_eval_envs=int(tcfg['num_eval_envs']), seed=int(cfg.evaluation.seed), fast_kinematics=fast,
                teacher_reference=str(cfg.teacher), device=str(device), threads=int(cfg.threads)))
            status('training_with_async_evaluation'); save(evaluator.name(0)); save('last.pt')
        else:
            status('initial_teacher_and_student_evaluation')
            teacher_eval = evaluate_policy(teacher, val, int(cfg.evaluation.seed))
            latest = evaluate_policy(student, val, int(cfg.evaluation.seed), student=True)
            best = selection_key(latest); save('best.pt'); save('last.pt')
        started = time.monotonic()
        with (out/'metrics.jsonl').open('w', buffering=1) as log:
            def emit(row):
                line = json.dumps(row, allow_nan=False); log.write(line+'\n'); print(line, flush=True)
            emit(dict(iteration=0, teacher_eval=teacher_eval, student_eval=latest))
            for iteration in range(1, int(tcfg['iters'])+1):
                beta = beta_for(iteration, OmegaConf.to_container(cfg.beta))
                chunk = {k: [] for k in ('frames', 'proprio', 'a_prev', 'labels', 'start')}
                if targets is not None: chunk['aux_targets'] = []
                chunk['h0'] = memory.h.detach().cpu().clone()
                chunk['previous0'] = (image if memory.previous is None else memory.previous).cpu().clone()
                outcomes = dict(episodes=0, successes=0, forbidden_contacts=0, guards=0)
                student.eval()
                with torch.no_grad():
                    for _ in range(int(tcfg['steps_per_iter'])):
                        labels = teacher.act(obs['state']).clamp(-1, 1)
                        proprio = obs['state'][:, :23]
                        proposal = memory.predict(image, proprio, start)
                        for key, value in [('frames', image), ('proprio', proprio), ('a_prev', memory.a_prev), ('labels', labels), ('start', start)]:
                            chunk[key].append(value.detach().cpu().clone())
                        if targets is not None: chunk['aux_targets'].append(targets(obs['state']).detach().cpu())
                        action = torch.where(torch.rand(u.num_envs, 1, device=device) < beta, labels, proposal)
                        memory.executed(action)
                        obs, _, term, trunc, info = env.step(action); steps += u.num_envs
                        start = term | trunc
                        outcomes['episodes'] += int(start.sum())
                        outcomes['successes'] += int((start & info['success'] & ~info['fail']).sum())
                        outcomes['forbidden_contacts'] += int((start & info['forbidden_contact']).sum())
                        outcomes['guards'] += int((start & info['guard_violation']).sum())
                        if start.any(): obs, _ = env.reset(options={'env_idx': start.nonzero().flatten()})
                        image = u.depth_processor.frame(obs)
                for key in ('frames', 'proprio', 'a_prev', 'labels', 'start', *(['aux_targets'] if targets is not None else [])):
                    chunk[key] = torch.stack(chunk[key])
                replay.add(chunk); student.train(); losses = []
                fraction = (iteration-1)/max(1, int(tcfg['iters'])-1)
                lr = float(tcfg['lr_min'])+.5*(float(tcfg['lr'])-float(tcfg['lr_min']))*(1+math.cos(math.pi*fraction))
                for group in optimizer.param_groups: group['lr'] = lr
                for _ in range(int(tcfg['grad_steps'])):
                    batch = replay.sample(int(tcfg['batch_chunks']), device)
                    losses.append(train_batch(student, optimizer, batch, int(tcfg['burn_in']),
                                              aux_weight=aux_weight, return_metrics=True))
                completed = iteration
                row = dict(iteration=iteration, steps=steps, beta=beta,
                           **{key: float(np.mean([value[key] for value in losses])) for key in losses[0]}, lr=lr,
                           replay_chunks=len(replay.chunks), rollout=outcomes, elapsed_seconds=time.monotonic()-started)
                if iteration % int(tcfg['eval_freq']) == 0 or iteration == int(tcfg['iters']):
                    if evaluator is not None:
                        save(evaluator.name(iteration))
                    else:
                        student.eval(); latest = evaluate_policy(student, val, int(cfg.evaluation.seed), student=True); student.train()
                        row['eval'] = latest
                        if selection_key(latest) > best: best = selection_key(latest); save('best.pt')
                save('last.pt'); emit(row)
                status('training', loss=row['loss'], latest_eval=latest)
                if stop['signal'] is not None:
                    save('interrupted.pt'); break
        if evaluator is not None:
            status('waiting_for_async_evaluation'); evaluator.finish()
        status('interrupted' if stop['signal'] is not None else 'complete', latest_eval=latest, stop_signal=stop['signal'])
    except BaseException as error:
        status('failed', error=repr(error))
        raise
    finally:
        if env is not None: env.close()
        if val is not None: val.close()
        for sig, previous in old_handlers.items(): signal.signal(sig, previous)


if __name__ == '__main__':
    main()
