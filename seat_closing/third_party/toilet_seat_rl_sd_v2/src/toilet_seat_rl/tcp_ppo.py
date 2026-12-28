"""PPO for a TCP-action environment, with independent actor and critic updates.

``train(args, env_factory)`` accepts ``env_factory(n, eval_env=False)`` returning
a raw vectorized ManiSkill environment. Its public action space is the policy
space (six TCP increments); the environment retains responsibility for mapping
these to the real joint streaming controller. No simulator is built on import.

Observation statistics stay fixed throughout a rollout AND its PPO update.
By default a short calibration is followed by permanently frozen statistics.
Actor KL stopping never prevents fitting the critic on the rest of the batch.
"""
from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import math
from pathlib import Path
import signal
import time
from typing import Optional

import numpy as np
import torch

from toilet_seat_rl.checkpoints import atomic_save
from toilet_seat_rl.legacy.train_ppo import Agent, obs_fixed_mask


@dataclass
class Args:
    out_dir: str = 'outputs/tcp_ppo'
    seed: int = 0
    num_envs: int = 512
    num_eval_envs: int = 128
    num_steps: int = 64
    total_timesteps: int = 8_388_608
    learning_rate: float = 1e-4
    critic_learning_rate: float = 3e-4
    update_epochs: int = 4
    critic_update_epochs: int = 4
    num_minibatches: int = 32
    target_kl: Optional[float] = .02
    gamma: float = 1.
    gae_lambda: float = .95
    episodic: bool = True
    clip_coef: float = .2
    ent_coef: float = .001
    vf_coef: float = .5
    max_grad_norm: float = .5
    reward_scale: float = 1.
    hidden: int = 256
    init_logstd: float = -1.5
    reset_logstd: Optional[float] = None   # set the loaded checkpoint's action log-std (not on resume): DAgger keeps its init
    norm_obs: bool = True
    normalization_checkpoint: Optional[str] = None
    normalization_warmup_steps: int = 64
    normalization_variance_floor: float = 1e-4
    norm_update_iters: int = 0
    checkpoint: Optional[str] = None
    anchor_checkpoint: Optional[str] = None
    anchor_coef: float = 0.
    resume_training: bool = False
    critic_warmup_iters: int = 0
    horizon_steps: int = 900
    control_freq: int = 15
    eval_seed: int = 12345
    eval_freq: int = 20
    save_freq: int = 10
    device: str = 'cuda'
    metadata: dict = field(default_factory=dict)


def actor_parameters(agent):
    return list(agent.actor_mean.parameters()) + [agent.actor_logstd]


class PolicyAnchor:
    """Frozen reference mean, scaled by its fixed Gaussian standard deviation.

    The mean penalty has the units of per-action Gaussian KL at equal variance.
    Only the actor mean receives this gradient; actor logstd, critic and both
    normalization maps are untouched. Full KL is a separate diagnostic.
    """
    def __init__(self, reference):
        self.reference = reference.eval().requires_grad_(False)

    def loss(self, distribution, observations):
        with torch.no_grad():
            ref = self.reference.dist(observations)
        return .5*((distribution.mean-ref.mean)/ref.stddev).square().mean()

    @torch.no_grad()
    def metrics(self, agent, observations):
        current, ref = agent.dist(observations), self.reference.dist(observations)
        return dict(anchor_mean_loss=float(.5*((current.mean-ref.mean)/ref.stddev).square().mean()),
                    anchor_kl=float(torch.distributions.kl_divergence(current, ref).mean()))


def load_policy_anchor(path, observation_dim, expected_contract, device='cpu', snapshot_path=None):
    """Load immutable bytes and require the same raw observation/action schema."""
    from toilet_seat_rl.tcp_action_contract import canonical_action_contract
    raw = Path(path).read_bytes()
    ck = torch.load(io.BytesIO(raw), map_location=device, weights_only=False)
    if ck.get('kind') != 'tcp_state_teacher' or ck.get('observation_dim') != observation_dim:
        raise ValueError('Anchor must be a TCP state teacher with the same observation schema')
    if canonical_action_contract(ck) != expected_contract:
        raise ValueError('Anchor effective adapter semantics differ from the training environment')
    reference = Agent(observation_dim, expected_contract[0],
                      hidden=int(ck['args'].get('hidden', 256)),
                      norm_obs=bool(ck['args'].get('norm_obs', True))).to(device)
    reference.load_state_dict(ck['agent'])
    if not all(torch.isfinite(v).all() for v in reference.state_dict().values()):
        raise ValueError('Anchor contains nonfinite weights or normalization statistics')
    sigma = reference.actor_logstd.exp().detach()
    if not torch.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError('Anchor standard deviations must be finite and strictly positive')
    if snapshot_path is not None:
        with Path(snapshot_path).open('xb') as output:
            output.write(raw)
    provenance = dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                      snapshot=str(snapshot_path) if snapshot_path else None,
                      reference_standard_deviation=sigma.cpu().tolist(),
                      action_contract=expected_contract,
                      loss='mean(0.5 * ((mu - frozen_mu) / frozen_sigma)^2)',
                      kl_diagnostic='mean per-action KL(current || frozen_reference)')
    return PolicyAnchor(reference), provenance


@torch.no_grad()
def compute_gae(rewards, values, dones, next_value, gamma=1., lam=.95):
    """Finite-episode GAE: success, failure and deadline all stop bootstrapping."""
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros_like(next_value)
    for t in reversed(range(len(rewards))):
        live = (~dones[t]).to(rewards.dtype)
        following = next_value if t == len(rewards)-1 else values[t+1]
        delta = rewards[t] + gamma * following * live - values[t]
        carry = delta + gamma * lam * live * carry
        advantage[t] = carry
    return advantage, advantage + values


@torch.no_grad()
def log_probability_kl(agent, observations, actions, old_logp):
    log_ratio = agent.dist(observations).log_prob(actions).sum(-1) - old_logp
    return (log_ratio.exp()-1-log_ratio).mean()


def update_ppo(agent, actor_optimizer, critic_optimizer, batch, args, *, critic_only=False, anchor=None):
    """One frozen-normalization PPO update. Also usable in CPU regression tests.

    Batch keys: observations, actions, logp, advantages, returns. Actor KL is
    checked BEFORE an optimizer step; critic consumes all configured epochs.
    Counts measure optimizer steps and consumed samples, not planned work.
    """
    obs, actions, old_logp = (batch[k] for k in ('observations','actions','logp'))
    if not math.isfinite(args.anchor_coef) or args.anchor_coef < 0:
        raise ValueError('anchor_coef must be finite and nonnegative')
    anchored = args.anchor_coef > 0
    if anchored and anchor is None:
        raise ValueError('Positive anchor_coef requires a frozen policy anchor')
    returns, advantage = batch['returns'], batch['advantages']
    size = len(obs)
    if size < args.num_minibatches or size % args.num_minibatches:
        raise ValueError('Rollout batch must be divisible by num_minibatches')
    minibatch = size // args.num_minibatches
    advantage = (advantage-advantage.mean()) / (advantage.std(unbiased=False)+1e-8)
    initial_kl = float(log_probability_kl(agent, obs, actions, old_logp))
    actor_steps = actor_samples = critic_steps = 0
    policy_loss = entropy = clip_fraction = 0.
    stopped = False
    actor_params = actor_parameters(agent)
    if not critic_only:
        for epoch in range(args.update_epochs):
            order = torch.randperm(size, device=obs.device)
            for indices in order.split(minibatch):
                dist = agent.dist(obs[indices])
                logp = dist.log_prob(actions[indices]).sum(-1)
                log_ratio = logp-old_logp[indices]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    kl = (ratio-1-log_ratio).mean()
                if args.target_kl is not None and float(kl) > args.target_kl:
                    stopped = True
                    break
                pg = torch.maximum(-advantage[indices]*ratio,
                    -advantage[indices]*ratio.clamp(1-args.clip_coef,1+args.clip_coef)).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pg-args.ent_coef*ent
                if anchored:
                    loss = loss+args.anchor_coef*anchor.loss(dist, obs[indices])
                actor_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params,args.max_grad_norm)
                actor_optimizer.step()
                actor_steps += 1
                actor_samples += len(indices)
                policy_loss, entropy = float(pg.detach()), float(ent.detach())
                clip_fraction = float(((ratio.detach()-1).abs()>args.clip_coef).float().mean())
            if stopped:
                break
    value_loss = 0.
    for _ in range(args.critic_update_epochs):
        order = torch.randperm(size,device=obs.device)
        for indices in order.split(minibatch):
            vl = .5*(agent.value(obs[indices])-returns[indices]).square().mean()
            critic_optimizer.zero_grad(set_to_none=True)
            (args.vf_coef*vl).backward()
            torch.nn.utils.clip_grad_norm_(agent.critic.parameters(),args.max_grad_norm)
            critic_optimizer.step()
            critic_steps += 1
            value_loss = float(vl.detach())
    with torch.no_grad():
        residual = returns-agent.value(obs)
        explained = 1-residual.var(unbiased=False)/(returns.var(unbiased=False)+1e-8)
    anchor_metrics = (anchor.metrics(agent, obs) if anchored else
                      dict(anchor_mean_loss=0., anchor_kl=0.))
    return dict(initial_kl=initial_kl,final_kl=float(log_probability_kl(agent,obs,actions,old_logp)),
        actor_minibatches=actor_steps,actor_epochs_equivalent=actor_samples/size,
        critic_minibatches=critic_steps,critic_epochs=args.critic_update_epochs,
        actor_kl_stopped=stopped,critic_only=critic_only,policy_loss=policy_loss,
        value_loss=value_loss,explained_variance=float(explained),entropy=entropy,
        clip_fraction_last_minibatch=clip_fraction,anchor_enabled=anchored,
        anchor_coef=args.anchor_coef,anchor_weighted_loss=args.anchor_coef*anchor_metrics['anchor_mean_loss'],
        **anchor_metrics)


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(agent, env, args):
    """First episode per row, including all failures and all timeout rows."""
    u = env.unwrapped
    n = u.num_envs
    obs, info = env.reset(seed=args.eval_seed)
    done = torch.zeros(n,dtype=torch.bool,device=obs.device)
    success = torch.zeros_like(done)
    contact = torch.zeros_like(done)
    guard = torch.zeros_like(done)
    steps = torch.full((n,),args.horizon_steps,device=obs.device,dtype=torch.long)
    terminal_angle = torch.zeros(n,device=obs.device)
    has_angle = 'seat_theta' in info
    held = getattr(u,'_held',torch.zeros_like(done)).clone()
    side = getattr(u,'_side',torch.ones(n,device=obs.device)).clone()
    axis_sum = axis_within = axis_steps = 0.
    for t in range(args.horizon_steps):
        obs,_,term,trunc,info = env.step(agent.act(obs))
        if 'tool_axis_deg' in info:   # live rows only: tool x axis vs the seat hinge axis
            live = ~done
            axis_sum += float(info['tool_axis_deg'][live].sum()); axis_within += float((info['tool_axis_deg'][live] <= 15).sum())
            axis_steps += float(live.sum())
        end = ~done & (term|trunc|(t == args.horizon_steps-1))
        success[end] = info['success'][end] & ~info['fail'][end]
        contact[end] = info['forbidden_contact'][end]
        guard[end] = info['guard_violation'][end]
        steps[end] = t+1
        if has_angle:
            terminal_angle[end] = info['seat_theta'][end]*180/math.pi
        done |= end
        if bool(done.all()):
            break
    capped = torch.where(success,steps,torch.full_like(steps,args.horizon_steps)).float()/args.control_freq
    def group(mask):
        count = int(mask.sum())
        return dict(episodes=count,successes=int(success[mask].sum()),
                    success_rate=float(success[mask].float().mean()) if count else None)
    groups = {name:group(mask) for name,mask in [('free',~held),('held',held),('right',side>0),('left',side<0)]}
    groups.update({f'{m}_{s}':group(mask&side_mask) for m,mask in [('free',~held),('held',held)]
                   for s,side_mask in [('right',side>0),('left',side<0)]})
    successful_times = steps[success].float()/args.control_freq
    failure_angles = None
    if has_angle:
        timeout_mask = ~success & ~contact & ~guard
        def angle_counts(mask):
            return {name:int((mask & bounds).sum()) for name,bounds in [
                ('closed_le_2deg',terminal_angle<=2),
                ('low_2_to_15deg',(terminal_angle>2)&(terminal_angle<=15)),
                ('mid_15_to_75deg',(terminal_angle>15)&(terminal_angle<=75)),
                ('raised_gt_75deg',terminal_angle>75)]}
        failure_angles = dict(timeouts=angle_counts(timeout_mask),forbidden_contacts=angle_counts(contact),
                              guards=angle_counts(guard))
    return dict(episodes=n,successes=int(success.sum()),success_rate=float(success.float().mean()),
                forbidden_contacts=int(contact.sum()),guards=int(guard.sum()),
                timeouts=int((~success&~contact&~guard).sum()),by_group=groups,failure_angle_bins=failure_angles,
                median_success_seconds=float(successful_times.median()) if len(successful_times) else None,
                p95_success_seconds=float(torch.quantile(successful_times,.95)) if len(successful_times) else None,
                mean_deadline_capped_seconds=float(capped.mean()),p95_deadline_capped_seconds=float(torch.quantile(capped,.95)),
                tool_axis_mean_deg=axis_sum/axis_steps if axis_steps else None,tool_axis_within_15deg=axis_within/axis_steps if axis_steps else None)


def _selection_key(result):
    rates = [result['by_group'][mode]['success_rate'] for mode in ('free','held')
             if result['by_group'][mode]['episodes']]
    return (min(rates),result['success_rate'],-result['forbidden_contacts']-result['guards'],
            -result['mean_deadline_capped_seconds'])


def _update_normalizer(agent, observations, args):
    if args.norm_obs:
        agent.norm.update(observations)
        agent.norm.var.clamp_(min=args.normalization_variance_floor)


def train(args, env_factory, async_spec=None):
    """Train and return the final (or interrupted) checkpoint path.

    ``async_spec`` (eval env kwargs, adapter, fast_kinematics): evaluate out of process (tcp_async_eval) with the
    same evaluator, cohort and seed; the trainer queues checkpoints and the evaluator owns best.pt.

    ``metadata`` stores the wrapper's full action/frame/controller contract.
    A resumed run restarts environments, retaining weights/optimizers/RNG; it
    does not claim bit-identical continuation of unrecorded physics state.
    """
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    if args.gamma != 1. or not args.episodic:
        raise ValueError('This learner uses gamma=1 and terminal timeout rewards')
    if args.num_envs*args.num_steps % args.num_minibatches:
        raise ValueError('num_envs*num_steps must divide into equal minibatches')
    if min(args.eval_freq,args.save_freq,args.num_steps,args.num_envs) <= 0:
        raise ValueError('Frequencies and batch dimensions must be positive')
    if not math.isfinite(args.anchor_coef) or args.anchor_coef < 0:
        raise ValueError('anchor_coef must be finite and nonnegative')
    if args.anchor_coef and (not args.anchor_checkpoint or args.norm_update_iters):
        raise ValueError('Enabled anchor requires anchor_checkpoint and fixed normalization (norm_update_iters=0)')
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.jsonl').exists():
        raise ValueError(f'{out} already has metrics; choose a new output directory')
    torch.manual_seed(args.seed);np.random.seed(args.seed)
    device = torch.device(args.device)
    eval_env = env_factory(args.num_eval_envs,eval_env=True) if async_spec is None else None
    raw_env = env_factory(args.num_envs,eval_env=False)
    env = ManiSkillVectorEnv(raw_env,args.num_envs,ignore_terminations=False,record_metrics=True)
    obs,_ = env.reset(seed=args.seed)
    obs_dim,act_dim = obs.shape[-1],raw_env.action_space.shape[-1]
    fixed = obs_fixed_mask(raw_env)
    if len(fixed) != obs_dim:
        raise ValueError('Observation fixed-mask length does not match flattened state')
    agent = Agent(obs_dim,act_dim,args.hidden,args.init_logstd,args.norm_obs,fixed).to(device)
    if args.checkpoint:
        ck = torch.load(args.checkpoint,map_location=device,weights_only=False)
        if ck.get('action_dim',act_dim) != act_dim:
            raise ValueError('Checkpoint action dimensions differ from the TCP wrapper')
        if args.resume_training and ck.get('metadata',{}) != args.metadata:
            raise ValueError('Resuming requires the same recorded action/environment contract')
        agent.load_state_dict(ck['agent'])
        if args.reset_logstd is not None and not args.resume_training:
            with torch.no_grad():agent.actor_logstd.fill_(float(args.reset_logstd))
    elif args.normalization_checkpoint:
        normal = torch.load(args.normalization_checkpoint,map_location=device,weights_only=False)['agent']
        if normal['norm.mean'].numel() != obs_dim:
            raise ValueError('Normalization checkpoint must have the same state schema')
        if not args.norm_obs:
            raise ValueError('normalization_checkpoint requires norm_obs=true')
        agent.norm.load_state_dict({k.removeprefix('norm.'):v for k,v in normal.items() if k.startswith('norm.')})
    elif args.norm_obs:
        # Warm-up samples calibrate statistics only; no policy gradients or
        # synthetic success labels. Rollout/update use the resulting fixed map.
        with torch.no_grad():
            _update_normalizer(agent,obs,args)
            for _ in range(args.normalization_warmup_steps):
                obs,_,_,_,_ = env.step(.35*torch.randn(args.num_envs,act_dim,device=device).clamp(-1,1))
                _update_normalizer(agent,obs,args)
        obs,_ = env.reset(seed=args.seed)
    anchor = anchor_provenance = None
    if args.anchor_coef:
        from toilet_seat_rl.tcp_action_contract import canonical_action_contract, effective_adapter_config
        expected = (act_dim, effective_adapter_config(raw_env.adapter))
        if args.checkpoint and canonical_action_contract(ck) != expected:
            raise ValueError('Initial actor effective adapter semantics differ from the anchored training environment')
        anchor, anchor_provenance = load_policy_anchor(args.anchor_checkpoint, obs_dim, expected,
                                                       device, out/'anchor_input.pt')
        if args.resume_training and (ck.get('anchor') or {}).get('sha256') != anchor_provenance['sha256']:
            raise ValueError('Resuming anchored PPO requires the same frozen reference bytes')
        (out/'anchor_provenance.json').write_text(json.dumps(anchor_provenance, indent=2))
    actor_optimizer = torch.optim.Adam(actor_parameters(agent),lr=args.learning_rate,eps=1e-5)
    critic_optimizer = torch.optim.Adam(agent.critic.parameters(),lr=args.critic_learning_rate,eps=1e-5)
    global_step = completed = 0
    if args.resume_training:
        if not args.checkpoint:
            raise ValueError('resume_training requires checkpoint')
        actor_optimizer.load_state_dict(ck['actor_optimizer'])
        critic_optimizer.load_state_dict(ck['critic_optimizer'])
        for g in actor_optimizer.param_groups:g['lr']=args.learning_rate
        for g in critic_optimizer.param_groups:g['lr']=args.critic_learning_rate
        global_step,completed = int(ck['step']),int(ck['it'])
        torch.set_rng_state(ck['rng_cpu'].cpu())
        if device.type == 'cuda' and ck.get('rng_cuda') is not None:torch.cuda.set_rng_state_all(ck['rng_cuda'])
        np.random.set_state(ck['rng_numpy'])
    stop = {'signal':None}
    def request_stop(signum,_frame):
        stop['signal'] = int(signum)
    old_handlers = {}
    for sig in (signal.SIGTERM,signal.SIGINT):
        old_handlers[sig] = signal.signal(sig,request_stop)
    (out/'args.json').write_text(json.dumps(asdict(args),indent=2))
    (out/'input_contract.json').write_text(json.dumps(dict(observation_dim=obs_dim,action_dim=act_dim,
        normalization='fixed during rollout and PPO update',norm_update_iters=args.norm_update_iters,**args.metadata),indent=2))
    batch_size = args.num_envs*args.num_steps
    iterations = max(1,math.ceil(args.total_timesteps/batch_size))
    shape=(args.num_steps,args.num_envs)
    B_obs=torch.empty(*shape,obs_dim,device=device)
    B_act=torch.empty(*shape,act_dim,device=device)
    B_logp,B_rew,B_val=(torch.empty(*shape,device=device) for _ in range(3))
    B_done=torch.empty(*shape,dtype=torch.bool,device=device)
    best_key=None
    start=time.perf_counter();start_step=global_step
    last_eval=None
    def save(filename,status='running'):
        path=out/filename
        atomic_save(dict(kind='tcp_state_teacher',agent=agent.state_dict(),
            actor_optimizer=actor_optimizer.state_dict(),critic_optimizer=critic_optimizer.state_dict(),
            args=asdict(args),metadata=args.metadata,action_dim=act_dim,observation_dim=obs_dim,
            it=completed,step=global_step,eval=last_eval,status=status,stop_signal=stop['signal'],anchor=anchor_provenance,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
            rng_numpy=np.random.get_state(),resume_resets_environment=True),path)
        return str(path)
    evaluator = None
    if async_spec is not None:
        from toilet_seat_rl.tcp_async_eval import AsyncEvaluator
        evaluator = AsyncEvaluator(out,dict(async_spec,kind='teacher',num_eval_envs=args.num_eval_envs,seed=args.eval_seed,
            horizon_steps=args.horizon_steps,control_freq=args.control_freq,device=str(device)))
    def get_evaluation():
        numpy_state=np.random.get_state()
        try:
            devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(args.eval_seed);np.random.seed(args.eval_seed)
                return evaluate(agent,eval_env,args)
        finally:
            np.random.set_state(numpy_state)
    try:
        with (out/'metrics.jsonl').open('w',buffering=1) as log:
            def emit(row):
                log.write(json.dumps(row,allow_nan=False)+'\n');print(json.dumps(row,allow_nan=False),flush=True)
            if evaluator is not None:
                save(evaluator.name(completed));save('last.pt')
            else:
                last_eval=get_evaluation()
                best_key=_selection_key(last_eval)
                save('best.pt');save('last.pt')
                emit(dict(it=completed,step=global_step,eval=last_eval))
            for local_it in range(1,iterations+1):
                if stop['signal'] is not None:break
                if args.norm_obs and local_it <= args.norm_update_iters:
                    _update_normalizer(agent,obs if local_it==1 else B_obs.flatten(0,1),args)
                _sync(device);begin=time.perf_counter()
                successes=failures=ended_count=0
                with torch.no_grad():
                    for t in range(args.num_steps):
                        B_obs[t]=obs
                        dist=agent.dist(obs);action=dist.sample()
                        B_act[t],B_logp[t],B_val[t]=action,dist.log_prob(action).sum(-1),agent.value(obs)
                        obs,reward,term,trunc,info=env.step(action)
                        B_rew[t]=reward*args.reward_scale;B_done[t]=term|trunc
                        global_step+=args.num_envs
                        if '_final_info' in info:
                            mask=info['_final_info'];final=info['final_info']
                            ended_count+=int(mask.sum());successes+=int(final['success'][mask].sum());failures+=int(final['fail'][mask].sum())
                        if stop['signal'] is not None:break
                    if stop['signal'] is not None:break
                    next_value=agent.value(obs)
                _sync(device);roll_s=time.perf_counter()-begin
                advantages,returns=compute_gae(B_rew,B_val,B_done,next_value,args.gamma,args.gae_lambda)
                data=dict(observations=B_obs.flatten(0,1),actions=B_act.flatten(0,1),logp=B_logp.flatten(),
                          advantages=advantages.flatten(),returns=returns.flatten())
                _sync(device);begin=time.perf_counter()
                update=update_ppo(agent,actor_optimizer,critic_optimizer,data,args,
                                  critic_only=local_it<=args.critic_warmup_iters,anchor=anchor)
                _sync(device);update_s=time.perf_counter()-begin
                completed+=1
                emit(dict(it=completed,step=global_step,rollout_seconds=roll_s,update_seconds=update_s,
                    rollout_fps=batch_size/roll_s,sps=(global_step-start_step)/(time.perf_counter()-start),
                    std=float(agent.actor_logstd.exp().mean()),train_ended=ended_count,
                    train_success_rate=successes/ended_count if ended_count else None,
                    train_failure_rate=failures/ended_count if ended_count else None,**update))
                if evaluator is not None and (local_it%args.eval_freq==0 or local_it==iterations):
                    save(evaluator.name(completed))
                elif local_it%args.eval_freq==0 or local_it==iterations:
                    last_eval=get_evaluation();key=_selection_key(last_eval)
                    emit(dict(it=completed,step=global_step,eval=last_eval))
                    if key>best_key:best_key=key;save('best.pt')
                if local_it%args.save_freq==0:save('last.pt')
            status='interrupted' if stop['signal'] is not None else 'complete'
            result=save('interrupted.pt' if stop['signal'] is not None else 'final.pt',status)
            save('last.pt',status)
            if evaluator is not None:evaluator.finish()
            (out/'status.json').write_text(json.dumps(dict(status=status,checkpoint=result,iterations=completed,
                step=global_step,stop_signal=stop['signal'],wall_seconds=time.perf_counter()-start),indent=2))
            return result
    finally:
        for sig,handler in old_handlers.items():signal.signal(sig,handler)
        env.close()
        if eval_env is not None:eval_env.close()
