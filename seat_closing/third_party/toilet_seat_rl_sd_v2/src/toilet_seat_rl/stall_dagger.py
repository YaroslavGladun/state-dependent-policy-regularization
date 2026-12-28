"""DAgger of the 96-dim state teacher (train_ppo.Agent) on StallSeatClose-v0 from stall_expert.StallExpert.

Invariant: only actor_mean is trained (weighted MSE to the expert's action clipped to [-1,1]); the RunningNorm, critic
and log-std stay the initial checkpoint's, so the learner reads the state exactly as the release teacher it starts
from. The expert acts with probability beta per env and step (beta0 for beta_hold_iters, then linearly to 0 over
beta_decay_iters) and labels every visited state, whoever acted, with the action it computes from that state; rows in
push mode weigh push_weight. With expert_noise > 0 the expert's executed action gets Gaussian noise (DART), the label not. Evaluation: the learner alone, deterministic, first episode of every eval env (benchmark
kwargs), success split held / free; best = (success, -fail); the expert is evaluated once on the same cohort as the
imitation ceiling. Checkpoints use train_ppo's schema (agent, args with env_id / env_kwargs), so train.py's teacher
stage (PPO fine-tuning from checkpoint=...), stall_evaluate and distill_vision load them unchanged; the DAgger optimizer
is stored as dagger_optimizer, never as a resumable PPO optimizer.
"""
import json
import math
import time
from dataclasses import asdict,dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

import toilet_seat_rl.stall_env  # noqa: F401  (registers StallSeatClose-v0, puts legacy/ on sys.path)
from toilet_seat_rl.checkpoints import atomic_save
from toilet_seat_rl.stall_expert import StallExpert
import train_ppo


@dataclass
class Args:
    env_id: str='StallSeatClose-v0'
    env_kwargs: str='{}'
    eval_env_kwargs: Optional[str]=None
    """JSON merged over env_kwargs for the eval env only (train.py: the stall benchmark)"""
    checkpoint: Optional[str]=None
    """learner initialisation (a train_ppo checkpoint on the 96-dim state)"""
    expert_teacher: Optional[str]=None
    """the release teacher inside the expert"""
    expert_kwargs: str='{}'
    """HeldDetector overrides (JSON)"""
    num_envs: int=1024
    num_eval_envs: int=510
    steps_per_iter: int=64
    iters: int=60
    buffer: int=4_000_000
    batch: int=4096
    grad_steps: int=250
    lr: float=3e-4
    lr_min: float=3e-5
    beta0: float=1.
    beta_hold_iters: int=15
    beta_decay_iters: int=15
    push_weight: float=2.
    expert_noise: float=0.
    """std of Gaussian noise added to the expert's action when it acts (DART); labels stay the clean expert action"""
    eval_freq: int=5
    seed: int=1
    out_dir: str='runs'
    exp_name: Optional[str]=None


def beta_at(it,args):
    """Expert share of iteration it (1-based)."""
    k=it-1-args.beta_hold_iters
    return args.beta0 if k<0 else max(0.,args.beta0*(1-(k+1)/max(1,args.beta_decay_iters)))


def lr_at(it,args):
    return args.lr_min+.5*(args.lr-args.lr_min)*(1+math.cos(math.pi*(it-1)/max(1,args.iters-1)))


def load_agent(path,dev,env=None):
    """A train_ppo checkpoint as an Agent; with env, widened to the env's longer state (train_ppo.widen_state_dict: zero
    input columns, so the policy is unchanged; it resets env once to set the new dims' statistics)."""
    ck=torch.load(path,map_location=dev,weights_only=False)
    a=ck.get('args',{});d0=len(ck['agent']['norm.mean'])
    fixed=train_ppo.obs_fixed_mask(env) if env is not None else None
    D=len(fixed) if fixed is not None else d0
    agent=train_ppo.Agent(D,7,a.get('hidden',256),a.get('init_logstd',-.5),a.get('norm_obs',True),fixed=fixed).to(dev)
    if D>d0:train_ppo.widen_state_dict(agent,ck['agent'],env)
    else:agent.load_state_dict(ck['agent'])
    agent.eval()
    return agent,ck


@torch.no_grad()
def evaluate(make_policy,env,seed):
    """First episode of every env; make_policy(env) is called after the reset and returns policy(obs, info)."""
    u=env.unwrapped;n=u.num_envs;T=gym.registry[u.spec.id].max_episode_steps
    obs,info=env.reset(seed=seed);policy=make_policy(env);held=u._held.clone()
    done=torch.zeros(n,dtype=torch.bool,device=u.device)
    res={k:torch.zeros(n,device=u.device) for k in ('success','fail','guard','len')}
    for t in range(T):
        obs,r,term,trunc,info=env.step(policy(obs,info))
        end=~done&(term|trunc|(t==T-1))
        res['success'][end]=(info['success']&~info['fail'])[end].float();res['fail'][end]=info['fail'][end].float()
        res['guard'][end]=info['guard_violation'][end].float();res['len'][end]=t+1
        done|=end
        if done.all():break
    s=res['success']>0
    out={k:v.mean().item() for k,v in res.items()}
    out.update(held_success=res['success'][held].mean().item(),free_success=res['success'][~held].mean().item(),
               held_fail=res['fail'][held].mean().item(),free_fail=res['fail'][~held].mean().item(),
               len_success=res['len'][s].mean().item() if s.any() else float('nan'))
    return out


def main(args:Args):
    if not args.checkpoint or not args.expert_teacher:raise ValueError('checkpoint and expert_teacher are required')
    run=args.exp_name or f'stall_dagger_{int(time.time())}'
    out=Path(args.out_dir)/run;out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed);np.random.seed(args.seed);dev=torch.device('cuda')
    kw=json.loads(args.env_kwargs);ekw=dict(kw,**json.loads(args.eval_env_kwargs or '{}'));dkw=json.loads(args.expert_kwargs)
    make=lambda n,k:gym.make(args.env_id,num_envs=n,obs_mode='state',sim_backend='physx_cuda',render_mode=None,
                             control_mode='pd_joint_delta_pos',**k)
    env,eval_env=make(args.num_envs,kw),make(args.num_eval_envs,ekw)
    teacher,_=load_agent(args.expert_teacher,dev)
    agent,ck=load_agent(args.checkpoint,dev,env)
    obs,info=env.reset(seed=args.seed);u=env.unwrapped;n=u.num_envs
    if obs.shape[-1]!=agent.norm.mean.numel() or obs.shape[-1]<teacher.norm.mean.numel():
        raise ValueError(f'obs {obs.shape[-1]} vs learner {agent.norm.mean.numel()} / expert teacher {teacher.norm.mean.numel()}')
    expert=StallExpert(env,teacher,**dkw)
    opt=torch.optim.Adam(agent.actor_mean.parameters(),lr=args.lr,eps=1e-5)
    (out/'args.json').write_text(json.dumps(asdict(args),indent=1))
    log=open(out/'metrics.jsonl','a')
    expert_eval=evaluate(lambda e:StallExpert(e,teacher,**dkw),eval_env,seed=12345)
    log.write(json.dumps(dict(it=0,expert_eval=expert_eval))+'\n');log.flush()
    print('expert on the eval cohort:',json.dumps(expert_eval),flush=True)
    B_obs=torch.zeros(args.buffer,obs.shape[-1],device=dev);B_act=torch.zeros(args.buffer,7,device=dev);B_w=torch.zeros(args.buffer,device=dev)
    size=ptr=gstep=0;best=None;t0=time.time()
    schema=dict(asdict(train_ppo.Args(env_id=args.env_id,env_kwargs=args.env_kwargs,eval_env_kwargs=args.eval_env_kwargs,
        hidden=ck['args'].get('hidden',256),init_logstd=ck['args'].get('init_logstd',-.5),norm_obs=ck['args'].get('norm_obs',True),
        seed=args.seed,exp_name=run,out_dir=args.out_dir,checkpoint=args.checkpoint)),dagger=asdict(args))

    def save(name,it,ev):
        atomic_save(dict(agent=agent.state_dict(),dagger_optimizer=opt.state_dict(),args=schema,it=it,step=gstep,eval=ev,
                         expert_eval=expert_eval,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all()),out/name)

    for it in range(1,args.iters+1):
        beta=beta_at(it,args);ends={k:0 for k in ('held','held_success','free','free_success','fail')}
        with torch.no_grad():
            for t in range(args.steps_per_iter):
                a_e=expert(obs,info);a_l=agent.act(obs).clamp(-1,1)
                a_x=(a_e+args.expert_noise*torch.randn_like(a_e)).clamp(-1,1) if args.expert_noise else a_e
                a=torch.where(torch.rand(n,1,device=dev)<beta,a_x,a_l);expert.executed(a)
                idx=(torch.arange(n,device=dev)+ptr)%args.buffer
                B_obs[idx]=obs;B_act[idx]=a_e;B_w[idx]=1+(args.push_weight-1)*expert.mode.float()
                ptr=(ptr+n)%args.buffer;size=min(size+n,args.buffer)
                held=u._held.clone()
                obs,r,term,trunc,info=env.step(a);gstep+=n
                done=term|trunc
                if done.any():
                    ok=info['success']&~info['fail']
                    ends['held']+=int((done&held).sum());ends['held_success']+=int((done&held&ok).sum())
                    ends['free']+=int((done&~held).sum());ends['free_success']+=int((done&~held&ok).sum())
                    ends['fail']+=int((done&info['fail']).sum())
                    obs,fresh=env.reset(options=dict(env_idx=done.nonzero().flatten()))
                    for k in ('blade_seat_force','seat_omega','d_seat'):info[k]=torch.where(done,fresh[k],info[k])
                    expert.reset(done)
        for g in opt.param_groups:g['lr']=lr_at(it,args)
        total=0.
        for _ in range(args.grad_steps):
            j=torch.randint(0,size,(args.batch,),device=dev)
            w=B_w[j];loss=(((agent.actor_mean(agent.norm(B_obs[j]))-B_act[j])**2).mean(-1)*w).sum()/w.sum()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(agent.actor_mean.parameters(),1.);opt.step()
            total+=loss.item()
        rec=dict(it=it,beta=round(beta,3),loss=total/max(1,args.grad_steps),buffer=size,step=gstep,rollout=ends,t=round(time.time()-t0))
        if it%args.eval_freq==0 or it==args.iters:
            ev=evaluate(lambda e:(lambda o,i:agent.act(o)),eval_env,seed=12345);rec['eval']=ev
            save('last.pt',it,ev)
            if best is None or (ev['success'],-ev['fail'])>=best:best=(ev['success'],-ev['fail']);save('best.pt',it,ev)
        log.write(json.dumps(rec)+'\n');log.flush();print(json.dumps(rec),flush=True)
    env.close();eval_env.close()
