"""Sequence DAgger of a recurrent state policy (stall_recurrent.RecurrentStatePolicy) on StallSeatClose-v0 from
stall_expert.StallExpert.

Invariant: rollouts keep every env's hidden state and executed previous action, both zeroed at each episode start; the
expert acts with probability beta per env and step (beta_at, as in stall_dagger) and labels every visited state. Each
iteration stores one T-step chunk per env together with the hidden state the policy had at the chunk's start; training
unrolls the current policy over sampled chunks from that stored state, zeroes it at episode starts inside the chunk, and
takes the loss only where the state is trustworthy: after burn_in steps, or from an in-chunk episode start on. Rows in
push mode weigh push_weight. Evaluation: the policy alone, deterministic, first episode of every eval env (benchmark
kwargs), held / free split (stall_dagger.evaluate); best = (success, -fail). Checkpoints: {'policy', 'kind':
'recurrent_state', 'args' (env_id, env_kwargs, obs_dim, hidden, ...)}; the normaliser is the expert teacher's.
"""
import json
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
from toilet_seat_rl.stall_dagger import beta_at,evaluate,load_agent,lr_at
from toilet_seat_rl.stall_expert import StallExpert
from toilet_seat_rl.stall_recurrent import RecurrentStatePolicy,Runner


@dataclass
class Args:
    env_id: str='StallSeatClose-v0'
    env_kwargs: str='{}'
    eval_env_kwargs: Optional[str]=None
    expert_teacher: Optional[str]=None
    """the release teacher inside the expert; its RunningNorm scales the policy's input"""
    expert_kwargs: str='{}'
    """StallExpert options (JSON): HeldDetector overrides, script={...}"""
    checkpoint: Optional[str]=None
    """optional initial policy weights (a recurrent_state checkpoint)"""
    hidden: int=256
    num_envs: int=1024
    num_eval_envs: int=510
    steps_per_iter: int=64
    """chunk length T"""
    iters: int=60
    keep_iters: int=40
    """chunks of the last keep_iters iterations form the training set"""
    batch_chunks: int=256
    grad_steps: int=150
    burn_in: int=16
    lr: float=3e-4
    lr_min: float=3e-5
    beta0: float=1.
    beta_hold_iters: int=15
    beta_decay_iters: int=15
    push_weight: float=2.
    eval_freq: int=5
    seed: int=1
    out_dir: str='runs'
    exp_name: Optional[str]=None


def valid_mask(start,burn_in):
    """(T,B) bool: steps whose hidden state is exact or refreshed -- t >= burn_in, or at/after an in-chunk episode start."""
    T=start.shape[0];seen=torch.cumsum(start.long(),0)>0
    return seen|(torch.arange(T,device=start.device)>=burn_in)[:,None]


def main(args:Args):
    if not args.expert_teacher:raise ValueError('expert_teacher is required')
    run=args.exp_name or f'stall_seq_dagger_{int(time.time())}'
    out=Path(args.out_dir)/run;out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed);np.random.seed(args.seed);dev=torch.device('cuda')
    kw=json.loads(args.env_kwargs);ekw=dict(kw,**json.loads(args.eval_env_kwargs or '{}'));xkw=json.loads(args.expert_kwargs)
    make=lambda n,k:gym.make(args.env_id,num_envs=n,obs_mode='state',sim_backend='physx_cuda',render_mode=None,
                             control_mode='pd_joint_delta_pos',**k)
    env,eval_env=make(args.num_envs,kw),make(args.num_eval_envs,ekw)
    teacher,_=load_agent(args.expert_teacher,dev)
    obs,info=env.reset(seed=args.seed);u=env.unwrapped;n=u.num_envs;D=obs.shape[-1]
    if D!=teacher.norm.mean.numel():raise ValueError(f'obs {D} != expert teacher {teacher.norm.mean.numel()}')
    policy=RecurrentStatePolicy(teacher.norm,D,7,args.hidden).to(dev)
    if args.checkpoint:policy.load_state_dict(torch.load(args.checkpoint,map_location=dev,weights_only=False)['policy'])
    expert=StallExpert(env,teacher,**xkw)
    opt=torch.optim.Adam([p for p in policy.parameters() if p.requires_grad],lr=args.lr,eps=1e-5)
    (out/'args.json').write_text(json.dumps(asdict(args),indent=1))
    log=open(out/'metrics.jsonl','a')
    expert_eval=evaluate(lambda e:StallExpert(e,teacher,**xkw),eval_env,seed=12345)
    log.write(json.dumps(dict(it=0,expert_eval=expert_eval))+'\n');log.flush()
    print('expert on the eval cohort:',json.dumps(expert_eval),flush=True)
    K,T=args.keep_iters,args.steps_per_iter
    B_obs=torch.zeros(K,T,n,D,device=dev);B_prev=torch.zeros(K,T,n,7,device=dev);B_act=torch.zeros(K,T,n,7,device=dev)
    B_w=torch.zeros(K,T,n,device=dev);B_start=torch.zeros(K,T,n,dtype=torch.bool,device=dev);B_h0=torch.zeros(K,n,args.hidden,device=dev)
    h=policy.initial(n,dev);a_prev=torch.zeros(n,7,device=dev);start=torch.ones(n,dtype=torch.bool,device=dev)
    filled=gstep=0;best=None;t0=time.time()
    schema=dict(asdict(args),obs_dim=D,act_dim=7,kind='recurrent_state')

    def save(name,it,ev):
        atomic_save(dict(policy=policy.state_dict(),kind='recurrent_state',args=schema,optimizer=opt.state_dict(),it=it,step=gstep,
                         eval=ev,expert_eval=expert_eval,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all()),out/name)

    for it in range(1,args.iters+1):
        beta=beta_at(it,args);slot=(it-1)%K;ends={k:0 for k in ('held','held_success','free','free_success','fail')}
        B_h0[slot]=h
        with torch.no_grad():
            for t in range(T):
                a_e=expert(obs,info)
                a_l,h=policy.step(obs,a_prev,h)
                a=torch.where(torch.rand(n,1,device=dev)<beta,a_e,a_l.clamp(-1,1));expert.executed(a)
                B_obs[slot,t]=obs;B_prev[slot,t]=a_prev;B_act[slot,t]=a_e;B_start[slot,t]=start
                B_w[slot,t]=1+(args.push_weight-1)*expert.mode.float()
                a_prev=a;held=u._held.clone()
                obs,r,term,trunc,info=env.step(a);gstep+=n
                done=term|trunc;start=done.clone()
                if done.any():
                    ok=info['success']&~info['fail']
                    ends['held']+=int((done&held).sum());ends['held_success']+=int((done&held&ok).sum())
                    ends['free']+=int((done&~held).sum());ends['free_success']+=int((done&~held&ok).sum())
                    ends['fail']+=int((done&info['fail']).sum())
                    obs,fresh=env.reset(options=dict(env_idx=done.nonzero().flatten()))
                    for k in ('blade_seat_force','seat_omega','d_seat'):info[k]=torch.where(done,fresh[k],info[k])
                    expert.reset(done);h=torch.where(done[:,None],torch.zeros_like(h),h);a_prev=torch.where(done[:,None],torch.zeros_like(a_prev),a_prev)
        filled=min(filled+1,K)
        for g in opt.param_groups:g['lr']=lr_at(it,args)
        total=0.
        for _ in range(args.grad_steps):
            s=torch.randint(0,filled,(args.batch_chunks,),device=dev);e=torch.randint(0,n,(args.batch_chunks,),device=dev)
            o,p,y,w,st=(B[s,:,e].transpose(0,1) for B in (B_obs,B_prev,B_act,B_w,B_start))
            pred=policy.unroll(o,p,B_h0[s,e],st)
            w=w*valid_mask(st,args.burn_in).float()
            loss=(((pred-y)**2).mean(-1)*w).sum()/w.sum().clamp(min=1.)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(policy.parameters(),1.);opt.step()
            total+=loss.item()
        rec=dict(it=it,beta=round(beta,3),loss=total/max(1,args.grad_steps),chunks=filled*n,step=gstep,rollout=ends,t=round(time.time()-t0))
        if it%args.eval_freq==0 or it==args.iters:
            policy.eval();ev=evaluate(lambda e:Runner(policy,e.unwrapped.num_envs,dev),eval_env,seed=12345);policy.train()
            rec['eval']=ev;save('last.pt',it,ev)
            if best is None or (ev['success'],-ev['fail'])>=best:best=(ev['success'],-ev['fail']);save('best.pt',it,ev)
        log.write(json.dumps(rec)+'\n');log.flush();print(json.dumps(rec),flush=True)
    env.close();eval_env.close()
