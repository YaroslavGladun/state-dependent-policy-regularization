"""Online matched-budget teacher occupancy BC / learner occupancy DAgger.

State distillation queries the frozen depth DiT. Visual distillation queries
the frozen state teacher. Every label is attached to the pre-action observation.
"""
import argparse
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import common as C
from models import DepthPolicy, load_visual
from train_dit import eval_visual


def main():
    p=argparse.ArgumentParser();p.add_argument('--teacher',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',required=True,type=int);p.add_argument('--kind',choices=['state','depth'],required=True)
    p.add_argument('--behavior',choices=['dagger','teacher'],default='dagger')
    p.add_argument('--iterations',type=int,default=600);p.add_argument('--envs',type=int,default=64)
    p.add_argument('--rollout',type=int,default=16);p.add_argument('--updates',type=int,default=20)
    p.add_argument('--batch',type=int,default=256);p.add_argument('--capacity',type=int,default=65536)
    p.add_argument('--eval-every',type=int,default=50)
    a=p.parse_args();C.setup(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Completed run exists')
    C.atomic_json(out/'config.json',vars(a));log=C.Logger(out/'metrics.jsonl')
    is_state=a.kind=='state'
    teacher=load_visual(a.teacher) if is_state else C.load_state(a.teacher)
    for w in teacher.parameters():w.requires_grad_(False)
    net=C.StateAgent().to(C.DEVICE) if is_state else DepthPolicy().to(C.DEVICE)
    opt=torch.optim.Adam(net.actor.parameters() if is_state else net.parameters(),lr=3e-4)
    env=C.make_env(a.envs,visual=True);ev=C.make_env(64,visual=not is_state)
    obs,_=env.reset(seed=30000+a.seed)
    gen=torch.Generator(device=C.DEVICE).manual_seed(a.seed+51000)
    target=torch.empty((a.capacity,C.ACTION_DIM),device=C.DEVICE)
    if is_state:
        states=torch.empty((a.capacity,C.STATE_DIM),device=C.DEVICE)
    else:
        depths=torch.empty((a.capacity,1,C.IMAGE_SIZE,C.IMAGE_SIZE),dtype=torch.int16,device=C.DEVICE)
        props=torch.empty((a.capacity,C.PROPRIO_DIM),device=C.DEVICE)
    pos=0;size=0;start=time.monotonic();env_steps=0
    for it in range(1,a.iterations+1):
        net.eval();success=[]
        beta=1. if a.behavior=='teacher' else max(0.,min(1.,1-(it-20)/180))
        for t in range(a.rollout):
            with torch.no_grad():
                d,pr=C.visual_inputs(obs);s=C.state_from_env(env)
                label=teacher.act(d,pr,generator=gen) if is_state else teacher.act(s)
                student=net.act(s) if is_state else net.act(d,pr)
                idx=(torch.arange(a.envs,device=C.DEVICE)+pos)%a.capacity
                target[idx]=label
                if is_state:states[idx]=s
                else:depths[idx]=d;props[idx]=pr
                pos=(pos+a.envs)%a.capacity;size=min(a.capacity,size+a.envs)
                mask=torch.rand((a.envs,1),device=C.DEVICE)<beta
                action=torch.where(mask,label,student)
                obs,_,_,_,info=env.step(action)
                if 'final_info' in info:
                    success.append(info['final_info']['episode']['success_once'].float().mean().item())
                env_steps+=a.envs
        net.train();losses=[]
        # Same optimizer updates, replay capacity, labelled steps across depth ablations.
        lr=3e-4*(.1+.9*(1-(it-1)/a.iterations))
        for g in opt.param_groups:g['lr']=lr
        for j in range(a.updates):
            ix=torch.randint(size,(a.batch,),device=C.DEVICE)
            pred=net.actor(states[ix]) if is_state else net(depths[ix],props[ix])
            loss=F.mse_loss(pred,target[ix])
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            losses.append(loss.detach())
        if it%10==0 or it==1:
            log.log(iteration=it,env_steps=env_steps,updates=it*a.updates,stage='train',
                    loss=torch.stack(losses).mean().item(),beta=beta,replay_size=size,
                    rollout_success_once=sum(success)/len(success) if success else None)
        if it%a.eval_every==0 or it==a.iterations or C.STOP:
            result=C.evaluate_state(net,ev) if is_state else eval_visual(net,ev)
            log.log(iteration=it,env_steps=env_steps,updates=it*a.updates,stage='development',**result)
            C.atomic_save(out/'latest.pt',{'model':net.state_dict(),'optimizer':opt.state_dict(),
                           'kind':a.kind,'iteration':it,'env_steps':env_steps,'config':vars(a),'image_size':C.IMAGE_SIZE})
        if C.STOP:break
    complete=it==a.iterations and not C.STOP
    C.atomic_json(out/('complete.json' if complete else 'interrupted.json'),
                  {'complete':complete,'env_steps':env_steps,'updates':it*a.updates,
                   'development':result,'wall_seconds':time.monotonic()-start})
    env.close();ev.close()


if __name__=='__main__':main()
