"""Direct depth behavioural cloning from the SAME source demonstrations as DiT.

This control tests whether the multi-stage pipeline is needed on this benchmark.
"""
import argparse
import math
import time
from pathlib import Path
import torch
from torch.nn import functional as F
import common as C
from models import DepthPolicy
from train_dit import load_dataset, eval_visual


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',required=True,type=int);p.add_argument('--updates',type=int,default=20000)
    p.add_argument('--eval-every',type=int,default=2500);p.add_argument('--batch',type=int,default=256)
    a=p.parse_args();C.setup(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Completed run exists')
    C.atomic_json(out/'config.json',vars(a));log=C.Logger(out/'metrics.jsonl');data=load_dataset(a.data)
    episodes,horizon=data['action'].shape[:2]
    model=DepthPolicy().to(C.DEVICE);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    ev=C.make_env(64,visual=True);losses=[];start=time.monotonic()
    for it in range(1,a.updates+1):
        ep=torch.randint(episodes,(a.batch,),device=C.DEVICE)
        t=(torch.rand(a.batch,device=C.DEVICE)*data['length'][ep]).long()
        loss=F.mse_loss(model(data['depth'][ep,t],data['proprio'][ep,t]),data['action'][ep,t])
        lr=3e-4*min(it/500,1)*(.1+.9*.5*(1+math.cos(math.pi*it/a.updates)))
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        losses.append(loss.detach())
        if it%100==0 or it==1:
            log.log(update=it,stage='train',loss=torch.stack(losses).mean().item(),lr=lr);losses.clear()
        if it%a.eval_every==0 or it==a.updates or C.STOP:
            result=eval_visual(model,ev);log.log(update=it,stage='development',**result)
            C.atomic_save(out/'latest.pt',{'kind':'depth','model':model.state_dict(),'optimizer':opt.state_dict(),
                                         'update':it,'config':vars(a),'image_size':C.IMAGE_SIZE})
        if C.STOP:break
    complete=it==a.updates and not C.STOP
    C.atomic_json(out/('complete.json' if complete else 'interrupted.json'),
                  {'complete':complete,'updates':it,'development':result,'wall_seconds':time.monotonic()-start})
    ev.close()


if __name__=='__main__':main()
