"""Offline depth-conditioned DiT BC; fixed final EMA checkpoint, no test selection."""
import argparse
import copy
import json
import time
from pathlib import Path
import torch
import common as C
from models import DepthDiT


def load_dataset(path):
    root=Path(path);meta=json.loads((root/'complete.json').read_text())
    shards=[torch.load(root/p,map_location='cpu',weights_only=False) for p in meta['shards']]
    assert meta.get('image_size',64)==C.IMAGE_SIZE, 'Dataset resolution mismatch'
    return {k:torch.cat([s[k] for s in shards]).to(C.DEVICE) for k in ['depth','proprio','action','length']}


@torch.no_grad()
def eval_visual(net,env,seeds=(100000,100001),noise_seed=678):
    cpu,gpu=torch.get_rng_state(),torch.cuda.get_rng_state();was=net.training;net.eval()
    gen=torch.Generator(device=C.DEVICE).manual_seed(noise_seed)
    results=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed);ever=torch.zeros(env.num_envs,dtype=torch.bool,device=C.DEVICE)
        for t in range(50):
            d,p=C.visual_inputs(obs);obs,_,_,_,info=env.step(net.act(d,p,generator=gen))
            info=info.get('final_info',info);ever|=info['success']
        results.append([ever.float().mean().item(),info['success'].float().mean().item()])
    torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu);net.train(was)
    return {'success_once':sum(r[0] for r in results)/len(results),'success_at_end':sum(r[1] for r in results)/len(results)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--updates',type=int,default=20000)
    p.add_argument('--batch',type=int,default=256);p.add_argument('--eval-every',type=int,default=2500)
    p.add_argument('--encoder-checkpoint')
    p.add_argument('--freeze-encoder',action='store_true')
    a=p.parse_args();C.setup(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Completed run exists')
    C.atomic_json(out/'config.json',vars(a));log=C.Logger(out/'metrics.jsonl')
    data=load_dataset(a.data);episodes,horizon=data['action'].shape[:2]
    model=DepthDiT().to(C.DEVICE)
    if a.encoder_checkpoint:
        source=torch.load(a.encoder_checkpoint,map_location=C.DEVICE,weights_only=False)
        assert source['image_size']==C.IMAGE_SIZE
        model.encoder.load_state_dict({k.removeprefix('encoder.'):v for k,v in source['model'].items() if k.startswith('encoder.')})
    if a.freeze_encoder:
        assert a.encoder_checkpoint, 'Frozen encoder needs a trained checkpoint'
        for w in model.encoder.parameters():w.requires_grad_(False)
    ema=copy.deepcopy(model).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-6)
    ev=C.make_env(64,visual=True);losses=[];start=time.monotonic()
    for it in range(1,a.updates+1):
        ep=torch.randint(episodes,(a.batch,),device=C.DEVICE)
        length=data['length'][ep]
        t=(torch.rand(a.batch,device=C.DEVICE)*length).long()
        ids=torch.minimum(t[:,None]+torch.arange(model.horizon,device=C.DEVICE)[None],length[:,None]-1)
        loss=model.loss(data['depth'][ep,t],data['proprio'][ep,t],data['action'][ep[:,None],ids])
        lr=1e-4*min(it/500,1)*(.1+.9*.5*(1+__import__('math').cos(__import__('math').pi*it/a.updates)))
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        with torch.no_grad():
            for pe,pn in zip(ema.parameters(),model.parameters()):pe.lerp_(pn,.005)
        losses.append(loss.detach())
        if it%100==0 or it==1:
            log.log(update=it,stage='train',loss=torch.stack(losses).mean().item(),lr=lr);losses.clear()
        if it%a.eval_every==0 or it==a.updates or C.STOP:
            result=eval_visual(ema,ev);log.log(update=it,stage='development',**result)
            C.atomic_save(out/'latest.pt',{'kind':'dit','model':ema.state_dict(),'raw_model':model.state_dict(),
                           'optimizer':opt.state_dict(),'update':it,'config':vars(a),'image_size':C.IMAGE_SIZE})
        if C.STOP:break
    complete=it==a.updates and not C.STOP
    C.atomic_json(out/('complete.json' if complete else 'interrupted.json'),
                  {'complete':complete,'updates':it,'development':result,'wall_seconds':time.monotonic()-start})
    ev.close()


if __name__=='__main__':main()
