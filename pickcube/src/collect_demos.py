"""Collect full successful expert episodes; retain compact mm depth and raw state."""
import argparse
import hashlib
import time
from pathlib import Path
import torch
import common as C


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--expert',required=True)
    p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=1024)
    p.add_argument('--seed',type=int,default=200000)
    p.add_argument('--behavior-noise',type=float,default=.05)
    a=p.parse_args();C.setup(a.seed)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Dataset already complete')
    model=C.load_state(a.expert);env=C.make_env(64,visual=True)
    expert_sha=hashlib.sha256(Path(a.expert).read_bytes()).hexdigest()
    saved=0;attempts=0;shards=[];log=C.Logger(out/'collection.jsonl')
    # Fixed upper bound prevents endless sampling from a poor expert.
    for batch in range(4*((a.episodes+63)//64)):
        obs,_=env.reset(seed=a.seed+batch)
        ds,ps,ss,acts,executed=[],[],[],[],[]
        ever=torch.zeros(64,dtype=torch.bool,device=C.DEVICE)
        first=torch.full((64,),50,dtype=torch.int64,device=C.DEVICE)
        for t in range(50):
            d,pv=C.visual_inputs(obs);s=C.state_from_env(env);action=model.act(s)
            ds.append(d.cpu());ps.append(pv.cpu());ss.append(s.cpu());acts.append(action.cpu())
            # Modest behaviour perturbations provide recovery states. Clean expert
            # means remain the supervised targets; actual executed actions are retained.
            behavior=(action+torch.randn_like(action)*a.behavior_noise*(~ever)[:,None]).clamp(-1,1)
            executed.append(behavior.cpu())
            obs,_,_,_,info=env.step(behavior);info=info.get('final_info',info)
            first=torch.where(info['success'] & ~ever,t+1,first);ever|=info['success']
        mask=ever.cpu();ids=mask.nonzero().flatten()[:a.episodes-saved];attempts+=64
        if len(ids):
            data={k:torch.stack(v,1)[ids] for k,v in [('depth',ds),('proprio',ps),('state',ss),('action',acts),('executed_action',executed)]}
            data['batch_seed']=a.seed+batch;data['env_indices']=ids
            # Keep the full raw episode, but train uniformly up to first success + 5 hold steps.
            data['length']=(first.cpu()[ids]+5).clamp(max=50)
            data['first_success_step']=first.cpu()[ids]
            data['image_size']=C.IMAGE_SIZE
            name=f'shard_{batch:03d}.pt';C.atomic_save(out/name,data);shards.append(name);saved+=len(ids)
        log.log(batch=batch,saved_episodes=saved,attempted_episodes=attempts,
                success_once=ever.float().mean().item(),success_at_end=info['success'].float().mean().item())
        if saved>=a.episodes or C.STOP:break
    complete=saved>=a.episodes
    C.atomic_json(out/('complete.json' if complete else 'interrupted.json'),
                  {'complete':complete,'episodes':saved,'attempted_episodes':attempts,'env_steps':attempts*50,
                   'shards':shards,'config':vars(a),'selection':'success_once within 50 steps',
                   'depth_unit':'mm','observation_time':'pre-action','horizon':50,'image_size':C.IMAGE_SIZE,
                   'training_time_sampling':'uniform per episode up to first_success_step + 5, capped at 50',
                   'expert_sha256':expert_sha,
                   'shard_sha256':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in shards}})
    env.close()
    if not complete:raise RuntimeError('Insufficient demonstrations or interrupted')


if __name__=='__main__':main()
