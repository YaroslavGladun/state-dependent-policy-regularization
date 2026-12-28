"""Locked 512-episode test cohort, all episodes retained, no checkpoint selection."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import common as C
from models import load_visual


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--policy',required=True)
    p.add_argument('--condition',choices=['clean','noise5','noise10_dropout5','blank'],default='clean')
    p.add_argument('--batches',type=int,default=8);p.add_argument('--batch-seed',type=int,default=500000)
    a=p.parse_args();C.setup(771)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Evaluation already complete')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);visual=ck['kind']!='state'
    net=load_visual(a.checkpoint) if visual else C.load_state(a.checkpoint)
    env=C.make_env(64,visual=visual);rows=[];traces=[];depth_frames=[];initials=[];start=time.monotonic()
    if not visual and a.condition!='clean':raise ValueError('Sensor perturbations only for visual policies')
    for batch in range(a.batches):
        seed=a.batch_seed+batch;obs,_=env.reset(seed=seed)
        initial=C.state_from_env(env);sha=C.fingerprint(initial);initials.append(initial.cpu().numpy())
        assert (initial[:,18]==0).all(), 'Stale grasp flag at reset'
        if not visual:torch.testing.assert_close(obs,initial)
        act_gen=torch.Generator(device=C.DEVICE).manual_seed(900000+batch)
        noise_gen=torch.Generator(device=C.DEVICE).manual_seed(910000+batch)
        ever=torch.zeros(64,dtype=torch.bool,device=C.DEVICE)
        first=torch.full((64,),-1,dtype=torch.int64,device=C.DEVICE)
        returns=torch.zeros(64,device=C.DEVICE);trace=[]
        for t in range(50):
            s=C.state_from_env(env)
            if visual:
                d,pr=C.visual_inputs(obs)
                if batch==0 and a.condition=='clean':depth_frames.append(d[:2,0].cpu().numpy())
                if a.condition=='blank':d=torch.zeros_like(d)
                elif a.condition.startswith('noise'):
                    sigma=5 if a.condition=='noise5' else 10
                    valid=d>0
                    perturb=torch.randn(d.shape,device=C.DEVICE,generator=noise_gen)*sigma
                    d=torch.where(valid,(d.float()+perturb).round().clamp(1,32767),torch.zeros_like(d)).to(torch.int16)
                    if a.condition=='noise10_dropout5':
                        drop=torch.rand(d.shape,device=C.DEVICE,generator=noise_gen)<.05;d=d.masked_fill(drop,0)
                action=net.act(d,pr,generator=act_gen)
            else:action=net.act(obs)
            # Trace is always the true pre-action simulator state, used only for analysis.
            trace.append(torch.cat([s[:,19:22],s[:,29:32],s[:,26:29],action],-1).cpu().numpy())
            obs,r,_,_,info=env.step(action);info=info.get('final_info',info)
            success=info['success'];first=torch.where(success & ~ever,t+1,first);ever|=success;returns+=r
        traces.append(np.stack(trace,axis=1))
        for j in range(64):
            rows.append({'policy':a.policy,'training_seed':a.seed,'condition':a.condition,
                         'batch_seed':seed,'env_index':j,'initial_batch_sha256':sha,
                         'success_once':bool(ever[j]),'success_at_end':bool(info['success'][j]),
                         'first_success_step':int(first[j]),'return':float(returns[j])})
        print(json.dumps({'batch':batch,'success_once':ever.float().mean().item(),
                          'success_at_end':info['success'].float().mean().item()}),flush=True)
        if C.STOP:break
    with (out/'episodes.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    np.savez_compressed(out/'traces.npz',trace=np.concatenate(traces),initial_state=np.concatenate(initials),
                        columns=np.array(['tcp_x','tcp_y','tcp_z','cube_x','cube_y','cube_z','goal_x','goal_y','goal_z','a0','a1','a2','a3']))
    if depth_frames:np.savez_compressed(out/'depth_fixed_episodes.npz',depth_mm=np.stack(depth_frames))
    complete=len(rows)==a.batches*64 and not C.STOP
    summary={'complete':complete,'episodes':len(rows),'success_once':sum(x['success_once'] for x in rows),
             'success_at_end':sum(x['success_at_end'] for x in rows),'config':vars(a),
             'checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
             'wall_seconds':time.monotonic()-start}
    C.atomic_json(out/('complete.json' if complete else 'interrupted.json'),summary)
    env.close()


if __name__=='__main__':main()
