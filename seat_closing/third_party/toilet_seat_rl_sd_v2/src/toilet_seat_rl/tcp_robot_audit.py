"""Robot-readiness audit of a tcp_recurrent_depth student with a release_v1 aux head, simulation only.

On a validation cohort of the fixed stall benchmark (tcp_evaluate.environment_for_evaluation, split=validation) the
student acts exactly as bcr_dnn_py's sd_tcp_rl would: deterministic mean, GRU memory, IK adapter, one depth noise
profile. Every step it also applies the robot's seat-down ending to the aux head (closed >= done_closed, |omega| <=
done_omega, blade clearance >= done_dist for done_steps consecutive steps) and records when it fires against the
simulator's truth: the first step the seat is closed (theta <= 2 deg), the success step, the failure step. It also
records the commanded blade-tip target positions (FK of q + the adapter's joint delta, before the env limiter, which
only shrinks it) up to the step the rule fires, for the robot's streaming tip box.
As on the robot, the simulator's success does not end a row: it runs on until the rule fires, a failure (a contact
after success included), the horizon, or post_success_steps past the success without the rule firing ('not_fired').
Outputs outputs/robot_audit/<name>/summary.json and episodes.jsonl. Seeds must be validation seeds (< 700000).
"""
import json,math,time
from pathlib import Path
import hydra,numpy as np,torch
from omegaconf import DictConfig,OmegaConf
from toilet_seat_rl.env import ROOT
from toilet_seat_rl.stall_env import HORIZON
from toilet_seat_rl.tcp_action_contract import action_contract
from toilet_seat_rl.tcp_evaluate import environment_for_evaluation
from toilet_seat_rl.tcp_student import KIND,camera_env,check_layout,checkpoint_bytes,load_tcp_student


@torch.no_grad()
def run_batch(student,ck,cfg,n,seed,physics_seed,device):
    dim,adapter=action_contract(ck);spec=dict(ck['model'],depth_noise=str(cfg.noise))
    kw=environment_for_evaluation(ck['metadata'],split='validation',physics_seed=physics_seed)
    torch.manual_seed(seed);np.random.seed(seed)
    env=camera_env(n,kw,adapter,spec);u=env.unwrapped;obs,info=env.reset(seed=seed);check_layout(env)
    rule=cfg.done;h=student.initial(n,device);a_prev=torch.zeros(n,dim,device=device)
    image=u.depth_processor.frame(obs);previous=image.clone()
    done=torch.zeros(n,dtype=torch.bool,device=device);fire=torch.full((n,),-1,dtype=torch.long,device=device)
    run=torch.zeros(n,dtype=torch.long,device=device);first_closed=fire.clone();succ=fire.clone();end_step=torch.full((n,),HORIZON,dtype=torch.long,device=device)
    outcome=['timeout']*n;fire_state=[None]*n
    lo=torch.full((n,3),9.,device=device);hi=torch.full((n,3),-9.,device=device)
    held,side,stall=u._held.clone(),u._side.clone(),list(u.env_toilets)
    for t in range(HORIZON):
        state=obs['state']
        mean,aux,h=student.step(torch.cat([image,previous],1),state[:,:23],a_prev,h);action=mean.clamp(-1,1)
        action=torch.where(done[:,None],torch.zeros_like(action),action)
        joint=env.adapter.delta_action(u.agent.robot.qpos,action)
        live=~done&(fire<0)
        target=env.adapter.pose(u.agent.robot.qpos+env.adapter.joint_delta*joint)[:,:3,3]
        lo=torch.where(live[:,None],torch.minimum(lo,target),lo);hi=torch.where(live[:,None],torch.maximum(hi,target),hi)
        ok=(aux[:,5]>=rule.closed)&((aux[:,3]*4).abs()<=rule.omega_rad_s)&(aux[:,4]*.2>=rule.dist_m)
        run=torch.where(ok,run+1,torch.zeros_like(run))
        newly=(run>=int(rule.steps))&(fire<0)&~done
        for i in newly.nonzero().flatten().tolist():
            fire[i]=t;fire_state[i]=dict(theta_deg=float(info['seat_theta'][i])*180/math.pi,omega=float(info['seat_omega'][i]),
                clearance_m=float(state[i,35]),blade_force=float(info['blade_seat_force'][i]),aux=aux[i].tolist())
        previous=image.clone();a_prev=action
        obs,_,term,trunc,info=env.step(action);image=u.depth_processor.frame(obs)
        theta=info['seat_theta']*180/math.pi
        first_closed=torch.where((first_closed<0)&~done&(theta<=2),torch.full_like(first_closed,t+1),first_closed)
        ok=info['success']&~info['fail']
        succ=torch.where((succ<0)&ok&~done,torch.full_like(succ,t+1),succ)
        end=~done&(info['fail']|trunc|(t==HORIZON-1)|(fire>=0)|((succ>=0)&(t+1-succ>int(cfg.post_success_steps))))
        for i in end.nonzero().flatten().tolist():
            if bool(info['fail'][i]):outcome[i]=('contact_after_success' if int(succ[i])>=0 else 'forbidden_contact') if bool(info['forbidden_contact'][i]) else 'guard'
            elif int(fire[i])>=0:outcome[i]='success' if int(succ[i])>=0 else 'fired_before_success'
            else:outcome[i]='not_fired' if int(succ[i])>=0 else 'timeout'
            end_step[i]=t+1
        done|=end
        if bool(done.all()):break
    env.close()
    rows=[]
    for i in range(n):
        f=int(fire[i]);rows.append(dict(row=i,seed=seed,physics_seed=physics_seed,stall=stall[i],held=bool(held[i]),side='right' if float(side[i])>0 else 'left',
            outcome=outcome[i],end_step=int(end_step[i]),first_closed_step=int(first_closed[i]),success_step=int(succ[i]),fire_step=f,
            fire_after_success_steps=f+1-int(succ[i]) if f>=0 and int(succ[i])>=0 else None,fire_state=fire_state[i],
            fired_before_end=f>=0 and f<int(end_step[i]),tip_target_min=lo[i].tolist(),tip_target_max=hi[i].tolist()))
    return rows


def summarize(rows,cfg):
    """success: the simulator's success came and then the rule fired, with no failure in between."""
    count=lambda k:sum(r['outcome']==k for r in rows)
    s=[r for r in rows if r['outcome']=='success']
    lag=[r['fire_after_success_steps'] for r in s]
    early=[r for r in rows if r['fire_step']>=0 and (r['fire_state']['theta_deg']>2 or r['fire_state']['clearance_m']<.05)]
    box=lambda rs:dict(min=np.min([r['tip_target_min'] for r in rs],0).tolist(),max=np.max([r['tip_target_max'] for r in rs],0).tolist()) if rs else None
    reached=[r for r in rows if r['success_step']>=0]
    return dict(episodes=len(rows),outcomes={k:count(k) for k in ('success','not_fired','contact_after_success','fired_before_success','forbidden_contact','guard','timeout')},
        success_rate=len(s)/len(rows),simulator_success_reached=len(reached),
        fired_while_not_down=len(early),fired_while_not_down_rows=[(r['seed'],r['row'],r['outcome'],r['fire_state']) for r in early][:20],
        fire_after_success_steps=dict(min=int(min(lag)),median=float(np.median(lag)),p95=float(np.percentile(lag,95)),max=int(max(lag))) if lag else None,
        by_group={g:dict(episodes=len(rs),success=sum(r['outcome']=='success' for r in rs),simulator_success=sum(r['success_step']>=0 for r in rs))
                  for g,rs in (('free',[r for r in rows if not r['held']]),('held',[r for r in rows if r['held']]),
                               ('right',[r for r in rows if r['side']=='right']),('left',[r for r in rows if r['side']=='left']))},
        tip_target_box_until_fire_or_end=dict(all=box(rows),successes=box(s),right=box([r for r in rows if r['side']=='right']),left=box([r for r in rows if r['side']=='left'])),
        done_rule=OmegaConf.to_container(cfg.done),post_success_steps=int(cfg.post_success_steps),noise=str(cfg.noise),simulation_only=True)


@hydra.main(version_base='1.3',config_path='../../configs',config_name='tcp_robot_audit')
def main(cfg:DictConfig):
    if int(cfg.seed)>=700000 or int(cfg.physics_seed)>=800000:raise ValueError('Robot audits use validation seeds only')
    device=torch.device(str(cfg.device));torch.set_num_threads(int(cfg.threads))
    ck,digest=checkpoint_bytes(cfg.checkpoint)
    if ck.get('kind')!=KIND or int(ck['model'].get('aux_dim',0))!=10:raise ValueError('Needs a tcp_recurrent_depth student with a release_v1 aux head')
    out=ROOT/'outputs/robot_audit'/str(cfg.name)
    if out.exists():raise ValueError(f'{out} exists; choose a new name')
    out.mkdir(parents=True);OmegaConf.save(cfg,out/'resolved.yaml')
    student=load_tcp_student(ck,device);rows=[];t0=time.monotonic()
    for b,offset in enumerate(range(0,int(cfg.episodes),int(cfg.batch_size))):
        batch=run_batch(student,ck,cfg,min(int(cfg.batch_size),int(cfg.episodes)-offset),int(cfg.seed)+b,int(cfg.physics_seed)+b,device)
        rows+=batch
        with (out/'episodes.jsonl').open('a') as fh:
            for r in batch:fh.write(json.dumps(r)+'\n')
        print(json.dumps(dict(batch=b,done=len(rows),successes=sum(r['outcome']=='success' for r in rows),seconds=round(time.monotonic()-t0))),flush=True)
    summary=dict(checkpoint=str(Path(cfg.checkpoint).resolve()),checkpoint_sha256=digest,seed=int(cfg.seed),physics_seed=int(cfg.physics_seed),
                 batch_size=int(cfg.batch_size),**summarize(rows,cfg))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='fired_while_not_down_rows'},indent=1))


if __name__=='__main__':
    main()
