"""Train only a release_v1 aux head on a frozen tcp_recurrent_depth student, for the robot's seat-down ending.

The actor (CNN, proprio encoder, GRU, action head) is frozen and copied unchanged, so the policy stays bit for bit the
input student; a check on fresh frames asserts identical actions. The aux head reads the frozen features x =
[image 256, proprio 128] (aux_proprio), exactly as distill_vision.Student's aux, so the robot can read the seat's state
from depth and robot proprioception only. Labels follow auxiliary.ReleaseTargets field for field, but per row: the
stall env randomizes the seat's rest and balance angles, so theta = atan2(sin, cos) and 'released' uses each row's own
balance angle (toilet_geom[8]); seat_angle_over_stop is theta / that row's rest angle.
Rows run on post_success_steps (3 s) past the simulator's success, as on the robot, where the episode only ends when
the seat-down rule fires: the head must learn the closed seat at rest, which a success-terminated episode shows for
only its 15 hold steps. Data: the student acts as deployed (deterministic mean) on noise_fraction of the rows with Gaussian noise added to
the executed TCP action, for coverage. Training uses features computed on the fly, so no image replay is kept.
Simulation-only development; the done rule built on this head is checked separately (tcp_robot_audit).
"""
import json,math,time
from pathlib import Path
import hydra,numpy as np,torch
from omegaconf import DictConfig,OmegaConf
from toilet_seat_rl.env import ROOT
from toilet_seat_rl.auxiliary import ReleaseTargets
from toilet_seat_rl.checkpoints import atomic_save
from toilet_seat_rl.stall_env import HORIZON
from toilet_seat_rl.tcp_action_contract import action_contract
from toilet_seat_rl.tcp_student import KIND,build_student,camera_env,check_layout,checkpoint_bytes


def label_indices(names):
    idx={f:[i for i,n in enumerate(names) if n==f] for f in ('extra.seat','extra.tip_to_seat','extra.face_to_hook','extra.toilet_geom')}
    assert [len(v) for v in idx.values()]==[4,1,3,14],{k:len(v) for k,v in idx.items()}
    return idx


def release_labels(state,idx):
    """ReleaseTargets fields with per-row rest/balance angles (see module docstring)."""
    seat=state[:,idx['extra.seat']];geom=state[:,idx['extra.toilet_geom']]
    theta=torch.atan2(seat[:,1:2],seat[:,2:3]);balance=geom[:,8:9]
    clearance=state[:,idx['extra.tip_to_seat']]/.2
    closed=(theta<=math.radians(2)).to(state.dtype);released=(theta<balance-math.radians(2)).to(state.dtype)
    return torch.cat([seat[:,:3],seat[:,3:4]*.5,clearance,closed,released,state[:,idx['extra.face_to_hook']]/.5],1).clamp(-5,5)


@torch.no_grad()
def collect(student,env,steps,seed,noise_std,noise_fraction,idx,device,post_success_steps=45):
    u=env.unwrapped;obs,_=env.reset(seed=seed);N=u.num_envs;A=student.act_dim
    h=student.initial(N,device);a_prev=torch.zeros(N,A,device=device);previous=None;start=torch.ones(N,dtype=torch.bool,device=device)
    noisy=(torch.arange(N,device=device)<int(round(noise_fraction*N)))[:,None]
    X,Y=[],[];image=u.depth_processor.frame(obs);episodes=0;after=torch.zeros(N,dtype=torch.long,device=device)
    for _ in range(steps):
        state=obs['state'];keep=(~start).float()[:,None];h=h*keep;a_prev=a_prev*keep
        prevf=image if previous is None else torch.where(start[:,None,None,None],image,previous)
        x,_=student.features(torch.cat([image,prevf],1),state[:,:23]);h=student.gru(torch.cat([x,a_prev],-1),h)
        action=student.head(torch.cat([x,h],-1)).clamp(-1,1)
        X.append(x.half());Y.append(release_labels(state,idx))
        action=torch.where(noisy,(action+noise_std*torch.randn_like(action)).clamp(-1,1),action)
        previous=image.clone();a_prev=action.clone()
        obs,_,term,trunc,info=env.step(action)
        # success does not end a row: the robot runs on until its rule fires, so the head must see the seat at rest
        after=torch.where(info['success']&~info['fail'],after+1,torch.zeros_like(after))
        start=info['fail']|trunc|(u.elapsed_steps>=HORIZON)|(after>post_success_steps)
        if start.any():episodes+=int(start.sum());after[start]=0;obs,_=env.reset(options={'env_idx':start.nonzero().flatten()})
        image=u.depth_processor.frame(obs)
    return torch.cat(X).float(),torch.cat(Y),episodes


def field_report(pred,y):
    out={f:float((pred[:,i]-y[:,i]).square().mean()) for i,f in enumerate(ReleaseTargets.fields)}
    closed=y[:,5]>.5
    out['closed_accuracy_at_0.5']=float(((pred[:,5]>.5)==closed).float().mean())
    out['closed_rows']=int(closed.sum());out['rows']=len(y)
    return out


@hydra.main(version_base='1.3',config_path='../../configs',config_name='tcp_student_aux')
def main(cfg:DictConfig):
    torch.set_num_threads(int(cfg.threads));torch.manual_seed(int(cfg.seed));np.random.seed(int(cfg.seed))
    device=torch.device(str(cfg.device))
    ck,digest=checkpoint_bytes(cfg.student)
    if ck.get('kind')!=KIND or int(ck['model'].get('aux_dim',0))!=0:raise ValueError(f'Expected a {KIND} student without an aux head')
    out=ROOT/'outputs'/str(cfg.name)
    if out.exists():raise ValueError(f'{out} exists; choose a new experiment name')
    out.mkdir(parents=True);OmegaConf.save(cfg,out/'resolved.yaml')
    dim,adapter=action_contract(ck);spec=dict(ck['model'],aux_dim=ReleaseTargets.dim,aux_proprio=True)
    original=build_student(ck['model'],dim,device=device);original.load_state_dict(ck['student']);original.eval()
    student=build_student(spec,dim,device=device);missing=student.load_state_dict(ck['student'],strict=False)
    if missing.unexpected_keys or not missing.missing_keys or any(not k.startswith('aux.') for k in missing.missing_keys):
        raise ValueError(f'Only the aux head may be new: {missing}')
    for n,p in student.named_parameters():p.requires_grad_(n.startswith('aux.'))
    student.eval()
    tc=OmegaConf.to_container(cfg.training,resolve=True)
    kw=dict(ck['metadata']['env_kwargs'],physics_seed=int(cfg.physics_seed))
    vkw=dict(ck['metadata']['env_kwargs'],physics_seed=int(cfg.validation.physics_seed))
    t0=time.monotonic();env=camera_env(int(tc['num_envs']),kw,adapter,spec);idx=label_indices(check_layout(env))
    X,Y,ep=collect(student,env,int(tc['steps']),int(cfg.seed),float(tc['noise_std']),float(tc['noise_fraction']),idx,device);env.close()
    val=camera_env(int(cfg.validation.num_envs),vkw,adapter,spec)
    VX,VY,vep=collect(student,val,int(cfg.validation.steps),int(cfg.validation.seed),0.,0.,idx,device)
    # the actor is unchanged: same actions as the input student on fresh validation frames
    obs,_=val.reset(seed=int(cfg.validation.seed)+1);u=val.unwrapped;img=u.depth_processor.frame(obs);img=torch.cat([img,img],1)
    p=obs['state'][:,:23];a0=torch.zeros(len(p),dim,device=device);h0=student.initial(len(p),device)
    with torch.no_grad():same=float((original.step(img,p,a0,h0)[0]-student.step(img,p,a0,h0)[0]).abs().max())
    val.close()
    if same!=0.:raise RuntimeError(f'Actor changed: max |delta action| {same}')
    opt=torch.optim.Adam(student.aux.parameters(),lr=float(tc['lr']));log=[]
    for epoch in range(int(tc['epochs'])):
        student.aux.train();losses=[]
        for b in torch.randperm(len(X),device=device).split(int(tc['batch'])):
            loss=(student.aux(X[b])-Y[b]).square().mean();opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss))
        student.aux.eval()
        with torch.no_grad():vp=torch.cat([student.aux(v) for v in VX.split(65536)])
        row=dict(epoch=epoch+1,train_loss=float(np.mean(losses)),val_loss=float((vp-VY).square().mean()));log.append(row);print(json.dumps(row),flush=True)
    with torch.no_grad():vp=torch.cat([student.aux(v) for v in VX.split(65536)])
    report=dict(student=str(Path(cfg.student).resolve()),student_sha256=digest,train_rows=len(X),train_episodes_ended=ep,
                val_rows=len(VX),val_episodes_ended=vep,actor_max_abs_action_change=same,epochs=log,validation_fields=field_report(vp,VY),
                seconds=time.monotonic()-t0)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    result=dict(ck);result['student']=student.state_dict();result['model']=spec
    result['aux_spec']=dict(version='release_v1',fields=ReleaseTargets.fields,
        labels='per row: theta=atan2(sin,cos); seat_angle_over_stop=theta/row rest angle; released uses row balance angle',
        note='aux head trained alone on the frozen actor features; actor identical to the input student')
    result['aux_training']=dict(input_sha256=digest,config=OmegaConf.to_container(cfg,resolve=True),report=report)
    atomic_save(result,out/'student_aux.pt');print(json.dumps(report['validation_fields'],indent=1))


if __name__=='__main__':
    main()
