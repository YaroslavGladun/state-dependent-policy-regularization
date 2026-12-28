"""Export a tcp_recurrent_depth student with a release_v1 aux head for bcr_dnn_py's sd_tcp_rl control.

checkpoint.pt holds plain values and tensors only (torch.load(weights_only=True) reads it): the student's weights,
its architecture, the TCP action contract (the IK adapter's effective settings, the URDF's SHA-256), the observation
contract, the aux spec, the trained start joints of both sides, the horizon and provenance strings.
golden.npz is the reference the robot-side port is tested against, all from the training code:
- seq_<side>_*: consecutive deployment steps in the measured stall from that side's start (depth noise v3): frame
  (6 band channels of the current frame, uint8; the student sees [frame, previous frame], previous = frame on step 0),
  proprio (23), a_prev (7, the previous executed TCP action), h_in (256), action (7, raw TCP mean), aux (10), h_out
  (256), q (7, the measured joints) and joint (7, the IK adapter's normalized joint delta for clamp(action,-1,1) at q);
- ik_q, ik_action, ik_joint: the adapter in float64 on CPU at random joints near both starts and random 7-D actions.
usage: python -m toilet_seat_rl.tcp_robot_export CHECKPOINT NAME
"""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np,torch
from toilet_seat_rl.env import ROOT
from toilet_seat_rl.stall_env import HORIZON,MEASURED
from toilet_seat_rl.tcp_action_contract import action_contract
from toilet_seat_rl.tcp_control import DEFAULT_URDF
from toilet_seat_rl.tcp_nullspace import TCPNullspaceActionAdapter
from toilet_seat_rl.tcp_student import KIND,camera_env,check_layout,checkpoint_bytes,load_tcp_student
from toilet_seat_down_env import START_STATES_SD

FORMAT='sd_tcp_rl_v1';STEPS=6


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,(bool,int,float,str)) or value is None:return value
    if isinstance(value,(np.floating,np.integer)):return value.item()
    raise TypeError(f'not a plain value: {type(value)}')


@torch.no_grad()
def sequence(student,ck,side,device):
    dim,adapter=action_contract(ck);spec=dict(ck['model'],depth_noise='v3')
    kw=dict(ck['metadata']['env_kwargs'],stalls=[MEASURED],start_states=[f'sd_{side}'],held_probability=0.,held_assignment='bernoulli',physics_seed=8740)
    env=camera_env(1,kw,adapter,spec);u=env.unwrapped;obs,_=env.reset(seed=8741 if side=='right' else 8742);check_layout(env)
    h=student.initial(1,device);a_prev=torch.zeros(1,dim,device=device);frame=u.depth_processor.frame(obs);previous=frame.clone();rec={}
    for t in range(STEPS):
        q=u.agent.robot.qpos.clone();state=obs['state']
        action,aux,h_out=student.step(torch.cat([frame,previous],1),state[:,:23],a_prev,h)
        joint=env.adapter.delta_action(q,action.clamp(-1,1))
        for k,v in dict(frame=frame,proprio=state[:,:23],a_prev=a_prev,h_in=h,action=action,aux=aux,h_out=h_out,q=q,joint=joint).items():
            rec.setdefault(k,[]).append(v[0].cpu().numpy())
        previous=frame.clone();a_prev=action.clamp(-1,1);h=h_out
        obs,*_=env.step(a_prev);frame=u.depth_processor.frame(obs)
    env.close()
    return {f'seq_{side}_{k}':np.stack(v) for k,v in rec.items()}


def ik_golden(effective):
    kw={k:v for k,v in effective.items() if k!='nullspace_action'}
    adapter=TCPNullspaceActionAdapter(DEFAULT_URDF,device='cpu',dtype=torch.float64,**kw)
    g=np.random.default_rng(87401);starts=np.deg2rad([START_STATES_SD['sd_right'],START_STATES_SD['sd_left']])
    q=np.concatenate([s+g.uniform(-.4,.4,(128,7)) for s in starts]);a=g.uniform(-1.2,1.2,(256,7))
    a[::8]=0.;a[1::8,6]=0.   # zero commands and pure Cartesian commands
    joint=adapter.delta_action(torch.tensor(q),torch.tensor(a)).numpy()
    return dict(ik_q=q,ik_action=a,ik_joint=joint)


def main(path,name):
    device=torch.device('cuda')
    ck,digest=checkpoint_bytes(path)
    if ck.get('kind')!=KIND or int(ck['model'].get('aux_dim',0))!=10:raise ValueError('Needs a tcp_recurrent_depth student with a release_v1 aux head')
    out=ROOT/'outputs/export'/name
    if out.exists():raise ValueError(f'{out} exists')
    student=load_tcp_student(ck,device);dim,_=action_contract(ck);effective=dict(ck['metadata']['effective_adapter'])
    if not effective.get('nullspace_action') or dim!=7:raise ValueError('Expected the 7-D TCP + nullspace action contract')
    urdf=Path(DEFAULT_URDF).read_bytes();kw=ck['metadata']['env_kwargs']
    export=dict(format=FORMAT,kind=KIND,
        student={k:v.detach().cpu().clone() for k,v in student.state_dict().items()},
        model=plain(dict(ck['model'],act_dim=dim,proprio_dim=23,in_ch=12)),
        action=plain(dict(kind='tcp_nullspace',dim=dim,adapter=effective,urdf='assets/jinx2_arm/jinx2_arm.urdf',urdf_sha256=hashlib.sha256(urdf).hexdigest(),
            chain=dict(root='base_platform_base_link',tip='blade_tip'),frame='base',
            semantics='a[0:3] tip translation (norm-capped) * translation_step m, a[3:6] rotation vector (norm-capped) * rotation_step rad, '
                      'a[6] * nullspace_step rad along the unit signed-cofactor null vector; weighted damped least squares at the measured '
                      'joints, joint-limit avoidance, joint-limit clip, per-joint and tip-speed caps -> normalized joint delta (/joint_delta) '
                      'for pd_joint_delta_pos, then the env tip-speed limiter as in training')),
        control_mode='pd_joint_delta_pos',control_freq_hz=15.0,horizon_steps=HORIZON,
        observation=plain(dict(qvel_obs=kw.get('qvel_obs','diff'),bands=ck['model']['bands'],img_h=ck['model']['img_h'],img_w=ck['model']['img_w'],
            actor_inputs='[current bands (6), previous bands (6)] uint8, proprio 23 (q, finite-difference qvel, tip xyz, tip rot6), '
                         'previous executed TCP action (7, zero at a start), GRU state (256, zero at a start)')),
        aux_spec=plain(dict(ck['aux_spec'],stop_rad=math.radians(96.0),
            stop_note='rest angle of the measured stall, for logging seat_angle_over_stop only; the done rule reads closed, omega, clearance')),
        start_joints_rad=plain({s:np.deg2rad(START_STATES_SD[f'sd_{s}']).tolist() for s in ('right','left')}),
        trained_domain=plain(dict(stalls=kw.get('stalls'),held_probability=kw.get('held_probability'),held_torque_ratio_range=kw.get('held_torque_ratio_range'),
            start_states=kw.get('start_states'),base_xy_noise=kw.get('base_xy_noise'),base_yaw_noise=kw.get('base_yaw_noise'),qpos_noise=kw.get('qpos_noise'))),
        provenance=plain(dict(source_checkpoint=str(Path(path).resolve()),source_sha256=digest,
            actor_source=str(ck.get('aux_training',{}).get('config',{}).get('student','')),simulation_only=True)))
    out.mkdir(parents=True);torch.save(export,out/'checkpoint.pt')
    back=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True);assert back['format']==FORMAT
    golden=dict(checkpoint_sha256=np.str_(hashlib.sha256((out/'checkpoint.pt').read_bytes()).hexdigest()))
    for side in ('right','left'):golden.update(sequence(student,ck,side,device))
    golden.update(ik_golden(effective))
    np.savez_compressed(out/'golden.npz',**golden)
    (out/'metadata.json').write_text(json.dumps({k:v for k,v in back.items() if k!='student'},indent=2))
    print(json.dumps(dict(out=str(out),checkpoint_sha256=str(golden['checkpoint_sha256']),golden_bytes=(out/'golden.npz').stat().st_size)),flush=True)


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit(__doc__)
    main(sys.argv[1],sys.argv[2])
