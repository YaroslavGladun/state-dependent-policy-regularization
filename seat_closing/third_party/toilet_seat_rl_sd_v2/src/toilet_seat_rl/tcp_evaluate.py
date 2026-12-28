"""Independent TCP teacher/student evaluation with fixed benchmark conditions.

The checkpoint supplies its action adapter and observation layout, never the
acceptance distribution. Contact-start and physics overrides are explicitly
development-only. Depth actors receive only depth, robot proprioception and
their own recurrent/action history. State-teacher reports never qualify them.
"""
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import time
import zipfile

import gymnasium as gym
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from toilet_seat_rl.env import ROOT
from toilet_seat_rl.stall_env import HORIZON
from toilet_seat_rl.stall_protocol import STALL_BENCHMARK, STALL_MANIFEST, environment_kwargs
from toilet_seat_rl.tcp_env import TCPActionWrapper
from toilet_seat_rl.tcp_ppo import Agent
from toilet_seat_rl.tcp_control import rotation_vector
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from toilet_seat_rl.tcp_student import (KIND as STUDENT_KIND, RecurrentMemory,
    action_contract, camera_env, check_layout, load_tcp_student)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k,n,z=1.959963984540054):
    if not n:return [0.,1.]
    p=k/n;d=1+z*z/n;centre=(p+z*z/(2*n))/d
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0.,centre-radius),min(1.,centre+radius)]


def prepare_checkpoint(checkpoint):
    """Require explicit TCP semantics; a seven-output joint actor is ambiguous."""
    if checkpoint.get('kind') not in ('tcp_state_teacher',STUDENT_KIND):
        raise ValueError('Expected tcp_state_teacher or tcp_recurrent_depth with an explicit TCP action contract')
    action_contract(checkpoint)
    metadata=dict(checkpoint['metadata'])
    # New students freeze all effective constructor settings. Older state
    # teachers remain reproducible through the archived evaluator sources.
    effective=metadata.get('effective_adapter')
    if effective is not None:
        for key,value in checkpoint['metadata']['adapter'].items():
            if key in effective and effective[key]!=value:
                raise ValueError(f'Effective adapter disagrees with declared {key}')
        metadata['adapter']={**metadata['adapter'],**effective}
        action_contract(dict(checkpoint,metadata=metadata))
    schema=dict(metadata.get('env_kwargs',{}))
    if checkpoint['kind']=='tcp_state_teacher' and 'collision_observations' not in schema:
        if checkpoint['observation_dim'] not in (88,96):
            raise ValueError('Nonstandard state dimension requires explicit observation-schema metadata')
        schema['collision_observations']=checkpoint['observation_dim']==96
    metadata['env_kwargs']=schema
    return dict(checkpoint,metadata=metadata)


def validate_final_request(checkpoint,cfg):
    if cfg.split!='final':return
    if checkpoint['kind']!=STUDENT_KIND:
        raise ValueError('Final cohorts require a depth student; use validation for state-teacher diagnostics')
    if cfg.episodes<5000 or cfg.seed<700000 or cfg.physics_seed<800000:
        raise ValueError('Final cohorts require >=5000 episodes and reserved seed ranges')
    if cfg.noise not in ('v3','v4'):
        raise ValueError('Final depth cohorts require a separate v3 or v4 noise profile')


def evaluation_action(model,obs,env,done,start,memory=None):
    """The student call cannot receive privileged state beyond proprio23."""
    if memory is None:
        action=model.act(obs)
    else:
        action=memory.predict(env.unwrapped.depth_processor.frame(obs),obs['state'][:,:23],start)
        start.zero_()
    action=torch.where(done[:,None],torch.zeros_like(action),action)
    if memory is not None:memory.executed(action)
    return action


def environment_for_evaluation(metadata, *, split, physics_seed, overrides=None,
        contact_library=None, contact_start_probability=0., contact_angle_range=(5.,25.)):
    if split not in ('development','validation','final'):
        raise ValueError('split must be development, validation or final')
    overrides=dict(overrides or {})
    if split!='development' and (overrides or contact_library or contact_start_probability):
        raise ValueError('Contact starts and environment overrides are development-only')
    kw=environment_kwargs(physics_seed,contact_debug=True)
    # Only observation-schema fields can come from the training environment.
    trained=metadata.get('env_kwargs',{})
    for key in ('collision_observations','hook_observations','clock_switch_step','fixture_observations'):
        if key in trained:kw[key]=trained[key]
    kw.update(held_ratio_curriculum=None,curriculum_start_drop_deg=0.,hook_start_probability=0.,
              contact_start_probability=0.,time_cost_per_second=0.,terminate_on_contact=True)
    if split=='development':
        kw.update(overrides)
        kw.update(contact_library=contact_library,contact_start_probability=float(contact_start_probability),
                  contact_angle_range=list(contact_angle_range))
        # A development probe may narrow modes/starts but still records true
        # contact failure, rather than letting a colliding policy continue.
        kw['terminate_on_contact']=True
    return kw


def summarize(rows):
    def group(data):
        n=len(data);k=sum(x['success'] for x in data)
        times=[x['seconds'] for x in data if x['success']]
        capped=[x['seconds'] if x['success'] else HORIZON/15 for x in data]
        return dict(episodes=n,successes=k,success_rate=k/n if n else None,wilson95=wilson(k,n),
            outcomes={name:sum(x['outcome']==name for x in data) for name in ('success','forbidden_contact','guard','timeout')},
            median_success_seconds=float(np.median(times)) if times else None,
            p95_success_seconds=float(np.quantile(times,.95)) if times else None,
            mean_deadline_capped_seconds=float(np.mean(capped)) if capped else None,
            p95_deadline_capped_seconds=float(np.quantile(capped,.95)) if capped else None)
    result=group(rows)
    result['by_mode']={mode:group([r for r in rows if r['seat_held']==(mode=='held')]) for mode in ('free','held')}
    result['by_side']={side:group([r for r in rows if r['start_side']==side]) for side in ('right','left')}
    result['by_mode_and_side']={f'{mode}_{side}':group([r for r in rows if r['seat_held']==(mode=='held') and r['start_side']==side])
                              for mode in ('free','held') for side in ('right','left')}
    result['by_stall']={stall:group([r for r in rows if r['stall']==stall]) for stall in sorted({r['stall'] for r in rows})}
    result['held_brake_bins']=[dict(lo=lo,hi=hi,**group([r for r in rows if r['seat_held'] and lo<=r['held_torque_ratio']<hi]))
        for lo,hi in zip([1.2,1.5,1.8,2.1],[1.5,1.8,2.1,2.500001])]
    result['base_pose_bins']={}
    for field,edges in [('base_distance',[1.13,1.18,1.23,1.28,1.331]),
                        ('base_lateral',[-.101,-.05,0.,.05,.101]),
                        ('base_yaw_offset_deg',[-15.01,-7.5,0.,7.5,15.01])]:
        result['base_pose_bins'][field]=[dict(lo=lo,hi=hi,**group([r for r in rows if lo<=r[field]<hi])) for lo,hi in zip(edges[:-1],edges[1:])]
    for field in ('first_contact_seconds','first_effective_contact_seconds','contact_bouts'):
        values=[r[field] for r in rows if r.get(field) is not None]
        result[field]=dict(observed=len(values),median=float(np.median(values)) if values else None,
                           p95=float(np.quantile(values,.95)) if values else None)
    return result


@torch.no_grad()
def collect_batch(model, checkpoint, cfg, n, offset, seed, physics_seed):
    torch.manual_seed(seed);np.random.seed(seed)
    metadata=checkpoint['metadata']
    kw=environment_for_evaluation(metadata,split=cfg.split,physics_seed=physics_seed,
        overrides=OmegaConf.to_container(cfg.environment_overrides,resolve=True),
        contact_library=cfg.contact_library,contact_start_probability=cfg.contact_start_probability,
        contact_angle_range=cfg.contact_angle_range)
    student=checkpoint['kind']==STUDENT_KIND
    if student:
        if cfg.noise not in ('v3','v4'):
            raise ValueError('Depth benchmark evaluation requires one explicit v3 or v4 profile')
        spec=dict(checkpoint['model'],depth_noise=cfg.noise)
        env=camera_env(n,kw,metadata['adapter'],spec)
    else:
        raw=gym.make('StallSeatTCP-v0',num_envs=n,obs_mode='state',sim_backend='physx_cuda',
            control_mode='pd_joint_delta_pos',render_mode=None,max_episode_steps=HORIZON,**kw)
        env=TCPActionWrapper(raw,**metadata['adapter'])
    u=env.unwrapped
    try:
        obs,info=env.reset(seed=seed)
        if student:
            check_layout(env)
            if obs['state'].shape[-1]<23:raise ValueError('Depth actor requires exactly 23 robot proprioception inputs')
        if (not student and obs.shape[-1]!=checkpoint['observation_dim']) or env.action_space.shape[-1]!=checkpoint['action_dim']:
            raise ValueError('Evaluation observation/action schema does not match checkpoint')
        p=u.agent.robot.root.pose.p.clone();q=u.agent.robot.root.pose.q.clone()
        initial_q=u.agent.robot.qpos.clone();theta0=info['seat_theta'].clone()
        fk=env.adapter.pose(initial_q)
        actual=u.agent.robot.root.pose.inv()*u.agent.tip.pose
        position_error=(fk[:,:3,3]-actual.p).norm(dim=-1)
        rotation_error=rotation_vector(fk[:,:3,:3]@quaternion_to_matrix(actual.q).transpose(-1,-2)).norm(dim=-1)
        reset_fk_audit=dict(max_position_error_m=float(position_error.max()),
            max_rotation_error_rad=float(rotation_error.max()),
            position_error_m=position_error.cpu().tolist(),rotation_error_rad=rotation_error.cpu().tolist())
        side=u._side.clone();held=u._held.clone();ratio=u._held_ratio.clone();torque=u._held_torque.clone()
        ctrl=u._arm_ctrl()
        lag=ctrl.lag_T1.clone();gain=ctrl.gain.clone()
        proposals=int(u.reset_proposals);rejections=int(u.reset_rejections)
        done=torch.zeros(n,dtype=torch.bool,device=u.device)
        start=torch.ones_like(done)
        memory=RecurrentMemory(model,n,u.device) if student else None
        previous_contact=torch.zeros_like(done)
        bouts=torch.zeros(n,dtype=torch.long,device=u.device)
        first_touch=torch.full((n,),-1,dtype=torch.long,device=u.device)
        effective=first_touch.clone();first_closed=first_touch.clone()
        minimum=theta0.clone()
        peak={key:torch.zeros(n,device=u.device) for key in ('blade_seat_force','bad_contact_force','tip_speed')}
        rows=[None]*n
        for step in range(HORIZON):
            action=evaluation_action(model,obs,env,done,start,memory)
            obs,_,term,trunc,info=env.step(action)
            live=~done;touch=info['blade_seat_force']>.5
            bouts+= (live&touch&~previous_contact).long()
            first_touch=torch.where(live&touch&(first_touch<0),step+1,first_touch)
            effective=torch.where(live&touch&(theta0-info['seat_theta']>math.pi/180)&(effective<0),step+1,effective)
            first_closed=torch.where(live&info['closed']&(first_closed<0),step+1,first_closed)
            minimum=torch.where(live,torch.minimum(minimum,info['seat_theta']),minimum)
            for key in peak:peak[key]=torch.where(live,torch.maximum(peak[key],info[key]),peak[key])
            previous_contact=touch
            end=live&(term|trunc|(step==HORIZON-1))
            for i in end.nonzero().flatten().tolist():
                success=bool(info['success'][i]) and not bool(info['fail'][i])
                forbidden,guard=bool(info['forbidden_contact'][i]),bool(info['guard_violation'][i])
                outcome='forbidden_contact' if forbidden else 'guard' if guard else 'success' if success else 'timeout'
                dyn=u.toilet_meta[i]['dynamics']
                def seconds(value):return float(value[i])/15 if value[i]>=0 else None
                rows[i]=dict(id=offset+i,row=i,seed=seed,physics_seed=physics_seed,stall=u.env_toilets[i],
                    start_side='right' if side[i]>0 else 'left',seat_held=bool(held[i]),held_torque_ratio=float(ratio[i]),
                    held_torque_nm=float(torque[i]),initial_q=initial_q[i].cpu().tolist(),initial_theta=float(theta0[i]),
                    initial_root_pose=torch.cat([p[i],q[i]]).cpu().tolist(),
                    base_distance=float(p[i,0]-u._hinge[i,0]),base_lateral=float(p[i,1]),
                    base_yaw_offset_deg=float((2*torch.atan2(q[i,3],q[i,0])-math.pi)*180/math.pi),
                    steps=step+1,seconds=(step+1)/15,success=success,outcome=outcome,
                    theta=float(info['seat_theta'][i]),minimum_theta=float(minimum[i]),omega=float(info['seat_omega'][i]),
                    blade_clearance=float(info['d_seat'][i]),first_contact_seconds=seconds(first_touch),
                    first_effective_contact_seconds=seconds(effective),first_theta_below_2deg_seconds=seconds(first_closed),
                    contact_bouts=int(bouts[i]),peak={key:float(v[i]) for key,v in peak.items()},
                    mass=u.toilet_meta[i]['seat']['mass_kg'],hinge_friction=dyn['joint_friction'],hinge_damping=dyn['damping'],
                    contact_restitution=dyn['contact_restitution'],wet_contact=dyn['wet_contact'],
                    mu_static=float(u._mu[i,0]),mu_dynamic=float(u._mu[i,1]),lag_T1=float(lag[i]),gain=float(gain[i]))
                link,kind=int(info['bad_contact_link'][i]),int(info['bad_contact_kind'][i])
                rows[i]['contact_link']=u._net_links[link] if forbidden and link>=0 else None
                rows[i]['contact_kind']=('static_fixture','seat','robot_self')[kind] if forbidden and kind>=0 else None
            done|=end
            if bool(done.all()):break
        return rows,dict(proposals=proposals,rejections=rejections,env_kwargs=kw,reset_fk_audit=reset_fk_audit)
    finally:
        env.close()
        del env,u
        gc.collect();torch.cuda.empty_cache()


@hydra.main(version_base='1.3',config_path='../../configs',config_name='tcp_evaluate')
def main(cfg:DictConfig):
    if not cfg.checkpoint:raise ValueError('checkpoint=... is required')
    if cfg.episodes<=0 or cfg.batch_size<=0:raise ValueError('Episode and batch counts must be positive')
    torch.set_num_threads(2)
    checkpoint_path=Path(cfg.checkpoint).resolve();raw=checkpoint_path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    ck=prepare_checkpoint(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False))
    student=ck['kind']==STUDENT_KIND
    metadata=ck['metadata']
    validate_final_request(ck,cfg)
    if student and cfg.noise not in ('v3','v4'):
        raise ValueError('Depth benchmark evaluation requires one explicit v3 or v4 profile')
    template=environment_for_evaluation(metadata,split=cfg.split,physics_seed=cfg.physics_seed,
        overrides=OmegaConf.to_container(cfg.environment_overrides,resolve=True),contact_library=cfg.contact_library,
        contact_start_probability=cfg.contact_start_probability,contact_angle_range=cfg.contact_angle_range)
    out=ROOT/'outputs/evaluation'/cfg.name
    if out.exists() and any(out.iterdir()):raise ValueError(f'{out} contains evidence; choose a new name')
    files=list((ROOT/'src').rglob('*.py'))+[STALL_BENCHMARK,STALL_MANIFEST,ROOT/'assets/manifest.json',ROOT/'configs/tcp_evaluate.yaml']
    sources={str(p.relative_to(ROOT)):sha(p) for p in files}
    frozen=dict(checkpoint_sha256=digest,model_kind=ck['kind'],student=student,seed=cfg.seed,physics_seed=cfg.physics_seed,
        episodes=cfg.episodes,batch_size=cfg.batch_size,horizon_steps=HORIZON,env_kwargs=template,
        adapter=metadata['adapter'],source_sha256=sources,
        model_spec=ck['model'] if student else None,noise=cfg.noise if student else None,
        actor_inputs='depth bands, robot proprio23, previous executed TCP command, recurrent hidden' if student else 'privileged state',
        contact_library_sha256=sha(cfg.contact_library) if cfg.contact_library else None)
    out.mkdir(parents=True,exist_ok=True)
    (out/'frozen_candidate.json').write_text(json.dumps(frozen,indent=2))
    (out/'resolved.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
    with zipfile.ZipFile(out/'source.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in files:archive.write(p,p.relative_to(ROOT))
    if student:
        model=load_tcp_student(ck,'cuda')
    else:
        model=Agent(ck['observation_dim'],ck['action_dim'],hidden=ck['args'].get('hidden',256),
                    norm_obs=ck['args'].get('norm_obs',True)).cuda()
        model.load_state_dict(ck['agent']);model.eval()
    # Report the actual inference precision; source checkpoint may have been
    # trained with TF32 but is evaluated deterministically under this setting.
    torch.backends.cuda.matmul.allow_tf32=False
    precision=dict(cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    rows=[];eligibility=[];started=time.perf_counter()
    with (out/'episodes.jsonl').open('w',buffering=1) as stream:
        for offset in range(0,cfg.episodes,cfg.batch_size):
            if cfg.contact_library and sha(cfg.contact_library)!=frozen['contact_library_sha256']:
                raise RuntimeError('Contact library changed during evaluation')
            batch_index=offset//cfg.batch_size
            batch,elig=collect_batch(model,ck,cfg,min(cfg.batch_size,cfg.episodes-offset),offset,
                                     cfg.seed+batch_index,cfg.physics_seed+batch_index)
            for row in batch:stream.write(json.dumps(row)+'\n')
            rows.extend(batch);eligibility.append(elig)
            metrics=summarize(rows)
            report=dict(checkpoint=str(checkpoint_path),sha256=digest,model_kind=ck['kind'],student=student,
                noise=cfg.noise if student else None,
                split=cfg.split,env_id='StallSeatTCP-v0',frozen_candidate=frozen,precision=precision,
                metrics=metrics,eligibility=eligibility,complete=len(rows)==cfg.episodes,
                final_cohort_passed=bool(metrics['success_rate']>=.98) if student and cfg.split=='final' and len(rows)==cfg.episodes else None,
                wall_seconds=time.perf_counter()-started,
                first_effective_contact_definition='First contact >0.5 N with angle at least 1 degree below episode initial angle.',
                force_measurement='Peak simulator contact-query resultant norm over physics substeps; not independently calibrated real force.',
                scope=('Depth-only student final noise cohort; overall qualification requires independent passing v3 and v4 cohorts.'
                       if student and cfg.split=='final' else 'Depth-only student development/validation evaluation; not final qualification.'
                       if student else 'State teacher diagnostic; not depth-only student qualification.'))
            (out/'report.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(dict(episodes=len(rows),success_rate=report['metrics']['success_rate'],
                by_mode=report['metrics']['by_mode'],wall_seconds=round(report['wall_seconds'],1))),flush=True)


if __name__=='__main__':main()
