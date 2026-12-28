"""Experimental free/held push expert with an observable fall-triggered retreat.

This module is deliberately separate from current expert/training defaults.
Only theta, omega and blade-force history determine whether the seat outruns
the push. The geometric IK remains a privileged simulation labeler, but neither
the detector nor this class reads hinge-mode flags or brake/torque parameters.
"""
import math

import torch

from toilet_seat_rl.tcp_expert import SymmetricPushScript
from toilet_seat_rl.stall_expert import DEG, P


def scheduled_blade_contact_z(theta,*,high_angle_deg=70.,low_angle_deg=60.,high_z=-.01,low_z=-.03):
    """Smoothly move the contact point along the actual flat blade face.

The URDF's flat collision box spans z[-.0969,-.0029] in blade_tip. The
schedule changes the robot target, never collision geometry or seat state.
"""
    if high_angle_deg<=low_angle_deg or not all(-.0969<=z<=-.0029 for z in (high_z,low_z)):
        raise ValueError('Ordered transition angles and contact points within the flat blade required')
    blend=((theta/DEG-low_angle_deg)/(high_angle_deg-low_angle_deg)).clamp(0,1)
    blend=blend.square()*(3-2*blend)
    return low_z+(high_z-low_z)*blend


class ObservableFallDetector:
    """Detect runaway closing and recover if a released raised seat stalls.

The measured successful held-push data have closing-speed p99 .130 rad/s and
maximum .194 rad/s. The initial .20/.35 thresholds are experimental choices,
not a calibrated physical classifier. Two consistent samples confirm a slower
trigger; a .35 rad/s fall is handled immediately to reduce withdrawal delay.
"""
    def __init__(self,balance,control_freq=15.,minimum_speed=.20,fast_speed=.35,
                 relative_speed=1.6,acceleration=.3,confirm_steps=2,
                 recovery_wait=15,recovery_still_steps=8,unloaded_speed=None,
                 unloaded_force=1.,unloaded_confirm_steps=2):
        if minimum_speed<=0 or fast_speed<minimum_speed or confirm_steps<1:
            raise ValueError('Positive ordered speed thresholds and confirmation count required')
        self.balance=balance.clone();self.control_freq=float(control_freq)
        self.minimum_speed,self.fast_speed=float(minimum_speed),float(fast_speed)
        self.relative_speed,self.acceleration=float(relative_speed),float(acceleration)
        self.confirm_steps,self.recovery_wait,self.recovery_still_steps=map(int,(confirm_steps,recovery_wait,recovery_still_steps))
        if unloaded_speed is not None and (unloaded_speed<=0 or unloaded_force<=0 or unloaded_confirm_steps<1):
            raise ValueError('Positive unloaded-motion thresholds required')
        self.unloaded_speed=unloaded_speed;self.unloaded_force=float(unloaded_force)
        self.unloaded_confirm_steps=int(unloaded_confirm_steps)
        self.active=torch.zeros_like(balance,dtype=torch.bool)
        self.initialized=self.active.clone()
        self.previous_omega=torch.zeros_like(balance);self.force_average=torch.zeros_like(balance)
        self.push_speed=torch.full_like(balance,.06)
        self.hits=torch.zeros_like(balance,dtype=torch.long);self.age=self.hits.clone();self.still=self.hits.clone()
        self.unloaded_hits=self.hits.clone()
        self.trigger_count=self.hits.clone();self.recovery_count=self.hits.clone()
        self.first_trigger=torch.full_like(self.hits,-1)
        self.trigger_theta=torch.full_like(balance,float('nan'));self.trigger_omega=self.trigger_theta.clone()

    def reset(self,mask):
        for name in ('active','initialized','previous_omega','force_average','hits','unloaded_hits','age','still','trigger_count','recovery_count'):
            getattr(self,name)[mask]=0
        self.push_speed[mask]=.06;self.first_trigger[mask]=-1
        self.trigger_theta[mask]=float('nan');self.trigger_omega[mask]=float('nan')

    def update(self,theta,omega,blade_force,pushing,step):
        closing=(-omega).clamp_min(0.)
        # Estimate controlled speed above balance, before gravity assists.
        calibrate=pushing&~self.active&(theta>self.balance+DEG)&(closing<.3)
        self.push_speed=torch.where(calibrate,.9*self.push_speed+.1*closing,self.push_speed)
        speed_threshold=torch.maximum(torch.full_like(theta,self.minimum_speed),self.relative_speed*self.push_speed)
        acceleration=(self.previous_omega-omega)*self.control_freq
        separating=blade_force<torch.maximum(torch.full_like(theta,2.),.55*self.force_average)
        below=theta<self.balance-.2*DEG
        candidate=pushing&below&(closing>speed_threshold)&(separating|((acceleration>self.acceleration)&self.initialized))
        self.hits=torch.where(candidate,self.hits+1,torch.zeros_like(self.hits))
        unloaded=torch.zeros_like(self.active)
        if self.unloaded_speed is not None:
            unloaded=pushing&below&(closing>self.unloaded_speed)&(blade_force<self.unloaded_force)
        self.unloaded_hits=torch.where(unloaded,self.unloaded_hits+1,torch.zeros_like(self.unloaded_hits))
        new=~self.active&pushing&below&((closing>self.fast_speed)|(self.hits>=self.confirm_steps)|
                                      (self.unloaded_hits>=self.unloaded_confirm_steps))
        self.active|=new;self.trigger_count+=new.long()
        first=new&(self.first_trigger<0)
        self.first_trigger[first]=int(step);self.trigger_theta[first]=theta[first];self.trigger_omega[first]=omega[first]
        self.age=torch.where(self.active,self.age+1,torch.zeros_like(self.age))
        stationary=self.active&(self.age>=self.recovery_wait)&(theta>5*DEG)&(omega.abs()<.02)&(blade_force<.5)
        self.still=torch.where(stationary,self.still+1,torch.zeros_like(self.still))
        recover=self.active&(self.still>=self.recovery_still_steps)
        self.recovery_count+=recover.long();self.active&=~recover
        self.age[recover]=0;self.still[recover]=0;self.hits[recover]=0;self.unloaded_hits[recover]=0
        self.previous_omega=omega.clone();self.force_average=.8*self.force_average+.2*blade_force
        self.initialized[:]=True
        return new,recover


class AdaptivePushMixin:
    """Symmetric push until observable free fall; then withdraw outward/up.

Retreat orientation/direction are latched at detection, so a falling rim cannot
drag the target around its sweep. A raised stall restarts geometric approach.
This is an experimental labeler, never a deployment actor or qualified expert.
"""
    def __init__(self,env,*,fall=None,retreat_outward=.8,retreat_upward=.6,contact_z_schedule=None,
                 retreat_directional=None,**script):
        self.contact_z_schedule=dict(contact_z_schedule) if contact_z_schedule is not None else None
        if self.contact_z_schedule is not None:
            scheduled_blade_contact_z(torch.zeros(0),**self.contact_z_schedule)
        super().__init__(env,**script)
        if min(retreat_outward,retreat_upward)<0 or retreat_outward+retreat_upward==0:
            raise ValueError('Retreat direction must be nonzero and outward/upward')
        self.fall=ObservableFallDetector(self.u._theta_balance,self.u.control_freq,**(fall or {}))
        self.retreat_outward,self.retreat_upward=float(retreat_outward),float(retreat_upward)
        self.escape_direction=torch.zeros(self.n,3,device=self.dev)
        self.escape_rotation=torch.eye(3,device=self.dev).expand(self.n,3,3).clone()
        # Explicit experimental option: no change to the existing/default path.
        self.retreat_directional=None if retreat_directional is None else dict(retreat_directional)
        if self.retreat_directional is not None:
            allowed={'steps','lookahead_steps','rotation_weight','iterations','preference_weight','rho'}
            if set(self.retreat_directional)-allowed:
                raise ValueError('Unknown directional retreat settings')
            if self.retreat_directional.get('steps',3)<1 or self.retreat_directional.get('lookahead_steps',0.)<0:
                raise ValueError('Positive retreat duration and nonnegative lookahead required')
        self.retreat_previous_tip=torch.zeros(self.n,3,device=self.dev)
        self.retreat_tip_initialized=torch.zeros(self.n,dtype=torch.bool,device=self.dev)
        self.retreat_directional_calls=torch.zeros(self.n,dtype=torch.long,device=self.dev)
        self.retreat_directional_fallbacks=torch.zeros_like(self.retreat_directional_calls)

    def contact(self,theta,offset):
        # theta is the geometric target angle; during push it already includes
        # the base expert's planned 1–4 degree lead below the observed angle.
        target,normal=super().contact(theta,offset)
        if self.contact_z_schedule is not None:
            desired=scheduled_blade_contact_z(theta,**self.contact_z_schedule)
            # Base contact(): p = contact_world - R*cb. Adjust the TCP while
            # leaving the world-space blade/seat contact point unchanged.
            target=target.clone()
            target[:,:3,3]+=target[:,:3,2]*(self.cb[2]-desired)[:,None]
        return target,normal

    def reset(self,mask,a_prev):
        super().reset(mask,a_prev)
        if hasattr(self,'fall'):
            self.fall.reset(mask);self.escape_direction[mask]=0
            self.retreat_tip_initialized[mask]=False
            self.retreat_directional_calls[mask]=0;self.retreat_directional_fallbacks[mask]=0

    @torch.no_grad()
    def __call__(self,info):
        previous=self.a_prev.clone()
        current_tip=self.tip_T() if self.retreat_directional is not None else None
        theta,omega,force=info['seat_theta'],info['seat_omega'],info['blade_seat_force']
        pushing=(self.phase==P['push'])|(self.phase==P['engage'])
        new,recover=self.fall.update(theta,omega,force,pushing,self.t)
        if recover.any():
            # Keep diagnostic counters while resetting only the geometric plan.
            super().reset(recover,previous)
        if new.any():
            T=self.tip_T();outward=self.side[:,None]*self.u._seat_R(theta)[:,:,1]
            upward=torch.zeros_like(outward);upward[:,2]=1.
            direction=self.retreat_outward*outward+self.retreat_upward*upward
            direction=direction/direction.norm(dim=-1,keepdim=True).clamp_min(1e-9)
            self.escape_direction[new]=direction[new];self.escape_rotation[new]=T[new,:3,:3]
            self.phase[new]=P['hold']
        action=super().__call__(info)
        escape=self.fall.active
        if escape.any():
            target=self.tip_T();target[:,:3,3]+=.025*self.escape_direction
            target[:,:3,:3]=self.escape_rotation
            retreat,_,_=self.ik_action(target,torch.full((self.n,),self.max_tip,device=self.dev),
                                      torch.zeros(self.n,dtype=torch.bool,device=self.dev))
            clear=(info['d_seat']>.065)&(force<.5)
            retreat=torch.where(clear[:,None],torch.zeros_like(retreat),retreat)
            action=torch.where(escape[:,None],retreat,action)
        action=torch.maximum(torch.minimum(action,previous+self.slew),previous-self.slew).clamp(-1,1)
        if self.retreat_directional is not None:
            use=escape&(self.fall.age<=self.retreat_directional.get('steps',3))
            use&=~((info['d_seat']>.065)&(force<.5))
            if use.any():
                from toilet_seat_rl.tcp_retreat import bounded_directional_action
                from toilet_seat_rl.stall_expert import rot_log
                q=self.u.agent.robot.qpos[:,:7];gain=self.u._arm_ctrl().gain
                root_rotation=self.root_T()[:,:3,:3]
                cap=self.u.tip_speed_cap/self.u.control_freq if self.u.tip_speed_cap is not None else self.max_tip
                step=torch.minimum(torch.full_like(gain,self.max_tip)/gain,torch.full_like(gain,.98*cap))
                drift=current_tip[:,:3,3]-self.retreat_previous_tip
                drift=torch.where(self.retreat_tip_initialized[:,None],drift,torch.zeros_like(drift))
                desired=step[:,None]*self.escape_direction-self.retreat_directional.get('lookahead_steps',0.)*drift
                translation=(root_rotation.transpose(1,2)@desired[:,:,None])[:,:,0]
                world_rotation=rot_log(self.escape_rotation@current_tip[:,:3,:3].transpose(1,2))
                rotation=(root_rotation.transpose(1,2)@world_rotation[:,:,None])[:,:,0]/gain[:,None]
                settings={k:v for k,v in self.retreat_directional.items() if k not in ('steps','lookahead_steps')}
                result,diagnostics=bounded_directional_action(self.chain.jacobian(q)[use],translation[use],rotation[use],
                    previous[use],action[use],lower_action=((self.slo+.005-q)/(.05*gain[:,None]))[use],
                    upper_action=((self.shi-.005-q)/(.05*gain[:,None]))[use],
                    max_action=self.max_a,slew=self.slew,nominal_tip_step=cap,**settings)
                action[use]=result
                self.retreat_directional_calls[use]+=1
                self.retreat_directional_fallbacks[use]+=(~diagnostics['accepted']).long()
            self.retreat_previous_tip=current_tip[:,:3,3].clone();self.retreat_tip_initialized[:]=True
        self.a_prev=action.clone()
        return action


class AdaptivePushScript(AdaptivePushMixin,SymmetricPushScript):
    """Default isolated adaptive expert, retaining the original geometric path."""


def adaptive_script_class(base_script_class):
    """Compose the adaptive mode logic with an explicitly selected path variant.

The factory changes no global/default class. Candidate-specific constructor
keywords pass through the mixin to the selected base class unchanged.
"""
    if not issubclass(base_script_class,SymmetricPushScript):
        raise TypeError('Adaptive path variants must derive from SymmetricPushScript')
    return type('Adaptive'+base_script_class.__name__,(AdaptivePushMixin,base_script_class),{})
