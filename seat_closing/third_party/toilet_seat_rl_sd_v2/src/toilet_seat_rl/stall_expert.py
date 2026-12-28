"""Privileged expert for StallSeatClose-v0, a source of DAgger labels only (never exported or deployed).

Invariant: the expert reads simulator state (seat angle, hinge, each row's seat collision mesh, link poses, the streaming
controller's gain) and never writes it; it acts only through the (N,7) normalized actions it returns. Per row it runs
the release teacher (a train_ppo.Agent on the 96-dim state) until HeldDetector latches on signals the 96-dim state also
carries (blade force, seat angle and velocity), then PushScript for the rest of the episode. A free seat is never
pushed on purpose: once past balance it falls into the push pose's tool body (tool_body<->seat), so only the detector's
false alarms reach the script on free seats.

PushScript (scripted held-seat closer; seat frame: x hinge -> front, y robot's right, z sitting side):
  approach -> pre -> engage  the blade's flat -y face onto the right arm's outer upper edge (face tilted PHI from the
                             side face; normal-force closing share sin PHI, friction adds), from outside and behind
  push                       target = that contact rotated with the seat to theta - lead, face pressed PRELOAD into the
                             edge; contact x = 0.43 m, sliding to 0.34 m below 35 deg; the free rotation about the face
                             normal aims the shaft at the robot's shoulder while the seat is raised and blends to a
                             near-vertical aim (with an outward lean mid-stroke) as it closes
  retreat -> hold            at theta <= 1.9 deg (or parked below 2 deg) out and up along the contact normal until the
                             blade clearance d_seat > 6.5 cm, then zero actions until success latches
  IK                         damped least squares on the blade_tip pose; the arm's 1-D null space keeps joints off
                             their (soft) limits, j2 < -0.3, j4 > 0.55, the elbow inside |y| < 0.3 m and in front of
                             the shoulder; translation is capped by the tip-speed budget, rotation about the tip by the
                             joint-step budget; |a| <= 0.9 with a 0.6 per-step slew limit (no streaming-guard steps)
A stage stuck PHASE_TIMEOUT steps in pre or engage moves on. Verified against the scratch controllers it was flattened
from (identical actions); 900-step validation cohorts: held 88-91 %, free 95 % (simulator only).
"""
import math

import numpy as np
import pytorch_kinematics as pk
import torch
import trimesh
from mani_skill.utils.geometry.rotation_conversions import matrix_to_quaternion

from toilet_seat_rl.env import base

DEG=math.pi/180
PHASES=('approach','pre','engage','push','retreat','hold')
P={k:i for i,k in enumerate(PHASES)}
QLO=torch.tensor([-6.2832,-2.042,-6.2832,-0.104,-6.2832,-1.69297,-6.2832])
QHI=torch.tensor([6.2832,2.024,6.2832,3.927,6.2832,3.14159,6.2832])
SHOULDER=(.425,0.,.718)        # robot root frame
PHI=22*DEG;PRELOAD=.003;LEAD=4*DEG;CLOSE=1.9*DEG;PHASE_TIMEOUT=60
AIM_HIGH,AIM_LOW,AIM_ELEV=92*math.pi/180,15*math.pi/180,70*math.pi/180   # shaft aim blend (same float expressions as validated)
_vertices={}


def rot_log(R):
    """(N,3,3) rotation -> axis*angle (N,3), via the unit quaternion with w >= 0."""
    q=matrix_to_quaternion(R);q=torch.where(q[:,:1]<0,-q,q)
    v=q[:,1:];n=v.norm(dim=-1,keepdim=True);ang=2*torch.atan2(n,q[:,:1])
    return torch.where(n>1e-9,v/n.clamp(min=1e-9)*ang,2*v)


def pose(R,p):
    T=torch.zeros(R.shape[0],4,4,device=R.device);T[:,:3,:3]=R;T[:,:3,3]=p;T[:,3,3]=1
    return T


def inv(T):
    R=T[:,:3,:3].transpose(1,2);return pose(R,-(R@T[:,:3,3:])[:,:,0])


def seat_vertices(meta):
    key=str(meta['_dir'])
    if key not in _vertices:
        _vertices[key]=np.concatenate([trimesh.load(meta['_dir']/f,force='mesh').vertices for f in meta['files']['seat_collision']])
    return _vertices[key]


def support(V,x,direction,band=.012):
    """Support point, in a seat-frame direction, of the +y arm's vertices within band of seat-frame x."""
    sel=V[(np.abs(V[:,0]-x)<band)&(V[:,1]>.03)]
    return sel[np.argmax(sel@np.asarray(direction))]


class HeldDetector:
    """Latches per row once the seat behaves held. D1: cumulative steps pressed (force > f1) without motion
    (|omega| < om_th) above balance; D3: the same past balance - 1 deg with force > f3; D2: cumulative steps parked
    past balance - park_deg with no blade contact. Tuned on two 204-row teacher-only cohorts: 199/204 held seats
    latched (median step 119), 1/204 free seats."""
    def __init__(self,balance,f1=25.,k1=8,om_th=.01,f3=30.,k3=10,park_deg=2.,park_steps=90):
        self.balance=balance;n=len(balance);dev=balance.device
        self.f1,self.k1,self.om_th,self.f3,self.k3,self.park,self.park_steps=f1,k1,om_th,f3,k3,park_deg*DEG,park_steps
        z=lambda:torch.zeros(n,dtype=torch.long,device=dev)
        self.c1,self.c3,self.c2=z(),z(),z();self.held=torch.zeros(n,dtype=torch.bool,device=dev)
        self.step=torch.full((n,),-1,dtype=torch.long,device=dev);self.kind=z()

    def reset(self,mask):
        self.c1[mask]=0;self.c3[mask]=0;self.c2[mask]=0;self.held[mask]=False;self.step[mask]=-1;self.kind[mask]=0

    def update(self,theta,omega,force,t):
        """Returns the rows that latch at this step."""
        bal,still=self.balance,omega.abs()<self.om_th
        self.c1+=((force>self.f1)&still&(theta>bal)).long()
        self.c2+=((theta<bal-self.park)&(theta>5*DEG)&(omega.abs()<.02)&(force<.5)).long()
        self.c3+=((force>self.f3)&still&(theta<bal-DEG)&(theta>5*DEG)).long()
        d1=(self.c1>=self.k1)&~self.held;d3=(self.c3>=self.k3)&~self.held&~d1;d2=(self.c2>=self.park_steps)&~self.held&~d1&~d3
        new=d1|d2|d3
        if new.any():
            self.step[new]=t;self.kind[d1]=1;self.kind[d2]=2;self.kind[d3]=3;self.held|=new
        return new


class PushScript:
    def __init__(self,env,max_a=.9,max_tip=.0098,slow_tip=.005,w_rot=.4,lam=.03,lim_margin=.35,k_lim=4.,slew=.6,soft_null=None,close_deg=None):
        u=self.u=env.unwrapped;dev=self.dev=u.device;n=self.n=u.num_envs
        urdf=base.ARM_URDF.read_bytes()
        self.chain=pk.build_serial_chain_from_urdf(urdf,'blade_tip','base_platform_base_link').to(dtype=torch.float32,device=str(dev))
        self.l3chain=pk.build_serial_chain_from_urdf(urdf,'link3','base_platform_base_link').to(dtype=torch.float32,device=str(dev))
        self.max_a,self.max_tip,self.slow_tip,self.w_rot,self.lam,self.margin,self.k_lim,self.slew=max_a,max_tip,slow_tip,w_rot,lam,lim_margin,k_lim,slew
        self.soft_null=soft_null   # None: argmin over the null-space candidates (validated); > 0: softmin temperature
        self.close=CLOSE if close_deg is None else close_deg*DEG   # retreat below this angle; 0.5 deg leaves a learner margin below the 2 deg success band
        qlo,qhi=QLO.to(dev),QHI.to(dev)
        self.slo,self.shi=qlo,qhi.clone();self.shi[5]=2.             # wrist pitch: gripper / camera fold onto link5 beyond ~2.1
        self.plo,self.phi=self.slo.clone(),self.shi.clone();self.phi[1]=-.3;self.plo[3]=.55   # null-space preferences only
        self.alphas=torch.linspace(-1,1,41,device=dev)
        self.th_hi=u._theta_rest.clone()
        # contact table over the stroke: x = 0.43 m above 35 deg, sliding to 0.34 m at 0 (13 nodes, theta_rest -> 0)
        rest,nl=float(u._theta_rest.mean()),[0.,math.cos(PHI),math.sin(PHI)]
        xs=[.43 if rest*(1-w)>=35*DEG else .43+(.34-.43)*(35*DEG-rest*(1-w))/(35*DEG) for w in torch.linspace(0,1,13,device=dev).tolist()]
        self.ctab=torch.tensor(np.array([[support(seat_vertices(m),x,nl) for x in xs] for m in u.toilet_meta]),dtype=torch.float32,device=dev)
        self.cb=torch.tensor([0.,-.004,-.03],device=dev)
        self.phase=torch.zeros(n,dtype=torch.long,device=dev);self.t=0
        self.entry=torch.full((n,len(PHASES)),-1,dtype=torch.long,device=dev);self.entry[:,0]=0
        self.touch,self.lost,self.relost=(torch.zeros(n,dtype=torch.long,device=dev) for _ in range(3))
        self.last_err=(torch.zeros(n,device=dev),torch.zeros(n,device=dev))
        self.T_ret=torch.zeros(n,4,4,device=dev);self.ret_dir=torch.zeros(n,3,device=dev)
        self.th_hist=torch.full((n,12),9.,device=dev);self.a_prev=torch.zeros(n,7,device=dev)
        self.shoulder=torch.zeros(n,3,device=dev);self.Rr=torch.zeros(n,3,3,device=dev);self.pr=torch.zeros(n,3,device=dev)
        self._root(torch.ones(n,dtype=torch.bool,device=dev))

    def _root(self,m):
        Tr=self.root_T();Rr=Tr[:,:3,:3]
        self.shoulder[m]=(Tr[:,:3,3]+(Rr@torch.tensor(SHOULDER,device=self.dev)[:,None])[:,:,0])[m]
        self.Rr[m]=Rr[m];self.pr[m]=Tr[m,:3,3]

    def reset(self,m,a_prev):
        """Start the script on rows m (episode start or hand-over); a_prev = the last executed action."""
        self.phase[m]=P['approach'];self.entry[m]=-1;self.entry[m,0]=self.t
        self.touch[m]=0;self.lost[m]=0;self.relost[m]=0
        e_p,e_r=self.last_err[0].clone(),self.last_err[1].clone();e_p[m]=1.;e_r[m]=1.;self.last_err=(e_p,e_r)
        self.T_ret[m]=0;self.ret_dir[m]=0;self.th_hist[m]=9.;self.a_prev[m]=a_prev[m]
        self._root(m)

    def root_T(self):
        r=self.u.agent.robot.root.pose;return pose(base.quaternion_to_matrix(r.q),r.p)

    def tip_T(self):
        t=self.u.agent.tip.pose;return pose(base.quaternion_to_matrix(t.q),t.p)

    def set_phase(self,mask,name,th):
        k=P[name];mask=mask&(self.phase!=k)
        if mask.any():self.phase[mask]=k;self.entry[mask,k]=self.t

    def contact(self,theta,offset):
        """World tip pose at seat angle theta with the face pressed `offset` into the edge, and the face normal."""
        u,n=self.u,self.n
        w=((self.th_hi-theta)/self.th_hi).clamp(0,1)
        k=w*(self.ctab.shape[1]-1);k0=k.floor().long().clamp(max=self.ctab.shape[1]-2);f=(k-k0)[:,None]
        ar=torch.arange(n,device=self.dev)
        C=self.ctab[ar,k0]*(1-f)+self.ctab[ar,k0+1]*f
        phi=torch.full_like(theta,PHI);nl=torch.stack([torch.zeros_like(phi),phi.cos(),phi.sin()],-1)
        Rs=u._seat_R(theta);Cw=(Rs@C[:,:,None])[:,:,0]+u._hinge
        s=self.shoulder-Cw;s=s/s.norm(dim=-1,keepdim=True)
        h=s.clone();h[:,2]=0;h=h/h.norm(dim=-1,keepdim=True)
        v=torch.cat([math.cos(AIM_ELEV)*h[:,:2],torch.full_like(h[:,:1],math.sin(AIM_ELEV))],-1)
        bb=((AIM_HIGH-theta)/(AIM_HIGH-AIM_LOW)).clamp(0,1)[:,None]
        aim=(1-bb)*s+bb*v+.3*torch.sin(math.pi*bb)*Rs[:,:,1];aim=aim/aim.norm(dim=-1,keepdim=True)
        sl=(Rs.transpose(1,2)@aim[:,:,None])[:,:,0]
        d=sl-(sl*nl).sum(-1,keepdim=True)*nl;d=d/d.norm(dim=-1,keepdim=True)
        z=-d;y=nl;x=torch.linalg.cross(y,z)
        R=Rs@torch.stack([x,y,z],-1);nw=(Rs@nl[:,:,None])[:,:,0]
        return pose(R,Cw-offset*nw-(R@self.cb.expand(n,3)[:,:,None])[:,:,0]),nw

    def barrier(self,q):
        return ((self.margin-(q-self.plo)).clamp(min=0)**2+(self.margin-(self.phi-q)).clamp(min=0)**2).sum(-1)

    def elbow_cost(self,qc):
        n,A,_=qc.shape
        p=self.l3chain.forward_kinematics(qc.reshape(-1,7)[:,:3]).get_matrix()[:,:3,3].reshape(n,A,3)
        w=torch.einsum('nij,naj->nai',self.Rr,p)+self.pr[:,None]
        return 200.*(w[...,1].abs()-.30).clamp(min=0)**2+300.*(.46-p[...,0]).clamp(min=0)**2

    def solve(self,J,e,W,free):
        Jw=J*W[:,:,None]*free[:,None,:].float()
        A=Jw@Jw.transpose(1,2)+self.lam**2*torch.eye(6,device=J.device)
        return (Jw.transpose(1,2)@torch.linalg.solve(A,(e*W)[:,:,None]))[:,:,0]

    def ik_action(self,Tw,mt,speed_rows):
        q=self.u.agent.robot.qpos[:,:7];Tb=inv(self.root_T())@Tw;n=len(q)
        T=self.chain.forward_kinematics(q).get_matrix();J=self.chain.jacobian(q)
        ep=Tb[:,:3,3]-T[:,:3,3];er=rot_log(Tb[:,:3,:3]@T[:,:3,:3].transpose(1,2))
        W=torch.ones(n,6,device=q.device);W[:,3:]=self.w_rot;z3=torch.zeros_like(ep)
        free=torch.ones(n,7,dtype=torch.bool,device=q.device)
        for _ in range(2):
            dt=self.solve(J,torch.cat([ep,z3],-1),W,free);dr=self.solve(J,torch.cat([z3,er],-1),W,free)
            atlim=((q>self.shi-.03)&((dt+dr)>0))|((q<self.slo+.03)&((dt+dr)<0))
            nf=free&~atlim
            if (nf==free).all():break
            free=nf
        nvec=torch.linalg.svd(J,full_matrices=True).Vh[:,-1]
        span=(dt+dr).abs().amax(-1).clamp(min=.02)
        cand=(dt+dr)[:,None]+(self.alphas[None,:,None]*span[:,None,None])*nvec[:,None]
        move=.05*self.alphas.abs()[None].expand(n,-1)
        if speed_rows.any():move=torch.where(speed_rows[:,None],cand.abs().amax(-1)/span[:,None],move)
        cost=move+self.k_lim*self.barrier(q[:,None]+cand)+self.elbow_cost(q[:,None]+cand)
        if self.soft_null:alpha=(torch.softmax(-(cost-cost.amin(-1,keepdim=True))/self.soft_null,-1)*self.alphas).sum(-1)
        else:alpha=self.alphas[cost.argmin(-1)]
        dr=dr+(alpha*span)[:,None]*nvec
        gain=self.u._arm_ctrl().gain;Jv=J[:,:3]
        st=(mt/(Jv@dt[:,:,None])[:,:,0].norm(dim=-1).clamp(min=1e-9)).clamp(max=1.)
        A=self.max_a*.05*gain
        st=torch.minimum(st,A/dt.abs().amax(-1).clamp(min=1e-9));lin=st[:,None]*dt
        room=torch.where(dr>0,(A[:,None]-lin)/dr.clamp(min=1e-9),(A[:,None]+lin)/(-dr).clamp(min=1e-9))
        room=torch.where(dr.abs()>1e-7,room,torch.full_like(room,1e9))
        dq=lin+room.amin(-1).clamp(0,1)[:,None]*dr
        dq=torch.minimum(torch.maximum(q+dq,self.slo+.005),self.shi-.005)-q
        a=dq/(.05*gain[:,None])
        s=torch.maximum(a.abs().amax(-1)/self.max_a,(Jv@dq[:,:,None])[:,:,0].norm(dim=-1)/mt).clamp(min=1.)
        return a/s[:,None],ep,er

    @torch.no_grad()
    def __call__(self,info):
        u,n,dev=self.u,self.n,self.dev
        th=u.seat_art.qpos[:,0];F=info['blade_seat_force'];is_=lambda k:self.phase==P[k]
        age=lambda:self.t-self.entry.gather(1,self.phase[:,None])[:,0]
        self.set_phase(is_('pre')&(age()>=PHASE_TIMEOUT),'engage',th)
        self.set_phase(is_('engage')&(age()>=PHASE_TIMEOUT),'push',th)
        e_p,e_r=self.last_err
        self.set_phase(is_('approach')&(e_p<.04)&(e_r<.25)&(self.t>0),'pre',th)
        self.set_phase(is_('pre')&(e_p<.015)&(e_r<.12),'engage',th)
        r=is_('retreat')
        if r.any():
            T=self.tip_T();tgt=T.clone();tgt[:,:3,3]=T[:,:3,3]+.02*self.ret_dir;tgt[:,:3,:3]=self.T_ret[:,:3,:3];self.T_ret[r]=tgt[r]
        speed_rows=is_('approach')|is_('pre')
        self.set_phase(is_('retreat')&(info['d_seat']>.065)&(F<.5),'hold',th)
        lead=LEAD*(1-e_r/.2).clamp(.25,1.)
        self.th_hist=torch.roll(self.th_hist,1,1);self.th_hist[:,0]=th
        parked=(th<2*DEG)&((self.th_hist.amax(1)-self.th_hist.amin(1))<.05*DEG)&is_('push')
        if parked.any():
            T=self.tip_T();T[:,2,3]+=.10;self.T_ret[parked]=T[parked];self.set_phase(parked,'retreat',th)
        ph=self.phase.clone();Tcur=self.tip_T();Tw=Tcur.clone()
        mt=torch.full((n,),self.max_tip,device=dev);pre=torch.full((n,1),PRELOAD,device=dev)
        T_g,nw=self.contact(th,pre);Rs=u._seat_R(th)
        m=ph==P['approach']
        if m.any():
            T=T_g.clone();T[:,:3,3]+=.02*nw+.02*Rs[:,:,1]-.04*Rs[:,:,2];Tw[m]=T[m]
        m=ph==P['pre']
        if m.any():
            T=T_g.clone();T[:,:3,3]+=.02*nw;Tw[m]=T[m]
        m=ph==P['engage']
        if m.any():Tw[m]=T_g[m];mt[m]=self.slow_tip
        m=ph==P['push']
        if m.any():
            T,_=self.contact((th-lead).clamp(min=-3*DEG),pre);Tw[m]=T[m]
        m=ph==P['retreat']
        if m.any():Tw[m]=self.T_ret[m]
        a,ep,er=self.ik_action(Tw,mt,speed_rows)
        a=torch.where((ph==P['hold'])[:,None],torch.zeros_like(a),a)
        e_p,e_r=ep.norm(dim=-1),er.norm(dim=-1);self.last_err=(e_p,e_r)
        self.touch=torch.where(F>2.,self.touch+1,torch.zeros_like(self.touch))
        self.lost=torch.where(F<.5,self.lost+1,torch.zeros_like(self.lost))
        was=lambda k:ph==P[k]
        self.set_phase(was('approach')&(e_p<.025)&(e_r<.15),'pre',th)
        self.set_phase(was('pre')&(e_p<.01)&(e_r<.08),'engage',th)
        self.set_phase(was('engage')&((self.touch>=2)|(e_p<.002)),'push',th)
        back=was('push')&(self.lost>=10)&(th>self.close);self.relost+=back.long();self.set_phase(back,'engage',th)
        go=was('push')&(th<=self.close)
        if go.any():
            T=Tcur.clone();T[:,2,3]+=.10;self.T_ret[go]=T[go]
        self.set_phase(go,'retreat',th)
        self.set_phase(was('retreat')&(e_p<.01),'hold',th)
        self.t+=1
        a=torch.maximum(torch.minimum(a,self.a_prev+self.slew),self.a_prev-self.slew);self.a_prev=a.clone()
        newr=is_('retreat')&(self.ret_dir.abs().sum(-1)==0)
        if newr.any():
            dirw=(u._seat_R(th)@torch.tensor([0.,.6,.8],device=dev)[:,None])[:,:,0];self.ret_dir[newr]=dirw[newr]
            T=self.tip_T();T[:,:3,3]+=.07*dirw;self.T_ret[newr]=T[newr]
        return a


class StallExpert:
    """Release teacher -> PushScript, per row; switch='latch' hands over when HeldDetector latches (force evidence),
    switch='clock' at elapsed step switch_step whatever the seat (a function of state and time only, so a policy with
    memory can learn the switch by counting) with two guards: retreat once the seat is closed, hold still while it falls
    faster than fall_omega. Clock on validation cohorts 498301 / 498401: held 91 / 95 of 102, free 97 / 98 of 102.
    Call reset(mask) after every (partial) env reset and executed(a) with the action actually applied (the script's
    slew limit follows the executed one)."""
    def __init__(self,env,teacher,script_only=False,script=None,switch='latch',switch_step=300,fall_omega=.5,**detector):
        if switch not in ('latch','clock'):raise ValueError('switch is latch or clock')
        self.u=env.unwrapped;self.teacher=teacher;self.script=PushScript(env,**(script or {}));self.script_only=script_only
        self.detector=HeldDetector(self.u._theta_balance.clone(),**detector)
        self.a_last=torch.zeros(self.u.num_envs,7,device=self.u.device)
        self.switch,self.switch_step,self.fall_omega=switch,int(switch_step),float(fall_omega)
        self.tdim=teacher.norm.mean.numel()    # the teacher reads its own first dims (an appended clock bit is not its input)
        self.started=torch.zeros(self.u.num_envs,dtype=torch.bool,device=self.u.device)
        if script_only:self.detector.held[:]=True    # diagnostic: the push script from the start pose, no teacher

    @property
    def mode(self):
        if self.switch=='clock':return self.u.elapsed_steps>=self.switch_step
        return self.detector.held

    def reset(self,mask):
        self.detector.reset(mask);self.a_last[mask]=0;self.script.reset(mask,self.a_last);self.started[mask]=False
        if self.script_only:self.detector.held[mask]=True

    def retreat(self,info):
        """Out and up along the seat's outward-up normal, 2 cm ahead of the tip; zero once clear of the seat."""
        s,u=self.script,self.u;T=s.tip_T()
        d=(u._seat_R(u.seat_art.qpos[:,0])@torch.tensor([0.,.6,.8],device=s.dev)[:,None])[:,:,0];T[:,:3,3]+=.02*d
        a,_,_=s.ik_action(T,torch.full((s.n,),s.max_tip,device=s.dev),torch.zeros(s.n,dtype=torch.bool,device=s.dev))
        return torch.where(((info['d_seat']>.065)&(info['blade_seat_force']<.5))[:,None],torch.zeros_like(a),a)

    @torch.no_grad()
    def __call__(self,obs,info):
        u=self.u
        if self.switch=='clock':
            b=self.mode;new=b&~self.started
            if new.any():self.script.reset(new,self.a_last);self.started|=new
            th=u.seat_art.qpos[:,0];a=self.script(info);a_t=self.teacher.act(obs[:,:self.tdim]).clamp(-1,1)
            closed=th<=self.script.close;fall=(info['seat_omega'].abs()>self.fall_omega)&~closed
            a=torch.where(fall[:,None],torch.zeros_like(a),a)
            a=torch.where(closed[:,None],self.retreat(info),a)
            a=torch.where(b[:,None],a,a_t)
        else:
            new=self.detector.update(u.seat_art.qpos[:,0],info['seat_omega'],info['blade_seat_force'],self.script.t)
            if new.any():self.script.reset(new,self.a_last)
            a=torch.where(self.mode[:,None],self.script(info),self.teacher.act(obs[:,:self.tdim]).clamp(-1,1))
        self.executed(a)
        return a

    def executed(self,a):
        a=a.clamp(-1,1);self.script.a_prev=a.clone();self.a_last=a.clone()
