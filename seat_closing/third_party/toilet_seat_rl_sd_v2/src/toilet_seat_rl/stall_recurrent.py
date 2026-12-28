"""Recurrent policies for StallSeatClose-v0. Whether to keep releasing or switch to the push depends on how the seat
answered earlier pressing (a held seat does not move under the blade), which no single observation shows; a GRU carries
that evidence across steps.

Invariant: at step t a policy reads o_t and the action executed at t-1, a_{t-1}, and its hidden state h_{t-1}; a_{t-1}
and h_{t-1} are zero on an episode's first step. step() and unroll() compute the same function; unroll() zeroes h and
a_{t-1} wherever `start` marks an episode's first step inside a sequence. The head reads [h_t, x_t], so besides the memory
the policy keeps an immediate path from the current observation.
"""
import copy

import torch
import torch.nn as nn


class RecurrentStatePolicy(nn.Module):
    """State variant: the release teacher's frozen RunningNorm -> Linear+Tanh -> GRUCell -> head([h, x])."""
    def __init__(self,norm,obs_dim,act_dim=7,hidden=256):
        super().__init__()
        self.norm=copy.deepcopy(norm)
        for p in self.norm.parameters():p.requires_grad_(False)
        self.enc=nn.Sequential(nn.Linear(obs_dim+act_dim,hidden),nn.Tanh())
        self.gru=nn.GRUCell(hidden,hidden)
        self.head=nn.Sequential(nn.Linear(2*hidden,hidden),nn.Tanh(),nn.Linear(hidden,act_dim))
        self.obs_dim,self.act_dim,self.hidden=obs_dim,act_dim,hidden

    def initial(self,n,device):
        return torch.zeros(n,self.hidden,device=device)

    def step(self,obs,a_prev,h):
        x=self.enc(torch.cat([self.norm(obs),a_prev],-1));h=self.gru(x,h)
        return self.head(torch.cat([h,x],-1)),h

    def unroll(self,obs,a_prev,h0,start):
        """obs (T,B,D), a_prev (T,B,A) executed, h0 (B,H) before step 0, start (T,B) bool -> actions (T,B,A)."""
        h=h0;out=[]
        for t in range(obs.shape[0]):
            keep=(~start[t]).float()[:,None]
            a,h=self.step(obs[t],a_prev[t]*keep,h*keep);out.append(a)
        return torch.stack(out)


class Runner:
    """Stateful wrapper for evaluation: policy(obs, info) -> clipped action, carrying h and the executed action."""
    def __init__(self,policy,n,device):
        self.policy=policy;self.h=policy.initial(n,device);self.a=torch.zeros(n,policy.act_dim,device=device)

    @torch.no_grad()
    def __call__(self,obs,info):
        a,self.h=self.policy.step(obs,self.a,self.h);self.a=a.clamp(-1,1)
        return self.a


class RecurrentDepthStudent(nn.Module):
    """Depth variant: distill_vision.Student's encoders (cnn, img_fc, prop_fc, proprio scaling) and aux head, a GRUCell
    over [features, a_{t-1}], and an action head over [features, h] built from the Student's head with zero columns for h,
    so a fresh RecurrentDepthStudent acts exactly like the Student it wraps until training uses the memory. Inputs are the
    deployment contract's: uint8 (N,12,H,W) depth bands [current, previous] and the 23 proprio values."""
    def __init__(self,base,act_dim=7,hidden=256):
        super().__init__()
        F=base.head[0].in_features
        self.cnn,self.img_fc,self.prop_fc,self.aux,self.aux_proprio=base.cnn,base.img_fc,base.prop_fc,base.aux,base.aux_proprio
        self.register_buffer('p_mean',base.p_mean.clone());self.register_buffer('p_std',base.p_std.clone())
        self.gru=nn.GRUCell(F+act_dim,hidden)
        self.head=nn.Sequential(nn.Linear(F+hidden,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,act_dim))
        with torch.no_grad():
            self.head[0].weight.zero_();self.head[0].weight[:,:F]=base.head[0].weight;self.head[0].bias.copy_(base.head[0].bias)
            for i in (2,4):self.head[i].load_state_dict(base.head[i].state_dict())
        self.act_dim,self.hidden,self.feature_dim=act_dim,hidden,F

    def initial(self,n,device):
        return torch.zeros(n,self.hidden,device=device)

    def features(self,img_u8,proprio):
        f=self.img_fc(self.cnn(img_u8.float()/255.-.5))
        x=torch.cat([f,self.prop_fc((proprio-self.p_mean)/self.p_std)],-1)
        return x,(self.aux(x if self.aux_proprio else f) if self.aux is not None else None)

    def step(self,img_u8,proprio,a_prev,h):
        x,aux=self.features(img_u8,proprio);h=self.gru(torch.cat([x,a_prev],-1),h)
        return self.head(torch.cat([x,h],-1)),aux,h

    def unroll(self,img_u8,proprio,a_prev,h0,start):
        """img (T,B,12,H,W), proprio (T,B,23), a_prev (T,B,A), h0 (B,H), start (T,B) -> actions (T,B,A), aux (T,B,K)."""
        T,B=img_u8.shape[:2]
        x,aux=self.features(img_u8.flatten(0,1),proprio.flatten(0,1));x=x.view(T,B,-1)
        h=h0;hs=[]
        for t in range(T):
            keep=(~start[t]).float()[:,None]
            h=self.gru(torch.cat([x[t],a_prev[t]*keep],-1),h*keep);hs.append(h)
        a=self.head(torch.cat([x,torch.stack(hs)],-1))
        return a,(aux.view(T,B,-1) if aux is not None else None)


class DepthRunner:
    """Stateful evaluation wrapper for a RecurrentDepthStudent on an env with a DepthProcessor: frames [current,
    previous] (previous = current on the first call), hidden state and executed action carried across calls."""
    def __init__(self,student,env):
        u=env.unwrapped;self.student,self.processor=student,u.depth_processor
        self.h=student.initial(u.num_envs,u.device);self.a=torch.zeros(u.num_envs,student.act_dim,device=u.device);self.prev=None

    @torch.no_grad()
    def __call__(self,obs,info):
        img=self.processor.frame(obs)
        if self.prev is None:self.prev=img
        a,_,self.h=self.student.step(torch.cat([img,self.prev],1),obs['state'][:,:23],self.a,self.h)
        self.prev=img;self.a=a.clamp(-1,1)
        return self.a


def load_recurrent_depth(ck,device):
    """Rebuild a RecurrentDepthStudent from its checkpoint alone (kind 'recurrent_depth')."""
    from distill_vision import Student
    assert ck.get('kind')=='recurrent_depth'
    a=ck['args'];A=a.get('act_dim',7)
    base=Student(23,A,in_ch=12,hw=(a['img_h'],a['img_w']),aux_dim=ck.get('aux_dim',0),aux_proprio=a['aux_proprio'])
    model=RecurrentDepthStudent(base,A,a['hidden']).to(device)
    model.load_state_dict(ck['student_recurrent']);model.eval()
    return model
