"""Batched serial-chain FK and geometric Jacobian that reproduce pytorch_kinematics for the xArm TCP chain, faster.

Invariant: FastSerialChain(chain).forward_kinematics(q).get_matrix() and .jacobian(q) equal the wrapped pytorch_kinematics
SerialChain's results (root frame; Jacobian rows = linear then angular velocity) up to float rounding. Only the
per-frame Python/Transform3d loop is replaced by constant offset products and one batched rotation build; no control,
limit or guard logic changes. install(env) swaps the TCP adapter's chain and the env's tip chain (tip-speed limiter and
streaming-guard FK) in a training/development process; protocol-hashed sources are untouched.
"""
import torch


class _Matrix:
    __slots__=('matrix',)
    def __init__(self,matrix):self.matrix=matrix
    def get_matrix(self):return self.matrix


class FastSerialChain:
    def __init__(self,chain):
        self.chain=chain;self.device,self.dtype=chain.device,chain.dtype
        eye=torch.eye(4,device=self.device,dtype=self.dtype);consts,axes,acc=[],[],eye
        for f in chain._serial_frames:
            for off in (f.link.offset,f.joint.offset):
                if off is not None:acc=acc@off.get_matrix()[0].to(self.device,self.dtype)
            if f.joint.joint_type=='revolute':consts.append(acc);axes.append(f.joint.axis.to(self.device,self.dtype));acc=eye
            elif f.joint.joint_type!='fixed':raise ValueError('FastSerialChain supports revolute and fixed joints only')
        consts.append(acc)
        self.head=consts[0];self.tail=torch.stack(consts[1:])   # head: offsets before joint 1; tail[j]: after joint j
        a=torch.stack(axes);self.axes=a;self.n=len(axes)
        K=torch.zeros(self.n,3,3,device=self.device,dtype=self.dtype)
        K[:,0,1],K[:,0,2],K[:,1,0],K[:,1,2],K[:,2,0],K[:,2,1]=-a[:,2],a[:,1],a[:,2],-a[:,0],-a[:,1],a[:,0]
        self.K,self.aat=K,a[:,:,None]*a[:,None,:]
        self.eye3=torch.eye(3,device=self.device,dtype=self.dtype)

    def __getattr__(self,name):   # limits, joint names, ... come from the wrapped chain
        return getattr(self.__dict__['chain'],name)

    def to(self,device=None,dtype=None):
        return FastSerialChain(self.chain.to(device=device,dtype=dtype))

    def _frames(self,q):
        q=torch.as_tensor(q,device=self.device,dtype=self.dtype)
        q=q[None] if q.ndim==1 else q
        if q.shape[-1]!=self.n:raise ValueError(f'Expected {self.n} joint values, got {q.shape[-1]}')
        c,s=q.cos()[...,None,None],q.sin()[...,None,None]
        R=c*self.eye3+(1-c)*self.aat+s*self.K                                     # (N,J,3,3) Rodrigues
        Rh=torch.zeros(len(q),self.n,4,4,device=self.device,dtype=self.dtype);Rh[...,:3,:3]=R;Rh[...,3,3]=1
        RA=Rh@self.tail                                                            # joint motion then fixed offsets
        T=self.head.expand(len(q),4,4);frames=[]
        for j in range(self.n):frames.append(T);T=T@RA[:,j]
        return torch.stack(frames,1),T                                            # joint frames (N,J,4,4), tip (N,4,4)

    def forward_kinematics(self,q,end_only=True):   # all-frame requests keep the exact pytorch_kinematics path
        return _Matrix(self._frames(q)[1]) if end_only else self.chain.forward_kinematics(q,end_only=False)

    def jacobian(self,q,locations=None,**kwargs):
        if locations is not None or kwargs:return self.chain.jacobian(q,locations=locations,**kwargs)
        F,T=self._frames(q)
        z=(F[...,:3,:3]@self.axes[None,:,:,None]).squeeze(-1)                     # joint axes in the root frame
        linear=torch.cross(z,T[:,None,:3,3]-F[...,:3,3],dim=-1)
        return torch.cat([linear,z],-1).transpose(1,2)                             # (N,6,J)


def install(env):
    """Swap pytorch_kinematics chains for FastSerialChain in a TCPActionWrapper env; returns env."""
    adapter,u=env.adapter,env.unwrapped
    if not isinstance(adapter.chain,FastSerialChain):adapter.chain=FastSerialChain(adapter.chain)
    tip=u._chain()   # legacy lazily builds blade_tip in base_platform_base_link (tip-speed limiter, guard FK)
    if not isinstance(tip,FastSerialChain):u._tip_chain=FastSerialChain(tip)
    return env
