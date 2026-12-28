"""Deployment preprocessing: no renderer, RGB, privileged state, or synthetic noise."""
import torch
import torch.nn.functional as F


def encode_depth_m(depth,out_hw=(120,160),bands=((.35,.45),(.45,1.5))):
    if depth.ndim!=3:raise ValueError('Expected depth shape (N,H,W), metres; zero means missing')
    depth=torch.nan_to_num(depth.float(),nan=0.,posinf=0.,neginf=0.).clamp(min=0)
    outputs=[]
    for lo,hi in bands:
        value=torch.floor(((depth-lo)*(255/(hi-lo))).clamp(0,255))
        inside=(depth>=lo)&(depth<=hi)
        red=torch.where(inside,torch.full_like(depth,255.),torch.zeros_like(depth))
        green=torch.where(inside,255-value,torch.zeros_like(depth))
        blue=torch.where(inside,value,torch.full_like(depth,150.))
        image=torch.stack([red,green,blue],1)
        outputs.append(torch.where((depth<=0)[:,None],torch.zeros_like(image),image))
    image=F.interpolate(torch.cat(outputs,1),size=out_hw,mode='bilinear',align_corners=False,antialias=True)
    return image.clamp(0,255).round().to(torch.uint8)


class RobotProprio:
    def __init__(self,urdf,device='cpu'):
        import pytorch_kinematics as pk
        from pathlib import Path
        self.chain=pk.build_chain_from_urdf(Path(urdf).read_bytes()).to(dtype=torch.float32,device=str(device))

    def __call__(self,qpos,qvel):
        if qpos.shape!=qvel.shape or qpos.shape[-1]!=7:raise ValueError('Expected matching (N,7) joint arrays')
        matrix=self.chain.forward_kinematics(qpos)['blade_tip'].get_matrix()
        return torch.cat([qpos,qvel,matrix[:,:3,3],matrix[:,:3,:2].reshape(-1,6)],-1)


class DepthHistory:
    def __init__(self):self.previous=None

    def reset(self):self.previous=None

    def __call__(self,current,reset_mask=None):
        previous=self.previous
        if previous is None:previous=current
        elif previous.shape!=current.shape:raise ValueError('Batch shape changed; reset the history first')
        if reset_mask is not None:previous=torch.where(reset_mask[:,None,None,None],current,previous)
        result=torch.cat([current,previous],1)
        self.previous=current.clone()
        return result
