"""Optional privileged collision/withdrawal geometry for the state teacher only."""
import numpy as np
import torch
import trimesh

from toilet_seat_rl.env import base

LINKS=('tool_body','gripper','left_finger','right_finger')


def retreat_vector(env,info):
    side=env._side
    edge=torch.where(side>0,env._box_hi[:,1],env._box_lo[:,1])+env._hinge[:,1]
    target=edge+side*(env.success_retreat+.035+.02)
    outward=(side*(target-env.agent.tip.pose.p[:,1])).clamp(min=0)
    vector=torch.zeros(env.num_envs,3,device=env.device)
    vector[:,1]=side*outward
    ready=info['seat_theta']<env._theta_balance-2*base.DEG
    return vector,ready


class CollisionFeatures:
    def __init__(self,env):
        self.parts={link:torch.stack([p for name,p in env._start_geometry.parts if name==link]) for link in LINKS}
        meta=env.toilet_meta[0]
        bounds=[trimesh.load(meta['_dir']/f,force='mesh').bounds for f in meta['files']['seat_collision']]
        self.bounds=torch.tensor(np.asarray(bounds),dtype=torch.float32,device=env.device)

    def __call__(self,env,info):
        seat_rotation=env._seat_R(info['seat_theta']);clearances=[]
        for link,corners in self.parts.items():
            pose=env.agent.robot.links_map[link].pose
            world=torch.einsum('nij,ckj->ncki',base.quaternion_to_matrix(pose.q),corners)+pose.p[:,None,None]
            local=torch.einsum('nji,nckj->ncki',seat_rotation,world-env._hinge[:,None,None])
            lo,hi=local.amin(2),local.amax(2)
            gap=torch.maximum(self.bounds[None,None,:,0]-hi[:,:,None],lo[:,:,None]-self.bounds[None,None,:,1]).clamp(min=0)
            clearances.append(gap.norm(dim=-1).amin((1,2)))
        delta,ready=retreat_vector(env,info)
        rotation=base.quaternion_to_matrix(env.agent.robot.root.pose.q)
        delta=torch.einsum('nji,nj->ni',rotation,delta)
        # Explicit scales: this block bypasses RunningNorm. It is never a student actor input.
        return torch.cat([torch.stack(clearances,1).div(.1).clamp(0,4),delta.div(.2).clamp(-4,4),ready[:,None].float()],1)
