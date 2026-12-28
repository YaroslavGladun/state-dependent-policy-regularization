"""Named release-task auxiliary targets, independent of the old SeatUp normaliser."""
import math

import torch


class ReleaseTargets:
    fields=['seat_angle_over_stop','seat_sin','seat_cos','seat_angular_velocity_over_4',
            'blade_clearance_over_0p2','seat_angle_below_2deg','seat_below_balance_minus_2deg',
            'target_dx_over_0p5','target_dy_over_0p5','target_dz_over_0p5']
    dim=10

    def __init__(self,spec):
        assert spec['version']=='release_v1' and spec['fields']==self.fields
        self.spec=spec

    @classmethod
    def from_env(cls,env,names):
        indices={field:[i for i,name in enumerate(names) if name==field]
                 for field in ('extra.seat','extra.tip_to_seat','extra.face_to_hook')}
        assert [len(v) for v in indices.values()]==[4,1,3]
        u=env.unwrapped
        assert torch.allclose(u._theta_rest,u._theta_rest[0].expand_as(u._theta_rest))
        assert torch.allclose(u._theta_balance,u._theta_balance[0].expand_as(u._theta_balance))
        return cls(dict(version='release_v1',fields=cls.fields,indices=indices,
                        stop_rad=float(u._theta_rest[0]),balance_rad=float(u._theta_balance[0]),
                        note='Angle threshold is not a done prediction; success is evaluated from physics and hold/clearance/contact conditions'))

    def __call__(self,state):
        idx=self.spec['indices'];seat=state[:,idx['extra.seat']]
        theta=seat[:,0:1]*self.spec['stop_rad']
        clearance=state[:,idx['extra.tip_to_seat']]/.2
        closed=(theta<=math.radians(2)).to(state.dtype)
        released=(theta<self.spec['balance_rad']-math.radians(2)).to(state.dtype)
        hook=state[:,idx['extra.face_to_hook']]/.5
        return torch.cat([seat[:,:3],seat[:,3:4]*.5,clearance,closed,released,hook],1).clamp(-5,5)

    def meta(self):return dict(aux_spec=self.spec)
