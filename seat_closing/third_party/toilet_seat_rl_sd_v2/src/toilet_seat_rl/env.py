"""Measured fixed stall, randomized mobile-base pose, passive seat and release task.

The inherited controller/kinematics use solver axes X toward entrance, Y right in
the original measured frame. assets/scene/meta.json records the exact transform.
"""
import copy
import json
import sys
import itertools
from pathlib import Path

import numpy as np
import torch
import sapien

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent / 'legacy'))
import toilet_seat_env as base
import toilet_seat_down_env as sd
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.articulation import Articulation


@register_env('MeasuredSeatRelease-v0', max_episode_steps=600)
class MeasuredSeatReleaseEnv(sd.ToiletSeatDownEnv):
    NO_NORM_KEYS=set(sd.ToiletSeatDownEnv.NO_NORM_KEYS)|{'release_geometry'}
    @property
    def _default_human_render_camera_configs(self):
        return [base.CameraConfig('overview',pose=base.sapien_utils.look_at([1.5,-.30,1.55],[.4,0,.58]),
                                  width=640,height=480,fov=1.1,near=.01,far=10)]

    @property
    def _default_sim_config(self):
        cfg = super()._default_sim_config
        cfg.scene_config.contact_offset = .001
        return cfg

    def __init__(self, *args, physics_seed=101, randomize_physics=True, start_angle_noise=2., contact_debug=False,
                 tool_clear_weight=0.,tool_clear_margin=.025,release_retreat_bonus=0.,physics=None,
                 tool_clear_links=('tool_body',),failure_penalty=5.,hard_start_probability=0.,
                 collision_observations=False,release_lateral_weight=0.,reward_profile='dense',**kwargs):
        if reward_profile not in ('dense','success_probability'):raise ValueError('Unknown reward profile')
        self.reward_profile=reward_profile
        self.contact_debug = contact_debug
        self.collision_observations=collision_observations
        self.release_lateral_weight=float(release_lateral_weight)
        self.tool_clear_weight = tool_clear_weight
        self.tool_clear_margin = tool_clear_margin
        self.release_retreat_bonus = release_retreat_bonus
        self.tool_clear_links = tuple(tool_clear_links)
        self.failure_penalty = float(failure_penalty)
        if self.failure_penalty<0:raise ValueError('failure_penalty must be nonnegative')
        self.hard_start_probability=float(hard_start_probability)
        if not 0<=self.hard_start_probability<=1:raise ValueError('hard_start_probability must be within [0,1]')
        self.physics = dict(mass_range=[.7,1.5],hinge_friction_range=[0.,.02],hinge_damping_range=[.005,.08],
            dry_friction_range=[.15,.5],wet_friction_range=[.1,.25],wet_probability=.25,
            kinetic_ratio_range=[.75,.9],restitution_range=[0.,.05])
        if physics:
            unknown = set(physics)-set(self.physics)
            if unknown: raise ValueError(f'Unknown physics parameters: {unknown}')
            self.physics.update(physics)
        self.physics_seed = physics_seed
        self.randomize_physics = randomize_physics
        self.start_angle_noise = start_angle_noise
        defaults = dict(stall=False, stall_obs=False, toilets=['measured'],
            start_states=['sd_right'], qpos_noise=.05, base_xy_noise=.10, base_yaw_noise=15.,
            sd_allow_slam=True, sd_cx_max=0., sd_closed_p=0., sd_preopen_p=0.,
            sd_hinge_friction_scale=1., omega_weight=0., visual_dr=False,
            arm_stream=dict(randomize=True, goal_delay_range=[2,3], act_delay_range=[.5,1.5],
                lag_T1_range=[.035,.055], gain_range=[.85,1.1], nolag_p=0.),
            seat_toilet_collision=True, lag_obs=True, toilet_obs=True,
            step_guard=dict(box_min=[-9.,-9.,-9.],box_max=[9.,9.,9.]),
            success_retreat=.05, self_clear_weight=.5, stall_clear_weight=0.)
        defaults.update(kwargs)
        super().__init__(*args, **defaults)

    def _load_scene(self, options):
        path = ROOT/'assets/scene'
        original = json.loads((path/'meta.json').read_text())
        rng = np.random.default_rng(self.physics_seed)
        bodies, seats, self.toilet_meta = [], [], []
        self.env_toilets = ['measured'] * self.num_envs
        mu = []
        for i in range(self.num_envs):
            m = copy.deepcopy(original)
            m['_dir'] = path
            if self.randomize_physics:
                mass = rng.uniform(*self.physics['mass_range'])
                ratio = mass / m['seat']['mass_kg']
                m['seat']['mass_kg'] = mass
                m['seat']['inertia_at_com'] = (np.array(m['seat']['inertia_at_com'])*ratio).tolist()
                m['dynamics'].update(joint_friction=float(rng.uniform(*self.physics['hinge_friction_range'])),
                                     damping=float(rng.uniform(*self.physics['hinge_damping_range'])))
            self.toilet_meta.append(m)
            b = self.scene.create_actor_builder()
            b.set_scene_idxs([i])
            b.add_nonconvex_collision_from_file(str(path/'static_collision.obj'))
            b.add_visual_from_file(str(path/'static_visual.glb'))
            b.initial_pose = sapien.Pose()
            body = b.build_static(name=f'measured_stall_{i}')
            bodies.append(body)
            art = self._build_seat(m, i)
            seats.append(art)
            # A colour-only glTF defaults to metallic=1. The reconstructed plastic
            # and fixture surfaces need a diffuse material for the IR projector.
            for visual_material in self._materials(body,0)+self._materials(art.links_map['seat'],0):
                visual_material.metallic = 0.
                visual_material.roughness = .8
            # Reconstructed hinge hardware intentionally interpenetrates the fixed
            # posts/bowl near the axle. Exclude only the axle-local shapes (<=40 mm),
            # retaining ring/bowl contact and every robot/fixture collision.
            for shape in body._bodies[0].collision_shapes:
                groups = list(shape.get_collision_groups()); groups[2] |= 1 << 26
                shape.set_collision_groups(groups)
            shapes = art.links_map['seat']._objs[0].collision_shapes
            assert len(shapes) == len(m['files']['seat_collision'])
            for k in m['files']['hinge_fixture_parts']:
                groups = list(shapes[k].get_collision_groups()); groups[2] |= 1 << 26
                shapes[k].set_collision_groups(groups)
            wet = rng.random() < self.physics['wet_probability']
            friction = rng.uniform(*self.physics['wet_friction_range' if wet else 'dry_friction_range'])
            kinetic = friction * rng.uniform(*self.physics['kinetic_ratio_range'])
            restitution = float(rng.uniform(*self.physics['restitution_range']))
            if not self.randomize_physics:
                friction, kinetic, restitution = .3,.24,.02
            m['dynamics']['contact_restitution']=restitution
            m['dynamics']['wet_contact']=bool(wet and self.randomize_physics)
            material = sapien.physx.PhysxMaterial(float(friction), float(kinetic), restitution)
            for obj in (self.agent.robot.links_map['tool_blade']._objs[i], art.links_map['seat']._objs[0], body._bodies[0]):
                for shape in obj.collision_shapes:
                    shape.set_physical_material(material)
            mu.append([friction,kinetic])
        self.toilet_body = Actor.merge(bodies, name='measured_stall')
        self.seat_art = Articulation.merge(seats, name='measured_seat', merge_links=True)
        self.seat_link = self.seat_art.links_map['seat']
        self._mu_load = torch.tensor(mu)
        # Joint-limit stop mode is an explicit diagnostic alternative, never implicit.
        if not self.seat_toilet_collision:
            for actor in (self.toilet_body, self.seat_link):
                actor.set_collision_group_bit(group=2, bit_idx=25, bit=1)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        noise = torch.rand(len(env_idx), device=self.device)*self.start_angle_noise*base.DEG
        theta = self._theta_rest[env_idx] - noise
        self.seat_art.set_qpos(theta[:,None])
        self._th_prev[env_idx] = theta
        if self.reward_profile=='success_probability':
            if not hasattr(self,'_reward_potential'):
                self._reward_potential=torch.zeros(self.num_envs,device=self.device)
            self._reward_potential[env_idx]=0
        if hasattr(self,'depth_processor'):
            self.depth_processor.reset(env_idx,seed=int(self._episode_seed[0]) if len(env_idx)==self.num_envs else None)

    def _validate_start_configuration(self, env_idx, p, yaw, qpos):
        from toilet_seat_rl.reset_geometry import StartGeometry
        if not hasattr(self,'_start_geometry'):
            self._start_geometry = StartGeometry(base.ARM_URDF,self.toilet_meta[0],self.device)
            self.reset_proposals = self.reset_rejections = 0
        start = torch.tensor(np.deg2rad(sd.START_STATES_SD['sd_right']),device=self.device,dtype=torch.float32)
        pending = torch.arange(len(p),device=self.device)
        def bias_hard(indices):
            if not self.hard_start_probability:return
            selected=indices[torch.rand(len(indices),device=self.device)<self.hard_start_probability]
            n=len(selected)
            # Training-only oversampling of the near/+yaw region where validation
            # showed tool-body/finger contacts. All proposals remain inside bounds.
            p[selected,0]=self._hinge[env_idx[selected],0]+base.SEAT_DISTANCE_FROM_TOILET-self.base_xy_noise+torch.rand(n,device=self.device)*(.7*self.base_xy_noise)
            yaw[selected]=np.pi+self.base_yaw_noise*(1/3+torch.rand(n,device=self.device)*2/3)
        bias_hard(pending)
        for attempt in range(100):
            valid = self._start_geometry.valid(p[pending],yaw[pending],qpos[pending])
            self.reset_proposals += len(pending)
            pending = pending[~valid]
            self.reset_rejections += len(pending)
            if not len(pending):
                return p,yaw,qpos
            n = len(pending)
            u = lambda *shape: torch.rand(*shape,device=self.device)*2-1
            p[pending,0] = self._hinge[env_idx[pending],0]+base.SEAT_DISTANCE_FROM_TOILET+u(n)*self.base_xy_noise
            p[pending,1] = u(n)*self.base_xy_noise
            yaw[pending] = np.pi+u(n)*self.base_yaw_noise
            qpos[pending] = start+u(n,7)*self.qpos_noise
            bias_hard(pending)
        raise RuntimeError('No collision-free initial configuration in the configured proposal bounds')

    def evaluate(self):
        info = super().evaluate()
        # Never allow a simultaneous success and guard/contact failure.
        info['success'] &= ~info['fail']
        root = self.agent.robot.root.pose
        info['base_x'] = root.p[:,0].clone()
        info['base_y'] = root.p[:,1].clone()
        info['base_yaw'] = 2*torch.atan2(root.q[:,3],root.q[:,0])
        info['theta_success'] = torch.full_like(info['seat_theta'],sd.CLOSED)
        if self.contact_debug:
            info['bad_contact_link'] = getattr(self,'_peak_bad_link',torch.full_like(info['seat_theta'],-1,dtype=torch.long))
            info['bad_contact_kind'] = getattr(self,'_peak_bad_kind',torch.full_like(info['seat_theta'],-1,dtype=torch.long))
        return info

    def _build_contact_queries(self):
        super()._build_contact_queries()
        if self.contact_debug:
            pairs = [(self.agent.robot.links_map[name],body) for name in self._net_links
                     for body in (self.toilet_body,self.seat_link)]
            if self.gpu_sim_enabled:
                self._debug_pairs = base.PairForces(self.scene,pairs)
            else:
                self._debug_pairs = lambda:torch.stack([self.scene.get_pairwise_contact_forces(a,b) for a,b in pairs],1)

    def _before_control_step(self):
        super()._before_control_step()
        if self.contact_debug:
            self._peak_bad_link = torch.full((self.num_envs,),-1,dtype=torch.long,device=self.device)
            self._peak_bad_kind = self._peak_bad_link.clone()

    def _after_simulation_step(self):
        previous = self._bad_force.clone() if self.contact_debug else None
        super()._after_simulation_step()
        if self.contact_debug:
            grew = self._bad_force>previous
            force = self._debug_pairs().norm(dim=-1).reshape(self.num_envs,len(self._net_links),2)
            force[:,-1,1] = 0.  # blade/seat contact is allowed, not a failure partner
            chosen = force[torch.arange(self.num_envs,device=self.device),self._contact_link_now]
            value,kind = chosen.max(-1)
            kind = torch.where(value>self.CONTACT_EPS,kind,torch.full_like(kind,2))
            self._peak_bad_link = torch.where(grew,self._contact_link_now,self._peak_bad_link)
            self._peak_bad_kind = torch.where(grew,kind,self._peak_bad_kind)

    def _geometry(self):
        g = super()._geometry()
        # Conservative full-blade clearance: distance between the seat-local AABB
        # of the complete blade and the seat AABB. A positive 5 cm bound implies
        # at least 5 cm between the actual geometries, including the blade heel.
        corners = torch.tensor(list(itertools.product([-.035,.035],[-.004,.0044],[-.0969,.0035])),
                               dtype=torch.float32,device=self.device)
        tip = self.agent.tip.pose
        rotation = base.quaternion_to_matrix(tip.q)
        world = torch.einsum('nij,kj->nki',rotation,corners)+tip.p[:,None]
        local = torch.einsum('nji,nkj->nki',self._seat_R(g['theta']),world-self._hinge[:,None])
        lo,hi = local.amin(1),local.amax(1)
        gap = torch.maximum(self._box_lo-hi,lo-self._box_hi).clamp(min=0)
        g['d_seat'] = gap.norm(dim=-1)
        return g

    def _tool_seat_clearance(self,theta):
        if not hasattr(self,'_tool_parts'):
            import trimesh
            self._tool_parts = {link:torch.stack([p for name,p in self._start_geometry.parts if name==link])
                                for link in self.tool_clear_links}
            m = self.toilet_meta[0]
            bounds = [trimesh.load(m['_dir']/f,force='mesh').bounds for f in m['files']['seat_collision']]
            self._part_bounds = torch.tensor(np.array(bounds),dtype=torch.float32,device=self.device)
        parts=[]
        for link,corners in self._tool_parts.items():
            pose=self.agent.robot.links_map[link].pose
            parts.append(torch.einsum('nij,ckj->ncki',base.quaternion_to_matrix(pose.q),corners)+pose.p[:,None,None])
        world = torch.cat(parts,1)
        local = torch.einsum('nji,nckj->ncki',self._seat_R(theta),world-self._hinge[:,None,None])
        lo,hi = local.amin(2),local.amax(2)
        gap = torch.maximum(self._part_bounds[None,None,:,0]-hi[:,:,None],
                            lo[:,:,None]-self._part_bounds[None,None,:,1]).clamp(min=0)
        return gap.norm(dim=-1).amin((1,2))

    def _get_obs_extra(self,info):
        obs=super()._get_obs_extra(info)
        if self.collision_observations and self.obs_mode_struct.use_state:
            from toilet_seat_rl.teacher_features import CollisionFeatures
            if not hasattr(self,'_collision_features'):self._collision_features=CollisionFeatures(self)
            obs['release_geometry']=self._collision_features(self,info)
        return obs

    def compute_dense_reward(self,obs,action,info):
        if self.reward_profile=='success_probability':
            from toilet_seat_rl.rewards import probability_transition
            potential=.1*(1-torch.tanh(3*info['d_grab']))
            potential+=.1*((self._theta_rest-info['seat_theta'])/self._theta_rest).clamp(0,1)
            reward,self._reward_potential=probability_transition(potential,self._reward_potential,
                info['success'],info['fail'],self.elapsed_steps>=600,action=action,
                previous_action=self._prev_action,blade_force=info['blade_seat_force'],force_limit=self.force_limit)
            if action is not None:self._prev_action=action.clamp(-1,1).detach().clone()
            return self.REWARD_MAX*reward
        reward = super().compute_dense_reward(obs,action,info)
        if self.tool_clear_weight>0:
            clearance = self._tool_seat_clearance(info['seat_theta'])
            proximity = ((self.tool_clear_margin-clearance)/self.tool_clear_margin).clamp(0,1)
            reward -= self.tool_clear_weight*proximity.square()
        if self.release_retreat_bonus>0:
            ready = (info['seat_theta']<self._theta_balance-2*base.DEG)&~info['closed']
            retreat = (info['d_seat']/self.success_retreat).clamp(0,1)
            reward += self.release_retreat_bonus*ready*retreat
        if self.release_lateral_weight>0:
            from toilet_seat_rl.teacher_features import retreat_vector
            delta,ready=retreat_vector(self,info)
            reward+=self.release_lateral_weight*ready*(~info['closed'])*(1-torch.tanh(20*delta.norm(dim=-1)))
        return torch.where(info['fail'],torch.full_like(reward,-self.failure_penalty),reward)


def make_env(num_envs=16, **kwargs):
    import gymnasium as gym
    return gym.make('MeasuredSeatRelease-v0', num_envs=num_envs, sim_backend='physx_cuda',
                    obs_mode='state', control_mode='pd_joint_delta_pos', **kwargs)
