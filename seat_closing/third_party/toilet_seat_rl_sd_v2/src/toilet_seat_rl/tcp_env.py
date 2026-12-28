"""TCP actions and physical contact-start curriculum; original benchmark is unchanged.

The actor controls robot-base-frame TCP increments. IK only reads robot joints.
Contact-library resets are training/development aids, never final-test starts.
Optional soft tool-axis cost (tool_axis_weight > 0): the blade_tip x axis should stay parallel to the seat hinge
axis (world y), i.e. horizontal and in the seat plane, with the blade free to pitch about it. Per step it costs
REWARD_MAX * tool_axis_weight / control_freq * clamp((angle - deadband) / (90 deg - deadband), 0, 1), angle being
the angle between the two lines (0..90 deg); info['tool_axis_deg'] reports the angle.
Optional tool-body allowance (tool_body_seat_force_limit, newtons; None keeps the benchmark rule): a tool_body<->seat
contact up to that force is not a forbidden contact (the sprayer body is wider than the blade's hook crossbar, so a
seat falling off the hook can brush it). Every other robot contact keeps the 0.5 N rule; info['body_seat_force'] is the
step's peak tool_body<->seat force. This changes the failure rule of this TCP environment only, never the benchmark.
Optional fixture clearance cost (fixture_clear_cost > 0, training shaping only): per step
REWARD_MAX * fixture_clear_cost / control_freq * min(2, (fixture_clear_margin - gap) / fixture_clear_margin)^2 for the
smallest gap between the moving FIXTURE_GROUPS and the stall's fixed nodes (the stall_env _fixture_clearance boxes:
walls, bowl, fittings, accessories), only while the gap is below the margin. (Until 2026-11-10 it used stall_env
_fixture_clearance itself, which includes the static base platform: a cost the policy could not change.) The success_probability
profile otherwise sees a fixture hit only as the failure itself, nothing about the approach to it.
Optional privileged fixture observations (fixture_observations=True, state teachers only, never a student input):
obs['fixture'] holds, for each of FIXTURE_GROUPS, the vector from the nearest point of the stall's fixed nodes (the
_fixture_clearance boxes) to the group's nearest collision primitive (world AABB of each primitive; zero on overlap), in
the robot base frame, its norm capped at 0.2 m
and divided by 0.1, followed by that distance / 0.1 (capped at 2): 4 values per group, 28 in all. The seat-only
StallCollisionFeatures cannot see the side-wall accessories the camera and link6 hit on the approach.
"""
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from mani_skill.utils.structs.pose import Pose

from toilet_seat_rl.stall_env import StallSeatCloseEnv, HORIZON


# Moving collision groups seen by fixture_features; the static base platform, link_base and link1 are left out.
FIXTURE_GROUPS = (('arm_camera_body',), ('link6',), ('link5',), ('link4',), ('link3',), ('tool_body',),
                  ('gripper', 'left_finger', 'right_finger', 'left_control_phalange', 'right_control_phalange',
                   'left_support_phalange', 'right_support_phalange'))


@register_env('StallSeatTCP-v0', max_episode_steps=HORIZON)
class TCPSeatEnv(StallSeatCloseEnv):
    def __init__(self, *args, contact_library=None, contact_start_probability=0.,
                 contact_angle_range=(5., 25.), time_cost_per_second=0., tool_axis_weight=0.,
                 tool_axis_deadband_deg=10., tool_body_seat_force_limit=None, fixture_clear_cost=0., fixture_observations=False, **kwargs):
        self.fixture_observations = bool(fixture_observations)
        if fixture_clear_cost < 0:
            raise ValueError('fixture_clear_cost must be nonnegative')
        self.fixture_clear_cost = float(fixture_clear_cost)
        self.tool_body_seat_force_limit = None if tool_body_seat_force_limit is None else float(tool_body_seat_force_limit)
        if self.tool_body_seat_force_limit is not None and self.tool_body_seat_force_limit <= 0:
            raise ValueError('tool_body_seat_force_limit must be positive or None')
        self.contact_start_probability = float(contact_start_probability)
        self.contact_angle_range = tuple(map(float, contact_angle_range))
        if not 0 <= self.contact_start_probability <= 1:
            raise ValueError('contact_start_probability must be in [0,1]')
        if not 2 < self.contact_angle_range[0] <= self.contact_angle_range[1] < 100:
            raise ValueError('Contact starts must be raised and below 100 degrees')
        if time_cost_per_second < 0:
            raise ValueError('Time cost must be nonnegative')
        self.time_cost_per_second = float(time_cost_per_second)
        if tool_axis_weight < 0 or not 0 <= tool_axis_deadband_deg < 90:
            raise ValueError('tool_axis_weight must be nonnegative and the deadband within [0, 90) deg')
        self.tool_axis_weight, self.tool_axis_deadband = float(tool_axis_weight), math.radians(tool_axis_deadband_deg)
        self.contact_library_path = contact_library
        self._contact_source = None
        if contact_library:
            self._contact_source = torch.load(Path(contact_library), map_location='cpu', weights_only=False)
        elif self.contact_start_probability:
            raise ValueError('Contact starts require a validated library')
        super().__init__(*args, **kwargs)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        if not hasattr(self, '_contact_started'):
            self._contact_started = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            self._contact_library_row = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._contact_started[env_idx] = False
        self._contact_library_row[env_idx] = -1
        if self._contact_source is None or self.contact_start_probability == 0:
            return
        if not hasattr(self, '_contact_data'):
            self._contact_data = {k: v.to(self.device) if torch.is_tensor(v) else v
                                  for k, v in self._contact_source.items()}
        L = self._contact_data
        b = len(env_idx)
        # Free seats always start raised: a lowered free seat would auto-close,
        # introducing an easy success shortcut into a mixed curriculum.
        chosen = (torch.rand(b, device=self.device) < self.contact_start_probability) & self._held[env_idx]
        self._contact_started[env_idx] = chosen
        qpos = self.agent.robot.qpos[env_idx].clone()
        root = self.agent.robot.root.pose
        p, quat = root.p[env_idx].clone(), root.q[env_idx].clone()
        theta, side = self._th_prev[env_idx].clone(), self._side[env_idx].clone()
        # Stable across PYTHONHASHSEED/processes: RNG consumption must not depend
        # on a set's string iteration order.
        for stall in sorted(set(self.env_toilets[int(i)] for i in env_idx.tolist())):
            for requested_side in (-1., 1.):
                local = torch.tensor([self.env_toilets[int(i)] == stall for i in env_idx.tolist()], device=self.device)
                local &= chosen & (side == requested_side)
                if not local.any():
                    continue
                lo, hi = self.contact_angle_range
                valid = (L['theta'] >= np.deg2rad(lo)) & (L['theta'] <= np.deg2rad(hi))
                valid &= torch.tensor([s == stall for s in L['stall']], device=self.device)
                valid &= L['side'] == requested_side
                pool = valid.nonzero().flatten()
                if len(pool) == 0:
                    raise ValueError(f'No validated contact starts for {stall}, side {requested_side}, angles {lo}..{hi}')
                entries = pool[torch.randint(len(pool), (int(local.sum()),), device=self.device)]
                self._contact_library_row[env_idx[local]] = entries
                qpos[local] = L['q'][entries]
                p[local], quat[local] = L['root_pose'][entries, :3], L['root_pose'][entries, 3:]
                theta[local], side[local] = L['theta'][entries], L['side'][entries]
        self.agent.robot.set_root_pose(Pose.create_from_pq(p, quat))
        self.agent.reset(qpos)
        ctrl = self._arm_ctrl()
        if hasattr(ctrl, 'reset_envs'):
            ctrl.reset_envs(env_idx, qpos)
        if self.qvel_obs == 'diff':
            self._q_prev_step[env_idx] = qpos
        self._side[env_idx], self._start_left[env_idx] = side, side < 0
        self._hook_ok[env_idx] = torch.where((side > 0)[:, None], self._hook_ok_plus[env_idx], self._hook_ok_minus[env_idx])
        self._hook_side_ep[env_idx] = side
        self.seat_art.set_qpos(theta[:, None])
        self.seat_art.set_qvel(torch.zeros(b, 1, device=self.device))
        self._th_prev[env_idx] = theta
        self._closed_once[env_idx] = False
        if hasattr(self, '_reward_potential'):
            self._reward_potential[env_idx] = 0.

    def _build_contact_queries(self):
        super()._build_contact_queries()
        if self.tool_body_seat_force_limit is not None:
            from toilet_seat_rl.legacy.toilet_seat_env import PairForces
            pairs = [(self.agent.robot.links_map['tool_body'], self.seat_link)]
            self._body_seat = PairForces(self.scene, pairs) if self.gpu_sim_enabled else \
                (lambda: torch.stack([self.scene.get_pairwise_contact_forces(a, b) for a, b in pairs], 1))
            self._body_index = self._net_links.index('tool_body')

    def _contact_forces(self):
        if self.tool_body_seat_force_limit is None:
            return super()._contact_forces()
        if self._contacts is None:
            self._build_contact_queries()
        f = self.agent.robot.get_net_contact_forces(self._net_links)
        f_seat = self._contacts()[:, 0]
        body = self._body_seat()[:, 0]
        magnitudes = torch.cat([f[:, :-1].norm(dim=-1), (f[:, -1]-f_seat).norm(dim=-1)[:, None]], 1)
        b = self._body_index; pair = body.norm(dim=-1)
        allowed = pair <= self.tool_body_seat_force_limit
        magnitudes[:, b] = torch.where(allowed, (f[:, b]-body).norm(dim=-1), torch.maximum(pair, (f[:, b]-body).norm(dim=-1)))
        if not hasattr(self, '_body_seat_peak'):
            self._body_seat_peak = torch.zeros(self.num_envs, device=self.device)
        torch.maximum(self._body_seat_peak, pair, out=self._body_seat_peak)
        bad, self._contact_link_now = magnitudes.max(dim=-1)
        return bad, f_seat

    def _before_control_step(self):
        super()._before_control_step()
        if hasattr(self, '_body_seat_peak'):
            self._body_seat_peak.zero_()

    def fixture_features(self):
        """(N, 4*len(FIXTURE_GROUPS)) privileged fixture-gap features; see the module docstring."""
        if not hasattr(self, '_fixture_parts'):
            self._fixture_parts = [[(self.agent.robot.links_map[n], torch.stack([c for m, c in self._start_geometry.parts if m == n]))
                                    for n in group] for group in FIXTURE_GROUPS]
        R = quaternion_to_matrix(self.agent.robot.root.pose.q)
        flo, fhi = self._fixture_boxes[:, None, :, 0], self._fixture_boxes[:, None, :, 1]
        out = []
        for group in self._fixture_parts:
            # world AABB of each collision primitive (its 8 corners), then the AABB-to-box separation vector: zero
            # while they overlap, so a thin rail or slot between a primitive's corners never reads as clearance
            w = torch.cat([torch.einsum('nij,skj->nski', quaternion_to_matrix(link.pose.q), corners)+link.pose.p[:, None, None]
                           for link, corners in group], 1)
            lo, hi = w.amin(2)[:, :, None], w.amax(2)[:, :, None]       # (N, S, 1, 3)
            d = (lo-fhi).clamp(min=0)-(flo-hi).clamp(min=0)            # (N, S, B, 3): fixture box -> primitive
            dist = d.norm(dim=-1).flatten(1)
            k = dist.argmin(1)
            v = d.flatten(1, 2)[torch.arange(len(k), device=k.device), k]
            m = dist.gather(1, k[:, None])[:, 0]
            v = v*(m.clamp(max=.2)/m.clamp(min=1e-6))[:, None]
            out.append(torch.cat([torch.einsum('nji,nj->ni', R, v)/.1, (m.clamp(max=.2)/.1)[:, None]], 1))
        return torch.cat(out, 1)

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if self.fixture_observations and self.obs_mode_struct.use_state:
            obs['fixture'] = self.fixture_features()
        return obs

    def tool_axis_angle(self):
        """Angle (rad, 0..pi/2) between the blade_tip x axis and the seat hinge axis, world y."""
        x = quaternion_to_matrix(self.agent.tip.pose.q)[:, :, 0]
        return torch.acos(x[:, 1].abs().clamp(max=1.))

    def evaluate(self):
        info = super().evaluate()
        info['tool_axis_deg'] = torch.rad2deg(self.tool_axis_angle())
        if self.tool_body_seat_force_limit is not None:
            info['body_seat_force'] = getattr(self, '_body_seat_peak', torch.zeros_like(info['tool_axis_deg'])).clone()
        return info

    def compute_dense_reward(self, obs, action, info):
        reward = super().compute_dense_reward(obs, action, info)
        reward = reward - self.REWARD_MAX * self.time_cost_per_second / self.control_freq
        if self.tool_axis_weight:
            excess = (torch.deg2rad(info['tool_axis_deg']) - self.tool_axis_deadband) / (math.pi / 2 - self.tool_axis_deadband)
            reward = reward - self.REWARD_MAX * self.tool_axis_weight / self.control_freq * excess.clamp(0., 1.)
        if self.fixture_clear_cost:
            m = self.fixture_clear_margin
            gap = self.fixture_features()[:, 3::4].amin(1)*.1
            shortfall = ((m - gap).clamp(min=0) / m).clamp(max=2.)
            reward = reward - self.REWARD_MAX * self.fixture_clear_cost / self.control_freq * shortfall.square()
        return reward


class TCPActionWrapper(gym.Wrapper):
    """Map six normalized TCP commands to existing streaming joint commands."""
    def __init__(self, env, **adapter_kwargs):
        super().__init__(env)
        from toilet_seat_rl.tcp_control import TCPActionAdapter
        adapter_type = TCPActionAdapter
        if adapter_kwargs.pop('nullspace_action', False):
            from toilet_seat_rl.tcp_nullspace import TCPNullspaceActionAdapter
            adapter_type = TCPNullspaceActionAdapter
        self.adapter = adapter_type.from_env(env, **adapter_kwargs)
        n = env.unwrapped.num_envs
        self.single_action_space = gym.spaces.Box(-1., 1., shape=(self.adapter.action_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., shape=(n, self.adapter.action_dim), dtype=np.float32)

    def step(self, action):
        joint_action = self.adapter.delta_action(self.unwrapped.agent.robot.qpos, action)
        return self.env.step(joint_action)
