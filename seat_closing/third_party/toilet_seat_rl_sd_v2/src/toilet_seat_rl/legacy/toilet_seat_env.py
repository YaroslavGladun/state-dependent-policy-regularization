"""
ToiletSeatUp-v1: a fixed jinx2 (xArm7 + SprayerBlower) lifts a hinged toilet seat with the tool's blade until it tips past
its balance point and comes to rest against the tank, then lets go.

World = toilet frame of toilet_to_blend.py (origin front-bottom-centre, X toward the robot, Y left, Z up). The toilet
(static triangle-mesh body, hinge posts, seat articulation) never moves; the robot base is randomised around its demo
placement (1.23 m in front of the seat hinge, facing the toilet), so every observation is given in the robot root frame.

    success  seat >= rest - 2.5 deg, |omega| < 0.15 rad/s, blade not touching the seat, for HOLD_STEPS control steps
    fail     any robot contact other than blade <-> seat (toilet body, hinge posts, wall, floor, the robot itself),
             checked after every physics substep
The seat does not collide with the toilet (GPU PhysX speculative contacts pin a closed seat against the rim mesh); its
joint limits are the rim (0) and the first tank contact (95.5 deg).

Toilets (multi-toilet, 2026-10-22): every parallel env gets its own toilet from the library assets/toilets/<id>/
(meta.json + meshes, see scripts/toilet_library/ and notes/toilet_library.md), built with scene_idxs and merged into one
Actor / Articulation view. `toilets` = None (the v1-v8 toilet t41911 in every env), a split name from
assets/toilets/split.json ('train', 'heldout', 'all', 'parametric_train', ...), or an explicit list of ids. Env i gets
toilets[i % len]. All thresholds (rest / balance angle), the reward's hook points and the seat box come from each
toilet's meta.json; with toilet_obs=True the privileged state also gets toilet keypoints (appended after the v8 layout,
so a v8 checkpoint can be widened with zero weights).

Assets: assets/jinx2_arm (URDF + SRDF, blade = link tool_blade, frame link blade_tip), assets/toilets/<id> (body, posts,
seat parts, meta.json).
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
import sapien
import torch

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import PDEEPoseControllerConfig, PDJointPosControllerConfig, deepcopy_dict
from mani_skill.agents.registration import register_agent
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building.ground import build_ground
from mani_skill.utils.geometry.rotation_conversions import quaternion_apply, quaternion_to_matrix
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.articulation import Articulation
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SceneConfig, SimConfig

from arm_stream import StreamJointPosControllerConfig

PROJECT = Path(__file__).resolve().parents[3]
ARM_URDF = PROJECT / 'assets/jinx2_arm/jinx2_arm.urdf'
TOILET = PROJECT / 'assets/toilet'
TOILET_LIB = PROJECT / 'assets/toilets'
LEGACY_TOILET = 't41911'
DEG = math.pi / 180

# --- robot (bcr_core) -------------------------------------------------------------------------------------------------
ARM_JOINTS = [f'joint{i}' for i in range(1, 8)]
EFFORT = [50.0, 50.0, 30.0, 30.0, 30.0, 20.0, 18.0]                       # URDF effort (j7: real safety 18 N m)
START_STATES = {                                                             # bcr_core SeatUp observe states, deg
    'main': [-185.4, 4.6, -192.9, 95.9, -0.7, 100.0, 72.0],
    'right': [-118.6, -35.8, -295.5, 97.4, 33.1, 109.4, 44.7],
    'left': [-108.2, 24.5, -215.4, 69.9, -14.5, 87.1, 130.4],
}
SEAT_DISTANCE_FROM_TOILET = 1.23                                             # robot root this far in front of the hinge
BLADE_FACE_SU = (0.0, -0.0035, 0.0)                                         # blade -y face at the tip, blade_tip frame
# the robot's streaming step guard (bcr_robot joint_streaming_step.hh, JointStreamingStepGuard): from the arm state when
# a goal starts to the policy's target, no joint further than 0.05 + 1e-3 rad, the blade tip not faster than 0.20 m/s
# over 1/15 s, the target tip inside the SeatUp box (base_platform_base_link); any violation ends the robot's task
STEP_GUARD_DEFAULTS = dict(joint=0.051, tip_speed=0.20, box_min=(0.45, -0.70, 0.20), box_max=(1.50, 0.70, 1.10))
BASE_FOOTPRINT = ((-0.335, 0.44), (-0.212, 0.212))   # base_platform_base_link collision boxes, root frame x / y, m

# --- stall: side partitions + open door leaf + robot placement, from the VMP2 SeatUp tasks ---------------------------
# ~/.bcr_ws/sync/planning_data/Somatic/VMP2 (95 SeatUp tasks at 21 toilets, notes/vmp2_stalls.md). Toilet frame: +x
# towards the robot, so the robot's right is toilet +y. Partition / door distances are from the toilet axis (y = 0).
STALL_DEFAULTS = dict(
    base_dist=(1.15, 1.31),                   # robot root in front of the hinge (VMP2 1.15-1.31, median 1.22)
    base_lateral=(-0.05, 0.17),               # robot root along toilet +y (VMP2 -0.04..+0.17)
    base_yaw_deg=10.0, base_yaw_wide_deg=15.0, base_yaw_wide_p=0.2,   # heading off the toilet axis (VMP2 up to 15)
    wall_right=(0.34, 0.55), wall_left=(0.36, 0.53),                  # side partitions (VMP2 0.35-0.54 / 0.365-0.52)
    front_from_base=(-0.08, 0.15),            # stall front (partition / door front edge) - robot root x
    wall_bottom=(0.0, 0.30),                  # partition bottom above the floor (VMP2 0.17-0.30; 0 = a room wall)
    door_p=0.67, door_lateral=(0.17, 0.41), door_bottom=(0.13, 0.36),  # open leaf along one side (VMP2 14 of 21)
    corner_p=0.10,                            # Stall6L: robot at an angle beside a far wall, mirrored half the time
    corner_dist=(0.98, 1.15), corner_lateral=(0.33, 0.45), corner_yaw_deg=(24.0, 38.0),
    corner_near_wall=(0.40, 0.50), corner_far_wall=(0.90, 1.20),
    clearance=0.03,                           # partitions and the door keep this gap to the robot base footprint
)
STALL_WALL_SIZE = (2.2, 0.03, 1.8)            # partition length (x), thickness (y), height (z), m
STALL_DOOR_SIZE = (0.6, 0.04, 1.5)            # door leaf

# --- legacy toilet t41911 (assets/toilet/meta.json); per-env values come from assets/toilets/<id>/meta.json ----------
HINGE = (-0.40418, 0.0, 0.38829)
BASE_X = HINGE[0] + SEAT_DISTANCE_FROM_TOILET
THETA_REST = 95.5 * DEG                       # seat against the tank (joint upper limit = first tank contact)
THETA_BALANCE = 89.88 * DEG                   # past this the seat falls onto the tank by itself
THETA_TIP = THETA_BALANCE + 3.0 * DEG
THETA_SUCCESS = THETA_REST - 2.5 * DEG
SEAT_BOX = ((-0.010, 0.4142), (-0.1844, 0.1843), (-0.0102, 0.0117))      # seat-local bounding box (x, y, z ranges)
WALL_X = -0.656                               # tiled wall right behind the tank (toilet back at x = -0.651)
# front edge of the seat (seat-local, closed): x of the front by y, from meta.json front_x_by_y (+ linear interp.)
_EDGE_Y = np.linspace(-0.07, 0.07, 9)
_EDGE_X = np.interp(np.abs(_EDGE_Y), [0.0, 0.05, 0.10], [0.4142, 0.4074, 0.3845])
EDGE_LOCAL = np.stack([_EDGE_X, _EDGE_Y, np.full_like(_EDGE_Y, -0.0102)], 1)            # underside of the front edge
HOOK_LOCAL = EDGE_LOCAL + np.array([-0.006, 0.0, -0.006])                                 # just under the lip
STOP_KINDS = ('tank', 'pipe', 'wall', 'hinge')          # what the raised seat rests on (hinge = its own end stop)
Q_AXIS = [math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)]   # joint frame x -> toilet -y


def toilet_split(name):
    """Toilet ids for a split name of assets/toilets/split.json, or a list / comma string of ids."""
    if name is None:
        return [LEGACY_TOILET]
    if isinstance(name, (list, tuple)):
        return list(name)
    sp = TOILET_LIB / 'split.json'
    splits = json.loads(sp.read_text()) if sp.exists() else {}
    if name in splits:
        return list(splits[name])
    if name == 'all':
        return sorted(p.name for p in TOILET_LIB.iterdir() if (p / 'meta.json').exists())
    return [t for t in name.split(',') if t]


def load_toilet_meta(tid):
    d = TOILET_LIB / tid
    m = json.loads((d / 'meta.json').read_text())
    m['_dir'] = d
    return m


@register_agent()
class Jinx2SprayerArm(BaseAgent):
    """jinx2 platform (static) + xArm7 + gripper (fingers fixed on the handle) + SprayerBlower; tool_blade is its own
    link so its contacts can be told apart from the rest of the tool."""
    uid = 'jinx2_sprayer_arm'
    urdf_path = str(ARM_URDF)
    fix_root_link = True
    disable_self_collisions = False               # the SRDF next to the URDF filters the rigid, always-touching pairs
    # ManiSkill's URDF config parser creates a temporary PhysxMaterial, copies
    # its coefficients into the loader, then destroys it. Reusing that material
    # slot before gpu_init gives zero friction on SAPIEN 3.0.3. Apply the same
    # properties directly and retain the material for the agent's lifetime.
    urdf_config = None
    keyframes = dict(seatup_main=Keyframe(qpos=np.deg2rad(START_STATES['main']),
                                          pose=sapien.Pose([BASE_X, 0, 0], [0, 0, 0, 1])))
    stiffness, damping = 1e4, 300.0
    delta = 0.05                                  # rad per control step (15 Hz -> 0.75 rad/s), real-demo p99.5
    _next_stream_cfg = None                       # set by ToiletSeatUpEnv._load_agent around construction

    def __init__(self, *args, **kwargs):
        self._stream_cfg = type(self)._next_stream_cfg      # arm_stream dict or None, fixed for this agent's lifetime
        super().__init__(*args, **kwargs)

    def _after_loading_articulation(self):
        super()._after_loading_articulation()
        self._blade_material = sapien.physx.PhysxMaterial(.6, .5, 0.)
        for body in self.robot.links_map['tool_blade']._objs:
            for shape in body.collision_shapes:
                shape.set_physical_material(self._blade_material)
                shape.set_patch_radius(.005)
                shape.set_min_patch_radius(.002)

    @property
    def _controller_configs(self):
        kw = dict(stiffness=self.stiffness, damping=self.damping, force_limit=EFFORT, friction=0.0)
        sc = getattr(self, '_stream_cfg', None)
        # arm_stream: same mode NAME (the robot loader requires 'pd_joint_delta_pos'), real-arm streaming emulation
        delta_cfg = StreamJointPosControllerConfig(ARM_JOINTS, -self.delta, self.delta, use_delta=True, **kw, **{
            k: tuple(v) if isinstance(v, list) else v for k, v in sc.items()}) if sc else \
            PDJointPosControllerConfig(ARM_JOINTS, -self.delta, self.delta, use_delta=True, interpolate=True, **kw)
        return deepcopy_dict(dict(
            pd_joint_delta_pos=dict(arm=delta_cfg),
            pd_joint_target_delta_pos=dict(arm=PDJointPosControllerConfig(
                ARM_JOINTS, -self.delta, self.delta, use_delta=True, use_target=True, interpolate=True, **kw)),
            pd_joint_pos=dict(arm=PDJointPosControllerConfig(ARM_JOINTS, None, None, normalize_action=False, **kw)),
            pd_ee_delta_pose=dict(arm=PDEEPoseControllerConfig(
                ARM_JOINTS, pos_lower=-0.01, pos_upper=0.01, rot_lower=-0.03, rot_upper=0.03, ee_link='blade_tip',
                urdf_path=self.urdf_path, frame='root_translation:root_aligned_body_rotation', **kw)),
        ))

    def before_simulation_step(self):
        # ManiSkill 3.0.1 bug: interpolating controllers write a new drive target every substep, but on the GPU nothing
        # pushes it to PhysX (BaseEnv applies targets only once, after set_action) -> the arm drives to the stale
        # buffer (all zeros). Push the interpolated targets ourselves.
        super().before_simulation_step()
        if self.scene.gpu_sim_enabled and getattr(self.controller, 'sets_target_qpos', True):
            self.scene.px.gpu_apply_articulation_target_position()

    def _after_init(self):
        lm = self.robot.links_map
        self.tip = lm['blade_tip']
        self.blade = lm['tool_blade']
        self.camera_link = lm['arm_color_camera']


class PairForces:
    """One batched GPU contact query for P (Actor|Link, Actor|Link) pairs -> forces (N, P, 3)."""

    def __init__(self, scene, pairs):
        self.scene, self.P = scene, len(pairs)
        body_pairs = [(x, y) for a, b in pairs for x, y in zip(a._bodies, b._bodies)]   # pair-major, env-minor
        self.q = scene.px.gpu_create_contact_pair_impulse_query(body_pairs)

    def __call__(self):
        self.scene.px.gpu_query_contact_pair_impulses(self.q)
        imp = self.q.cuda_impulses.torch().clone().reshape(self.P, -1, 3)
        return imp.transpose(0, 1) / self.scene.px.timestep


@register_env('ToiletSeatUp-v1', max_episode_steps=200)
class ToiletSeatUpEnv(BaseEnv):
    SUPPORTED_ROBOTS = ['jinx2_sprayer_arm']
    SUPPORTED_REWARD_MODES = ('normalized_dense', 'dense', 'sparse', 'none')
    HOLD_STEPS = 15                       # 1 s at 15 Hz
    CONTACT_EPS = 0.5                     # N: a contact force above this counts as a touch
    REWARD_MAX = 10.0
    NO_NORM_KEYS = ('tip_rot6', 'toilet_dir', 'seat', 'blade_force', 'seat_torque', 'stop_kind', 'lag')   # bounded, O(1)

    def __init__(self, *args, robot_uids='jinx2_sprayer_arm', qpos_noise=0.05, base_xy_noise=0.05,
                 base_yaw_noise=10.0, start_states=("main",), terminate_on_contact=True, seat_damping=None,
                 seat_toilet_collision=False, arm_camera=False, camera_size=(640, 480),
                 tip_speed_limit=0.3, tip_speed_weight=2.0, force_limit=40.0, force_weight=1.0, success_retreat=0.0,
                 tip_speed_cap=None, visual_dr=False, perc_noise=0.0, hook_side=None, hook_min_gap=0.015, toilets=None, toilet_obs=False, toilet_shuffle_seed=None,
                 stop_push_weight=0.0, omega_limit=1.5, omega_weight=0.5, self_clear_weight=0.0,
                 self_clear_margin=0.05, stall=False, stall_obs=False, stall_clear_weight=0.0,
                 stall_clear_margin=0.06, room_rule=None, arm_stream=None, qvel_obs='sim', lag_obs=False,
                 step_guard=None, **kwargs):
        self.qpos_noise = qpos_noise
        self.base_xy_noise = base_xy_noise
        self.base_yaw_noise = base_yaw_noise * DEG
        self.start_states = list(start_states)
        self.terminate_on_contact = terminate_on_contact
        self.seat_damping = seat_damping
        self.seat_toilet_collision = seat_toilet_collision
        self.tip_speed_limit, self.tip_speed_weight = tip_speed_limit, tip_speed_weight     # m/s, reward per m/s over
        self.force_limit, self.force_weight = force_limit, force_weight                     # N on the seat
        self.success_retreat = success_retreat        # m: success also needs the tool this far from the seat
        self.tip_speed_cap = tip_speed_cap            # m/s: Cartesian speed limiter on the commanded blade-tip motion
        self.stop_push_weight = stop_push_weight      # penalty for blade force while the seat is at its stop (no
                                                      # ramming the seat into the pipe / wall / hinge stop); 0 = v8
        self.omega_limit, self.omega_weight = omega_limit, omega_weight   # seat slam penalty (v8: 1.5 rad/s, 0.5)
        self.self_clear_weight, self.self_clear_margin = self_clear_weight, self_clear_margin
        self._sc_geom = None                          # arm-vs-platform clearance proxy (see _platform_clearance)
        self._tip_chain = None
        self.hook_side = hook_side                    # 'plus': hook only toilet +y (U seats: the +y arm tip's outer
        self.hook_min_gap = hook_min_gap              # points, >= hook_min_gap from the gap edge) -> imitable hooks
        # 'outer': either seat half, outer points only (nearest wins). 'by_room' (stall only): per episode the half whose
        # side has the room, from the partitions (and with use_door the door leaf) and the robot's lateral offset:
        #   m+ = room_right - (need_plus[0] + need_plus[1] * (lat - lat0)),  m- = room_left - (need_minus[0] + need_minus[1] * (lat - lat0))
        #   +y if m+ >= 0 or m+ >= m-, else -y; within `band` of the +y threshold (and m- >= 0) both halves are allowed
        #   (nearest wins, so the teacher follows a student that committed to either); p_random: that share of the
        #   episodes where both fit gets a random half (both hooks keep being trained). The left start keeps -y.
        self.room_rule = {**dict(need_plus=(0.45, 0.38), need_minus=(0.285, -0.5), lat0=0.06, use_door=False, band=0.02,
                                 p_random=0.0), **(room_rule or {})}
        self.perc_noise = perc_noise                  # m: per-episode error of the privileged toilet geometry (a
                                                      # teacher that tolerates what a camera-based student can estimate)
        self.visual_dr = visual_dr                    # randomise colours / lighting per episode (vision training)
        self._dr = None
        self.track_substeps = False                   # analysis only: max |seat omega| over physics substeps
        self.penalty_scale = 1.0                      # curriculum knob (train_ppo --penalty-ramp): scales the realism
                                                      # penalties and the retreat requirement
        self.toilet_ids = toilet_split(toilets)       # library ids; env i gets toilet_ids[i % len] (see _load_scene)
        self.toilet_obs = toilet_obs                  # privileged toilet keypoints in the state obs (appended)
        self.toilet_shuffle_seed = toilet_shuffle_seed
        self.arm_camera = arm_camera
        self.camera_size = camera_size
        self._contacts = None
        # stall: True or a dict over STALL_DEFAULTS. Replaces the base placement noise with the VMP2 placement and adds
        # side partitions and an open door leaf, which the robot must not touch (forbidden contacts like any other).
        self.stall = None if not stall else {**STALL_DEFAULTS, **(stall if isinstance(stall, dict) else {})}
        self.stall_obs = stall_obs                    # privileged partition / door geometry in the state obs (appended)
        self.stall_clear_weight, self.stall_clear_margin = stall_clear_weight, stall_clear_margin
        # real-arm lag (arm_stream.py): None = training controller; dict over StreamJointPosControllerConfig fields, e.g.
        # {"randomize": true, "goal_delay_range": [2, 3], "act_delay_range": [0.5, 1.5], "lag_T1_range": [0.035, 0.055],
        #  "gain_range": [0.85, 1.1], "nolag_p": 0.1}
        self.arm_stream = dict(arm_stream) if arm_stream else None
        assert qvel_obs in ('sim', 'diff')
        self.qvel_obs = qvel_obs                      # 'diff': obs qvel = (q_k - q_k-1) * 15, what the robot reports
        self.lag_obs = lag_obs                        # privileged 'lag' (14): T_k-1 - q, drive target - q (/0.05)
        self._q_prev_step = None
        # step_guard (needs arm_stream): True or a dict over STEP_GUARD_DEFAULTS; a step the robot's guard would reject
        # is a failure (info['guard_violation']), like a forbidden contact
        assert not step_guard or arm_stream, 'step_guard emulates the streaming guard: it needs arm_stream'
        self.step_guard = None if not step_guard else {**STEP_GUARD_DEFAULTS, **(step_guard if isinstance(step_guard, dict) else {})}
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ------------------------------------------------------------------------------------------------------------------
    # configuration
    # ------------------------------------------------------------------------------------------------------------------
    @property
    def _default_sim_config(self):
        return SimConfig(
            sim_freq=120, control_freq=15, spacing=6,
            gpu_memory_config=GPUMemoryConfig(max_rigid_contact_count=2 ** 22, max_rigid_patch_count=2 ** 20,
                                              found_lost_pairs_capacity=2 ** 26, temp_buffer_capacity=2 ** 25,
                                              collision_stack_size=2 ** 29),
            scene_config=SceneConfig(contact_offset=0.01, solver_position_iterations=15, solver_velocity_iterations=1),
        )

    @property
    def _default_sensor_configs(self):
        if not self.arm_camera:
            return []
        w, h = self.camera_size
        sx, sy = w / 640.0, h / 480.0       # 640x480 LeRobot stream: OpenCV K + 0.5 px (SAPIEN pixel-centre convention)
        K = np.array([[604.713 * sx, 0, (325.293 + 0.5) * sx], [0, 604.787 * sy, (244.753 + 0.5) * sy], [0, 0, 1]])
        return [CameraConfig('arm_realsense', pose=sapien.Pose([0, 0, 0], [0.5, 0.5, -0.5, 0.5]), width=w, height=h,
                             intrinsic=K, near=0.01, far=6.0, mount=self.agent.camera_link)]

    @property
    def _default_human_render_camera_configs(self):
        return [CameraConfig('side', pose=sapien_utils.look_at([-0.10, 1.45, 0.95], [-0.15, 0.0, 0.55]),
                             width=480, height=400, fov=0.95, near=0.01, far=10),
                CameraConfig('persp', pose=sapien_utils.look_at([0.45, -0.95, 1.55], [-0.20, 0.05, 0.50]),
                             width=480, height=400, fov=0.95, near=0.01, far=10)]

    def _load_agent(self, options):
        Jinx2SprayerArm._next_stream_cfg = self.arm_stream
        try:
            super()._load_agent(options, sapien.Pose([BASE_X, 0, 0], [0, 0, 0, 1]))
        finally:
            Jinx2SprayerArm._next_stream_cfg = None

    def _arm_ctrl(self):
        c = self.agent.controller
        return c.controllers['arm'] if hasattr(c, 'controllers') else c

    def _get_obs_agent(self):
        obs = super()._get_obs_agent()
        if self.qvel_obs == 'diff' and self._q_prev_step is not None:
            obs['qvel'] = (obs['qpos'] - self._q_prev_step) * self.control_freq
        return obs

    def _env_toilets(self):
        """Toilet id of every parallel env (fixed until the next reconfigure)."""
        ids = list(self.toilet_ids)
        if self.toilet_shuffle_seed is not None:
            ids = [ids[i] for i in np.random.default_rng(self.toilet_shuffle_seed).permutation(len(ids))]
        return [ids[i % len(ids)] for i in range(self.num_envs)]

    def _build_seat(self, m, i):
        """Seat articulation of toilet meta `m` in sub-scene i: fixed root at the toilet origin, revolute hinge about -Y
        through the hinge point, seat link frame = seat-local frame, convex parts, mass / inertia from meta."""
        d = m['_dir']
        ab = self.scene.create_articulation_builder()
        ab.set_scene_idxs([i])
        root = ab.create_link_builder()
        root.set_name('toilet_root')
        seat = ab.create_link_builder(root)
        seat.set_name('seat')
        seat.set_joint_name('seat_hinge')
        rest = math.radians(m['hinge']['theta_rest_deg'])
        seat.set_joint_properties('revolute', limits=[[0.0, rest]],
                                  pose_in_parent=sapien.Pose(m['hinge']['position_toilet'], Q_AXIS),
                                  pose_in_child=sapien.Pose([0, 0, 0], Q_AXIS))
        for f in m['files']['seat_collision']:
            seat.add_convex_collision_from_file(str(d / f))
        seat.add_visual_from_file(str(d / m['files']['seat_visual']))
        sm = m['seat']
        I = np.asarray(sm['inertia_at_com'], float)
        w, V = np.linalg.eigh(0.5 * (I + I.T))
        if np.linalg.det(V) < 0:
            V[:, 0] *= -1
        q = Rot.from_matrix(V).as_quat()                      # xyzw
        seat.set_mass_and_inertia(float(sm['mass_kg']), sapien.Pose(sm['com_local'], [q[3], q[0], q[1], q[2]]),
                                  np.maximum(w, 1e-6).tolist())
        ab.initial_pose = sapien.Pose()
        art = ab.build(name=f'toilet_seat_{i}', fix_root_link=True)
        dyn = m['dynamics']
        j = art.active_joints[0]
        j.set_friction(float(dyn['joint_friction']))          # must be before GPU init (URDF / builder value ignored)
        damp = float(dyn['damping']) if self.seat_damping is None else float(self.seat_damping)
        j.set_drive_properties(0.0, damp)              # soft-close (closing only) is switched in _apply_soft_close
        return art

    def _load_scene(self, options):
        self.ground = build_ground(self.scene)
        self.env_toilets = self._env_toilets()
        metas = {t: load_toilet_meta(t) for t in sorted(set(self.env_toilets))}
        self.toilet_meta = [metas[t] for t in self.env_toilets]
        bodies, posts, walls, seats = [], [], [], []
        wall_mat = sapien.render.RenderMaterial(base_color=[0.86, 0.87, 0.85, 1])
        for i, m in enumerate(self.toilet_meta):
            d, f = m['_dir'], m['files']
            b = self.scene.create_actor_builder()
            b.add_nonconvex_collision_from_file(str(d / f['body_collision']))
            b.add_visual_from_file(str(d / f['body_visual']))
            b.initial_pose = sapien.Pose()
            b.set_scene_idxs([i])
            bodies.append(b.build_static(name=f'toilet_body_{i}'))
            b = self.scene.create_actor_builder()
            b.add_multiple_convex_collisions_from_file(str(d / f['hinge_collision']), decomposition='none')
            b.add_visual_from_file(str(d / f['hinge_visual']))
            b.initial_pose = sapien.Pose()
            b.set_scene_idxs([i])
            posts.append(b.build_static(name=f'toilet_hinge_posts_{i}'))
            b = self.scene.create_actor_builder()
            b.add_box_collision(half_size=[0.05, 1.5, 1.25])
            b.add_box_visual(half_size=[0.05, 1.5, 1.25], material=wall_mat)
            b.initial_pose = sapien.Pose([float(m['geometry']['wall_x']) - 0.05, 0, 1.25])
            b.set_scene_idxs([i])
            walls.append(b.build_static(name=f'wall_{i}'))
            seats.append(self._build_seat(m, i))
        self.toilet_body = Actor.merge(bodies, name='toilet_body')
        self.hinge_posts = Actor.merge(posts, name='toilet_hinge_posts')
        self.wall = Actor.merge(walls, name='wall')
        if self.stall is not None:
            # kinematic, posed per episode in _place_stall; parked under the floor until then
            parts = {}
            for name, size in (('stall_right', STALL_WALL_SIZE), ('stall_left', STALL_WALL_SIZE),
                               ('stall_door', STALL_DOOR_SIZE)):
                half = [s / 2 for s in size]
                built = []
                for i in range(self.num_envs):
                    b = self.scene.create_actor_builder()
                    b.add_box_collision(half_size=half)
                    b.add_box_visual(half_size=half, material=wall_mat)
                    b.initial_pose = sapien.Pose([-3.0, 0, -3.0])
                    b.set_scene_idxs([i])
                    built.append(b.build_kinematic(name=f'{name}_{i}'))
                parts[name] = Actor.merge(built, name=name)
            self.stall_right, self.stall_left, self.stall_door = parts['stall_right'], parts['stall_left'], parts['stall_door']
        self.seat_art = Articulation.merge(seats, name='toilet_seat', merge_links=True)
        self.seat_link = self.seat_art.links_map['seat']
        if not self.seat_toilet_collision:
            # GPU PhysX: the closed seat 0.3 mm above the rim triangle mesh is held down by speculative contacts (a slow
            # push cannot open it on physx_cuda, it does on physx_cpu). The seat is a 1-DoF hinge whose joint limits
            # already are the rim (0) and the rest stop (tank / pipe / wall / hinge, first contact of an FCL sweep), so
            # seat <-> toilet and seat <-> wall collisions are filtered (shared group-2 bit); the robot still collides
            # with all of them.
            for a in (self.toilet_body, self.hinge_posts, self.wall, self.seat_link):
                a.set_collision_group_bit(group=2, bit_idx=25, bit=1)
        for i in range(self.num_envs):
            for name, n in (('body', len(self.toilet_body._bodies[i].collision_shapes)),
                            ('seat', len(self.seat_link._objs[i].collision_shapes))):
                assert n > 0, f'toilet {self.env_toilets[i]} {name} has no collision shapes (mesh cooking failed?)'

    def _toilet_tensors(self):
        """Per-env toilet constants (N, ...) from the metas."""
        M = self.toilet_meta
        t = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=self.device)
        K = max(len(m['seat']['hook_local']) for m in M)
        pad = lambda a: np.concatenate([np.asarray(a, float), np.repeat(np.asarray(a, float)[-1:], K - len(a), 0)])
        self._hinge = t([m['hinge']['position_toilet'] for m in M])
        self._theta_rest = t([math.radians(m['hinge']['theta_rest_deg']) for m in M])
        self._theta_balance = t([math.radians(m['hinge']['theta_balance_deg']) for m in M])
        self._theta_tip = self._theta_balance + 3.0 * DEG
        self._theta_success = self._theta_rest - 2.5 * DEG
        self._edge_local = t([pad(m['seat']['front_edge_local']) for m in M])                 # (N, K, 3)
        self._hook_local = t([pad(m['seat']['hook_local']) for m in M])
        def side_mask(sign):
            ok = torch.ones(self._hook_local.shape[:2], dtype=torch.bool, device=self.device)
            for i, m in enumerate(M):
                y = self._hook_local[i, :, 1] * sign
                if m['seat'].get('open_front'):
                    o = (y > 0) & (y.abs() - float(m['seat']['gap_half_width']) >= self.hook_min_gap)
                else:
                    o = y > 0.01
                ok[i] = o if bool(o.any()) else torch.ones_like(o)
            return ok
        all_ok = torch.ones(self._hook_local.shape[:2], dtype=torch.bool, device=self.device)
        self._hook_ok_plus = side_mask(1.0) if self.hook_side in ('plus', 'by_start', 'by_room', 'outer') else all_ok
        self._hook_ok_minus = side_mask(-1.0) if self.hook_side in ('by_start', 'by_room', 'outer') else self._hook_ok_plus
        self._hook_ok_both = self._hook_ok_plus | self._hook_ok_minus
        if self.hook_side == 'outer':
            self._hook_ok_plus = self._hook_ok_minus = self._hook_ok_both
        self._hook_side_ep = torch.ones(len(M), device=self.device)       # +1 / -1 / 0 (both), for analysis
        self._hook_ok = self._hook_ok_plus.clone()                                            # (N, K), per episode
        self._start_left = torch.zeros(len(M), dtype=torch.bool, device=self.device)
        box = t([m['seat']['box_local'] for m in M])                                          # (N, 3, 2)
        self._box_lo, self._box_hi = box[..., 0], box[..., 1]
        # privileged toilet features (static per env)
        geo = []
        stop_pt, stop_kind, obst, wall = [], [], [], []
        for m in M:
            s, g, h, dy = m['seat'], m['geometry'], m['hinge'], m['dynamics']
            hinge = np.asarray(h['position_toilet'], float)
            geo.append([s['front_x_local'], s['underside_z_local'], s['thickness'], s['half_width'],
                        float(s['open_front']), s['gap_half_width'], s['mass_kg'] / 1.5,
                        math.radians(h['theta_rest_deg']), math.radians(h['theta_balance_deg']),
                        float(np.min(g['lip_overhang_m'])), s.get('bumper_h', 0.0),
                        dy['joint_friction'] * 50, dy['damping'] * 10, dy.get('soft_close_damping', 0.0) / 8])
            kind = m['labels']['rest_stop']
            reason = h.get('rest_reason', '')
            k = m['labels'].get('rest_contact') or \
                ('hinge' if (kind == 'self_sustaining' or reason in ('hinge_stop', 'self_sustaining')) else kind)
            stop_kind.append([float(k == c) for c in STOP_KINDS])
            sp = g.get('stop_point_toilet')
            stop_pt.append(sp if sp is not None else [g['wall_x'], 0.0, hinge[2] + 0.4])
            ob = g.get('obstacle')
            obst.append([ob['front_x'], 0.0, ob['top_z']] if ob else [g['wall_x'], 0.0, hinge[2] + 0.3])
            wall.append([g['wall_x'], 0.0, hinge[2]])
        self._toilet_geo = t(geo)
        self._stop_pt, self._stop_kind, self._obst_pt, self._wall_pt = t(stop_pt), t(stop_kind), t(obst), t(wall)
        sc = [float(m['dynamics'].get('soft_close_damping', 0.0)) for m in M]
        dmp = [float(m['dynamics']['damping'] if self.seat_damping is None else self.seat_damping) for m in M]
        self._sc_env = [i for i in range(len(M)) if sc[i] > 0]          # one-way damping (see _apply_soft_close)
        self._sc_env_t = torch.tensor(self._sc_env, device=self.device, dtype=torch.long)
        self._sc_d = [dmp[i] for i in self._sc_env]
        self._sc_D = [dmp[i] + sc[i] for i in self._sc_env]
        self._sc_closing = np.zeros(len(self._sc_env), bool)
        self._labels = [m['labels'] for m in M]

    def _after_reconfigure(self, options):
        self._contacts = None             # contact queries are (re)built lazily after GPU init
        self._dr = None
        self._toilet_tensors()
        self._face_offset = torch.tensor(BLADE_FACE_SU, device=self.device, dtype=torch.float32)
        z = lambda: torch.zeros(self.num_envs, device=self.device)
        self._bad_force, self._seat_force, self._streak, self._n_sub = z(), z(), z(), 0
        self._seat_fvec = torch.zeros(self.num_envs, 3, device=self.device)   # mean force of the seat on the blade
        self._omega_sub = torch.zeros(self.num_envs, device=self.device)        # max |seat omega| in the control step
        self._prev_action = torch.zeros(self.num_envs, len(ARM_JOINTS), device=self.device)
        self._in_step = False
        if self.stall is not None:        # toilet-frame boxes of the +y partition, the -y partition and the door leaf
            self._stall_lo = torch.zeros(self.num_envs, 3, 3, device=self.device)
            self._stall_hi = torch.zeros(self.num_envs, 3, 3, device=self.device)
            self._stall_on = torch.zeros(self.num_envs, 3, dtype=torch.bool, device=self.device)

    def _apply_soft_close(self):
        """Soft-close hinges damp only the closing motion: the seat drive damping is d while the seat opens (or is at
        rest) and d + c_sc while it closes, switched from the latest seat velocity after every physics substep (with
        a small hysteresis). The drive stays implicit with a zero velocity target. (A lagged velocity target
        v_t = frac * omega_prev, the first version, acted like an extra inertia c_sc * dt while opening.)"""
        if not self._sc_env:
            return
        if self.gpu_sim_enabled:
            self.scene.px.gpu_fetch_articulation_qvel()
        om = self.seat_art.qvel[self._sc_env_t, 0].cpu().numpy()
        closing = np.where(om < -0.01, True, np.where(om > 0.01, False, self._sc_closing))
        joint = self.seat_art.active_joints[0]
        for k in np.nonzero(closing != self._sc_closing)[0]:
            joint._objs[self._sc_env[k]].set_drive_properties(0.0, self._sc_D[k] if closing[k] else self._sc_d[k])
        self._sc_closing = closing

    # ------------------------------------------------------------------------------------------------------------------
    # arm <-> robot platform clearance (shaping only): the elbow / forearm can swing back into the platform front
    # while lifting (the dominant failure of the multi-toilet policies). Spheres around the collision primitives of
    # link3 .. tool vs the axis-aligned boxes of the platform's collision primitives, all in the root (platform) frame.
    # ------------------------------------------------------------------------------------------------------------------
    def _build_clearance_geom(self):
        import xml.etree.ElementTree as ET
        root = ET.parse(ARM_URDF).getroot()
        rpy_m = lambda rpy: Rot.from_euler('xyz', rpy).as_matrix()
        boxes, spheres = [], {}
        arm = ['link3', 'link4', 'link5', 'link6', 'link7', 'gripper', 'arm_camera_body', 'tool_body', 'tool_blade']
        for l in root.findall('link'):
            n = l.get('name')
            if n != 'base_platform_base_link' and n not in arm:
                continue
            for c in l.findall('collision'):
                o = c.find('origin')
                xyz = np.array([float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()])
                R = rpy_m([float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()])
                g = c.find('geometry')[0]
                if g.tag == 'box':
                    h = np.array([float(v) for v in g.get('size').split()]) / 2
                    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
                    pts, rad = corners @ R.T + xyz, None
                elif g.tag == 'cylinder':
                    rr, L = float(g.get('radius')), float(g.get('length'))
                    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
                    ring = np.stack([rr * np.cos(a), rr * np.sin(a), np.zeros(8)], 1)
                    pts = np.concatenate([ring + [0, 0, -L / 2], ring + [0, 0, L / 2]]) @ R.T + xyz
                    rad = rr
                else:
                    continue
                if n == 'base_platform_base_link':
                    boxes.append(np.stack([pts.min(0), pts.max(0)]))
                else:
                    # sphere(s) covering the primitive: centre + half extent of its longest axis split in 2 spheres
                    lo, hi = pts.min(0), pts.max(0)
                    ext = hi - lo
                    k = int(np.argmax(ext))
                    r_s = float(np.sqrt(np.sum(np.delete(ext, k) ** 2)) / 2)
                    for f in (0.25, 0.75):
                        cc = lo + ext / 2
                        cc[k] = lo[k] + f * ext[k]
                        spheres.setdefault(n, []).append((cc, max(r_s, ext[k] / 4)))
        t = lambda x: torch.tensor(np.asarray(x, np.float32), device=self.device)
        names = [n for n in arm if n in spheres]
        self._sc_geom = dict(boxes=t(boxes), names=names, links=[self.agent.robot.links_map[n] for n in names],
                             centres=[t([c for c, _ in spheres[n]]) for n in names],
                             radii=t(np.concatenate([[r for _, r in spheres[n]] for n in names])))

    def _platform_clearance(self):
        """-> (N,) smallest clearance (m) between the arm spheres and the platform boxes (shaping proxy, ~cm accurate)."""
        if self._sc_geom is None:
            self._build_clearance_geom()
        G = self._sc_geom
        root_inv = self.agent.robot.root.pose.inv()
        P = []
        for link, cen in zip(G['links'], G['centres']):
            lp = root_inv * link.pose                                               # link pose in the root frame
            R = quaternion_to_matrix(lp.q)                                          # (N, 3, 3)
            P.append(torch.einsum('nij,kj->nki', R, cen) + lp.p[:, None])
        P = torch.cat(P, 1)                                                         # (N, S, 3)
        lo, hi = G['boxes'][:, 0], G['boxes'][:, 1]                                 # (B, 3)
        d = (torch.clamp(lo[None, None] - P[:, :, None], min=0) + torch.clamp(P[:, :, None] - hi[None, None], min=0))
        d = d.norm(dim=-1) - G['radii'][None, :, None]                              # (N, S, B)
        return d.amin(dim=(1, 2))

    # ------------------------------------------------------------------------------------------------------------------
    # stall (VMP2): robot placement, side partitions and the open door leaf
    # ------------------------------------------------------------------------------------------------------------------
    def _place_stall(self, env_idx):
        """Draws the robot placement and the stall of the envs being reset, poses the partitions and the door leaf, and
        returns (root positions (b, 3), headings (b,)) in the toilet frame. Partitions and the door keep `clearance` to
        the base footprint; a door leaf lies inside its side's partition."""
        P, dev, b = self.stall, self.device, len(env_idx)
        r = lambda lo, hi: lo + (hi - lo) * torch.rand(b, device=dev)
        sign = lambda: torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        corner = torch.rand(b, device=dev) < P['corner_p']
        m = sign()                                    # corner: +1 = robot towards toilet -y, near wall on +y (Stall6L)
        dist = torch.where(corner, r(*P['corner_dist']), r(*P['base_dist']))
        lat = torch.where(corner, -m * r(*P['corner_lateral']), r(*P['base_lateral']))
        wide = torch.rand(b, device=dev) < P['base_yaw_wide_p']
        yaw_lim = torch.where(wide, P['base_yaw_wide_deg'], P['base_yaw_deg']) * DEG
        off = torch.where(corner, -m * r(*P['corner_yaw_deg']) * DEG, (torch.rand(b, device=dev) * 2 - 1) * yaw_lim)
        yaw = math.pi + off
        base_x = self._hinge[env_idx, 0] + dist
        L, T, H = STALL_WALL_SIZE
        Ld, Td, Hd = STALL_DOOR_SIZE
        front = base_x + r(*P['front_from_base'])
        # the base footprint and the arm at its start poses, in the toilet frame: how far they reach towards +y and -y
        # along a partition (x <= front) and along the door leaf (front - Ld <= x <= front)
        pts, rad = self._start_envelope()
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        px = base_x[:, None] + c * pts[:, 0] - s * pts[:, 1]
        py = lat[:, None] + s * pts[:, 0] + c * pts[:, 1]
        along_wall = px <= front[:, None] + rad
        along_door = along_wall & (px >= (front - Ld)[:, None] - rad)
        reach = lambda y, mask: torch.where(mask, y + rad, torch.zeros_like(y)).amax(1) + P['clearance']
        need_r, need_l = reach(py, along_wall), reach(-py, along_wall)
        near, far = r(*P['corner_near_wall']), r(*P['corner_far_wall'])
        d_r = torch.where(corner, torch.where(m > 0, near, far), r(*P['wall_right']))
        d_l = torch.where(corner, torch.where(m > 0, far, near), r(*P['wall_left']))
        d_r, d_l = torch.maximum(d_r, need_r), torch.maximum(d_l, need_l)
        door = ~corner & (torch.rand(b, device=dev) < P['door_p'])
        side = sign()                                 # +1: the leaf lies along toilet +y (robot right)
        d_door = torch.maximum(r(*P['door_lateral']), torch.where(side > 0, reach(py, along_door), reach(-py, along_door)))
        d_r = torch.where(door & (side > 0), torch.maximum(d_r, d_door + Td + 0.02), d_r)
        d_l = torch.where(door & (side < 0), torch.maximum(d_l, d_door + Td + 0.02), d_l)
        bottom_r, bottom_l, bottom_d = r(*P['wall_bottom']), r(*P['wall_bottom']), r(*P['door_bottom'])
        c_r = torch.stack([front - L / 2, d_r + T / 2, bottom_r + H / 2], 1)
        c_l = torch.stack([front - L / 2, -d_l - T / 2, bottom_l + H / 2], 1)
        c_d = torch.stack([front - Ld / 2, side * (d_door + Td / 2), bottom_d + Hd / 2], 1)
        c_d = torch.where(door[:, None], c_d, torch.tensor([-3.0, 0.0, -3.0], device=dev).expand(b, 3))
        q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(b, 4)
        for actor, k, c, size in ((self.stall_right, 0, c_r, STALL_WALL_SIZE), (self.stall_left, 1, c_l, STALL_WALL_SIZE),
                                  (self.stall_door, 2, c_d, STALL_DOOR_SIZE)):
            actor.set_pose(Pose.create_from_pq(c, q))
            half = torch.tensor(size, device=dev) / 2
            self._stall_lo[env_idx, k] = c - half
            self._stall_hi[env_idx, k] = c + half
        self._stall_on[env_idx] = torch.stack([torch.ones_like(door), torch.ones_like(door), door], 1)
        return torch.stack([base_x, lat, torch.zeros(b, device=dev)], 1), yaw

    def _room_side(self, env_idx, lat):
        """-> (b,) +1 (hook the toilet +y = robot-right half), -1 (the -y half) or 0 (both fit, either is allowed); see
        room_rule in __init__. Uses the partitions / door just placed by _place_stall."""
        R, dev = self.room_rule, self.device
        lo, hi, on = self._stall_lo[env_idx], self._stall_hi[env_idx], self._stall_on[env_idx]
        room_r, room_l = lo[:, 0, 1], -hi[:, 1, 1]
        if R['use_door']:
            dy = torch.where(lo[:, 2, 1] > 0, lo[:, 2, 1], hi[:, 2, 1])
            room_r = torch.where(on[:, 2] & (dy > 0), torch.minimum(room_r, dy), room_r)
            room_l = torch.where(on[:, 2] & (dy < 0), torch.minimum(room_l, -dy), room_l)
        mp = room_r - (R['need_plus'][0] + R['need_plus'][1] * (lat - R['lat0']))
        mm = room_l - (R['need_minus'][0] + R['need_minus'][1] * (lat - R['lat0']))
        b = len(lat)
        side = torch.where((mp >= 0) | (mp >= mm), 1.0, -1.0)
        rnd = (mp >= 0) & (mm >= 0) & (torch.rand(b, device=dev) < R['p_random'])
        side = torch.where(rnd, torch.where(torch.rand(b, device=dev) < 0.5, 1.0, -1.0), side)
        both = (mp.abs() < R['band']) & (mm >= 0) & ~rnd
        return torch.where(both, torch.zeros_like(side), side)

    def _start_envelope(self):
        """-> (K, 2) root-frame x / y points and (K,) radii covering the base footprint and the arm's collision spheres
        (see _build_clearance_geom) over its start poses with qpos noise. Computed once, by forward kinematics."""
        if getattr(self, '_envelope', None) is not None:
            return self._envelope
        import pytorch_kinematics as pk
        if self._sc_geom is None:
            self._build_clearance_geom()
        G, dev, n = self._sc_geom, self.device, 2048
        with open(ARM_URDF, 'rb') as f:
            chain = pk.build_chain_from_urdf(f.read()).to(dtype=torch.float32, device=str(dev))
        starts = torch.tensor(np.deg2rad([START_STATES[s] for s in self.start_states]), dtype=torch.float32, device=dev)
        q = starts[torch.randint(len(starts), (n,), device=dev)] \
            + (torch.rand(n, len(ARM_JOINTS), device=dev) * 2 - 1) * self.qpos_noise
        fk = chain.forward_kinematics(q)
        pts, rad, k = [], [], 0
        for name, cen in zip(G['names'], G['centres']):
            M = fk[name].get_matrix()                                               # (n, 4, 4), root frame
            xy = (torch.einsum('nij,kj->nki', M[:, :3, :3], cen) + M[:, None, :3, 3])[..., :2]
            for j in range(cen.shape[0]):                                           # bounding box of each sphere centre
                lo, hi = xy[:, j].amin(0), xy[:, j].amax(0)
                pts += [lo, torch.stack([lo[0], hi[1]]), torch.stack([hi[0], lo[1]]), hi]
                rad += [G['radii'][k]] * 4
                k += 1
        (x0, x1), (y0, y1) = BASE_FOOTPRINT
        xs, ys = torch.linspace(x0, x1, 9, device=dev), torch.linspace(y0, y1, 5, device=dev)
        rim = torch.cat([torch.stack([xs, torch.full_like(xs, y0)], 1), torch.stack([xs, torch.full_like(xs, y1)], 1),
                         torch.stack([torch.full_like(ys, x0), ys], 1), torch.stack([torch.full_like(ys, x1), ys], 1)])
        self._envelope = (torch.cat([torch.stack(pts), rim]), torch.cat([torch.stack(rad), torch.zeros(len(rim), device=dev)]))
        return self._envelope

    def _stall_clearance(self):
        """-> (N,) smallest clearance (m) between the arm spheres (see _platform_clearance) and the partitions / door."""
        if self._sc_geom is None:
            self._build_clearance_geom()
        G = self._sc_geom
        P = []
        for link, cen in zip(G['links'], G['centres']):
            lp = link.pose                                                          # toilet (sub-scene) frame
            P.append(torch.einsum('nij,kj->nki', quaternion_to_matrix(lp.q), cen) + lp.p[:, None])
        P = torch.cat(P, 1)                                                         # (N, S, 3)
        lo, hi = self._stall_lo[:, None], self._stall_hi[:, None]                   # (N, 1, 3 boxes, 3)
        d = torch.clamp(lo - P[:, :, None], min=0) + torch.clamp(P[:, :, None] - hi, min=0)
        d = d.norm(dim=-1) - G['radii'][None, :, None]                              # (N, S, 3)
        return d.masked_fill(~self._stall_on[:, None], 10.0).amin(dim=(1, 2))

    # ------------------------------------------------------------------------------------------------------------------
    # Cartesian speed limiter (like the real arm's planner limits): scale a joint-delta action down so the commanded
    # blade-tip speed J(q) dq * control_freq stays under tip_speed_cap
    # ------------------------------------------------------------------------------------------------------------------
    def _chain(self):
        if self._tip_chain is None:
            import pytorch_kinematics as pk
            with open(ARM_URDF, 'rb') as f:
                self._tip_chain = pk.build_serial_chain_from_urdf(f.read(), 'blade_tip', 'base_platform_base_link').to(
                    dtype=torch.float32, device=str(self.device))
        return self._tip_chain

    def _limit_tip_speed(self, action):
        if self.tip_speed_cap is None or action is None or self.agent.control_mode != 'pd_joint_delta_pos':
            return action
        self._chain()
        a = torch.clamp(torch.as_tensor(action, device=self.device, dtype=torch.float32), -1, 1)
        if a.ndim == 1:
            a = a[None]
        dq = a * self.agent.delta
        J = self._tip_chain.jacobian(self.agent.robot.qpos)[:, :3]                # (N, 3, 7), root frame
        v = torch.einsum('nij,nj->ni', J, dq).norm(dim=-1) * self.control_freq
        scale = torch.clamp(self.tip_speed_cap / (v + 1e-9), max=1.0)
        return a * scale[:, None]

    def step(self, action):
        return super().step(self._limit_tip_speed(action))

    # ------------------------------------------------------------------------------------------------------------------
    # contacts
    # ------------------------------------------------------------------------------------------------------------------
    def _build_contact_queries(self):
        robot = self.agent.robot
        has_shapes = [l.name for l in robot.links if len(l._objs[0].collision_shapes) > 0]
        # every link with geometry except the blade: any contact at all is forbidden; then the blade itself, whose
        # contacts other than the seat are forbidden (net force minus the blade<->seat pair force: this also covers the
        # floor, whose single infinite plane lives in env 0's ground body only)
        self._net_links = [n for n in has_shapes if n != 'tool_blade'] + ['tool_blade']
        pairs = [(self.agent.blade, self.seat_link)]
        if self.gpu_sim_enabled:
            self._contacts = PairForces(self.scene, pairs)
        else:
            self._contacts = lambda: torch.stack([self.scene.get_pairwise_contact_forces(a, b) for a, b in pairs], 1)

    def _contact_forces(self):
        """-> (max forbidden contact force (N,), force of the seat on the blade (N, 3)), newtons."""
        if self._contacts is None:
            self._build_contact_queries()
        f = self.agent.robot.get_net_contact_forces(self._net_links)               # (N, L, 3), force on each link
        f_seat = self._contacts()[:, 0]                                             # force on the blade from the seat
        magnitudes = torch.cat([f[:, :-1].norm(dim=-1),(f[:, -1]-f_seat).norm(dim=-1)[:,None]],1)
        bad,self._contact_link_now = magnitudes.max(dim=-1)
        return bad, f_seat

    def _before_control_step(self):
        self._bad_force.zero_()
        self._seat_force.zero_()
        self._seat_fvec.zero_()
        self._omega_sub.zero_()
        self._n_sub = 0
        self._in_step = True
        if self.qvel_obs == 'diff':
            self._q_prev_step = self.agent.robot.get_qpos().clone()      # q at this step's observation

    def _after_simulation_step(self):
        bad, f_seat = self._contact_forces()                                        # every physics substep
        torch.maximum(self._bad_force, bad, out=self._bad_force)
        torch.maximum(self._seat_force, f_seat.norm(dim=-1), out=self._seat_force)
        self._seat_fvec += f_seat
        self._n_sub += 1
        self._apply_soft_close()
        if self.track_substeps:
            if self.gpu_sim_enabled:
                self.scene.px.gpu_fetch_articulation_qvel()
            torch.maximum(self._omega_sub, self.seat_art.get_qvel()[:, 0].abs(), out=self._omega_sub)

    # ------------------------------------------------------------------------------------------------------------------
    # visual domain randomisation (render-only; per sub-scene materials and lights)
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _materials(obj, i):
        ent = obj._objs[i]
        ent = ent.entity if hasattr(ent, 'entity') else ent
        rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
        if rb is None:
            return []
        out = []
        for sh in rb.render_shapes:
            out += [p_.material for p_ in sh.parts] if hasattr(sh, 'parts') else [sh.material]
        return out

    def _setup_dr(self):
        self._dr = []
        for i, sub in enumerate(self.scene.sub_scenes):
            lights = [e.find_component_by_type(sapien.render.RenderDirectionalLightComponent) for e in sub.entities]
            lights = [l for l in lights if l is not None]
            ground = self._materials(self.ground, i) if i < len(self.ground._objs) else []
            self._dr.append(dict(
                ceramic=self._materials(self.toilet_body, i) + self._materials(self.hinge_posts, i),
                seat=self._materials(self.seat_link, i), wall=self._materials(self.wall, i), ground=ground,
                lights=[(l, np.array(l.color, dtype=float)) for l in lights], sub=sub))

    def _randomize_visuals(self, env_idx):
        if self._dr is None:
            self._setup_dr()
        r = lambda *s: torch.rand(*s).numpy()
        for i in env_idx.tolist():
            d = self._dr[i]
            # commercial seats are white or black: the seat brightness is bimodal; dark tiled stalls -> wide wall/floor
            seat = (0.02, 0.14, 0.03) if r(1)[0] < 0.4 else (0.62, 0.97, 0.05)
            for key, (blo, bhi, tint) in dict(ceramic=(0.62, 0.95, 0.04), seat=seat,
                                              wall=(0.12, 0.95, 0.10), ground=(0.10, 1.0, 0.10)).items():
                c = np.clip(blo + (bhi - blo) * r(1) + tint * (r(3) * 2 - 1), 0.01, 1.0)
                for m in d[key]:
                    m.base_color = [*c.tolist(), 1.0]
            a = 0.15 + 0.3 * r(1)[0]
            d['sub'].ambient_light = [a, a, a]
            for l, c0 in d['lights']:
                l.color = (c0 * (0.5 + 0.8 * r(1)[0]) * (1 + 0.1 * (r(3) * 2 - 1))).tolist()

    # ------------------------------------------------------------------------------------------------------------------
    # episode
    # ------------------------------------------------------------------------------------------------------------------
    def _initialize_episode(self, env_idx, options):
        b = len(env_idx)
        with torch.device(self.device):
            u = lambda *s: torch.rand(*s) * 2 - 1
            if self.stall is not None:
                p, yaw = self._place_stall(env_idx)
            else:
                yaw = math.pi + u(b) * self.base_yaw_noise
                base_x = self._hinge[env_idx, 0] + SEAT_DISTANCE_FROM_TOILET      # 1.23 m in front of each hinge
                p = torch.stack([base_x + u(b) * self.base_xy_noise, u(b) * self.base_xy_noise, torch.zeros(b)], 1)
            q = torch.stack([torch.cos(yaw / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw / 2)], 1)
            self.agent.robot.set_root_pose(Pose.create_from_pq(p, q))
            starts = torch.tensor(np.deg2rad([START_STATES[s] for s in self.start_states]), dtype=torch.float32)
            si = torch.randint(len(starts), (b,))
            qpos = starts[si] + u(b, len(ARM_JOINTS)) * self.qpos_noise
            if hasattr(self, '_validate_start_configuration'):
                p, yaw, qpos = self._validate_start_configuration(env_idx, p, yaw, qpos)
                q = torch.stack([torch.cos(yaw/2),torch.zeros(b),torch.zeros(b),torch.sin(yaw/2)],1)
                self.agent.robot.set_root_pose(Pose.create_from_pq(p,q))
            if hasattr(self, '_start_left'):          # 'by_start' hooks: the left start hooks the toilet -y side
                left = torch.tensor([self.start_states[k] == 'left' for k in si.tolist()], device=self.device)
                self._start_left[env_idx] = left
                if self.hook_side == 'by_start':
                    self._hook_ok[env_idx] = torch.where(left[:, None], self._hook_ok_minus[env_idx], self._hook_ok_plus[env_idx])
                elif self.hook_side == 'by_room' and self.stall is not None:
                    side = self._room_side(env_idx, p[:, 1])                       # +1 / -1 / 0 = both allowed
                    side = torch.where(left, -torch.ones_like(side), side)
                    self._hook_side_ep[env_idx] = side
                    ok = torch.where((side > 0)[:, None], self._hook_ok_plus[env_idx], self._hook_ok_minus[env_idx])
                    self._hook_ok[env_idx] = torch.where((side == 0)[:, None], self._hook_ok_both[env_idx], ok)
            self.agent.reset(qpos)
            ctrl = self._arm_ctrl()
            if hasattr(ctrl, 'reset_envs'):          # per-env lag state + parameters (partial resets keep the others)
                ctrl.reset_envs(env_idx, qpos)
            if self.qvel_obs == 'diff':
                if self._q_prev_step is None or self._q_prev_step.shape[0] != self.num_envs:
                    self._q_prev_step = self.agent.robot.get_qpos().clone()
                self._q_prev_step[env_idx] = qpos
            self.seat_art.set_qpos(torch.zeros(b, 1))
            self.seat_art.set_qvel(torch.zeros(b, 1))
            self._streak[env_idx] = 0
            self._bad_force[env_idx] = 0
            self._seat_force[env_idx] = 0
            self._seat_fvec[env_idx] = 0
            self._prev_action[env_idx] = 0
        if self.perc_noise > 0:
            if getattr(self, '_perc_off', None) is None or self._perc_off.shape[0] != self.num_envs:
                self._perc_off = torch.zeros(self.num_envs, 3, device=self.device)
                self._perc_th = torch.zeros(self.num_envs, 1, device=self.device)
            b = len(env_idx)
            scale = torch.tensor([1.0, 1.0, 0.5], device=self.device) * self.perc_noise
            self._perc_off[env_idx] = (torch.rand(b, 3, device=self.device) * 2 - 1) * scale
            self._perc_th[env_idx] = (torch.rand(b, 1, device=self.device) * 2 - 1) * (1.5 * DEG)
        if self.visual_dr and self.scene.can_render():
            self._randomize_visuals(env_idx.cpu())

    # ------------------------------------------------------------------------------------------------------------------
    # geometry helpers
    # ------------------------------------------------------------------------------------------------------------------
    def _seat_R(self, theta):
        c, s = torch.cos(theta), torch.sin(theta)
        R = torch.zeros(theta.shape[0], 3, 3, device=self.device)
        R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, -s, 1, s, c
        return R

    def _seat_to_world(self, theta, pts_local):
        """(N, K, 3) per-env seat-local points -> (N, K, 3) world points at seat angle theta (N,)."""
        return torch.einsum('nij,nkj->nki', self._seat_R(theta), pts_local) + self._hinge[:, None]

    def _geometry(self):
        theta = self.seat_art.qpos[:, 0]
        omega = self.seat_art.qvel[:, 0]
        tip = self.agent.tip.pose
        face = tip.p + quaternion_apply(tip.q, self._face_offset.expand_as(tip.p))
        hooks = self._seat_to_world(theta, self._hook_local)                       # (N, K, 3)
        d = (hooks - face[:, None]).norm(dim=-1).masked_fill(~self._hook_ok, 1e3)
        d_hook, k = d.min(-1)
        ar = torch.arange(len(k), device=self.device)
        hook = hooks[ar, k]
        # blade tip -> seat bounding box (seat-local), a conservative distance to the seat
        R = self._seat_R(theta)
        loc = torch.einsum('nji,nj->ni', R, tip.p - self._hinge)                    # R^T (p - hinge)
        d_seat = (torch.clamp(self._box_lo - loc, min=0) + torch.clamp(loc - self._box_hi, min=0)).norm(dim=-1)
        # blade -y face normal vs the seat's lifting direction (seat-local +z): 1 = face pushes straight into the underside
        n_face = -quaternion_to_matrix(tip.q)[:, :, 1]
        z_seat = R[:, :, 2]
        align = (n_face * z_seat).sum(-1)
        # opening torque the blade applies to the seat about the hinge (+ opens), from the mean substep contact force,
        # applied at the blade face point
        f_on_seat = -self._seat_fvec / max(self._n_sub, 1)
        r = face - self._hinge
        tau_open = r[:, 0] * f_on_seat[:, 2] - r[:, 2] * f_on_seat[:, 0]
        tip_speed = self.agent.tip.linear_velocity.norm(dim=-1)
        return dict(theta=theta, omega=omega, face=face, hook=hook, d_hook=d_hook, d_seat=d_seat, align=align,
                    tau_open=tau_open, tip_speed=tip_speed, hook_r=hooks[:, 0], hook_l=hooks[:, -1])

    # ------------------------------------------------------------------------------------------------------------------
    # evaluation, observations, reward
    # ------------------------------------------------------------------------------------------------------------------
    def evaluate(self):
        g = self._geometry()
        theta, omega = g['theta'], g['omega']
        forbidden = self._bad_force > self.CONTACT_EPS
        touching_seat = self._seat_force > self.CONTACT_EPS
        resting = (theta >= self._theta_success) & (omega.abs() < 0.15) & ~touching_seat & ~forbidden \
            & (g['d_seat'] >= self.success_retreat * self.penalty_scale)
        guard = self._step_guard(self._in_step)
        if self._in_step:                   # count once per env.step (evaluate also runs inside reset)
            self._streak = torch.where(resting, self._streak + 1, torch.zeros_like(self._streak))
            self._in_step = False
        success = self._streak >= self.HOLD_STEPS
        fail = forbidden if self.terminate_on_contact else torch.zeros_like(forbidden)
        if self.step_guard is not None:
            fail = fail | guard['guard_violation']
        return dict(success=success, fail=fail, forbidden_contact=forbidden, seat_angle=theta, seat_omega=omega,
                    tipped=theta > self._theta_tip, resting=resting, blade_seat_force=self._seat_force.clone(),
                    bad_contact_force=self._bad_force.clone(), d_hook=g['d_hook'], d_seat=g['d_seat'],
                    face=g['face'], hook=g['hook'], align=g['align'], tau_open=g['tau_open'], tip_speed=g['tip_speed'],
                    seat_omega_substep_max=self._omega_sub.clone(), hook_l=g['hook_l'], hook_r=g['hook_r'],
                    theta_rest=self._theta_rest, theta_success=self._theta_success,
                    platform_clearance=self._platform_clearance(),
                    stall_clearance=self._stall_clearance() if self.stall is not None else torch.full_like(theta, 10.0),
                    step_gap=getattr(self._arm_ctrl(), 'step_gap', torch.zeros_like(theta)).clone(), **guard)

    def _step_guard(self, in_step):
        """The robot's streaming step guard on this step's goal (arm_stream controller): joint step, tip speed, tip box.
        Zeros outside env.step (reset) and without arm_stream."""
        c = self._arm_ctrl()
        n = self.num_envs
        z = torch.zeros(n, device=self.device)
        if not (in_step and hasattr(c, 'guard_t')):
            return dict(guard_joint=z, guard_tip_speed=z, guard_violation=torch.zeros(n, dtype=torch.bool, device=self.device))
        G = self.step_guard or STEP_GUARD_DEFAULTS
        lo, hi = self.agent.robot.get_qlimits()[..., 0], self.agent.robot.get_qlimits()[..., 1]
        q0 = torch.clamp(c.guard_q, lo[:, :7], hi[:, :7])
        q1 = torch.clamp(c.guard_t, lo[:, :7], hi[:, :7])
        fk = self._chain().forward_kinematics(torch.cat([q0, q1])).get_matrix()[:, :3, 3]
        p0, p1 = fk[:n], fk[n:]
        joint = (c.guard_t - c.guard_q).abs().amax(-1)
        speed = (p1 - p0).norm(dim=-1) * self.control_freq
        bmin, bmax = (torch.tensor(G[k], device=self.device) for k in ('box_min', 'box_max'))
        out = ((p1 < bmin) | (p1 > bmax)).any(-1)
        viol = (joint > G['joint']) | (speed > G['tip_speed']) | out
        return dict(guard_joint=joint, guard_tip_speed=speed, guard_violation=viol)

    def _get_obs_extra(self, info):
        root_inv = self.agent.robot.root.pose.inv()
        tip = root_inv * self.agent.tip.pose
        rot = quaternion_to_matrix(tip.q)
        to_base = lambda p: (root_inv * Pose.create_from_pq(p=p)).p
        if self.perc_noise > 0:                                  # perceived toilet points: true + per-episode offset
            off = getattr(self, '_perc_off', None)
            if off is None or off.shape[0] != self.num_envs:
                off = self._perc_off = torch.zeros(self.num_envs, 3, device=self.device)
            jit = lambda p: p + off + 0.001 * torch.randn_like(p if p.ndim == 2 else off)
            to_base_t = lambda p: (root_inv * Pose.create_from_pq(p=jit(p.expand(self.num_envs, 3) if p.ndim == 1 else p))).p
        else:
            to_base_t = to_base
        n = self.num_envs
        hinge_b = to_base_t(self._hinge)
        x_axis_b = to_base(self._hinge + torch.tensor([1.0, 0, 0], device=self.device)) - to_base(self._hinge)
        obs = dict(
            tip_pos=tip.p,
            tip_rot6=rot[..., :2].reshape(n, 6),                 # first two columns of the rotation matrix
            hinge_pos=hinge_b,
            toilet_dir=x_axis_b[:, :2],
        )
        if self.obs_mode_struct.use_state:                       # privileged: only in state observation modes
            th = info['seat_angle'][:, None]
            if self.perc_noise > 0:
                th = th + getattr(self, '_perc_th', torch.zeros_like(th))
            face_b = to_base(info['face'])
            obs.update(
                seat=torch.cat([th / self._theta_rest[:, None], torch.sin(th), torch.cos(th),
                                info['seat_omega'][:, None] / 2.0], 1),
                face_to_hook=to_base_t(info['hook']) - face_b,
                tip_to_seat=info['d_seat'][:, None],
                blade_force=torch.tanh(info['blade_seat_force'] / 60.0)[:, None],
                seat_torque=torch.tanh(info['tau_open'] / 2.0)[:, None],
            )
            if self.toilet_obs:                                  # appended after the v8 layout (38 dims)
                obs.update(
                    face_to_hook_lr=torch.cat([to_base_t(info['hook_l']) - face_b, to_base_t(info['hook_r']) - face_b], 1),
                    toilet_geom=self._toilet_geo,
                    stop_point=to_base_t(self._stop_pt),
                    stop_kind=self._stop_kind,
                    obstacle_point=to_base_t(self._obst_pt),
                    wall_point=to_base_t(self._wall_pt),
                )
            if self.stall_obs and self.stall is not None:        # appended after everything above (14 dims)
                lo, hi = self._stall_lo, self._stall_hi
                hinge_x = self._hinge[:, 0]
                inner_r = torch.stack([hinge_x, lo[:, 0, 1], lo[:, 0, 2]], 1)          # inner face of the +y partition
                inner_l = torch.stack([hinge_x, hi[:, 1, 1], lo[:, 1, 2]], 1)          # inner face of the -y partition
                door_y = torch.where(lo[:, 2, 1] > 0, lo[:, 2, 1], hi[:, 2, 1])         # inner face of the leaf
                door_on = self._stall_on[:, 2:3].float()
                door_front = to_base(torch.stack([hi[:, 2, 0], door_y, lo[:, 2, 2]], 1)) * door_on
                door_back = to_base(torch.stack([lo[:, 2, 0], door_y, lo[:, 2, 2]], 1)) * door_on
                obs.update(stall=torch.cat([to_base(inner_r), to_base(inner_l), door_on, door_front, door_back,
                                            torch.clamp(info['stall_clearance'], 0.0, 0.3)[:, None] / 0.3], 1))
            if self.lag_obs:                                     # appended after 'stall' (14 dims, not normalised)
                ctrl = self._arm_ctrl()
                q = self.agent.robot.get_qpos()
                obs.update(lag=ctrl.lag_state(q) if hasattr(ctrl, 'lag_state') else torch.zeros(n, 14, device=self.device))
        return obs

    def compute_dense_reward(self, obs, action, info):
        """Staged, max 10: reach under the front lip with the blade face turned up into the seat (<= 2) + lift progress
        (<= 5, concave so the first degrees count) + opening torque (+-0.5); once the seat is past its balance point:
        7.5 + retreat from the seat (<= 1.25) + seat at rest on its stop (<= 1.25); success 10; failure -5.
        Penalties keep the motion smooth and gentle (action rate, tip speed > limit, seat |omega| > omega_limit,
        blade force > limit, and with stop_push_weight > 0 any blade force while the seat is within 1.5 deg of its
        stop). All angles are per toilet (meta.json)."""
        theta, omega = info['seat_angle'], info['seat_omega']
        d = info['d_hook']
        reach = (0.5 * (1 - torch.tanh(3.0 * d)) + 0.5 * (1 - torch.tanh(20.0 * d))) \
            * (0.6 + 0.4 * torch.clamp(info['align'], 0.0, 1.0))
        prog = torch.sqrt(torch.clamp(theta / self._theta_tip, 0.0, 1.0))
        push = 0.5 * torch.tanh(info['tau_open'] / 2.0)
        retreat = torch.tanh(20.0 * torch.clamp(info['d_seat'] - 0.02, min=0.0)) if self.success_retreat <= 0 else \
            torch.clamp(info['d_seat'] / self.success_retreat, 0.0, 1.0)
        rest = ((theta >= self._theta_success) & (omega.abs() < 0.15)).float()
        r = 2.0 * reach + 5.0 * prog + push
        r = torch.where(info['tipped'], 7.5 + 1.25 * retreat + 1.25 * rest, r)
        r = torch.where(info['success'], torch.full_like(r, self.REWARD_MAX), r)
        if action is not None and action.shape[-1] == self._prev_action.shape[-1]:
            a = torch.clamp(action, -1, 1)
            r = r - 0.05 * ((a - self._prev_action) ** 2).sum(-1)
            self._prev_action = a.detach().clone()
        ps = self.penalty_scale
        r = r - ps * self.tip_speed_weight * torch.clamp(info['tip_speed'] - self.tip_speed_limit, min=0.0)
        r = r - self.omega_weight * torch.clamp(omega.abs() - self.omega_limit, min=0.0)
        if self.self_clear_weight > 0:
            c = info['platform_clearance']
            r = r - self.self_clear_weight * torch.clamp(torch.clamp(self.self_clear_margin - c, min=0.0)
                                                         / self.self_clear_margin, max=2.0) ** 2
        if self.stall is not None and self.stall_clear_weight > 0:     # keep the arm off the partitions and the door
            c = info['stall_clearance']
            r = r - self.stall_clear_weight * torch.clamp(torch.clamp(self.stall_clear_margin - c, min=0.0)
                                                          / self.stall_clear_margin, max=2.0) ** 2
        if self.stop_push_weight > 0:
            at_stop = theta >= self._theta_rest - 1.5 * DEG
            r = r - ps * self.stop_push_weight * at_stop.float() * torch.tanh(info['blade_seat_force'] / 40.0)
        r = r - ps * self.force_weight * torch.tanh(torch.clamp(info['blade_seat_force'] - self.force_limit, min=0.0)
                                               / self.force_limit)
        r = torch.where(info['fail'], torch.full_like(r, -5.0), r)
        return r

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / self.REWARD_MAX


@register_env('ToiletSeatUpXL-v1', max_episode_steps=600)
class ToiletSeatUpXLEnv(ToiletSeatUpEnv):
    """40 s limit: under the real arm's lag (arm_lag) a lift takes 420-590 steps (robot 2026-10-27: 480-590)."""


@register_env('ToiletSeatUpLong-v1', max_episode_steps=300)
class ToiletSeatUpLongEnv(ToiletSeatUpEnv):
    """Same task with a 20 s limit (slower, demo-like speed caps)."""
