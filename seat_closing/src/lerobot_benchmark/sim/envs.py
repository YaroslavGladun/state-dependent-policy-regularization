"""Benchmark environments on the vendored sd_v2 simulator (subclasses only; third_party/ is not edited).

BenchSeatDown-v0   StallSeatClose-v0 (51 stalls, free + held hinges, seat starts raised) with
BenchSeatUp-v0     the same scenes, seat starts closed, arm at the SeatUp Main_Observe_State

and, for both:
  * agent `jinx2_sprayer_arm_bench` with control mode `pd_joint_traj`: absolute joint targets, the PD drive target is
    the commanded trajectory linearly interpolated over the physics substeps (previous target -> new target). No
    arm_stream lag, no 0.05 rad / tip-speed caps, no step guard (the DiT path does not use joint streaming);
  * nothing terminates an episode (terminate_on_contact=False, success is not acted upon);
  * the three policy cameras of the robot (see cameras.py), a per-stall appearance (visuals.py), shadows;
  * per-substep contact classification by the robot's own collision filter (allowed / forbidden).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sapien
import torch

from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
import toilet_seat_rl.env  # noqa: E402,F401  (puts legacy/ on sys.path and registers the vendored envs)
import toilet_seat_down_env as sd  # noqa: E402
import toilet_seat_env as base  # noqa: E402
from mani_skill.agents.controllers import deepcopy_dict  # noqa: E402
from mani_skill.agents.controllers.pd_joint_pos import PDJointPosController, PDJointPosControllerConfig  # noqa: E402
from mani_skill.agents.registration import register_agent  # noqa: E402
from mani_skill.sensors.camera import CameraConfig  # noqa: E402
from mani_skill.utils import sapien_utils  # noqa: E402
from mani_skill.utils.registration import register_env  # noqa: E402
from toilet_seat_rl.stall_env import StallSeatCloseEnv, stall_dir  # noqa: E402

from lerobot_benchmark.sim import cameras as cam  # noqa: E402
from lerobot_benchmark.sim import cuda_arrays  # noqa: E402
from lerobot_benchmark.sim import visuals  # noqa: E402

cuda_arrays.install()            # before any env exists: every simulator of this package reads its state leak-free
DEG = math.pi / 180
SU_START = "su_main"
SU_MAIN_DEG = [-185.4, 4.6, -192.9, 95.9, -0.7, 100.0, 72.0]        # bcr_core SeatUp Main_Observe_State
# The vendored reset reads its start poses from these module dicts; register the seat-up start under its own name
# (ToiletSeatDownEnv maps the legacy name 'main' to 'sd_right', so 'main' cannot be used).
sd.START_STATES_SD[SU_START] = SU_MAIN_DEG
base.START_STATES[SU_START] = SU_MAIN_DEG

# bcr_core visuomotor_collision_helper.cc TaskFilterPred: the SprayerBlower tool group and the gripper links may touch
# the toilet (bowl / lid / seat / root); every other arm link may touch nothing.
TOOL_LINKS = ("tool_body", "tool_blade")
GRIPPER_LINKS = ("gripper", "left_control_phalange", "right_control_phalange", "left_support_phalange",
                 "right_support_phalange", "left_finger", "right_finger")
ALLOWED_LINKS = TOOL_LINKS + GRIPPER_LINKS
CONTACT_EPS = 0.5                                                   # N, as sd_v2
SEAT_UP_MARGIN = 2.5 * DEG
SEAT_UP_OMEGA = 0.15
SEAT_DOWN_CLOSED = 2.0 * DEG
SEAT_DOWN_OMEGA = 0.1
TOOL_CLEAR = 0.05
# PhysX solver iterations (position, velocity). The vendored default 15 / 1 does not converge the arm's position drive
# against a contact: a blade pressed on the seat left joint 1 with 23-26 N m of PD demand against 2 N m of load
# (2.3-2.6 mrad of error nobody commanded). 120 / 8 balances drive and load to ~1 N m per joint (docs/notes/review.md
# finding 7, tests/sim/test_seat_up.py::test_arm_drive_balances_the_contact_load).
SOLVER_ITERATIONS = (120, 8)


class TrajectoryJointPosController(PDJointPosController):
    """Absolute joint targets tracked like the robot's 100 Hz position servo tracks a LinearInterpTimedTrajectory: the
    PD drive target moves linearly from the previous commanded target to the new one over the control step."""
    config: "TrajectoryJointPosControllerConfig"

    def reset(self):
        super().reset()
        self._step_size = torch.zeros_like(self._target_qpos)
        self.set_drive_targets(self._target_qpos)

    def set_action(self, action):
        action = self._preprocess_action(action)
        self._step = 0
        self._start_qpos = self._target_qpos.clone()               # the trajectory point commanded for "now"
        self._target_qpos = torch.broadcast_to(action, self._start_qpos.shape).clone()
        self._step_size = (self._target_qpos - self._start_qpos) / self._sim_steps

    def before_simulation_step(self):
        self._step += 1
        self.drive_target = self._start_qpos + self._step_size * self._step
        self.set_drive_targets(self.drive_target)


@dataclass
class TrajectoryJointPosControllerConfig(PDJointPosControllerConfig):
    controller_cls = TrajectoryJointPosController


@register_agent()
class Jinx2SprayerArmBench(base.Jinx2SprayerArm):
    uid = "jinx2_sprayer_arm_bench"

    @property
    def _controller_configs(self):
        configs = super()._controller_configs
        configs["pd_joint_traj"] = dict(arm=TrajectoryJointPosControllerConfig(
            base.ARM_JOINTS, None, None, normalize_action=False, stiffness=self.stiffness, damping=self.damping,
            force_limit=base.EFFORT, friction=0.0))
        return deepcopy_dict(configs)


class BenchRenderMixin:
    """The benchmark's three policy cameras, lighting, per-stall appearance and contact classification, with no change
    to how the arm is controlled or to what ends an episode. Sits in front of a StallSeatCloseEnv subclass in the MRO;
    BenchMixin adds the benchmark's control side, distill/env.py puts it on the vendored TCP env unchanged."""
    TASK = "seat_down"

    def __init__(self, *args, arm_render_size=(960, 720), front_side_width=640, shader="default", overview=False,
                 styled=True, light=None, solver_iterations=None, **kwargs):
        # None keeps the PhysX solver iterations of the wrapped env (the vendored 15 / 1)
        self.solver_iterations = None if solver_iterations is None else (int(solver_iterations[0]), int(solver_iterations[1]))
        self.arm_render_size = tuple(arm_render_size)
        self.shader = shader
        self.overview = overview
        self.styled = styled
        self.light = dict(ambient=0.55, key=1.25, fill=0.35, shadow=True) | (light or {})
        self.fisheye = cam.FisheyeRig(side_width=front_side_width)
        kwargs.update(arm_camera=True, visual_dr=False)
        super().__init__(*args, **kwargs)

    @property
    def _default_sim_config(self):
        config = super()._default_sim_config
        scene = config.scene_config
        if self.solver_iterations is None:                          # report what the wrapped env uses
            self.solver_iterations = (int(scene.solver_position_iterations), int(scene.solver_velocity_iterations))
        scene.solver_position_iterations, scene.solver_velocity_iterations = self.solver_iterations
        return config

    # ------------------------------------------------------------------------------------------------ rendering
    @property
    def _default_sensor_configs(self):
        w, h = self.arm_render_size
        configs = [CameraConfig("arm_realsense", pose=sapien.Pose([0, 0, 0], list(cam.OPTICAL_TO_SAPIEN)), width=w,
                                height=h, intrinsic=cam.arm_intrinsic(w, h), near=0.01, far=8.0,
                                mount=self.agent.camera_link, shader_pack=self.shader)]
        root = self.agent.robot.links_map["base_platform_base_link"]
        for name, sign in (("front_bottom_left", -1.0), ("front_bottom_right", 1.0)):
            p, q = self.fisheye.sapien_local_pose(sign)
            configs.append(CameraConfig(name, pose=sapien.Pose(p, q), width=self.fisheye.side_w,
                                        height=self.fisheye.side_h, intrinsic=self.fisheye.side_intrinsic(),
                                        near=0.02, far=12.0, mount=root, shader_pack=self.shader))
        return configs

    @property
    def _default_human_render_camera_configs(self):
        if not self.overview:
            return []
        return [CameraConfig("overview", pose=sapien_utils.look_at([1.55, -0.34, 1.62], [0.38, 0.0, 0.55]), width=640,
                             height=480, fov=1.15, near=0.01, far=12, shader_pack=self.shader)]

    def _load_lighting(self, options):
        L = self.light
        self.scene.set_ambient_light([L["ambient"]] * 3)
        # ceiling light slightly behind the robot: soft shadow under the bowl and behind the seat, as in the real stalls
        self.scene.add_directional_light([-0.35, 0.12, -1.0], [L["key"]] * 3, shadow=bool(L["shadow"]),
                                         shadow_scale=3.0, shadow_near=-5.0, shadow_far=5.0, shadow_map_size=2048)
        self.scene.add_directional_light([-1.0, -0.2, -0.25], [L["fill"]] * 3, shadow=False)

    def _load_scene(self, options):
        if not self.styled:
            return super()._load_scene(options)
        # The vendored loader adds `static_visual.glb` (one flat grey mesh). Redirect that one call to the per-class
        # meshes of visuals.py; collisions, physics randomisation and everything else stay the vendored code.
        create = self.scene.create_actor_builder
        records = []            # per built stall body: [(class, material)] in render-shape order

        def patched_builder(*a, **k):
            b = create(*a, **k)
            add = b.add_visual_from_file

            def add_visual(filename, *va, **vk):
                path = str(filename)
                if not path.endswith("static_visual.glb"):
                    return add(filename, *va, **vk)
                stall = self.env_toilets[len(records)]
                meta = self.toilet_meta[-1]
                look = visuals.stall_look(stall, meta)
                parts = visuals.build_parts(stall, stall_dir(stall), meta, look)
                mats = []
                for file, cls in parts:
                    material = visuals.make_material(cls, look, stall)
                    add(str(file), material=material)
                    mats.append((cls, material))
                records.append((look, mats))
            b.add_visual_from_file = add_visual
            return b
        self.scene.create_actor_builder = patched_builder
        try:
            super()._load_scene(options)
        finally:
            del self.scene.create_actor_builder
        self.stall_looks = [look for look, _ in records]
        self._keep_materials = records
        # the vendored loader flattened every material to metallic 0 / roughness 0.8 after building: restore ours
        for i, (look, mats) in enumerate(records):
            live = self._materials(self.toilet_body, i)
            assert len(live) == len(mats), (len(live), len(mats))
            for material, (cls, wanted) in zip(live, mats):
                material.metallic, material.roughness, material.specular = wanted.metallic, wanted.roughness, wanted.specular
            values = visuals.seat_material_values(look)
            for material in self._materials(self.seat_link, i):
                material.base_color = values["base_color"]
                material.metallic, material.roughness, material.specular = values["metallic"], values["roughness"], values["specular"]

    # ------------------------------------------------------------------------------------------------ contacts
    def _build_contact_queries(self):
        super()._build_contact_queries()
        robot = self.agent.robot
        self._cls_links = list(self._net_links)                    # every link with collision shapes; blade last
        pairs = [(robot.links_map[name], body) for name in self._cls_links for body in (self.toilet_body, self.seat_link)]
        self._cls_pairs = base.PairForces(self.scene, pairs)
        self._cls_allowed = torch.tensor([n in ALLOWED_LINKS for n in self._cls_links], device=self.device)

    def _toilet_side(self):
        """(N, L) bool: link's collision geometry is nearer to the toilet (bowl, flush valve, fittings) than to walls,
        partitions, door and floor. PhysX reports one force per (link, stall mesh) pair; this decides which part of the
        stall mesh a touching tool / gripper link is on. Evaluated once per control step. Also sets `self._near_valve`
        (N, L): among the toilet nodes the nearest one is flush-valve hardware (visuals.is_flush_valve_node), which the
        robot's filter does not name; forces there are reported as their own class."""
        if not hasattr(self, "_cls_geometry"):
            points = {}
            for name, corners in self._start_geometry.parts:        # 8 corners per collision primitive, link frame
                if name in self._cls_links:
                    lo, hi = corners.amin(0), corners.amax(0)
                    t = torch.linspace(0, 1, 3, device=self.device)
                    g = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
                    # trilinear samples of the (possibly rotated) box from its corners: corner order is itertools.product
                    c = corners.reshape(2, 2, 2, 3)
                    x, y, z = g[:, 0, None], g[:, 1, None], g[:, 2, None]
                    p = ((1 - x) * (1 - y) * (1 - z) * c[0, 0, 0] + (1 - x) * (1 - y) * z * c[0, 0, 1]
                         + (1 - x) * y * (1 - z) * c[0, 1, 0] + (1 - x) * y * z * c[0, 1, 1]
                         + x * (1 - y) * (1 - z) * c[1, 0, 0] + x * (1 - y) * z * c[1, 0, 1]
                         + x * y * (1 - z) * c[1, 1, 0] + x * y * z * c[1, 1, 1])
                    points.setdefault(name, []).append(p)
            far = [[1e3] * 3, [1e3 + 1] * 3]
            toilet = [[n["bounds"] for n in m["nodes"] if visuals.is_toilet_node(n["name"]) and "seat_ring" not in n["name"]
                       and "bumper" not in n["name"]] for m in self.toilet_meta]
            room = [[n["bounds"] for n in m["nodes"] if not visuals.is_toilet_node(n["name"])] for m in self.toilet_meta]
            pad = lambda rows: torch.tensor([r + [far] * (max(1, *map(len, rows)) - len(r)) for r in rows],
                                            dtype=torch.float32, device=self.device)
            part = lambda keep: [[n["bounds"] for n in m["nodes"] if visuals.is_toilet_node(n["name"])
                                  and "seat_ring" not in n["name"] and "bumper" not in n["name"]
                                  and visuals.is_flush_valve_node(n["name"]) == keep] for m in self.toilet_meta]
            self._cls_geometry = dict(points={k: torch.cat(v) for k, v in points.items()}, toilet=pad(toilet), room=pad(room),
                                      valve=pad(part(True)), fixture=pad(part(False)))
        G = self._cls_geometry
        out = torch.zeros(self.num_envs, len(self._cls_links), dtype=torch.bool, device=self.device)
        valve = torch.zeros_like(out)

        def distance(pts, boxes):                                    # (N, K, 3), (N, B, 2, 3) -> (N,)
            lo, hi = boxes[:, None, :, 0], boxes[:, None, :, 1]
            q = pts[:, :, None]
            return ((lo - q).clamp(min=0) + (q - hi).clamp(min=0)).norm(dim=-1).amin((1, 2))
        for k, name in enumerate(self._cls_links):
            if name not in ALLOWED_LINKS or name not in G["points"]:
                continue
            pose = self.agent.robot.links_map[name].pose
            pts = torch.einsum("nij,kj->nki", base.quaternion_to_matrix(pose.q), G["points"][name]) + pose.p[:, None]
            out[:, k] = distance(pts, G["toilet"]) <= distance(pts, G["room"])
            valve[:, k] = out[:, k] & (distance(pts, G["valve"]) < distance(pts, G["fixture"]))
        self._near_valve = valve
        return out

    def _before_control_step(self):
        super()._before_control_step()
        n = self.num_envs
        if getattr(self, "_step_allowed", None) is None or self._step_allowed.shape[0] != n:
            z = lambda: torch.zeros(n, device=self.device)
            self._step_allowed, self._step_forbidden, self._step_torque = z(), z(), z()
            self._step_allowed_seat, self._step_allowed_toilet, self._step_allowed_valve = z(), z(), z()
            self._step_static_link = torch.full((n,), -1, dtype=torch.long, device=self.device)
            self._step_forbidden_link = torch.full((n,), -1, dtype=torch.long, device=self.device)
            self._step_forbidden_kind = torch.full((n,), -1, dtype=torch.long, device=self.device)
            self._step_track = z()
        for t in (self._step_allowed, self._step_forbidden, self._step_torque, self._step_track,
                  self._step_allowed_seat, self._step_allowed_toilet, self._step_allowed_valve):
            t.zero_()
        self._step_static_link.fill_(-1)
        self._step_forbidden_link.fill_(-1)
        self._step_forbidden_kind.fill_(-1)
        if self._contacts is None:
            self._build_contact_queries()
        self._near_toilet = self._toilet_side()

    def _after_simulation_step(self):
        super()._after_simulation_step()                             # sd_v2 bookkeeping (seat impact, blade force, ...)
        n, L = self.num_envs, len(self._cls_links)
        net = self.agent.robot.get_net_contact_forces(self._cls_links)             # (N, L, 3)
        pair = self._cls_pairs().reshape(n, L, 2, 3)                                # link vs (stall mesh, seat)
        f_static, f_seat = pair[:, :, 0].norm(dim=-1), pair[:, :, 1].norm(dim=-1)
        f_other = (net - pair.sum(2)).norm(dim=-1)                                  # robot vs robot (and anything else)
        ok_link = self._cls_allowed[None]
        zero = torch.zeros_like(f_seat)
        on_seat = torch.where(ok_link, f_seat, zero)                                 # tool / gripper on the seat
        on_static = torch.where(ok_link & self._near_toilet, f_static, zero)         # ... on the toilet part of the stall mesh
        allowed = torch.maximum(on_seat, on_static)
        # the split of `allowed` (same links, same forces): seat / toilet fixture (bowl, rim, pedestal, mounts) / flush valve
        on_valve = torch.where(self._near_valve, on_static, zero)
        on_fixture = torch.where(self._near_valve, zero, on_static)
        torch.maximum(self._step_allowed_seat, on_seat.amax(-1), out=self._step_allowed_seat)
        torch.maximum(self._step_allowed_valve, on_valve.amax(-1), out=self._step_allowed_valve)
        torch.maximum(self._step_allowed_toilet, on_fixture.amax(-1), out=self._step_allowed_toilet)
        static_worst, static_link = on_static.max(-1)
        previous = torch.maximum(self._step_allowed_valve, self._step_allowed_toilet)
        self._step_static_link = torch.where((static_worst >= previous) & (static_worst > 0), static_link, self._step_static_link)
        bad = torch.stack([torch.where(ok_link, zero, f_seat),                       # 0 seat: an arm link on the seat
                           torch.where(ok_link & ~self._near_toilet, f_static, zero),  # 1 room: tool / gripper on a wall, partition, door, floor
                           torch.where(ok_link, zero, f_static),                     # 2 stall: an arm link on any fixed part
                           f_other], -1)                                             # 3 robot_self; (N, L, 4)
        worst, flat = bad.reshape(n, -1).max(-1)
        grew = worst > self._step_forbidden
        self._step_forbidden_link = torch.where(grew, flat // 4, self._step_forbidden_link)
        self._step_forbidden_kind = torch.where(grew, flat % 4, self._step_forbidden_kind)
        torch.maximum(self._step_forbidden, worst, out=self._step_forbidden)
        torch.maximum(self._step_allowed, allowed.amax(-1), out=self._step_allowed)
        # PD drive torque demand / limit and tracking error at this substep (qpos / qvel were fetched by the parent).
        # The drive target is `drive_target` on the trajectory controller and `_x` on the vendored stream controller.
        ctrl = self._arm_ctrl()
        drive_target = getattr(ctrl, "drive_target", None)
        if drive_target is None:
            drive_target = getattr(ctrl, "_x", None)
        if drive_target is not None:
            q, qd = self.agent.robot.get_qpos()[:, :7], self.agent.robot.get_qvel()[:, :7]
            err = drive_target - q
            tau = self.agent.stiffness * err - self.agent.damping * qd
            limit = torch.tensor(base.EFFORT, device=self.device)
            torch.maximum(self._step_torque, (tau.abs() / limit).amax(-1).clamp(max=1.0), out=self._step_torque)
            torch.maximum(self._step_track, err.abs().amax(-1), out=self._step_track)

    # ------------------------------------------------------------------------------------------------ ground truth
    def seat_goal(self, theta, omega):
        return (theta <= SEAT_DOWN_CLOSED) & (omega.abs() < SEAT_DOWN_OMEGA)

    def evaluate(self):
        info = super().evaluate()
        theta, omega = info["seat_theta"], info["seat_omega"]
        clearance = torch.minimum(info["d_seat"], self._tool_seat_clearance(theta))
        info.update(
            seat_at_goal=self.seat_goal(theta, omega),
            tool_seat_distance=clearance, tool_clear=clearance >= TOOL_CLEAR,
            contact_force_allowed=self._step_allowed.clone() if getattr(self, "_step_allowed", None) is not None else torch.zeros_like(theta),
            contact_force_forbidden=self._step_forbidden.clone() if getattr(self, "_step_forbidden", None) is not None else torch.zeros_like(theta),
            forbidden_link_index=self._step_forbidden_link.clone() if getattr(self, "_step_forbidden_link", None) is not None else torch.full_like(theta, -1, dtype=torch.long),
            forbidden_kind_index=self._step_forbidden_kind.clone() if getattr(self, "_step_forbidden_kind", None) is not None else torch.full_like(theta, -1, dtype=torch.long),
            contact_force_allowed_seat=self._step_allowed_seat.clone() if getattr(self, "_step_allowed_seat", None) is not None else torch.zeros_like(theta),
            contact_force_allowed_toilet=self._step_allowed_toilet.clone() if getattr(self, "_step_allowed_toilet", None) is not None else torch.zeros_like(theta),
            contact_force_allowed_valve=self._step_allowed_valve.clone() if getattr(self, "_step_allowed_valve", None) is not None else torch.zeros_like(theta),
            allowed_toilet_link_index=self._step_static_link.clone() if getattr(self, "_step_static_link", None) is not None else torch.full_like(theta, -1, dtype=torch.long),
            max_joint_torque_ratio=self._step_torque.clone() if getattr(self, "_step_torque", None) is not None else torch.zeros_like(theta),
            tracking_error=self._step_track.clone() if getattr(self, "_step_track", None) is not None else torch.zeros_like(theta),
        )
        return info


class BenchMixin(BenchRenderMixin):
    """Shared by both benchmark tasks; sits in front of StallSeatCloseEnv in the MRO. Adds the control side of the
    benchmark to BenchRenderMixin: the `pd_joint_traj` agent, no joint streaming, no caps or guards, nothing terminates
    an episode, and the converged PhysX solver."""
    SUPPORTED_ROBOTS = ["jinx2_sprayer_arm_bench"]

    def __init__(self, *args, solver_iterations=SOLVER_ITERATIONS, **kwargs):
        kwargs.setdefault("robot_uids", "jinx2_sprayer_arm_bench")
        kwargs.update(arm_stream=None, step_guard=None, lag_obs=False, terminate_on_contact=False, tip_speed_cap=None)
        super().__init__(*args, solver_iterations=solver_iterations, **kwargs)


@register_env("BenchSeatDown-v0", max_episode_steps=100000)
class BenchSeatDownEnv(BenchMixin, StallSeatCloseEnv):
    TASK = "seat_down"


@register_env("BenchSeatUp-v0", max_episode_steps=100000)
class BenchSeatUpEnv(BenchMixin, StallSeatCloseEnv):
    """Seat starts closed on the rim; the arm starts at the SeatUp Main_Observe_State; the goal is the seat resting
    raised at its stop (theta >= theta_rest - 2.5 deg, |omega| < 0.15 rad/s: the legacy ToiletSeatUp rule)."""
    TASK = "seat_up"

    def __init__(self, *args, **kwargs):
        kwargs["start_states"] = [SU_START]
        kwargs.setdefault("held_probability", 0.0)
        if kwargs["held_probability"] == 0.0:
            kwargs["held_assignment"] = "bernoulli"                  # 'balanced' requires exactly one half
        super().__init__(*args, **kwargs)

    def _validate_start_configuration(self, env_idx, p, yaw, qpos):
        """The vendored rejection sampler, with redraws from the seat-up start (the vendored one redraws rejected rows
        from the seat-down families, picked by the sign of joint 2)."""
        from toilet_seat_rl.reset_geometry import StartGeometry
        from toilet_seat_rl.stall_env import StallStartGeometry
        if not hasattr(self, "_stall_geometry"):
            first = {}
            for i, stall in enumerate(self.env_toilets):
                first.setdefault(stall, i)
            geometries = [StartGeometry(base.ARM_URDF, self.toilet_meta[first[s]], self.device) if s in first else None
                          for s in self.stalls]
            self._stall_geometry = StallStartGeometry(geometries)
            self._start_geometry = next(g for g in geometries if g is not None)
            self.reset_proposals = self.reset_rejections = 0
            self.stall_proposals = torch.zeros(len(self.stalls), dtype=torch.long, device=self.device)
            self.stall_rejections = torch.zeros(len(self.stalls), dtype=torch.long, device=self.device)
        start = torch.tensor(np.deg2rad(SU_MAIN_DEG), device=self.device, dtype=torch.float32)
        groups = self._env_stall[env_idx]
        pending = torch.arange(len(p), device=self.device)
        for _ in range(100):
            g = groups[pending]
            ok = self._stall_geometry.valid(p[pending], yaw[pending], qpos[pending], g)
            self.stall_proposals += torch.bincount(g, minlength=len(self.stalls))
            self.stall_rejections += torch.bincount(g[~ok], minlength=len(self.stalls))
            self.reset_proposals += len(pending)
            pending = pending[~ok]
            self.reset_rejections += len(pending)
            if not len(pending):
                return p, yaw, qpos
            n = len(pending)
            u = lambda *shape: torch.rand(*shape, device=self.device) * 2 - 1
            p[pending, 0] = self._hinge[env_idx[pending], 0] + base.SEAT_DISTANCE_FROM_TOILET + u(n) * self.base_xy_noise
            p[pending, 1] = u(n) * self.base_xy_noise
            yaw[pending] = np.pi + u(n) * self.base_yaw_noise
            qpos[pending] = start + u(n, 7) * self.qpos_noise
        raise RuntimeError("No collision-free seat-up start in 100 rounds")

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        b = len(env_idx)
        self.seat_art.set_qpos(torch.zeros(b, 1, device=self.device))
        self.seat_art.set_qvel(torch.zeros(b, 1, device=self.device))
        self._th_prev[env_idx] = 0.0
        self._closed_once[env_idx] = True                             # a closed start is not a closing impact

    def seat_goal(self, theta, omega):
        return (theta >= self._theta_rest - SEAT_UP_MARGIN) & (omega.abs() < SEAT_UP_OMEGA)
