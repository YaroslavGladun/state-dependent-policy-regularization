"""SeatSim: the numpy-facing simulator interface of docs/DESIGN.md."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from lerobot_benchmark.paths import SD_V2, ensure_sd_v2_on_path
from lerobot_benchmark.sim.camera_rig import CameraRig

TASKS = ("seat_up", "seat_down")
SMALL_GPU_MEMORY = dict(found_lost_pairs_capacity=2 ** 24, max_rigid_contact_count=2 ** 20, max_rigid_patch_count=2 ** 19,
                        collision_stack_size=2 ** 27, temp_buffer_capacity=2 ** 23)
FORBIDDEN_KINDS = ("seat", "room", "stall", "robot_self")


@dataclass
class SimConfig:
    task: str                                   # "seat_up" | "seat_down"
    num_envs: int = 4
    seed: int = 0                               # episode seed (reset distribution)
    physics_seed: int = 0                       # per-env physics / stall assignment (part of the cohort definition)
    image_size: tuple[int, int] = (640, 480)    # (W, H) of every policy camera
    render_overview: bool = False               # extra human camera for videos
    # --- everything below has benchmark defaults -------------------------------------------------------------------
    stalls: object = "all"                      # 'all' (measured + 50), 'diverse50', or a list of stall ids
    start_states: tuple | None = None           # None: seat_down ('sd_right',), seat_up ('su_main',)
    held_probability: float | None = None       # None: seat_down 0.5 (balanced, the sd_v2 benchmark), seat_up 0.0
    depth_noise: str = "v4"                     # sd_v2 RealSense model: 'v4', 'v3' or 'none' (ideal depth)
    shader: str = "default"                     # SAPIEN shader pack of the policy cameras (only "default" is supported)
    arm_render_size: tuple[int, int] = (960, 720)   # the real centre crop; resized to image_size like the ML server does
    front_side_width: int = 640                 # width of each of the two pinhole renders behind the fisheye
    styled: bool = True                         # per-stall materials / textures (visuals.py); False = vendored flat grey
    cameras: bool = True                        # False: no rendering at all (images are zeros), for physics-only use
    light: dict | None = None                   # overrides of BenchMixin.light
    auto_exposure: float | None = 105.0         # mean grey level both colour cameras settle to (real frames: 104 / 103); None = off
    tone_contrast: float = 1.2                  # contrast about that mean (real frame std 55 / 61; the raw renders give ~40)
    solver_iterations: tuple[int, int] | None = None   # PhysX (position, velocity) iterations; None = envs.SOLVER_ITERATIONS
    env_overrides: dict = field(default_factory=dict)   # extra kwargs of the env class (expert use)


@dataclass
class SimObservation:                           # everything batched over N
    time: np.ndarray                            # (N,) sim seconds since reset
    q: np.ndarray                               # (N, 7) measured joint positions, joint1..joint7
    camera_in_arm_base: np.ndarray              # (N, 4, 4) pose of URDF link arm_color_camera in link_base, from the sim
    arm_color: np.ndarray                       # (N, 480, 640, 3) uint8 RGB
    arm_depth: np.ndarray                       # (N, 480, 640, 3) uint8 RGB colourised aligned depth
    front_bottom: np.ndarray                    # (N, 480, 640, 3) uint8 RGB
    truth: dict[str, np.ndarray]
    qd: np.ndarray | None = None                # (N, 7) measured joint velocities (extra)
    arm_depth_m: np.ndarray | None = None       # (N, 480, 640) float32 noisy depth in metres, 0 = hole (extra, diagnostics)


class SeatSim:
    """Batched seat-up / seat-down simulator. See docs/DESIGN.md "Interface: sim" and docs/notes/sim.md."""

    def __init__(self, config: SimConfig):
        if config.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        if tuple(config.image_size) != (640, 480):
            raise ValueError("the policies take 640x480 images")
        if config.shader != "default":
            raise ValueError("only the SAPIEN 'default' shader pack is supported (float colour + position targets)")
        self.config = config
        self.num_envs = int(config.num_envs)
        ensure_sd_v2_on_path()
        from lerobot_benchmark.sim import envs
        from toilet_seat_rl.stall_protocol import STALL_BENCHMARK, environment_kwargs, sha

        self._envs = envs
        kw = environment_kwargs(config.physics_seed, contact_debug=False)
        self.benchmark_yaml_sha256 = sha(STALL_BENCHMARK)
        kw["stalls"] = config.stalls
        if config.task == "seat_down":
            cls = envs.BenchSeatDownEnv
            kw["start_states"] = list(config.start_states or ("sd_right",))
            if config.held_probability is not None:
                kw["held_probability"] = float(config.held_probability)
                if kw["held_probability"] != 0.5:
                    kw["held_assignment"] = "bernoulli"
        else:
            cls = envs.BenchSeatUpEnv
            if config.start_states not in (None, (envs.SU_START,), [envs.SU_START]):
                raise ValueError("seat_up starts at the SeatUp Main_Observe_State only")
            kw["start_states"] = [envs.SU_START]
            kw["held_probability"] = float(config.held_probability or 0.0)
            kw["held_assignment"] = "balanced" if kw["held_probability"] == 0.5 else "bernoulli"
        kw.update(config.env_overrides)
        self.env_kwargs = dict(kw)
        self.env = cls(num_envs=self.num_envs, obs_mode="none", reward_mode="none", control_mode="pd_joint_traj",
                       sim_backend="physx_cuda", sim_config=dict(gpu_memory_config=SMALL_GPU_MEMORY),
                       arm_render_size=config.arm_render_size, front_side_width=config.front_side_width,
                       shader=config.shader, overview=config.render_overview, styled=config.styled, light=config.light,
                       solver_iterations=config.solver_iterations or envs.SOLVER_ITERATIONS, **kw)
        u = self.env
        self.device = u.device
        self.control_dt = 1.0 / float(u.control_freq)
        self.urdf_path = Path(SD_V2 / "assets/jinx2_arm/jinx2_arm.urdf")
        self.joint_limits = u.agent.robot.get_qlimits()[0, :7].cpu().numpy().astype(np.float64)
        self._limits = torch.tensor(self.joint_limits, device=self.device, dtype=torch.float32)
        self._rig = CameraRig(u, image_size=tuple(config.image_size), depth_noise=config.depth_noise,
                              noise_seed=config.seed, auto_exposure=config.auto_exposure,
                              tone_contrast=config.tone_contrast, front_side_width=config.front_side_width)
        self._steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._info = None
        self._episode = None
        self._closed = False

    # ------------------------------------------------------------------------------------------------------ API
    def reset(self, seed: int | None = None) -> SimObservation:
        seed = self.config.seed if seed is None else int(seed)
        u = self.env
        _, info = u.reset(seed=seed)
        self._info = info
        self._steps.zero_()
        self._rig.reset(seed)
        self._episode = self._collect_episode_info(seed)
        return self._observation(info)

    def step(self, q_target: np.ndarray, render: bool = True) -> SimObservation:
        """Advance one control step (1/15 s); the arm's drive target moves linearly from the previous target to
        q_target (N, 7) [rad] over the 8 physics substeps. Never terminates or resets an env.
        render=False skips the cameras for this step (the three images are None): for steps no policy looks at."""
        q = torch.as_tensor(np.asarray(q_target), dtype=torch.float32, device=self.device).reshape(self.num_envs, 7)
        q = torch.maximum(torch.minimum(q, self._limits[:, 1]), self._limits[:, 0])     # the robot clamps to joint limits
        _, _, _, _, info = self.env.step(q)
        self._info = info
        self._steps += 1
        return self._observation(info, render)

    def episode_info(self) -> list[dict]:
        if self._episode is None:
            raise RuntimeError("call reset() first")
        return [dict(row) for row in self._episode]

    def overview_frame(self) -> np.ndarray | None:
        if not self.config.render_overview:
            return None
        u = self.env
        u.scene.update_render(update_sensors=False, update_human_render_cameras=True)
        camera = u._human_render_cameras["overview"]
        camera.capture()
        return camera.get_obs(rgb=True, depth=False, position=False, segmentation=False)["rgb"].cpu().numpy()

    def teleport(self, q: np.ndarray, seat_theta: np.ndarray | None = None) -> SimObservation:
        """Calibration / scripted-experiment helper, not part of a rollout: put the arm at q (N, 7) instantly, at
        rest, with the controller holding it (and optionally the seat at seat_theta (N,) rad), then re-observe."""
        u = self.env
        qt = torch.as_tensor(np.asarray(q), dtype=torch.float32, device=self.device).reshape(self.num_envs, 7)
        u.agent.reset(qt)
        if seat_theta is not None:
            th = torch.as_tensor(np.asarray(seat_theta), dtype=torch.float32, device=self.device).reshape(self.num_envs, 1)
            u.seat_art.set_qpos(th)
            u.seat_art.set_qvel(torch.zeros_like(th))
        ctrl = u._arm_ctrl()
        ctrl._target_qpos = qt.clone()
        ctrl.set_drive_targets(qt)
        if u.gpu_sim_enabled:
            u.scene._gpu_apply_all()
            u.scene.px.gpu_update_articulation_kinematics()
            u.scene._gpu_fetch_all()
        self._info = u.get_info()
        return self._observation(self._info)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------------------------------------ internals
    def camera_pose(self) -> torch.Tensor:
        """(N, 4, 4) pose of link arm_color_camera in link_base, from the simulated link poses."""
        return self._rig.camera_pose()

    def render(self) -> dict[str, torch.Tensor]:
        """The three policy images as uint8 torch tensors on the sim device (+ the noisy depth in metres)."""
        return self._rig.render()

    def _observation(self, info, render: bool = True) -> SimObservation:
        u = self.env
        n = self.num_envs
        q = u.agent.robot.get_qpos()[:, :7]
        qd = u.agent.robot.get_qvel()[:, :7]
        if not render:
            images = dict(arm_color=None, arm_depth=None, front_bottom=None, arm_depth_m=None)
        elif self.config.cameras:
            images = {k: v.cpu().numpy() for k, v in self.render().items()}
        else:
            z = np.zeros((n, self.config.image_size[1], self.config.image_size[0], 3), np.uint8)
            images = dict(arm_color=z, arm_depth=z.copy(), front_bottom=z.copy(), arm_depth_m=None)
        return SimObservation(
            time=(self._steps.double() * self.control_dt).cpu().numpy(),
            q=q.double().cpu().numpy(), qd=qd.double().cpu().numpy(),
            camera_in_arm_base=self.camera_pose().double().cpu().numpy(),
            arm_color=images["arm_color"], arm_depth=images["arm_depth"], front_bottom=images["front_bottom"],
            arm_depth_m=images["arm_depth_m"], truth=self._truth(info))

    def _truth(self, info) -> dict[str, np.ndarray]:
        u = self.env
        f = lambda t: t.detach().double().cpu().numpy()
        b = lambda t: t.detach().bool().cpu().numpy()
        link = info["forbidden_link_index"].cpu().numpy()
        kind = info["forbidden_kind_index"].cpu().numpy()
        forbidden = f(info["contact_force_forbidden"])
        touched = forbidden > self._envs.CONTACT_EPS
        names = np.array([u._cls_links[i] if t and i >= 0 else "" for i, t in zip(link, touched)], dtype=object)
        static = info["allowed_toilet_link_index"].cpu().numpy()
        static_names = np.array([u._cls_links[i] if i >= 0 else "" for i in static], dtype=object)
        kinds = np.array([FORBIDDEN_KINDS[i] if t and i >= 0 else "" for i, t in zip(kind, touched)], dtype=object)
        return dict(
            seat_theta=f(info["seat_theta"]), seat_omega=f(info["seat_omega"]), theta_rest=f(u._theta_rest),
            theta_balance=f(u._theta_balance), seat_at_goal=b(info["seat_at_goal"]),
            seat_past_balance=b(info["seat_theta"] > u._theta_balance),
            blade_seat_force=f(info["blade_seat_force"]), tool_clear=b(info["tool_clear"]),
            tool_seat_distance=f(info["tool_seat_distance"]),
            contact_force_allowed=f(info["contact_force_allowed"]), contact_force_forbidden=forbidden,
            # contact_force_allowed = max of these three (tool / gripper links only):
            contact_force_allowed_seat=f(info["contact_force_allowed_seat"]),       # on the seat
            contact_force_allowed_toilet=f(info["contact_force_allowed_toilet"]),   # on the bowl / rim / pedestal / mounts
            contact_force_allowed_valve=f(info["contact_force_allowed_valve"]),     # on the flush valve hardware and pipes
            allowed_toilet_link=static_names,                                       # link with the largest non-seat allowed force
            forbidden_contact=touched, forbidden_link=names, forbidden_kind=kinds,
            worst_impact_omega=f(info["worst_impact_omega"]),
            max_joint_torque_ratio=f(info["max_joint_torque_ratio"]), tracking_error=f(info["tracking_error"]),
            seat_held=b(info["seat_held"]),
        )

    def _collect_episode_info(self, seed: int) -> list[dict]:
        u = self.env
        root = u.agent.robot.root.pose
        p = root.p.cpu().numpy()
        yaw = (2 * torch.atan2(root.q[:, 3], root.q[:, 0])).cpu().numpy()
        q0 = u.agent.robot.get_qpos()[:, :7].cpu().numpy()
        theta0 = u.seat_art.qpos[:, 0].cpu().numpy()
        hinge = u._hinge.cpu().numpy()
        rows = []
        for i in range(self.num_envs):
            m = u.toilet_meta[i]
            look = u.stall_looks[i] if getattr(u, "stall_looks", None) else None
            rows.append(dict(
                env=i, task=self.config.task, seed=int(seed), physics_seed=int(self.config.physics_seed),
                stall=u.env_toilets[i], stall_index=int(u._env_stall[i]),
                start_state=self.env_kwargs["start_states"][0] if len(self.env_kwargs["start_states"]) == 1 else "mixed",
                base_x=float(p[i, 0]), base_y=float(p[i, 1]), base_yaw=float(yaw[i]),
                base_distance=float(p[i, 0] - hinge[i, 0]),
                base_yaw_offset_deg=float(math.degrees(math.remainder(float(yaw[i]) - math.pi, 2 * math.pi))),
                initial_q=[float(v) for v in q0[i]], initial_theta=float(theta0[i]),
                theta_rest=float(u._theta_rest[i]), theta_balance=float(u._theta_balance[i]),
                hinge_position=[float(v) for v in hinge[i]],
                seat_held=bool(u._held[i]), held_torque=float(u._held_torque[i]), held_torque_ratio=float(u._held_ratio[i]),
                seat_mass=float(m["seat"]["mass_kg"]), hinge_friction=float(m["dynamics"]["joint_friction"]),
                hinge_damping=float(m["dynamics"]["damping"]), contact_friction=float(u._mu[i, 0]),
                contact_friction_kinetic=float(u._mu[i, 1]),
                contact_restitution=float(m["dynamics"].get("contact_restitution", 0.0)),
                wet_contact=bool(m["dynamics"].get("wet_contact", False)),
                seat_black=bool(look.black_seat) if look else None, floor=look.floor_name if look else None,
                reset_proposals=int(u.reset_proposals), reset_rejections=int(u.reset_rejections),
                benchmark_yaml_sha256=self.benchmark_yaml_sha256,
                solver_iterations=list(u.solver_iterations),
            ))
        return rows
