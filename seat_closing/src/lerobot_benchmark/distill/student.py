"""Depth-only recurrent student of a state policy, in the format the robot's `sd_tcp_rl` control loads.

The vendored `toilet_seat_rl.tcp_student` DAgger: the actor sees two depth bands of the arm camera (current and previous
frame, 120x160), 23 robot values, the action executed on the last step and a GRU memory; a frozen `tcp_state_teacher`
labels every state the mix of teacher and student visits. The vendored entry point writes under its own repository
root and archives files the vendored snapshot does not have, so its loop is repeated here from its own functions, with
this project's output directory. The checkpoint has the vendored fields: `tcp_student.load_tcp_student`,
`tcp_student_aux` and `tcp_student_export.export_checkpoint` read it.
"""
from __future__ import annotations

import json
import math
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from lerobot_benchmark.distill import env as _env  # noqa: F401  (the sim package: vendored path, leak-free CUDA arrays)
from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl import tcp_student as vendored  # noqa: E402
from toilet_seat_rl.checkpoints import atomic_save  # noqa: E402
from toilet_seat_rl.stall_env import HORIZON  # noqa: E402
from toilet_seat_rl.tcp_action_contract import action_contract, canonical_action_contract, effective_adapter_config  # noqa: E402

KIND = vendored.KIND
# what the robot's sd_tcp_rl control feeds the actor: fixed, not a setting of a run
MODEL = dict(img_h=120, img_w=160, bands="0.35-0.45,0.45-1.5", aux_dim=0, aux_proprio=True)
BACKGROUND_FROM_MM = 500.0                      # a nearer background starts here: the seat is worked on nearer than this
WALL_FROM_MM = 550.0                            # a nearer wall starts here: the bowl under the blade is nearer than this
UPPER_WALL_ABOVE_M = 0.05                       # "upper wall": the stall's surfaces higher than the hinge by more than this


@dataclass
class StudentConfig:
    out: str
    teacher: str                                # the frozen tcp_state_teacher that labels
    start: str | None = None                    # warm start from a tcp_recurrent_depth checkpoint of the same contract
    seed: int = 41_001
    physics_seed: int = 42_001
    eval_seed: int = 331_001
    eval_physics_seed: int = 341_001
    # the vendored tcp_student_full recipe: an episode spans about 20 iterations of 32 steps
    num_envs: int = 32
    num_eval_envs: int = 32
    steps_per_iter: int = 32
    iters: int = 1500
    keep_iters: int = 16                        # iterations of rollouts kept for the updates
    batch_chunks: int = 8                       # sequences per update
    grad_steps: int = 40                        # updates per iteration
    burn_in: int = 8                            # first steps of a sequence that only warm the memory
    lr: float = 1e-4
    lr_min: float = 1e-5
    eval_freq: int = 50
    eval_horizon: int = HORIZON
    beta_initial: float = 1.0                   # share of the steps the teacher drives
    beta_hold_iters: int = 50
    beta_decay_iters: int = 250
    depth_noise: str = "mix_v3_v4"
    hidden: int = 256
    snapshot_freq: int = 0                      # iterations between kept copies `it_<n>.pt` (0: none)
    # what the camera of another robot may do to the image, drawn once per episode in the training rollouts (0 = off)
    shift_px: int = 0                           # the 160x120 band image moved by up to this many pixels on each axis
    scale_range: float = 0.0                    # every distance multiplied by 1 +- this
    hole_share: float = 0.0                     # up to this share of each frame without depth, in 8x8 blocks
    background_range: float = 0.0               # what is beyond 0.5 m brought nearer: the rest times 1 - up to this
    wall_range: float = 0.0                     # the stall's surfaces beyond 0.55 m brought nearer in the same way
    upper_wall_range: float = 0.0               # the same for the stall above the hinge only: the wall, not the bowl
    upper_wall_from_mm: float = WALL_FROM_MM    # ... starting at this distance (robot 48's wall is 0.53-0.57 m from the camera)
    # until the seat first moves the teacher is shown the seat this much farther along the toilet's axis, so its labels
    # put the blade that much deeper behind the seat before the pull (robot 48 hooked 2 cm short from the Right start)
    hook_deeper_m: float = 0.0
    # everything that is not the robot's own tool shown nearer by up to this share, per episode, while the tool keeps its
    # depth: the student cannot tell by how much, so on a true image it reaches as far as the average of them asks
    scene_nearer: float = 0.0
    # once per episode, when the teacher's label stops going forward with the blade tip past the hinge plane (it is
    # about to slide the tooth behind the seat), this many more labels go straight on first: about 2.5 mm each
    hook_extra_steps: int = 0
    env: dict = field(default_factory=dict)     # overrides of the teacher's own env kwargs


def model_spec(cfg: StudentConfig) -> dict:
    return vendored.model_spec(dict(MODEL, depth_noise=cfg.depth_noise, hidden=int(cfg.hidden)))


def beta(cfg: StudentConfig, iteration: int) -> float:
    return vendored.beta_for(iteration, dict(initial=cfg.beta_initial, hold_iters=cfg.beta_hold_iters,
                                             decay_iters=cfg.beta_decay_iters))




def nearer_background(depth_mm: torch.Tensor, factor) -> torch.Tensor:
    """Depth in mm with what is beyond 0.5 m brought to 0.5 m + `factor` x the rest: walls and fittings nearer than in
    the simulated stalls (on the robot's runs of 2026-11-06 the far band's median was 0.59 m, in simulation 0.63-0.76)."""
    depth = depth_mm.float()
    return torch.where(depth > BACKGROUND_FROM_MM, BACKGROUND_FROM_MM + (depth - BACKGROUND_FROM_MM) * factor, depth)




def scene_ids(env) -> torch.Tensor:
    """Segmentation ids of everything that is not the robot: the stall and the seat."""
    u = env.unwrapped
    ids = [int(key) for key, item in u.segmentation_id_map.items()
           if str(getattr(item, "name", "")).startswith("stall") or getattr(item, "name", "") == "seat"]
    if len(ids) < 2:
        raise ValueError("the scene's segmentation has no stall or no seat")
    return torch.tensor(ids, device=u.device)


def stall_ids(env) -> torch.Tensor:
    """Segmentation ids of the stall (walls, fittings, floor and bowl in one actor; the seat and the robot are others)."""
    u = env.unwrapped
    ids = [int(key) for key, item in u.segmentation_id_map.items() if str(getattr(item, "name", "")).startswith("stall")]
    if not ids:
        raise ValueError("the scene has no stall actor in its segmentation")
    return torch.tensor(ids, device=u.device)


def nearer_wall(depth_mm: torch.Tensor, segmentation: torch.Tensor, ids: torch.Tensor, factor,
                only: torch.Tensor | None = None, from_mm: float = WALL_FROM_MM) -> torch.Tensor:
    """Depth in mm with the stall's surfaces beyond 0.55 m brought to 0.55 m + `factor` x the rest; the seat and the
    robot keep their depth. On the robot's runs of 2026-11-06 the far band's median was 0.59 m once the seat had
    fallen (90th percentile 0.65 m); the simulated stalls give 0.63-0.76 m from the same arm height, so 0.3 puts a
    typical one (0.69 m) at the robot's 0.59 m."""
    depth = depth_mm.float()
    stall = torch.isin(segmentation, ids.to(segmentation.dtype)) & (depth > from_mm)
    if only is not None:                                             # (N, h, w): a part of the stall, e.g. above the seat
        stall = stall & only[..., None]
    return torch.where(stall, from_mm + (depth - from_mm) * factor, depth)


def world_height(obs, depth_mm: torch.Tensor) -> torch.Tensor:
    """World z (m) of what each pixel of the arm camera sees, from its depth and the camera's pose in the observation."""
    params = obs["sensor_param"]["arm_realsense"]
    k, e = params["intrinsic_cv"], params["extrinsic_cv"]            # (N,3,3) and (N,3,4), world -> camera
    d = depth_mm[..., 0].float() / 1000
    _, h, w = d.shape
    v, u = torch.meshgrid(torch.arange(h, device=d.device).float(), torch.arange(w, device=d.device).float(), indexing="ij")
    point = torch.stack([(u[None] - k[:, 0, 2, None, None]) * d / k[:, 0, 0, None, None],
                         (v[None] - k[:, 1, 2, None, None]) * d / k[:, 1, 1, None, None], d], -1) - e[:, None, None, :, 3]
    return torch.einsum("nj,nhwj->nhw", e[:, :, 2], point)           # third row of R^T (p - t)


def without_floor(obs, depth_mm: torch.Tensor, segmentation: torch.Tensor, ids: torch.Tensor, hinge_z: torch.Tensor,
                  below_m, rows: torch.Tensor | None = None) -> torch.Tensor:
    """Depth in mm with no depth (0) on the stall's surfaces lower than the hinge by more than `below_m`: the floor and
    the foot of the bowl, which the simulator shows 0.8-0.9 m away and the robot's frames of 2026-11-06 do not show.
    `rows` limits it to some rows."""
    low = torch.isin(segmentation, ids.to(segmentation.dtype))[..., 0] & (world_height(obs, depth_mm) < hinge_z[:, None, None] - below_m)
    if rows is not None:
        low = low & rows[:, None, None]
    return torch.where(low[..., None], torch.zeros_like(depth_mm), depth_mm)


class CameraOffsets:
    """A camera and a room that are not the simulator's: per row and per episode, a constant shift of the band image, a
    constant depth scale error, a share of missing depth, a nearer background (everything beyond 0.5 m) and nearer
    walls (the stall alone, needs its segmentation ids). The student acts on these frames and is trained on them, so
    the states it visits with such a camera are in its data; the teacher's labels come from the true state."""

    def __init__(self, n: int, device, shift_px: int, scale_range: float, hole_share: float, background_range: float = 0.0,
                 wall_range: float = 0.0, stall: torch.Tensor | None = None, upper_wall_range: float = 0.0, hinge_z=None,
                 upper_wall_from_mm: float = WALL_FROM_MM, scene_nearer: float = 0.0, scene: torch.Tensor | None = None):
        self.shift_px, self.scale_range, self.hole_share = int(shift_px), float(scale_range), float(hole_share)
        self.background_range, self.wall_range, self.stall = float(background_range), float(wall_range), stall
        self.upper_wall_range, self.hinge_z = float(upper_wall_range), hinge_z      # hinge_z(): (N,) world z of the hinges
        self.upper_wall_from_mm = float(upper_wall_from_mm)
        self.scene_nearer, self.scene = float(scene_nearer), scene
        if self.scene_nearer and scene is None:
            raise ValueError("scene_nearer needs the scene's segmentation ids")
        self.nearer = torch.ones(n, device=device)
        if (self.wall_range or self.upper_wall_range) and stall is None:
            raise ValueError("wall_range and upper_wall_range need the stall's segmentation ids")
        if self.upper_wall_range and hinge_z is None:
            raise ValueError("upper_wall_range needs the hinge heights")
        self.wall = torch.ones(n, device=device)
        self.upper_wall = torch.ones(n, device=device)
        self.dx = torch.zeros(n, dtype=torch.long, device=device)
        self.dy = torch.zeros(n, dtype=torch.long, device=device)
        self.scale = torch.ones(n, device=device)
        self.holes = torch.zeros(n, device=device)
        self.background = torch.ones(n, device=device)
        self.draw(torch.arange(n, device=device))

    @property
    def active(self) -> bool:
        return bool(self.shift_px or self.scale_range or self.hole_share or self.background_range or self.wall_range
                    or self.upper_wall_range or self.scene_nearer)

    def draw(self, rows: torch.Tensor) -> None:
        count, device = len(rows), self.dx.device
        if self.shift_px:
            self.dx[rows] = torch.randint(-self.shift_px, self.shift_px + 1, (count,), device=device)
            self.dy[rows] = torch.randint(-self.shift_px, self.shift_px + 1, (count,), device=device)
        if self.scale_range:
            self.scale[rows] = 1 + self.scale_range * (2 * torch.rand(count, device=device) - 1)
        if self.hole_share:
            self.holes[rows] = self.hole_share * torch.rand(count, device=device)
        if self.background_range:
            self.background[rows] = 1 - self.background_range * torch.rand(count, device=device)
        if self.wall_range:
            self.wall[rows] = 1 - self.wall_range * torch.rand(count, device=device)
        if self.upper_wall_range:
            self.upper_wall[rows] = 1 - self.upper_wall_range * torch.rand(count, device=device)
        if self.scene_nearer:
            self.nearer[rows] = 1 - self.scene_nearer * torch.rand(count, device=device)

    def frame(self, processor, obs) -> torch.Tensor:
        if not self.active:
            return processor.frame(obs)
        sensor = obs["sensor_data"]["arm_realsense"]
        original = sensor["depth"]
        if self.scale_range or self.background_range or self.wall_range or self.upper_wall_range or self.scene_nearer:
            depth = original.float()
            if self.upper_wall_range:                                # the room first, then the camera's own scale error
                above = world_height(obs, original) > self.hinge_z()[:, None, None] + UPPER_WALL_ABOVE_M
                depth = nearer_wall(depth, sensor["segmentation"], self.stall, self.upper_wall[:, None, None, None], only=above,
                                    from_mm=self.upper_wall_from_mm)
            if self.wall_range:
                depth = nearer_wall(depth, sensor["segmentation"], self.stall, self.wall[:, None, None, None])
            if self.background_range:
                depth = nearer_background(depth, self.background[:, None, None, None])
            if self.scene_nearer:
                depth = torch.where(torch.isin(sensor["segmentation"], self.scene.to(sensor["segmentation"].dtype)),
                                    depth * self.nearer[:, None, None, None], depth)
            sensor["depth"] = (depth * self.scale[:, None, None, None]).round().to(original.dtype)
        try:
            image = processor.frame(obs)
        finally:
            sensor["depth"] = original
        n, channels, h, w = image.shape
        if self.shift_px:
            k = self.shift_px
            padded = torch.nn.functional.pad(image.float(), (k, k, k, k), mode="replicate")
            rows = (torch.arange(h, device=image.device)[None, :] + k - self.dy[:, None])        # content moves by +dy
            columns = (torch.arange(w, device=image.device)[None, :] + k - self.dx[:, None])
            image = padded[torch.arange(n, device=image.device)[:, None, None, None],
                           torch.arange(channels, device=image.device)[None, :, None, None],
                           rows[:, None, :, None], columns[:, None, None, :]].to(image.dtype)
        if self.hole_share:
            blocks = torch.rand(n, 1, h // 8, w // 8, device=image.device) < self.holes[:, None, None, None]
            image = torch.where(blocks.repeat_interleave(8, 2).repeat_interleave(8, 3), torch.zeros_like(image), image)
        return image


SEAT_POINTS = ("extra.hinge_pos", "extra.stop_point", "extra.obstacle_point")     # base-frame points that move with the seat
SEAT_MOVED = 0.015                              # of the rest angle: the seat has started to close (about 1.4 deg)


def seat_columns(names: list[str]) -> dict:
    """Columns of the teacher's state that `deeper_seat` reads and moves, from the env's field names."""
    columns = {field: [i for i, name in enumerate(names) if name == field]
               for field in (*SEAT_POINTS, "extra.face_to_hook", "extra.face_to_hook_lr", "extra.toilet_dir", "extra.seat")}
    sizes = {field: len(value) for field, value in columns.items()}
    if sizes != {**{field: 3 for field in SEAT_POINTS}, "extra.face_to_hook": 3, "extra.face_to_hook_lr": 6, "extra.toilet_dir": 2,
                 "extra.seat": 4}:
        raise ValueError(f"unexpected state layout: {sizes}")
    return columns


def deeper_seat(state: torch.Tensor, columns: dict, delta_m: float, gate: torch.Tensor) -> torch.Tensor:
    """The teacher's state with the seat `delta_m` farther from the robot along the toilet's own axis in the rows where
    `gate` is 1: the hinge, the stop and obstacle points and the hook points (given relative to the blade face) move, the
    robot, the wall and everything else stay. `toilet_dir` is the toilet's axis towards the robot in the base frame."""
    shift = -float(delta_m) * gate[:, None] * state[:, columns["extra.toilet_dir"]]
    out = state.clone()
    for field in SEAT_POINTS:
        out[:, columns[field][:2]] += shift
    out[:, columns["extra.face_to_hook"][:2]] += shift
    left_right = columns["extra.face_to_hook_lr"]
    out[:, left_right[0:2]] += shift
    out[:, left_right[3:5]] += shift
    return out


HOOK_ZONE_M = 0.02                              # the tip is this far past the hinge plane: the turn there is the hook
HOOK_FORWARD = 0.9                              # the forward command of the extra labels, as the teacher's approach


def extend_hook(labels: torch.Tensor, state: torch.Tensor, columns: dict, approach: torch.Tensor, turned: torch.Tensor,
                extra: torch.Tensor, steps: int) -> torch.Tensor:
    """The teacher's labels with a longer way in before the hook. `approach` (the seat has not moved yet), `turned`
    (this episode's turn has been seen) and `extra` (forward labels still to give) are per row and updated in place.
    The turn is the first label whose forward part, along the toilet's axis away from the robot, falls below half while
    the blade tip is `HOOK_ZONE_M` past the hinge plane; from it on, `steps` labels go straight on instead."""
    away = -state[:, columns["extra.toilet_dir"]]
    depth = ((state[:, 14:16] - state[:, columns["extra.hinge_pos"][:2]]) * away).sum(1)
    forward = (labels[:, :2] * away).sum(1)
    begin = approach & ~turned & (depth > HOOK_ZONE_M) & (forward < 0.5)
    extra[begin] = int(steps)
    turned |= begin
    extra[~approach] = 0                                             # the seat moves: the teacher's own labels from here
    push = extra > 0
    out = labels.clone()
    out[push, :2] = HOOK_FORWARD * away[push]
    extra[push] -= 1
    return out


def offset_camera(env, shift_px: int, scale_range: float, hole_share: float, background_range: float = 0.0,
                  wall_range: float = 0.0, upper_wall_range: float = 0.0, upper_wall_from_mm: float = WALL_FROM_MM,
                  scene_nearer: float = 0.0) -> CameraOffsets:
    """Give every episode of every row of `env` its own camera offsets, for loops that read the frames themselves (the
    vendored collectors): a row whose step count is zero has just been reset and draws new offsets."""
    u = env.unwrapped
    processor = u.depth_processor
    camera = CameraOffsets(u.num_envs, u.device, shift_px, scale_range, hole_share, background_range, wall_range,
                           stall_ids(env) if wall_range or upper_wall_range else None, upper_wall_range,
                           lambda: u._hinge[:, 2], upper_wall_from_mm, scene_nearer, scene_ids(env) if scene_nearer else None)
    inner = processor.frame

    class Plain:
        frame = staticmethod(inner)

    def frame(obs):
        fresh = (u.elapsed_steps == 0).nonzero().flatten()
        if len(fresh):
            camera.draw(fresh)
        return camera.frame(Plain, obs)

    if camera.active:
        processor.frame = frame
    return camera


def run(cfg: StudentConfig, log=print) -> str:
    """Train; returns the path of the last checkpoint. SIGTERM / SIGINT stop it after the running iteration."""
    if not 0 <= cfg.burn_in < cfg.steps_per_iter:
        raise ValueError("burn_in must be below the sequence length")
    out = Path(cfg.out)
    if (out / "metrics.jsonl").exists():
        raise ValueError(f"{out} already holds a run; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")
    teacher, teacher_ck, digest = vendored.load_teacher(cfg.teacher, device)
    action_dim, adapter = action_contract(teacher_ck)
    spec = model_spec(cfg)
    (out / "student_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "teacher_input.pt").write_bytes(Path(cfg.teacher).read_bytes())
    train_kw = vendored.environment_contract(teacher_ck, dict(cfg.env), cfg.physics_seed)
    eval_kw = dict(train_kw, physics_seed=int(cfg.eval_physics_seed))
    provenance = dict(teacher_path=str(Path(cfg.teacher).resolve()), teacher_sha256=digest,
                      input_checkpoint_sha256=vendored.checkpoint_bytes(cfg.start)[1] if cfg.start else None,
                      driver="lerobot_benchmark.distill.student", config=asdict(cfg))
    student = vendored.build_student(spec, action_dim, teacher, device)
    if cfg.start:
        initial, _ = vendored.checkpoint_bytes(cfg.start)
        student = vendored.warm_start_student(initial, spec, canonical_action_contract(teacher_ck, train_kw), device)
        student.train()
    optimizer = torch.optim.Adam(student.parameters(), lr=cfg.lr)
    stop = {"signal": None}
    old_handlers = {sig: signal.signal(sig, lambda value, frame: stop.update(signal=int(value)))
                    for sig in (signal.SIGINT, signal.SIGTERM)}
    completed = steps = 0
    latest = teacher_eval = best = None
    env = val = None

    def status(phase: str, **extra) -> None:
        (out / "status.json").write_text(json.dumps(dict(phase=phase, iteration=completed, steps=steps,
                                                         teacher_sha256=digest, **extra), indent=2))

    metadata = dict(
        adapter=adapter, env_id="StallSeatTCP-v0", env_kwargs=train_kw, evaluation_env_kwargs=eval_kw,
        teacher_sha256=digest, teacher_checkpoint=str(cfg.teacher),
        actor_inputs="depth/current+previous, robot-only proprio23, executed previous TCP action, recurrent hidden",
        privileged_data="teacher actions are labels only; excluded from actor inputs",
        auxiliary_supervision=dict(weight=0.0, dim=spec["aux_dim"], semantics="none in this stage"),
        recurrent_training="stored rollout h0 with burn-in; non-start h0 can be stale after weight updates",
        qualification=False, stage="depth-only sequence DAgger development")

    def save(name: str) -> None:
        atomic_save(dict(kind=KIND, student=student.state_dict(), model=spec, action_dim=action_dim, metadata=metadata,
                         provenance=provenance, iteration=completed, steps=steps, eval=latest, aux_spec=None,
                         teacher_eval=teacher_eval, optimizer=optimizer.state_dict(), stop_signal=stop["signal"],
                         rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all()), out / name)

    try:
        status("building_camera_environments")
        env = vendored.camera_env(cfg.num_envs, train_kw, adapter, spec, fast_kinematics=True)
        val = vendored.camera_env(cfg.num_eval_envs, eval_kw, adapter, spec, fast_kinematics=True)
        obs, _ = env.reset(seed=cfg.seed)
        u = env.unwrapped
        names = vendored.check_layout(env)
        columns = seat_columns(names) if cfg.hook_deeper_m or cfg.hook_extra_steps else None
        approach = torch.ones(u.num_envs, dtype=torch.bool, device=device)       # the seat has not moved yet this episode
        turned = torch.zeros(u.num_envs, dtype=torch.bool, device=device)        # the hook turn of this episode has come
        extra = torch.zeros(u.num_envs, dtype=torch.long, device=device)         # forward labels still to give
        seat_start = obs["state"][:, columns["extra.seat"][0]].clone() if columns else None
        if obs["state"].shape[-1] != int(teacher_ck["observation_dim"]) or env.adapter.action_dim != action_dim:
            raise ValueError("camera environment and teacher observation / action schemas differ")
        metadata["effective_adapter"] = effective_adapter_config(env.adapter)
        replay = vendored.SequenceReplay(cfg.keep_iters, spec["aux_dim"])
        memory = vendored.RecurrentMemory(student, u.num_envs, device)
        camera = CameraOffsets(u.num_envs, device, cfg.shift_px, cfg.scale_range, cfg.hole_share, cfg.background_range,
                               cfg.wall_range, stall_ids(env) if cfg.wall_range or cfg.upper_wall_range else None,
                               cfg.upper_wall_range, lambda: u._hinge[:, 2], cfg.upper_wall_from_mm, cfg.scene_nearer,
                               scene_ids(env) if cfg.scene_nearer else None)
        image = camera.frame(u.depth_processor, obs)
        start = torch.ones(u.num_envs, dtype=torch.bool, device=device)
        status("initial_teacher_and_student_evaluation")
        teacher_eval = vendored.evaluate_policy(teacher, val, cfg.eval_seed, horizon=cfg.eval_horizon)
        latest = vendored.evaluate_policy(student, val, cfg.eval_seed, student=True, horizon=cfg.eval_horizon)
        best = vendored.selection_key(latest)
        save("best.pt")
        save("last.pt")
        started = time.monotonic()
        with (out / "metrics.jsonl").open("w", buffering=1) as metrics:
            def emit(row: dict) -> None:
                line = json.dumps(row, allow_nan=False)
                metrics.write(line + "\n")
                log(line)

            emit(dict(iteration=0, teacher_eval=teacher_eval, student_eval=latest))
            for iteration in range(1, cfg.iters + 1):
                share = beta(cfg, iteration)
                chunk = {key: [] for key in ("frames", "proprio", "a_prev", "labels", "start")}
                chunk["h0"] = memory.h.detach().cpu().clone()
                chunk["previous0"] = (image if memory.previous is None else memory.previous).cpu().clone()
                outcomes = dict(episodes=0, successes=0, forbidden_contacts=0, guards=0)
                student.eval()
                with torch.no_grad():
                    for _ in range(cfg.steps_per_iter):
                        if columns is None:
                            labels = teacher.act(obs["state"]).clamp(-1, 1)
                        else:
                            approach &= obs["state"][:, columns["extra.seat"][0]] > seat_start - SEAT_MOVED
                            shown = deeper_seat(obs["state"], columns, cfg.hook_deeper_m, approach.float()) if cfg.hook_deeper_m else obs["state"]
                            labels = teacher.act(shown).clamp(-1, 1)
                            if cfg.hook_extra_steps:
                                labels = extend_hook(labels, obs["state"], columns, approach, turned, extra, cfg.hook_extra_steps)
                        proprio = obs["state"][:, :23]
                        proposal = memory.predict(image, proprio, start)
                        for key, value in (("frames", image), ("proprio", proprio), ("a_prev", memory.a_prev),
                                           ("labels", labels), ("start", start)):
                            chunk[key].append(value.detach().cpu().clone())
                        action = torch.where(torch.rand(u.num_envs, 1, device=device) < share, labels, proposal)
                        memory.executed(action)
                        obs, _, term, trunc, info = env.step(action)
                        steps += u.num_envs
                        start = term | trunc
                        outcomes["episodes"] += int(start.sum())
                        outcomes["successes"] += int((start & info["success"] & ~info["fail"]).sum())
                        outcomes["forbidden_contacts"] += int((start & info["forbidden_contact"]).sum())
                        outcomes["guards"] += int((start & info["guard_violation"]).sum())
                        if start.any():
                            ended = start.nonzero().flatten()
                            obs, _ = env.reset(options={"env_idx": ended})
                            camera.draw(ended)
                            if columns is not None:
                                approach[ended] = True
                                turned[ended] = False
                                extra[ended] = 0
                                seat_start[ended] = obs["state"][ended, columns["extra.seat"][0]]
                        image = camera.frame(u.depth_processor, obs)
                for key in ("frames", "proprio", "a_prev", "labels", "start"):
                    chunk[key] = torch.stack(chunk[key])
                replay.add(chunk)
                student.train()
                fraction = (iteration - 1) / max(1, cfg.iters - 1)
                rate = cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (1 + math.cos(math.pi * fraction))
                for group in optimizer.param_groups:
                    group["lr"] = rate
                losses = [vendored.train_batch(student, optimizer, replay.sample(cfg.batch_chunks, device), cfg.burn_in,
                                               return_metrics=True) for _ in range(cfg.grad_steps)]
                completed = iteration
                row = dict(iteration=iteration, steps=steps, beta=share,
                           **{key: float(np.mean([value[key] for value in losses])) for key in losses[0]}, lr=rate,
                           replay_chunks=len(replay.chunks), rollout=outcomes, elapsed_seconds=time.monotonic() - started)
                if iteration % cfg.eval_freq == 0 or iteration == cfg.iters:
                    student.eval()
                    latest = vendored.evaluate_policy(student, val, cfg.eval_seed, student=True, horizon=cfg.eval_horizon)
                    student.train()
                    row["eval"] = latest
                    if vendored.selection_key(latest) > best:
                        best = vendored.selection_key(latest)
                        save("best.pt")
                if cfg.snapshot_freq and iteration % cfg.snapshot_freq == 0:
                    save(f"it_{iteration:04d}.pt")
                save("last.pt")
                emit(row)
                status("training", loss=row["loss"], latest_eval=latest)
                if stop["signal"] is not None:
                    save("interrupted.pt")
                    break
        status("interrupted" if stop["signal"] is not None else "complete", latest_eval=latest, stop_signal=stop["signal"])
    except BaseException as error:
        status("failed", error=repr(error))
        raise
    finally:
        for closing in (env, val):
            if closing is not None:
                closing.close()
        for sig, previous in old_handlers.items():
            signal.signal(sig, previous)
    return str(out / "last.pt")


CORRUPTIONS = ("shift_x", "shift_y", "holes", "scale", "background", "wall", "upper_wall", "floor")


def corrupt_depth(env, kind: str, value: float, from_mm: float = WALL_FROM_MM) -> None:
    """Spoil what the student sees, for a sensitivity check (the simulation and the teacher are untouched):
    shift_x / shift_y  the 160x120 band image moved by `value` pixels (a camera crop that is off), edges repeated;
    holes              a share `value` of each frame blacked out in 8x8 blocks, new blocks every frame (no depth there);
    scale              every distance multiplied by `value` before the bands are cut (a depth scale error);
    background         what is farther than 0.5 m brought to 0.5 m + `value` x the rest (see `nearer_background`);
    wall               the stall's surfaces farther than 0.55 m brought to 0.55 m + `value` x the rest (`nearer_wall`);
    upper_wall         as `wall`, only for what is more than 5 cm above the hinge (the wall and fittings, not the bowl);
                       `from_mm` moves where it starts (0.55 m by default);
    floor              no depth on the stall's surfaces more than `value` m below the hinge (`without_floor`)."""
    if kind not in CORRUPTIONS:
        raise ValueError(f"corruption is one of {CORRUPTIONS}")
    processor = env.unwrapped.depth_processor
    inner = processor.frame
    stall = stall_ids(env) if kind in ("wall", "upper_wall", "floor") else None

    def frame(obs):
        if kind in ("scale", "background", "wall", "upper_wall", "floor"):
            sensor = obs["sensor_data"]["arm_realsense"]
            original = sensor["depth"]
            if kind == "scale":
                depth = original.float() * float(value)
            elif kind == "background":
                depth = nearer_background(original, float(value))
            elif kind == "wall":
                depth = nearer_wall(original, sensor["segmentation"], stall, float(value))
            elif kind == "upper_wall":
                above = world_height(obs, original) > env.unwrapped._hinge[:, 2, None, None] + UPPER_WALL_ABOVE_M
                depth = nearer_wall(original, sensor["segmentation"], stall, float(value), only=above, from_mm=float(from_mm))
            else:
                depth = without_floor(obs, original, sensor["segmentation"], stall, env.unwrapped._hinge[:, 2], float(value))
            sensor["depth"] = depth.round().to(original.dtype)
            try:
                return inner(obs)
            finally:
                sensor["depth"] = original
        image = inner(obs)
        if kind == "holes":
            n, _, h, w = image.shape
            blocks = torch.rand(n, 1, h // 8, w // 8, device=image.device) < float(value)
            mask = blocks.repeat_interleave(8, 2).repeat_interleave(8, 3)
            return torch.where(mask, torch.zeros_like(image), image)
        pixels = int(round(value))
        if pixels == 0:
            return image
        left, top = (max(pixels, 0), 0) if kind == "shift_x" else (0, max(pixels, 0))
        right, bottom = (max(-pixels, 0), 0) if kind == "shift_x" else (0, max(-pixels, 0))
        padded = torch.nn.functional.pad(image.float(), (left, right, top, bottom), mode="replicate")
        h, w = image.shape[2:]
        return padded[:, :, bottom:bottom + h, right:right + w].to(image.dtype)

    processor.frame = frame


@torch.no_grad()
def evaluate(checkpoint: Path | str, *, num_envs: int, seed: int, physics_seed: int, overrides: dict | None = None,
             horizon: int = HORIZON, depth_noise: str | None = None, corruption: tuple | None = None) -> dict:
    """The student alone on its training env with another cohort (first episode per row, the vendored success rule).
    `depth_noise` swaps the depth noise model it was trained with (v1, v3, v4, mix_v3_v4); `corruption` spoils its
    input further (see `corrupt_depth`)."""
    ck, digest = vendored.checkpoint_bytes(checkpoint)
    student = vendored.load_tcp_student(ck, "cuda")
    _, adapter = action_contract(ck)
    kwargs = dict(ck["metadata"]["env_kwargs"], **(overrides or {}), physics_seed=int(physics_seed))
    spec = dict(ck["model"], depth_noise=depth_noise or ck["model"]["depth_noise"])
    env = vendored.camera_env(num_envs, kwargs, adapter, spec, fast_kinematics=True)
    begin = time.monotonic()
    try:
        if corruption is not None:
            corrupt_depth(env, *corruption)
        result = vendored.evaluate_policy(student, env, int(seed), student=True, horizon=horizon)
    finally:
        env.close()
    result.update(checkpoint_sha256=digest, iteration=ck.get("iteration"), seed=int(seed), physics_seed=int(physics_seed),
                  overrides=dict(overrides or {}), depth_noise=spec["depth_noise"],
                  corruption=None if corruption is None else list(corruption), wall_seconds=round(time.monotonic() - begin, 1))
    return result


def status(run: Path | str) -> dict:
    """Where a run stands, from its `metrics.jsonl`."""
    path = Path(run) / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    training = [r for r in rows if r.get("iteration")]
    evals = [dict(iteration=r["iteration"], **_groups(r["eval"])) for r in training if "eval" in r]
    out = dict(run=str(run), iterations=len(training), evals=evals[-6:])
    if rows and "teacher_eval" in rows[0]:
        out.update(teacher=_groups(rows[0]["teacher_eval"]), untrained=_groups(rows[0]["student_eval"]))
    if training:
        last, recent = training[-1], training[-20:]
        out.update(steps=last["steps"], beta=last["beta"], hours=round(last["elapsed_seconds"] / 3600, 2),
                   action_loss=float(np.mean([r["action_loss"] for r in recent])),
                   rollout={key: sum(r["rollout"][key] for r in recent) for key in last["rollout"]})
    return out


def _groups(result: dict) -> dict:
    free, held = result["by_group"]["free"], result["by_group"]["held"]
    return dict(free=f"{free['successes']}/{free['episodes']}", held=f"{held['successes']}/{held['episodes']}",
                contacts=result["forbidden_contacts"], guards=result["guards"], timeouts=result["timeouts"])


def format_status(s: dict) -> str:
    def line(name: str, g: dict) -> str:
        return (f"  {name}: free {g['free']}, held {g['held']}, contacts {g['contacts']}, guards {g['guards']}, "
                f"timeouts {g['timeouts']}")

    if not s["iterations"]:
        lines = [f"{s['run']}: iteration 0"]
    else:
        r = s["rollout"]
        lines = [f"{s['run']}: iteration {s['iterations']}, {s['steps'] / 1e6:.2f}M steps, {s['hours']} h, the teacher drives "
                 f"{s['beta']:.0%} of the steps, action loss {s['action_loss']:.4f}; last 20 iterations of rollouts: "
                 f"{r['successes']}/{r['episodes']} episodes closed, {r['forbidden_contacts']} forbidden contacts, {r['guards']} guards"]
    if "teacher" in s:
        lines += [line("teacher on the evaluation rows", s["teacher"]), line("student before training", s["untrained"])]
    lines += [line(f"student at iteration {e['iteration']}", e) for e in s["evals"]]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- the seat-down ending
@dataclass
class AuxConfig:
    """The vendored `tcp_student_aux` settings: a `release_v1` head trained alone on the frozen student."""
    out: str
    student: str                                # a tcp_recurrent_depth checkpoint without an aux head
    seed: int = 61_001
    physics_seed: int = 62_001
    num_envs: int = 64
    steps: int = 2700                           # about three horizons per row
    noise_std: float = 0.05                     # on the executed action of `noise_fraction` of the rows, for coverage
    noise_fraction: float = 0.5
    lr: float = 1e-3
    epochs: int = 30
    batch: int = 4096
    val_envs: int = 32
    val_steps: int = 1800
    val_seed: int = 63_001
    val_physics_seed: int = 64_001
    image_only: bool = False                    # the head reads the image features alone (`aux_proprio` false)
    # camera offsets per episode while the training rows are collected, as in `StudentConfig` (validation stays clean)
    shift_px: int = 0
    scale_range: float = 0.0
    hole_share: float = 0.0
    background_range: float = 0.0
    wall_range: float = 0.0
    upper_wall_range: float = 0.0
    upper_wall_from_mm: float = WALL_FROM_MM
    scene_nearer: float = 0.0
    # extra training rows on seats nothing can move (every seat held, brake `stuck_ratio_range` x the seat's weight
    # torque), as a share of `steps`: the arm goes through its motion and the seat stays up
    stuck_fraction: float = 0.0
    stuck_ratio_range: tuple[float, float] = (6.0, 10.0)


def train_aux(cfg: AuxConfig, log=print) -> str:
    """The head the robot's seat-down rule reads (seat angle, closed, speed, blade clearance), on the frozen actor's
    features. The actor is copied bit for bit; rows run on 3 s past the simulator's success, as on the robot. Returns
    the path of `student_aux.pt`. The vendored `tcp_student_aux.main` with this project's output directory.

    In the student's own rollouts the arm's pose nearly tells the seat's angle (the blade rests on the seat), so a head
    that also reads the robot values can lean on them; `image_only` leaves it the image features, the robot's control
    loads either. `stuck_fraction` adds rows where that link is broken: seats that stay up whatever the arm does."""
    from toilet_seat_rl import tcp_student_aux as aux
    from toilet_seat_rl.auxiliary import ReleaseTargets

    out = Path(cfg.out)
    if (out / "student_aux.pt").exists():
        raise ValueError(f"{out} already holds an aux head; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")
    ck, digest = vendored.checkpoint_bytes(cfg.student)
    if ck.get("kind") != KIND or int(ck["model"].get("aux_dim", 0)) != 0:
        raise ValueError(f"expected a {KIND} student without an aux head")
    dim, adapter = action_contract(ck)
    spec = dict(ck["model"], aux_dim=ReleaseTargets.dim, aux_proprio=not cfg.image_only)
    original = vendored.build_student(ck["model"], dim, device=device)
    original.load_state_dict(ck["student"])
    original.eval()
    student = vendored.build_student(spec, dim, device=device)
    missing = student.load_state_dict(ck["student"], strict=False)
    if missing.unexpected_keys or not missing.missing_keys or any(not k.startswith("aux.") for k in missing.missing_keys):
        raise ValueError(f"only the aux head may be new: {missing}")
    for name, parameter in student.named_parameters():
        parameter.requires_grad_(name.startswith("aux."))
    student.eval()
    began = time.monotonic()
    kwargs = dict(ck["metadata"]["env_kwargs"], physics_seed=int(cfg.physics_seed))
    env = vendored.camera_env(cfg.num_envs, kwargs, adapter, spec, fast_kinematics=True)
    try:
        index = aux.label_indices(vendored.check_layout(env))
        offset_camera(env, cfg.shift_px, cfg.scale_range, cfg.hole_share, cfg.background_range, cfg.wall_range,
                          cfg.upper_wall_range, cfg.upper_wall_from_mm, cfg.scene_nearer)
        x, y, episodes = aux.collect(student, env, cfg.steps, cfg.seed, cfg.noise_std, cfg.noise_fraction, index, device)
    finally:
        env.close()
    stuck_rows = 0
    if cfg.stuck_fraction > 0:
        stuck = dict(kwargs, held_assignment="bernoulli", held_probability=1.0, physics_seed=int(cfg.physics_seed) + 1,
                     held_torque_ratio_range=[float(v) for v in cfg.stuck_ratio_range])
        env = vendored.camera_env(cfg.num_envs, stuck, adapter, spec, fast_kinematics=True)
        try:
            offset_camera(env, cfg.shift_px, cfg.scale_range, cfg.hole_share, cfg.background_range, cfg.wall_range,
                          cfg.upper_wall_range, cfg.upper_wall_from_mm, cfg.scene_nearer)
            sx, sy, _ = aux.collect(student, env, max(1, int(cfg.steps * cfg.stuck_fraction)), cfg.seed + 1, cfg.noise_std,
                                    cfg.noise_fraction, index, device)
        finally:
            env.close()
        stuck_rows = len(sx)
        x, y = torch.cat([x, sx]), torch.cat([y, sy])
    val = vendored.camera_env(cfg.val_envs, dict(kwargs, physics_seed=int(cfg.val_physics_seed)), adapter, spec, fast_kinematics=True)
    try:
        vx, vy, val_episodes = aux.collect(student, val, cfg.val_steps, cfg.val_seed, 0.0, 0.0, index, device)
        obs, _ = val.reset(seed=cfg.val_seed + 1)                   # the actor is unchanged: same actions on fresh frames
        image = val.unwrapped.depth_processor.frame(obs)
        image, proprio = torch.cat([image, image], 1), obs["state"][:, :23]
        a0, h0 = torch.zeros(len(proprio), dim, device=device), student.initial(len(proprio), device)
        with torch.no_grad():
            same = float((original.step(image, proprio, a0, h0)[0] - student.step(image, proprio, a0, h0)[0]).abs().max())
    finally:
        val.close()
    if same != 0.0:
        raise RuntimeError(f"the actor changed: max |delta action| {same}")
    width = student.aux[0].in_features                              # features are [image 256, robot values 128]
    x, vx = x[:, :width], vx[:, :width]
    optimizer = torch.optim.Adam(student.aux.parameters(), lr=cfg.lr)
    epochs = []
    for epoch in range(cfg.epochs):
        student.aux.train()
        losses = []
        for rows in torch.randperm(len(x), device=device).split(cfg.batch):
            loss = (student.aux(x[rows]) - y[rows]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        student.aux.eval()
        with torch.no_grad():
            predicted = torch.cat([student.aux(part) for part in vx.split(65536)])
        epochs.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), val_loss=float((predicted - vy).square().mean())))
        log(json.dumps(epochs[-1]))
    report = dict(student=str(Path(cfg.student).resolve()), student_sha256=digest, train_rows=len(x), stuck_rows=stuck_rows,
                  train_episodes_ended=episodes,
                  val_rows=len(vx), val_episodes_ended=val_episodes, actor_max_abs_action_change=same, epochs=epochs,
                  validation_fields=aux.field_report(predicted, vy), seconds=time.monotonic() - began)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    result = dict(ck)
    result.update(student=student.state_dict(), model=spec,
                  aux_spec=dict(version="release_v1", fields=ReleaseTargets.fields,
                                labels="per row: theta=atan2(sin,cos); seat_angle_over_stop=theta/row rest angle; released uses row balance angle",
                                note="aux head trained alone on the frozen actor features; actor identical to the input student"),
                  aux_training=dict(input_sha256=digest, config=asdict(cfg), report=report))
    atomic_save(result, out / "student_aux.pt")
    return str(out / "student_aux.pt")


@dataclass
class DoneRule:
    """The robot's seat-down ending on the aux head (the `sd_tcp_rl` defaults of bcr_dnn_py)."""
    closed: float = 0.8
    omega_rad_s: float = 0.6
    dist_m: float = 0.05
    steps: int = 8


def audit(checkpoint: Path | str, *, episodes: int = 510, batch_size: int = 102, seed: int = 680_101, physics_seed: int = 690_101,
          noise: str = "v3", rule: DoneRule | None = None, post_success_steps: int = 60, overrides: dict | None = None,
          corruption: tuple[str, float] | None = None, log=print) -> dict:
    """The vendored robot audit on the student's own training env: the student acts as the robot's control would and
    the seat-down rule is applied to its aux head every step; a row runs on past the simulator's success until the
    rule fires, a failure, the horizon or `post_success_steps`. Returns the vendored summary plus the rows.
    `corruption` spoils what the student sees (see `corrupt_depth`): what the rule does when the camera is off."""
    from omegaconf import OmegaConf

    from toilet_seat_rl import tcp_robot_audit as vendored_audit

    ck, digest = vendored.checkpoint_bytes(checkpoint)
    if ck.get("kind") != KIND or int(ck["model"].get("aux_dim", 0)) != 10:
        raise ValueError("needs a tcp_recurrent_depth student with a release_v1 aux head")
    cfg = OmegaConf.create(dict(noise=noise, done=asdict(rule or DoneRule()), post_success_steps=int(post_success_steps)))
    student = vendored.load_tcp_student(ck, "cuda")

    def own_env(metadata, *, split, physics_seed):                 # the vendored audit asks for the fixed stall benchmark
        return dict(metadata["env_kwargs"], **(overrides or {}), physics_seed=int(physics_seed))

    def spoiled_env(*args, **kwargs):
        env = stock_env(*args, **kwargs)
        corrupt_depth(env, *corruption)
        return env

    stock, stock_env = vendored_audit.environment_for_evaluation, vendored_audit.camera_env
    vendored_audit.environment_for_evaluation = own_env
    if corruption is not None:
        vendored_audit.camera_env = spoiled_env
    rows, began = [], time.monotonic()
    try:
        for index, offset in enumerate(range(0, episodes, batch_size)):
            rows += vendored_audit.run_batch(student, ck, cfg, min(batch_size, episodes - offset), seed + index,
                                             physics_seed + index, torch.device("cuda"))
            log(json.dumps(dict(batch=index, done=len(rows), successes=sum(r["outcome"] == "success" for r in rows),
                                seconds=round(time.monotonic() - began))))
    finally:
        vendored_audit.environment_for_evaluation, vendored_audit.camera_env = stock, stock_env
    summary = dict(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=digest, seed=int(seed),
                   physics_seed=int(physics_seed), batch_size=int(batch_size),
                   corruption=None if corruption is None else list(corruption), **vendored_audit.summarize(rows, cfg))
    return dict(summary=summary, rows=rows, fires=fires(rows))


def fires(rows: list[dict]) -> dict:
    """What the seat-down rule did over audit rows, by where the seat was when it fired. The vendored outcome
    `fired_before_success` only says the rule fired before the simulator's 15-step hold ended."""
    fired = [r for r in rows if r["fire_step"] >= 0]
    theta = [r["fire_state"]["theta_deg"] for r in fired]
    clearance = [r["fire_state"]["clearance_m"] for r in fired]
    lag = [r["fire_step"] + 1 - r["first_closed_step"] for r in fired if r["first_closed_step"] >= 0]
    closed_unfired = [r for r in rows if r["fire_step"] < 0 and r["first_closed_step"] >= 0
                      and r["outcome"] in ("not_fired", "timeout")]
    return dict(episodes=len(rows), fired=len(fired), fired_free=sum(not r["held"] for r in fired),
                fired_held=sum(r["held"] for r in fired),
                fired_seat_above_2_deg=sum(t > 2 for t in theta), fired_seat_above_10_deg=sum(t > 10 for t in theta),
                seat_at_fire_max_deg=round(max(theta), 2) if theta else None,
                fired_before_the_seat_was_ever_closed=sum(r["first_closed_step"] < 0 for r in fired),
                fired_blade_closer_than_5_cm=sum(c < 0.05 for c in clearance),
                fired_blade_closer_than_4_cm=sum(c < 0.04 for c in clearance),
                steps_from_closed_to_fire_median=float(np.median(lag)) if lag else None,
                seat_closed_but_never_fired=len(closed_unfired),
                failed_before_the_rule=sum(r["fire_step"] < 0 and r["outcome"] in ("forbidden_contact", "guard",
                                                                                 "contact_after_success") for r in rows),
                seat_never_closed_no_fire=sum(r["fire_step"] < 0 and r["first_closed_step"] < 0
                                              and r["outcome"] == "timeout" for r in rows))


# ------------------------------------------------------------------------------------- how the student moves and sees
def _quartiles(values) -> list[float] | None:
    ordered = sorted(float(v) for v in values)
    return [round(ordered[int(q * (len(ordered) - 1))], 3) for q in (0.25, 0.5, 0.75, 0.9)] if ordered else None


@torch.no_grad()
def motion(checkpoint: Path | str, teacher: Path | str, *, num_envs: int = 102, seed: int = 121_001, physics_seed: int = 131_001,
           overrides: dict | None = None, horizon: int = HORIZON) -> dict:
    """The student against its teacher on the same episodes of the student's env: outcomes, time, how much the command
    changes from one step to the next, and the forces on the seat. Both drive deterministically; the student sees depth
    with the noise it was trained on, the teacher the privileged state."""
    ck, _ = vendored.checkpoint_bytes(checkpoint)
    student = vendored.load_tcp_student(ck, "cuda")
    state_policy, _, _ = vendored.load_teacher(teacher, torch.device("cuda"))
    _, adapter = action_contract(ck)
    kwargs = dict(ck["metadata"]["env_kwargs"], **(overrides or {}), physics_seed=int(physics_seed))
    report = dict(checkpoint=str(checkpoint), teacher=str(teacher), iteration=ck.get("iteration"), seed=int(seed),
                  physics_seed=int(physics_seed), num_envs=int(num_envs), overrides=dict(overrides or {}))
    for name in ("teacher", "student"):
        env = vendored.camera_env(num_envs, kwargs, adapter, ck["model"], fast_kinematics=True)
        try:
            with torch.random.fork_rng():
                torch.manual_seed(int(seed) + 1_000_000)             # the vendored evaluators' fixed sensor noise
                report[name] = _drive(env, student if name == "student" else state_policy, name == "student", seed, horizon)
        finally:
            env.close()
    return report


def _drive(env, policy, is_student: bool, seed: int, horizon: int) -> dict:
    u = env.unwrapped
    obs, _ = env.reset(seed=int(seed))
    n, device = u.num_envs, u.device
    held = u._held.clone()
    memory = vendored.RecurrentMemory(policy, n, device) if is_student else None
    start = torch.ones(n, dtype=torch.bool, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    zeros = lambda: torch.zeros(n, device=device)                     # noqa: E731
    change_sum, change_max, jumps, alive_steps, blade_peak, body_peak, speed_peak = (zeros() for _ in range(7))
    steps = torch.full((n,), horizon, dtype=torch.long, device=device)
    outcome = ["timeout"] * n
    previous = None
    for t in range(horizon):
        if is_student:
            action = memory.predict(u.depth_processor.frame(obs), obs["state"][:, :23], start)
            start.zero_()
        else:
            action = policy.act(obs["state"]).clamp(-1, 1)
        action = torch.where(done[:, None], torch.zeros_like(action), action)
        if is_student:
            memory.executed(action)
        live = (~done).float()
        if previous is not None:
            change = (action - previous).norm(dim=-1)                # in action units: 1 = the whole per-step range of one axis
            change_sum += live * change
            change_max = torch.maximum(change_max, live * change)
            jumps += live * (change > 0.5)
        previous = action.clone()
        alive_steps += live
        obs, _, term, trunc, info = env.step(action)
        blade_peak = torch.maximum(blade_peak, live * info["blade_seat_force"])
        if "body_seat_force" in info:                                # reported only where the env allows that contact
            body_peak = torch.maximum(body_peak, live * info["body_seat_force"])
        speed_peak = torch.maximum(speed_peak, live * info["tip_speed"])
        end = ~done & (term | trunc | (t == horizon - 1))
        for i in torch.nonzero(end).flatten().tolist():
            if bool(info["success"][i]) and not bool(info["fail"][i]):
                outcome[i] = "success"
            elif bool(info["fail"][i]):
                outcome[i] = "contact" if bool(info["forbidden_contact"][i]) else "guard"
            steps[i] = t + 1
        done |= end
        if bool(done.all()):
            break
    mean_change = (change_sum / alive_steps.clamp(min=1)).tolist()
    table = {}
    for group, mask in (("free", ~held), ("held", held)):
        rows = torch.nonzero(mask).flatten().tolist()
        closed = [i for i in rows if outcome[i] == "success"]
        table[group] = dict(
            episodes=len(rows), outcomes={k: sum(outcome[i] == k for i in rows) for k in ("success", "contact", "guard", "timeout")},
            seconds_closed_q25_50_75_90=_quartiles(float(steps[i]) / 15 for i in closed),
            command_change_mean_q25_50_75_90=_quartiles(mean_change[i] for i in rows),
            command_change_max_q25_50_75_90=_quartiles(float(change_max[i]) for i in rows),
            steps_with_a_jump_over_half_range=int(sum(float(jumps[i]) for i in rows)),
            blade_peak_n_closed_q25_50_75_90=_quartiles(float(blade_peak[i]) for i in closed),
            tool_body_peak_n_q25_50_75_90=_quartiles(float(body_peak[i]) for i in rows),
            tip_speed_peak_m_s_q25_50_75_90=_quartiles(float(speed_peak[i]) for i in rows))
    table["rows"] = [dict(row=i, held=bool(held[i]), outcome=outcome[i], steps=int(steps[i]), stall=str(u.env_toilets[i]))
                     for i in range(n)]
    return table


REAL_REST_RAD = math.radians(96.0)              # the rest angle the robot export uses to print the seat angle


@torch.no_grad()
def replay_real(checkpoint: Path | str, runs: list[Path | str], rule: DoneRule | None = None) -> list[dict]:
    """The student on step dumps of the robot's `sd_tcp_rl` control (`<run>/step_NNNN.npz`: the 12-channel band image the
    robot fed its policy, the 23 robot values, the action it executed, that policy's own aux readings). Open loop: the
    frames are the ones the recorded policy's motion produced, and the memory is given the recorded executed action, as
    the robot's control would give it. Per run: the per-step readings of the aux head (if the checkpoint has one), the
    step the seat-down rule would fire, and how the commanded translation compares with the recorded one."""
    rule = rule or DoneRule()
    ck, _ = vendored.checkpoint_bytes(checkpoint)
    student = vendored.load_tcp_student(ck, "cuda")
    has_aux = int(ck["model"].get("aux_dim", 0)) == 10
    out = []
    for run in runs:
        files = sorted(Path(run).glob("step_*.npz"))
        h = student.initial(1, "cuda")
        a_prev = torch.zeros(1, student.act_dim, device="cuda")
        streak, fire = 0, -1
        trace = dict(action=[], recorded_action=[], theta_deg=[], closed=[], omega=[], clearance=[], recorded_closed=[],
                     recorded_theta_deg=[])
        for index, file in enumerate(files):
            step = np.load(file, allow_pickle=True)
            if index == 0 or bool(step["memory_reset"]):
                h.zero_()
                a_prev.zero_()
            image = torch.as_tensor(step["image"], device="cuda")[None]
            proprio = torch.as_tensor(step["proprio"], dtype=torch.float32, device="cuda")[None]
            action, aux, h = student.step(image, proprio, a_prev, h)
            recorded = torch.as_tensor(np.asarray(step["tcp_action"], dtype=np.float32), device="cuda")[None].clamp(-1, 1)
            a_prev = recorded
            trace["action"].append(action[0].clamp(-1, 1).cpu().numpy())
            trace["recorded_action"].append(recorded[0].cpu().numpy())
            trace["recorded_closed"].append(float(step["pred_closed"]))
            trace["recorded_theta_deg"].append(math.degrees(float(step["pred_theta_rad"])))
            if has_aux:
                values = aux[0].tolist()
                closed, omega, clearance = values[5], values[3] * 4, values[4] * 0.2
                trace["theta_deg"].append(math.degrees(values[0] * REAL_REST_RAD))
                trace["closed"].append(closed)
                trace["omega"].append(omega)
                trace["clearance"].append(clearance)
                streak = streak + 1 if closed >= rule.closed and abs(omega) <= rule.omega_rad_s and clearance >= rule.dist_m else 0
                if streak >= rule.steps and fire < 0:
                    fire = index
        own, old = np.stack(trace["action"]), np.stack(trace["recorded_action"])
        norms = np.linalg.norm(own[:, :3], axis=1) * np.linalg.norm(old[:, :3], axis=1)
        cosine = (own[:, :3] * old[:, :3]).sum(1) / np.maximum(norms, 1e-6)
        out.append(dict(run=str(run), steps=len(files), fire_step=fire, has_aux=has_aux,
                        closed_max=max(trace["closed"]) if has_aux else None,
                        recorded_closed_max=max(trace["recorded_closed"]),
                        translation_command_mean=float(np.linalg.norm(own[:, :3], axis=1).mean()),
                        recorded_translation_command_mean=float(np.linalg.norm(old[:, :3], axis=1).mean()),
                        cosine_with_recorded_first_5s=float(cosine[:75].mean()), cosine_with_recorded=float(cosine.mean()),
                        trace={key: np.asarray(value).tolist() for key, value in trace.items() if key not in ("action", "recorded_action")},
                        action=own.tolist(), recorded_action=old.tolist()))
    return out


def export_robot(checkpoint: Path | str, name: str) -> Path:
    """`outputs/export/<name>/` for the robot's `sd_tcp_rl` control: `checkpoint.pt` (plain tensors, format
    `sd_tcp_rl_v1`), `golden.npz` (reference steps for the robot-side port) and `metadata.json`. The vendored
    `tcp_robot_export.main`, whose output root is pointed at this project for the call."""
    from lerobot_benchmark.paths import REPO
    from toilet_seat_rl import tcp_robot_export as robot

    stock = robot.ROOT
    robot.ROOT = REPO
    try:
        robot.main(str(checkpoint), name)
    finally:
        robot.ROOT = stock
    return REPO / "outputs" / "export" / name
