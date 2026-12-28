"""The vendored TCP environment (StallSeatTCP-v0: stream controller, TCP7 wrapper, 96-D state) with the benchmark's
policy cameras, so the DiT can label the states a TCP7 policy visits.

Nothing about control, physics, observations, success or termination is changed: `DitTeacherSeatEnv` only puts
BenchRenderMixin (cameras, lighting, per-stall appearance, contact classification) in front of the vendored class.
"""
from __future__ import annotations

import gymnasium as gym

from lerobot_benchmark.paths import SD_V2, ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from lerobot_benchmark.sim import envs as bench_envs  # noqa: E402  (registers the bench agents, puts legacy/ on sys.path)
from lerobot_benchmark.sim.seat_sim import SMALL_GPU_MEMORY  # noqa: E402
from mani_skill.utils.registration import register_env  # noqa: E402
from toilet_seat_rl.stall_env import HORIZON  # noqa: E402
from toilet_seat_rl.tcp_env import TCPActionWrapper, TCPSeatEnv  # noqa: E402

TCP_ENV_ID = "StallSeatTCP-v0"
CAMERA_ENV_ID = "DitTeacherSeatTCP-v0"
ADAPTER = {"nullspace_action": True}          # the TCP7 contract of tcp_dagger.yaml
START_STATES = ["sd_right"]                   # the robot's SeatDown observe state: the only start the DiT was trained from
TEACHER_CONFIG = "tcp_full"                   # hydra chain tcp_full -> tcp_dagger -> tcp_push -> base


@register_env(CAMERA_ENV_ID, max_episode_steps=HORIZON)
class DitTeacherSeatEnv(bench_envs.BenchRenderMixin, TCPSeatEnv):
    """StallSeatTCP-v0 plus the three policy cameras. The vendored agent, stream controller, caps and guards stay."""


def _compose(config_name: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    previous = GlobalHydra.instance().is_initialized()
    if previous:
        raise RuntimeError("hydra is already initialised in this process; compose the teacher config before that")
    try:
        with initialize_config_dir(config_dir=str(SD_V2 / "configs"), version_base="1.3"):
            return compose(config_name)
    finally:
        GlobalHydra.instance().clear()


_CACHE: dict[str, dict] = {}


def vendored_config(name: str) -> dict:
    """A resolved config of the vendored project (configs/<name>.yaml with its defaults chain) as plain containers."""
    if name not in _CACHE:
        from omegaconf import OmegaConf

        _CACHE[name] = OmegaConf.to_container(_compose(name), resolve=True)
    return _copy(_CACHE[name])


def teacher_config() -> dict:
    """The resolved vendored `tcp_full` config (env, adapter, evaluation, dagger) as plain containers."""
    cfg = vendored_config(TEACHER_CONFIG)
    return {key: cfg[key] for key in ("env", "adapter", "evaluation", "dagger")}


def _copy(value):
    import copy

    return copy.deepcopy(value)


def teacher_env_kwargs(physics_seed: int | None = None, **overrides) -> dict:
    """kwargs of StallSeatTCP-v0 for the teacher: the vendored `tcp_full` env with the DiT's start pose.

    This is the environment the teacher is meant for and what goes into the checkpoint's `metadata.env_kwargs`;
    collection-only deviations (e.g. terminate_on_contact=False) are passed as overrides and recorded separately."""
    kwargs = teacher_config()["env"]
    kwargs["start_states"] = list(START_STATES)
    if physics_seed is not None:
        kwargs["physics_seed"] = int(physics_seed)
    kwargs.update(overrides)
    return kwargs


def _wrap(env, fast_kinematics: bool):
    env = TCPActionWrapper(env, **ADAPTER)
    if fast_kinematics:
        from toilet_seat_rl.tcp_fast_kinematics import install

        install(env)
    return env


def make_camera_env(num_envs: int, physics_seed: int, *, fast_kinematics: bool = True, render: dict | None = None,
                    **overrides):
    """The TCP env with cameras (obs_mode='state': images are rendered separately by a CameraRig)."""
    kwargs = teacher_env_kwargs(physics_seed, **overrides)
    env = gym.make(CAMERA_ENV_ID, num_envs=int(num_envs), obs_mode="state", sim_backend="physx_cuda",
                   control_mode="pd_joint_delta_pos", sim_config=dict(gpu_memory_config=SMALL_GPU_MEMORY),
                   **(render or {}), **kwargs)
    return _wrap(env, fast_kinematics)


def make_state_env(num_envs: int, physics_seed: int, *, fast_kinematics: bool = True, **overrides):
    """The vendored StallSeatTCP-v0 itself, built the way tcp_dagger.py builds it (no cameras)."""
    kwargs = teacher_env_kwargs(physics_seed, **overrides)
    env = gym.make(TCP_ENV_ID, num_envs=int(num_envs), obs_mode="state", sim_backend="physx_cuda",
                   control_mode="pd_joint_delta_pos", **kwargs)
    return _wrap(env, fast_kinematics)
