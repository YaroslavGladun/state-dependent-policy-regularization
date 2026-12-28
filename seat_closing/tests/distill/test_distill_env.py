"""The TCP env with cameras: it is the vendored StallSeatTCP-v0 (layout, controller, physics), the frame chain of the
labels is right, and a cohort collected with a stub DiT has the documented shape and end-of-task behaviour."""
import numpy as np
import pytest
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.dagger import COLLECTION_OVERRIDES, ROW_KEYS, Teacher, collect_cohort, merge, summarise
from lerobot_benchmark.distill.env import make_camera_env, make_state_env
from lerobot_benchmark.distill.expert import DitStepExpert
from lerobot_benchmark.sim.camera_rig import CameraRig

pytestmark = pytest.mark.gpu
N, PHYSICS_SEED, SEED = 2, 9, 5


class StubDit:
    """Stands in for SeatPolicy.label_batch: the chunk is the current camera pose moving 4 mm per slot along -z of
    link_base; the end-of-task probability jumps to 1 once `eot_after` batches were labelled."""
    eot_threshold = 0.9

    def __init__(self, eot_after: int | None = None):
        self.calls, self.eot_after, self.seeds = 0, eot_after, []

    def label_batch(self, observations, noise_seeds):
        self.calls += 1
        self.seeds.append(list(noise_seeds))
        poses = np.stack([np.repeat(o.camera_in_arm_base[None], 16, axis=0) for o in observations]).astype(np.float64)
        poses[:, :, 2, 3] -= 0.004 * (np.arange(16) + 1)
        for o in observations:
            assert o.arm_color.shape == (480, 640, 3) and o.arm_color.dtype == np.uint8
            assert o.arm_depth.shape == (480, 640, 3) and o.front_bottom.shape == (480, 640, 3)
        fired = self.eot_after is not None and self.calls > self.eot_after
        return poses, np.zeros((len(observations), 16, 9), np.float32), np.full(len(observations), float(fired))


def actions(steps: int, device) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return (torch.rand(steps, N, 7, generator=generator) * 1.2 - 0.6).to(device)


def rollout(env, steps: int = 25) -> torch.Tensor:
    obs, _ = env.reset(seed=SEED)
    out = [obs.clone()]
    for action in actions(steps, obs.device):
        obs, *_ = env.step(action)
        out.append(obs.clone())
    return torch.stack(out).cpu()


def test_the_camera_env_is_the_vendored_tcp_env():
    env = make_state_env(N, PHYSICS_SEED)
    try:
        first = rollout(env)
        again = rollout(env)
    finally:
        env.close()
    env = make_camera_env(N, PHYSICS_SEED)
    try:
        u = env.unwrapped
        schema.check(env)
        assert tuple(u.solver_iterations) == (15, 1) and u.agent.control_mode == "pd_joint_delta_pos"
        assert type(u._arm_ctrl()).__name__ == "StreamJointPosController" and env.adapter.action_dim == 7
        assert env.adapter.tip_speed_cap == 0.15 and u.terminate_on_contact is True
        with_cameras = rollout(env)
    finally:
        env.close()
    assert first.shape == (26, N, schema.STATE_DIM)
    assert torch.equal(first[0], with_cameras[0])                       # the same reset
    # the same physics: no further apart than the vendored env is from its own repetition (plus float noise)
    own = float((first - again).abs().max())
    assert float((first - with_cameras).abs().max()) <= max(10 * own, 1e-4)


@pytest.fixture(scope="module")
def env():
    e = make_camera_env(N, PHYSICS_SEED, **COLLECTION_OVERRIDES)
    yield e
    e.close()


def test_a_chunk_that_stays_at_the_camera_is_the_zero_label(env):
    env.reset(seed=SEED)
    rig = CameraRig(env.unwrapped, noise_seed=SEED)
    rig.reset(SEED)
    expert = DitStepExpert(env, rig, StubDit(), slot=3)
    here = expert.tip_target(rig.camera_pose().to(env.adapter.dtype))
    assert float((here - env.adapter.pose(env.unwrapped.agent.robot.qpos)).abs().max()) < 1e-4   # camera -> tip -> root
    assert torch.allclose(expert.root_from_arm_base[:3, 3].cpu(), torch.tensor([0.425, 0.0, 0.451]), atol=1e-5)
    labels = expert(torch.arange(N, device=env.unwrapped.device))
    # slot 3 of the stub is 16 mm below the camera along z of link_base (= z of the adapter frame): saturated, straight down
    assert torch.allclose(labels.action.cpu(), torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]] * N), atol=2e-3)
    assert bool(labels.saturated.all()) and labels.chunk.shape == (N, 16, 9) and labels.camera.shape == (N, 4, 4)
    near = DitStepExpert(env, rig, StubDit(), slot=0)(torch.arange(N, device=env.unwrapped.device))
    assert torch.allclose(near.action.cpu()[:, 2], torch.full((N,), -0.4), atol=2e-3) and not bool(near.saturated.any())


def test_an_expert_cohort_has_one_label_per_live_row_step_and_stops_at_end_of_task(env):
    rig = CameraRig(env.unwrapped, noise_seed=SEED)
    stub = StubDit(eot_after=6)
    expert = DitStepExpert(env, rig, stub, slot=3, noise_seed=77)
    cohort = collect_cohort(env, rig, expert, None, beta=1.0, seed=SEED, horizon=40, settle_steps=4)
    a = cohort.arrays
    assert set(a) == set(ROW_KEYS) and len(cohort.episodes) == N
    # end of task fires in the 7th labelled step (t = 6); every row then runs 4 settle steps: t = 6..9
    assert [e["eot_step"] for e in cohort.episodes] == [6] * N and [e["steps"] for e in cohort.episodes] == [10] * N
    assert len(a["obs"]) == 10 * N and a["obs"].shape[1] == schema.STATE_DIM and a["label"].shape == (10 * N, 7)
    assert a["chunk"].shape == (10 * N, 16, 9) and a["camera"].shape == (10 * N, 4, 4)
    assert a["expert"].all() and np.isnan(a["pred"]).all() and np.isfinite(a["obs"]).all()
    before, after = a["label"][a["t"] < 6], a["label"][a["t"] >= 6]
    assert np.allclose(before[:, 2], -1.0, atol=5e-3) and np.all(after == 0.0)
    assert all(seeds == [77] * len(seeds) for seeds in stub.seeds)
    # the expert rows executed their labels: the tip went down while the labels said so, and less afterwards
    tip_z = a["obs"][a["row"] == 0][:, schema.SLICES["tip_pos"]][:, 2]
    assert tip_z[6] < tip_z[0] - 0.005
    arrays, episodes = merge([cohort, cohort])
    assert len(arrays["obs"]) == 20 * N and [e["episode"] for e in episodes] == list(range(2 * N))
    assert arrays["episode"].max() == 2 * N - 1
    report = summarise(arrays, episodes, cohort.wall_seconds * 2)
    assert report["expert"]["all"]["episodes"] == 2 * N and report["learner"]["all"]["episodes"] == 0
    assert report["learner_error"] == dict(rows=0) and report["saturated_fraction"] > 0.5
    assert report["learner_phases"] == {}


def test_learner_rows_execute_the_actor_and_keep_the_expert_labels(env):
    rig = CameraRig(env.unwrapped, noise_seed=SEED)
    expert = DitStepExpert(env, rig, StubDit(), slot=3)
    teacher = Teacher(env.unwrapped.device)
    cohort = collect_cohort(env, rig, expert, teacher.agent, beta=0.0, seed=SEED, horizon=8, settle_steps=4)
    a = cohort.arrays
    assert not a["expert"].any() and np.isfinite(a["pred"]).all() and len(a["obs"]) == 8 * N
    assert np.allclose(a["label"][:, 2], -1.0, atol=5e-3)               # labels are the expert's whatever the learner does
    assert np.abs(a["pred"]).max() < 0.2                                 # a fresh actor outputs almost nothing ...
    tip_z = a["obs"][a["row"] == 0][:, schema.SLICES["tip_pos"]][:, 2]
    assert abs(float(tip_z[-1] - tip_z[0])) < 0.003                      # ... so the arm stayed where it was
    report = summarise(a, cohort.episodes, cohort.wall_seconds)
    assert report["learner_error"]["rows"] == 8 * N and 8.0 < report["learner_error"]["translation_mm"] < 12.0
    assert report["learner_phases"]["normal"]["rows"] == 8 * N and report["learner_phases"]["stalled"]["rows"] == 0
    mixed = collect_cohort(env, rig, expert, teacher.agent, beta=0.5, seed=SEED, horizon=3, settle_steps=4,
                           generator=torch.Generator().manual_seed(3))
    flags = {e["row"]: e["expert"] for e in mixed.episodes}
    for row, flag in flags.items():                                      # fixed per row for the whole episode
        assert (mixed.arrays["expert"][mixed.arrays["row"] == row] == flag).all()
