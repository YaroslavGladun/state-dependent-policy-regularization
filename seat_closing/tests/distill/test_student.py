"""Depth-student glue: the fixed actor contract, the teacher's share of the steps, the run summary, and a tiny run."""
import json

import pytest
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.dagger import DaggerConfig, Teacher, checkpoint
from lerobot_benchmark.distill.student import KIND, MODEL, StudentConfig, beta, evaluate, format_status, model_spec, run, status
from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl.checkpoints import atomic_save  # noqa: E402
from toilet_seat_rl.tcp_bc import fit_normalization  # noqa: E402


def test_the_actor_contract_is_fixed_and_the_recipe_is_the_vendored_one():
    cfg = StudentConfig(out="x", teacher="teacher.pt")
    assert model_spec(cfg) == dict(MODEL, depth_noise="mix_v3_v4", hidden=256)
    assert (MODEL["img_h"], MODEL["img_w"], MODEL["bands"], MODEL["aux_dim"]) == (120, 160, "0.35-0.45,0.45-1.5", 0)
    assert (cfg.num_envs, cfg.steps_per_iter, cfg.iters, cfg.keep_iters, cfg.grad_steps) == (32, 32, 1500, 16, 40)
    assert KIND == "tcp_recurrent_depth"


def test_the_teacher_drives_every_step_at_first_and_none_after_the_decay():
    cfg = StudentConfig(out="x", teacher="teacher.pt", beta_hold_iters=50, beta_decay_iters=250)
    assert beta(cfg, 1) == beta(cfg, 50) == 1.0
    assert beta(cfg, 175) == pytest.approx(0.5)
    assert beta(cfg, 300) == beta(cfg, 1500) == 0.0


def evaluation(free: int, held: int) -> dict:
    return dict(by_group=dict(free=dict(episodes=16, successes=free), held=dict(episodes=16, successes=held)),
                forbidden_contacts=3, guards=0, timeouts=32 - free - held - 3)


def test_the_status_summarises_the_metrics(tmp_path):
    rows = [dict(iteration=0, teacher_eval=evaluation(15, 11), student_eval=evaluation(0, 0))]
    rows += [dict(iteration=k, steps=1024 * k, beta=0.5, loss=0.02, action_loss=0.02 / k, auxiliary_loss=0.0, lr=1e-4,
                  replay_chunks=k, rollout=dict(episodes=4, successes=k, forbidden_contacts=1, guards=0),
                  elapsed_seconds=1800.0 * k) for k in (1, 2)]
    rows[-1]["eval"] = evaluation(14, 9)
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = status(tmp_path)
    assert s["iterations"] == 2 and s["steps"] == 2048 and s["hours"] == 1.0 and s["action_loss"] == pytest.approx(0.015)
    assert s["rollout"] == dict(episodes=8, successes=3, forbidden_contacts=2, guards=0)
    assert s["teacher"]["held"] == "11/16" and s["evals"] == [dict(iteration=2, free="14/16", held="9/16", contacts=3,
                                                                  guards=0, timeouts=6)]
    text = format_status(s)
    assert "iteration 2, 0.00M steps" in text and "student at iteration 2: free 14/16, held 9/16" in text
    assert "iteration 0" in format_status(status(tmp_path / "missing"))


def test_the_corruptions_spoil_only_what_the_student_sees():
    from types import SimpleNamespace

    from lerobot_benchmark.distill.student import corrupt_depth

    seen = {}

    def frame(obs):                                             # a bright square on black, both bands
        seen["depth"] = obs["sensor_data"]["arm_realsense"]["depth"].clone()
        image = torch.zeros(2, 6, 120, 160, dtype=torch.uint8)
        image[:, :, 40:80, 64:104] = 200                         # on the 8-pixel grid of the holes
        return image

    def spoiled(kind, value):
        env = SimpleNamespace(unwrapped=SimpleNamespace(depth_processor=SimpleNamespace(frame=frame)))
        corrupt_depth(env, kind, value)
        return env.unwrapped.depth_processor.frame(obs)

    obs = dict(sensor_data=dict(arm_realsense=dict(depth=torch.full((2, 240, 320, 1), 1000, dtype=torch.int16))))
    right = spoiled("shift_x", 5)
    assert right.dtype == torch.uint8 and right[0, 0, 60, 64:69].sum() == 0 and (right[0, 0, 60, 69:109] == 200).all()
    up = spoiled("shift_y", -4)
    assert (up[1, 3, 36:76, 70] == 200).all() and up[1, 3, 76:80, 70].sum() == 0
    torch.manual_seed(0)
    holed = spoiled("holes", 0.25)
    lost = holed[:, :, 40:80, 64:104] == 0
    assert 0.1 < float(lost.float().mean()) < 0.4
    assert (lost[:, :1] == lost).all()                          # no depth means no depth in every channel
    blocks = lost[0, 0].reshape(5, 8, 5, 8).float().mean(dim=(1, 3))
    assert set(blocks.flatten().tolist()) <= {0.0, 1.0}         # whole 8x8 blocks
    spoiled("scale", 1.03)
    assert int(seen["depth"][0, 0, 0, 0]) == 1030               # the camera read 3 % too far ...
    assert int(obs["sensor_data"]["arm_realsense"]["depth"][0, 0, 0, 0]) == 1000        # ... and the observation is put back
    obs["sensor_data"]["arm_realsense"]["depth"][1] = 400
    spoiled("background", 0.5)
    assert int(seen["depth"][0, 0, 0, 0]) == 750                # a wall at 1 m is read at 0.5 + half of the rest ...
    assert int(seen["depth"][1, 0, 0, 0]) == 400                # ... and what is nearer than 0.5 m is left alone
    with pytest.raises(ValueError):
        spoiled("blur", 1.0)


def test_only_the_stall_comes_nearer_and_only_beyond_its_knee():
    from types import SimpleNamespace

    from lerobot_benchmark.distill.student import CameraOffsets, corrupt_depth, nearer_wall, stall_ids

    depth = torch.tensor([[[[1000], [1000], [400], [600]]]], dtype=torch.int16)          # wall, seat, bowl, far bowl
    segmentation = torch.tensor([[[[23], [25], [23], [23]]]], dtype=torch.int16)
    seen = {}

    def frame(obs):
        seen["depth"] = obs["sensor_data"]["arm_realsense"]["depth"].clone()
        return torch.zeros(1, 6, 120, 160, dtype=torch.uint8)

    names = {23: SimpleNamespace(name="stall_3"), 25: SimpleNamespace(name="seat"), 20: SimpleNamespace(name="tool_body")}
    env = SimpleNamespace(unwrapped=SimpleNamespace(depth_processor=SimpleNamespace(frame=frame), segmentation_id_map=names,
                                                    device="cpu", num_envs=1, elapsed_steps=torch.zeros(1, dtype=torch.long)))
    assert stall_ids(env).tolist() == [23]
    near = nearer_wall(depth, segmentation, stall_ids(env), 0.2)
    assert near.flatten().tolist() == [640.0, 1000.0, 400.0, 560.0]                       # 0.55 m + 0.2 x the rest; seat kept
    obs = dict(sensor_data=dict(arm_realsense=dict(depth=depth, segmentation=segmentation)))
    corrupt_depth(env, "wall", 0.2)
    env.unwrapped.depth_processor.frame(obs)
    assert seen["depth"].flatten().tolist() == [640, 1000, 400, 560] and depth.flatten().tolist() == [1000, 1000, 400, 600]
    with pytest.raises(ValueError):
        CameraOffsets(1, "cpu", 0, 0.0, 0.0, wall_range=0.5)                               # needs the stall's ids
    room = CameraOffsets(1, "cpu", 0, 0.0, 0.0, wall_range=0.8, stall=stall_ids(env))
    assert room.active and 0.2 <= float(room.wall[0]) <= 1.0
    room.wall[:] = 0.2
    room.frame(SimpleNamespace(frame=frame), obs)
    assert seen["depth"].flatten().tolist() == [640, 1000, 400, 560]
    from lerobot_benchmark.distill.student import scene_ids

    assert sorted(scene_ids(env).tolist()) == [23, 25]                                  # the stall and the seat, not the tool
    with pytest.raises(ValueError):
        CameraOffsets(1, "cpu", 0, 0.0, 0.0, scene_nearer=0.08)                            # needs the scene's ids
    tool = torch.tensor([[[[300], [1000], [400], [600]]]], dtype=torch.int16)
    labels = torch.tensor([[[[20], [25], [23], [23]]]], dtype=torch.int16)                 # tool, seat, stall, stall
    view = dict(sensor_data=dict(arm_realsense=dict(depth=tool, segmentation=labels)))
    nearer = CameraOffsets(1, "cpu", 0, 0.0, 0.0, scene_nearer=0.08, scene=scene_ids(env))
    assert nearer.active and 0.92 <= float(nearer.nearer[0]) <= 1.0
    nearer.nearer[:] = 0.9
    nearer.frame(SimpleNamespace(frame=frame), view)
    assert seen["depth"].flatten().tolist() == [300, 900, 360, 540]                       # the scene 10 % nearer, the tool as it is
    env.unwrapped.segmentation_id_map = {25: SimpleNamespace(name="seat")}
    with pytest.raises(ValueError):
        stall_ids(env)


def test_the_world_height_of_a_pixel_picks_the_floor_and_the_upper_wall():
    from types import SimpleNamespace

    from lerobot_benchmark.distill.student import corrupt_depth, world_height

    # a camera 1 m above the ground looking along world +x: image right = world -y, image down = world -z
    rotation = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    extrinsic = torch.cat([rotation, -(rotation @ torch.tensor([0.0, 0.0, 1.0]))[:, None]], 1)[None]     # world -> camera
    intrinsic = torch.tensor([[[100.0, 0.0, 1.5], [0.0, 100.0, 1.5], [0.0, 0.0, 1.0]]])
    depth = torch.full((1, 4, 4, 1), 800, dtype=torch.int16)
    depth[0, 3] = 2000                                           # the bottom row sees something 2 m away
    obs = dict(sensor_param=dict(arm_realsense=dict(extrinsic_cv=extrinsic, intrinsic_cv=intrinsic)),
               sensor_data=dict(arm_realsense=dict(depth=depth, segmentation=torch.full((1, 4, 4, 1), 23, dtype=torch.int16))))
    height = world_height(obs, depth)
    assert torch.allclose(height[0, :, 0], torch.tensor([1.012, 1.004, 0.996, 0.97]), atol=1e-4)   # 1 m - (v - 1.5) d / f
    seen = {}

    def frame(observation):
        seen["depth"] = observation["sensor_data"]["arm_realsense"]["depth"].clone()
        return torch.zeros(1, 6, 120, 160, dtype=torch.uint8)

    def spoiled(kind, value, hinge_z):
        names = {23: SimpleNamespace(name="stall_0")}
        env = SimpleNamespace(unwrapped=SimpleNamespace(depth_processor=SimpleNamespace(frame=frame), segmentation_id_map=names,
                                                        device="cpu", _hinge=torch.tensor([[0.0, 0.0, hinge_z]])))
        corrupt_depth(env, kind, value)
        env.unwrapped.depth_processor.frame(obs)
        return seen["depth"][0, :, 0, 0].tolist()

    assert spoiled("floor", 0.015, 0.99) == [800, 800, 800, 0]             # only what is 1.5 cm below the hinge height
    assert spoiled("upper_wall", 0.5, 0.95) == [675, 675, 800, 2000]       # only what is 5 cm above it: 0.55 + half the rest
    from lerobot_benchmark.distill.student import CameraOffsets

    with pytest.raises(ValueError):
        CameraOffsets(1, "cpu", 0, 0.0, 0.0, upper_wall_range=0.5, stall=torch.tensor([23]))      # needs the hinge heights
    room = CameraOffsets(1, "cpu", 0, 0.0, 0.0, stall=torch.tensor([23]), upper_wall_range=0.9, hinge_z=lambda: torch.tensor([0.95]))
    assert room.active and 0.1 <= float(room.upper_wall[0]) <= 1.0
    room.upper_wall[:] = 0.5
    room.frame(SimpleNamespace(frame=frame), obs)
    assert seen["depth"][0, :, 0, 0].tolist() == [675, 675, 800, 2000]      # each episode's own factor, the wall alone
    near = CameraOffsets(1, "cpu", 0, 0.0, 0.0, stall=torch.tensor([23]), upper_wall_range=0.9, hinge_z=lambda: torch.tensor([0.95]),
                         upper_wall_from_mm=480.0)
    near.upper_wall[:] = 0.5
    near.frame(SimpleNamespace(frame=frame), obs)
    assert seen["depth"][0, :, 0, 0].tolist() == [640, 640, 800, 2000]      # the wall may start nearer: 0.48 m + half the rest
    names = {23: SimpleNamespace(name="stall_0")}
    env = SimpleNamespace(unwrapped=SimpleNamespace(depth_processor=SimpleNamespace(frame=frame), segmentation_id_map=names,
                                                    device="cpu", _hinge=torch.tensor([[0.0, 0.0, 0.95]])))
    corrupt_depth(env, "upper_wall", 0.5, 480.0)
    env.unwrapped.depth_processor.frame(obs)
    assert seen["depth"][0, :, 0, 0].tolist() == [640, 640, 800, 2000]
    assert depth[0, :, 0, 0].tolist() == [800, 800, 800, 2000]


def test_each_training_episode_gets_its_own_camera_offsets():
    from types import SimpleNamespace

    from lerobot_benchmark.distill.student import CameraOffsets

    seen = {}

    def frame(obs):
        seen["depth"] = obs["sensor_data"]["arm_realsense"]["depth"].clone()
        image = torch.zeros(3, 6, 120, 160, dtype=torch.uint8)
        image[:, :, 40:80, 64:104] = 200
        return image

    processor = SimpleNamespace(frame=frame)
    obs = dict(sensor_data=dict(arm_realsense=dict(depth=torch.full((3, 240, 320, 1), 1000, dtype=torch.int16))))
    plain = CameraOffsets(3, "cpu", 0, 0.0, 0.0)
    assert not plain.active and torch.equal(plain.frame(processor, obs), frame(obs))
    torch.manual_seed(0)
    camera = CameraOffsets(3, "cpu", 4, 0.03, 0.2)
    assert camera.active and camera.dx.abs().max() <= 4 and camera.dy.abs().max() <= 4
    assert ((camera.scale - 1).abs() <= 0.03).all() and ((camera.holes >= 0) & (camera.holes <= 0.2)).all()
    camera.dx[:], camera.dy[:], camera.holes[:] = torch.tensor([3, -2, 0]), torch.tensor([0, 4, -1]), 0.0
    camera.scale[:] = torch.tensor([1.0, 1.02, 0.97])
    out = camera.frame(processor, obs)
    assert seen["depth"][:, 0, 0, 0].tolist() == [1000, 1020, 970]                 # each row's own scale error
    assert int(obs["sensor_data"]["arm_realsense"]["depth"][1, 0, 0, 0]) == 1000   # and the observation is put back
    for row, (dx, dy) in enumerate(((3, 0), (-2, 4), (0, -1))):                    # each row's own shift, edges repeated
        expected = torch.zeros(120, 160, dtype=torch.uint8)
        expected[40 + dy:80 + dy, 64 + dx:104 + dx] = 200
        assert torch.equal(out[row, 4], expected)
    before = (camera.dx.clone(), camera.scale.clone())
    camera.draw(torch.tensor([1]))                                                  # a new episode in row 1 only
    assert camera.dx[0] == before[0][0] and camera.dx[2] == before[0][2] and camera.scale[0] == before[1][0]
    camera.holes[:] = 0.5
    holed = camera.frame(processor, obs)
    assert 0.2 < float((holed[:, 0] == 0).float().mean()) and (holed[:, :1].eq(0) == holed.eq(0))[:, :, 40:80, 70:100].all()
    room = CameraOffsets(3, "cpu", 0, 0.0, 0.0, background_range=0.6)                # only the background nearer
    assert room.active and ((room.background >= 0.4) & (room.background <= 1)).all() and (room.scale == 1).all()
    room.background[:] = torch.tensor([1.0, 0.5, 0.4])
    room.frame(processor, obs)
    assert seen["depth"][:, 0, 0, 0].tolist() == [1000, 750, 700]                   # 1 m -> 0.5 m + the factor x the rest


def test_a_reset_row_draws_new_camera_offsets_for_loops_that_read_frames_themselves():
    from types import SimpleNamespace

    from lerobot_benchmark.distill.student import offset_camera

    calls = []

    def frame(obs):
        calls.append(1)
        return torch.full((3, 6, 120, 160), 100, dtype=torch.uint8)

    processor = SimpleNamespace(frame=frame)
    elapsed = torch.zeros(3, dtype=torch.long)
    env = SimpleNamespace(unwrapped=SimpleNamespace(depth_processor=processor, num_envs=3, device="cpu", elapsed_steps=elapsed))
    obs = dict(sensor_data=dict(arm_realsense=dict(depth=torch.full((3, 240, 320, 1), 1000, dtype=torch.int16))))
    assert not offset_camera(env, 0, 0.0, 0.0).active and processor.frame is frame       # nothing to do: left alone
    torch.manual_seed(0)
    camera = offset_camera(env, 4, 0.04, 0.0)
    assert processor.frame is not frame
    first = processor.frame(obs)                                                        # every row at step 0: all drawn
    assert first.shape == (3, 6, 120, 160) and len(calls) == 1
    elapsed[:] = torch.tensor([5, 0, 7])                                                # row 1 has just been reset
    before = camera.scale.clone()
    processor.frame(obs)
    assert camera.scale[0] == before[0] and camera.scale[2] == before[2] and camera.scale[1] != before[1]
    elapsed[:] = 9
    kept = camera.scale.clone()
    processor.frame(obs)
    assert torch.equal(camera.scale, kept)                                              # mid-episode: unchanged


def test_the_teacher_is_shown_the_seat_deeper_only_while_the_gate_is_open():
    from lerobot_benchmark.distill.student import deeper_seat, seat_columns

    names = (["agent.qpos"] * 7 + ["extra.hinge_pos"] * 3 + ["extra.toilet_dir"] * 2 + ["extra.seat"] * 4 + ["extra.face_to_hook"] * 3
             + ["extra.face_to_hook_lr"] * 6 + ["extra.stop_point"] * 3 + ["extra.obstacle_point"] * 3 + ["extra.wall_point"] * 3)
    columns = seat_columns(names)
    state = torch.zeros(2, len(names))
    state[:, columns["extra.toilet_dir"]] = torch.tensor([-1.0, 0.0])            # the toilet's axis points at the robot
    state[:, columns["extra.hinge_pos"]] = torch.tensor([1.2, 0.1, 0.42])
    wall = [i for i, name in enumerate(names) if name == "extra.wall_point"]
    state[:, wall] = torch.tensor([1.4, 0.0, 0.8])
    out = deeper_seat(state, columns, 0.03, torch.tensor([1.0, 0.0]))
    assert torch.allclose(out[0, columns["extra.hinge_pos"]], torch.tensor([1.23, 0.1, 0.42]))     # 3 cm farther from the robot
    assert torch.allclose(out[0, columns["extra.face_to_hook"]], torch.tensor([0.03, 0.0, 0.0]))    # so is the hook, seen from the blade
    assert torch.allclose(out[0, columns["extra.face_to_hook_lr"]], torch.tensor([0.03, 0.0, 0.0, 0.03, 0.0, 0.0]))
    assert torch.allclose(out[0, columns["extra.stop_point"]], torch.tensor([0.03, 0.0, 0.0]))
    assert torch.equal(out[0, wall], state[0, wall]) and torch.equal(out[0, :7], state[0, :7])       # the wall and the robot stay
    assert torch.equal(out[1], state[1])                                                             # gate closed: untouched
    assert torch.equal(state[0, columns["extra.hinge_pos"]], torch.tensor([1.2, 0.1, 0.42]))        # the input is not changed
    with pytest.raises(ValueError):
        seat_columns(names[:-9])


def test_the_way_in_is_extended_once_per_episode_at_the_hook_turn():
    from lerobot_benchmark.distill.student import HOOK_FORWARD, extend_hook, seat_columns

    names = (["agent.qpos"] * 14 + ["extra.tip_pos"] * 3 + ["extra.hinge_pos"] * 3 + ["extra.toilet_dir"] * 2 + ["extra.seat"] * 4
             + ["extra.face_to_hook"] * 3 + ["extra.face_to_hook_lr"] * 6 + ["extra.stop_point"] * 3 + ["extra.obstacle_point"] * 3)
    columns = seat_columns(names)
    state = torch.zeros(4, len(names))
    state[:, columns["extra.toilet_dir"]] = torch.tensor([-1.0, 0.0])            # away from the robot is +x
    state[:, columns["extra.hinge_pos"]] = torch.tensor([1.20, 0.0, 0.42])
    state[:, 14:17] = torch.tensor([[1.23, -0.2, 0.7], [1.23, -0.2, 0.7], [1.21, -0.2, 0.7], [1.23, -0.2, 0.7]])   # 3, 3, 1, 3 cm past
    labels = torch.tensor([[0.2, 0.9, 0.1, 0, 0, 0, 0], [0.9, 0.2, 0.1, 0, 0, 0, 0], [0.2, 0.9, 0.1, 0, 0, 0, 0],
                           [0.2, 0.9, 0.1, 0, 0, 0, 0]], dtype=torch.float32)
    approach = torch.tensor([True, True, True, False])
    turned, extra = torch.zeros(4, dtype=torch.bool), torch.zeros(4, dtype=torch.long)
    out = extend_hook(labels, state, columns, approach, turned, extra, 3)
    assert out[0, :3].tolist() == pytest.approx([HOOK_FORWARD, 0.0, 0.1])       # the turn, deep enough: straight on, z kept
    assert torch.equal(out[1:], labels[1:])           # still going forward / not past the hinge plane yet / the seat has moved
    assert turned.tolist() == [True, False, False, False] and extra.tolist() == [2, 0, 0, 0]
    assert torch.equal(labels[0], torch.tensor([0.2, 0.9, 0.1, 0, 0, 0, 0]))     # the teacher's labels are not changed in place
    for left in (1, 0):
        assert extend_hook(labels, state, columns, approach, turned, extra, 3)[0, 0] == pytest.approx(HOOK_FORWARD) and extra[0] == left
    assert torch.equal(extend_hook(labels, state, columns, approach, turned, extra, 3), labels)      # once per episode
    turned[:], extra[:] = False, 0
    extend_hook(labels, state, columns, approach, turned, extra, 3)
    approach[0] = False                                                          # the seat starts to move during the extra labels
    assert torch.equal(extend_hook(labels, state, columns, approach, turned, extra, 3), labels) and extra[0] == 0


def test_the_fires_are_counted_by_where_the_seat_was():
    from lerobot_benchmark.distill.student import fires

    def row(outcome, fire=-1, closed=-1, theta=0.0, clearance=0.08, held=False):
        state = dict(theta_deg=theta, clearance_m=clearance) if fire >= 0 else None
        return dict(outcome=outcome, fire_step=fire, first_closed_step=closed, fire_state=state, held=held)

    rows = [row("success", fire=120, closed=100, theta=0.4),
            row("fired_before_success", fire=110, closed=101, theta=1.0, held=True),      # the seat was down: a good ending
            row("fired_before_success", fire=90, closed=-1, theta=35.0, clearance=0.03),  # the rule fired on a raised seat
            row("not_fired", closed=200),                                                 # down, and the rule kept silent
            row("timeout", held=True),                                                    # never closed, never fired
            row("forbidden_contact")]
    f = fires(rows)
    assert (f["episodes"], f["fired"], f["fired_free"], f["fired_held"]) == (6, 3, 2, 1)
    assert (f["fired_seat_above_2_deg"], f["fired_seat_above_10_deg"], f["seat_at_fire_max_deg"]) == (1, 1, 35.0)
    assert f["fired_before_the_seat_was_ever_closed"] == 1 and f["fired_blade_closer_than_5_cm"] == 1
    assert f["steps_from_closed_to_fire_median"] == 15.5                                 # 21 and 10 steps after it closed
    assert (f["seat_closed_but_never_fired"], f["seat_never_closed_no_fire"], f["failed_before_the_rule"]) == (1, 1, 1)
    assert fires([row("timeout")])["seat_at_fire_max_deg"] is None


@pytest.mark.gpu
def test_a_tiny_run_writes_a_checkpoint_the_vendored_student_tools_read(tmp_path):
    from toilet_seat_rl.tcp_student import load_tcp_student
    from toilet_seat_rl.tcp_student_export import export_checkpoint

    torch.manual_seed(0)
    teacher = Teacher("cpu")                                    # untrained: only the plumbing is under test
    fit_normalization(teacher.agent, torch.randn(512, schema.STATE_DIM))
    state = checkpoint(teacher, DaggerConfig(out=str(tmp_path), slot=4), completed=1, collected_rows=512, dataset_size=512,
                       evaluation=None)
    atomic_save(state, tmp_path / "teacher.pt")
    cfg = StudentConfig(out=str(tmp_path / "run"), teacher=str(tmp_path / "teacher.pt"), num_envs=2, num_eval_envs=2,
                        steps_per_iter=10, iters=2, keep_iters=2, batch_chunks=2, grad_steps=2, burn_in=2, eval_freq=2,
                        eval_horizon=12, snapshot_freq=1, shift_px=2, scale_range=0.02, hole_share=0.05, upper_wall_range=0.5,
                        upper_wall_from_mm=480.0, hook_deeper_m=0.02, scene_nearer=0.05, hook_extra_steps=3)
    last = run(cfg, log=lambda line: None)
    saved = torch.load(last, map_location="cpu", weights_only=False)
    assert saved["kind"] == KIND and saved["iteration"] == 2 and saved["steps"] == 40 and saved["action_dim"] == 7
    assert saved["model"] == model_spec(cfg) and saved["metadata"]["env_kwargs"]["start_states"] == ["sd_right"]
    assert saved["metadata"]["effective_adapter"]["nullspace_action"] is True
    assert {p.name for p in (tmp_path / "run").glob("*.pt")} >= {"best.pt", "last.pt", "it_0001.pt", "it_0002.pt", "teacher_input.pt"}
    assert json.loads((tmp_path / "run" / "status.json").read_text())["phase"] == "complete"
    student = load_tcp_student(saved)
    assert student.act_dim == 7 and student.hidden == 256
    result = evaluate(last, num_envs=2, seed=3, physics_seed=5, horizon=8)
    assert result["episodes"] == 2 and result["iteration"] == 2 and result["timeouts"] == 2
    exported = export_checkpoint(last, tmp_path / "export")
    assert exported.name == "policy.ts" and json.loads((tmp_path / "export" / "metadata.json").read_text())["action_dim"] == 7
    with pytest.raises(ValueError):
        run(cfg)                                                # the directory holds a run already

    from lerobot_benchmark.distill.student import AuxConfig, train_aux

    tiny = dict(student=last, num_envs=2, steps=12, epochs=1, val_envs=2, val_steps=8)
    both = torch.load(train_aux(AuxConfig(out=str(tmp_path / "aux"), **tiny), log=lambda line: None), map_location="cpu",
                      weights_only=False)
    assert both["model"]["aux_dim"] == 10 and both["model"]["aux_proprio"] is True
    assert both["student"]["aux.0.weight"].shape == (256, 384)                   # image and robot-value features
    image = torch.load(train_aux(AuxConfig(out=str(tmp_path / "aux_image"), image_only=True, shift_px=2, scale_range=0.02,
                                           hole_share=0.05, background_range=0.5, stuck_fraction=0.5, **tiny),
                                 log=lambda line: None), map_location="cpu", weights_only=False)
    assert image["model"]["aux_proprio"] is False and image["student"]["aux.0.weight"].shape == (256, 256)
    report = image["aux_training"]["report"]
    assert report["stuck_rows"] == 2 * 6 and report["train_rows"] == 2 * 12 + report["stuck_rows"]   # 2 rows, 12 + 6 steps
    for head in (both, image):                                                   # the actor is the input student's
        assert all(torch.equal(head["student"][key], saved["student"][key]) for key in saved["student"])
        assert load_tcp_student(head).aux is not None and head["aux_spec"]["version"] == "release_v1"
    with pytest.raises(ValueError):
        train_aux(AuxConfig(out=str(tmp_path / "aux"), **tiny))                  # the directory holds a head already
