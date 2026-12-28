"""PPO fine-tuning glue: the seat-angle anchor, the trainer arguments and the status summary (no simulator)."""
import json
import math

import pytest
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.ppo import SEAT_ANGLE, PpoConfig, SeatAngleAnchor, arguments, format_status, status
from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl.legacy.train_ppo import Agent  # noqa: E402
from toilet_seat_rl.tcp_ppo import PolicyAnchor  # noqa: E402


def agents():
    torch.manual_seed(0)
    reference = Agent(schema.STATE_DIM, schema.ACTION_DIM, 32, -2.0, norm_obs=False)
    agent = Agent(schema.STATE_DIM, schema.ACTION_DIM, 32, -2.0, norm_obs=False)
    with torch.no_grad():                                       # a visibly different actor
        agent.actor_mean[-1].bias.fill_(0.2)
    return reference, agent


def observations(angles_deg):
    obs = torch.randn(len(angles_deg), schema.STATE_DIM)
    obs[:, SEAT_ANGLE] = torch.tensor(angles_deg) / 96.0
    return obs


def test_the_anchor_weight_follows_the_seat_angle():
    reference, agent = agents()
    anchor = SeatAngleAnchor(reference, full_deg=90.0, free_deg=84.0, rest_deg=96.0)
    obs = observations([96.0, 90.0, 87.0, 84.0, 40.0, 0.0])
    assert torch.allclose(anchor.weight(obs), torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0, 0.0]), atol=1e-5)
    with pytest.raises(ValueError):
        SeatAngleAnchor(reference, full_deg=80.0, free_deg=84.0, rest_deg=96.0)


def test_a_stuck_seat_and_the_floor_change_the_weight():
    from lerobot_benchmark.distill.ppo import BLADE_FORCE, SEAT_OMEGA

    reference, _ = agents()
    anchor = SeatAngleAnchor(reference, 90.0, 84.0, 96.0, floor=0.2, stuck_force=2.0, stuck_omega=0.01)
    obs = observations([96.0, 96.0, 96.0, 96.0, 50.0])
    obs[:, BLADE_FORCE] = torch.tanh(torch.tensor([0.0, 10.0, 10.0, 1.0, 10.0]) / 60.0)     # N on the blade
    obs[:, SEAT_OMEGA] = torch.tensor([0.0, 0.0, 0.05, 0.0, 0.0]) / 2.0                     # rad/s of the seat
    # free approach; pressed and not turning (stuck); pressed and turning (a seat that yields); a light touch; below the gate
    assert torch.allclose(anchor.weight(obs), torch.tensor([1.0, 0.2, 1.0, 1.0, 0.2]), atol=1e-6)
    plain = SeatAngleAnchor(reference, 90.0, 84.0, 96.0)
    assert torch.allclose(plain.weight(obs), torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]), atol=1e-6)


def test_above_the_full_angle_it_is_the_vendored_anchor_and_below_the_free_angle_it_is_none():
    reference, agent = agents()
    anchor, plain = SeatAngleAnchor(reference, 90.0, 84.0, 96.0), PolicyAnchor(reference)
    raised = observations([96.0, 95.0, 92.0, 90.0])
    assert torch.allclose(anchor.loss(agent.dist(raised), raised), plain.loss(agent.dist(raised), raised))
    lowered = observations([84.0, 60.0, 10.0])
    with torch.no_grad():
        assert float(anchor.loss(agent.dist(lowered), lowered)) == 0.0 and float(plain.loss(agent.dist(lowered), lowered)) > 0.1
    # the gradient of a mixed batch comes from the raised states only
    mixed = torch.cat([raised, lowered])
    anchor.loss(agent.dist(mixed), mixed).backward()
    mixed_gradient = agent.actor_mean[-1].bias.grad.clone()
    agent.zero_grad()
    (anchor.loss(agent.dist(raised), raised) * len(raised) / len(mixed)).backward()
    assert torch.allclose(mixed_gradient, agent.actor_mean[-1].bias.grad, atol=1e-6)
    assert reference.actor_mean[-1].bias.grad is None and not any(p.requires_grad for p in reference.parameters())


def test_anchor_metrics_separate_the_anchored_states_from_the_free_ones():
    reference, agent = agents()
    anchor = SeatAngleAnchor(reference, 90.0, 84.0, 96.0)
    metrics = anchor.metrics(agent, observations([96.0, 95.0, 50.0, 0.0]))
    assert set(metrics) >= {"anchor_mean_loss", "anchor_kl", "anchor_weight", "anchor_distance_anchored", "anchor_distance_free"}
    assert metrics["anchor_weight"] == pytest.approx(0.5) and all(math.isfinite(v) for v in metrics.values())
    assert metrics["anchor_distance_anchored"] > 0 and metrics["anchor_distance_free"] > 0
    assert metrics["anchor_mean_loss"] == pytest.approx(0.5 * metrics["anchor_distance_anchored"], rel=1e-5)
    only_raised = anchor.metrics(agent, observations([96.0, 95.0]))
    assert only_raised["anchor_distance_free"] == 0.0                   # no free states: reported as zero, not NaN
    json.dumps(metrics, allow_nan=False)


def test_the_trainer_arguments_describe_the_task_not_the_training_options(tmp_path):
    cfg = PpoConfig(out=str(tmp_path / "run"), teacher=str(tmp_path / "teacher.pt"), anchor_coef=0.1,
                    env=dict(held_ratio_curriculum=[0.1, 0.25], held_progress_credit=0.5))
    args = arguments(cfg)
    assert args.checkpoint == args.anchor_checkpoint == cfg.teacher and args.anchor_coef == 0.1
    assert args.gamma == 1.0 and args.horizon_steps == 900 and args.eval_seed == cfg.eval_seed
    kwargs = args.metadata["env_kwargs"]
    assert kwargs["start_states"] == ["sd_right"] and kwargs["tool_body_seat_force_limit"] == 20.0
    assert kwargs["held_torque_ratio_range"] == [1.2, 2.5] and "held_ratio_curriculum" not in kwargs
    assert args.metadata["training_env_options"] == cfg.env and args.metadata["adapter"] == {"nullspace_action": True}
    json.dumps(args.metadata)
    assert args.metadata["anchor_weight"] == dict(by="seat angle", full_deg=88.0, free_deg=80.0, floor=0.0,
                                                  stuck_force=None, stuck_omega=0.01, hook_full_m=None, hook_free_m=None)
    later = arguments(PpoConfig(out="x", teacher="teacher.pt", start="stage1.pt", anchor_coef=0.0))
    assert later.checkpoint == "stage1.pt" and later.anchor_checkpoint is None and later.metadata["anchor_weight"] is None
    plain = arguments(PpoConfig(out="x", teacher="teacher.pt", anchor_by_seat_angle=False))
    assert plain.metadata["anchor_weight"] == "uniform" and plain.anchor_checkpoint == "teacher.pt"
    credited = arguments(PpoConfig(out="x", teacher="teacher.pt", held_failure_credit=0.8, env=dict(held_progress_credit=0.8)))
    assert credited.metadata["training_env_options"] == dict(held_progress_credit=0.8, held_failure_credit=0.8)


def test_a_held_failure_is_paid_for_the_closing_progress_it_banked():
    from types import SimpleNamespace

    from lerobot_benchmark.distill.ppo import pay_held_failures

    base = SimpleNamespace(REWARD_MAX=10.0, _theta_rest=torch.full((5,), math.radians(96.0)),
                           _held=torch.tensor([True, True, False, True, True]))
    base.compute_dense_reward = lambda obs, action, info: torch.full((5,), -10.0)      # the vendored reward: all failed
    env = SimpleNamespace(unwrapped=base)
    assert pay_held_failures(env, 0.8) is env
    info = dict(seat_theta=torch.deg2rad(torch.tensor([48.0, 48.0, 48.0, 120.0, 0.0])),
                fail=torch.tensor([True, False, True, True, True]))
    reward = base.compute_dense_reward(obs=None, action=None, info=info)          # ManiSkill calls it by keyword
    # held and failed half-way down; held, not failed (a timeout is the vendored credit's); free; above the stop; closed
    assert torch.allclose(reward, torch.tensor([-6.0, -10.0, -10.0, -10.0, -2.0]))
    with pytest.raises(ValueError):
        pay_held_failures(env, 1.0)


def test_the_status_reads_the_metrics_and_the_environment_lines_of_the_log(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    group = dict(free=dict(episodes=102, successes=90), held=dict(episodes=102, successes=12))
    rows = [dict(it=0, step=0, eval=dict(by_group=group, forbidden_contacts=20, guards=0, timeouts=82,
                                         failure_angle_bins=dict(timeouts=dict(mid_15_to_75deg=60)), median_success_seconds=13.0))]
    rows += [dict(it=k, step=32768 * k, rollout_fps=3000.0, std=0.135, final_kl=0.01, actor_kl_stopped=bool(k % 2),
                  explained_variance=0.9, train_ended=100, train_success_rate=0.5, anchor_distance_anchored=0.2,
                  anchor_distance_free=3.0) for k in (1, 2)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "run.log").write_text("\n".join([
        "noise", json.dumps(dict(curriculum_cohort=3, held_success=0.7, free_success=0.8, free_fail_weight=1.0)),
        json.dumps(dict(curriculum_level=4, held_torque_ratio_range=[0.16, 0.4], start_drop_deg=0.0)),
        json.dumps(dict(mode_stats=7, level=4, free=dict(success=5), held=dict(success=3)))]))
    s = status(run)
    assert s["iterations"] == 2 and s["steps"] == 65536 and s["steps_per_second"] == 3000 and s["kl_stopped"] == 0.5
    assert s["level"]["curriculum_level"] == 4 and s["cohorts"][-1]["held_success"] == 0.7
    assert s["evals"] == [dict(it=0, free="90/102", held="12/102", contacts=20, guards=0, timeouts=82,
                               timeout_angles=dict(mid_15_to_75deg=60), median_s=13.0)]
    text = format_status(s)
    assert "curriculum level 4: brakes 0.160-0.400" in text and "free 90/102, held 12/102" in text
    assert "iteration 0" in format_status(status(tmp_path / "missing"))


def test_the_anchor_lets_go_as_the_blade_tip_nears_the_hinge_plane():
    from lerobot_benchmark.distill.ppo import HINGE_XY, TIP_XY, TOILET_DIR

    reference, _ = agents()
    anchor = SeatAngleAnchor(reference, 90.0, 84.0, 96.0, floor=0.1, hook_full_m=-0.06, hook_free_m=-0.01)
    obs = observations([96.0] * 5 + [50.0])
    obs[:, HINGE_XY] = torch.tensor([1.30, -0.10])
    obs[:, TOILET_DIR] = torch.tensor([-1.0, 0.0])                    # the toilet's axis towards the robot: -x of the root
    past = torch.tensor([-0.20, -0.06, -0.035, -0.01, 0.04, -0.20])   # blade tip past the hinge plane, m
    obs[:, TIP_XY] = obs[:, HINGE_XY] + torch.stack([past, torch.full_like(past, 0.07)], 1)
    # far before the plane, where the rule starts, half way, where it ends, behind the seat; a lowered seat stays free
    assert torch.allclose(anchor.weight(obs), torch.tensor([1.0, 1.0, 0.55, 0.1, 0.1, 0.1]), atol=1e-5)
    assert torch.allclose(SeatAngleAnchor(reference, 90.0, 84.0, 96.0).weight(obs), torch.tensor([1.0] * 5 + [0.0]), atol=1e-6)
    with pytest.raises(ValueError):
        SeatAngleAnchor(reference, 90.0, 84.0, 96.0, hook_full_m=0.0, hook_free_m=-0.01)


def test_the_hidden_seat_offset_is_recorded_with_the_training_options(tmp_path):
    cfg = PpoConfig(out=str(tmp_path / "run"), teacher=str(tmp_path / "teacher.pt"), hidden_seat_offset_m=0.02,
                    hidden_offset_ramp_episodes=1000, anchor_hook_full_m=-0.06, anchor_hook_free_m=-0.01)
    metadata = arguments(cfg).metadata
    assert metadata["training_env_options"]["hidden_seat_offset_m"] == 0.02
    assert metadata["anchor_weight"]["hook_full_m"] == -0.06 and metadata["anchor_weight"]["hook_free_m"] == -0.01
    assert "hidden_seat_offset_m" not in metadata["env_kwargs"]       # the task itself has no hidden offset
    plain = arguments(PpoConfig(out=str(tmp_path / "run"), teacher=str(tmp_path / "teacher.pt"))).metadata
    assert "hidden_seat_offset_m" not in plain["training_env_options"] and plain["anchor_weight"]["hook_free_m"] is None


def test_the_hook_reserve_bonus_is_paid_once_for_a_real_hook_and_given_back_without_success(monkeypatch):
    from types import SimpleNamespace

    from lerobot_benchmark.distill import ppo
    from lerobot_benchmark.distill.ppo import HookReserveBonus

    n = 8
    resets = []
    base = SimpleNamespace(REWARD_MAX=10.0, num_envs=n, device=torch.device("cpu"), elapsed_steps=torch.zeros(n, dtype=torch.long))
    base.compute_dense_reward = lambda obs, action, info: torch.zeros(n)
    base._initialize_episode = lambda env_idx, options: resets.append(env_idx)
    bonus = HookReserveBonus(SimpleNamespace(unwrapped=base), weight=0.1, target_m=0.03)
    scene = {}
    monkeypatch.setattr(ppo, "ear_fields", lambda u, theta, offset: scene["ears"])

    def rows(value, kind=torch.float32):
        return torch.as_tensor(value, dtype=kind).expand(n).clone()

    def step(theta_deg, behind, inside, *, force=5.0, placed=True, forbidden=False, fail=False, success=False):
        scene["ears"] = dict(behind=torch.stack([rows(behind), torch.full((n,), -1.0)], 1),       # the other ear: nowhere
                             inside=torch.stack([rows(inside), torch.full((n,), -1.0)], 1), along=torch.zeros(n, 2),
                             placed=torch.stack([rows(placed, torch.bool), torch.ones(n, dtype=torch.bool)], 1))
        info = dict(seat_theta=torch.deg2rad(rows(theta_deg)), blade_seat_force=rows(force), fail=rows(fail, torch.bool),
                    forbidden_contact=rows(forbidden, torch.bool), success=rows(success, torch.bool))
        return base.compute_dense_reward(obs=None, action=None, info=info)

    def only(*true_rows):
        return torch.tensor([i in true_rows for i in range(n)])

    # rows: 0 a deep hook; 1 a shallow one; 2 deep but at the seat's very edge; 3 deep only while the tool was in a
    # forbidden contact; 4 deep but not at a place along the seat where an ear hooks; 5 the seat moves with the blade
    # off it; 6 deep only at the step the seat is found moved; 7 a seat that started 1.8 degrees below the others
    start = torch.tensor([96.0] * 7 + [94.2])
    deep = torch.tensor([0.03, 0.01, 0.03, 0.03, 0.03, 0.03, 0.0, 0.03])
    assert torch.equal(step(start, deep, 0.02, forbidden=only(3), placed=~only(4)), torch.zeros(n))     # a hook pays nothing yet
    inside = torch.tensor([0.06, 0.06, 0.003, 0.06, 0.06, 0.06, 0.06, 0.06])
    paid = step(93.9, 0.03, inside, force=torch.where(only(5), 0.0, 5.0), placed=~only(4))
    # x REWARD_MAX 10, weight 0.1; row 7 has moved 0.3 degrees, not 2
    assert torch.allclose(paid, torch.tensor([1.0, 1.0 / 3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), atol=1e-6)
    assert torch.equal(bonus.moved, ~only(7))
    assert torch.allclose(step(80.0, 0.05, 0.06), torch.tensor([0.0] * 7 + [1.0]))              # once per episode; row 7 now
    assert torch.equal(step(1.0, 0.0, 0.0, success=~only(1)), torch.zeros(n))                   # a success keeps it
    base._initialize_episode(torch.tensor([0, 7]), {})                                          # ... and those rows start anew
    assert len(resets) == 1 and not bool(bonus.moved[0]) and float(bonus.paid[0]) == 0.0 and float(bonus.peak[0].abs().sum()) == 0.0
    assert bool(bonus.moved[1]) and float(bonus.paid[1]) == pytest.approx(1.0 / 30) and float(bonus.peak[1, 0]) == pytest.approx(0.01)
    back = step(torch.tensor([96.0] + [1.0] * 6 + [96.0]), 0.0, 0.0, fail=only(1))
    assert torch.allclose(back, torch.tensor([0.0, -1.0 / 3] + [0.0] * 6), atol=1e-6)           # a failure gives it back
    assert torch.equal(step(torch.tensor([96.0] + [1.0] * 6 + [96.0]), 0.0, 0.0, fail=only(1)), torch.zeros(n))   # and only once
    assert torch.allclose(step(93.0, 0.0, 0.06), torch.zeros(n))                                # row 0 again: no hook this time
    base.elapsed_steps[:] = 900
    timeout = step(50.0, 0.0, 0.0, success=only(7))
    assert torch.allclose(timeout, torch.tensor([0.0, 0.0, -0.1] + [0.0] * 5), atol=1e-6)       # a timeout too; rows 0, 7 kept none
    with pytest.raises(ValueError):
        HookReserveBonus(SimpleNamespace(unwrapped=base), weight=0.6)


def test_the_hook_reserve_bonus_and_the_offset_share_are_recorded_with_the_training_options(tmp_path):
    cfg = PpoConfig(out=str(tmp_path / "run"), teacher=str(tmp_path / "teacher.pt"), hidden_seat_offset_m=0.015,
                    hidden_offset_share=0.5, hook_reserve_bonus=0.1)
    options = arguments(cfg).metadata["training_env_options"]
    assert options["hidden_offset_share"] == 0.5 and options["hook_reserve_bonus"] == 0.1 and options["hook_reserve_target_m"] == 0.03
    assert "hook_reserve_bonus" not in arguments(PpoConfig(out="x", teacher="t.pt")).metadata["training_env_options"]
