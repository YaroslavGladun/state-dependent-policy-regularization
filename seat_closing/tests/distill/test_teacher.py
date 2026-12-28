"""The learner: hidden inputs never reach the actor, metric units, and the checkpoint the vendored loaders accept."""
import math

import numpy as np
import pytest
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.cli import REFERENCE_TEACHER, format_paired
from lerobot_benchmark.distill.dagger import (PHASES, Cohort, DaggerConfig, Teacher, action_error, checkpoint, outcome_table,
                                              phase_error, phase_index)
from lerobot_benchmark.distill.env import teacher_env_kwargs
from lerobot_benchmark.distill.evaluate import (accept, cohort_path, compare_pairs, load_cohort, paired_complete,
                                                paired_drivers, path_distance, save_cohort)
from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl.checkpoints import atomic_save  # noqa: E402
from toilet_seat_rl.tcp_bc import fit_normalization  # noqa: E402


def test_the_hidden_inputs_are_the_dynamics_dimensions():
    hidden = schema.hidden_indices()
    assert schema.STATE_DIM == 96 and len(hidden) == 30
    assert hidden == [*range(7, 14), 31, 36, 37, 50, 55, 56, 57, *range(71, 85), 86, 87]
    mask = schema.visible_mask()
    assert int(mask.sum()) == 66 and not mask[hidden].any()
    assert schema.SLICES["seat"] == slice(28, 32) and schema.SLICES["release_geometry"] == slice(88, 96)


def trained_teacher(updates=40) -> tuple[Teacher, torch.Tensor]:
    torch.manual_seed(0)
    teacher = Teacher("cpu")
    observations = torch.randn(2048, schema.STATE_DIM) * 3 + 1
    weights = torch.randn(schema.STATE_DIM, schema.ACTION_DIM) * 0.05
    labels = torch.tanh(observations @ weights)                 # depends on hidden dimensions too: the actor must not follow
    fit_normalization(teacher.agent, observations)
    losses = teacher.fit(observations, labels, updates, 256)
    assert losses[-1] < losses[0]
    return teacher, observations


def test_training_never_lets_a_hidden_input_reach_the_actor():
    teacher, observations = trained_teacher()
    assert teacher.masked()
    hidden = schema.hidden_indices()
    moved = observations.clone()
    moved[:, hidden] += torch.randn(len(moved), len(hidden)) * 5
    assert torch.equal(teacher.agent.act(observations), teacher.agent.act(moved))
    visible = observations.clone()
    visible[:, 0] += 1.0
    assert not torch.equal(teacher.agent.act(observations), teacher.agent.act(visible))
    # the critic is free to use everything (PPO trains it on the full privileged state)
    assert bool((teacher.agent.critic[0].weight[:, hidden] != 0).any())


def test_action_error_is_in_millimetres_and_degrees_per_step():
    label = np.zeros((4, 7), np.float32)
    label[:, 0] = 1.0
    label[:, 5] = 1.0
    pred = np.zeros((4, 7), np.float32)
    error = action_error(label, pred)
    assert error["translation_mm"] == pytest.approx(10.0) and error["rotation_deg"] == pytest.approx(math.degrees(0.08))
    assert error["label_translation_mm"] == pytest.approx(10.0) and error["relative_translation"] == pytest.approx(1.0)
    same = action_error(label, label.copy())
    assert same["translation_mm"] == 0.0 and same["direction_cosine"] == pytest.approx(1.0)
    assert action_error(label[:0], pred[:0]) == dict(rows=0)
    clipped = action_error(label, np.full((4, 7), 9.0, np.float32))          # the adapter clamps to [-1, 1] first
    assert clipped["translation_mm"] == pytest.approx(math.sqrt(2) * 10.0)


def test_phases_split_the_teacher_rows_into_the_usual_trajectory_and_the_stalled_part():
    # 500 steps each: a free seat that gets closed, a free seat the arm is stuck on, a held seat, and an expert-driven row
    episodes = [dict(held=False, closed=True), dict(held=False, closed=False), dict(held=True, closed=False),
                dict(held=True, closed=False)]
    steps = 500
    episode = np.repeat(np.arange(4), steps).astype(np.int32)
    t = np.tile(np.arange(steps), 4).astype(np.int16)
    label = np.zeros((4 * steps, 7), np.float32)
    label[:, 0] = 1.0
    label[(episode == 0) & (t >= 400)] = 0.0                    # end of task fired once the seat was closed
    pred = label.copy()
    pred[(episode == 2) & (t >= 150), 0] = 0.0                  # the teacher stands still on the held seat after 10 s
    arrays = dict(label=label, pred=pred, episode=episode, row=episode, t=t, expert=episode == 3)
    names = np.array(PHASES)[phase_index(arrays, episodes)]
    assert (names[(episode == 0) & (t < 150)] == "first_10s_free").all()
    assert (names[(episode == 0) & (t >= 150) & (t < 400)] == "free_closing").all()
    assert (names[(episode == 0) & (t >= 400)] == "after_end_of_task").all()
    assert (names[(episode == 1) & (t >= 150)] == "free_stuck").all()
    assert (names[(episode == 2) & (t < 150)] == "first_10s_held").all()
    assert (names[(episode == 2) & (t >= 150) & (t < 450)] == "held_10_30s").all()
    assert (names[(episode == 2) & (t >= 450)] == "held_30_60s").all()
    table = phase_error(arrays, episodes)
    assert table["normal"]["rows"] == 3 * 150 + 250 and table["stalled"]["rows"] == 2 * 350     # no expert-driven rows
    assert sum(table[name]["rows"] for name in PHASES) == 3 * steps
    assert math.isclose(sum(table[name]["share"] for name in PHASES), 1.0)
    assert table["normal"]["translation_mm"] == 0.0 and table["free_stuck"]["translation_mm"] == 0.0
    assert math.isclose(table["held_10_30s"]["translation_mm"], 10.0, rel_tol=1e-6)
    assert math.isclose(table["stalled"]["translation_mm"], 5.0, rel_tol=1e-6)
    # a single cohort has no `episode` column: its `row` is the episode
    single = {key: value for key, value in arrays.items() if key != "episode"}
    assert phase_error(single, episodes)["stalled"]["rows"] == 2 * 350
    assert phase_error(dict(arrays, expert=np.ones(4 * steps, bool)), episodes) == {}


def test_paired_episodes_are_compared_by_outcome_and_by_tip_distance():
    steps, tip = 200, schema.SLICES["tip_pos"]

    def cohorts(offset, free_closed):
        obs = np.zeros((2 * steps, schema.STATE_DIM), np.float32)
        obs[:, tip.start] = offset
        episodes = [dict(episode=0, stall="a", held=False, closed=free_closed, theta_final_deg=0.0 if free_closed else 90.0),
                    dict(episode=1, stall="b", held=True, closed=False, theta_final_deg=80.0)]
        return dict(obs=obs, episode=np.repeat(np.arange(2), steps)), episodes

    expert, other = cohorts(0.0, True), cohorts(0.02, False)
    pairs = compare_pairs(*expert, *other)
    assert pairs["pairs"] == 2 and pairs["mismatched_starts"] == 0
    assert pairs["closed_agreement"] == 0.5 and pairs["closed_agreement_free"] == 0.0
    assert pairs["closed_both_expert_only_other_only_neither"] == dict(free=[0, 1, 0, 0], held=[0, 0, 0, 1])
    assert math.isclose(pairs["median_tip_distance_m"], 0.02, rel_tol=1e-5)
    assert math.isclose(pairs["median_tip_distance_first_10s_m"], 0.02, rel_tol=1e-5)
    assert pairs["median_final_theta_difference_deg"] == 45.0
    assert math.isclose(pairs["median_path_distance_first_10s_m"], 0.02, rel_tol=1e-5)
    same = compare_pairs(*expert, *expert)
    assert same["closed_agreement"] == 1.0 and same["closed_agreement_free"] == 1.0 and same["median_tip_distance_m"] == 0.0


def test_the_path_distance_ignores_the_tempo_along_the_path():
    path = np.stack([np.linspace(0.0, 1.0, 101), np.zeros(101), np.zeros(101)], axis=1)
    slow = np.stack([np.linspace(0.0, 0.5, 101), np.full(101, 0.01), np.zeros(101)], axis=1)     # same line, half speed, 1 cm aside
    assert np.allclose(path_distance(slow, path), 0.01)
    assert np.linalg.norm(slow - path, axis=1).mean() > 0.2                                     # at the same step it is far behind
    beyond = np.array([[1.3, 0.0, 0.4]])
    assert np.allclose(path_distance(beyond, path), 0.5)                                        # past the end: to the last point
    assert np.allclose(path_distance(beyond, path[:1]), np.linalg.norm(beyond[0]))              # a path of one point
    still = np.zeros((5, 3))                                                                    # an arm that never moved
    assert np.allclose(path_distance(np.array([[0.0, 0.03, 0.04]]), still), 0.05)


def test_a_stored_cohort_comes_back_as_it_was(tmp_path):
    cohort = Cohort(arrays=dict(obs=np.random.rand(5, 96).astype(np.float32), row=np.arange(5, dtype=np.int32)),
                    episodes=[dict(row=0, held=True, closed=False)], wall_seconds=1.5)
    path = cohort_path(tmp_path, 3, "last.pt")
    assert path.name == "cohort_03_last.npz" and load_cohort(path) is None
    save_cohort(path, cohort)
    back = load_cohort(path)
    assert back.episodes == cohort.episodes and back.wall_seconds == 1.5
    assert all(np.array_equal(back.arrays[key], value) for key, value in cohort.arrays.items())
    drivers = paired_drivers({"last.pt": object()}, noise_seed=0, control_noise_seeds=(0, 1))
    assert list(drivers) == ["expert", "dit_noise_seed_1", "last.pt"]      # the label seed itself is no control
    assert [seed for _, seed in drivers.values()] == [0, 1, 0] and drivers["expert"][0] is None
    assert paired_complete(tmp_path, 1, ["last.pt"]) is False
    assert paired_complete(tmp_path, 4, ["last.pt"]) is False              # cohorts 0..2 are missing
    for index in range(3):
        save_cohort(cohort_path(tmp_path, index, "last.pt"), cohort)
    assert paired_complete(tmp_path, 4, ["last.pt"]) and not paired_complete(tmp_path, 4, ["last.pt", "expert"])
    path.with_suffix(".json").unlink()                          # no episode table: the cohort was never finished
    assert load_cohort(path) is None and not paired_complete(tmp_path, 4, ["last.pt"])


def test_outcome_table_splits_by_hinge():
    row = dict(closed=True, ever_closed=True, first_closed_step=150, env_success=False, forbidden_vendored=False,
               forbidden_bench=False, guard=False, eot_step=160, steps=175)
    episodes = [dict(row, held=False), dict(row, held=False, closed=False), dict(row, held=True, closed=False, eot_step=-1)]
    table = outcome_table(episodes)
    assert table["free"]["episodes"] == 2 and table["free"]["closed"] == 1 and table["held"]["closed"] == 0
    assert table["free"]["median_seconds_to_closed"] == pytest.approx(10.0) and table["all"]["eot_fired"] == 2
    assert outcome_table([])["all"]["closed_rate"] is None


def test_the_paired_report_is_printed_for_controls_and_teachers():
    steps = 200
    row = dict(closed=True, ever_closed=True, first_closed_step=150, env_success=False, forbidden_vendored=False,
               forbidden_bench=False, guard=False, eot_step=160, steps=steps, theta_final_deg=0.0)
    episodes = [dict(row, episode=0, stall="a", held=False), dict(row, episode=1, stall="b", held=True, closed=False)]
    obs = np.zeros((2 * steps, schema.STATE_DIM), np.float32)
    episode = np.repeat(np.arange(2), steps)
    label = np.zeros((2 * steps, 7), np.float32)
    label[:, 0] = 1.0
    arrays = dict(obs=obs, episode=episode, row=episode, t=np.tile(np.arange(steps), 2), label=label, pred=label * 0.5,
                  expert=np.zeros(2 * steps, bool))
    pairs = compare_pairs(arrays, episodes, arrays, episodes)
    entry = dict(outcomes=outcome_table(episodes), pairs=pairs)
    report = dict(expert=outcome_table(episodes), controls={"dit_noise_seed_1": dict(entry, noise_seed=1)},
                  teachers={"last.pt": dict(entry, action_error=action_error(label, label * 0.5),
                                            phases=phase_error(arrays, episodes))})
    text = format_paired(report)
    assert "expert: free closed 1/1, held 0/1" in text and "dit_noise_seed_1 (the DiT again)" in text
    assert "same outcome as the expert in 100% of pairs (100% of the free ones)" in text
    assert "last.pt: free closed 1/1" in text and "on-policy error 5.00 mm per step (50% of the label)" in text
    assert "normal" in text and "held_10_30s" in text and "free_stuck" not in text       # only phases that have rows
    # no pairs at all (the seeds did not give the same cohorts): still printable
    unpaired = compare_pairs(arrays, episodes, arrays, [dict(e, stall="other") for e in episodes])
    assert unpaired["pairs"] == 0 and unpaired["mismatched_starts"] == 2
    assert "no pairs with the expert" in format_paired(dict(report, controls={"x": dict(entry, pairs=unpaired)}, teachers={}))


def test_the_teacher_environment_is_tcp_full_from_the_dit_start_pose():
    kwargs = teacher_env_kwargs(123)
    assert kwargs["start_states"] == ["sd_right"] and kwargs["physics_seed"] == 123
    assert kwargs["collision_observations"] is True and kwargs["tip_speed_cap"] == 0.15
    assert kwargs["stalls"] == "all" and kwargs["held_probability"] == 0.5 and kwargs["held_assignment"] == "balanced"
    assert kwargs["contact_library"] is None and kwargs["contact_start_probability"] == 0.0
    assert "terminate_on_contact" not in kwargs                # the vendored default (True) is what PPO will run with
    assert teacher_env_kwargs(1, terminate_on_contact=False)["terminate_on_contact"] is False
    if REFERENCE_TEACHER.exists():
        reference = torch.load(REFERENCE_TEACHER, map_location="cpu", weights_only=False)["metadata"]["env_kwargs"]
        different = {k for k in set(kwargs) | set(reference) if kwargs.get(k, "<absent>") != reference.get(k, "<absent>")}
        assert different == {"physics_seed", "start_states"}


def test_the_checkpoint_is_accepted_by_the_vendored_loaders(tmp_path):
    teacher, _ = trained_teacher(updates=5)
    cfg = DaggerConfig(out=str(tmp_path), slot=2)
    state = checkpoint(teacher, cfg, completed=1, collected_rows=2048, dataset_size=2048, evaluation=None)
    path = tmp_path / "round_01.pt"
    atomic_save(state, path)
    checks = accept(path, REFERENCE_TEACHER if REFERENCE_TEACHER.exists() else None)
    assert checks["action_contract"] == [7, {"nullspace_action": True}] and checks["canonical_action_contract"] is True
    assert checks["strict_load"] and checks["hidden_inputs_zero"] and checks["output_independent_of_hidden_inputs"]
    assert checks["tcp_student.load_teacher"] is True
    assert checks["tcp_evaluate.prepare_checkpoint"] == dict(collision_observations=True, start_states=["sd_right"])
    assert np.ravel(checks["policy_anchor"]["sigma"]).tolist() == [pytest.approx(math.exp(-2.0))] * 7
    if "reference" in checks:
        assert checks["reference"]["same_top_level_keys"] and checks["reference"]["same_args_keys"]
        assert set(checks["reference"]["env_kwargs_differences"]) == {"physics_seed", "start_states"}
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["metadata"]["distillation"]["label"]["slot"] == 2
    assert loaded["metadata"]["distillation"]["collection_overrides"] == {"terminate_on_contact": False}
    # a reachable hidden input must be refused
    broken = dict(state, agent={k: v.clone() for k, v in state["agent"].items()})
    broken["agent"]["actor_mean.0.weight"][0, 7] = 0.1
    atomic_save(broken, tmp_path / "broken.pt")
    with pytest.raises(AssertionError):
        accept(tmp_path / "broken.pt")
