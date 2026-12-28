"""The hybrid labeller: who labels a state, and the stuck-seat takeover (no simulator)."""
import math
from types import SimpleNamespace

import torch

from lerobot_benchmark.distill import hybrid
from lerobot_benchmark.distill.hybrid import HybridExpert, outcome_counts


class FakeEnv:
    """Three rows; the adapter maps joint actions to TCP actions by identity."""

    def __init__(self):
        n = 3
        self.unwrapped = SimpleNamespace(
            num_envs=n, device=torch.device("cpu"), agent=SimpleNamespace(robot=SimpleNamespace(qpos=torch.zeros(n, 7))),
            seat_art=SimpleNamespace(qpos=torch.full((n, 1), math.radians(95.0)), qvel=torch.zeros(n, 1)))
        self.adapter = SimpleNamespace(encode_joint_action=lambda q, a: a, delta_action=lambda q, a: a)


class FakeHook:
    def __init__(self):
        self.calls, self.a_prev = 0, None

    def __call__(self, info):
        self.calls += 1
        return torch.full((3, 7), 5.0)                        # clamped to 1 by the labeller


def labeller(monkeypatch, **kwargs):
    import toilet_seat_rl.tcp_expert_factory as factory

    hooks = []
    monkeypatch.setattr(factory, "make_expert", lambda env, kind, **script: hooks.append(FakeHook()) or hooks[-1])
    teacher = SimpleNamespace(eval=lambda: teacher, act=lambda obs: torch.full((len(obs), 7), -0.5))
    expert = HybridExpert(FakeEnv(), teacher, dict(some_knob=1), **kwargs)
    expert.start()
    return expert, hooks


def info(blade=(0.0, 0.0, 0.0), body=(0.0, 0.0, 0.0)):
    return dict(blade_seat_force=torch.tensor(blade), body_seat_force=torch.tensor(body))


def test_the_teacher_labels_above_the_switch_and_the_hook_below_it(monkeypatch):
    expert, hooks = labeller(monkeypatch, switch_deg=86.0, stall_force=None)
    obs = torch.zeros(3, 96)
    label, by_hook, q = expert.label(obs, info())
    assert not by_hook.any() and torch.all(label == -0.5) and hooks[0].calls == 1      # the hook is queried all the same
    expert.u.seat_art.qpos[1] = math.radians(85.0)
    label, by_hook, _ = expert.label(obs, info())
    assert by_hook.tolist() == [False, True, False]
    assert torch.all(label[1] == 1.0) and torch.all(label[0] == -0.5)
    expert.executed(q, label)
    assert torch.equal(hooks[0].a_prev, label)
    expert.u.seat_art.qpos[1] = math.radians(95.0)                                      # the latch stays
    assert expert.label(obs, info())[1].tolist() == [False, True, False]
    expert.start()                                                                      # a new cohort clears it
    assert len(hooks) == 2 and not expert.label(obs, info())[1].any()


def test_a_seat_that_is_pressed_and_does_not_turn_is_handed_to_the_hook(monkeypatch):
    expert, _ = labeller(monkeypatch, switch_deg=86.0, stall_force=2.0, stall_omega=0.01, stall_steps=3)
    obs = torch.zeros(3, 96)
    expert.u.seat_art.qvel[2] = 0.05                                                    # row 2 is pressed but its seat turns
    pressed = info(blade=(5.0, 0.0, 1.0), body=(0.0, 0.0, 4.0))                         # row 1 is not touched at all
    assert not expert.label(obs, pressed)[1].any()
    assert not expert.label(obs, pressed)[1].any()
    assert not expert.label(obs, info())[1].any()                                       # one step without force: count restarts
    for _ in range(2):
        assert not expert.label(obs, pressed)[1].any()
    assert expert.label(obs, pressed)[1].tolist() == [True, False, False]               # the third step in a row
    assert expert.took_over_stuck.tolist() == [True, False, False]
    assert expert.label(obs, info())[1].tolist() == [True, False, False]                # latched without force too


def test_outcomes_are_counted_by_hinge_with_the_vendored_precedence():
    success = torch.tensor([True, False, False, True, False, False])
    contact = torch.tensor([False, True, False, True, False, False])                   # row 3: contact beats success
    guard = torch.tensor([False, True, True, False, False, False])                     # row 1: contact beats guard
    held = torch.tensor([False, False, False, True, True, True])
    table = outcome_counts(success, contact, guard, held)
    assert table["free"] == dict(episodes=3, success=1, contact=1, guard=1, timeout=0)
    assert table["held"] == dict(episodes=3, success=0, contact=1, guard=0, timeout=2)
    assert hybrid.CONTROL_FREQ == 15
