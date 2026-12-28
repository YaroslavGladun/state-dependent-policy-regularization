"""The hook's reserve from the simulator's geometry and the hidden seat offset (distill/margin.py)."""
import pytest
import torch

from lerobot_benchmark.distill import margin


class FakeEnv:
    """Just enough of an env for the offset's own arithmetic."""

    def __init__(self, n):
        self.num_envs, self.device = n, torch.device("cpu")
        self.calls = []
        self.unwrapped = self

    def _initialize_episode(self, env_idx, options):
        self.calls.append(env_idx.clone())

    def _geometry(self):
        return {"d_seat": torch.zeros(self.num_envs)}

    def evaluate(self):
        return {"d_seat": self._geometry()["d_seat"]}


def test_offsets_are_drawn_within_the_range_and_grow_over_the_ramp():
    offsets = margin.HiddenSeatOffset(FakeEnv(8), along=0.02, across=0.01, seed=3, ramp_episodes=1000)
    assert offsets.scale == 0.0 and torch.equal(offsets.draw(8), torch.zeros(8, 3))
    offsets.episodes = 500
    half = offsets.draw(4000)
    assert float(half[:, 0].abs().max()) <= 0.01 + 1e-9 and float(half[:, 1].abs().max()) <= 0.005 + 1e-9
    assert float(half[:, 0].abs().max()) > 0.0095 and float(half[:, 2].abs().max()) == 0.0
    offsets.episodes = 5000
    full = offsets.draw(4000)
    assert offsets.scale == 1.0 and 0.0195 < float(full[:, 0].abs().max()) <= 0.02 and 0.0095 < float(full[:, 1].abs().max()) <= 0.01
    assert abs(float(full[:, 0].mean())) < 0.001                       # both directions
    with pytest.raises(ValueError):
        margin.HiddenSeatOffset(FakeEnv(2), along=-0.01, across=0.0)


@pytest.mark.gpu
def test_the_seat_moves_by_the_offset_the_believed_hinge_does_not_and_offsets_do_not_add_up():
    from lerobot_benchmark.distill import schema
    from lerobot_benchmark.distill.env import make_state_env

    plain = make_state_env(4, 131_001)
    try:
        obs_plain, _ = plain.reset(seed=121_001)
        home = plain.unwrapped.seat_art.pose.p.clone()
        hinge = plain.unwrapped._hinge.clone()
        nominal = margin.ear_margins(plain.unwrapped)
    finally:
        plain.close()
    env = make_state_env(4, 131_001)
    try:
        offsets = margin.HiddenSeatOffset(env, along=0.02, across=0.02, seed=5)
        u = env.unwrapped
        for _ in range(3):                                             # every reset places the seat from its home again
            obs, _ = env.reset(seed=121_001)
            assert torch.allclose(u.seat_art.pose.p, home + offsets.offset, atol=1e-5)
            assert float(offsets.offset.abs().max()) <= 0.02 and float(offsets.offset.abs().max()) > 0.002
        assert torch.equal(u._hinge, hinge)                            # what the state is built from stays
        span = schema.SLICES["hinge_pos"]
        assert torch.allclose(obs[:, span] if not isinstance(obs, dict) else obs["state"][:, span],
                              obs_plain[:, span] if not isinstance(obs_plain, dict) else obs_plain["state"][:, span], atol=1e-5)
        believed, true = margin.ear_margins(u), margin.ear_margins(u, seat_offset=offsets.offset)
        assert torch.allclose(believed["inside"], nominal["inside"], atol=1e-4)   # same robot start, same believed seat
        # a seat that stands further to its working side has the ear less far inside by exactly that much
        sign = torch.where(u._side > 0, 1.0, -1.0)
        assert torch.allclose(true["inside"] - believed["inside"], sign * offsets.offset[:, 1], atol=1e-4)
    finally:
        env.close()


@pytest.mark.gpu
def test_a_partial_reset_moves_only_its_rows_and_success_is_judged_at_the_real_seat():
    from lerobot_benchmark.distill.env import make_state_env

    env = make_state_env(4, 131_001)
    try:
        offsets = margin.HiddenSeatOffset(env, along=0.02, across=0.02, seed=9)
        u = env.unwrapped
        env.reset(seed=121_001)
        home = offsets.home[0].clone()
        before = offsets.offset.clone()
        env.reset(seed=121_002, options=dict(env_idx=torch.tensor([1, 3], device=u.device)))
        assert torch.equal(offsets.offset[[0, 2]], before[[0, 2]]) and not torch.equal(offsets.offset[[1, 3]], before[[1, 3]])
        assert torch.allclose(u.seat_art.pose.p, home + offsets.offset, atol=1e-5)
        info = u.evaluate()
        believed = u._geometry()["d_seat"]                                # outside evaluate: what the state is built from
        hinge = u._hinge.clone()
        u._hinge = hinge + offsets.offset
        try:
            real = u._geometry()["d_seat"]
        finally:
            u._hinge = hinge
        assert torch.allclose(info["d_seat"], believed, atol=1e-6) and torch.allclose(info["d_seat_true"], real, atol=1e-6)
        assert float((real - believed).abs().max()) > 1e-3               # the two differ, so the check means something
    finally:
        env.close()


@pytest.mark.gpu
def test_a_policy_that_never_moves_hooks_nothing_with_the_seat_off_its_place():
    from lerobot_benchmark.distill.env import make_state_env

    class Still:
        def act(self, obs):
            return torch.zeros(obs.shape[0], 7, device=obs.device)

    env = make_state_env(4, 131_001)
    try:
        offsets = margin.HiddenSeatOffset(env, along=0.02, across=0.02, seed=5)
        result = margin.measure(env, Still(), seed=121_001, steps=5, offsets=offsets)
    finally:
        env.close()
    out = margin.summary(result)
    assert out["free"]["rows"] + out["held"]["rows"] == 4
    assert out["free"]["seat_moved"] == 0 and out["held"]["seat_moved"] == 0 and out["free"]["closed"] == 0
    assert torch.isnan(result["inside"]).all() and float(result["offset"].abs().max()) > 0.002


def test_the_summary_counts_rows_and_takes_percentiles_over_the_seats_that_moved():
    nan = float("nan")
    result = dict(held=torch.tensor([False, False, False, True, True]), moved_step=torch.tensor([10, 12, -1, 30, -1]),
                  closed=torch.tensor([True, False, False, True, False]), best_reserve=torch.tensor([0.01, 0.02, -0.03, 0.005, -0.01]),
                  inside=torch.tensor([0.010, 0.020, nan, 0.004, nan]), behind=torch.tensor([0.005, 0.007, nan, 0.003, nan]),
                  deepest_behind=torch.tensor([0.012, nan, nan, 0.006, nan]), deepest_inside=torch.tensor([0.011, nan, nan, 0.002, nan]))
    out = margin.summary(result)
    assert out["free"]["rows"] == 3 and out["free"]["seat_moved"] == 2 and out["free"]["closed"] == 1
    assert out["free"]["inside_cm"] == [1.1, 1.5, 1.9] and out["free"]["deepest_behind_cm"] == [1.2, 1.2, 1.2]
    assert out["held"]["rows"] == 2 and out["held"]["seat_moved"] == 1 and out["held"]["inside_cm"] == [0.4, 0.4, 0.4]
    assert out["free"]["best_reserve_cm_where_never_moved"] == [-3.0, -3.0, -3.0]


def test_only_the_asked_share_of_episodes_gets_an_offset():
    offsets = margin.HiddenSeatOffset(FakeEnv(8), along=0.02, across=0.02, seed=3, share=0.5)
    drawn = offsets.draw(4000)
    none = (drawn == 0).all(1)
    assert 0.45 < float(none.float().mean()) < 0.55
    assert 0.0195 < float(drawn[~none, 0].abs().max()) <= 0.02          # the others keep the whole range
    with pytest.raises(ValueError):
        margin.HiddenSeatOffset(FakeEnv(2), along=0.02, across=0.02, share=0.0)
