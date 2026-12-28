"""How much of the blade is really behind the seat when a policy pulls: the hook's reserve, from the simulator's own geometry.

The blade hooks the raised seat with the ends of its crossbar (the vendored `EARS`, 3.2 cm either side of the blade tip).
For the ear on the seat's side, in the seat's own frame (the vendored `_hook`'s frame: along the seat, across it, through
it), two numbers decide whether a pull brings the seat:

- `inside`: how far the ear is inside the seat's side edge (positive = over the seat, behind it once it is deep enough);
- `behind`: how far the ear is past the seat's top face, the face that looks away from the robot while the seat is raised.

A hook holds while both are positive; their smaller one is the reserve, the distance by which the real seat or the real
blade may differ from the simulated ones before the pull brings nothing. The robot tests of 2026-11-12 and 2026-11-13
(docs/notes/student.md) are what this is for: there the blade pulled back unloaded.

`hidden_seat_offset` moves the seat without telling the policy's state (the hinge the observation is built from stays
where it was), which is what a seat or blade that differs from the model looks like to a policy that trusts its state.
"""
from __future__ import annotations

import torch

from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl.env import base  # noqa: E402
from toilet_seat_rl.stall_env import HOOK_BEHIND  # noqa: E402


ALONG_FROM, ALONG_PAST_TARGET = 0.12, 0.15       # the vendored `_hook`: an ear this far along the seat can hook it


def ear_fields(u, theta: torch.Tensor | None = None, seat_offset: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """For both ears, (N, 2) each: `inside` and `behind` (m), `along` (m, the ear's distance from the hinge along the
    seat) and `placed` (the ear is at a place along the seat where the vendored `_hook` lets an ear hook).
    `seat_offset` (N, 3, world) is where the seat really is relative to the hinge the env believes in (see
    `HiddenSeatOffset`)."""
    theta = u.seat_art.qpos[:, 0] if theta is None else theta
    tip = u.agent.tip.pose
    ears = torch.einsum("nij,kj->nki", base.quaternion_to_matrix(tip.q), u._ears) + tip.p[:, None]
    hinge = u._hinge if seat_offset is None else u._hinge + seat_offset
    local = torch.einsum("nji,nkj->nki", u._seat_R(theta), ears - hinge[:, None])
    target = torch.where((u._side > 0)[:, None], u._ear_target[:, 0], u._ear_target[:, 1])
    sign, edge = target[:, None, 3].sign(), target[:, None, 3].abs()
    inside = edge - sign * local[..., 1]                              # positive = over the seat
    behind = local[..., 2] - (target[:, None, 2] - HOOK_BEHIND)      # positive = past the top face
    placed = (local[..., 0] > ALONG_FROM) & (local[..., 0] < target[:, None, 0] + ALONG_PAST_TARGET)
    return dict(inside=inside, behind=behind, along=local[..., 0], placed=placed)


def ear_margins(u, theta: torch.Tensor | None = None, seat_offset: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Per row, for the ear with the larger reserve among the placed ones (both ears if neither is): its `ear_fields`
    and `reserve` = min(inside, behind)."""
    ears = ear_fields(u, theta, seat_offset)
    reserve = torch.minimum(ears["inside"], ears["behind"])
    pick = torch.where(ears["placed"], reserve, reserve - 10.0).argmax(1, keepdim=True)
    return {key: value.gather(1, pick)[:, 0] for key, value in dict(ears, reserve=reserve).items()}


class HiddenSeatOffset:
    """Each episode the seat stands `offset` away from where the env's hinge (and so the policy's state) has it: drawn
    uniformly per row within +-`along` m along the toilet's axis and +-`across` m across it at every reset. With
    `ramp_episodes` the range grows linearly from nothing to the full one over that many episodes (a curriculum for
    training). With `share` below 1 only that share of the episodes gets an offset and the others have the seat where
    the state has it, so the task itself stays in the training mix. The seat's home pose is read at the first reset,
    before anything was moved, so offsets never add up."""

    def __init__(self, env, along: float, across: float, seed: int = 0, ramp_episodes: int = 0, share: float = 1.0):
        if along < 0 or across < 0 or ramp_episodes < 0:
            raise ValueError("hidden seat offsets and their ramp must not be negative")
        if not 0.0 < share <= 1.0:
            raise ValueError("the share of episodes with a hidden seat offset must lie in (0, 1]")
        self.u = env.unwrapped
        self.along, self.across, self.ramp_episodes, self.share = float(along), float(across), int(ramp_episodes), float(share)
        self.offset = torch.zeros(self.u.num_envs, 3, device=self.u.device)
        self.generator = torch.Generator().manual_seed(int(seed))
        self.episodes = 0
        self.home = None
        if getattr(self.u, "hook_start_library", None):
            raise ValueError("starts from the hook library are validated against the seat's believed place")
        inner = self.u._initialize_episode

        def initialize(env_idx, options):
            inner(env_idx, options)
            self.apply(env_idx)

        self.u._initialize_episode = initialize
        self._judge_true_clearance()

    def _judge_true_clearance(self) -> None:
        """Success asks the blade to be `success_retreat` clear of the seat. The vendored `_geometry` measures that
        from the believed hinge, so the env would call an episode closed with the blade 2 cm nearer the real seat than
        asked, or refuse one that is clear. While `evaluate` runs, the clearance is taken from the seat's real place;
        the `d_seat` it returns (the state's `tip_to_seat`, the retreat shaping) stays the believed one."""
        u = self.u
        geometry, evaluate = u._geometry, u.evaluate
        self._judging, self._believed_clearance = False, None

        def true_geometry():
            g = geometry()
            if self._judging:
                believed = u._hinge
                u._hinge = believed + self.offset
                try:
                    real = geometry()["d_seat"]
                finally:
                    u._hinge = believed
                self._believed_clearance, g["d_seat"] = g["d_seat"], real
            return g

        def judged():
            self._judging, self._believed_clearance = True, None
            try:
                info = evaluate()
            finally:
                self._judging = False
            if self._believed_clearance is not None and "d_seat" in info:
                info["d_seat_true"], info["d_seat"] = info["d_seat"], self._believed_clearance
            return info

        u._geometry, u.evaluate = true_geometry, judged

    @property
    def scale(self) -> float:
        return 1.0 if not self.ramp_episodes else min(1.0, self.episodes / self.ramp_episodes)

    def draw(self, count: int) -> torch.Tensor:
        unit = 2 * torch.rand(count, 2, generator=self.generator) - 1
        if self.share < 1.0:
            unit = unit * (torch.rand(count, 1, generator=self.generator) < self.share)
        return self.scale * torch.stack([unit[:, 0] * self.along, unit[:, 1] * self.across, torch.zeros(count)], 1)

    def apply(self, env_idx: torch.Tensor) -> None:
        from mani_skill.utils.structs.pose import Pose

        u = self.u
        if self.home is None:
            pose = u.seat_art.pose
            self.home = (pose.p.clone(), pose.q.clone())
        self.offset[env_idx] = self.draw(len(env_idx)).to(u.device)
        self.episodes += len(env_idx)
        u.seat_art.set_root_pose(Pose.create_from_pq(self.home[0][env_idx] + self.offset[env_idx], self.home[1][env_idx]))


@torch.no_grad()
def measure(env, policy, *, seed: int, steps: int = 450, offsets: HiddenSeatOffset | None = None, moved_deg: float = 2.0) -> dict:
    """Drive a state policy and record, per row, the hook at the last step before the seat first leaves its rest angle by
    `moved_deg` (NaN for a seat that never did), the deepest the ear got past the top face before that while it was
    inside the seat's edge at a place where it can hook (`deepest_behind`, and `deepest_inside` there; NaN if it never
    was), and whether the episode ended in success within `steps`. At the pull the ear rests on the top face, so
    `behind` is then the contact distance: the reserve in depth is `deepest_behind`, the reserve sideways is `inside`
    at the pull. The env must not reset rows by itself (`make_state_env` does not)."""
    u = env.unwrapped
    obs, _ = env.reset(seed=int(seed))
    n = u.num_envs
    rest = u.seat_art.qpos[:, 0].clone()
    moved = torch.full((n,), -1, dtype=torch.long, device=u.device)
    at_pull = {key: torch.full((n,), float("nan"), device=u.device) for key in ("inside", "behind", "reserve", "along")}
    if getattr(env, "auto_reset", False):
        raise ValueError("measure needs an env that leaves ended rows alone")
    best = {key: torch.full((n,), -1.0, device=u.device) for key in ("reserve",)}
    deepest = {key: torch.full((n,), float("nan"), device=u.device) for key in ("behind", "inside")}
    closed = torch.zeros(n, dtype=torch.bool, device=u.device)
    ended = torch.zeros(n, dtype=torch.bool, device=u.device)
    held = u._held.clone()
    for t in range(int(steps)):
        theta = u.seat_art.qpos[:, 0]
        m = ear_margins(u, theta, None if offsets is None else offsets.offset)
        waiting = (moved < 0) & ~ended
        for key in at_pull:
            at_pull[key] = torch.where(waiting, m[key], at_pull[key])
        best["reserve"] = torch.where(waiting, torch.maximum(best["reserve"], m["reserve"]), best["reserve"])
        deeper = waiting & m["placed"] & (m["inside"] > 0) & ~(m["behind"] <= deepest["behind"])
        deepest["inside"] = torch.where(deeper, m["inside"], deepest["inside"])
        deepest["behind"] = torch.where(deeper, m["behind"], deepest["behind"])
        action = policy.act(obs["state"] if isinstance(obs, dict) else obs).clamp(-1, 1)
        obs, _, term, trunc, info = env.step(action)
        theta = info["seat_theta"]
        moved = torch.where(waiting & (theta < rest - torch.deg2rad(torch.tensor(moved_deg))), torch.full_like(moved, t), moved)
        finished = (term | trunc) & ~ended
        closed |= finished & info["success"]
        ended |= term | trunc
        if bool(ended.all()):
            break
    never = moved < 0
    for key in at_pull:
        at_pull[key] = torch.where(never, torch.full_like(at_pull[key], float("nan")), at_pull[key])
    return dict(held=held.cpu(), moved_step=moved.cpu(), closed=closed.cpu(), best_reserve=best["reserve"].cpu(),
                offset=None if offsets is None else offsets.offset.cpu(), deepest_behind=deepest["behind"].cpu(),
                deepest_inside=deepest["inside"].cpu(), **{key: value.cpu() for key, value in at_pull.items()})


def summary(result: dict) -> dict:
    """Counts and centimetre percentiles (10 %, median, 90 %) of a `measure` result, for free and held seats. The
    percentiles are over the rows whose seat moved, so two results compare different rows when their counts differ."""
    out = {}
    for name, rows in (("free", ~result["held"]), ("held", result["held"])):
        got = rows & (result["moved_step"] >= 0)
        entry = dict(rows=int(rows.sum()), seat_moved=int(got.sum()), closed=int((rows & result["closed"]).sum()))
        for key in ("inside", "behind", "deepest_behind", "deepest_inside"):
            values = 100 * result[key][got]
            values = values[~values.isnan()]
            entry[key + "_cm"] = [round(float(v), 2) for v in torch.quantile(values, torch.tensor([0.1, 0.5, 0.9]))] if len(values) else None
        stuck = rows & ~got
        entry["best_reserve_cm_where_never_moved"] = [round(float(v), 2) for v in torch.quantile(100 * result["best_reserve"][stuck], torch.tensor([0.1, 0.5, 0.9]))] if int(stuck.sum()) else None
        out[name] = entry
    return out
