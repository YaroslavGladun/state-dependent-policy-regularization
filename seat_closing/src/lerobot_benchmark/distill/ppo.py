"""PPO fine-tuning of the distilled teacher, so that it also closes held seats (docs/notes/ppo.md).

The trainer is the vendored `tcp_ppo.train`, untouched. This module supplies what goes around it:

- **Environment.** The teacher's own (`teacher_env_kwargs`: the vendored tcp_full from `sd_right`) with the tool-body
  allowance the DiT's push needs (`tool_body_seat_force_limit`) and training-only options of StallSeatTCP-v0 (held
  brake curriculum, held progress credit, the price of a free seat's failure) plus one of this module
  (`held_failure_credit`: that credit for a held seat's failure too). The evaluation environment is the task itself,
  without those options, on the cohort the DAgger rounds were evaluated on.
- **Anchor.** The vendored anchor pulls the actor mean toward the frozen teacher in every state. Here its weight
  depends on the seat angle: full while the seat is above `anchor_full_deg` (the approach and the pull past balance,
  where the teacher copies the DiT), none below `anchor_free_deg` (a seat that did not fall, which the teacher never
  learnt to handle and PPO has to work out, and everything after a free seat fell).
  With `anchor_hook_full_m` it also lets go as the blade tip nears the hinge plane, so the hook itself can change.
- **Hidden seat offset** (`hidden_seat_offset_m`, training only). Each episode the seat stands up to that far from
  where the state has it (`margin.HiddenSeatOffset`): a hook with millimetres of reserve then fails as it does on the
  robot, and only a hook with a reserve, or a second try after a pull that brought nothing, is paid.
  `hidden_offset_share` keeps the rest of the episodes on the task itself.
- **Hook reserve bonus** (`hook_reserve_bonus`, training only). The offset alone left the hook at a centimetre
  (docs/notes/ppo.md): an episode that closes the seat is paid a little more the more of the blade was really behind
  the seat when it first moved (`HookReserveBonus`).
- **Checkpoint.** A `tcp_state_teacher` as the vendored trainer writes it; `metadata.env_kwargs` is the task
  environment and the training-only options are kept apart under `metadata.training_env_options`.

PPO trains every actor weight, so the 30 state dimensions the DiT cannot see (forces, seat speed, controller lag)
become inputs of the actor here: a held seat can only be told from a free one by how it moves and resists.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.env import ADAPTER, START_STATES, TCP_ENV_ID, make_state_env, teacher_env_kwargs
from lerobot_benchmark.distill.margin import HiddenSeatOffset, ear_fields
from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl import tcp_ppo  # noqa: E402
from toilet_seat_rl.stall_env import HORIZON  # noqa: E402

TIP_XY = slice(schema.SLICES["tip_pos"].start, schema.SLICES["tip_pos"].start + 2)        # raw state: m, robot root frame
HINGE_XY = slice(schema.SLICES["hinge_pos"].start, schema.SLICES["hinge_pos"].start + 2)
TOILET_DIR = schema.SLICES["toilet_dir"]        # raw state: the toilet's axis towards the robot, unit, root frame
SEAT_ANGLE = schema.SLICES["seat"].start        # raw state: theta / theta_rest
SEAT_OMEGA = schema.SLICES["seat"].start + 3    # raw state: omega / 2
BLADE_FORCE = schema.SLICES["blade_force"].start   # raw state: tanh(force / 60 N)


@dataclass
class PpoConfig:
    out: str
    teacher: str                                # the distilled tcp_state_teacher: the anchor, and the start unless `start`
    start: str | None = None                    # weights to start from when not the teacher (an earlier PPO stage)
    seed: int = 0
    physics_seed: int = 181_001
    eval_seed: int = 121_001                    # the cohort of the DAgger rounds' state-only evaluation
    eval_physics_seed: int = 131_001
    num_envs: int = 512
    num_eval_envs: int = 204
    num_steps: int = 64
    total_timesteps: int = 25_000_000
    learning_rate: float = 2e-5                 # the vendored fine-tunes (tcp_ppo_hook / tcp_ppo_axis)
    critic_learning_rate: float = 3e-4
    num_minibatches: int = 32
    update_epochs: int = 4
    critic_update_epochs: int = 4
    target_kl: float = 0.02
    ent_coef: float = 0.001
    eval_freq: int = 50
    save_freq: int = 10
    critic_warmup_iters: int = 40               # the teacher's critic was never trained
    reset_logstd: float | None = None           # None keeps the teacher's action std (exp(-2))
    anchor_coef: float = 0.1
    anchor_by_seat_angle: bool = True           # False: the vendored anchor, the same weight in every state
    anchor_full_deg: float = 88.0               # seat at or above: full anchor weight
    anchor_free_deg: float = 80.0               # seat at or below: no anchor
    anchor_floor: float = 0.0                   # weight where the seat-angle rule gives none (and on a stuck seat)
    anchor_stuck_force: float | None = None     # N on the blade ... (None: no stuck-seat rule)
    anchor_stuck_omega: float = 0.01            # ... while the seat turns slower than this, rad/s: weight = floor
    anchor_hook_full_m: float | None = None     # blade tip this far past the hinge plane or less (negative = before it):
    anchor_hook_free_m: float = 0.0             # full weight; at `anchor_hook_free_m` or deeper: floor (None: no such rule)
    hidden_seat_offset_m: float = 0.0           # training only: the seat stands up to this far (along and across the
    hidden_offset_ramp_episodes: int = 0        # toilet's axis) from where the state has it, see margin.HiddenSeatOffset
    hidden_offset_share: float = 1.0            # the share of training episodes with that offset; the others have none
    hook_reserve_bonus: float = 0.0             # training only, as a share of a success: see `HookReserveBonus`
    hook_reserve_target_m: float = 0.03         # the reserve (deep and sideways) that earns the whole bonus
    seat_rest_deg: float = 96.0                 # theta_rest of every stall (checked against the env)
    tool_body_seat_force_limit: float = 20.0    # the DiT pushes with the tool body resting on the seat
    held_failure_credit: float = 0.0            # training only: see `pay_held_failures`
    env: dict = field(default_factory=dict)     # training-only StallSeatTCP-v0 options


class SeatAngleAnchor(tcp_ppo.PolicyAnchor):
    """The vendored mean anchor, weighted per state by what the raw observation says about the seat: full weight
    while it is above `full_deg`, `floor` below `free_deg`, and `floor` as well while the blade presses (more than
    `stuck_force`) a seat that does not turn (slower than `stuck_omega`): a stuck seat is where the policy must be
    free to do something else than the reference. With `hook_full_m` the weight also falls from full to `floor`
    as the blade tip goes from `hook_full_m` to `hook_free_m` past the hinge plane (along the toilet's axis, away from
    the robot; negative = still before the plane): the way round the seat's edge and the hook itself are then PPO's to
    change, the approach up to there stays the reference's."""

    def __init__(self, reference, full_deg: float, free_deg: float, rest_deg: float, floor: float = 0.0,
                 stuck_force: float | None = None, stuck_omega: float = 0.01, hook_full_m: float | None = None,
                 hook_free_m: float = 0.0):
        super().__init__(reference)
        if not 0.0 <= free_deg < full_deg <= rest_deg or not 0.0 <= floor <= 1.0:
            raise ValueError("anchor angles must satisfy 0 <= free < full <= rest, and 0 <= floor <= 1")
        if hook_full_m is not None and not hook_full_m < hook_free_m:
            raise ValueError("the anchor must be full before it is free: anchor_hook_full_m < anchor_hook_free_m")
        self.full, self.free, self.floor = full_deg / rest_deg, free_deg / rest_deg, float(floor)
        self.stuck_force = None if stuck_force is None else math.tanh(float(stuck_force) / 60.0)
        self.stuck_omega = float(stuck_omega) / 2.0
        self.hook_full, self.hook_free = hook_full_m, float(hook_free_m)

    def weight(self, observations: torch.Tensor) -> torch.Tensor:
        gate = ((observations[:, SEAT_ANGLE] - self.free) / (self.full - self.free)).clamp(0.0, 1.0)
        if self.stuck_force is not None:
            stuck = (observations[:, BLADE_FORCE] > self.stuck_force) & (observations[:, SEAT_OMEGA].abs() < self.stuck_omega)
            gate = torch.where(stuck, torch.zeros_like(gate), gate)
        if self.hook_full is not None:
            depth = -((observations[:, TIP_XY] - observations[:, HINGE_XY]) * observations[:, TOILET_DIR]).sum(-1)
            gate = gate * ((self.hook_free - depth) / (self.hook_free - self.hook_full)).clamp(0.0, 1.0)
        return self.floor + (1.0 - self.floor) * gate

    def loss(self, distribution, observations):
        with torch.no_grad():
            reference = self.reference.dist(observations)
            weight = self.weight(observations)
        distance = 0.5 * ((distribution.mean - reference.mean) / reference.stddev).square().mean(-1)
        return (weight * distance).mean()

    @torch.no_grad()
    def metrics(self, agent, observations):
        current, reference = agent.dist(observations), self.reference.dist(observations)
        weight = self.weight(observations)
        distance = 0.5 * ((current.mean - reference.mean) / reference.stddev).square().mean(-1)
        divergence = torch.distributions.kl_divergence(current, reference).mean(-1)
        anchored = weight >= 0.5

        def mean(values: torch.Tensor) -> float:
            return float(values.mean()) if len(values) else 0.0

        return dict(anchor_mean_loss=float((weight * distance).mean()), anchor_kl=float((weight * divergence).mean()),
                    anchor_weight=float(weight.mean()), anchor_distance_anchored=mean(distance[anchored]),
                    anchor_distance_free=mean(distance[~anchored]))


def pay_held_failures(env, credit: float):
    """Training only: a held seat's failure (forbidden contact, guard) is paid `credit` x the closing progress it
    banked, as the vendored `held_progress_credit` pays a held timeout.

    With the vendored option alone a pull that ends in a contact loses what a pull that stops and waits keeps, so
    waiting beside a seat pulled a little is the safer return (the PPO polish runs of docs/notes/ppo.md). With both, a
    held episode that does not succeed is worth the same however it ends: -1 + credit x progress. The vendored env is
    not edited: the reward function of this one instance is wrapped, where `_held` still belongs to the ending episode."""
    if not 0.0 <= credit < 1.0:
        raise ValueError("a held failure must stay below a success: 0 <= held_failure_credit < 1")
    base = env.unwrapped
    inner = base.compute_dense_reward

    def compute_dense_reward(obs, action, info):
        reward = inner(obs, action, info)
        progress = ((base._theta_rest - info["seat_theta"]) / base._theta_rest).clamp(0.0, 1.0)
        return reward + base.REWARD_MAX * credit * progress * (info["fail"] & base._held).to(reward.dtype)

    base.compute_dense_reward = compute_dense_reward
    return env


class HookReserveBonus:
    """Training only: an episode that closes the seat is paid up to `weight` x a success more, by how much of the
    blade was really behind the seat when the seat first moved.

    Per row and ear, `peak` is the deepest the ear got past the seat's top face before the seat moved, counted while
    the ear was over the seat at a place where it can hook and the tool was in no forbidden contact. At the step the
    seat is first `moved_deg` below the angle its episode started at (a reset puts it up to 2 degrees below rest), with
    the blade on the seat, the row is paid
    `weight * min(peak / target, inside / target)` (each clamped to [0, 1]) for its better placed ear, `inside` being
    how far that ear is then inside the seat's side edge. That is paid once per episode: a seat that moved without a
    hook, or was hooked again later, earns nothing more. An episode that ends without success gives the payment
    back, so a hook is worth nothing by itself and closing the seat stays the only way to keep it.

    The geometry is the real one (`offsets`, a `HiddenSeatOffset`, when the seat is off its believed place). The
    vendored env is not edited: the reward and the reset of this one instance are wrapped."""

    def __init__(self, env, weight: float, target_m: float = 0.03, moved_deg: float = 2.0, offsets: HiddenSeatOffset | None = None):
        if not 0.0 < weight <= 0.5 or target_m <= 0 or moved_deg <= 0:
            raise ValueError("the hook reserve bonus must stay well below a success: 0 < weight <= 0.5, positive target and angle")
        u = self.u = env.unwrapped
        self.weight, self.target, self.moved_by, self.offsets = float(weight), float(target_m), math.radians(moved_deg), offsets
        self.peak = torch.zeros(u.num_envs, 2, device=u.device)
        self.paid = torch.zeros(u.num_envs, device=u.device)
        self.moved = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
        self.start = torch.zeros(u.num_envs, device=u.device)             # the seat's angle at the episode's first step
        self.fresh = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
        reward, initialize = u.compute_dense_reward, u._initialize_episode

        def initialize_episode(env_idx, options):
            initialize(env_idx, options)
            self.peak[env_idx], self.paid[env_idx], self.moved[env_idx], self.fresh[env_idx] = 0.0, 0.0, False, True

        def compute_dense_reward(obs, action, info):
            return reward(obs, action, info) + u.REWARD_MAX * self.step(info)

        u._initialize_episode, u.compute_dense_reward = initialize_episode, compute_dense_reward

    @torch.no_grad()
    def step(self, info: dict) -> torch.Tensor:
        """This step's payment per row, in successes: the bonus where the seat first moved, minus everything paid
        where the episode ended without success."""
        u = self.u
        theta = info["seat_theta"]
        ears = ear_fields(u, theta, None if self.offsets is None else self.offsets.offset)
        self.start = torch.where(self.fresh, theta, self.start)
        self.fresh = torch.zeros_like(self.fresh)
        first = ~self.moved & (theta < self.start - self.moved_by)
        before = ~self.moved & ~first                   # the step the seat is found moved is no longer before the pull
        hooking = before[:, None] & ears["placed"] & (ears["inside"] > 0) & ~info["forbidden_contact"].bool()[:, None]
        self.peak = torch.where(hooking, torch.maximum(self.peak, ears["behind"]), self.peak)
        quality = torch.minimum(self.peak / self.target, ears["inside"] / self.target).clamp(0.0, 1.0)
        quality = torch.where(ears["placed"], quality, torch.zeros_like(quality)).amax(1)
        pay = self.weight * quality * (first & (info["blade_seat_force"] > 0)).to(quality.dtype)
        self.moved |= first
        self.paid = self.paid + pay
        lost = info["fail"].bool() | ((u.elapsed_steps >= HORIZON) & ~info["success"].bool())
        back = torch.where(lost, self.paid, torch.zeros_like(self.paid))
        self.paid = self.paid - back
        return pay - back


def _anchor_rule(cfg: PpoConfig) -> dict:
    return dict(by="seat angle", full_deg=cfg.anchor_full_deg, free_deg=cfg.anchor_free_deg, floor=cfg.anchor_floor,
                stuck_force=cfg.anchor_stuck_force, stuck_omega=cfg.anchor_stuck_omega, hook_full_m=cfg.anchor_hook_full_m,
                hook_free_m=cfg.anchor_hook_free_m if cfg.anchor_hook_full_m is not None else None)


def task_env_kwargs(cfg: PpoConfig, physics_seed: int) -> dict:
    """The environment the policy is meant for: the teacher's, plus the tool-body allowance."""
    return teacher_env_kwargs(physics_seed, tool_body_seat_force_limit=float(cfg.tool_body_seat_force_limit))


def arguments(cfg: PpoConfig) -> tcp_ppo.Args:
    anchored = cfg.anchor_coef > 0
    metadata = dict(
        env_id=TCP_ENV_ID, env_kwargs=task_env_kwargs(cfg, cfg.physics_seed), adapter=dict(ADAPTER),
        evaluation=dict(seed=cfg.eval_seed, physics_seed=cfg.eval_physics_seed),
        phase="PPO fine-tune of the DiT-distilled state teacher on held seats; development, simulation only",
        start_distribution=f"full raised starts, {'/'.join(START_STATES)} only",
        teacher=str(Path(cfg.teacher).resolve()),
        training_env_options=dict(cfg.env, **({"held_failure_credit": cfg.held_failure_credit} if cfg.held_failure_credit else {}),
                                  **({"hidden_seat_offset_m": cfg.hidden_seat_offset_m,
                                      "hidden_offset_ramp_episodes": cfg.hidden_offset_ramp_episodes,
                                      "hidden_offset_share": cfg.hidden_offset_share} if cfg.hidden_seat_offset_m else {}),
                                  **({"hook_reserve_bonus": cfg.hook_reserve_bonus,
                                      "hook_reserve_target_m": cfg.hook_reserve_target_m} if cfg.hook_reserve_bonus else {})),
        anchor_weight=(_anchor_rule(cfg) if anchored and cfg.anchor_by_seat_angle else ("uniform" if anchored else None)))
    return tcp_ppo.Args(
        out_dir=str(cfg.out), seed=cfg.seed, checkpoint=str(cfg.start or cfg.teacher),
        anchor_checkpoint=str(cfg.teacher) if anchored else None, anchor_coef=float(cfg.anchor_coef),
        num_envs=cfg.num_envs, num_eval_envs=cfg.num_eval_envs, num_steps=cfg.num_steps,
        total_timesteps=cfg.total_timesteps, learning_rate=cfg.learning_rate,
        critic_learning_rate=cfg.critic_learning_rate, num_minibatches=cfg.num_minibatches,
        update_epochs=cfg.update_epochs, critic_update_epochs=cfg.critic_update_epochs, target_kl=cfg.target_kl,
        ent_coef=cfg.ent_coef, gamma=1.0, gae_lambda=0.95, eval_freq=cfg.eval_freq, save_freq=cfg.save_freq,
        critic_warmup_iters=cfg.critic_warmup_iters, reset_logstd=cfg.reset_logstd, eval_seed=cfg.eval_seed,
        horizon_steps=900, control_freq=15, metadata=metadata)


def run(cfg: PpoConfig) -> str:
    """Train; returns the path of the final (or interrupted) checkpoint. SIGTERM / SIGINT stop it cleanly."""
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.jsonl").exists():
        raise ValueError(f"{out} already holds a run; choose a new directory")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    (out / "ppo_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    def factory(n: int, eval_env: bool = False):
        if eval_env:                                   # the task itself, on the DAgger evaluation cohort
            return make_state_env(n, cfg.eval_physics_seed, tool_body_seat_force_limit=float(cfg.tool_body_seat_force_limit))
        env = make_state_env(n, cfg.physics_seed, tool_body_seat_force_limit=float(cfg.tool_body_seat_force_limit), **cfg.env)
        rest = torch.rad2deg(env.unwrapped._theta_rest)
        if not torch.allclose(rest, torch.full_like(rest, cfg.seat_rest_deg), atol=0.05):
            raise ValueError(f"seat rest angles {float(rest.min()):.2f}..{float(rest.max()):.2f} deg are not {cfg.seat_rest_deg}")
        offsets = None
        if cfg.hidden_seat_offset_m:
            offsets = env.hidden_seat_offset = HiddenSeatOffset(
                env, cfg.hidden_seat_offset_m, cfg.hidden_seat_offset_m, seed=cfg.seed,
                ramp_episodes=cfg.hidden_offset_ramp_episodes, share=cfg.hidden_offset_share)
        if cfg.hook_reserve_bonus:
            env.hook_reserve_bonus = HookReserveBonus(env, cfg.hook_reserve_bonus, cfg.hook_reserve_target_m, offsets=offsets)
        return pay_held_failures(env, cfg.held_failure_credit) if cfg.held_failure_credit else env

    load_anchor = tcp_ppo.load_policy_anchor

    def weighted_anchor(path, observation_dim, expected_contract, device="cpu", snapshot_path=None):
        anchor, provenance = load_anchor(path, observation_dim, expected_contract, device, snapshot_path)
        provenance["loss"] = "mean(weight(seat angle) * mean_over_actions(0.5 * ((mu - frozen_mu) / frozen_sigma)^2))"
        provenance["weight"] = _anchor_rule(cfg)
        return SeatAngleAnchor(anchor.reference, cfg.anchor_full_deg, cfg.anchor_free_deg, cfg.seat_rest_deg,
                               cfg.anchor_floor, cfg.anchor_stuck_force, cfg.anchor_stuck_omega, cfg.anchor_hook_full_m,
                               cfg.anchor_hook_free_m), provenance

    if not cfg.anchor_by_seat_angle:
        return tcp_ppo.train(arguments(cfg), factory)
    tcp_ppo.load_policy_anchor = weighted_anchor
    try:
        return tcp_ppo.train(arguments(cfg), factory)
    finally:
        tcp_ppo.load_policy_anchor = load_anchor


def status(run: Path | str) -> dict:
    """Where a run stands, from `<run>/metrics.jsonl` and the trainer's log `<run>.log` (the environment prints its
    curriculum cohorts and outcome counts there)."""
    run = Path(run)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()] \
        if (run / "metrics.jsonl").exists() else []
    train = [r for r in rows if "rollout_fps" in r]
    evals = [r for r in rows if "eval" in r]
    out: dict = dict(run=str(run), iterations=train[-1]["it"] if train else 0, steps=train[-1]["step"] if train else 0)
    if train:
        recent = train[-20:]
        mean = lambda key: sum(r[key] for r in recent) / len(recent)
        ended = sum(r["train_ended"] for r in recent)
        out.update(steps_per_second=round(mean("rollout_fps")), std=round(train[-1]["std"], 4), kl=round(mean("final_kl"), 4),
                   kl_stopped=round(mean("actor_kl_stopped"), 2), explained_variance=round(mean("explained_variance"), 3),
                   train_success=round(sum((r["train_success_rate"] or 0) * r["train_ended"] for r in recent) / max(ended, 1), 3),
                   anchor_distance_anchored=round(mean("anchor_distance_anchored"), 4) if "anchor_distance_anchored" in recent[-1] else None,
                   anchor_distance_free=round(mean("anchor_distance_free"), 4) if "anchor_distance_free" in recent[-1] else None)
    out["evals"] = [dict(it=r["it"], free=f"{g['free']['successes']}/{g['free']['episodes']}",
                         held=f"{g['held']['successes']}/{g['held']['episodes']}", contacts=r["eval"]["forbidden_contacts"],
                         guards=r["eval"]["guards"], timeouts=r["eval"]["timeouts"],
                         timeout_angles=(r["eval"]["failure_angle_bins"] or {}).get("timeouts"),
                         median_s=r["eval"]["median_success_seconds"])
                    for r in evals for g in [r["eval"]["by_group"]]]
    log = Path(f"{run}.log")
    levels, cohorts, modes = [], [], []
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith('{"curriculum_level"'):
                levels.append(json.loads(line))
            elif line.startswith('{"curriculum_cohort"'):
                cohorts.append(json.loads(line))
            elif line.startswith('{"mode_stats"'):
                modes.append(json.loads(line))
    out["level"] = levels[-1] if levels else None
    out["cohorts"] = cohorts[-6:]
    out["mode_stats"] = modes[-3:]
    return out


def format_status(s: dict) -> str:
    lines = [f"{s['run']}: iteration {s['iterations']}, {s['steps'] / 1e6:.1f}M steps"
             + (f", {s['steps_per_second']} steps/s, std {s['std']}, KL {s['kl']} (stopped {s['kl_stopped']:.0%}), critic "
                f"explained variance {s['explained_variance']}, train success {s['train_success']}, distance to the teacher "
                f"anchored {s['anchor_distance_anchored']} / free {s['anchor_distance_free']}" if "steps_per_second" in s else "")]
    if s["level"]:
        lo, hi = s["level"]["held_torque_ratio_range"]
        lines.append(f"  curriculum level {s['level']['curriculum_level']}: brakes {lo:.3f}-{hi:.3f}")
    for c in s["cohorts"]:
        lines.append(f"  cohort at level {c['curriculum_cohort']}: held {c['held_success']:.2f}, free {c['free_success']:.2f}")
    for m in s["mode_stats"]:
        lines.append(f"  outcomes block {m['mode_stats']} (level {m['level']}): free {m['free']}, held {m['held']}")
    for e in s["evals"][-4:]:
        lines.append(f"  eval at iteration {e['it']}: free {e['free']}, held {e['held']}, contacts {e['contacts']}, guards "
                     f"{e['guards']}, timeouts {e['timeouts']} {e['timeout_angles']}, median {e['median_s']} s")
    return "\n".join(lines)
