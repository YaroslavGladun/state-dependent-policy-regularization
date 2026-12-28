"""DAgger with the DiT as the expert, modelled on the vendored `tcp_dagger.py`.

Same cohort structure (first episode per row, expert / learner fixed per row for the whole episode, labels for every
live row, no autoreset), same learner (`legacy.train_ppo.Agent`, MSE on the actor mean, Adam, normalisation fitted once
on the expert-only round) and the same checkpoint format (`tcp_state_teacher`), so `tcp_ppo.py` can start from the result
and anchor to it. Differences: the expert is the DiT (expert.py), the env carries cameras (env.py), the actor's first
layer ignores the state dimensions the DiT cannot see (schema.py), and the data is kept on disk with the DiT's chunk.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.env import (ADAPTER, CAMERA_ENV_ID, START_STATES, TCP_ENV_ID, make_camera_env,
                                           teacher_config, teacher_env_kwargs)
from lerobot_benchmark.distill.expert import DitStepExpert
from lerobot_benchmark.paths import DIT_BUNDLES, EOT_STEMS, ensure_sd_v2_on_path
from lerobot_benchmark.sim.camera_rig import CameraRig

ensure_sd_v2_on_path()
from toilet_seat_rl.checkpoints import atomic_save  # noqa: E402
from toilet_seat_rl.legacy.train_ppo import Agent  # noqa: E402
from toilet_seat_rl.tcp_bc import fit_normalization  # noqa: E402

CLOSED = math.radians(2.0)                  # the seat-down goal of the benchmark and of the vendored success rule
CLOSED_OMEGA = 0.1
CONTACT_EPS = 0.5                           # N
CONTROL_FREQ = 15.0
# Collection keeps going after a contact the vendored rule forbids, so the teacher also learns what the DiT does next;
# the rule's flag is recorded per step and per episode.
COLLECTION_OVERRIDES = dict(terminate_on_contact=False)
ROW_KEYS = ("obs", "label", "pred", "chunk", "camera", "eot", "expert", "row", "t", "saturated", "theta", "forbidden")
STALL_AFTER = 150                           # steps (10 s): a seat that yields is moving by then (median close ~12 s)
PHASES = ("first_10s_free", "first_10s_held", "free_closing", "free_stuck", "held_10_30s", "held_30_60s",
          "after_end_of_task")
PHASE_GROUPS = {"normal": ("first_10s_free", "first_10s_held", "free_closing"),
                "stalled": ("free_stuck", "held_10_30s", "held_30_60s")}


@dataclass
class DaggerConfig:
    out: str
    task: str = "seat_down"
    slot: int = 0                           # chunk slot used as the next-step camera target
    noise_seed: int = 0                     # the one DDIM noise seed of every label
    num_envs: int = 8                       # camera rows per cohort
    rounds: int = 10
    rows_first: int = 60_000                # labelled row-steps of the expert-only round
    rows: int = 40_000                      # ... of every later round
    betas: tuple[float, ...] = (1.0, 0.8, 0.5, 0.2, 0.0)   # tcp_dagger.yaml
    horizon: int = 900                      # steps (60 s), the tcp_full horizon
    settle_steps: int = 30                  # steps (2 s) a row keeps running after the end-of-task classifier fired
    hidden: int = 256
    init_logstd: float = -2.0
    learning_rate: float = 3e-4
    updates: int = 1000
    batch_size: int = 1024
    seed: int = 0
    physics_seed: int = 41_001              # cohort c of round r is built with physics_seed + 1000 r + c
    eval_envs: int = 204
    eval_seed: int = 121_001                # the vendored evaluation cohort
    eval_physics_seed: int = 131_001


# ------------------------------------------------------------------------------------------------------- collection
@dataclass
class Cohort:
    arrays: dict[str, np.ndarray]           # one entry per labelled row-step, keys ROW_KEYS
    episodes: list[dict]                    # one per env row
    wall_seconds: float
    spread: list[dict] = field(default_factory=list)


@torch.no_grad()
def collect_cohort(env, rig: CameraRig, expert: DitStepExpert, agent, *, beta: float, seed: int, horizon: int,
                   settle_steps: int, generator: torch.Generator | None = None, recorder=None,
                   spread_every: int = 0, spread_seeds: tuple[int, ...] = ()) -> Cohort:
    """One cohort: every row's first episode. `agent=None` runs the expert alone.

    A row whose end-of-task classifier fired gets the zero action as its label from then on (the robot stops there)
    and ends `settle_steps` later; an expert row therefore stands still for that time, a learner row does whatever it
    predicts against zero labels."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("expert mixture probability must lie in [0, 1]")
    u = env.unwrapped
    n, device = u.num_envs, u.device
    obs, info = env.reset(seed=int(seed))
    rig.reset(int(seed))
    if agent is None:
        expert_row = torch.ones(n, dtype=torch.bool, device=device)
    else:
        expert_row = (torch.rand(n, generator=generator) < float(beta)).to(device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    latched, forbidden_vendored, forbidden_bench, guard = done.clone(), done.clone(), done.clone(), done.clone()
    closed_final, env_success = done.clone(), done.clone()
    settle = torch.zeros(n, dtype=torch.long, device=device)
    steps = torch.full((n,), horizon, dtype=torch.long, device=device)
    first_closed = torch.full((n,), -1, dtype=torch.long, device=device)
    eot_step = first_closed.clone()
    theta_final = torch.zeros(n, device=device)
    max_blade, max_torque, max_body = theta_final.clone(), theta_final.clone(), theta_final.clone()
    body_index = None                                               # tool_body in the env's contact links (built lazily)
    held = u._held.clone()
    step_forbidden = done.clone()                                    # vendored rule, state the label was computed in
    columns: dict[str, list] = {key: [] for key in ROW_KEYS}
    spread: list[dict] = []
    begin = time.monotonic()
    for t in range(horizon):
        alive = ~done
        rows = alive.nonzero().flatten()
        labels = expert(rows, spread_seeds if spread_every and t % spread_every == 0 else None)
        if labels.spread is not None:
            spread.append(labels.spread)
        fired = torch.as_tensor(labels.eot_probability >= expert.eot_threshold, device=device)
        newly = rows[fired & ~latched[rows]]
        eot_step[newly] = t
        latched[newly] = True
        label = torch.zeros(n, schema.ACTION_DIM, device=device, dtype=obs.dtype)
        label[rows] = labels.action.to(obs.dtype)
        label[latched] = 0.0
        predicted = agent.act(obs) if agent is not None else torch.full_like(label, float("nan"))
        columns["obs"].append(obs[rows])
        columns["label"].append(label[rows])
        columns["pred"].append(predicted[rows])
        columns["chunk"].append(labels.chunk)
        columns["camera"].append(labels.camera)
        columns["eot"].append(labels.eot_probability.astype(np.float32))
        columns["expert"].append(expert_row[rows])
        columns["row"].append(rows)
        columns["t"].append(torch.full_like(rows, t))
        columns["saturated"].append(labels.saturated)
        columns["theta"].append(info["seat_theta"][rows])
        columns["forbidden"].append(step_forbidden[rows])
        if recorder is not None:
            recorder.add(t, labels, label, info, latched)
        executed = label if agent is None else torch.where(expert_row[:, None], label, predicted)
        executed = torch.where(alive[:, None], executed, torch.zeros_like(executed))
        obs, _, term, trunc, info = env.step(executed)
        theta, omega = info["seat_theta"], info["seat_omega"]
        closed = (theta <= CLOSED) & (omega.abs() < CLOSED_OMEGA)
        first_closed[alive & closed & (first_closed < 0)] = t + 1
        step_forbidden = info["forbidden_contact"].bool()
        forbidden_vendored |= alive & step_forbidden
        forbidden_bench |= alive & (info["contact_force_forbidden"] > CONTACT_EPS)
        guard |= alive & info["guard_violation"].bool()
        max_blade = torch.where(alive, torch.maximum(max_blade, info["blade_seat_force"]), max_blade)
        max_torque = torch.where(alive, torch.maximum(max_torque, info["max_joint_torque_ratio"]), max_torque)
        # tool body on the seat: what the vendored rule (blade on seat only) forbids and the robot's own filter allows;
        # sampled at the last physics substep of the control step
        if body_index is None:
            body_index = list(u._cls_links).index("tool_body")
        body_force = u._cls_pairs().reshape(n, len(u._cls_links), 2, 3)[:, body_index, 1].norm(dim=-1)
        max_body = torch.where(alive, torch.maximum(max_body, body_force), max_body)
        settle[alive & latched] += 1
        end = alive & (term | trunc | (settle >= settle_steps) | (t == horizon - 1))
        steps[end] = t + 1
        closed_final[end] = closed[end]
        env_success[end] = info["success"][end].bool() & ~info["fail"][end].bool()
        theta_final[end] = theta[end]
        done |= end
        if bool(done.all()):
            break
    if recorder is not None:
        recorder.close()

    def stack(values):
        if torch.is_tensor(values[0]):
            return torch.cat(values).cpu().numpy()
        return np.concatenate(values)
    arrays = {key: stack(values) for key, values in columns.items()}
    arrays["obs"], arrays["label"], arrays["pred"] = (arrays[k].astype(np.float32) for k in ("obs", "label", "pred"))
    arrays["theta"] = arrays["theta"].astype(np.float32)
    arrays["row"], arrays["t"] = arrays["row"].astype(np.int32), arrays["t"].astype(np.int16)
    meta = u.toilet_meta
    episodes = [dict(
        row=i, seed=int(seed), physics_seed=int(u.physics_seed), stall=u.env_toilets[i], held=bool(held[i]),
        held_ratio=float(u._held_ratio[i]), expert=bool(expert_row[i]), steps=int(steps[i]), closed=bool(closed_final[i]),
        ever_closed=bool(first_closed[i] >= 0), first_closed_step=int(first_closed[i]), env_success=bool(env_success[i]),
        forbidden_vendored=bool(forbidden_vendored[i]), forbidden_bench=bool(forbidden_bench[i]), guard=bool(guard[i]),
        eot_step=int(eot_step[i]), theta_final_deg=float(torch.rad2deg(theta_final[i])),
        max_blade_force=float(max_blade[i]), max_torque_ratio=float(max_torque[i]),
        max_tool_body_seat_force=float(max_body[i]),
        seat_mass=float(meta[i]["seat"]["mass_kg"]), hinge_friction=float(meta[i]["dynamics"]["joint_friction"]),
        hinge_damping=float(meta[i]["dynamics"]["damping"])) for i in range(n)]
    return Cohort(arrays=arrays, episodes=episodes, wall_seconds=time.monotonic() - begin, spread=spread)


def merge(cohorts: list[Cohort]) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Row-step arrays and the episode table of several cohorts; `episode` indexes the table."""
    arrays: dict[str, list] = {key: [] for key in ROW_KEYS + ("episode",)}
    episodes: list[dict] = []
    for index, cohort in enumerate(cohorts):
        offset = len(episodes)
        for key in ROW_KEYS:
            arrays[key].append(cohort.arrays[key])
        arrays["episode"].append((cohort.arrays["row"] + offset).astype(np.int32))
        episodes.extend(dict(episode=offset + e["row"], cohort=index, **e) for e in cohort.episodes)
    return {key: np.concatenate(values) for key, values in arrays.items()}, episodes


# ---------------------------------------------------------------------------------------------------------- metrics
def wilson(successes: int, total: int) -> list[float]:
    from lerobot_benchmark.bench.metrics import wilson as interval

    low, high = interval(successes, total)
    return [round(low, 4), round(high, 4)]


def outcome_table(episodes: list[dict]) -> dict:
    """Outcomes by hinge type. `closed` = the seat lies closed and still when the episode ends."""
    table = {}
    for name, keep in (("all", lambda e: True), ("free", lambda e: not e["held"]), ("held", lambda e: e["held"])):
        rows = [e for e in episodes if keep(e)]
        count = len(rows)
        closed = sum(e["closed"] for e in rows)
        seconds = [e["first_closed_step"] / CONTROL_FREQ for e in rows if e["closed"] and e["first_closed_step"] >= 0]
        table[name] = dict(
            episodes=count, closed=closed, closed_rate=closed / count if count else None,
            closed_ci95=wilson(closed, count) if count else None,
            ever_closed=sum(e["ever_closed"] for e in rows), env_success=sum(e["env_success"] for e in rows),
            env_success_no_forbidden=sum(e["env_success"] and not e["forbidden_vendored"] for e in rows),
            forbidden_vendored=sum(e["forbidden_vendored"] for e in rows),
            forbidden_bench=sum(e["forbidden_bench"] for e in rows), guards=sum(e["guard"] for e in rows),
            eot_fired=sum(e["eot_step"] >= 0 for e in rows),
            median_seconds_to_closed=float(np.median(seconds)) if seconds else None,
            mean_steps=float(np.mean([e["steps"] for e in rows])) if rows else None)
    return table


def action_error(label: np.ndarray, pred: np.ndarray, translation_step: float = 0.01, rotation_step: float = 0.08) -> dict:
    """How far the learner's action is from the DiT label, in the units the arm is commanded in (per control step)."""
    if len(label) == 0:
        return dict(rows=0)
    pred = np.clip(pred, -1.0, 1.0)
    millimetres = np.linalg.norm(pred[:, :3] - label[:, :3], axis=1) * translation_step * 1e3
    degrees = np.degrees(np.linalg.norm(pred[:, 3:6] - label[:, 3:6], axis=1) * rotation_step)
    label_mm = np.linalg.norm(label[:, :3], axis=1) * translation_step * 1e3
    label_deg = np.degrees(np.linalg.norm(label[:, 3:6], axis=1) * rotation_step)
    moving = np.linalg.norm(label[:, :3], axis=1) > 0.1
    cosine = None
    if moving.any():
        a, b = pred[moving, :3], label[moving, :3]
        cosine = float(np.mean(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))
    return dict(rows=int(len(label)), action_mse=float(np.mean((pred - label) ** 2)),
                label_mean_square=float(np.mean(label ** 2)),
                translation_mm=float(millimetres.mean()), translation_mm_p90=float(np.percentile(millimetres, 90)),
                rotation_deg=float(degrees.mean()), rotation_deg_p90=float(np.percentile(degrees, 90)),
                label_translation_mm=float(label_mm.mean()), label_rotation_deg=float(label_deg.mean()),
                relative_translation=float(millimetres.mean() / max(label_mm.mean(), 1e-9)),
                direction_cosine=cosine, nullspace_abs=float(np.abs(pred[:, 6]).mean()))


def phase_index(arrays: dict[str, np.ndarray], episodes: list[dict]) -> np.ndarray:
    """Index into PHASES for every row-step (`arrays["episode"]` indexes `episodes`; the arrays of a single cohort
    have no such column and their `row` is the episode).

    The first 10 s of an episode are the approach and the first push, whatever the hinge. After that a free seat is
    either being closed (the episode ends closed) or the arm is stuck, and a held seat does not yield. Steps after the
    end-of-task classifier fired carry the zero label and are counted apart."""
    held = np.array([bool(e["held"]) for e in episodes])
    closed = np.array([bool(e["closed"]) for e in episodes])
    episode, t = arrays.get("episode", arrays["row"]), arrays["t"].astype(np.int64)
    early = t < STALL_AFTER
    phase = np.where(held[episode],
                     np.where(early, PHASES.index("first_10s_held"),
                              np.where(t < 3 * STALL_AFTER, PHASES.index("held_10_30s"), PHASES.index("held_30_60s"))),
                     np.where(early, PHASES.index("first_10s_free"),
                              np.where(closed[episode], PHASES.index("free_closing"), PHASES.index("free_stuck"))))
    return np.where(arrays["label"].any(axis=1), phase, PHASES.index("after_end_of_task"))


def phase_error(arrays: dict[str, np.ndarray], episodes: list[dict]) -> dict:
    """`action_error` of the teacher-driven row-steps by phase and for the groups `normal` (the DiT's usual trajectory)
    and `stalled`. The overall error says little: most row-steps are stalled ones, where the DiT is outside its
    demonstrations and the state does not predict what it asks for."""
    learner = ~arrays["expert"]
    total = int(learner.sum())
    if total == 0:
        return {}
    phase = phase_index(arrays, episodes)

    def cell(mask: np.ndarray) -> dict:
        mask = learner & mask
        return dict(share=float(mask.sum() / total), **action_error(arrays["label"][mask], arrays["pred"][mask]))

    table = {name: cell(phase == index) for index, name in enumerate(PHASES)}
    for group, names in PHASE_GROUPS.items():
        table[group] = cell(np.isin(phase, [PHASES.index(name) for name in names]))
    return table


def summarise(arrays: dict[str, np.ndarray], episodes: list[dict], wall_seconds: float) -> dict:
    learner = ~arrays["expert"]
    return dict(
        learner_phases=phase_error(arrays, episodes),
        rows=int(len(arrays["obs"])), episodes=len(episodes), wall_seconds=round(wall_seconds, 1),
        rows_per_second=round(len(arrays["obs"]) / max(wall_seconds, 1e-9), 2),
        saturated_fraction=float(arrays["saturated"].mean()),
        label_translation_mm=float(np.linalg.norm(arrays["label"][:, :3], axis=1).mean() * 10.0),
        expert=outcome_table([e for e in episodes if e["expert"]]),
        learner=outcome_table([e for e in episodes if not e["expert"]]),
        learner_error=action_error(arrays["label"][learner], arrays["pred"][learner]))


# ---------------------------------------------------------------------------------------------------------- learner
class Teacher:
    """The vendored Agent with the hidden state dimensions cut off from the actor (first-layer columns held at zero)."""

    def __init__(self, device, hidden: int = 256, init_logstd: float = -2.0, learning_rate: float = 3e-4):
        self.device = torch.device(device)
        self.agent = Agent(schema.STATE_DIM, schema.ACTION_DIM, int(hidden), float(init_logstd)).to(self.device)
        self.hidden_inputs = torch.tensor(schema.hidden_indices(), device=self.device)
        first = self.agent.actor_mean[0].weight
        with torch.no_grad():
            first[:, self.hidden_inputs] = 0.0
        # Adam leaves a parameter whose gradient is always zero exactly where it is (no weight decay)
        first.register_hook(lambda gradient: gradient.index_fill(1, self.hidden_inputs, 0.0))
        self.opt = torch.optim.Adam(self.agent.actor_mean.parameters(), lr=float(learning_rate))

    def masked(self) -> bool:
        return bool((self.agent.actor_mean[0].weight[:, self.hidden_inputs] == 0).all())

    def fit(self, observations: torch.Tensor, labels: torch.Tensor, updates: int, batch_size: int,
            generator: torch.Generator | None = None) -> list[float]:
        losses = []
        for _ in range(int(updates)):
            index = torch.randint(len(observations), (int(batch_size),), device=observations.device, generator=generator)
            loss = (self.agent.act(observations[index]) - labels[index]).square().mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.actor_mean.parameters(), 1.0)
            self.opt.step()
            losses.append(float(loss.detach()))
        if not self.masked():
            raise RuntimeError("a hidden state dimension reached the actor")
        return losses


def checkpoint(teacher: Teacher, cfg: DaggerConfig, *, completed: int, collected_rows: int, dataset_size: int,
               evaluation: dict | None) -> dict:
    """A `tcp_state_teacher` dict with the keys tcp_dagger.py writes. `metadata.env_kwargs` is the environment the
    teacher is meant for (tcp_full with the DiT's start pose); what collection did differently is under `distillation`."""
    args = dict(norm_obs=True, num_envs=cfg.num_envs, eval_envs=cfg.eval_envs, hidden=cfg.hidden,
                horizon_steps=cfg.horizon, rounds=cfg.rounds, betas=list(cfg.betas),
                capacity=cfg.rows_first + cfg.rows * max(cfg.rounds - 1, 0), save_replay=True,
                learning_rate=cfg.learning_rate, updates=cfg.updates, batch_size=cfg.batch_size)
    metadata = dict(
        env_id=TCP_ENV_ID, env_kwargs=teacher_env_kwargs(cfg.physics_seed), adapter=dict(ADAPTER),
        evaluation=teacher_config()["evaluation"], training_expert=f"dit:{DIT_BUNDLES[cfg.task]}", script={},
        phase="state-policy DAgger from the DiT; not depth-student qualification",
        start_distribution=f"full raised starts, {'/'.join(START_STATES)} only",
        training="per-step DiT labels; actor-only evaluation without fallback",
        distillation=dict(
            label=dict(slot=cfg.slot, noise_seed=cfg.noise_seed, rtc_prefix=None, common_scale=True,
                       nullspace_label=0.0, eot_zero_action=True, settle_steps=cfg.settle_steps),
            eot_classifier=EOT_STEMS[cfg.task], camera_env_id=CAMERA_ENV_ID,
            collection_overrides=dict(COLLECTION_OVERRIDES), hidden_inputs=schema.hidden_indices(),
            rows_first=cfg.rows_first, rows=cfg.rows, seed=cfg.seed))
    return dict(kind="tcp_state_teacher", agent=teacher.agent.state_dict(), args=args, metadata=metadata,
                observation_dim=schema.STATE_DIM, action_dim=schema.ACTION_DIM, it=int(completed),
                step=int(collected_rows), eval=evaluation, dataset_size=int(dataset_size), stop_signal=None,
                optimizer=teacher.opt.state_dict())


# ------------------------------------------------------------------------------------------------------------- data
def save_round(out: Path, index: int, arrays: dict[str, np.ndarray], episodes: list[dict]) -> None:
    np.savez(out / f"round_{index:02d}.npz", **arrays)
    (out / f"round_{index:02d}.episodes.json").write_text(json.dumps(episodes))


def load_round(out: Path, index: int) -> tuple[dict[str, np.ndarray], list[dict]]:
    with np.load(out / f"round_{index:02d}.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return arrays, json.loads((out / f"round_{index:02d}.episodes.json").read_text())


# ------------------------------------------------------------------------------------------------------------- loop
def collect_rows(cfg: DaggerConfig, policy, agent, *, beta: float, round_index: int, target_rows: int,
                 generator: torch.Generator, log=print) -> tuple[dict[str, np.ndarray], list[dict], float]:
    """Cohorts of a round until `target_rows` row-steps are labelled; a fresh env per cohort (new stalls, new physics)."""
    cohorts: list[Cohort] = []
    rows = 0
    begin = time.monotonic()
    while rows < target_rows:
        index = len(cohorts)
        physics_seed = cfg.physics_seed + 1000 * round_index + index
        seed = cfg.seed + 1009 * round_index + index
        env = make_camera_env(cfg.num_envs, physics_seed, **COLLECTION_OVERRIDES)
        try:
            if round_index == 0 and index == 0:
                schema.check(env)
            rig = CameraRig(env.unwrapped, noise_seed=seed)
            expert = DitStepExpert(env, rig, policy, slot=cfg.slot, noise_seed=cfg.noise_seed)
            cohort = collect_cohort(env, rig, expert, agent, beta=beta, seed=seed, horizon=cfg.horizon,
                                    settle_steps=cfg.settle_steps, generator=generator)
        finally:
            env.close()
        cohorts.append(cohort)
        rows += len(cohort.arrays["obs"])
        log(f"  round {round_index} cohort {index}: {len(cohort.arrays['obs'])} rows in {cohort.wall_seconds:.0f} s "
            f"({rows}/{target_rows})")
    arrays, episodes = merge(cohorts)
    return arrays, episodes, time.monotonic() - begin


def run(cfg: DaggerConfig, policy=None, log=print, stop_after: int | None = None) -> bool:
    """The distillation; resumes from the rounds already in `cfg.out`. With `stop_after` it returns after that many
    rounds of this call (every round then runs in a fresh process: each cohort builds a new simulator, and a long run
    in one process would keep whatever those leave behind). Returns True when all `cfg.rounds` rounds are done."""
    from lerobot_benchmark.distill.evaluate import evaluate_state

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")
    stored = out / "config.json"
    if stored.exists():
        previous = json.loads(stored.read_text())
        fixed = ("task", "slot", "noise_seed", "hidden", "horizon", "settle_steps", "seed", "physics_seed")
        changed = {k: (previous[k], getattr(cfg, k)) for k in fixed if previous.get(k) != getattr(cfg, k)}
        if changed:
            raise ValueError(f"{out} holds a run with different settings: {changed}")
    stored.write_text(json.dumps(asdict(cfg), indent=2))
    if policy is None:
        from lerobot_benchmark.policy.seat_policy import SeatPolicy

        policy = SeatPolicy(cfg.task, backend="eager", device="cuda", use_eot=True, seed=cfg.seed)
    teacher = Teacher(device, cfg.hidden, cfg.init_logstd, cfg.learning_rate)
    observations: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    start, collected, scores = 0, 0, {}
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        teacher.agent.load_state_dict(state["agent"])
        teacher.opt.load_state_dict(state["optimizer"])
        if not teacher.masked():
            raise ValueError(f"{last} was not written by this pipeline: its actor reads hidden state dimensions")
        start = int(state["it"])
        for index in range(start):
            arrays, _ = load_round(out, index)
            observations.append(torch.as_tensor(arrays["obs"], device=device))
            labels.append(torch.as_tensor(arrays["label"], device=device))
            collected += len(arrays["obs"])
        scores = {int(k): v for k, v in json.loads((out / "scores.json").read_text()).items()} if (out / "scores.json").exists() else {}
        log(f"resuming after round {start} with {collected} rows")
    sampler = torch.Generator(device=device)
    with (out / "metrics.jsonl").open("a", buffering=1) as metrics:
        for r in range(start, cfg.rounds):
            beta = float(cfg.betas[min(r, len(cfg.betas) - 1)])
            if r == 0 and beta != 1.0:
                raise ValueError("a fresh actor must first collect an expert-only round")
            mixture = torch.Generator().manual_seed(cfg.seed + 7919 * r)
            arrays, episodes, wall = collect_rows(cfg, policy, None if beta >= 1.0 else teacher.agent, beta=beta,
                                                  round_index=r, target_rows=cfg.rows_first if r == 0 else cfg.rows,
                                                  generator=mixture, log=log)
            save_round(out, r, arrays, episodes)
            collection = summarise(arrays, episodes, wall)
            # the learner rows of this round were driven by the checkpoint of the previous one: its on-policy error,
            # on the DiT's usual trajectory (the stalled row-steps are most of the rows and mostly unpredictable)
            normal = collection["learner_phases"].get("normal", {})
            if r > 0 and normal.get("rows"):
                scores[r] = normal["action_mse"]
                (out / "scores.json").write_text(json.dumps(scores))
                best = min(scores, key=scores.get)
                shutil.copyfile(out / f"round_{best:02d}.pt", out / "best.pt")
            observations.append(torch.as_tensor(arrays["obs"], device=device))
            labels.append(torch.as_tensor(arrays["label"], device=device))
            collected += len(arrays["obs"])
            data_obs, data_label = torch.cat(observations), torch.cat(labels)
            if r == 0:
                fit_normalization(teacher.agent, data_obs)
            sampler.manual_seed(cfg.seed + 104729 * r)
            begin = time.monotonic()
            losses = teacher.fit(data_obs, data_label, cfg.updates, cfg.batch_size, sampler)
            evaluation = evaluate_state(teacher.agent, num_envs=cfg.eval_envs, seed=cfg.eval_seed,
                                        physics_seed=cfg.eval_physics_seed, horizon=cfg.horizon,
                                        overrides=COLLECTION_OVERRIDES)
            completed = r + 1
            state = checkpoint(teacher, cfg, completed=completed, collected_rows=collected, dataset_size=len(data_obs),
                               evaluation=evaluation)
            atomic_save(state, out / f"round_{completed:02d}.pt")
            atomic_save(state, last)
            if not (out / "best.pt").exists() or not scores:
                shutil.copyfile(last, out / "best.pt")
            row = dict(round=completed, beta=beta, collection=collection, buffer_rows=len(data_obs),
                       loss_first=float(np.mean(losses[:50])), loss_last=float(np.mean(losses[-50:])),
                       update_and_eval_seconds=round(time.monotonic() - begin, 1), eval=evaluation,
                       on_policy_mse_of_previous=scores.get(r))
            metrics.write(json.dumps(row) + "\n")
            log(format_round(row))
            if stop_after is not None and completed - start >= stop_after and completed < cfg.rounds:
                return False
    return True


def format_round(row: dict) -> str:
    e, c = row["eval"], row["collection"]
    learner = c["learner_error"]
    error = (f"on-policy error {learner['translation_mm']:.2f} mm, {learner['rotation_deg']:.2f} deg "
             f"({learner['relative_translation']:.0%} of the label)") if learner.get("rows") else "no learner rows"
    for group in PHASE_GROUPS:
        cell = c.get("learner_phases", {}).get(group, {})
        if cell.get("rows"):
            cosine = cell["direction_cosine"]
            error += f", {group} {cell['translation_mm']:.2f} mm" + ("" if cosine is None else f" (cosine {cosine:.2f})")
    return (f"round {row['round']} beta {row['beta']:.1f}: {c['rows']} rows, {c['rows_per_second']} rows/s, "
            f"loss {row['loss_first']:.4f} -> {row['loss_last']:.4f}, {error}; state eval closed "
            f"free {e['free']['closed']}/{e['free']['episodes']}, held {e['held']['closed']}/{e['held']['episodes']}")
