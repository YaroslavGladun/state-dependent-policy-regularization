"""Evaluation of a distilled teacher: alone on the privileged state (no cameras), paired against the DiT expert on the
same cohorts, and against the vendored loaders that will consume the checkpoint."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.dagger import (CLOSED, CLOSED_OMEGA, COLLECTION_OVERRIDES, CONTROL_FREQ, STALL_AFTER, Cohort,
                                              action_error, collect_cohort, merge, outcome_table, phase_error, wilson)
from lerobot_benchmark.distill.env import ADAPTER, make_camera_env, make_state_env
from lerobot_benchmark.distill.expert import DitStepExpert
from lerobot_benchmark.paths import ensure_sd_v2_on_path
from lerobot_benchmark.sim.camera_rig import CameraRig

ensure_sd_v2_on_path()
from toilet_seat_rl.legacy.train_ppo import Agent  # noqa: E402


def load_agent(path: Path | str, device="cuda") -> tuple[Agent, dict]:
    state = torch.load(Path(path), map_location=device, weights_only=False)
    agent = Agent(int(state["observation_dim"]), int(state["action_dim"]), hidden=int(state["args"].get("hidden", 256)),
                  norm_obs=bool(state["args"].get("norm_obs", True))).to(device)
    agent.load_state_dict(state["agent"])
    return agent.eval(), state


# ------------------------------------------------------------------------------------------------- state-only rollout
@torch.no_grad()
def evaluate_state(agent, *, num_envs: int, seed: int, physics_seed: int, horizon: int = 900,
                   overrides: dict | None = None) -> dict:
    """The actor alone in the vendored StallSeatTCP-v0 (first episode per row, as tcp_ppo.evaluate), scored with the
    vendored success and with `closed`: the seat lies closed and still at the end of the episode."""
    env = make_state_env(num_envs, physics_seed, **(overrides or {}))
    begin = time.monotonic()
    try:
        u = env.unwrapped
        n = u.num_envs
        obs, info = env.reset(seed=int(seed))
        device = obs.device
        done = torch.zeros(n, dtype=torch.bool, device=device)
        closed_final, env_success, forbidden, guard = done.clone(), done.clone(), done.clone(), done.clone()
        steps = torch.full((n,), horizon, dtype=torch.long, device=device)
        first_closed = torch.full((n,), -1, dtype=torch.long, device=device)
        held = u._held.clone()
        for t in range(horizon):
            obs, _, term, trunc, info = env.step(agent.act(obs))
            alive = ~done
            closed = (info["seat_theta"] <= CLOSED) & (info["seat_omega"].abs() < CLOSED_OMEGA)
            first_closed[alive & closed & (first_closed < 0)] = t + 1
            forbidden |= alive & info["forbidden_contact"].bool()
            guard |= alive & info["guard_violation"].bool()
            end = alive & (term | trunc | (t == horizon - 1))
            steps[end] = t + 1
            closed_final[end] = closed[end]
            env_success[end] = info["success"][end].bool() & ~info["fail"][end].bool()
            done |= end
            if bool(done.all()):
                break
        episodes = [dict(held=bool(held[i]), closed=bool(closed_final[i]), ever_closed=bool(first_closed[i] >= 0),
                         first_closed_step=int(first_closed[i]), env_success=bool(env_success[i]),
                         forbidden_vendored=bool(forbidden[i]), forbidden_bench=False, guard=bool(guard[i]), eot_step=-1,
                         steps=int(steps[i])) for i in range(n)]
    finally:
        env.close()
    table = outcome_table(episodes)
    table.update(seed=int(seed), physics_seed=int(physics_seed), horizon=int(horizon), overrides=dict(overrides or {}),
                 wall_seconds=round(time.monotonic() - begin, 1))
    return table


@torch.no_grad()
def evaluate_vendored(agent, *, num_envs: int, seed: int, physics_seed: int, horizon: int = 900,
                      overrides: dict | None = None) -> dict:
    """`tcp_ppo.evaluate` itself: what tcp_ppo.py will report for this checkpoint at its iteration 0 (apart from its
    own seeds). Without `overrides` the env kwargs are the teacher's unmodified ones (contact ends the episode)."""
    from toilet_seat_rl.tcp_ppo import evaluate

    env = make_state_env(num_envs, physics_seed, **(overrides or {}))
    try:
        return evaluate(agent, env, SimpleNamespace(eval_seed=int(seed), horizon_steps=int(horizon), control_freq=CONTROL_FREQ))
    finally:
        env.close()


# ------------------------------------------------------------------------------------------------- expert vs teacher
def cohort_path(store: Path, index: int, name: str) -> Path:
    return Path(store) / f"cohort_{index:02d}_{Path(name).stem}.npz"


def save_cohort(path: Path, cohort: Cohort) -> None:
    """A finished cohort on disk. The episode table is renamed into place last: it marks the cohort complete."""
    np.savez(path, **cohort.arrays)
    table = path.with_suffix(".json")
    scratch = table.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(dict(episodes=cohort.episodes, wall_seconds=cohort.wall_seconds)))
    scratch.replace(table)


def load_cohort(path: Path) -> Cohort | None:
    table = path.with_suffix(".json")
    if not (path.exists() and table.exists()):
        return None
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    stored = json.loads(table.read_text())
    return Cohort(arrays=arrays, episodes=stored["episodes"], wall_seconds=float(stored["wall_seconds"]))


def paired_drivers(agents: dict[str, Agent], noise_seed: int, control_noise_seeds: tuple[int, ...] = ()) -> dict:
    """Who drives the paired cohorts, by name: (actor or None for the DiT, DDIM noise seed of the labels)."""
    drivers: dict[str, tuple[Agent | None, int]] = {"expert": (None, int(noise_seed))}
    drivers.update({f"dit_noise_seed_{int(s)}": (None, int(s)) for s in control_noise_seeds if int(s) != int(noise_seed)})
    drivers.update({name: (agent, int(noise_seed)) for name, agent in agents.items()})
    return drivers


def paired_complete(store: Path, cohorts: int, names) -> bool:
    return all(cohort_path(store, index, name).with_suffix(".json").exists() for index in range(cohorts) for name in names)


def path_distance(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance of each of `points` (P, 3) to the polyline through `path` (S, 3): how far a tip is from another tip's
    path whatever the tempo along it."""
    points, path = np.asarray(points, dtype=np.float64), np.asarray(path, dtype=np.float64)
    if len(path) == 1:
        return np.linalg.norm(points - path[0], axis=-1)
    start, along = path[:-1], path[1:] - path[:-1]
    length = (along * along).sum(-1)
    out = np.empty(len(points))
    for index, point in enumerate(points):
        fraction = np.clip(((point - start) * along).sum(-1) / np.maximum(length, 1e-12), 0.0, 1.0)
        out[index] = np.linalg.norm(start + fraction[:, None] * along - point, axis=-1).min()
    return out


def paired(policy, agents: dict[str, Agent], *, cohorts: int, num_envs: int, seed: int, physics_seed: int, horizon: int,
           settle_steps: int, slot: int, noise_seed: int, control_noise_seeds: tuple[int, ...] = (),
           store: Path | None = None, stop_after: int | None = None, log=print) -> dict | None:
    """The DiT expert and each teacher on the SAME cohorts (same stalls, physics, base poses, hinge modes), with
    cameras, so every teacher step also has a DiT label. `control_noise_seeds` adds the DiT itself with other DDIM
    noise seeds: how far two runs of the expert are apart is the yardstick for how far a teacher is from it.

    With `store` every finished cohort is kept there and reused by the next call; with `stop_after` the call returns
    None after that many cohorts while some remain (a process per few cohorts, like the DAgger rounds: every cohort
    builds a new simulator). Returns the outcomes of each driver, the on-policy action error of each teacher (overall
    and by phase) and how the paired episodes differ from the expert's."""
    drivers = paired_drivers(agents, noise_seed, control_noise_seeds)
    runs: dict[str, list[Cohort]] = {name: [] for name in drivers}
    fresh = 0
    for index in range(cohorts):
        stored = {name: None if store is None else load_cohort(cohort_path(store, index, name)) for name in drivers}
        if stop_after is not None and fresh >= stop_after and any(cohort is None for cohort in stored.values()):
            return None
        ran = False
        for name, (agent, label_seed) in drivers.items():
            cohort = stored[name]
            if cohort is None:
                env = make_camera_env(num_envs, physics_seed + index, **COLLECTION_OVERRIDES)
                try:
                    rig = CameraRig(env.unwrapped, noise_seed=seed + index)
                    expert = DitStepExpert(env, rig, policy, slot=slot, noise_seed=label_seed)
                    cohort = collect_cohort(env, rig, expert, agent, beta=1.0 if agent is None else 0.0,
                                            seed=seed + index, horizon=horizon, settle_steps=settle_steps)
                finally:
                    env.close()
                if store is not None:
                    save_cohort(cohort_path(store, index, name), cohort)
                ran = True
                log(f"  cohort {index} {name}: {len(cohort.arrays['obs'])} rows, {cohort.wall_seconds:.0f} s")
            runs[name].append(cohort)
        fresh += ran
    merged = {name: merge(cohort_list) for name, cohort_list in runs.items()}
    expert_arrays, expert_episodes = merged["expert"]
    report = dict(cohorts=cohorts, num_envs=num_envs, seed=seed, physics_seed=physics_seed, horizon=horizon, slot=slot,
                  noise_seed=int(noise_seed), expert=outcome_table(expert_episodes), controls={}, teachers={})
    for name, (agent, label_seed) in drivers.items():
        if name == "expert":
            continue
        arrays, episodes = merged[name]
        entry = dict(outcomes=outcome_table(episodes), pairs=compare_pairs(expert_arrays, expert_episodes, arrays, episodes))
        if agent is None:
            report["controls"][name] = dict(noise_seed=label_seed, **entry)
        else:
            report["teachers"][name] = dict(action_error=action_error(arrays["label"], arrays["pred"]),
                                            phases=phase_error(arrays, episodes), **entry)
    return report


def compare_pairs(expert_arrays, expert_episodes, arrays, episodes) -> dict:
    """Episode-by-episode differences between an expert cohort set and another cohort set with the same seeds.

    Tip distances come twice: at the same step (`tip_distance`, which also counts being ahead or behind on the same
    path) and to the nearest point of the expert's whole path (`path_distance`, the shape of the path alone)."""
    tip = schema.SLICES["tip_pos"]
    same_start, mismatched, distances, early, shape, early_shape, final_theta = [], 0, [], [], [], [], []
    rows = {"free": [0, 0, 0, 0], "held": [0, 0, 0, 0]}        # both closed, expert only, other only, neither
    for a, b in zip(expert_episodes, episodes):
        if a["stall"] != b["stall"] or a["held"] != b["held"]:
            mismatched += 1
            continue
        pa = expert_arrays["obs"][expert_arrays["episode"] == a["episode"]]
        pb = arrays["obs"][arrays["episode"] == b["episode"]]
        same_start.append(float(np.abs(pa[0] - pb[0]).max()))
        shared = min(len(pa), len(pb))
        apart = np.linalg.norm(pa[:shared, tip] - pb[:shared, tip], axis=1)
        distances.append(float(apart.mean()))
        early.append(float(apart[:STALL_AFTER].mean()))
        off_path = path_distance(pb[:, tip], pa[:, tip])
        shape.append(float(off_path.mean()))
        early_shape.append(float(off_path[:STALL_AFTER].mean()))
        final_theta.append(abs(a["theta_final_deg"] - b["theta_final_deg"]))
        rows["held" if a["held"] else "free"][(0 if b["closed"] else 1) if a["closed"] else (2 if b["closed"] else 3)] += 1
    pairs = len(distances)
    agree = sum(row[0] + row[3] for row in rows.values())
    free, free_agree = sum(rows["free"]), rows["free"][0] + rows["free"][3]
    return dict(pairs=pairs, mismatched_starts=mismatched,
                start_state_max_difference=max(same_start) if same_start else None,
                closed_agreement=agree / pairs if pairs else None,
                closed_agreement_ci95=wilson(agree, pairs) if pairs else None,
                closed_agreement_free=free_agree / free if free else None,
                closed_agreement_free_ci95=wilson(free_agree, free) if free else None,
                closed_both_expert_only_other_only_neither=rows,
                mean_tip_distance_m=float(np.mean(distances)) if distances else None,
                median_tip_distance_m=float(np.median(distances)) if distances else None,
                median_tip_distance_first_10s_m=float(np.median(early)) if early else None,
                median_path_distance_m=float(np.median(shape)) if shape else None,
                median_path_distance_first_10s_m=float(np.median(early_shape)) if early_shape else None,
                median_final_theta_difference_deg=float(np.median(final_theta)) if final_theta else None)


# ------------------------------------------------------------------------------------------------------ acceptance
def accept(path: Path | str, reference: Path | str | None = None, hidden_inputs_masked: bool = True) -> dict:
    """Run the checks the vendored consumers apply to a teacher checkpoint (tcp_ppo.py start + anchor, tcp_student.py,
    tcp_evaluate.py) and, when given, compare its structure with a teacher the vendored tcp_dagger.py wrote.
    `hidden_inputs_masked=False` is for actors that are meant to read the whole state (the hybrid and PPO stages)."""
    from toilet_seat_rl.tcp_action_contract import action_contract, canonical_action_contract, effective_adapter_config
    from toilet_seat_rl.tcp_nullspace import TCPNullspaceActionAdapter
    from toilet_seat_rl.tcp_ppo import load_policy_anchor

    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    checks: dict[str, object] = {}
    dim, adapter = action_contract(state)
    checks["action_contract"] = [dim, adapter]
    assert dim == schema.ACTION_DIM and adapter == ADAPTER
    assert state["kind"] == "tcp_state_teacher" and state["observation_dim"] == schema.STATE_DIM
    # the contract of an env built the way tcp_train.py builds it (TCPActionWrapper.from_env with the env's cap)
    cap = state["metadata"]["env_kwargs"].get("tip_speed_cap", 0.15)
    environment = (schema.ACTION_DIM, effective_adapter_config(
        TCPNullspaceActionAdapter(device="cpu", joint_delta=0.05, control_freq=15.0, tip_speed_cap=cap)))
    assert canonical_action_contract(state) == environment, "adapter semantics differ from a tcp_train.py environment"
    checks["canonical_action_contract"] = True
    with tempfile.TemporaryDirectory() as scratch:
        anchor, provenance = load_policy_anchor(path, schema.STATE_DIM, environment, device="cpu",
                                                snapshot_path=Path(scratch) / "anchor_input.pt")
    checks["policy_anchor"] = dict(sha256=provenance["sha256"], sigma=provenance["reference_standard_deviation"])
    # tcp_ppo.train: Agent(obs_dim, act_dim, args.hidden, ...) and a strict load
    agent = Agent(schema.STATE_DIM, schema.ACTION_DIM, hidden=int(state["args"]["hidden"]), norm_obs=True)
    agent.load_state_dict(state["agent"], strict=True)
    checks["strict_load"] = True
    assert all(bool(torch.isfinite(v).all()) for v in agent.state_dict().values())
    hidden = schema.hidden_indices()
    checks["hidden_inputs_zero"] = bool((agent.actor_mean[0].weight[:, hidden] == 0).all())
    probe = torch.randn(64, schema.STATE_DIM)
    moved = probe.clone()
    moved[:, hidden] += torch.randn(64, len(hidden))
    checks["output_independent_of_hidden_inputs"] = bool(torch.equal(agent.act(probe), agent.act(moved)))
    if hidden_inputs_masked:
        assert checks["hidden_inputs_zero"], "the actor reads a state dimension the DiT cannot see"
        assert checks["output_independent_of_hidden_inputs"]
    from toilet_seat_rl.tcp_evaluate import prepare_checkpoint
    from toilet_seat_rl.tcp_student import load_teacher

    load_teacher(str(path), torch.device("cpu"))
    checks["tcp_student.load_teacher"] = True
    prepared = prepare_checkpoint(state)
    checks["tcp_evaluate.prepare_checkpoint"] = dict(
        collision_observations=prepared["metadata"]["env_kwargs"].get("collision_observations"),
        start_states=prepared["metadata"]["env_kwargs"].get("start_states"))
    if reference is not None and Path(reference).exists():
        other = torch.load(Path(reference), map_location="cpu", weights_only=False)
        checks["reference"] = dict(
            path=str(reference),
            same_top_level_keys=sorted(state) == sorted(other),
            same_agent_keys_and_shapes={k: tuple(v.shape) for k, v in state["agent"].items()}
            == {k: tuple(v.shape) for k, v in other["agent"].items()},
            same_args_keys=sorted(state["args"]) == sorted(other["args"]),
            missing_metadata_keys=sorted(set(other["metadata"]) - set(state["metadata"])),
            env_kwargs_differences={k: [state["metadata"]["env_kwargs"].get(k), other["metadata"]["env_kwargs"].get(k)]
                                    for k in sorted(set(state["metadata"]["env_kwargs"]) | set(other["metadata"]["env_kwargs"]))
                                    if state["metadata"]["env_kwargs"].get(k) != other["metadata"]["env_kwargs"].get(k)})
        assert checks["reference"]["same_agent_keys_and_shapes"] and not checks["reference"]["missing_metadata_keys"]
    return checks


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str))
