"""A state teacher that also closes held seats (docs/notes/ppo.md).

The DiT-distilled teacher is continued, where the seat does not yield, by the vendored tooth-hook scripted expert
(`tcp_hook_expert`, kind `adaptive_hook`): a tooth of the blade's crossbar goes behind the seat's top face, a held
seat is pulled closed through the hook and a free one is let fall. `HybridExpert` labels every state of a cohort:

- the frozen teacher's action while the seat is above `switch_deg` and yields (the DiT's approach and first pull);
- the hook expert's label once the seat is below `switch_deg`, or once the tool has pressed a seat that did not turn
  for `stall_steps` steps in a row (a stuck seat; latched for the episode).

DAgger then distils the pair into one actor, with the vendored loop's structure (`tcp_dagger.py`: one cohort per
round, the expert or the learner fixed per row, labels for every live row, MSE on the actor mean) and without cameras.
The learner starts from the teacher and trains all actor weights: a stuck seat shows only in forces and velocities,
which the teacher's actor did not read. The scripted expert is privileged, a training labeller only.
"""
from __future__ import annotations

import hashlib
import json
import math
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.env import (ADAPTER, START_STATES, TCP_ENV_ID, make_state_env, teacher_env_kwargs,
                                           vendored_config)
from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl.checkpoints import atomic_save  # noqa: E402
from toilet_seat_rl.legacy.train_ppo import Agent  # noqa: E402
from toilet_seat_rl.tcp_ppo import _selection_key, evaluate  # noqa: E402

CONTROL_FREQ = 15


@dataclass
class HybridConfig:
    out: str
    teacher: str                                # the DiT-distilled tcp_state_teacher: drives above the switch, and the start
    script: str = "tcp_hook_dagger_fx"          # vendored config whose `script` block sets the hook expert
    switch_deg: float = 86.0                    # below this seat angle the hook expert labels
    stall_force: float | None = 2.0             # N on the blade or the tool body ... (None: the angle rule alone)
    stall_omega: float = 0.01                   # ... while the seat turns slower than this, rad/s ...
    stall_steps: int = 15                       # ... for this many control steps in a row: the seat is stuck
    num_envs: int = 204
    rounds: int = 16
    betas: tuple[float, ...] = (1.0, 0.8, 0.5, 0.2, 0.0)   # tcp_dagger.yaml
    horizon: int = 900
    updates: int = 1000
    batch_size: int = 1024
    learning_rate: float = 3e-4
    seed: int = 0
    physics_seed: int = 191_001
    eval_envs: int = 204
    eval_seed: int = 121_001                    # the cohort of the DiT DAgger's state-only evaluation
    eval_physics_seed: int = 131_001
    tool_body_seat_force_limit: float = 20.0    # the DiT pushes with the tool body on the seat; the hook configs allow it too


class HybridExpert:
    """Labels for one cohort of an env; call `start()` after every `env.reset`."""

    def __init__(self, env, teacher: Agent, script: dict, *, switch_deg: float = 86.0, stall_force: float | None = 2.0,
                 stall_omega: float = 0.01, stall_steps: int = 15):
        self.env, self.u, self.teacher, self.script = env, env.unwrapped, teacher.eval(), dict(script)
        self.switch = math.radians(float(switch_deg))
        self.stall_force = None if stall_force is None else float(stall_force)
        self.stall_omega, self.stall_steps = float(stall_omega), int(stall_steps)
        self.hook = None

    def start(self) -> None:
        from toilet_seat_rl.tcp_expert_factory import make_expert

        n, device = self.u.num_envs, self.u.device
        self.hook = make_expert(self.env, "adaptive_hook", **self.script)       # as tcp_dagger.collect: one per cohort
        self.latched = torch.zeros(n, dtype=torch.bool, device=device)
        self.count = torch.zeros(n, dtype=torch.long, device=device)
        self.took_over_stuck = torch.zeros(n, dtype=torch.bool, device=device)

    @torch.no_grad()
    def label(self, obs: torch.Tensor, info: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(TCP7 label, True where the hook expert gave it, the joint positions the label was computed for)."""
        u = self.u
        q = u.agent.robot.qpos.clone()
        hook = self.env.adapter.encode_joint_action(q, self.hook(info).clamp(-1, 1))   # every row, every step: its phases
        below = u.seat_art.qpos[:, 0] < self.switch
        if self.stall_force is not None:
            pressing = torch.maximum(info["blade_seat_force"], info["body_seat_force"]) > self.stall_force
            stuck = pressing & (u.seat_art.qvel[:, 0].abs() < self.stall_omega) & ~below
            self.count = torch.where(stuck, self.count + 1, torch.zeros_like(self.count))
            found = ~self.latched & (self.count >= self.stall_steps)
            self.took_over_stuck |= found
            self.latched |= found
        self.latched |= below
        return torch.where(self.latched[:, None], hook, self.teacher.act(obs)), self.latched.clone(), q

    def executed(self, q: torch.Tensor, action: torch.Tensor) -> None:
        """The hook expert's slew limiter has to see the command that was actually executed."""
        self.hook.a_prev = self.env.adapter.delta_action(q, action).clone()


def outcome_counts(success, contact, guard, held) -> dict:
    """Outcome counts by hinge mode, precedence as the vendored reports: contact > guard > success > timeout."""
    table = {}
    for name, mask in (("free", ~held), ("held", held)):
        c, g = contact & mask, guard & ~contact & mask
        s = success & ~contact & ~guard & mask
        table[name] = dict(episodes=int(mask.sum()), success=int(s.sum()), contact=int(c.sum()), guard=int(g.sum()),
                           timeout=int((mask & ~s & ~c & ~g).sum()))
    return table


@torch.no_grad()
def collect(env, hybrid: HybridExpert, learner: Agent | None, *, beta: float, seed: int, horizon: int,
            generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """One cohort (first episode per row). Rows are driven by the hybrid expert with probability `beta` (for the whole
    episode), otherwise by the learner; every live row-step is labelled. Returns observations, labels and a report."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("expert mixture probability must lie in [0, 1]")
    u = env.unwrapped
    n, device = u.num_envs, u.device
    obs, info = env.reset(seed=int(seed))
    hybrid.start()
    expert_row = torch.ones(n, dtype=torch.bool, device=device) if learner is None else \
        (torch.rand(n, generator=generator) < float(beta)).to(device)
    held = u._held.clone()
    done = torch.zeros(n, dtype=torch.bool, device=device)
    success, contact, guard = done.clone(), done.clone(), done.clone()
    steps = torch.full((n,), horizon, dtype=torch.long, device=device)
    rows_obs, rows_label = [], []
    error = dict(teacher=[0.0, 0], hook=[0.0, 0])
    hook_steps = 0
    begin = time.monotonic()
    for t in range(horizon):
        label, by_hook, q = hybrid.label(obs, info)
        predicted = label if learner is None else learner.act(obs)
        alive = ~done
        rows_obs.append(obs[alive])
        rows_label.append(label[alive])
        hook_steps += int((by_hook & alive).sum())
        for name, mask in (("teacher", alive & ~by_hook & ~expert_row), ("hook", alive & by_hook & ~expert_row)):
            error[name][0] += float((predicted[mask] - label[mask]).square().sum())
            error[name][1] += int(mask.sum())
        action = torch.where(expert_row[:, None], label, predicted)
        action = torch.where(alive[:, None], action, torch.zeros_like(action))
        hybrid.executed(q, action)
        obs, _, term, trunc, info = env.step(action)
        end = alive & (term | trunc | (t == horizon - 1))
        success[end] = info["success"][end].bool() & ~info["fail"][end].bool()
        contact[end] = info["forbidden_contact"][end].bool() & info["fail"][end].bool()
        guard[end] = info["guard_violation"][end].bool()
        steps[end] = t + 1
        done |= end
        if bool(done.all()):
            break
    observations, labels = torch.cat(rows_obs), torch.cat(rows_label)
    mse = {name: (total / (count * schema.ACTION_DIM) if count else None) for name, (total, count) in error.items()}
    report = dict(beta=float(beta), rows=len(observations), expert_rows=int(expert_row.sum()),
                  hook_share=hook_steps / max(len(observations), 1), stuck_takeovers=int(hybrid.took_over_stuck.sum()),
                  expert=outcome_counts(success[expert_row], contact[expert_row], guard[expert_row], held[expert_row]),
                  learner=outcome_counts(success[~expert_row], contact[~expert_row], guard[~expert_row], held[~expert_row]),
                  learner_mse=mse, wall_seconds=round(time.monotonic() - begin, 1),
                  median_success_seconds=float((steps[success].float() / CONTROL_FREQ).median()) if success.any() else None)
    return observations, labels, report


def task_env_kwargs(cfg: HybridConfig, physics_seed: int) -> dict:
    return teacher_env_kwargs(physics_seed, tool_body_seat_force_limit=float(cfg.tool_body_seat_force_limit))


def run(cfg: HybridConfig, log=print) -> Path:
    """The distillation; SIGTERM / SIGINT stop it after the current round. Returns the last checkpoint's path."""
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.jsonl").exists():
        raise ValueError(f"{out} already holds a run; choose a new directory")
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    script = vendored_config(cfg.script)["script"]
    limit = dict(tool_body_seat_force_limit=float(cfg.tool_body_seat_force_limit))
    env = make_state_env(cfg.num_envs, cfg.physics_seed, **limit)
    val = make_state_env(cfg.eval_envs, cfg.eval_physics_seed, **limit)
    device = env.unwrapped.device
    raw = Path(cfg.teacher).read_bytes()
    source = torch.load(cfg.teacher, map_location=device, weights_only=False)
    if source.get("kind") != "tcp_state_teacher" or source["observation_dim"] != schema.STATE_DIM \
            or source["action_dim"] != schema.ACTION_DIM or dict(source["metadata"]["adapter"]) != ADAPTER:
        raise ValueError(f"{cfg.teacher} is not a TCP7 state teacher of the 96-D state")
    hidden = int(source["args"].get("hidden", 256))

    def actor() -> Agent:
        agent = Agent(schema.STATE_DIM, schema.ACTION_DIM, hidden, -2.0).to(device)
        agent.load_state_dict(source["agent"])
        return agent

    teacher, agent = actor().eval().requires_grad_(False), actor()
    opt = torch.optim.Adam(agent.actor_mean.parameters(), lr=float(cfg.learning_rate))
    hybrid = HybridExpert(env, teacher, script, switch_deg=cfg.switch_deg, stall_force=cfg.stall_force,
                          stall_omega=cfg.stall_omega, stall_steps=cfg.stall_steps)
    metadata = dict(
        env_id=TCP_ENV_ID, env_kwargs=task_env_kwargs(cfg, cfg.physics_seed), adapter=dict(ADAPTER),
        evaluation=dict(seed=cfg.eval_seed, physics_seed=cfg.eval_physics_seed),
        training_expert=f"hybrid: {Path(cfg.teacher).name} above the switch, adaptive_hook below or on a stuck seat",
        script=script, phase="state-policy DAgger from a hybrid labeller; development, simulation only",
        start_distribution=f"full raised starts, {'/'.join(START_STATES)} only",
        training="privileged expert labels; actor-only evaluation without fallback",
        hybrid=dict(teacher=str(Path(cfg.teacher).resolve()), teacher_sha256=hashlib.sha256(raw).hexdigest(),
                    script_config=cfg.script, switch_deg=cfg.switch_deg, stall_force=cfg.stall_force,
                    stall_omega=cfg.stall_omega, stall_steps=cfg.stall_steps, actor_inputs="all 96 state dimensions"))
    args = dict(norm_obs=True, hidden=hidden, num_envs=cfg.num_envs, eval_envs=cfg.eval_envs, horizon_steps=cfg.horizon,
                rounds=cfg.rounds, betas=list(cfg.betas), capacity=cfg.num_envs * cfg.horizon * cfg.rounds, save_replay=False,
                learning_rate=cfg.learning_rate, updates=cfg.updates, batch_size=cfg.batch_size)
    eval_args = SimpleNamespace(eval_seed=int(cfg.eval_seed), horizon_steps=int(cfg.horizon), control_freq=CONTROL_FREQ)
    observations: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    state = dict(completed=0, rows=0, latest=None, stop=None)

    def save(name: str) -> Path:
        atomic_save(dict(kind="tcp_state_teacher", agent=agent.state_dict(), args=args, metadata=metadata,
                         observation_dim=schema.STATE_DIM, action_dim=schema.ACTION_DIM, it=state["completed"],
                         step=state["rows"], eval=state["latest"], dataset_size=state["rows"], stop_signal=state["stop"],
                         optimizer=opt.state_dict()), out / name)
        return out / name

    previous = {sig: signal.signal(sig, lambda s, f: state.update(stop=int(s))) for sig in (signal.SIGTERM, signal.SIGINT)}
    mixture = torch.Generator().manual_seed(cfg.seed)
    sampler = torch.Generator(device=device).manual_seed(cfg.seed)
    best = None
    try:
        with (out / "metrics.jsonl").open("w", buffering=1) as metrics:
            def emit(row: dict) -> None:
                line = json.dumps(row, allow_nan=False)
                metrics.write(line + "\n")
                log(line)

            state["latest"] = evaluate(agent, val, eval_args)             # the teacher itself on the evaluation cohort
            best = _selection_key(state["latest"])
            save("best.pt")
            emit(dict(round=0, eval=state["latest"]))
            for r in range(cfg.rounds):
                beta = float(cfg.betas[min(r, len(cfg.betas) - 1)])
                obs, label, collection = collect(env, hybrid, agent, beta=beta, seed=cfg.seed + 1009 * r,
                                                 horizon=cfg.horizon, generator=mixture)
                observations.append(obs)
                labels.append(label)
                state["rows"] += len(obs)
                data_obs, data_label = torch.cat(observations), torch.cat(labels)
                begin = time.monotonic()
                losses = []
                for _ in range(cfg.updates):
                    index = torch.randint(len(data_obs), (cfg.batch_size,), device=device, generator=sampler)
                    loss = (agent.act(data_obs[index]) - data_label[index]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.actor_mean.parameters(), 1.0)
                    opt.step()
                    losses.append(float(loss.detach()))
                state["completed"] = r + 1
                state["latest"] = evaluate(agent, val, eval_args)
                key = _selection_key(state["latest"])
                if key > best:
                    best = key
                    save("best.pt")
                save("last.pt")
                save(f"round_{r + 1:02d}.pt")
                emit(dict(round=r + 1, collection=collection, buffer_rows=len(data_obs),
                          loss_first=float(np.mean(losses[:50])), loss_last=float(np.mean(losses[-50:])),
                          update_and_eval_seconds=round(time.monotonic() - begin, 1), eval=state["latest"]))
                if state["stop"] is not None:
                    break
            final = save("interrupted.pt" if state["stop"] is not None else "final.pt")
            (out / "status.json").write_text(json.dumps(dict(
                rounds=state["completed"], status="interrupted" if state["stop"] is not None else "complete",
                stop_signal=state["stop"]), indent=2))
            return final
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        env.close()
        val.close()


def format_round(row: dict) -> str:
    e = row["eval"]
    g = e["by_group"]
    text = (f"round {row['round']}: eval free {g['free']['successes']}/{g['free']['episodes']}, held "
            f"{g['held']['successes']}/{g['held']['episodes']}, contacts {e['forbidden_contacts']}, guards {e['guards']}, "
            f"timeouts {e['timeouts']}, median {e['median_success_seconds']} s")
    c = row.get("collection")
    if c:
        def counts(t: dict) -> str:
            return " ".join(f"{name} {v['success']}/{v['episodes']}" for name, v in t.items())
        text += (f"; beta {c['beta']:.1f}, {c['rows']} rows ({c['hook_share']:.0%} hook labels, {c['stuck_takeovers']} stuck "
                 f"takeovers), expert rows: {counts(c['expert'])}, learner rows: {counts(c['learner'])}; loss "
                 f"{row['loss_first']:.4f} -> {row['loss_last']:.4f}")
    return text
