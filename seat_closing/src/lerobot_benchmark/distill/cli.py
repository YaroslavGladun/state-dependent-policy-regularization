"""seat-distill: distil the DiT into a privileged-state TCP7 teacher (docs/notes/distill.md).

  seat-distill pilot   expert-only cohorts: does the per-step DiT still do the task, and which chunk slot to target
  seat-distill run     DAgger rounds (resumable); exit code 3 means "stopped early, rounds remain"
  seat-distill eval    the DiT expert and teacher checkpoints on the same cohorts (resumable, exit code 3 as above)
  seat-distill phases  the on-policy error of every round's checkpoint by phase of the episode
  seat-distill accept  the vendored loaders' checks on a checkpoint (+ tcp_ppo.evaluate on the vendored env)
  seat-distill hybrid  DAgger from the distilled teacher continued by the vendored hook expert on seats that do not yield
  seat-distill task-eval  tcp_ppo.evaluate of a checkpoint on the task env with the tool-body allowance, a held-out cohort
  seat-distill videos  the DiT and a checkpoint side by side on the same episodes
  seat-distill hook-reserve  how much of the blade is behind the seat when a policy pulls; a seat off its place
  seat-distill ppo     PPO fine-tuning of a distilled teacher with the vendored tcp_ppo.train (docs/notes/ppo.md)
  seat-distill student  depth-only recurrent student of a state policy, the vendored tcp_student DAgger (sd_tcp_rl format)
  seat-distill student-eval  a student alone on another cohort of its training env
  seat-distill student-motion  a student against its teacher on the same episodes: outcomes, command changes, forces
  seat-distill student-aux   the aux head of the robot's seat-down ending, trained alone on the frozen student
  seat-distill student-audit  the seat-down rule applied to the aux head while the student acts as on the robot
  seat-distill student-real  a student open loop on step dumps of the robot's sd_tcp_rl control
  seat-distill student-export  checkpoint.pt + golden.npz for the robot's sd_tcp_rl control
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lerobot_benchmark.paths import OUTPUTS, SD_V2

REFERENCE_TEACHER = SD_V2 / "outputs" / "tcp_dagger7_full_unified_v1" / "best.pt"
MORE_ROUNDS = 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="seat-distill", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--num-envs", type=int, default=8, help="camera rows per cohort (about 1 GB of GPU memory each)")
        p.add_argument("--horizon", type=int, default=900, help="control steps per episode (900 = the tcp_full 60 s)")
        p.add_argument("--settle-steps", type=int, default=30, help="steps a row runs on after the end-of-task classifier fired")
        p.add_argument("--noise-seed", type=int, default=0, help="the one DDIM noise seed of every DiT label")
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("pilot", help="expert-only cohorts for each chunk slot")
    p.add_argument("--out", type=Path, default=OUTPUTS / "distill" / "pilot")
    p.add_argument("--slots", type=int, nargs="+", default=[0, 2])
    p.add_argument("--cohorts", type=int, default=3)
    p.add_argument("--physics-seed", type=int, default=31_001)
    p.add_argument("--video-rows", type=int, default=2, help="rows of the first cohort to film")
    common(p)

    p = sub.add_parser("run", help="DAgger rounds")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--slot", type=int, required=True, help="chunk slot used as the next-step camera target (from the pilot)")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--rows-first", type=int, default=60_000)
    p.add_argument("--rows", type=int, default=40_000)
    p.add_argument("--updates", type=int, default=1000)
    p.add_argument("--physics-seed", type=int, default=41_001)
    p.add_argument("--eval-envs", type=int, default=204)
    p.add_argument("--stop-after", type=int, default=None, help="rounds to run in this process (then exit code 3 if more remain)")
    common(p)

    p = sub.add_parser("eval", help="expert vs teacher on the same cohorts (resumable; exit code 3 = cohorts remain)")
    p.add_argument("--run", type=Path, required=True, help="directory of a `seat-distill run`")
    p.add_argument("--checkpoints", nargs="+", default=["last.pt", "best.pt"])
    p.add_argument("--cohorts", type=int, default=13)
    p.add_argument("--physics-seed", type=int, default=51_001)
    p.add_argument("--eval-seed", type=int, default=7_001)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--control-noise-seeds", type=int, nargs="*", default=[],
                   help="also run the DiT itself with these DDIM noise seeds: the yardstick for the teacher's distance")
    p.add_argument("--stop-after", type=int, default=None, help="cohorts to run in this process")

    p = sub.add_parser("phases", help="on-policy error of every round's checkpoint by phase, from the stored rounds")
    p.add_argument("--run", type=Path, required=True, help="directory of a `seat-distill run`")

    p = sub.add_parser("hybrid", help="DAgger from the teacher continued by the hook expert (held seats)")
    p.add_argument("--out", type=Path, required=True, help="a new run directory")
    p.add_argument("--teacher", type=Path, required=True, help="the DiT-distilled tcp_state_teacher")
    p.add_argument("--no-stall-rule", action="store_true", help="the hook expert takes over below the switch angle only")
    for name, kind in (("script", str), ("switch-deg", float), ("stall-force", float), ("stall-omega", float),
                       ("stall-steps", int), ("num-envs", int), ("rounds", int), ("updates", int), ("learning-rate", float),
                       ("seed", int), ("physics-seed", int), ("eval-envs", int)):
        p.add_argument(f"--{name}", type=kind, default=None, help="default: HybridConfig")

    p = sub.add_parser("ppo", help="PPO fine-tuning of a distilled teacher on held seats")
    p.add_argument("--out", type=Path, required=True, help="a new run directory")
    p.add_argument("--teacher", type=Path, required=True, help="the distilled tcp_state_teacher: anchor and start")
    p.add_argument("--start", type=Path, default=None, help="start from these weights instead (an earlier PPO stage)")
    p.add_argument("--env", type=json.loads, default={}, help="JSON object of training-only StallSeatTCP-v0 options")
    p.add_argument("--uniform-anchor", action="store_true", help="the vendored anchor: the same weight in every state")
    for name, kind in (("seed", int), ("physics-seed", int), ("num-envs", int), ("num-eval-envs", int), ("num-steps", int),
                       ("total-timesteps", int), ("learning-rate", float), ("critic-learning-rate", float),
                       ("target-kl", float), ("ent-coef", float), ("eval-freq", int), ("critic-warmup-iters", int),
                       ("reset-logstd", float), ("anchor-coef", float), ("anchor-full-deg", float),
                       ("anchor-free-deg", float), ("anchor-floor", float), ("anchor-stuck-force", float),
                       ("anchor-stuck-omega", float), ("tool-body-seat-force-limit", float),
                       ("held-failure-credit", float), ("anchor-hook-full-m", float), ("anchor-hook-free-m", float),
                       ("hidden-seat-offset-m", float), ("hidden-offset-ramp-episodes", int),
                       ("hidden-offset-share", float), ("hook-reserve-bonus", float), ("hook-reserve-target-m", float)):
        p.add_argument(f"--{name}", type=kind, default=None, help="default: PpoConfig")

    p = sub.add_parser("hook-reserve", help="how much of the blade is behind the seat when a state policy pulls, and what "
                                            "a seat that stands off its place does to it (distill/margin.py)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--offset-cm", type=float, nargs="+", default=[0.0, 2.0], help="hidden seat offsets to try, +- cm")
    p.add_argument("--num-envs", type=int, default=204)
    p.add_argument("--seed", type=int, default=121_001)
    p.add_argument("--physics-seed", type=int, default=131_001)
    p.add_argument("--tool-body-seat-force-limit", type=float, default=20.0)

    p = sub.add_parser("task-eval", help="tcp_ppo.evaluate of a checkpoint on the task env (20 N tool-body allowance)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=510, help="510 = 10 rows of each of the 51 stalls")
    p.add_argument("--seed", type=int, default=211_001, help="not the DAgger / PPO development cohort (121001 / 131001)")
    p.add_argument("--physics-seed", type=int, default=221_001)
    p.add_argument("--tool-body-seat-force-limit", type=float, default=20.0)

    p = sub.add_parser("videos", help="the DiT and a checkpoint side by side on the rows of one paired cohort")
    p.add_argument("--run", type=Path, required=True, help="the DiT distillation run whose paired cohorts are used")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--name", required=True, help="short name of the policy in the file names")
    p.add_argument("--title", default=None, help="heading burnt into the policy's half (default: the name)")
    p.add_argument("--out", type=Path, default=None, help="default: <run>/videos")
    p.add_argument("--cohort", type=int, default=0)
    p.add_argument("--rows", type=int, nargs="+", default=list(range(8)))

    p = sub.add_parser("ppo-status", help="where a PPO run stands (reads its metrics and log)")
    p.add_argument("--run", type=Path, required=True)

    p = sub.add_parser("student", help="depth-only recurrent student of a state policy (sd_tcp_rl format)")
    p.add_argument("--out", type=Path, required=True, help="a new run directory")
    p.add_argument("--teacher", type=Path, required=True, help="the frozen tcp_state_teacher that labels")
    p.add_argument("--start", type=Path, default=None, help="warm start from a tcp_recurrent_depth checkpoint")
    p.add_argument("--env", type=json.loads, default={}, help="JSON object of overrides of the teacher's env kwargs")
    for name, kind in (("seed", int), ("physics-seed", int), ("eval-seed", int), ("eval-physics-seed", int), ("num-envs", int),
                       ("num-eval-envs", int), ("steps-per-iter", int), ("iters", int), ("keep-iters", int),
                       ("batch-chunks", int), ("grad-steps", int), ("burn-in", int), ("lr", float), ("lr-min", float),
                       ("eval-freq", int), ("eval-horizon", int), ("beta-initial", float), ("beta-hold-iters", int),
                       ("beta-decay-iters", int), ("depth-noise", str), ("snapshot-freq", int), ("shift-px", int),
                       ("scale-range", float), ("hole-share", float), ("background-range", float),
                       ("wall-range", float), ("upper-wall-range", float), ("upper-wall-from-mm", float),
                       ("hook-deeper-m", float), ("scene-nearer", float), ("hook-extra-steps", int)):
        p.add_argument(f"--{name}", type=kind, default=None, help="default: StudentConfig")

    p = sub.add_parser("student-eval", help="a student alone on another cohort of its training env")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=204)
    p.add_argument("--seed", type=int, default=121_001, help="default: the development cohort")
    p.add_argument("--physics-seed", type=int, default=131_001)
    p.add_argument("--env", type=json.loads, default={}, help="JSON object of env overrides")
    p.add_argument("--depth-noise", default=None, help="depth noise model instead of the trained one: v1, v3, v4, mix_v3_v4")
    p.add_argument("--corrupt", default=None, help="spoil the student's input: shift_x=3, shift_y=-3, holes=0.1, scale=1.03, background=0.7, wall=0.3, upper_wall=0.3, upper_wall=0.3@480 (starting at 0.48 m) or floor=0.1")

    p = sub.add_parser("student-status", help="where a student run stands (reads its metrics)")
    p.add_argument("--run", type=Path, required=True)

    p = sub.add_parser("student-motion", help="a student against its teacher on the same episodes")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=102)
    p.add_argument("--seed", type=int, default=121_001)
    p.add_argument("--physics-seed", type=int, default=131_001)
    p.add_argument("--env", type=json.loads, default={})

    p = sub.add_parser("student-aux", help="train the seat-down aux head on a frozen student")
    p.add_argument("--out", type=Path, required=True, help="a new directory; writes student_aux.pt and report.json")
    p.add_argument("--student", type=Path, required=True)
    for name, kind in (("seed", int), ("physics-seed", int), ("num-envs", int), ("steps", int), ("epochs", int),
                       ("shift-px", int), ("scale-range", float), ("hole-share", float), ("background-range", float),
                       ("wall-range", float), ("upper-wall-range", float), ("upper-wall-from-mm", float), ("scene-nearer", float),
                       ("stuck-fraction", float)):
        p.add_argument(f"--{name}", type=kind, default=None, help="default: AuxConfig")
    p.add_argument("--image-only", action="store_true", help="the head reads the image features alone, not the robot values")

    p = sub.add_parser("student-audit", help="the seat-down rule on the aux head, the student acting as on the robot")
    p.add_argument("--checkpoint", type=Path, required=True, help="a student with an aux head (student_aux.pt)")
    p.add_argument("--episodes", type=int, default=510)
    p.add_argument("--batch-size", type=int, default=102)
    p.add_argument("--seed", type=int, default=680_101)
    p.add_argument("--physics-seed", type=int, default=690_101)
    p.add_argument("--noise", default="v3", help="depth noise profile of the audit: v3 or v4")
    p.add_argument("--closed", type=float, default=0.8)
    p.add_argument("--omega", type=float, default=0.6)
    p.add_argument("--dist", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--name", default="audit", help="suffix of the written json")
    p.add_argument("--corrupt", default=None, help="spoil the student's input during the audit: shift_x=3, holes=0.05, scale=0.97")
    p.add_argument("--env", type=json.loads, default={}, help="JSON object of env overrides, e.g. seats nothing can move: "
                   '{"held_assignment": "bernoulli", "held_probability": 1.0, "held_torque_ratio_range": [6, 10]}')

    p = sub.add_parser("student-real", help="a student open loop on step dumps of the robot's sd_tcp_rl control")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="directories holding step_NNNN.npz")
    p.add_argument("--closed", type=float, default=0.8)
    p.add_argument("--omega", type=float, default=0.6)
    p.add_argument("--dist", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=8)

    p = sub.add_parser("student-export", help="checkpoint.pt + golden.npz for the robot's sd_tcp_rl control")
    p.add_argument("--checkpoint", type=Path, required=True, help="a student with an aux head (student_aux.pt)")
    p.add_argument("--name", required=True, help="outputs/export/<name>")

    p = sub.add_parser("accept", help="vendored acceptance checks of a checkpoint")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=REFERENCE_TEACHER, help="a teacher written by the vendored tcp_dagger.py")
    p.add_argument("--vendored-eval", action="store_true", help="also run tcp_ppo.evaluate on the unmodified env (204 rows)")
    p.add_argument("--full-state", action="store_true",
                   help="the actor is meant to read all 96 state dimensions (hybrid and PPO stages): report, do not require, the mask")
    return parser


def _pilot(args) -> int:
    from lerobot_benchmark.distill.pilot import pilot

    report = pilot(args.out, slots=args.slots, cohorts=args.cohorts, num_envs=args.num_envs, horizon=args.horizon,
                   settle_steps=args.settle_steps, seed=args.seed, physics_seed=args.physics_seed,
                   noise_seed=args.noise_seed, video_rows=args.video_rows)
    for slot, r in report["slots"].items():
        o = r["outcomes"]
        print(f"slot {slot}: free closed {o['free']['closed']}/{o['free']['episodes']} {o['free']['closed_ci95']}, "
              f"held closed {o['held']['closed']}/{o['held']['episodes']}, vendored-forbidden contact "
              f"{o['all']['forbidden_vendored']}/{o['all']['episodes']}, guards {o['all']['guards']}, median "
              f"{o['free']['median_seconds_to_closed']} s to closed, {r['rows_per_second']} rows/s, "
              f"saturated {r['saturated_fraction']:.0%}, seed spread {r['seed_spread']['translation_mm']} mm")
    print("gate:", json.dumps(report["gate"]))
    return 0 if report["gate"]["passed"] else 2


def _run(args) -> int:
    from lerobot_benchmark.distill.dagger import DaggerConfig, run

    cfg = DaggerConfig(out=str(args.out), slot=args.slot, noise_seed=args.noise_seed, num_envs=args.num_envs,
                       rounds=args.rounds, rows_first=args.rows_first, rows=args.rows, horizon=args.horizon,
                       settle_steps=args.settle_steps, updates=args.updates, seed=args.seed,
                       physics_seed=args.physics_seed, eval_envs=args.eval_envs)
    complete = run(cfg, stop_after=args.stop_after)
    print("all rounds complete" if complete else "stopped early: rounds remain")
    return 0 if complete else MORE_ROUNDS


def _eval(args) -> int:
    import hashlib

    import torch

    from lerobot_benchmark.distill.evaluate import load_agent, paired, paired_complete, paired_drivers, write

    cfg = json.loads((args.run / "config.json").read_text())
    torch.set_num_threads(2)
    digests, seen = {}, {}
    for name in args.checkpoints:
        digest = hashlib.sha256((args.run / name).read_bytes()).hexdigest()
        if digest in seen:
            print(f"{name} is the same file as {seen[digest]}; evaluated once")
            continue
        seen[digest] = name
        digests[name] = digest
    # the cohorts already in the store are only reused for the same settings and the same checkpoint files
    store = args.run / "paired"
    store.mkdir(parents=True, exist_ok=True)
    settings = dict(num_envs=args.num_envs, seed=args.eval_seed, physics_seed=args.physics_seed, horizon=cfg["horizon"],
                    settle_steps=cfg["settle_steps"], slot=cfg["slot"], noise_seed=cfg["noise_seed"])
    stored = store / "settings.json"
    known = dict(digests)
    if stored.exists():
        previous = json.loads(stored.read_text())
        changed = {k: (previous.get(k), v) for k, v in settings.items() if previous.get(k) != v}
        changed.update({name: "another file" for name, digest in digests.items()
                        if previous["checkpoints"].get(name, digest) != digest})
        if changed:
            raise SystemExit(f"{store} holds cohorts of another evaluation ({changed}); move it away first")
        known = {**previous["checkpoints"], **digests}
    stored.write_text(json.dumps(dict(settings, checkpoints=known), indent=2))
    controls = tuple(args.control_noise_seeds)
    # with every cohort in the store nothing is simulated: the report is rebuilt on the CPU, without the DiT
    complete = paired_complete(store, args.cohorts, paired_drivers(dict.fromkeys(digests), cfg["noise_seed"], controls))
    agents = {name: load_agent(args.run / name, "cpu" if complete else "cuda")[0] for name in digests}
    policy = None
    if not complete:
        from lerobot_benchmark.policy.seat_policy import SeatPolicy

        policy = SeatPolicy(cfg["task"], backend="eager", device="cuda", use_eot=True, seed=cfg["seed"])
    report = paired(policy, agents, cohorts=args.cohorts, control_noise_seeds=controls, store=store,
                    stop_after=args.stop_after, **settings)
    if report is None:
        print("stopped early: cohorts remain")
        return MORE_ROUNDS
    write(args.run / "paired_eval.json", report)
    print(format_paired(report))
    return 0


def format_paired(report: dict) -> str:
    def outcomes(o: dict) -> str:
        return (f"free closed {o['free']['closed']}/{o['free']['episodes']}, held {o['held']['closed']}/{o['held']['episodes']}, "
                f"median {o['free']['median_seconds_to_closed']} s to closed")

    def pairs(p: dict) -> str:
        if not p["pairs"]:
            return "no pairs with the expert"
        free = "" if p["closed_agreement_free"] is None else f" ({p['closed_agreement_free']:.0%} of the free ones)"
        return (f"same outcome as the expert in {p['closed_agreement']:.0%} of pairs{free}; over the first 10 s the tip is "
                f"{1e3 * p['median_path_distance_first_10s_m']:.0f} mm off the expert's path "
                f"({1e3 * p['median_tip_distance_first_10s_m']:.0f} mm from the expert's tip at the same step)")

    lines = [f"expert: {outcomes(report['expert'])}"]
    for name, r in report["controls"].items():
        lines.append(f"{name} (the DiT again): {outcomes(r['outcomes'])}; {pairs(r['pairs'])}")
    for name, r in report["teachers"].items():
        a = r["action_error"]
        lines.append(f"{name}: {outcomes(r['outcomes'])}; {pairs(r['pairs'])}; on-policy error {a['translation_mm']:.2f} mm "
                     f"per step ({a['relative_translation']:.0%} of the label)")
        lines.append(format_phases(r["phases"], indent="    "))
    return "\n".join(lines)


def format_phases(table: dict, indent: str = "") -> str:
    from lerobot_benchmark.distill.dagger import PHASE_GROUPS, PHASES

    lines = []
    for name in (*PHASE_GROUPS, *PHASES):
        cell = table.get(name, {})
        if not cell.get("rows"):
            continue
        cosine = cell["direction_cosine"]
        lines.append(f"{indent}{name:18s} {cell['share']:5.0%} of the rows, DiT asks {cell['label_translation_mm']:5.2f} mm, "
                     f"error {cell['translation_mm']:5.2f} mm" + ("" if cosine is None else f", cosine {cosine:5.2f}"))
    return "\n".join(lines)


def _phases(args) -> int:
    from lerobot_benchmark.distill.dagger import load_round, phase_error
    from lerobot_benchmark.distill.evaluate import write

    report, index = {}, 1
    while (args.run / f"round_{index:02d}.npz").exists():
        table = phase_error(*load_round(args.run, index))
        if table:
            # the teacher-driven rows of stored round `index` were driven by the checkpoint written after round `index`
            report[f"round_{index:02d}.pt"] = table
            print(f"round_{index:02d}.pt on the states it visited itself:")
            print(format_phases(table, indent="    "))
        index += 1
    write(args.run / "phases.json", report)
    return 0


def _accept(args) -> int:
    from lerobot_benchmark.distill.evaluate import accept, evaluate_vendored, load_agent, write

    checks = accept(args.checkpoint, args.reference, hidden_inputs_masked=not args.full_state)
    if args.vendored_eval:
        from lerobot_benchmark.distill.env import teacher_config

        evaluation = teacher_config()["evaluation"]
        agent, _ = load_agent(args.checkpoint)
        cohort = dict(num_envs=204, seed=evaluation["seed"], physics_seed=evaluation["physics_seed"])
        checks["tcp_ppo.evaluate"] = evaluate_vendored(agent, **cohort)
        # the vendored allowance for the tool body resting on the seat (used by the tcp_hook configs)
        checks["tcp_ppo.evaluate, tool_body_seat_force_limit=20"] = evaluate_vendored(
            agent, overrides=dict(tool_body_seat_force_limit=20.0), **cohort)
    write(args.checkpoint.with_suffix(".accept.json"), checks)
    print(json.dumps(checks, indent=2, default=str))
    return 0


def _hybrid(args) -> int:
    from lerobot_benchmark.distill.hybrid import HybridConfig, format_round, run

    given = {key: value for key, value in vars(args).items()
             if key not in ("command", "out", "teacher", "no_stall_rule") and value is not None}
    if args.no_stall_rule:
        given["stall_force"] = None
    cfg = HybridConfig(out=str(args.out), teacher=str(args.teacher), **given)
    print("checkpoint:", run(cfg, log=lambda line: print(format_round(json.loads(line)), flush=True)))
    return 0


def _ppo(args) -> int:
    from lerobot_benchmark.distill.ppo import PpoConfig, run

    given = {key: value for key, value in vars(args).items()
             if key not in ("command", "out", "teacher", "start", "env", "uniform_anchor") and value is not None}
    cfg = PpoConfig(out=str(args.out), teacher=str(args.teacher), start=None if args.start is None else str(args.start),
                    env=dict(args.env), anchor_by_seat_angle=not args.uniform_anchor, **given)
    print("checkpoint:", run(cfg))
    return 0


def _hook_reserve(args) -> int:
    import torch

    from lerobot_benchmark.distill import margin
    from lerobot_benchmark.distill.env import make_state_env
    from lerobot_benchmark.distill.evaluate import write
    from lerobot_benchmark.distill.student import vendored

    policy, _, _ = vendored.load_teacher(str(args.checkpoint), torch.device("cuda"))
    report = dict(checkpoint=str(args.checkpoint), seed=args.seed, physics_seed=args.physics_seed, num_envs=args.num_envs, offsets={})
    for cm in args.offset_cm:
        env = make_state_env(args.num_envs, args.physics_seed, tool_body_seat_force_limit=float(args.tool_body_seat_force_limit))
        try:
            offsets = margin.HiddenSeatOffset(env, cm / 100, cm / 100, seed=args.seed) if cm else None
            result = margin.summary(margin.measure(env, policy, seed=args.seed, steps=900, offsets=offsets))
        finally:
            env.close()
        report["offsets"][f"{cm:g}"] = result
        for name in ("free", "held"):
            g = result[name]
            print(f"{args.checkpoint} seat off by up to {cm:g} cm, {name}: closed {g['closed']}/{g['rows']}, seat moved "
                  f"{g['seat_moved']}; ear past the top face at its deepest {g['deepest_behind_cm']} cm, inside the edge at "
                  f"the pull {g['inside_cm']} cm (10 %, median, 90 %)")
    write(args.checkpoint.with_suffix(f".hook_reserve_{args.seed}.json"), report)
    return 0


def _task_eval(args) -> int:
    from lerobot_benchmark.distill.dagger import wilson
    from lerobot_benchmark.distill.evaluate import evaluate_vendored, load_agent, write

    agent, _ = load_agent(args.checkpoint)
    result = evaluate_vendored(agent, num_envs=args.num_envs, seed=args.seed, physics_seed=args.physics_seed,
                               overrides=dict(tool_body_seat_force_limit=float(args.tool_body_seat_force_limit)))
    result.update(seed=args.seed, physics_seed=args.physics_seed, tool_body_seat_force_limit=args.tool_body_seat_force_limit)
    for name in ("free", "held"):
        g = result["by_group"][name]
        g["ci95"] = wilson(g["successes"], g["episodes"]) if g["episodes"] else None
    write(args.checkpoint.with_suffix(f".task_eval_{args.seed}.json"), result)
    free, held = result["by_group"]["free"], result["by_group"]["held"]
    print(f"{args.checkpoint}: free {free['successes']}/{free['episodes']} {free['ci95']}, held {held['successes']}/{held['episodes']} "
          f"{held['ci95']}; forbidden contacts {result['forbidden_contacts']}, guards {result['guards']}, timeouts "
          f"{result['timeouts']} {result['failure_angle_bins']['timeouts']}; median {result['median_success_seconds']} s, p95 "
          f"{result['p95_success_seconds']} s")
    return 0


def _videos(args) -> int:
    from lerobot_benchmark.distill.videos import paired_videos

    records = paired_videos(args.run, args.checkpoint, args.out or args.run / "videos", cohort=args.cohort, rows=args.rows,
                            name=args.name, title=args.title or args.name)
    for r in records:
        d, p = r["dit"], r["policy"]
        print(f"row {r['row']} ({'held' if d['held'] else 'free'}, {d['stall']}): DiT closed {d['closed']} ({d['steps'] / 15:.0f} s, "
              f"seat {d['theta_final_deg']} deg), {args.name} closed {p['closed']} ({p['steps'] / 15:.0f} s, seat "
              f"{p['theta_final_deg']} deg) -> {r['video']}")
    return 0


def _ppo_status(args) -> int:
    from lerobot_benchmark.distill.ppo import format_status, status

    print(format_status(status(args.run)))
    return 0


def _student(args) -> int:
    from lerobot_benchmark.distill.student import StudentConfig, run

    given = {key: value for key, value in vars(args).items()
             if key not in ("command", "out", "teacher", "start", "env") and value is not None}
    cfg = StudentConfig(out=str(args.out), teacher=str(args.teacher), start=None if args.start is None else str(args.start),
                        env=dict(args.env), **given)
    print("checkpoint:", run(cfg))
    return 0


def _corruption(text: str | None):
    """`kind=value` or `upper_wall=value@from_mm` -> the arguments of `student.corrupt_depth` after the env."""
    if not text:
        return None
    kind, value = text.split("=")
    if "@" in value:
        value, start = value.split("@")
        return (kind, float(value), float(start))
    return (kind, float(value))


def _student_eval(args) -> int:
    from lerobot_benchmark.distill.dagger import wilson
    from lerobot_benchmark.distill.evaluate import write
    from lerobot_benchmark.distill.student import evaluate

    corruption = _corruption(args.corrupt)
    result = evaluate(args.checkpoint, num_envs=args.num_envs, seed=args.seed, physics_seed=args.physics_seed,
                      overrides=dict(args.env), depth_noise=args.depth_noise, corruption=corruption)
    for name in ("free", "held"):
        g = result["by_group"][name]
        g["ci95"] = wilson(g["successes"], g["episodes"]) if g["episodes"] else None
    variant = "".join(f"_{part}" for part in (args.depth_noise, args.corrupt) if part)
    write(args.checkpoint.with_suffix(f".student_eval_{args.seed}{variant}.json"), result)
    free, held = result["by_group"]["free"], result["by_group"]["held"]
    print(f"{args.checkpoint} (iteration {result['iteration']}, depth noise {result['depth_noise']}, corruption {result['corruption']}): free {free['successes']}/{free['episodes']} {free['ci95']}, held "
          f"{held['successes']}/{held['episodes']} {held['ci95']}; forbidden contacts {result['forbidden_contacts']}, guards "
          f"{result['guards']}, timeouts {result['timeouts']}; median {result['median_success_seconds']} s")
    return 0


def _student_status(args) -> int:
    from lerobot_benchmark.distill.student import format_status, status

    print(format_status(status(args.run)))
    return 0


def _student_motion(args) -> int:
    from lerobot_benchmark.distill.evaluate import write
    from lerobot_benchmark.distill.student import motion

    report = motion(args.checkpoint, args.teacher, num_envs=args.num_envs, seed=args.seed, physics_seed=args.physics_seed,
                    overrides=dict(args.env))
    write(args.checkpoint.with_suffix(f".motion_{args.seed}.json"), report)
    for driver in ("teacher", "student"):
        for group in ("free", "held"):
            g = report[driver][group]
            print(f"{driver} {group}: {g['outcomes']}, seconds to closed {g['seconds_closed_q25_50_75_90']}, command change per step "
                  f"{g['command_change_mean_q25_50_75_90']} (max {g['command_change_max_q25_50_75_90']}, jumps over half the range "
                  f"{g['steps_with_a_jump_over_half_range']}), blade peak on closed seats {g['blade_peak_n_closed_q25_50_75_90']} N, "
                  f"tool body peak {g['tool_body_peak_n_q25_50_75_90']} N")
    return 0


def _student_aux(args) -> int:
    from lerobot_benchmark.distill.student import AuxConfig, train_aux

    given = {key: value for key, value in vars(args).items() if key not in ("command", "out", "student") and value is not None}
    path = train_aux(AuxConfig(out=str(args.out), student=str(args.student), **given))
    fields = json.loads((args.out / "report.json").read_text())["validation_fields"]
    print("checkpoint:", path)
    print(json.dumps(fields, indent=1))
    return 0


def _rule(args):
    from lerobot_benchmark.distill.student import DoneRule

    return DoneRule(closed=args.closed, omega_rad_s=args.omega, dist_m=args.dist, steps=args.steps)


def _student_audit(args) -> int:
    from lerobot_benchmark.distill.evaluate import write
    from lerobot_benchmark.distill.student import audit

    corruption = _corruption(args.corrupt)
    result = audit(args.checkpoint, episodes=args.episodes, batch_size=args.batch_size, seed=args.seed,
                   physics_seed=args.physics_seed, noise=args.noise, rule=_rule(args), corruption=corruption,
                   overrides=dict(args.env))
    write(args.checkpoint.with_suffix(f".{args.name}.json"), result)
    print(json.dumps(dict(outcomes=result["summary"]["outcomes"], done_rule=result["summary"]["done_rule"],
                          corruption=result["summary"]["corruption"],
                          tip_target_box=result["summary"]["tip_target_box_until_fire_or_end"]["all"],
                          fires=result["fires"]), indent=1))
    return 0


def _student_real(args) -> int:
    from lerobot_benchmark.distill.evaluate import write
    from lerobot_benchmark.distill.student import replay_real

    rows = replay_real(args.checkpoint, list(args.runs), _rule(args))
    write(args.checkpoint.with_suffix(".real.json"), dict(runs=rows))
    for r in rows:
        print(f"{r['run']}: {r['steps']} steps, rule fires at step {r['fire_step']}, closed max {r['closed_max']} (recorded policy "
              f"{r['recorded_closed_max']:.2f}), command {r['translation_command_mean']:.2f} (recorded "
              f"{r['recorded_translation_command_mean']:.2f}), cosine with the recorded command in the first 5 s "
              f"{r['cosine_with_recorded_first_5s']:.2f}")
    return 0


def _student_export(args) -> int:
    from lerobot_benchmark.distill.student import export_robot

    print("export:", export_robot(args.checkpoint, args.name))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return {"pilot": _pilot, "run": _run, "eval": _eval, "phases": _phases, "accept": _accept, "hybrid": _hybrid, "ppo": _ppo, "ppo-status": _ppo_status, "hook-reserve": _hook_reserve,
            "task-eval": _task_eval, "videos": _videos, "student": _student, "student-eval": _student_eval,
            "student-status": _student_status, "student-motion": _student_motion, "student-aux": _student_aux,
            "student-audit": _student_audit, "student-real": _student_real, "student-export": _student_export}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
