"""The seat-down rule of a head on the robot runs of 2026-11-12 (the third student's own frames), against what the seat
did by the depth analysis (outputs/student/real_runs_20261112/labels.json, made from seat_frame.py's output).

    uv run python scripts/robot_dumps/ending_test.py <student_aux.pt> [closed threshold]"""
import glob, json, sys
from pathlib import Path
import numpy as np
from lerobot_benchmark.distill.student import DoneRule, replay_real
labels = json.load(open(Path(__file__).resolve().parents[2] / "outputs/student/real_runs_20261112/labels.json"))
threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
runs = sorted(d for d in glob.glob(str(Path.home() / "robot_dumps/sd_tcp_rl/48/20261112_*")) if d.split("/")[-1] in labels)
out = replay_real(sys.argv[1], runs, DoneRule(closed=threshold))
print(sys.argv[1].split("outputs/")[-1], "| closed >=", threshold)
print(" run             steps | what the seat did          | left raised at | rule fires at | closed max before it left / after | theta at the last step")
score = dict(fired_right=0, fired_early=0, silent_wrong=0, silent_right=0)
for r in out:
    name = r["run"].split("/")[-1]; lab = labels[name]
    closed = np.array(r["trace"]["closed"]); theta = np.array(r["trace"]["theta_deg"])
    gone = lab["gone"]
    kind = lab["kind"]
    down = kind.startswith("A") or kind.startswith("B")
    edge = gone if gone is not None else (len(closed) - 12 if kind.startswith("A") else len(closed))
    before = float(closed[5:max(6, edge)].max()); after = float(closed[edge:].max()) if edge < len(closed) else float("nan")
    fire = r["fire_step"]
    if fire >= 0 and (not down or fire < edge - 15):
        verdict = "FIRED EARLY"; score["fired_early"] += 1
    elif fire >= 0:
        verdict = "fired, %.1f s after" % ((fire - edge) / 15) if gone is not None else "fired"; score["fired_right"] += 1
    elif down:
        verdict = "silent on a closed seat"; score["silent_wrong"] += 1
    else:
        verdict = "silent"; score["silent_right"] += 1
    print(" %s %4d | %-26s | %14s | %13s | %5.2f / %5.2f | %4.0f | %s" % (name[:15], r["steps"], kind, gone, fire if fire >= 0 else "-", before, after, theta[-1], verdict))
print(score)
