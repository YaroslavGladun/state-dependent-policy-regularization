"""Side-by-side videos: the DiT and a state policy on the same episodes of one paired-evaluation cohort."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import torch

from lerobot_benchmark.distill.dagger import COLLECTION_OVERRIDES, collect_cohort
from lerobot_benchmark.distill.env import make_camera_env
from lerobot_benchmark.distill.evaluate import load_agent
from lerobot_benchmark.distill.expert import DitStepExpert
from lerobot_benchmark.distill.pilot import RowVideos
from lerobot_benchmark.sim.camera_rig import CameraRig


def frame_count(video: Path) -> int:
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames", "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True)
    return int(probe.stdout.strip().split(",")[0])


def side_by_side(left: Path, right: Path, out: Path) -> Path:
    """`left` and `right` next to each other; the shorter one holds its last frame until the longer one ends."""
    a, b = frame_count(left), frame_count(right)
    longest = max(a, b)
    graph = (f"[0:v]tpad=stop_mode=clone:stop={longest - a}[l];[1:v]tpad=stop_mode=clone:stop={longest - b}[r];"
             f"[l][r]hstack=inputs=2[v]")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(left), "-i", str(right),
                    "-filter_complex", graph, "-map", "[v]", "-frames:v", str(longest), "-r", "15", "-c:v", "libx264",
                    "-crf", "24", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def paired_videos(run: Path, checkpoint: Path, out: Path, *, cohort: int, rows: list[int], name: str, title: str,
                  policy=None, log=print) -> list[dict]:
    """Film `rows` of paired cohort `cohort` (seeds of `<run>/paired/settings.json`) under the DiT and under
    `checkpoint`, and join each pair into `<out>/dit_vs_<name>_cohort<k>_row<r>.mp4` (DiT on the left). The DiT's
    videos of a cohort are kept and reused. Returns one record per row with both outcomes."""
    run, out = Path(run), Path(out)
    cfg = json.loads((run / "config.json").read_text())
    settings = json.loads((run / "paired" / "settings.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    drivers = [("dit", "DiT, step by step", None), (name, title, load_agent(checkpoint)[0])]
    outcomes: dict[str, dict] = {}
    for prefix, heading, agent in drivers:
        stem = f"cohort{cohort:02d}_{prefix}"
        record = out / f"{stem}.json"
        if agent is None and record.exists() and all((out / f"{stem}_row{r}.mp4").exists() for r in rows):
            outcomes[prefix] = {int(k): v for k, v in json.loads(record.read_text()).items()}
            continue
        if policy is None:
            from lerobot_benchmark.policy.seat_policy import SeatPolicy

            policy = SeatPolicy(cfg["task"], backend="eager", device="cuda", use_eot=True, seed=cfg["seed"])
        env = make_camera_env(settings["num_envs"], settings["physics_seed"] + cohort, **COLLECTION_OVERRIDES)
        try:
            rig = CameraRig(env.unwrapped, noise_seed=settings["seed"] + cohort)
            expert = DitStepExpert(env, rig, policy, slot=cfg["slot"], noise_seed=cfg["noise_seed"])
            result = collect_cohort(env, rig, expert, agent, beta=1.0 if agent is None else 0.0,
                                    seed=settings["seed"] + cohort, horizon=cfg["horizon"], settle_steps=cfg["settle_steps"],
                                    recorder=RowVideos(out, rows, stem, heading))
        finally:
            env.close()
        outcomes[prefix] = {e["row"]: dict(held=e["held"], closed=e["closed"], steps=e["steps"], stall=e["stall"],
                                           theta_final_deg=round(e["theta_final_deg"], 1)) for e in result.episodes}
        record.write_text(json.dumps(outcomes[prefix]))
        log(f"  cohort {cohort} {prefix}: filmed rows {sorted(rows)}")
    records = []
    for row in sorted(rows):
        joined = side_by_side(out / f"cohort{cohort:02d}_dit_row{row}.mp4", out / f"cohort{cohort:02d}_{name}_row{row}.mp4",
                              out / f"dit_vs_{name}_cohort{cohort:02d}_row{row}.mp4")
        records.append(dict(row=row, video=str(joined), dit=outcomes["dit"][row], policy=outcomes[name][row]))
    return records
