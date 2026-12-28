"""Expert-only pilot: does the DiT, driven one control step at a time through the TCP7 adapter and the vendored stream
controller, still do its task? Run before any DAgger round; it also picks the chunk slot used as the next-step target
and measures the label noise floor and the labelling throughput."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from lerobot_benchmark.distill import schema
from lerobot_benchmark.distill.dagger import COLLECTION_OVERRIDES, collect_cohort, merge, summarise
from lerobot_benchmark.distill.env import make_camera_env
from lerobot_benchmark.distill.expert import DitStepExpert
from lerobot_benchmark.sim.camera_rig import CameraRig

GATE_FREE_CLOSED_RATE = 0.60                # the benchmark's chunked DiT closed 35/45 free seats (95 % CI 64-88 %)


class RowVideos:
    """15 fps mosaics (status text | arm colour / front_bottom | arm depth) of chosen rows of one cohort."""

    def __init__(self, directory: Path, rows, prefix: str, title: str | None = None):
        self.directory, self.rows, self.prefix = Path(directory), set(int(r) for r in rows), prefix
        self.title = title                      # a first line saying who drives
        self.writers: dict[int, object] = {}

    def add(self, t: int, labels, label: torch.Tensor, info: dict, latched: torch.Tensor) -> None:
        from lerobot_benchmark.bench.video import EpisodeVideo, tile_frame

        for k, row in enumerate(labels.rows.tolist()):
            if row not in self.rows:
                continue
            if row not in self.writers:
                self.writers[row] = EpisodeVideo(self.directory / f"{self.prefix}_row{row}.mp4")
            lines = ([self.title, ""] if self.title else []) + [
                     f"t {t / 15:5.1f} s   seat {math.degrees(float(info['seat_theta'][row])):5.1f} deg   "
                     f"{'held' if bool(info['seat_held'][row]) else 'free'} hinge",
                     f"DiT asks {float(label[row, :3].norm()) * 10:4.1f} mm/step   blade {float(info['blade_seat_force'][row]):5.1f} N",
                     f"end-of-task p {labels.eot_probability[k]:.2f}{'   STOPPED' if bool(latched[row]) else ''}"]
            self.writers[row].append(tile_frame(None, labels.images["arm_color"][k], labels.images["arm_depth"][k],
                                                labels.images["front_bottom"][k], lines))

    def close(self) -> None:
        for writer in self.writers.values():
            writer.close()


def gpu_memory_mib() -> int | None:
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout
        return int(text.strip().splitlines()[0])
    except Exception:
        return None


def pilot(out: Path, *, slots: list[int], cohorts: int, num_envs: int, horizon: int, settle_steps: int, seed: int,
          physics_seed: int, noise_seed: int, video_rows: int, task: str = "seat_down", policy=None, log=print) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if policy is None:
        from lerobot_benchmark.policy.seat_policy import SeatPolicy

        policy = SeatPolicy(task, backend="eager", device="cuda", use_eot=True, seed=seed)
    report = dict(settings=dict(slots=slots, cohorts=cohorts, num_envs=num_envs, horizon=horizon, settle_steps=settle_steps,
                                seed=seed, physics_seed=physics_seed, noise_seed=noise_seed,
                                collection_overrides=dict(COLLECTION_OVERRIDES)), slots={})
    for slot in slots:
        collected, memory = [], []
        for index in range(cohorts):                       # the same cohorts for every slot
            env = make_camera_env(num_envs, physics_seed + index, **COLLECTION_OVERRIDES)
            try:
                if index == 0:
                    schema.check(env)
                rig = CameraRig(env.unwrapped, noise_seed=seed + index)
                expert = DitStepExpert(env, rig, policy, slot=slot, noise_seed=noise_seed)
                recorder = RowVideos(out / "videos", range(video_rows), f"slot{slot}") if index == 0 and video_rows else None
                cohort = collect_cohort(env, rig, expert, None, beta=1.0, seed=seed + index, horizon=horizon,
                                        settle_steps=settle_steps, recorder=recorder,
                                        spread_every=60 if index == 0 else 0, spread_seeds=(1, 2, 3, 4))
                memory.append(gpu_memory_mib())
            finally:
                env.close()
            collected.append(cohort)
            closed = sum(e["closed"] for e in cohort.episodes)
            log(f"slot {slot} cohort {index}: {len(cohort.arrays['obs'])} rows in {cohort.wall_seconds:.0f} s, "
                f"{closed}/{len(cohort.episodes)} seats closed")
        arrays, episodes = merge(collected)
        np.savez(out / f"pilot_slot{slot}.npz", **arrays)
        (out / f"pilot_slot{slot}.episodes.json").write_text(json.dumps(episodes))
        summary = summarise(arrays, episodes, sum(c.wall_seconds for c in collected))
        spread = [s for c in collected for s in c.spread]
        weights = np.array([s["rows"] for s in spread], dtype=float)
        mean = lambda key: float(np.average([s[key] for s in spread], weights=weights)) if len(spread) else None
        report["slots"][str(slot)] = dict(
            outcomes=summary["expert"], rows=summary["rows"], rows_per_second=summary["rows_per_second"],
            saturated_fraction=summary["saturated_fraction"], label_translation_mm=summary["label_translation_mm"],
            seed_spread=dict(samples=len(spread), translation_mm=mean("translation_mm"), rotation_deg=mean("rotation_deg"),
                             label_translation_mm=mean("label_translation_mm"), label_rotation_deg=mean("label_rotation_deg")),
            gpu_memory_mib=max((m for m in memory if m is not None), default=None))
    rates = {slot: report["slots"][slot]["outcomes"]["free"]["closed_rate"] or 0.0 for slot in report["slots"]}
    best = max(rates, key=rates.get)
    report["gate"] = dict(threshold=GATE_FREE_CLOSED_RATE, best_slot=int(best), free_closed_rate=rates[best],
                          passed=bool(rates[best] >= GATE_FREE_CLOSED_RATE))
    (out / "pilot.json").write_text(json.dumps(report, indent=2))
    return report
