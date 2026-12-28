"""Filesystem layout and import bootstrap for the vendored code snapshots."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SD_V2 = REPO / "third_party" / "toilet_seat_rl_sd_v2"  # vendored simulator snapshot (ManiSkill3 envs + assets)
WEIGHTS = Path(os.environ.get("SEAT_BENCH_WEIGHTS", REPO / "weights"))
OUTPUTS = Path(os.environ.get("SEAT_BENCH_OUTPUTS", REPO / "outputs"))

DIT_BUNDLES = {
    "seat_up": "SeatUp_29_10_2026_23_36_35_dit",
    "seat_down": "SeatDown_29_10_2026_19_43_23_dit",
}
EOT_STEMS = {
    "seat_up": "SeatUp_04_11_2026_16_20_31",
    "seat_down": "SeatDown_04_11_2026_16_15_15",
}
TRT_SUFFIX = "NVIDIA-GeForce-RTX-4090-trt_v-10.11.0.33-precision-fp16.engine"


def dit_checkpoint_dir(task: str) -> Path:
    name = DIT_BUNDLES[task]
    return WEIGHTS / "visuomotor" / "dit" / name / name / "pretrained_model"


def dit_engine_path(task: str) -> Path:
    return WEIGHTS / "visuomotor" / "dit" / "tensorRT" / f"trt-{DIT_BUNDLES[task]}.tar.gz-{TRT_SUFFIX}"


def eot_checkpoint_path(task: str) -> Path:
    return WEIGHTS / "eot_classifier" / "mobilenet_v3_large" / f"{EOT_STEMS[task]}.pt"


def eot_engine_path(task: str) -> Path:
    return WEIGHTS / "eot_classifier" / "mobilenet_v3_large" / "tensorRT" / f"trt-{EOT_STEMS[task]}-{TRT_SUFFIX}"


def _prepend(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def ensure_sd_v2_on_path() -> None:
    """Make `import toilet_seat_rl` resolve to the vendored snapshot (it locates assets relative to itself)."""
    _prepend(SD_V2 / "src")
