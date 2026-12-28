"""Interface of the reference diffusion policy (DiT) that labels the distillation rollouts.

The policy used in the paper runs on a proprietary robot inference stack and is not part of this repository. To rerun the
distillation (`seat-distill pilot | run | eval | videos`), implement `SeatPolicy` below for a policy of your own. Every
later stage (PPO, hybrids, depth students) starts from the distilled checkpoint and does not need it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class PolicyObservation:
    arm_color: np.ndarray  # (480, 640, 3) uint8 RGB
    arm_depth: np.ndarray  # same size as arm_color, colourised depth
    front_bottom: np.ndarray  # (480, 640, 3) uint8 RGB
    camera_in_arm_base: np.ndarray  # (4, 4) pose of the arm camera in the arm base frame


class SeatPolicy:
    """What `distill/expert.py` needs from the reference policy: `eot_threshold`, `label_batch` and `close`."""

    eot_threshold: float  # the end-of-task classifier ends an episode at this probability

    def __init__(self, task: str, backend: str = "eager", device: str = "cuda", use_eot: bool = True, seed: int = 0) -> None:
        raise NotImplementedError("the reference diffusion policy is not included: implement SeatPolicy for your own policy")

    def label_batch(
        self, observations: Sequence[PolicyObservation], noise_seeds: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(B, 16, 4, 4) absolute camera poses in the arm base frame, the (B, 16, 9) raw chunk (rot6d + position) and
        (B,) end-of-task probabilities (nan without a classifier); one diffusion noise seed per observation."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
