"""The DiT as a per-step expert for the TCP7 contract.

Every control step the DiT is asked, without a committed prefix and with one fixed noise seed, for its chunk of 16
camera poses from the current images. One slot of that chunk is the camera pose the DiT wants next; it is moved to the
tool-centre point and encoded as the capped TCP7 action that goes toward it. The label is a function of the current
observation only (no executor state, no latency), which is what a memoryless state teacher can imitate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from lerobot_benchmark.paths import ensure_sd_v2_on_path
from lerobot_benchmark.sim.camera_rig import CameraRig, pose_matrix

ensure_sd_v2_on_path()
from toilet_seat_rl.tcp_control import rotation_vector  # noqa: E402

ROOT_LINK = "base_platform_base_link"       # frame of the TCP adapter and of the geometric state fields
ARM_BASE_LINK = "link_base"                 # frame of the DiT's camera poses
CAMERA_LINK = "arm_color_camera"
TIP_LINK = "blade_tip"                      # the TCP of the adapter


def tcp7_label(tip_now: torch.Tensor, tip_target: torch.Tensor, translation_step: float, rotation_step: float) -> torch.Tensor:
    """(N, 7) TCP7 action that moves the tip from `tip_now` toward `tip_target` (both (N, 4, 4), adapter base frame).

    Translation is in units of `translation_step`, rotation is the base-frame rotation vector in units of
    `rotation_step`, exactly what TCPActionAdapter.delta_action reads. A target farther than one step is scaled by ONE
    common factor so that both norms are <= 1: the adapter's own separate caps then change nothing and the screw
    direction of the commanded motion is the direction to the target. The 7th (nullspace) component is 0, which is the
    TCP6 behaviour of the adapter."""
    translation = (tip_target[:, :3, 3] - tip_now[:, :3, 3]) / translation_step
    rotation = rotation_vector(tip_target[:, :3, :3] @ tip_now[:, :3, :3].transpose(-1, -2)) / rotation_step
    scale = torch.maximum(translation.norm(dim=-1), rotation.norm(dim=-1)).clamp_min(1.0)[:, None]
    return torch.cat([translation / scale, rotation / scale, torch.zeros_like(translation[:, :1])], dim=-1)


@dataclass
class StepLabels:
    rows: torch.Tensor              # (B,) env rows the DiT was run for
    action: torch.Tensor            # (B, 7) TCP7 label on the env device; NOT zeroed for end of task (the caller latches)
    saturated: torch.Tensor         # (B,) the target was farther than one capped step
    chunk: np.ndarray               # (B, 16, 9) the DiT chunk: absolute rot6d + position of the camera in link_base
    camera: np.ndarray              # (B, 4, 4) camera pose in link_base at the observation
    eot_probability: np.ndarray     # (B,) end-of-task classifier output (nan without a classifier)
    images: dict[str, np.ndarray]   # the three (B, 480, 640, 3) uint8 policy images of those rows
    spread: dict | None = None      # label dependence on the noise seed, when asked for


class DitStepExpert:
    """Labels the current state of every requested row. `policy` needs `label_batch(observations, noise_seeds)` and
    `eot_threshold` (SeatPolicy, or a stub in tests)."""

    def __init__(self, env, rig: CameraRig, policy, *, slot: int = 0, noise_seed: int = 0):
        u = env.unwrapped
        self.env, self.unwrapped, self.rig, self.policy = env, u, rig, policy
        self.adapter = env.adapter
        self.slot = int(slot)
        self.noise_seed = int(noise_seed)
        self.eot_threshold = float(policy.eot_threshold)
        links = u.agent.robot.links_map
        dtype = self.adapter.dtype
        # constant transforms, read once from the simulated link poses (both pairs are rigidly connected)
        self.root_from_arm_base = torch.linalg.solve(pose_matrix(links[ROOT_LINK].pose),
                                                     pose_matrix(links[ARM_BASE_LINK].pose))[0].to(dtype)
        self.camera_to_tip = torch.linalg.solve(pose_matrix(links[CAMERA_LINK].pose),
                                                pose_matrix(links[TIP_LINK].pose))[0].to(dtype)

    def tip_target(self, camera_target: torch.Tensor) -> torch.Tensor:
        """(B, 4, 4) camera pose in link_base -> the tip pose in the adapter's base frame that puts the camera there."""
        return self.root_from_arm_base @ camera_target @ self.camera_to_tip

    def observations(self, rows: torch.Tensor):
        from lerobot_benchmark.policy.seat_policy import PolicyObservation

        images = self.rig.render()
        camera = self.rig.camera_pose()[rows].double().cpu().numpy()
        frames = {key: images[key][rows].cpu().numpy() for key in ("arm_color", "arm_depth", "front_bottom")}
        observations = [PolicyObservation(arm_color=frames["arm_color"][i], arm_depth=frames["arm_depth"][i],
                                          front_bottom=frames["front_bottom"][i], camera_in_arm_base=camera[i])
                        for i in range(len(rows))]
        return observations, frames, camera

    @torch.no_grad()
    def __call__(self, rows: torch.Tensor, spread_seeds: tuple[int, ...] | None = None) -> StepLabels:
        """Labels of the current state of `rows`. With `spread_seeds` the same observations are also labelled with
        those other noise seeds and `spread` reports how much the label depends on the seed."""
        observations, frames, camera = self.observations(rows)
        poses, chunk, probability = self.policy.label_batch(observations, [self.noise_seed] * len(observations))
        action, saturated = self.encode(rows, poses)
        spread = None
        if spread_seeds:
            others = [self.encode(rows, self.policy.label_batch(observations, [int(seed)] * len(observations))[0])[0]
                      for seed in spread_seeds]
            spread = self.spread(torch.stack([action, *others]))
        return StepLabels(rows=rows, action=action, saturated=saturated, chunk=np.asarray(chunk, dtype=np.float32),
                          camera=camera.astype(np.float32), eot_probability=np.asarray(probability, dtype=np.float64),
                          images=frames, spread=spread)

    def encode(self, rows: torch.Tensor, poses: np.ndarray, slot: int | None = None):
        """TCP7 labels of (B, 16, 4, 4) chunk poses for the current joint state of `rows`."""
        slot = self.slot if slot is None else int(slot)
        device, dtype = self.adapter.device, self.adapter.dtype
        target = self.tip_target(torch.as_tensor(poses[:, slot], device=device, dtype=dtype))
        now = self.adapter.pose(self.unwrapped.agent.robot.qpos[rows])
        action = tcp7_label(now, target, self.adapter.translation_step, self.adapter.rotation_step)
        raw = torch.maximum((target[:, :3, 3] - now[:, :3, 3]).norm(dim=-1) / self.adapter.translation_step,
                            rotation_vector(target[:, :3, :3] @ now[:, :3, :3].transpose(-1, -2)).norm(dim=-1)
                            / self.adapter.rotation_step)
        return action, raw > 1.0

    def spread(self, stack: torch.Tensor) -> dict:
        """(S, B, 7) labels of the same B observations under S noise seeds -> how much the label depends on the seed
        (the teacher's noise floor): mean distance of a seed's label from the across-seed mean, in mm / step and
        deg / step, next to the mean size of the label itself."""
        deviation = stack - stack.mean(0, keepdim=True)
        millimetres = deviation[..., :3].norm(dim=-1) * self.adapter.translation_step * 1e3
        degrees = torch.rad2deg(deviation[..., 3:6].norm(dim=-1) * self.adapter.rotation_step)
        return dict(seeds=int(stack.shape[0]), rows=int(stack.shape[1]), translation_mm=float(millimetres.mean()),
                    rotation_deg=float(degrees.mean()),
                    label_translation_mm=float(stack[..., :3].norm(dim=-1).mean() * self.adapter.translation_step * 1e3),
                    label_rotation_deg=float(torch.rad2deg(stack[..., 3:6].norm(dim=-1).mean() * self.adapter.rotation_step)))
