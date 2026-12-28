"""The three policy cameras of an env built with BenchRenderMixin, independent of how the arm is controlled.

SeatSim (the benchmark) and distill/ (the vendored TCP env with the same cameras) both render through this class, so
the policy sees the same images in both.
"""
from __future__ import annotations

import torch

from lerobot_benchmark.paths import ensure_sd_v2_on_path


def pose_matrix(pose) -> torch.Tensor:
    return pose.to_transformation_matrix()


class CameraRig:
    """Capture, RealSense-like depth noise, fisheye composition and auto-exposure for `arm_color`, `arm_depth` and
    `front_bottom`. Holds per-episode image state (exposure gains, depth-noise fields): call reset() with the env."""

    def __init__(self, env, *, image_size: tuple[int, int] = (640, 480), depth_noise: str = "v4", noise_seed: int = 0,
                 auto_exposure: float | None = 105.0, tone_contrast: float = 1.2, front_side_width: int = 640):
        if tuple(image_size) != (640, 480):
            raise ValueError("the policies take 640x480 images")
        if depth_noise not in ("v4", "v3", "none"):
            raise ValueError("depth_noise is 'v4', 'v3' or 'none'")
        ensure_sd_v2_on_path()
        from lerobot_benchmark.sim import cameras
        from toilet_seat_rl.depth import DepthProcessor

        self.env = env
        self.device = env.device
        self.num_envs = int(env.num_envs)
        self.image_size = tuple(image_size)
        self.depth_noise = depth_noise
        self.auto_exposure = auto_exposure
        self.tone_contrast = tone_contrast
        self._cameras = cameras
        self._link_base = env.agent.robot.links_map["link_base"]
        self._camera_link = env.agent.robot.links_map["arm_color_camera"]
        self._fisheye = cameras.FisheyeRig(side_width=front_side_width, device=self.device)
        self._depth = None if depth_noise == "none" else DepthProcessor(env=None, noise=depth_noise, noise_seed=noise_seed)
        self._gain: dict[str, torch.Tensor] = {}

    def reset(self, seed: int) -> None:
        """Start of an episode cohort: forget the exposure state and reseed the depth-noise fields."""
        self._gain.clear()
        if self._depth is not None:
            self._depth.reset(torch.arange(self.num_envs, device=self.device), seed=int(seed))

    def camera_pose(self) -> torch.Tensor:
        """(N, 4, 4) pose of link arm_color_camera in link_base, from the simulated link poses."""
        return torch.linalg.solve(pose_matrix(self._link_base.pose), pose_matrix(self._camera_link.pose))

    def _expose(self, name: str, img: torch.Tensor) -> torch.Tensor:
        """Camera auto-exposure and tone: a per-env gain that brings the frame mean to the target, limited to [0.5, 2]
        and low-pass filtered over frames (real cameras adapt in about half a second), then a contrast about the target."""
        target = self.auto_exposure
        if target is None:
            return img
        x = img.float()
        wanted = (target / x.mean(dim=(1, 2, 3)).clamp(min=1.0)).clamp(0.5, 2.0)
        gain = self._gain.get(name)
        gain = wanted if gain is None else gain + 0.25 * (wanted - gain)
        self._gain[name] = gain
        x = target + self.tone_contrast * (x * gain[:, None, None, None] - target)
        return x.round().clamp(0, 255).to(torch.uint8)

    def render(self) -> dict[str, torch.Tensor]:
        """The three policy images as uint8 torch tensors on the sim device (+ the noisy depth in metres)."""
        u = self.env
        u.scene.update_render(update_sensors=True, update_human_render_cameras=False)
        sensors = u._sensors
        for s in sensors.values():
            s.capture()
        arm = sensors["arm_realsense"].get_obs(rgb=True, depth=True, position=True, segmentation=False,
                                               apply_texture_transforms=False)
        rgb = (arm["Color"][..., :3].clamp(0, 1) * 255).to(torch.uint8)
        depth = (-arm["Position"][..., 2]).clamp(min=0)                      # metres along the optical axis
        depth = torch.where(depth >= 7.9, torch.zeros_like(depth), depth)    # nothing rendered / beyond the far plane
        if self._depth is not None:
            import realsense_band as RB
            with self._depth.scope(), self._depth.rng_scope(depth.device):
                depth = RB.realistic_depth_v4(depth) if self.depth_noise == "v4" else RB.realistic_depth_v3(depth)
        cam = self._cameras
        size = (self.image_size[1], self.image_size[0])
        colour_depth = cam.resize_like_policy_server(cam.color_depth_frame(depth), size)
        depth_small = torch.nn.functional.interpolate(depth[:, None], size=size, mode="nearest")[:, 0]
        sides = [sensors[name].get_obs(rgb=True, depth=False, position=False, segmentation=False,
                                       apply_texture_transforms=False)["Color"][..., :3].clamp(0, 1) * 255
                 for name in ("front_bottom_left", "front_bottom_right")]
        front = self._fisheye.compose(sides[0], sides[1])
        return dict(arm_color=self._expose("arm", cam.resize_like_policy_server(rgb, size)), arm_depth=colour_depth,
                    front_bottom=self._expose("front", front), arm_depth_m=depth_small)
