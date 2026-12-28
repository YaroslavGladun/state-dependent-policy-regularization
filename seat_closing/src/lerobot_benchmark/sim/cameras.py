"""The three policy cameras exactly as the robot delivers them to the ML server.

Sources (bcr_cpp_all submodules at origin/master, read with `git show`):
  bcr_description xacro/robot/jinx2/macro/arm_camera.urdf.xacro  arm_color_camera: pinhole 907.07 907.18 648.19 367.38 @ 1280x720
  bcr_description xacro/robot/jinx2/cameras.urdf.xacro           front_bottom_camera_joint: xyz 0.5041 0 0.397,
                                                                 rpy (-102 deg, 0, -90 deg) on base_platform_base_link
  bcr_description xacro/robot/jinx2/macro/camera.urdf.xacro      rtsp_camera_fhd: OpenCV fisheye 759 759 960 540,
                                                                 k = -0.015 -0.0068 0.0036 -0.0013 @ 1920x1080
  bcr_robot config/camera_exe.yaml + bcr_camera camera_agent.cc  the stream is published after
                                                                 cv::resize(frame, 640x480, INTER_AREA): the whole 16:9
                                                                 fisheye image SQUASHED to 4:3, no crop
  bcr_vision2 src/depth_image_tools.cc DepthImageTools::ColorDepthFrame, called by bcr_camera
  realsense_camera_agent.cc ProcessColoredDepth on the depth aligned to colour (1280x720, colour intrinsics, metres)
  bcr_dnn_py (master) observation converter                      arm colour and colourised depth: CenterCrop(720, 960),
                                                                 bilinear resize to (480, 640), antialias=False

SAPIEN's intrinsic matrix puts the centre of pixel i at i + 0.5, OpenCV at i: every K given to SAPIEN has +0.5 px.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

ARM_COLOR_K = (907.07, 907.18, 648.19, 367.38)          # fx fy cx cy at 1280x720
ARM_STREAM = (1280, 720)
ARM_CROP = (960, 720)                                   # centre crop of the stream (bcr_dnn_py)
FRONT_BOTTOM_K = (759.0, 759.0, 960.0, 540.0)           # at 1920x1080
FRONT_BOTTOM_D = (-0.015, -0.0068, 0.0036, -0.0013)     # OpenCV fisheye k1..k4
FRONT_BOTTOM_STREAM = (1920, 1080)
FRONT_BOTTOM_XYZ = (0.5041, 0.0, 0.397)                 # in base_platform_base_link
FRONT_BOTTOM_RPY = (math.radians(-102.0), 0.0, math.radians(-90.0))
OPTICAL_TO_SAPIEN = (0.5, 0.5, -0.5, 0.5)               # wxyz: SAPIEN camera (x fwd, y left, z up) in an optical frame
DEPTH_BAND = (0.35, 0.45)


def arm_intrinsic(width: int, height: int) -> np.ndarray:
    """SAPIEN K of the arm colour camera rendered at width x height == the 960x720 centre crop scaled to that size."""
    assert abs(width / height - ARM_CROP[0] / ARM_CROP[1]) < 1e-9, "the policy view is the 4:3 centre crop"
    fx, fy, cx, cy = ARM_COLOR_K
    s = width / ARM_CROP[0]
    cx -= (ARM_STREAM[0] - ARM_CROP[0]) / 2
    return np.array([[fx * s, 0, (cx + 0.5) * s], [0, fy * s, (cy + 0.5) * s], [0, 0, 1.0]])


def front_bottom_optical_pose() -> np.ndarray:
    """4x4 pose of the front_bottom optical frame (z forward, x right, y down) in base_platform_base_link."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", FRONT_BOTTOM_RPY).as_matrix()      # URDF rpy = Rz(y) Ry(p) Rx(r)
    T[:3, 3] = FRONT_BOTTOM_XYZ
    return T


def _quat_wxyz(R: np.ndarray) -> list[float]:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


class FisheyeRig:
    """The front_bottom fisheye from two pinhole renders that share its optical centre.

    A 1920x1080 OpenCV fisheye with f = 759 px sees 74 deg to each side and 88 deg into the corners, which no single
    pinhole can render. Two pinhole cameras are yawed +-45 deg about the optical y axis (90 deg horizontal field
    each, vertical tan 1.25); every pixel of the robot's published 640x480 image (the full frame squashed) is looked
    up in the camera on its side. Shading depends on the camera position only, so the seam down the middle is exact.
    """
    YAW = math.radians(45.0)
    TAN_X, TAN_Y = 1.0, 1.25

    def __init__(self, out_size=(640, 480), side_width: int = 640, supersample: int = 2, device="cpu"):
        self.out_w, self.out_h = out_size
        self.ss = int(supersample)
        self.side_w = int(side_width)
        self.side_h = int(round(side_width * self.TAN_Y / self.TAN_X / 2) * 2)
        self.fx = self.side_w / 2 / self.TAN_X
        self.fy = self.side_h / 2 / self.TAN_Y
        self.device = torch.device(device)
        self.grid, self.left = self._build()

    def side_intrinsic(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.side_w / 2], [0, self.fy, self.side_h / 2], [0, 0, 1.0]])

    def side_rotation(self, sign: float) -> np.ndarray:
        a = sign * self.YAW
        return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

    def sapien_local_pose(self, sign: float):
        """(position, wxyz) of a side camera's SAPIEN frame in base_platform_base_link."""
        T = front_bottom_optical_pose()
        R = T[:3, :3] @ self.side_rotation(sign) @ Rotation.from_quat(
            [OPTICAL_TO_SAPIEN[1], OPTICAL_TO_SAPIEN[2], OPTICAL_TO_SAPIEN[3], OPTICAL_TO_SAPIEN[0]]).as_matrix()
        return T[:3, 3].tolist(), _quat_wxyz(R)

    @staticmethod
    def rays(out_w: int, out_h: int) -> np.ndarray:
        """(out_h, out_w, 3) unit rays in the optical frame of the pixels of the squashed out_w x out_h image."""
        fx, fy, cx, cy = FRONT_BOTTOM_K
        W, H = FRONT_BOTTOM_STREAM
        u = (np.arange(out_w) + 0.5) * (W / out_w) - 0.5         # full-resolution pixel coordinates (OpenCV centres)
        v = (np.arange(out_h) + 0.5) * (H / out_h) - 0.5
        x, y = np.meshgrid((u - cx) / fx, (v - cy) / fy)
        theta_d = np.hypot(x, y)
        theta = theta_d.copy()
        k1, k2, k3, k4 = FRONT_BOTTOM_D
        for _ in range(20):                                       # Newton on theta (1 + k1 t^2 + .. + k4 t^8) = theta_d
            t2 = theta * theta
            f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            theta = theta - f / df
        scale = np.where(theta_d > 1e-9, np.sin(theta) / np.maximum(theta_d, 1e-9), 1.0)
        return np.stack([x * scale, y * scale, np.cos(theta)], -1)

    @staticmethod
    def project(points: np.ndarray, out_w: int = 640, out_h: int = 480) -> np.ndarray:
        """Optical-frame points (..., 3) -> pixel coordinates (OpenCV centres) in the squashed out_w x out_h image."""
        fx, fy, cx, cy = FRONT_BOTTOM_K
        W, H = FRONT_BOTTOM_STREAM
        p = np.asarray(points, float)
        r = np.hypot(p[..., 0], p[..., 1])
        theta = np.arctan2(r, p[..., 2])
        k1, k2, k3, k4 = FRONT_BOTTOM_D
        t2 = theta * theta
        theta_d = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        s = np.where(r > 1e-12, theta_d / np.maximum(r, 1e-12), 1.0)
        U, V = fx * p[..., 0] * s + cx, fy * p[..., 1] * s + cy
        return np.stack([(U + 0.5) * (out_w / W) - 0.5, (V + 0.5) * (out_h / H) - 0.5], -1)

    def _build(self):
        w, h = self.out_w * self.ss, self.out_h * self.ss
        d = self.rays(w, h)
        left = d[..., 0] < 0
        grids = []
        for sign in (-1.0, 1.0):
            p = d @ self.side_rotation(sign)                      # R^T d, row-vector form
            z = np.maximum(p[..., 2], 1e-6)
            ue = self.fx * p[..., 0] / z + self.side_w / 2        # pixel-edge coordinates of the side render
            ve = self.fy * p[..., 1] / z + self.side_h / 2
            grids.append(np.stack([2 * ue / self.side_w - 1, 2 * ve / self.side_h - 1], -1))
        grid = torch.tensor(np.stack(grids), dtype=torch.float32, device=self.device)     # (2, h, w, 2)
        return grid, torch.tensor(left, device=self.device)

    def compose(self, left_rgb: torch.Tensor, right_rgb: torch.Tensor) -> torch.Tensor:
        """(N, side_h, side_w, 3) uint8 renders of the left / right camera -> (N, out_h, out_w, 3) uint8 fisheye."""
        n = left_rgb.shape[0]
        out = []
        for k, img in enumerate((left_rgb, right_rgb)):
            x = img.permute(0, 3, 1, 2).float()
            out.append(F.grid_sample(x, self.grid[k][None].expand(n, -1, -1, -1), mode="bilinear",
                                     padding_mode="border", align_corners=False))
        x = torch.where(self.left[None, None], out[0], out[1])
        if self.ss > 1:
            x = F.avg_pool2d(x, self.ss)                          # the robot's INTER_AREA down-scale
        return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)


def color_depth_frame(depth_m: torch.Tensor) -> torch.Tensor:
    """DepthImageTools::ColorDepthFrame, float32 exactly as in C++. (N, H, W) metres, 0 = no depth -> (N, H, W, 3) uint8 RGB.

        |d| < 1e-6            -> (0, 0, 0)
        d < 0.35 or d > 0.45  -> (0, 0, 150)
        else v = uint8((d - 0.35) * (255 / (0.45 - 0.35)))  -> (255, 255 - v, v)
    """
    d = depth_m.to(torch.float32)
    lo = torch.tensor(DEPTH_BAND[0], dtype=torch.float32, device=d.device)
    hi = torch.tensor(DEPTH_BAND[1], dtype=torch.float32, device=d.device)
    scale = torch.tensor(255.0, dtype=torch.float32, device=d.device) / (hi - lo)
    v = ((d - lo) * scale).floor().clamp(0, 255)                 # static_cast<uint8_t> truncates; in band it is >= 0
    hole = d.abs() < 1e-6
    out_band = (d < lo) | (d > hi)
    zero = torch.zeros_like(d)
    r = torch.where(out_band, zero, torch.full_like(d, 255.0))
    g = torch.where(out_band, zero, 255.0 - v)
    b = torch.where(out_band, torch.full_like(d, 150.0), v)
    img = torch.stack([r, g, b], -1)
    return torch.where(hole[..., None], torch.zeros_like(img), img).to(torch.uint8)


def resize_like_policy_server(img: torch.Tensor, size_hw=(480, 640)) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, h, w, 3) uint8: torchvision Resize(bilinear, antialias=False) of the master converter."""
    if tuple(img.shape[1:3]) == tuple(size_hw):
        return img
    x = img.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False, antialias=False)
    return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
