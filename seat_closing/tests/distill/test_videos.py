"""Joining two episode videos side by side (ffmpeg only, no simulator)."""
import shutil

import numpy as np
import pytest

from lerobot_benchmark.bench.video import EpisodeVideo
from lerobot_benchmark.distill.videos import frame_count, side_by_side

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg is not installed")


def clip(path, frames, value):
    video = EpisodeVideo(path)
    for k in range(frames):
        frame = np.full((48, 64, 3), value, np.uint8)
        frame[:, : 2 + k % 60] = 255                       # something that changes from frame to frame
        video.append(frame)
    video.close()
    return path


def test_the_shorter_video_holds_its_last_frame_until_the_longer_one_ends(tmp_path):
    import imageio

    left, right = clip(tmp_path / "left.mp4", 12, 40), clip(tmp_path / "right.mp4", 30, 200)
    assert frame_count(left) == 12 and frame_count(right) == 30
    joined = side_by_side(left, right, tmp_path / "joined.mp4")
    assert frame_count(joined) == 30
    reader = imageio.get_reader(str(joined))
    middle, last = reader.get_data(14).astype(int), reader.get_data(29).astype(int)
    reader.close()
    assert last.shape[:2] == (48, 128)
    assert abs(last[24, 60].mean() - 40) < 25 and abs(last[24, 124].mean() - 200) < 25     # dark half left, bright half right
    assert np.abs(last[:, :64] - middle[:, :64]).mean() < 6                                # the left half froze at its end
    assert np.abs(last[:, 64:] - middle[:, 64:]).mean() > 6                                # the right half went on
