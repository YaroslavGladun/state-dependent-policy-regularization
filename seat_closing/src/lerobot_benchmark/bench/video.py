"""Short tiled videos (overview camera + the three policy views) and frame sheets of single episodes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TILE = (400, 300)  # (W, H) of each of the four tiles
OUTLINE = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    """White text with a black outline, readable on a light and on a dark picture. The outline is the same thin text
    one pixel off in the eight directions: a thicker stroke does not line up with the letters, because OpenCV 5 makes
    the letters wider with the thickness."""
    x, y = origin
    for dx, dy in OUTLINE:
        cv2.putText(image, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def tile_frame(overview: np.ndarray | None, arm_color: np.ndarray, arm_depth: np.ndarray, front_bottom: np.ndarray,
               lines: list[str]) -> np.ndarray:
    """2x2 mosaic: overview | arm colour / front_bottom | arm depth, with a few text lines burnt into the overview."""
    def fit(image: np.ndarray | None) -> np.ndarray:
        if image is None:
            return np.zeros((TILE[1], TILE[0], 3), np.uint8)
        return cv2.resize(np.ascontiguousarray(image[..., :3]), TILE, interpolation=cv2.INTER_AREA)

    top_left = fit(overview)
    for row, text in enumerate(lines):
        draw_text(top_left, text, (6, 16 + 15 * row))
    top = np.concatenate([top_left, fit(arm_color)], axis=1)
    bottom = np.concatenate([fit(front_bottom), fit(arm_depth)], axis=1)
    return np.concatenate([top, bottom], axis=0)


class EpisodeVideo:
    """mp4 writer for one episode (15 fps, real time)."""

    def __init__(self, path: Path, fps: float = 15.0):
        import imageio

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(str(self.path), fps=fps, codec="libx264", quality=6, macro_block_size=8,
                                          ffmpeg_log_level="error")
        self.frames = 0

    def append(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.append_data(frame)
            self.frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def frame_sheet(video: Path, out: Path, count: int = 8, columns: int = 4) -> Path:
    """`count` evenly spaced frames of a video (first and last included) as one PNG."""
    import imageio

    reader = imageio.get_reader(str(video))
    frames = [frame for frame in reader]
    reader.close()
    if not frames:
        raise RuntimeError(f"no frames in {video}")
    picks = np.unique(np.round(np.linspace(0, len(frames) - 1, count)).astype(int))
    rows = []
    for start in range(0, len(picks), columns):
        row = [frames[i] for i in picks[start:start + columns]]
        while len(row) < columns:
            row.append(np.zeros_like(frames[0]))
        rows.append(np.concatenate(row, axis=1))
    sheet = np.concatenate(rows, axis=0)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return out
