"""Render settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: Height of the camera frame in scene units. The origin is the centre and y points up.
FRAME_HEIGHT = 8.0


@dataclass(frozen=True)
class Config:
    pixel_width: int = 1920
    pixel_height: int = 1080
    fps: int = 24
    media_dir: Path = Path("media")

    def __post_init__(self):
        if self.pixel_width % 2 or self.pixel_height % 2:
            raise ValueError("pixel_width and pixel_height must be even to encode H.264 video")
        if self.pixel_width <= 0 or self.pixel_height <= 0 or self.fps <= 0:
            raise ValueError("pixel_width, pixel_height and fps must be positive")

    @property
    def frame_width(self) -> float:
        return FRAME_HEIGHT * self.pixel_width / self.pixel_height

    @property
    def pixels_per_unit(self) -> float:
        return self.pixel_height / FRAME_HEIGHT


QUALITIES = {
    "l": Config(854, 480),
    "m": Config(1280, 720),
    "h": Config(1920, 1080),
    "k": Config(3840, 2160),
}
