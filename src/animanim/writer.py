"""Video output. PyAV ships its own FFmpeg libraries, so no separate install is needed."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from av.video.reformatter import ColorRange, Colorspace

from .config import Config

_BT709 = 1


class VideoWriter:
    """Encodes RGBA frames to an H.264 file. The file appears only once it is complete."""

    def __init__(self, path: Path, config: Config):
        self.path = path
        self.frames = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self._partial = path.with_name(f"{path.stem}.partial{path.suffix}")
        self._container = av.open(str(self._partial), "w", options={"movflags": "+faststart"})
        stream = self._container.add_stream("libx264", rate=config.fps)
        context = stream.codec_context
        context.width, context.height = config.pixel_width, config.pixel_height
        context.pix_fmt = "yuv420p"
        context.options = {"crf": "17", "preset": "medium", "tune": "animation"}
        # Label the colours, or players guess and shift them.
        context.color_primaries = context.color_trc = context.colorspace = _BT709
        context.color_range = ColorRange.MPEG
        self._stream = stream

    def write(self, pixels: np.ndarray, repeat: int = 1) -> None:
        frame = av.VideoFrame.from_ndarray(pixels, format="rgba").reformat(
            format="yuv420p",
            src_colorspace=Colorspace.ITU709,
            dst_colorspace=Colorspace.ITU709,
            dst_color_range=ColorRange.MPEG,
        )
        for _ in range(repeat):
            frame.pts = self.frames
            self._container.mux(self._stream.encode(frame))
            self.frames += 1

    def close(self) -> None:
        self._container.mux(self._stream.encode())
        self._container.close()
        self._partial.replace(self.path)

    def abort(self) -> None:
        self._container.close()
        self._partial.unlink(missing_ok=True)
