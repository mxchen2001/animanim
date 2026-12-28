"""The camera. It can be animated like any cel."""

from __future__ import annotations

import numpy as np

from .cel import Cel
from .config import FRAME_HEIGHT, Config


class Camera(Cel):
    """Looks at ``pos``. Cels with a lower ``parallax`` move less, like a multiplane camera."""

    tracked = ("pos", "rotation", "zoom", "shake")

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.zoom = 1.0
        #: Extra offset of the view, kept apart from ``pos`` so a shake works during a pan.
        self.shake = np.zeros(2)

    def zoom_to(self, zoom: float) -> Camera:
        """Set the zoom. 2 makes the main plane twice as large."""
        if zoom <= 0:
            raise ValueError("zoom must be positive")
        self.zoom = float(zoom)
        return self

    def local_bounds(self):
        w, h = self.config.frame_width / self.zoom / 2, FRAME_HEIGHT / self.zoom / 2
        return [(-w, -h, w, h)]

    def view(self, parallax: float) -> np.ndarray:
        """The matrix from the scene to pixels for a cel with this ``parallax``."""
        c, s = np.cos(self.rotation * parallax), np.sin(self.rotation * parallax)
        zoom = self.zoom**parallax
        view = np.eye(3)
        view[:2, :2] = np.array([[c, s], [-s, c]]) * zoom
        view[:2, 2] = -view[:2, :2] @ (self.pos + self.shake) * parallax
        ppu = self.config.pixels_per_unit
        width, height = self.config.pixel_width, self.config.pixel_height
        return np.array([[ppu, 0, width / 2], [0, -ppu, height / 2], [0, 0, 1]]) @ view
