import sys
from pathlib import Path

import numpy as np
import skia

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

import score_anime  # noqa: E402


def picture(rgb: np.ndarray) -> skia.Image:
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255)]).astype(np.uint8)
    return skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType)


def test_pixels_keep_thin_lines_and_the_way_up():
    rgb = np.full((512, 512, 3), 255)
    rgb[::8] = 0  # Thin lines, an eighth of the picture, 3.5 pixels apart once small.
    rgb[:, :64] = (255, 0, 0)
    small = score_anime.pixels(picture(rgb), 224)
    assert small.shape == (224, 224, 3)
    # What Pillow's bicubic filter gives, which the models were trained with.
    pillow = [0.635, 1, 1, 0.608, 0.918, 1, 0.882]
    np.testing.assert_allclose(small[7:14, 100, 0], pillow, atol=0.001)
    np.testing.assert_allclose(small[100, 10], (1, 0, 0), atol=0.01)
    same = score_anime.pixels(picture(rgb), 512)
    np.testing.assert_allclose(same * 255, rgb, atol=1)


def test_flaws_fit_the_model():
    flaws = np.load(score_anime.HERE / "anime_flaws.npz")
    assert flaws["way"].shape == (768,) and np.isfinite(flaws["way"]).all()
