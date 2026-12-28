import pytest

from animanim import Config, Scene


@pytest.fixture
def config(tmp_path):
    return Config(160, 90, fps=24, media_dir=tmp_path)


@pytest.fixture
def scene(config):
    """A scene to call ``play`` on directly. With no writer, it only advances time."""
    return Scene(config)
