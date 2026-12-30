"""Shared, generic fixtures for the test suite."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

type PngWriter = Callable[..., Path]


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded NumPy generator so randomised tests are reproducible."""
    return np.random.default_rng(0)


@pytest.fixture
def write_png(tmp_path: Path) -> PngWriter:
    """Return a helper that writes a small PNG under ``tmp_path`` and returns its absolute path.

    ``size`` is ``(width, height)``. With ``color`` the image is a flat RGB colour; otherwise it is
    uniform noise drawn from ``seed``. ``mode`` converts the image before saving (e.g. ``"L"``).
    The file is always PNG-encoded, whatever its suffix.
    """

    def _write(
        relpath: str | Path,
        size: tuple[int, int] = (16, 16),
        *,
        seed: int = 0,
        color: tuple[int, int, int] | None = None,
        mode: str = "RGB",
    ) -> Path:
        path = tmp_path / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        width, height = size
        if color is None:
            pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
        else:
            pixels = np.empty((height, width, 3), np.uint8)
            pixels[...] = color
        Image.fromarray(pixels, "RGB").convert(mode).save(path, format="PNG")
        return path

    return _write
