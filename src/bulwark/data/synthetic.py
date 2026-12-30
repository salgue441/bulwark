"""A tiny offline dataset for smoke runs and tests.

Real images are noise-textured; generated images are smooth with a periodic pattern of the kind
upsampling layers leave behind. The classes differ in high-frequency content, so a linear probe
on any reasonable features separates them, which is all a smoke run needs.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from bulwark.data.manifest import ManifestRow, write_manifest

SYNTHETIC_SOURCE = "synthetic"
"""Source stamped on every synthetic manifest row."""

_REAL_NOISE_STD = 0.15
_FAKE_LOW_RES_FACTOR = 8
_FAKE_PATTERN_AMPLITUDE = 0.06


def _to_image(pixels: npt.NDArray[np.float64]) -> Image.Image:
    return Image.fromarray(np.round(np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8))


def _real_image(rng: np.random.Generator, size: int) -> Image.Image:
    base = rng.uniform(0.25, 0.75, 3)
    return _to_image(base + rng.normal(0.0, _REAL_NOISE_STD, (size, size, 3)))


def _fake_image(rng: np.random.Generator, size: int) -> Image.Image:
    low_side = max(2, size // _FAKE_LOW_RES_FACTOR)
    low = _to_image(rng.uniform(0.2, 0.8, (low_side, low_side, 3)))
    smooth = np.asarray(low.resize((size, size), Image.Resampling.BICUBIC), np.float64) / 255.0
    # A stride-2 grid, the fingerprint left by transposed-convolution upsampling.
    grid = np.zeros((size, size, 1))
    grid[::2, ::2] = _FAKE_PATTERN_AMPLITUDE
    return _to_image(smooth + grid)


def make_synthetic_dataset(root: Path, *, per_class: int, size: int, seed: int) -> Path:
    """Write the synthetic dataset and its manifest.

    Args:
        root: Output directory; ``real/``, ``fake/`` and ``manifest.csv`` are written inside.
        per_class: Images per class.
        size: Side of the square RGB images.
        seed: Seed; equal seeds give identical files.

    Returns:
        Path of the manifest.
    """
    rng = np.random.default_rng(seed)
    rows: list[ManifestRow] = []
    for label, kind, generator, make in (
        (0, "real", "none", _real_image),
        (1, "fake", SYNTHETIC_SOURCE, _fake_image),
    ):
        (root / kind).mkdir(parents=True, exist_ok=True)
        for index in range(per_class):
            relpath = f"{kind}/{index:05d}.png"
            make(rng, size).save(root / relpath, format="PNG")
            rows.append(ManifestRow(relpath, label, SYNTHETIC_SOURCE, generator))
    manifest = root / "manifest.csv"
    write_manifest(sorted(rows, key=lambda row: row.path), manifest)
    return manifest
