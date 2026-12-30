from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from bulwark.data.dataset import ImageDataset, load_canvas
from bulwark.data.manifest import ManifestRow

type PngWriter = Callable[..., Path]


def source_pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def as_uint8_hwc(tensor: torch.Tensor) -> np.ndarray:
    return torch.round(tensor * 255).to(torch.uint8).permute(1, 2, 0).numpy()


# --- load_canvas ------------------------------------------------------------------------------


def test_load_canvas_returns_float_rgb_canvas(write_png: PngWriter) -> None:
    canvas = load_canvas(write_png("a.png", (40, 30)), 16)
    assert canvas.shape == (3, 16, 16)
    assert canvas.dtype == torch.float32
    assert float(canvas.min()) >= 0.0
    assert float(canvas.max()) <= 1.0


def test_load_canvas_centre_crops_without_resampling(write_png: PngWriter) -> None:
    # 40 x 30 source, 16 px canvas: the centre crop starts at x = 12, y = 7.
    path = write_png("a.png", (40, 30), seed=3)
    canvas = load_canvas(path, 16)
    assert np.array_equal(as_uint8_hwc(canvas), source_pixels(path)[7:23, 12:28])


def test_load_canvas_crops_portrait_images_at_centre(write_png: PngWriter) -> None:
    path = write_png("tall.png", (20, 48), seed=4)
    canvas = load_canvas(path, 20)
    assert np.array_equal(as_uint8_hwc(canvas), source_pixels(path)[14:34, :])


def test_load_canvas_keeps_exact_size_image_unchanged(write_png: PngWriter) -> None:
    path = write_png("a.png", (16, 16), seed=5)
    assert np.array_equal(as_uint8_hwc(load_canvas(path, 16)), source_pixels(path))


def test_load_canvas_upscales_small_images(write_png: PngWriter) -> None:
    canvas = load_canvas(write_png("small.png", (8, 12), seed=6), 16)
    assert canvas.shape == (3, 16, 16)


def test_load_canvas_upscaling_preserves_flat_colour(write_png: PngWriter) -> None:
    path = write_png("small.png", (6, 10), color=(200, 100, 50))
    canvas = load_canvas(path, 16)
    expected = torch.tensor([200, 100, 50], dtype=torch.float32).view(3, 1, 1) / 255
    assert torch.allclose(canvas, expected.expand(3, 16, 16), atol=1.5 / 255)


def test_load_canvas_upscales_when_only_one_side_is_small(write_png: PngWriter) -> None:
    canvas = load_canvas(write_png("wide.png", (64, 8), seed=7), 16)
    assert canvas.shape == (3, 16, 16)


def test_load_canvas_converts_grayscale_to_rgb(write_png: PngWriter) -> None:
    canvas = load_canvas(write_png("gray.png", (16, 16), mode="L"), 16)
    assert canvas.shape == (3, 16, 16)
    assert torch.equal(canvas[0], canvas[1])
    assert torch.equal(canvas[1], canvas[2])


def test_load_canvas_converts_rgba_to_rgb(write_png: PngWriter) -> None:
    canvas = load_canvas(write_png("alpha.png", (16, 16), mode="RGBA"), 16)
    assert canvas.shape == (3, 16, 16)


# --- ImageDataset -----------------------------------------------------------------------------


@pytest.fixture
def dataset_rows(write_png: PngWriter, tmp_path: Path) -> list[ManifestRow]:
    write_png("real/a.png", (20, 20), seed=1)
    write_png("fake/b.png", (24, 18), seed=2)
    return [
        ManifestRow(path="real/a.png", label=0, source="s", generator="none"),
        ManifestRow(path="fake/b.png", label=1, source="s", generator="g"),
    ]


def test_image_dataset_length_matches_rows(dataset_rows: list[ManifestRow], tmp_path: Path) -> None:
    assert len(ImageDataset(dataset_rows, tmp_path, 16)) == 2


def test_image_dataset_item_is_image_label_index(
    dataset_rows: list[ManifestRow], tmp_path: Path
) -> None:
    dataset = ImageDataset(dataset_rows, tmp_path, 16)
    for i, row in enumerate(dataset_rows):
        image, label, index = dataset[i]
        assert image.shape == (3, 16, 16)
        assert int(label) == row.label
        assert index == i


def test_image_dataset_loads_canvas_relative_to_root(
    dataset_rows: list[ManifestRow], tmp_path: Path
) -> None:
    image, _, _ = ImageDataset(dataset_rows, tmp_path, 16)[1]
    assert torch.equal(image, load_canvas(tmp_path / "fake" / "b.png", 16))
