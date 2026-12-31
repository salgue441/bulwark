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


# --- load_canvas with resize_side (UnivFD's evaluation transform) ------------------------------


def _write_horizontal_gradient(path: Path, width: int, height: int) -> Path:
    # Red rises by 3 per column, so any column's colour names the source x it came from.
    pixels = np.zeros((height, width, 3), np.uint8)
    pixels[..., 0] = (3 * np.arange(width, dtype=np.int64)).astype(np.uint8)[None, :]
    pixels[..., 1] = 100
    pixels[..., 2] = 40
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, "RGB").save(path, format="PNG")
    return path


def test_load_canvas_with_resize_side_returns_canvas_shape(write_png: PngWriter) -> None:
    canvas = load_canvas(write_png("wide.png", (80, 20), seed=1), 20, resize_side=40)
    assert canvas.shape == (3, 20, 20)
    assert canvas.dtype == torch.float32


def test_load_canvas_with_resize_side_squashes_then_crops_the_middle(tmp_path: Path) -> None:
    # 80 x 20 squashed to 40 x 40 (aspect not kept), then the centre 20 x 20 crop covers the
    # middle 20/40 of the source width: source x in [20, 60), two source columns per output one.
    path = _write_horizontal_gradient(tmp_path / "gradient.png", 80, 20)

    pixels = as_uint8_hwc(load_canvas(path, 20, resize_side=40)).astype(np.float64)

    # Output column j samples the source centre x = 2 * (10 + j) + 0.5; the gradient is linear,
    # so bilinear resampling reproduces 3 * x there.
    expected_red = 3.0 * (2.0 * (10 + np.arange(20)) + 0.5)
    assert np.allclose(pixels[..., 0], expected_red[None, :], atol=1.5)
    assert np.allclose(pixels[..., 1], 100, atol=1.0)
    assert np.allclose(pixels[..., 2], 40, atol=1.0)


def test_load_canvas_with_resize_side_centre_column_matches_source_centre(tmp_path: Path) -> None:
    path = _write_horizontal_gradient(tmp_path / "gradient.png", 80, 20)
    source = source_pixels(path).astype(np.float64)

    pixels = as_uint8_hwc(load_canvas(path, 20, resize_side=40)).astype(np.float64)

    centre_source = source[:, 39:41, 0].mean()
    centre_canvas = pixels[:, 9:11, 0].mean()
    assert centre_canvas == pytest.approx(centre_source, abs=1.5)


def test_load_canvas_with_resize_side_matches_pil_resize_then_centre_crop(
    write_png: PngWriter,
) -> None:
    path = write_png("wide.png", (60, 36), seed=9)
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    expected = np.asarray(resized.crop((8, 8, 24, 24)), np.float64)

    pixels = as_uint8_hwc(load_canvas(path, 16, resize_side=32)).astype(np.float64)

    # Antialiased bilinear in torch and in PIL agree to within a few grey levels.
    assert np.abs(pixels - expected).mean() < 2.0
    assert np.abs(pixels - expected).max() <= 16.0


def test_load_canvas_without_resize_side_is_the_native_centre_crop(write_png: PngWriter) -> None:
    path = write_png("a.png", (40, 30), seed=3)
    assert torch.equal(load_canvas(path, 16, resize_side=None), load_canvas(path, 16))
    assert np.array_equal(
        as_uint8_hwc(load_canvas(path, 16, resize_side=None)), source_pixels(path)[7:23, 12:28]
    )


def test_load_canvas_with_resize_side_differs_from_native_crop(write_png: PngWriter) -> None:
    path = write_png("a.png", (40, 30), seed=3)
    assert not torch.equal(load_canvas(path, 16, resize_side=24), load_canvas(path, 16))


def test_image_dataset_passes_resize_side_to_load_canvas(
    dataset_rows: list[ManifestRow], tmp_path: Path
) -> None:
    dataset = ImageDataset(dataset_rows, tmp_path, 16, resize_side=20)
    image, _, _ = dataset[1]
    expected = load_canvas(tmp_path / "fake" / "b.png", 16, resize_side=20)
    assert torch.equal(image, expected)
    assert not torch.equal(image, load_canvas(tmp_path / "fake" / "b.png", 16))


# --- ImageDataset with source_transform ---------------------------------------------------------


def test_image_dataset_source_transform_sees_full_resolution_image_and_index(
    write_png: PngWriter, tmp_path: Path
) -> None:
    write_png("a.png", (60, 40), seed=11)
    write_png("b.png", (60, 40), seed=12)
    rows = [
        ManifestRow(path="a.png", label=0, source="s", generator="none"),
        ManifestRow(path="b.png", label=1, source="s", generator="g"),
    ]
    seen: list[tuple[tuple[int, int], str, int]] = []

    def record(image: Image.Image, index: int) -> Image.Image:
        seen.append((image.size, image.mode, index))
        return image

    dataset = ImageDataset(rows, tmp_path, 20, source_transform=record)
    dataset[1]
    dataset[0]

    assert seen == [((60, 40), "RGB", 1), ((60, 40), "RGB", 0)]


def test_image_dataset_crops_the_source_transform_output(
    dataset_rows: list[ManifestRow], tmp_path: Path
) -> None:
    def paint(image: Image.Image, index: int) -> Image.Image:
        return Image.new("RGB", image.size, (30, 140, 220))

    image, _, _ = ImageDataset(dataset_rows, tmp_path, 16, source_transform=paint)[1]

    expected = torch.tensor([30, 140, 220], dtype=torch.float32).view(3, 1, 1) / 255
    assert torch.equal(image, expected.expand(3, 16, 16))


def test_image_dataset_cuts_the_canvas_after_the_source_transform(
    write_png: PngWriter, tmp_path: Path
) -> None:
    # A 41 px width puts the crop one column off-centre, so mirroring before the crop selects
    # different source columns than mirroring the canvas would.
    path = write_png("a.png", (41, 30), seed=13)
    rows = [ManifestRow(path="a.png", label=0, source="s", generator="none")]

    def mirror(image: Image.Image, index: int) -> Image.Image:
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    image, _, _ = ImageDataset(rows, tmp_path, 16, source_transform=mirror)[0]

    pixels = as_uint8_hwc(image)
    assert np.array_equal(pixels, source_pixels(path)[:, ::-1][7:23, 12:28])
    assert not np.array_equal(pixels, source_pixels(path)[7:23, 12:28][:, ::-1])


def test_image_dataset_source_transform_none_is_the_plain_canvas(
    dataset_rows: list[ManifestRow], tmp_path: Path
) -> None:
    dataset = ImageDataset(dataset_rows, tmp_path, 16, source_transform=None)
    for i, row in enumerate(dataset_rows):
        image, _, _ = dataset[i]
        assert torch.equal(image, load_canvas(tmp_path / row.path, 16))
