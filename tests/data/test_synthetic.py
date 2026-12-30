from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bulwark.data.dataset import load_canvas
from bulwark.data.manifest import read_manifest
from bulwark.data.synthetic import make_synthetic_dataset


def image_pixels(root: Path) -> dict[str, np.ndarray]:
    pixels = {}
    for path in sorted(root.rglob("*.png")):
        with Image.open(path) as image:
            pixels[path.relative_to(root).as_posix()] = np.asarray(image.convert("RGB"))
    return pixels


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return make_synthetic_dataset(tmp_path / "ds", per_class=3, size=32, seed=0)


def test_returns_manifest_path_inside_root(dataset: Path, tmp_path: Path) -> None:
    assert dataset == tmp_path / "ds" / "manifest.csv"
    assert dataset.is_file()


def test_writes_per_class_pngs_in_real_and_fake(dataset: Path) -> None:
    root = dataset.parent
    assert len(list((root / "real").glob("*.png"))) == 3
    assert len(list((root / "fake").glob("*.png"))) == 3


def test_images_are_rgb_squares_of_the_requested_size(dataset: Path) -> None:
    for path in dataset.parent.rglob("*.png"):
        with Image.open(path) as image:
            assert image.size == (32, 32)
            assert image.mode == "RGB"


def test_manifest_is_readable_and_labels_follow_directories(dataset: Path) -> None:
    rows = read_manifest(dataset)
    assert len(rows) == 6
    assert sorted(row.path for row in rows if row.label == 0) == sorted(
        f"real/{p.name}" for p in (dataset.parent / "real").glob("*.png")
    )
    assert sorted(row.path for row in rows if row.label == 1) == sorted(
        f"fake/{p.name}" for p in (dataset.parent / "fake").glob("*.png")
    )


def test_manifest_paths_resolve_relative_to_manifest_directory(dataset: Path) -> None:
    for row in read_manifest(dataset):
        assert load_canvas(dataset.parent / row.path, 32).shape == (3, 32, 32)


def test_is_deterministic_in_seed(tmp_path: Path) -> None:
    first = make_synthetic_dataset(tmp_path / "a", per_class=2, size=16, seed=5)
    second = make_synthetic_dataset(tmp_path / "b", per_class=2, size=16, seed=5)
    first_pixels, second_pixels = image_pixels(first.parent), image_pixels(second.parent)
    assert first_pixels.keys() == second_pixels.keys()
    assert all(np.array_equal(first_pixels[k], second_pixels[k]) for k in first_pixels)
    assert read_manifest(first) == read_manifest(second)


def test_different_seeds_give_different_images(tmp_path: Path) -> None:
    first = image_pixels(
        make_synthetic_dataset(tmp_path / "a", per_class=2, size=16, seed=1).parent
    )
    second = image_pixels(
        make_synthetic_dataset(tmp_path / "b", per_class=2, size=16, seed=2).parent
    )
    pairs = zip(first.values(), second.values(), strict=True)
    assert any(not np.array_equal(a, b) for a, b in pairs)


def test_real_images_are_not_flat(dataset: Path) -> None:
    for path in (dataset.parent / "real").glob("*.png"):
        with Image.open(path) as image:
            assert np.asarray(image).std() > 0
