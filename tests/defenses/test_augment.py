import numpy as np
import pytest
from PIL import Image

from bulwark.config import AugmentConfig
from bulwark.defenses.augment import RandomDegradation


@pytest.fixture
def image() -> Image.Image:
    pixels = np.random.default_rng(0).integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def _degrade(image, probability, seed):
    degradation = RandomDegradation(AugmentConfig(probability=probability))
    return degradation(image, np.random.default_rng(seed))


@pytest.mark.parametrize("seed", range(5))
def test_output_keeps_input_size(image, seed):
    assert _degrade(image, 1.0, seed).size == image.size


def test_output_is_rgb(image):
    assert _degrade(image, 1.0, 0).mode == "RGB"


def test_same_rng_seed_gives_identical_pixels(image):
    first = np.asarray(_degrade(image, 1.0, 11))
    second = np.asarray(_degrade(image, 1.0, 11))

    np.testing.assert_array_equal(first, second)


def test_different_rng_seeds_give_different_pixels(image):
    first = np.asarray(_degrade(image, 1.0, 11))
    second = np.asarray(_degrade(image, 1.0, 12))

    assert not np.array_equal(first, second)


def test_probability_one_changes_pixels(image):
    assert not np.array_equal(np.asarray(_degrade(image, 1.0, 0)), np.asarray(image))


def test_probability_zero_returns_identical_pixels(image):
    np.testing.assert_array_equal(np.asarray(_degrade(image, 0.0, 0)), np.asarray(image))
