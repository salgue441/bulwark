from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from bulwark.config import BlurOp, JpegOp, NoiseOp, ResizeOp
from bulwark.processing import (
    Chain,
    build_op,
    process_batch,
    register_op,
    to_pil,
    to_tensor,
)


def noise_image(width: int, height: int, seed: int = 0) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return Image.fromarray(pixels, "RGB")


def flat_image(width: int, height: int, value: int) -> Image.Image:
    return Image.new("RGB", (width, height), (value, value, value))


def pixels(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.int16)


# --- tensor conversion ------------------------------------------------------------------------


def test_to_tensor_gives_float_chw_in_unit_range() -> None:
    tensor = to_tensor(noise_image(5, 4))
    assert tensor.shape == (3, 4, 5)
    assert tensor.dtype == torch.float32
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0


def test_to_tensor_scales_8_bit_values() -> None:
    tensor = to_tensor(Image.new("RGB", (2, 2), (0, 51, 255)))
    assert torch.allclose(tensor[:, 0, 0], torch.tensor([0.0, 0.2, 1.0]))


def test_to_pil_gives_rgb_image_of_matching_size() -> None:
    image = to_pil(torch.rand(3, 4, 5))
    assert image.mode == "RGB"
    assert image.size == (5, 4)


def test_to_pil_inverts_to_tensor_exactly() -> None:
    image = noise_image(6, 3)
    assert np.array_equal(pixels(to_pil(to_tensor(image))), pixels(image))


def test_to_pil_rounds_to_nearest() -> None:
    tensor = torch.empty(3, 1, 2)
    tensor[:, 0, 0] = 10.4 / 255
    tensor[:, 0, 1] = 10.6 / 255
    out = pixels(to_pil(tensor))
    assert out[0, 0].tolist() == [10, 10, 10]
    assert out[0, 1].tolist() == [11, 11, 11]


# --- registry ---------------------------------------------------------------------------------


def test_build_op_returns_a_callable_for_each_builtin_spec(rng: np.random.Generator) -> None:
    for spec in (ResizeOp(scale=0.5), JpegOp(quality=50), BlurOp(sigma=1.0), NoiseOp(std=0.01)):
        out = build_op(spec)(noise_image(8, 8), rng)
        assert isinstance(out, Image.Image)


def test_build_op_raises_key_error_for_unknown_name() -> None:
    with pytest.raises(KeyError):
        build_op(SimpleNamespace(op="no-such-op"))


def test_register_op_makes_a_new_op_buildable(rng: np.random.Generator) -> None:
    @register_op("test-mirror")
    def make_mirror(spec: object) -> object:
        def mirror(image: Image.Image, rng: np.random.Generator) -> Image.Image:
            return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        return mirror

    image = noise_image(4, 3)
    out = build_op(SimpleNamespace(op="test-mirror"))(image, rng)
    assert np.array_equal(pixels(out), pixels(image)[:, ::-1])


# --- resize -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "scale", "expected"),
    [
        ((100, 60), 0.75, (75, 45)),
        ((10, 7), 0.33, (3, 2)),
        ((64, 64), 1.0, (64, 64)),
        ((3, 3), 0.1, (1, 1)),
    ],
)
def test_resize_output_size_rule(
    size: tuple[int, int],
    scale: float,
    expected: tuple[int, int],
    rng: np.random.Generator,
) -> None:
    out = build_op(ResizeOp(scale=scale))(noise_image(*size), rng)
    assert out.size == expected


def test_resize_uses_bilinear_resampling(rng: np.random.Generator) -> None:
    image = noise_image(40, 20)
    out = build_op(ResizeOp(scale=0.5))(image, rng)
    expected = image.resize((20, 10), Image.Resampling.BILINEAR)
    assert np.array_equal(pixels(out), pixels(expected))


# --- jpeg -------------------------------------------------------------------------------------


def test_jpeg_keeps_size_and_returns_rgb(rng: np.random.Generator) -> None:
    out = build_op(JpegOp(quality=20))(noise_image(33, 17), rng)
    assert out.size == (33, 17)
    assert out.mode == "RGB"


def test_jpeg_changes_pixels(rng: np.random.Generator) -> None:
    image = noise_image(32, 32)
    out = build_op(JpegOp(quality=10))(image, rng)
    assert not np.array_equal(pixels(out), pixels(image))


def test_jpeg_lower_quality_loses_more(rng: np.random.Generator) -> None:
    image = noise_image(32, 32)
    low = build_op(JpegOp(quality=10))(image, rng)
    high = build_op(JpegOp(quality=95))(image, rng)
    low_error = np.abs(pixels(low) - pixels(image)).mean()
    high_error = np.abs(pixels(high) - pixels(image)).mean()
    assert low_error > high_error


# --- blur -------------------------------------------------------------------------------------


def test_blur_matches_pillow_gaussian_blur(rng: np.random.Generator) -> None:
    image = noise_image(24, 16)
    out = build_op(BlurOp(sigma=1.5))(image, rng)
    expected = image.filter(ImageFilter.GaussianBlur(1.5))
    assert np.array_equal(pixels(out), pixels(expected))


# --- noise ------------------------------------------------------------------------------------


def test_noise_is_deterministic_given_rng_seed() -> None:
    op = build_op(NoiseOp(std=0.05))
    image = flat_image(16, 16, 128)
    first = op(image, np.random.default_rng(42))
    second = op(image, np.random.default_rng(42))
    assert np.array_equal(pixels(first), pixels(second))


def test_noise_differs_between_rng_seeds() -> None:
    op = build_op(NoiseOp(std=0.05))
    image = flat_image(16, 16, 128)
    first = op(image, np.random.default_rng(1))
    second = op(image, np.random.default_rng(2))
    assert not np.array_equal(pixels(first), pixels(second))


def test_noise_with_zero_std_is_identity(rng: np.random.Generator) -> None:
    image = noise_image(8, 8)
    out = build_op(NoiseOp(std=0.0))(image, rng)
    assert np.array_equal(pixels(out), pixels(image))


def test_noise_std_is_on_unit_scale(rng: np.random.Generator) -> None:
    image = flat_image(64, 64, 128)
    out = build_op(NoiseOp(std=0.05))(image, rng)
    diff = pixels(out) - pixels(image)
    assert abs(diff.mean()) < 1.0
    assert 0.05 * 255 * 0.85 < diff.std() < 0.05 * 255 * 1.15


def test_noise_clips_to_8_bit_range(rng: np.random.Generator) -> None:
    out = build_op(NoiseOp(std=0.5))(flat_image(32, 32, 255), rng)
    # Roughly half the draws are positive; clipped, they stay at 255 instead of wrapping around.
    assert (pixels(out) == 255).mean() > 0.4


# --- Chain ------------------------------------------------------------------------------------


def test_empty_chain_is_identity(rng: np.random.Generator) -> None:
    image = noise_image(9, 7)
    assert np.array_equal(pixels(Chain([])(image, rng)), pixels(image))


def test_chain_applies_ops_in_order(rng: np.random.Generator) -> None:
    calls: list[str] = []

    def recorder(name: str) -> Callable[[Image.Image, np.random.Generator], Image.Image]:
        def op(image: Image.Image, rng: np.random.Generator) -> Image.Image:
            calls.append(name)
            return image

        return op

    Chain([recorder("first"), recorder("second"), recorder("third")])(noise_image(4, 4), rng)
    assert calls == ["first", "second", "third"]


def test_chain_feeds_each_op_the_previous_output(rng: np.random.Generator) -> None:
    def crop_left_column(image: Image.Image, rng: np.random.Generator) -> Image.Image:
        return image.crop((1, 0, image.width, image.height))

    out = Chain([crop_left_column, crop_left_column])(noise_image(10, 4), rng)
    assert out.size == (8, 4)


def test_chain_from_specs_builds_registered_ops(rng: np.random.Generator) -> None:
    chain = Chain.from_specs([ResizeOp(scale=0.5), JpegOp(quality=50)])
    out = chain(noise_image(40, 20), rng)
    assert out.size == (20, 10)
    assert out.mode == "RGB"


def test_chain_from_empty_specs_is_identity(rng: np.random.Generator) -> None:
    image = noise_image(5, 5)
    assert np.array_equal(pixels(Chain.from_specs([])(image, rng)), pixels(image))


# --- process_batch ----------------------------------------------------------------------------


def test_process_batch_rejects_seed_count_mismatch() -> None:
    with pytest.raises(ValueError):
        process_batch(torch.rand(3, 3, 8, 8), Chain([]), [0, 1])


def test_process_batch_quantises_even_with_empty_chain() -> None:
    images = torch.rand(2, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    out = process_batch(images, Chain([]), [0, 1])
    expected = torch.round(images * 255) / 255
    assert torch.allclose(out, expected, atol=1e-6)
    assert not torch.equal(out, images)


def test_process_batch_returns_float32_batch() -> None:
    out = process_batch(torch.rand(2, 3, 8, 8), Chain([]), [0, 1])
    assert out.dtype == torch.float32
    assert out.shape == (2, 3, 8, 8)


def test_process_batch_follows_chain_output_size() -> None:
    out = process_batch(torch.rand(2, 3, 20, 40), Chain.from_specs([ResizeOp(scale=0.5)]), [0, 1])
    assert out.shape == (2, 3, 10, 20)


def test_process_batch_uses_default_rng_of_each_seed() -> None:
    images = torch.rand(2, 3, 8, 8, generator=torch.Generator().manual_seed(1))
    chain = Chain.from_specs([NoiseOp(std=0.05)])
    seeds = [11, 22]
    out = process_batch(images, chain, seeds)
    for i, seed in enumerate(seeds):
        expected = to_tensor(chain(to_pil(images[i]), np.random.default_rng(seed)))
        assert torch.allclose(out[i], expected, atol=1e-6)


def test_process_batch_same_seed_same_result_for_identical_images() -> None:
    image = torch.full((1, 3, 8, 8), 0.5)
    images = image.repeat(2, 1, 1, 1)
    out = process_batch(images, Chain.from_specs([NoiseOp(std=0.05)]), [5, 5])
    assert torch.equal(out[0], out[1])


def test_process_batch_different_seeds_differ_for_identical_images() -> None:
    images = torch.full((2, 3, 8, 8), 0.5)
    out = process_batch(images, Chain.from_specs([NoiseOp(std=0.05)]), [5, 6])
    assert not torch.equal(out[0], out[1])


def test_process_batch_is_deterministic() -> None:
    images = torch.rand(2, 3, 8, 8, generator=torch.Generator().manual_seed(2))
    chain = Chain.from_specs([NoiseOp(std=0.05), JpegOp(quality=50)])
    assert torch.equal(process_batch(images, chain, [3, 4]), process_batch(images, chain, [3, 4]))
