import pytest
import torch

from bulwark.config import JpegOp, NoiseOp, ResizeOp
from bulwark.defenses.preprocess import PreprocessedDetector, straight_through
from bulwark.models.backbones import TinyBackbone
from bulwark.models.base import Detector
from bulwark.processing import Chain, process_batch


@pytest.fixture
def detector():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return Detector(TinyBackbone()).eval()


@pytest.fixture
def images():
    return torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def _quantise(t: torch.Tensor) -> torch.Tensor:
    return torch.round(t * 255) / 255


# straight_through


def test_straight_through_forward_value_is_fn_of_x(images):
    torch.testing.assert_close(straight_through(images, _quantise), _quantise(images))


def test_straight_through_gradient_is_identity(images):
    x = images.clone().requires_grad_(True)
    upstream = torch.rand(images.shape, generator=torch.Generator().manual_seed(1))

    (straight_through(x, lambda t: t**2) * upstream).sum().backward()

    torch.testing.assert_close(x.grad, upstream)


def test_straight_through_passes_gradient_through_non_differentiable_fn(images):
    x = images.clone().requires_grad_(True)

    straight_through(x, _quantise).sum().backward()

    torch.testing.assert_close(x.grad, torch.ones_like(images))


# PreprocessedDetector


def _jpeg_chain() -> Chain:
    return Chain.from_specs([JpegOp(op="jpeg", quality=30)])


def _noise_chain() -> Chain:
    return Chain.from_specs([NoiseOp(op="noise", std=0.1)])


def test_forward_matches_detector_on_processed_input(detector, images):
    defended = PreprocessedDetector(detector, _jpeg_chain(), seed=0)

    with torch.no_grad():
        expected = detector(process_batch(images, _jpeg_chain(), [0] * 4))
        torch.testing.assert_close(defended(images), expected, atol=1e-5, rtol=1e-5)


def test_forward_differs_from_undefended_detector(detector, images):
    defended = PreprocessedDetector(detector, _jpeg_chain(), seed=0)

    with torch.no_grad():
        assert not torch.allclose(defended(images), detector(images))


def test_gradient_reaches_input(detector, images):
    defended = PreprocessedDetector(detector, _jpeg_chain(), seed=0)
    x = images.clone().requires_grad_(True)

    defended(x).sum().backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0


def test_gradient_is_detector_gradient_at_processed_input(detector, images):
    defended = PreprocessedDetector(detector, _jpeg_chain(), seed=0)
    x = images.clone().requires_grad_(True)
    processed = process_batch(images, _jpeg_chain(), [0] * 4).requires_grad_(True)

    defended(x).sum().backward()
    detector(processed).sum().backward()

    torch.testing.assert_close(x.grad, processed.grad, atol=1e-5, rtol=1e-4)


def test_resizing_chain_is_resized_back_to_input_size(detector, images):
    chain = Chain.from_specs([ResizeOp(op="resize", scale=0.5)])
    defended = PreprocessedDetector(detector, chain, seed=0)
    x = images.clone().requires_grad_(True)

    logits = defended(x)
    logits.sum().backward()

    assert logits.shape == (4,)
    assert x.grad is not None
    assert x.grad.shape == x.shape


def test_successive_calls_use_different_seeds(detector, images):
    defended = PreprocessedDetector(detector, _noise_chain(), seed=0)

    with torch.no_grad():
        first, second = defended(images), defended(images)

    assert not torch.equal(first, second)


def test_same_seed_reproduces_first_call(detector, images):
    with torch.no_grad():
        first = PreprocessedDetector(detector, _noise_chain(), seed=3)(images)
        second = PreprocessedDetector(detector, _noise_chain(), seed=3)(images)

    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_different_seeds_give_different_noise(detector, images):
    with torch.no_grad():
        first = PreprocessedDetector(detector, _noise_chain(), seed=3)(images)
        second = PreprocessedDetector(detector, _noise_chain(), seed=4)(images)

    assert not torch.equal(first, second)


def test_images_in_a_batch_get_different_seeds(detector, images):
    repeated = images[:1].repeat(4, 1, 1, 1)
    defended = PreprocessedDetector(detector, _noise_chain(), seed=0)

    with torch.no_grad():
        logits = defended(repeated)

    assert len(set(logits.tolist())) == 4


def test_straight_through_rejects_shape_change(images):
    with pytest.raises(ValueError):
        straight_through(images, lambda x: x.mean(dim=(2, 3), keepdim=True))
