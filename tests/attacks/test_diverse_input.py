import math

import pytest
import torch

from bulwark.attacks.diverse_input import DiverseInput


def _positive_images(side: int = 32) -> torch.Tensor:
    return 0.1 + 0.9 * torch.rand(4, 3, side, side, generator=torch.Generator().manual_seed(0))


def _apply(ratio: float, seed: int = 0, x: torch.Tensor | None = None) -> torch.Tensor:
    transform = DiverseInput(1.0, ratio, generator=torch.Generator().manual_seed(seed))
    return transform(_positive_images() if x is None else x)


@pytest.mark.parametrize("ratio", [1.1, 1.5])
def test_applied_transform_outputs_floor_of_scaled_side(ratio):
    target = math.floor(32 * ratio)

    assert _apply(ratio).shape == (4, 3, target, target)


def test_applied_transform_zero_pads_at_least_one_row_or_column():
    zero = _apply(1.5) == 0
    empty_rows = zero.all(dim=(1, 3))
    empty_cols = zero.all(dim=(1, 2))

    assert (empty_rows.any(dim=1) | empty_cols.any(dim=1)).all()


def test_one_draw_is_shared_by_the_whole_batch():
    zero = (_apply(1.5) == 0).all(dim=1)

    assert all(torch.equal(zero[0], zero[i]) for i in range(1, 4))


def test_minimal_ratio_places_original_image_at_random_offset():
    x = _positive_images()

    out = _apply(1.04, x=x)

    matches = [
        torch.allclose(out[:, :, oy : oy + 32, ox : ox + 32], x, atol=1e-5)
        for oy in (0, 1)
        for ox in (0, 1)
    ]
    assert any(matches)


def test_probability_zero_returns_input_unchanged():
    x = _positive_images()

    out = DiverseInput(0.0, 1.5, generator=torch.Generator().manual_seed(0))(x)

    torch.testing.assert_close(out, x, rtol=0, atol=0)


def test_same_generator_seed_gives_same_output():
    torch.testing.assert_close(_apply(1.5, seed=3), _apply(1.5, seed=3), rtol=0, atol=0)


def test_transform_is_differentiable():
    x = _positive_images().requires_grad_(True)

    _apply(1.5, x=x).sum().backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0
