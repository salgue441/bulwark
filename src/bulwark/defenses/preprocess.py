"""Input preprocessing as a defense, with straight-through (BPDA) gradients for adaptive attacks.

JPEG and similar operations have no useful gradient. :func:`straight_through` forwards the real
operation and backpropagates the identity, which is the standard adaptive attack on such
defenses; per-call seeds make a randomised chain behave like expectation over transformation.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from bulwark.processing import Op, process_batch
from bulwark.seeding import derive_seed


def straight_through(x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Apply ``fn`` in the forward pass and the identity in the backward pass.

    Args:
        x: Input tensor.
        fn: Any function of ``x`` returning a tensor of the same shape; it need not be
            differentiable.

    Returns:
        A tensor equal to ``fn(x)`` whose gradient with respect to ``x`` is the identity.

    Raises:
        ValueError: If ``fn(x)`` changes the shape.
    """
    value = fn(x.detach())
    if value.shape != x.shape:
        raise ValueError(f"straight_through needs equal shapes, got {value.shape} from {x.shape}")
    return x + (value - x).detach()


class PreprocessedDetector(nn.Module):
    """A detector behind a processing chain, differentiable through BPDA.

    Each forward call processes a detached copy of the batch with :func:`process_batch`, resizes
    the result back to the input size (bilinear) and feeds the detector through
    :func:`straight_through`. Image ``i`` of the ``n``-th call uses ``derive_seed(seed, n, i)``.

    Attributes:
        detector: The wrapped detector.
        chain: The preprocessing.
        seed: Base seed of the per-image processing seeds.
    """

    def __init__(self, detector: nn.Module, chain: Op, seed: int) -> None:
        """Wrap a detector.

        Args:
            detector: Maps ``[B, 3, H, W]`` images to ``[B]`` logits.
            chain: Processing applied to every image before scoring.
            seed: Base seed of the per-image processing seeds.
        """
        super().__init__()
        self.detector = detector
        self.chain = chain
        self.seed = seed
        self._calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preprocess and score a batch.

        Args:
            x: ``[B, 3, H, W]`` float images in ``[0, 1]``.

        Returns:
            ``[B]`` logits of the detector on the preprocessed images.
        """
        seeds = [derive_seed(self.seed, self._calls, index) for index in range(x.shape[0])]
        self._calls += 1

        def preprocess(images: torch.Tensor) -> torch.Tensor:
            processed = process_batch(images, self.chain, seeds).to(images.device, images.dtype)
            if processed.shape[-2:] != images.shape[-2:]:
                processed = F.interpolate(
                    processed, size=images.shape[-2:], mode="bilinear", align_corners=False
                )
            return processed

        logits: torch.Tensor = self.detector(straight_through(x, preprocess))
        return logits
