"""Diverse inputs (DI): random resize-and-pad, which improves the transfer of adversarial images."""

import math

import torch
import torch.nn.functional as F


class DiverseInput:
    """Randomly enlarge a square batch and zero-pad it at a random offset.

    With probability ``probability`` the batch of side ``s`` is resized to a random side in
    ``[s, floor(s * resize_ratio))`` and zero-padded to ``floor(s * resize_ratio)``; otherwise it
    is returned unchanged. One draw serves the whole batch. Differentiable.
    """

    def __init__(
        self,
        probability: float,
        resize_ratio: float,
        generator: torch.Generator | None = None,
    ) -> None:
        """Configure the transform.

        Args:
            probability: Chance of transforming a batch, in ``[0, 1]``.
            resize_ratio: Ratio of the padded side to the input side, above 1.
            generator: Source of the random draws.
        """
        self.probability = probability
        self.resize_ratio = resize_ratio
        self.generator = generator

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Transform a batch.

        Args:
            x: ``[B, 3, s, s]`` images.

        Returns:
            The transformed ``[B, 3, floor(s * resize_ratio), floor(s * resize_ratio)]`` batch,
            or ``x`` itself when the transform is not drawn.
        """
        if self._uniform() >= self.probability:
            return x
        side = x.shape[-1]
        padded = math.floor(side * self.resize_ratio)
        # A ratio too small to gain a pixel degenerates to a plain copy instead of failing.
        resized = self._integer(side, max(padded, side + 1))
        margin = padded - resized
        top = self._integer(0, margin + 1)
        left = self._integer(0, margin + 1)
        scaled = F.interpolate(x, size=(resized, resized), mode="bilinear", align_corners=False)
        return F.pad(scaled, (left, margin - left, top, margin - top))

    def _uniform(self) -> float:
        return float(torch.rand(1, generator=self.generator).item())

    def _integer(self, low: int, high: int) -> int:
        return int(torch.randint(low, high, (1,), generator=self.generator).item())
