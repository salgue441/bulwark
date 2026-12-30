"""The single detector shape: resize, normalise, backbone, linear head.

Every detector in bulwark takes ``[B, 3, H, W]`` float images in ``[0, 1]`` and returns one logit
per image (positive means generated). Normalisation lives inside the model so attacks and
projections work in pixel space whatever the backbone.
"""

from collections.abc import Iterator
from typing import Protocol, Self

import torch
import torch.nn.functional as F
from torch import nn

type RGB = tuple[float, float, float]
"""A per-channel triple in RGB order."""


class Backbone(Protocol):
    """A feature extractor usable by :class:`Detector`.

    Implementations must be ``nn.Module`` instances so the detector registers their parameters.

    Attributes:
        feature_dim: Length of the feature vector returned per image.
        input_size: Square side the backbone expects; mutable so configs can override it.
        mean: Per-channel normalisation mean.
        std: Per-channel normalisation standard deviation.
        training: Whether the module is in training mode.
    """

    feature_dim: int
    input_size: int
    mean: RGB
    std: RGB
    training: bool

    def __call__(self, normalised: torch.Tensor, /) -> torch.Tensor:
        """Map normalised ``[B, 3, input_size, input_size]`` images to ``[B, feature_dim]``."""
        ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        """Iterate over the backbone's parameters."""
        ...

    def eval(self) -> Self:
        """Put the backbone in evaluation mode and return it."""
        ...


class Detector(nn.Module):
    """Resize, normalise, extract features and apply a linear head.

    Differentiable end to end with respect to the input.

    Attributes:
        backbone: The feature extractor.
        head: Maps ``[B, feature_dim]`` features to ``[B, 1]`` logits.
    """

    backbone: Backbone
    head: nn.Module

    def __init__(self, backbone: Backbone, head: nn.Module | None = None) -> None:
        """Build a detector.

        Args:
            backbone: Feature extractor; must be an ``nn.Module``.
            head: Head over the features; defaults to ``nn.Linear(feature_dim, 1)``.
        """
        super().__init__()
        self.backbone = backbone
        self.head = head if head is not None else nn.Linear(backbone.feature_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score a batch of images.

        Args:
            x: ``[B, 3, H, W]`` float images in ``[0, 1]``.

        Returns:
            ``[B]`` logits, positive meaning generated.
        """
        resized = self._resize(x)
        mean = torch.tensor(self.backbone.mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(self.backbone.std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        features = self.backbone((resized - mean) / std)
        logits: torch.Tensor = self.head(features)
        return logits.squeeze(-1)

    def _resize(self, x: torch.Tensor) -> torch.Tensor:
        side = self.backbone.input_size
        height, width = x.shape[-2:]
        if (height, width) == (side, side):
            return x
        # Antialiasing only matters when shrinking; enlarging stays plain bilinear.
        shrinking = height > side or width > side
        return F.interpolate(
            x, size=(side, side), mode="bilinear", align_corners=False, antialias=shrinking
        )

    def freeze_backbone(self) -> None:
        """Stop gradients into the backbone and put it in eval mode; the head stays trainable."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
