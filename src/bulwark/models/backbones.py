"""Feature extractors: a tiny CNN for tests and adapters for ``open_clip`` and ``timm``.

``open_clip`` and ``timm`` are optional (the ``models`` extra) and are imported only inside the
factories that need them, so the rest of the package installs and tests without either.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import torch
from torch import nn

from bulwark.models.base import RGB

CLIP_MEAN: RGB = (0.48145466, 0.4578275, 0.40821073)
"""Per-channel mean the CLIP image encoders were trained with."""

CLIP_STD: RGB = (0.26862954, 0.26130258, 0.27577711)
"""Per-channel standard deviation the CLIP image encoders were trained with."""

CLIP_INPUT_SIZE = 224
"""Default input side of the CLIP image encoders."""

_MISSING_EXTRA = "{package} is not installed; install the models extra: uv sync --extra models"


class TinyBackbone(nn.Module):
    """A small CNN for tests and smoke runs; mean and std are 0.5.

    Attributes:
        feature_dim: Feature vector length.
        input_size: Expected input side.
        mean: Normalisation mean.
        std: Normalisation standard deviation.
    """

    def __init__(self, feature_dim: int = 16, input_size: int = 32) -> None:
        """Build the network.

        Args:
            feature_dim: Feature vector length.
            input_size: Expected input side; the network itself accepts any size.
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.input_size = input_size
        self.mean: RGB = (0.5, 0.5, 0.5)
        self.std: RGB = (0.5, 0.5, 0.5)
        # No activation after the last convolution, so gradients always reach the input.
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, feature_dim, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract ``[B, feature_dim]`` features from normalised images."""
        features: torch.Tensor = self.layers(x)
        return features


class ClipBackbone(nn.Module):
    """A CLIP image encoder with CLIP's normalisation constants.

    Attributes:
        visual: The image encoder.
        feature_dim: Embedding length.
        input_size: Expected input side.
        mean: :data:`CLIP_MEAN`.
        std: :data:`CLIP_STD`.
    """

    def __init__(
        self, visual: nn.Module, feature_dim: int, input_size: int = CLIP_INPUT_SIZE
    ) -> None:
        """Wrap an image encoder.

        Args:
            visual: Module mapping normalised images to ``[B, feature_dim]`` embeddings.
            feature_dim: Embedding length.
            input_size: Expected input side.
        """
        super().__init__()
        self.visual = visual
        self.feature_dim = feature_dim
        self.input_size = input_size
        self.mean: RGB = CLIP_MEAN
        self.std: RGB = CLIP_STD

    @classmethod
    def from_open_clip(cls, model_name: str, pretrained: str | None) -> Self:
        """Build from an ``open_clip`` model.

        Args:
            model_name: ``open_clip`` architecture, e.g. ``"ViT-L-14"``.
            pretrained: ``open_clip`` weights tag, e.g. ``"openai"``; ``None`` for random weights.

        Returns:
            The backbone over the model's image encoder, with input side :data:`CLIP_INPUT_SIZE`.

        Raises:
            ImportError: If ``open_clip`` is not installed (the ``models`` extra).
        """
        try:
            import open_clip  # noqa: PLC0415
        except ImportError as error:
            raise ImportError(_MISSING_EXTRA.format(package="open_clip")) from error
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        visual: nn.Module = model.visual
        return cls(visual, feature_dim=int(model.visual.output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed normalised images as ``[B, feature_dim]``."""
        features: torch.Tensor = self.visual(x)
        return features


class TimmBackbone(nn.Module):
    """A ``timm`` model used as a feature extractor.

    Attributes:
        model: The ``timm`` model, built without a classifier.
        feature_dim: Feature vector length.
        input_size: Expected input side.
        mean: Normalisation mean.
        std: Normalisation standard deviation.
    """

    def __init__(
        self, model: nn.Module, feature_dim: int, input_size: int, mean: RGB, std: RGB
    ) -> None:
        """Wrap a feature extractor.

        Args:
            model: Module mapping normalised images to ``[B, feature_dim]`` features.
            feature_dim: Feature vector length.
            input_size: Expected input side.
            mean: Normalisation mean.
            std: Normalisation standard deviation.
        """
        super().__init__()
        self.model = model
        self.feature_dim = feature_dim
        self.input_size = input_size
        self.mean = mean
        self.std = std

    @classmethod
    def from_timm(cls, model_name: str, pretrained: bool, checkpoint: Path | None = None) -> Self:
        """Build from a ``timm`` model created with ``num_classes=0``.

        Input size, mean and std come from the model's ``pretrained_cfg``.

        Args:
            model_name: ``timm`` model name.
            pretrained: Whether ``timm`` loads its pretrained weights.
            checkpoint: Optional state dict, keyed as the ``timm`` model's own, loaded after
                building.

        Returns:
            The backbone.

        Raises:
            ImportError: If ``timm`` is not installed (the ``models`` extra).
            RuntimeError: If the checkpoint does not match the model.
        """
        try:
            import timm  # noqa: PLC0415
        except ImportError as error:
            raise ImportError(_MISSING_EXTRA.format(package="timm")) from error
        # timm's model attributes are dynamic (``pretrained_cfg``, ``num_features``), so they are
        # read untyped here, at the adapter boundary only. Annotating as Any keeps this the same
        # whether or not mypy can see timm's own annotations.
        created: Any = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        model: nn.Module = created
        if checkpoint is not None:
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        config = created.pretrained_cfg
        return cls(
            model,
            feature_dim=int(created.num_features),
            input_size=int(config["input_size"][-1]),
            mean=_rgb(config["mean"]),
            std=_rgb(config["std"]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract ``[B, feature_dim]`` features from normalised images."""
        features: torch.Tensor = self.model(x)
        return features


def _rgb(values: Sequence[float]) -> RGB:
    red, green, blue = values
    return (float(red), float(green), float(blue))
