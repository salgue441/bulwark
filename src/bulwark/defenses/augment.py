"""Random degradations for degradation-augmented training of a detector head."""

from collections.abc import Callable

import numpy as np
from PIL import Image

from bulwark.config import AugmentConfig, BlurOp, JpegOp, NoiseOp, ResizeOp
from bulwark.processing import Op, build_op

type DrawOp = Callable[[np.random.Generator], Op]
"""Draws a degradation's parameters from ``rng`` and returns the configured operation."""


class RandomDegradation:
    """Randomly degrade an image while keeping its size.

    Resize (then back up to the original size), blur, noise and JPEG are applied in that order,
    each independently with ``config.probability`` and with parameters drawn uniformly from the
    config's ranges. The operations are the registered processing ops, so a range that reaches
    outside an op's valid values (e.g. a blur sigma of 0) fails when that value is drawn.
    """

    def __init__(self, config: AugmentConfig) -> None:
        """Configure the degradations.

        Args:
            config: Probability and parameter ranges.
        """
        self.config = config
        self._draws: tuple[DrawOp, ...] = (
            self._draw_resize,
            self._draw_blur,
            self._draw_noise,
            self._draw_jpeg,
        )

    def __call__(self, image: Image.Image, rng: np.random.Generator, /) -> Image.Image:
        """Degrade one image.

        Args:
            image: Input image; converted to RGB.
            rng: Sole source of randomness, so equal seeds give equal pixels.

        Returns:
            The degraded RGB image, the same size as ``image``.

        Raises:
            pydantic.ValidationError: If a drawn parameter is outside its op's valid range.
        """
        image = image.convert("RGB")
        for draw in self._draws:
            if rng.random() < self.config.probability:
                image = draw(rng)(image, rng)
        return image

    def _draw_resize(self, rng: np.random.Generator) -> Op:
        shrink = build_op(ResizeOp(scale=rng.uniform(*self.config.scale)))

        def resize_and_restore(image: Image.Image, rng: np.random.Generator) -> Image.Image:
            return shrink(image, rng).resize(image.size, Image.Resampling.BILINEAR)

        return resize_and_restore

    def _draw_blur(self, rng: np.random.Generator) -> Op:
        return build_op(BlurOp(sigma=rng.uniform(*self.config.blur_sigma)))

    def _draw_noise(self, rng: np.random.Generator) -> Op:
        return build_op(NoiseOp(std=rng.uniform(*self.config.noise_std)))

    def _draw_jpeg(self, rng: np.random.Generator) -> Op:
        low, high = self.config.jpeg_quality
        return build_op(JpegOp(quality=int(rng.integers(low, high, endpoint=True))))
