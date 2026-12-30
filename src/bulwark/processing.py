"""Image processing operations, their registry, chains and batch processing.

Operations model what a platform does to an upload (resize, re-encode, blur, add noise). They act
on 8-bit PIL images because that is the channel a real upload goes through; :func:`process_batch`
bridges to the float tensors the rest of the package uses.
"""

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

import numpy as np
import torch
from PIL import Image, ImageFilter

from bulwark.config import BlurOp, JpegOp, NoiseOp, ResizeOp


class Op(Protocol):
    """A processing operation: ``(image, rng) -> image``.

    Randomised operations draw only from ``rng`` so that they are reproducible per image.
    """

    def __call__(self, image: Image.Image, rng: np.random.Generator, /) -> Image.Image:
        """Process one image."""
        ...


class NamedSpec(Protocol):
    """Anything that names a registered operation through its ``op`` attribute."""

    @property
    def op(self) -> str:
        """The registry key."""
        ...


# Factories are typed loosely in storage; build_op only ever passes a factory the spec whose
# ``op`` matches the key it was registered under.
_FACTORIES: dict[str, Callable[[Any], Op]] = {}


def register_op[S: NamedSpec](name: str) -> Callable[[Callable[[S], Op]], Callable[[S], Op]]:
    """Register an operation factory under ``name``.

    Args:
        name: The value of ``spec.op`` the factory handles.

    Returns:
        A decorator that registers a factory taking the spec and returning an :class:`Op`, and
        returns the factory unchanged. Registering a name again replaces the earlier factory.
    """

    def decorator(factory: Callable[[S], Op]) -> Callable[[S], Op]:
        _FACTORIES[name] = factory
        return factory

    return decorator


def build_op(spec: NamedSpec) -> Op:
    """Build the operation a spec describes.

    Args:
        spec: An op spec; its ``op`` field selects the factory.

    Returns:
        The operation.

    Raises:
        KeyError: If no factory is registered under ``spec.op``.
    """
    try:
        factory = _FACTORIES[spec.op]
    except KeyError:
        known = ", ".join(sorted(_FACTORIES))
        raise KeyError(f"unknown processing op {spec.op!r}; known ops: {known}") from None
    return factory(spec)


@register_op("resize")
def _make_resize(spec: ResizeOp) -> Op:
    def resize(image: Image.Image, rng: np.random.Generator) -> Image.Image:
        width, height = image.size
        size = (max(1, round(width * spec.scale)), max(1, round(height * spec.scale)))
        return image.resize(size, Image.Resampling.BILINEAR)

    return resize


@register_op("jpeg")
def _make_jpeg(spec: JpegOp) -> Op:
    def jpeg(image: Image.Image, rng: np.random.Generator) -> Image.Image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=spec.quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")

    return jpeg


@register_op("blur")
def _make_blur(spec: BlurOp) -> Op:
    def blur(image: Image.Image, rng: np.random.Generator) -> Image.Image:
        return image.filter(ImageFilter.GaussianBlur(spec.sigma))

    return blur


@register_op("noise")
def _make_noise(spec: NoiseOp) -> Op:
    def noise(image: Image.Image, rng: np.random.Generator) -> Image.Image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
        noisy = np.clip(pixels + rng.normal(0.0, spec.std, pixels.shape), 0.0, 1.0)
        return Image.fromarray(np.round(noisy * 255.0).astype(np.uint8))

    return noise


@dataclass(frozen=True, slots=True)
class Chain:
    """Operations applied in order; an empty chain is the identity.

    Attributes:
        ops: The operations, first applied first.
    """

    ops: Sequence[Op]

    @classmethod
    def from_specs(cls, specs: Sequence[NamedSpec]) -> Self:
        """Build a chain from op specs through the registry.

        Args:
            specs: Op specs in application order.

        Returns:
            The chain.

        Raises:
            KeyError: If a spec names an unregistered op.
        """
        return cls(tuple(build_op(spec) for spec in specs))

    def __call__(self, image: Image.Image, rng: np.random.Generator, /) -> Image.Image:
        """Apply every operation in order, feeding each the previous output.

        Args:
            image: Input image.
            rng: Source of randomness shared by the operations, in order.

        Returns:
            The processed image.
        """
        for op in self.ops:
            image = op(image, rng)
        return image


def to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an image to a ``[3, H, W]`` float32 tensor in ``[0, 1]``.

    Args:
        image: Any PIL image; it is converted to RGB.

    Returns:
        The tensor.
    """
    pixels = np.array(image.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(pixels).permute(2, 0, 1).to(torch.float32) / 255.0


def to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a ``[3, H, W]`` float tensor in ``[0, 1]`` to an 8-bit RGB image.

    Values are clipped to ``[0, 1]`` and rounded to the nearest 8-bit level.

    Args:
        tensor: The image tensor.

    Returns:
        The RGB image.
    """
    levels = torch.round(tensor.detach().cpu().clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    return Image.fromarray(levels.permute(1, 2, 0).numpy())


def process_batch(images: torch.Tensor, chain: Op, seeds: Sequence[int]) -> torch.Tensor:
    """Quantise and process every image of a batch.

    Each image goes through 8 bits, then through ``chain`` with
    ``numpy.random.default_rng(seeds[i])``, then back to float. Even the empty chain quantises,
    so clean and processed images share the same 8-bit channel.

    Args:
        images: ``[B, 3, H, W]`` float batch in ``[0, 1]``.
        chain: The processing to apply; it must give every image the same output size.
        seeds: One seed per image.

    Returns:
        The processed ``[B, 3, H', W']`` float32 batch.

    Raises:
        ValueError: If ``len(seeds)`` differs from the batch size.
    """
    if len(seeds) != images.shape[0]:
        raise ValueError(f"got {len(seeds)} seeds for a batch of {images.shape[0]} images")
    processed = [
        to_tensor(chain(to_pil(image), np.random.default_rng(seed)))
        for image, seed in zip(images, seeds, strict=True)
    ]
    return torch.stack(processed)
