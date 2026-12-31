"""Canvas loading and the torch dataset over manifest rows."""

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from bulwark.data.manifest import ManifestRow
from bulwark.processing import to_tensor

type SourceTransform = Callable[[Image.Image, int], Image.Image]
"""Maps a full-resolution RGB image and its dataset index to the image the canvas is cut from."""


def load_canvas(path: Path, canvas: int, *, resize_side: int | None = None) -> torch.Tensor:
    """Load an image as a square RGB canvas.

    Generator fingerprints live in high frequencies, so by default images whose shorter side is
    at least ``canvas`` are centre-cropped at native resolution, without resampling. Smaller
    images are first upscaled (bicubic) so that their shorter side equals ``canvas``.

    With ``resize_side``, the image is instead resized to ``resize_side`` x ``resize_side``
    (bilinear, antialiased, aspect ratio not kept) and then centre-cropped to ``canvas``. This is
    UnivFD's evaluation transform; PIL does the resize, as torchvision's ``Resize`` does on the
    PIL images that pipeline feeds it.

    Args:
        path: Image file.
        canvas: Side of the square output.
        resize_side: Optional side of the square the image is squashed to before cropping; it
            should be at least ``canvas`` (``DataConfig`` enforces this).

    Returns:
        A ``[3, canvas, canvas]`` float32 tensor in ``[0, 1]``.

    Raises:
        OSError: If the file cannot be opened as an image.
    """
    return _cut_canvas(_open_rgb(path), canvas, resize_side)


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGB")


def _cut_canvas(image: Image.Image, canvas: int, resize_side: int | None) -> torch.Tensor:
    if resize_side is None:
        image = _upscale_to_cover(image, canvas)
    else:
        image = image.resize((resize_side, resize_side), Image.Resampling.BILINEAR)
    return to_tensor(_centre_crop(image, canvas))


def _upscale_to_cover(image: Image.Image, canvas: int) -> Image.Image:
    width, height = image.size
    shorter = min(width, height)
    if shorter >= canvas:
        return image
    scale = canvas / shorter
    size = (max(canvas, round(width * scale)), max(canvas, round(height * scale)))
    return image.resize(size, Image.Resampling.BICUBIC)


def _centre_crop(image: Image.Image, canvas: int) -> Image.Image:
    width, height = image.size
    left, top = (width - canvas) // 2, (height - canvas) // 2
    return image.crop((left, top, left + canvas, top + canvas))


class ImageDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Manifest rows as ``(canvas, label, index)`` items.

    Args:
        rows: Rows to serve, in order.
        root: Directory the row paths are relative to.
        canvas: Canvas side passed to :func:`load_canvas`.
        resize_side: Passed to :func:`load_canvas`; ``None`` keeps the native centre crop.
        source_transform: If given, ``source_transform(image, index)`` runs on the
            full-resolution RGB image before the canvas is cut, exactly as :func:`load_canvas`
            would cut it.
    """

    def __init__(
        self,
        rows: Sequence[ManifestRow],
        root: Path,
        canvas: int,
        *,
        resize_side: int | None = None,
        source_transform: SourceTransform | None = None,
    ) -> None:
        """Store the rows; images are loaded lazily per item."""
        self.rows = list(rows)
        self.root = root
        self.canvas = canvas
        self.resize_side = resize_side
        self.source_transform = source_transform

    def __len__(self) -> int:
        """Number of rows."""
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        """Load row ``index`` as ``(image, label, index)``."""
        row = self.rows[index]
        return self._load(self.root / row.path, index), row.label, index

    def _load(self, path: Path, index: int) -> torch.Tensor:
        if self.source_transform is None:
            return load_canvas(path, self.canvas, resize_side=self.resize_side)
        source = self.source_transform(_open_rgb(path), index)
        return _cut_canvas(source, self.canvas, self.resize_side)
