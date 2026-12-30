"""Canvas loading and the torch dataset over manifest rows."""

from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from bulwark.data.manifest import ManifestRow
from bulwark.processing import to_tensor


def load_canvas(path: Path, canvas: int) -> torch.Tensor:
    """Load an image as a square RGB canvas.

    Generator fingerprints live in high frequencies, so images whose shorter side is at least
    ``canvas`` are centre-cropped at native resolution, without resampling. Smaller images are
    first upscaled (bicubic) so that their shorter side equals ``canvas``.

    Args:
        path: Image file.
        canvas: Side of the square output.

    Returns:
        A ``[3, canvas, canvas]`` float32 tensor in ``[0, 1]``.

    Raises:
        OSError: If the file cannot be opened as an image.
    """
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    shorter = min(width, height)
    if shorter < canvas:
        scale = canvas / shorter
        size = (max(canvas, round(width * scale)), max(canvas, round(height * scale)))
        image = image.resize(size, Image.Resampling.BICUBIC)
        width, height = size
    left, top = (width - canvas) // 2, (height - canvas) // 2
    return to_tensor(image.crop((left, top, left + canvas, top + canvas)))


class ImageDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Manifest rows as ``(canvas, label, index)`` items.

    Args:
        rows: Rows to serve, in order.
        root: Directory the row paths are relative to.
        canvas: Canvas side passed to :func:`load_canvas`.
    """

    def __init__(self, rows: Sequence[ManifestRow], root: Path, canvas: int) -> None:
        """Store the rows; images are loaded lazily per item."""
        self.rows = list(rows)
        self.root = root
        self.canvas = canvas

    def __len__(self) -> int:
        """Number of rows."""
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        """Load row ``index`` as ``(image, label, index)``."""
        row = self.rows[index]
        return load_canvas(self.root / row.path, self.canvas), row.label, index
