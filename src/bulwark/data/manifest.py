"""Manifest rows, image discovery, CSV I/O and deterministic hash-based splits."""

import csv
import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from bulwark.config import SplitFractions
from bulwark.seeding import derive_seed

IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
"""Lower-case file suffixes treated as images; files are matched case-insensitively."""

MANIFEST_HEADER: tuple[str, ...] = ("path", "label", "source", "generator")
"""Exact header row of a manifest CSV."""

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
"""Split names, in the order their fractions are laid out on ``[0, 1)``."""

_SPLIT_RESOLUTION = 2**31


@dataclass(frozen=True, slots=True)
class ManifestRow:
    """One image of a dataset.

    Attributes:
        path: POSIX path relative to the manifest's directory.
        label: 1 for generated, 0 for real.
        source: Where the image came from (dataset or lab).
        generator: Generator name; for real images, whatever the source calls them.

    Raises:
        ValueError: If ``label`` is not 0 or 1.
    """

    path: str
    label: int
    source: str
    generator: str

    def __post_init__(self) -> None:
        """Reject labels outside {0, 1}."""
        if self.label not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {self.label!r} for {self.path!r}")


def _sort_key(row: ManifestRow) -> tuple[str, int, str, str]:
    return row.path, row.label, row.source, row.generator


def scan_images(
    directory: Path, root: Path, *, label: int, source: str, generator: str
) -> list[ManifestRow]:
    """Recursively list the images under a directory as manifest rows.

    Args:
        directory: Directory to scan.
        root: Directory the row paths are made relative to (usually the manifest's).
        label: Label stamped on every row.
        source: Source stamped on every row.
        generator: Generator stamped on every row.

    Returns:
        Rows sorted by path.

    Raises:
        FileNotFoundError: If ``directory`` does not exist or is not a directory.
        ValueError: If an image is not under ``root`` or ``label`` is not 0 or 1.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"image directory not found: {directory}")
    paths = sorted(
        file.relative_to(root).as_posix()
        for file in directory.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES
    )
    return [ManifestRow(path, label, source, generator) for path in paths]


def write_manifest(rows: Iterable[ManifestRow], path: Path) -> None:
    """Write rows as a manifest CSV, creating parent directories.

    Args:
        rows: Rows to write, in order.
        path: Destination file; overwritten if it exists.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(MANIFEST_HEADER)
        writer.writerows((row.path, row.label, row.source, row.generator) for row in rows)


def read_manifest(path: Path) -> list[ManifestRow]:
    """Read a manifest CSV.

    Args:
        path: The manifest.

    Returns:
        Rows in file order.

    Raises:
        ValueError: If the header is not ``path,label,source,generator``, a row has the wrong
            number of fields, or a label is not 0 or 1.
    """
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None or tuple(header) != MANIFEST_HEADER:
            raise ValueError(f"{path}: expected header {','.join(MANIFEST_HEADER)}, got {header}")
        rows = []
        for record in reader:
            image, label, source, generator = record
            rows.append(ManifestRow(image, int(label), source, generator))
    return rows


def _split_position(seed: int, path: str) -> float:
    return derive_seed(seed, "split", path) / _SPLIT_RESOLUTION


def assign_splits(
    rows: Iterable[ManifestRow], fractions: SplitFractions, seed: int
) -> dict[str, list[ManifestRow]]:
    """Assign rows to train, validation and test splits.

    A row's split is a pure function of ``(seed, path)``: it does not depend on row order or on
    which other rows exist, so adding images never moves existing ones.

    Args:
        rows: Rows to split.
        fractions: Expected fraction per split.
        seed: Split seed.

    Returns:
        ``{"train": [...], "val": [...], "test": [...]}``, each sorted by path.
    """
    bounds = (fractions.train, fractions.train + fractions.val)
    splits: dict[str, list[ManifestRow]] = {name: [] for name in SPLIT_NAMES}
    for row in sorted(rows, key=_sort_key):
        position = _split_position(seed, row.path)
        index = sum(position >= bound for bound in bounds)
        splits[SPLIT_NAMES[index]].append(row)
    return splits


def manifest_hash(rows: Sequence[ManifestRow]) -> str:
    """Fingerprint a manifest independently of row order.

    Args:
        rows: The manifest rows.

    Returns:
        The first 12 hex characters of SHA-256 over the rows sorted by path.
    """
    digest = hashlib.sha256()
    for row in sorted(rows, key=_sort_key):
        digest.update(f"{row.path}\t{row.label}\t{row.source}\t{row.generator}\n".encode())
    return digest.hexdigest()[:12]
