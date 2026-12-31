"""Head training with model selection on validation AUROC.

Only the linear head is trained; the backbone stays frozen. Degradation-augmented training is
realised by passing an :class:`AugmentConfig` to :func:`make_loader`, which re-draws the
degradations every epoch.
"""

import copy
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from bulwark.config import AugmentConfig
from bulwark.data.dataset import ImageDataset, SourceTransform
from bulwark.data.manifest import ManifestRow
from bulwark.defenses.augment import RandomDegradation
from bulwark.metrics import auroc
from bulwark.models.base import Detector
from bulwark.processing import to_pil, to_tensor
from bulwark.seeding import derive_seed

type Item = tuple[torch.Tensor, int, int]
"""One dataset item: ``(image, label, index)``."""

type Batch = Sequence[torch.Tensor]
"""One collated batch: ``(images [B, 3, H, W], labels [B], indices [B])``."""

type BatchSource = Callable[[], Iterable[Batch]]
"""Returns a fresh iterable of batches; called once per epoch."""


@dataclass(frozen=True, slots=True)
class EpochStats:
    """What one training epoch achieved.

    Attributes:
        epoch: Zero-based epoch index.
        train_loss: Mean training loss over the epoch's batches.
        val_auroc: Validation AUROC after the epoch.
    """

    epoch: int
    train_loss: float
    val_auroc: float


@dataclass(frozen=True, slots=True)
class TrainResult:
    """Outcome of :func:`train_head`.

    Attributes:
        best_epoch: Zero-based index of the epoch with the best validation AUROC.
        best_val_auroc: That AUROC.
        history: Per-epoch statistics, in order.
    """

    best_epoch: int
    best_val_auroc: float
    history: tuple[EpochStats, ...]


class _DegradedDataset(Dataset[Item]):
    """Applies random degradations with a seed derived from ``(seed, epoch, index)``."""

    def __init__(self, base: ImageDataset, degradation: RandomDegradation, seed: int) -> None:
        self.base = base
        self.degradation = degradation
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Item:
        image, label, item_index = self.base[index]
        rng = np.random.default_rng(derive_seed(self.seed, "augment", self.epoch, item_index))
        return to_tensor(self.degradation(to_pil(image), rng)), label, item_index


class EpochLoader:
    """A data loader that advances an epoch counter every time it is iterated.

    Only augmented datasets read the counter, so each pass re-draws their degradations while a
    fresh loader with the same seed reproduces the same first pass.

    Args:
        loader: The underlying loader (single process, so the dataset is shared).
        dataset: The augmented dataset behind ``loader``, if any.
    """

    def __init__(self, loader: DataLoader[Item], dataset: _DegradedDataset | None) -> None:
        """Wrap ``loader``; ``dataset`` receives the epoch number before each pass."""
        self.loader = loader
        self.dataset = dataset
        self.epochs_started = 0

    def __len__(self) -> int:
        """Number of batches per pass."""
        return len(self.loader)

    def __iter__(self) -> Iterator[Batch]:
        """Start a new epoch and yield its batches."""
        if self.dataset is not None:
            self.dataset.epoch = self.epochs_started
        self.epochs_started += 1
        yield from self.loader


def make_loader(  # noqa: PLR0913 -- mirrors the documented contract; all but four are keywords.
    rows: Sequence[ManifestRow],
    root: Path,
    canvas: int,
    *,
    batch_size: int,
    shuffle: bool,
    augment: AugmentConfig | None = None,
    seed: int = 0,
    resize_side: int | None = None,
    source_transform: SourceTransform | None = None,
) -> EpochLoader:
    """Build a loader over manifest rows.

    Args:
        rows: Rows to serve.
        root: Directory the row paths are relative to.
        canvas: Canvas side.
        batch_size: Images per batch.
        shuffle: Whether to reshuffle every pass (from a generator seeded by ``seed``).
        augment: If given, every image passes through :class:`RandomDegradation` with a seed
            derived from ``(seed, epoch, index)``.
        seed: Base seed for shuffling and augmentation.
        resize_side: Passed to :func:`~bulwark.data.dataset.load_canvas`; ``None`` keeps the
            native centre crop.
        source_transform: Passed to :class:`~bulwark.data.dataset.ImageDataset`; runs on the
            full-resolution image before the canvas is cut.

    Returns:
        A loader yielding ``(images, labels, indices)`` batches.
    """
    base = ImageDataset(
        rows, root, canvas, resize_side=resize_side, source_transform=source_transform
    )
    degraded = None if augment is None else _DegradedDataset(base, RandomDegradation(augment), seed)
    dataset: Dataset[Item] = base if degraded is None else degraded
    generator = torch.Generator().manual_seed(derive_seed(seed, "shuffle"))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)
    return EpochLoader(loader, degraded)


def score_batches(
    model: nn.Module, batches: Iterable[Batch], device: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]:
    """Score every batch with a model in eval mode, without gradients.

    Args:
        model: Maps ``[B, 3, H, W]`` images to ``[B]`` logits; it is put in eval mode.
        batches: ``(images, labels, ...)`` batches.
        device: Device the images are moved to (the model must already be there).

    Returns:
        ``(scores, labels)`` as flat NumPy arrays in batch order.
    """
    target = torch.device(device)
    model.eval()
    scores: list[npt.NDArray[np.float64]] = []
    labels: list[npt.NDArray[np.int_]] = []
    with torch.no_grad():
        for batch in batches:
            logits = model(batch[0].to(target))
            scores.append(logits.detach().cpu().numpy().astype(np.float64))
            labels.append(torch.as_tensor(batch[1]).cpu().numpy().astype(np.int_))
    return np.concatenate(scores), np.concatenate(labels)


def train_head(  # noqa: PLR0913 -- the documented contract; everything after the batches is keyword-only.
    detector: Detector,
    train_batches: BatchSource,
    val_batches: BatchSource,
    *,
    epochs: int,
    lr: float,
    device: str,
) -> TrainResult:
    """Train the detector's head and keep the epoch with the best validation AUROC.

    Args:
        detector: The detector; its backbone is frozen and only its head is optimised.
        train_batches: Fresh training batches per call, so augmentation is re-drawn per epoch.
        val_batches: Fresh validation batches per call; both classes must be present.
        epochs: Number of epochs, at least 1.
        lr: Adam learning rate.
        device: Device to train on.

    Returns:
        The best epoch, its validation AUROC and the per-epoch history. On return the head
        holds the weights of the best epoch (the earliest one on ties).

    Raises:
        ValueError: If ``epochs < 1`` or the validation batches hold a single class.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    detector.to(torch.device(device))
    detector.freeze_backbone()
    optimiser = torch.optim.Adam(detector.head.parameters(), lr=lr)
    history: list[EpochStats] = []
    best_state = copy.deepcopy(detector.head.state_dict())
    best_auroc = -np.inf
    for epoch in range(epochs):
        loss = _train_epoch(detector, train_batches(), optimiser, device)
        scores, labels = score_batches(detector, val_batches(), device)
        stats = EpochStats(epoch, loss, auroc(scores, labels))
        history.append(stats)
        if stats.val_auroc > best_auroc:
            best_auroc = stats.val_auroc
            best_state = copy.deepcopy(detector.head.state_dict())
    best = max(history, key=lambda entry: entry.val_auroc)
    detector.head.load_state_dict(best_state)
    return TrainResult(best.epoch, best.val_auroc, tuple(history))


def _train_epoch(
    detector: Detector,
    batches: Iterable[Batch],
    optimiser: torch.optim.Optimizer,
    device: str,
) -> float:
    target = torch.device(device)
    # The backbone stays in eval mode: freezing it includes its normalisation statistics.
    detector.head.train()
    loss_fn = nn.BCEWithLogitsLoss()
    losses: list[float] = []
    for batch in batches:
        logits = detector(batch[0].to(target))
        loss = loss_fn(logits, torch.as_tensor(batch[1]).to(target, logits.dtype))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0
