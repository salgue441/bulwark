from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from bulwark.config import AugmentConfig, DetectorConfig, ExperimentConfig
from bulwark.data.manifest import ManifestRow, assign_splits, read_manifest
from bulwark.models.base import Detector
from bulwark.models.registry import build_detector
from bulwark.seeding import seed_everything
from bulwark.train import TrainResult, make_loader, score_batches, train_head

EPOCHS = 6

type Splits = dict[str, list[ManifestRow]]


@pytest.fixture
def splits(base_config: ExperimentConfig) -> Splits:
    rows = read_manifest(base_config.data.manifest)
    return assign_splits(rows, base_config.data.splits, base_config.data.split_seed)


@pytest.fixture
def root(base_config: ExperimentConfig) -> Path:
    return base_config.data.manifest.parent


@pytest.fixture
def canvas(base_config: ExperimentConfig) -> int:
    return base_config.data.canvas


@pytest.fixture
def detector() -> Detector:
    seed_everything(0)
    return build_detector(DetectorConfig(name="tiny"))


def _val_auroc(entry: object) -> float:
    # The contract names a per-epoch `history` without fixing its element type; accept a bare
    # number, a mapping or an object carrying `val_auroc`.
    if isinstance(entry, int | float):
        return float(entry)
    if isinstance(entry, Mapping):
        return float(entry["val_auroc"])
    return float(getattr(entry, "val_auroc"))  # noqa: B009


def _auroc_at_best_epoch(result: TrainResult) -> float:
    aurocs = [_val_auroc(entry) for entry in result.history]
    # `best_epoch` may be 0- or 1-based; either way it must point at the best entry.
    index = result.best_epoch if result.best_epoch < len(aurocs) else result.best_epoch - 1
    return aurocs[index]


def _loaders(splits: Splits, root: Path, canvas: int) -> tuple[Callable[[], Iterable[object]], ...]:
    def train_batches() -> Iterable[object]:
        return make_loader(splits["train"], root, canvas, batch_size=8, shuffle=True, seed=0)

    def val_batches() -> Iterable[object]:
        return make_loader(splits["val"], root, canvas, batch_size=8, shuffle=False)

    return train_batches, val_batches


def _train(
    detector: Detector, splits: Splits, root: Path, canvas: int, *, epochs: int = EPOCHS
) -> TrainResult:
    train_batches, val_batches = _loaders(splits, root, canvas)
    seed_everything(0)
    return train_head(detector, train_batches, val_batches, epochs=epochs, lr=0.05, device="cpu")


def _cat(batches: Iterable[tuple[object, ...]], position: int) -> torch.Tensor:
    return torch.cat([torch.as_tensor(batch[position]) for batch in batches])


# --- make_loader -----------------------------------------------------------------------------


def test_make_loader_yields_images_labels_and_indices(
    splits: Splits, root: Path, canvas: int
) -> None:
    rows = splits["train"]
    loader = make_loader(rows, root, canvas, batch_size=4, shuffle=False)

    batches = list(loader)
    images, labels, indices = batches[0]
    assert images.shape == (min(4, len(rows)), 3, canvas, canvas)
    assert images.dtype == torch.float32
    assert len(labels) == len(indices) == images.shape[0]
    assert all(batch[0].shape[0] <= 4 for batch in batches)

    all_images = _cat(batches, 0)
    assert all_images.shape[0] == len(rows)
    assert float(all_images.min()) >= 0.0
    assert float(all_images.max()) <= 1.0
    assert _cat(batches, 2).tolist() == list(range(len(rows)))
    assert _cat(batches, 1).tolist() == [row.label for row in rows]


def test_make_loader_shuffle_covers_every_row_once(splits: Splits, root: Path, canvas: int) -> None:
    rows = splits["train"]
    seed_everything(0)
    loader = make_loader(rows, root, canvas, batch_size=4, shuffle=True)

    assert sorted(_cat(list(loader), 2).tolist()) == list(range(len(rows)))


def test_make_loader_with_augment_keeps_shape_and_changes_pixels(
    splits: Splits, root: Path, canvas: int
) -> None:
    rows = splits["train"]
    # Probability 1 applies every degradation, JPEG included, so pixels must change.
    augment = AugmentConfig(probability=1.0)
    plain = make_loader(rows, root, canvas, batch_size=len(rows), shuffle=False)
    augmented = make_loader(
        rows, root, canvas, batch_size=len(rows), shuffle=False, augment=augment, seed=0
    )

    plain_images, plain_labels, _ = next(iter(plain))
    aug_images, aug_labels, aug_indices = next(iter(augmented))
    assert aug_images.shape == plain_images.shape == (len(rows), 3, canvas, canvas)
    assert torch.as_tensor(aug_labels).tolist() == torch.as_tensor(plain_labels).tolist()
    assert torch.as_tensor(aug_indices).tolist() == list(range(len(rows)))
    assert float(aug_images.min()) >= 0.0
    assert float(aug_images.max()) <= 1.0
    assert not torch.equal(aug_images, plain_images)


def test_make_loader_augment_is_deterministic_in_seed(
    splits: Splits, root: Path, canvas: int
) -> None:
    rows = splits["train"]
    augment = AugmentConfig(probability=1.0)

    def first_pass(seed: int) -> torch.Tensor:
        loader = make_loader(
            rows, root, canvas, batch_size=len(rows), shuffle=False, augment=augment, seed=seed
        )
        return next(iter(loader))[0]

    assert torch.equal(first_pass(0), first_pass(0))
    assert not torch.equal(first_pass(0), first_pass(1))


def test_make_loader_augment_redraws_each_epoch(splits: Splits, root: Path, canvas: int) -> None:
    rows = splits["train"]
    loader = make_loader(
        rows,
        root,
        canvas,
        batch_size=len(rows),
        shuffle=False,
        augment=AugmentConfig(probability=1.0),
        seed=0,
    )

    first_epoch = next(iter(loader))[0]
    second_epoch = next(iter(loader))[0]
    assert not torch.equal(first_epoch, second_epoch)


# --- score_batches ---------------------------------------------------------------------------


def test_score_batches_returns_logits_and_labels_as_numpy(
    detector: Detector, splits: Splits, root: Path, canvas: int
) -> None:
    rows = splits["val"]
    detector.eval()
    loader = make_loader(rows, root, canvas, batch_size=4, shuffle=False)

    scores, labels = score_batches(detector, loader, "cpu")

    assert isinstance(scores, np.ndarray)
    assert isinstance(labels, np.ndarray)
    assert scores.shape == labels.shape == (len(rows),)
    assert labels.tolist() == [row.label for row in rows]
    assert np.all(np.isfinite(scores))

    images = _cat(list(loader), 0)
    with torch.no_grad():
        expected = detector(images).numpy()
    np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=1e-5)


def test_score_batches_leaves_no_gradients(
    detector: Detector, splits: Splits, root: Path, canvas: int
) -> None:
    loader = make_loader(splits["val"], root, canvas, batch_size=4, shuffle=False)

    score_batches(detector, loader, "cpu")

    assert all(param.grad is None for param in detector.parameters())
    assert torch.is_grad_enabled()


# --- train_head ------------------------------------------------------------------------------


def test_train_head_changes_only_the_head(
    detector: Detector, splits: Splits, root: Path, canvas: int
) -> None:
    backbone_before = {k: v.clone() for k, v in detector.backbone.state_dict().items()}
    head_before = {k: v.clone() for k, v in detector.head.state_dict().items()}

    _train(detector, splits, root, canvas)

    backbone_after = detector.backbone.state_dict()
    assert backbone_before.keys() == backbone_after.keys()
    for key, value in backbone_before.items():
        assert torch.equal(value, backbone_after[key]), key
    head_after = detector.head.state_dict()
    assert any(not torch.equal(head_before[k], head_after[k]) for k in head_before)
    assert all(not param.requires_grad for param in detector.backbone.parameters())


def test_train_head_reports_history_and_best_epoch(
    detector: Detector, splits: Splits, root: Path, canvas: int
) -> None:
    result = _train(detector, splits, root, canvas)

    assert isinstance(result, TrainResult)
    assert len(result.history) == EPOCHS
    assert 0 <= result.best_epoch <= EPOCHS
    aurocs = [_val_auroc(entry) for entry in result.history]
    assert all(0.0 <= value <= 1.0 for value in aurocs)
    assert result.best_val_auroc == pytest.approx(max(aurocs))
    assert _auroc_at_best_epoch(result) == pytest.approx(result.best_val_auroc)


def test_train_head_restores_best_epoch_weights(
    detector: Detector, splits: Splits, root: Path, canvas: int
) -> None:
    result = _train(detector, splits, root, canvas)

    loader = make_loader(splits["val"], root, canvas, batch_size=8, shuffle=False)
    scores, labels = score_batches(detector, loader, "cpu")

    assert roc_auc_score(labels, scores) == pytest.approx(result.best_val_auroc, abs=1e-6)


def test_train_head_learns_separable_synthetic_data(
    detector: Detector, splits: Splits, root: Path, canvas: int
) -> None:
    result = _train(detector, splits, root, canvas)

    assert result.best_val_auroc > 0.7


def test_train_head_is_deterministic(splits: Splits, root: Path, canvas: int) -> None:
    def run() -> tuple[TrainResult, torch.Tensor]:
        seed_everything(0)
        model = build_detector(DetectorConfig(name="tiny"))
        result = _train(model, splits, root, canvas, epochs=2)
        return result, model.head.weight.detach().clone()

    first, first_weight = run()
    second, second_weight = run()

    assert first.best_epoch == second.best_epoch
    assert first.best_val_auroc == pytest.approx(second.best_val_auroc)
    torch.testing.assert_close(first_weight, second_weight)
