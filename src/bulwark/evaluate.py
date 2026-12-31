"""The evaluation protocol: split, attack, process, score, record.

Only the test split is ever read here; thresholds, augmentation and checkpoints are chosen on
the validation split elsewhere.
"""

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from torch import nn

from bulwark.attacks import Attack, build_attack
from bulwark.config import AttackConfig, DataConfig, DetectorConfig, ExperimentConfig, config_hash
from bulwark.data.dataset import SourceTransform
from bulwark.data.manifest import ManifestRow, assign_splits, read_manifest
from bulwark.defenses import apply_defense
from bulwark.metrics import MetricSummary, summarize
from bulwark.models.base import Detector
from bulwark.models.registry import build_detector
from bulwark.processing import Chain, process_batch
from bulwark.results import STAMPED_PACKAGES, RunRecord, git_state, package_versions
from bulwark.seeding import derive_seed, seed_everything
from bulwark.train import Batch, EpochLoader, make_loader

type DetectorBuilder = Callable[[DetectorConfig], Detector]
"""Builds a detector from its config; injected so tests use the tiny detector."""

EVALUATED_SPLIT = "test"
"""The only split the protocol evaluates on."""

POOLED_GENERATOR = "all"
"""Generator name of the record that pools every generator's images."""


def load_split(data_config: DataConfig, split: str) -> tuple[list[ManifestRow], Path]:
    """Read one split of the manifest.

    With ``data_config.max_images`` set, a class-balanced subset is kept: half the cap per
    label, the extra row of an odd cap going to generated images (the attacked class), and the
    other label filling any shortfall. Within each label rows are taken in
    ``derive_seed(split_seed, "subsample", path)`` order, so the subset spans generators rather
    than the alphabetically first directories.

    Args:
        data_config: Where the manifest is and how it is split.
        split: ``train``, ``val`` or ``test``.

    Returns:
        ``(rows, root)``: the split's (possibly capped) rows sorted by path, and the manifest's
        directory the row paths are relative to.

    Raises:
        KeyError: If ``split`` is not one of the three split names.
        OSError: If the manifest cannot be read.
        ValueError: If the manifest is malformed.
    """
    rows = read_manifest(data_config.manifest)
    selected = assign_splits(rows, data_config.splits, data_config.split_seed)[split]
    if data_config.max_images is not None:
        selected = _balanced_subset(selected, data_config.max_images, data_config.split_seed)
    return selected, data_config.manifest.parent


def _balanced_subset(rows: Sequence[ManifestRow], cap: int, split_seed: int) -> list[ManifestRow]:
    real = _in_subsample_order([row for row in rows if row.label == 0], split_seed)
    generated = _in_subsample_order([row for row in rows if row.label == 1], split_seed)
    n_generated = min(len(generated), max(cap - cap // 2, cap - len(real)))
    n_real = min(len(real), cap - n_generated)
    return sorted(real[:n_real] + generated[:n_generated], key=lambda row: row.path)


def _in_subsample_order(rows: list[ManifestRow], split_seed: int) -> list[ManifestRow]:
    return sorted(rows, key=lambda row: derive_seed(split_seed, "subsample", row.path))


@dataclass(frozen=True, slots=True)
class _Stamp:
    """Record fields shared by every run of one experiment."""

    experiment: str
    config_hash: str
    git_sha: str
    git_dirty: bool
    dataset: str
    detector: str
    defense: str
    attack: str
    versions: dict[str, str]


@dataclass(frozen=True, slots=True)
class _SeedModels:
    """The models one seed evaluates with."""

    defended: nn.Module
    attack: Attack


type _ChainScores = dict[str, tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.int_]]]]

type _GeneratorMasks = dict[str, npt.NDArray[np.bool_]]


SEED_PLACEHOLDER = "{seed}"
"""Written in a checkpoint path, replaced by the seed being evaluated."""


def for_seed(detector: DetectorConfig, seed: int) -> DetectorConfig:
    """Resolve the seed placeholder in a detector's checkpoint path.

    Each seed trains its own head, so ``runs/augment/head-s{seed}.pt`` names one file per seed.

    Args:
        detector: A detector configuration, possibly with a placeholder in ``checkpoint``.
        seed: The seed to substitute.

    Returns:
        The configuration with the placeholder replaced; unchanged when there is none.
    """
    if detector.checkpoint is None or SEED_PLACEHOLDER not in str(detector.checkpoint):
        return detector
    resolved = str(detector.checkpoint).replace(SEED_PLACEHOLDER, str(seed))
    return detector.model_copy(update={"checkpoint": Path(resolved)})


def run_experiment(
    config: ExperimentConfig, *, build: DetectorBuilder = build_detector
) -> list[RunRecord]:
    """Run the protocol for every seed and processing chain.

    Args:
        config: The experiment.
        build: Detector factory used for the target and every surrogate.

    Returns:
        One stamped record per ``(seed, chain)`` with generator ``"all"``; with
        ``evaluation.per_generator``, each is followed by one record per generator present among
        the generated test images, scoring that generator's images against every real image.
        Seeds and chains are in config order, generators sorted. Nothing is written; appending
        to the log is the caller's job. With ``processing_stage`` ``source``, each chain makes
        its own pass over the test split, processing each full-resolution image before its
        canvas is cut; the result is scored without being quantised again.

    Raises:
        ValueError: If the test split lacks one of the two classes.
    """
    rows, root = load_split(config.data, EVALUATED_SPLIT)
    stamp = _make_stamp(config, rows)
    masks = _generator_masks(rows, per_generator=config.evaluation.per_generator)
    records: list[RunRecord] = []
    for seed in config.seeds:
        scores = _score_seed(config, rows, root, seed, build)
        for chain_name, (chain_scores, chain_labels) in scores.items():
            all_scores, all_labels = np.concatenate(chain_scores), np.concatenate(chain_labels)
            for generator, mask in masks.items():
                bootstrap_seed = _bootstrap_seed(seed, chain_name, generator)
                summary = _summarize(config, all_scores[mask], all_labels[mask], bootstrap_seed)
                records.append(_record(stamp, seed, chain_name, generator, summary))
    return records


def _generator_masks(rows: Sequence[ManifestRow], *, per_generator: bool) -> _GeneratorMasks:
    # Scores come back in row order (the evaluation loader never shuffles), so a mask over the
    # rows selects the matching scores.
    masks: _GeneratorMasks = {POOLED_GENERATOR: np.ones(len(rows), dtype=np.bool_)}
    if not per_generator:
        return masks
    real = np.array([row.label == 0 for row in rows], dtype=np.bool_)
    for generator in sorted({row.generator for row in rows if row.label == 1}):
        own = np.array([row.generator == generator for row in rows], dtype=np.bool_)
        masks[generator] = real | own
    return masks


def _bootstrap_seed(seed: int, chain_name: str, generator: str) -> int:
    # The pooled record keeps the seed it had before per-generator records existed, so turning
    # them on never changes the pooled numbers.
    if generator == POOLED_GENERATOR:
        return derive_seed(seed, "bootstrap", chain_name)
    return derive_seed(seed, "bootstrap", chain_name, generator)


def _score_seed(
    config: ExperimentConfig,
    rows: Sequence[ManifestRow],
    root: Path,
    seed: int,
    build: DetectorBuilder,
) -> _ChainScores:
    seed_everything(seed)
    models = _build_models(config, seed, build)
    if config.processing_stage == "source":
        return _score_source_stage(config, rows, root, seed, models)
    return _score_canvas_stage(config, rows, root, seed, models)


@dataclass(frozen=True, slots=True)
class _SourceChain:
    """A processing chain applied to full-resolution images with per-image seeds."""

    chain: Chain
    chain_name: str
    seed: int

    def __call__(self, image: Image.Image, index: int) -> Image.Image:
        rng = np.random.default_rng(derive_seed(self.seed, self.chain_name, index))
        return self.chain(image, rng)


def _score_source_stage(
    config: ExperimentConfig,
    rows: Sequence[ManifestRow],
    root: Path,
    seed: int,
    models: _SeedModels,
) -> _ChainScores:
    # The config forbids an attack at this stage, so the loaded canvases are scored as they are.
    device = torch.device(config.device)
    scores: _ChainScores = {}
    for name, specs in config.processing.items():
        transform = _SourceChain(Chain.from_specs(specs), name, seed)
        chain_scores, chain_labels = scores[name] = ([], [])
        for batch in _test_loader(config, rows, root, source_transform=transform):
            chain_scores.append(_score(models.defended, batch[0].to(device)))
            chain_labels.append(batch[1].cpu().numpy().astype(np.int_))
    return scores


def _score_canvas_stage(
    config: ExperimentConfig,
    rows: Sequence[ManifestRow],
    root: Path,
    seed: int,
    models: _SeedModels,
) -> _ChainScores:
    device = torch.device(config.device)
    scores: _ChainScores = {name: ([], []) for name in config.processing}
    for batch in _test_loader(config, rows, root):
        adversarial = _attack_targets(models.attack, config.attack, batch, device)
        for name, (chain_scores, chain_labels) in scores.items():
            processed = _process(config, name, adversarial, batch[2], seed)
            chain_scores.append(_score(models.defended, processed.to(device)))
            chain_labels.append(batch[1].cpu().numpy().astype(np.int_))
    return scores


def _test_loader(
    config: ExperimentConfig,
    rows: Sequence[ManifestRow],
    root: Path,
    *,
    source_transform: SourceTransform | None = None,
) -> EpochLoader:
    # The evaluation loader never shuffles, so scores stay in row order.
    return make_loader(
        rows,
        root,
        config.data.canvas,
        batch_size=config.evaluation.batch_size,
        shuffle=False,
        resize_side=config.data.crop_resize_side,
        source_transform=source_transform,
    )


def _build_models(config: ExperimentConfig, seed: int, build: DetectorBuilder) -> _SeedModels:
    device = torch.device(config.device)
    detector = _prepare(build(for_seed(config.detector, seed)), device)
    defended = _prepare(apply_defense(detector, config.defense, seed), device)
    attacked = _attacked_models(config, seed, detector, defended, build)
    # The attack draws on the CPU, like DiverseInput's own draws.
    generator = torch.Generator().manual_seed(derive_seed(seed, "attack"))
    attack = build_attack(config.attack, [_prepare(m, device) for m in attacked], generator)
    return _SeedModels(defended=defended, attack=attack)


def _attacked_models(
    config: ExperimentConfig,
    seed: int,
    detector: nn.Module,
    defended: nn.Module,
    build: DetectorBuilder,
) -> list[nn.Module]:
    if config.attack.surrogates:
        return [build(for_seed(surrogate, seed)) for surrogate in config.attack.surrogates]
    # Without surrogates the attacker is white-box on the target; only an adaptive attacker
    # also differentiates through the defense.
    return [defended if config.attack.adaptive else detector]


def _prepare[M: nn.Module](model: M, device: torch.device) -> M:
    model.to(device)
    model.eval()
    return model


def _attack_targets(
    attack: Attack, attack_config: AttackConfig, batch: Batch, device: torch.device
) -> torch.Tensor:
    images = batch[0].to(device)
    labels = batch[1].to(device)
    targeted = labels == 1 if attack_config.targets == "generated" else torch.ones_like(labels) > 0
    if not bool(targeted.any()):
        return images
    attacked = images.clone()
    attacked[targeted] = attack(images[targeted], labels[targeted]).detach()
    return attacked


def _process(
    config: ExperimentConfig,
    chain_name: str,
    images: torch.Tensor,
    indices: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    chain = Chain.from_specs(config.processing[chain_name])
    seeds = [derive_seed(seed, chain_name, int(index)) for index in indices]
    return process_batch(images, chain, seeds)


def _score(model: nn.Module, images: torch.Tensor) -> npt.NDArray[np.float64]:
    with torch.no_grad():
        logits: torch.Tensor = model(images)
    return logits.detach().cpu().numpy().astype(np.float64)


def _summarize(
    config: ExperimentConfig,
    scores: npt.NDArray[np.float64],
    labels: npt.NDArray[np.int_],
    bootstrap_seed: int,
) -> MetricSummary:
    return summarize(
        scores,
        labels,
        target_fpr=config.evaluation.target_fpr,
        bootstrap=config.evaluation.bootstrap,
        seed=bootstrap_seed,
    )


def _make_stamp(config: ExperimentConfig, rows: Sequence[ManifestRow]) -> _Stamp:
    sha, dirty = git_state()
    return _Stamp(
        experiment=config.name,
        config_hash=config_hash(config),
        git_sha=sha,
        git_dirty=dirty,
        dataset=_dataset_name(config, rows),
        detector=_detector_name(config.detector),
        defense=config.defense.kind,
        attack=_attack_name(config),
        versions=package_versions(STAMPED_PACKAGES),
    )


def _dataset_name(config: ExperimentConfig, rows: Sequence[ManifestRow]) -> str:
    sources = sorted({row.source for row in rows if row.source})
    return "+".join(sources) if sources else config.data.manifest.stem


def _detector_name(detector: DetectorConfig) -> str:
    return detector.name if detector.backbone is None else f"{detector.name}/{detector.backbone}"


def _attack_name(config: ExperimentConfig) -> str:
    attack = config.attack
    return f"{attack.kind}-adaptive" if attack.adaptive and attack.kind != "none" else attack.kind


def _record(
    stamp: _Stamp, seed: int, chain_name: str, generator: str, summary: MetricSummary
) -> RunRecord:
    return RunRecord(
        run_id=uuid.uuid4().hex,
        timestamp=datetime.now(UTC).isoformat(),
        experiment=stamp.experiment,
        config_hash=stamp.config_hash,
        git_sha=stamp.git_sha,
        git_dirty=stamp.git_dirty,
        seed=seed,
        dataset=stamp.dataset,
        generator=generator,
        detector=stamp.detector,
        defense=stamp.defense,
        attack=stamp.attack,
        processing=chain_name,
        metrics=summary.as_dict(),
        versions=dict(stamp.versions),
    )
