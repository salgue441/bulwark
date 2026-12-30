from typing import Any

import pytest

from bulwark.config import (
    AttackConfig,
    DataConfig,
    DefenseConfig,
    DetectorConfig,
    ExperimentConfig,
    JpegOp,
    config_hash,
)
from bulwark.data.manifest import assign_splits, read_manifest
from bulwark.evaluate import load_split, run_experiment
from bulwark.models.base import Detector
from bulwark.models.registry import build_detector
from bulwark.results import RunRecord

PGD = AttackConfig(kind="pgd", steps=2, adaptive=False)


def _with(config: ExperimentConfig, **changes: Any) -> ExperimentConfig:
    return config.model_copy(update=changes)


def _expected_keys(config: ExperimentConfig) -> set[tuple[int, str]]:
    return {(seed, chain) for seed in config.seeds for chain in config.processing}


def _assert_stamped(records: list[RunRecord], config: ExperimentConfig) -> None:
    assert len(records) == len(config.seeds) * len(config.processing)
    assert {(r.seed, r.processing) for r in records} == _expected_keys(config)
    for record in records:
        assert isinstance(record, RunRecord)
        assert record.config_hash == config_hash(config)
        assert record.experiment == config.name
        assert {"auroc", "tpr_at_fpr"} <= record.metrics.keys()
        assert 0.0 <= record.metrics["auroc"] <= 1.0
        assert 0.0 <= record.metrics["tpr_at_fpr"] <= 1.0


def _metric(records: list[RunRecord], seed: int, chain: str, name: str) -> float:
    (record,) = [r for r in records if r.seed == seed and r.processing == chain]
    return record.metrics[name]


# --- load_split ------------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_load_split_returns_requested_split_and_manifest_root(
    base_config: ExperimentConfig, split: str
) -> None:
    data = base_config.data
    expected = assign_splits(read_manifest(data.manifest), data.splits, data.split_seed)[split]

    rows, root = load_split(data, split)

    assert rows == expected
    assert root == data.manifest.parent


def test_load_split_truncates_to_max_images(base_config: ExperimentConfig) -> None:
    data = base_config.data
    full = assign_splits(read_manifest(data.manifest), data.splits, data.split_seed)["test"]
    limited = DataConfig(**{**data.model_dump(), "max_images": 3})

    rows, _ = load_split(limited, "test")

    assert len(full) > 3
    assert rows == full[:3]


# --- run_experiment --------------------------------------------------------------------------


def test_run_experiment_returns_one_stamped_record_per_seed_and_chain(
    base_config: ExperimentConfig, spy_builder: Any
) -> None:
    records = run_experiment(base_config, build=spy_builder)

    _assert_stamped(records, base_config)


def test_run_experiment_builds_the_configured_detector_per_seed(
    base_config: ExperimentConfig, spy_builder: Any
) -> None:
    run_experiment(base_config, build=spy_builder)

    assert spy_builder.calls
    assert all(call == base_config.detector for call in spy_builder.calls)
    assert len(spy_builder.calls) >= len(base_config.seeds)


def test_run_experiment_is_reproducible(base_config: ExperimentConfig) -> None:
    config = _with(base_config, attack=PGD)

    first = run_experiment(config)
    second = run_experiment(config)

    for seed, chain in _expected_keys(config):
        for name in ("auroc", "tpr_at_fpr"):
            assert _metric(first, seed, chain, name) == pytest.approx(
                _metric(second, seed, chain, name)
            )


def test_run_experiment_with_pgd_does_not_raise_auroc(
    base_config: ExperimentConfig, spy_builder: Any
) -> None:
    config = _with(base_config, seeds=[0])
    attacked_config = _with(config, attack=PGD)

    clean = run_experiment(config)
    attacked = run_experiment(attacked_config, build=spy_builder)

    _assert_stamped(attacked, attacked_config)
    assert all(call == config.detector for call in spy_builder.calls)
    # Only generated images are pushed towards "real", so separability can only drop.
    assert _metric(attacked, 0, "clean", "auroc") <= _metric(clean, 0, "clean", "auroc") + 0.02


def test_run_experiment_with_preprocess_defense(
    base_config: ExperimentConfig, spy_builder: Any
) -> None:
    defense = DefenseConfig(kind="preprocess", preprocess=[JpegOp(op="jpeg", quality=75)])
    config = _with(base_config, defense=defense, attack=PGD)

    records = run_experiment(config, build=spy_builder)

    _assert_stamped(records, config)
    assert all(call == config.detector for call in spy_builder.calls)


def test_run_experiment_adaptive_attack_through_preprocess_defense(
    base_config: ExperimentConfig, spy_builder: Any
) -> None:
    defense = DefenseConfig(kind="preprocess", preprocess=[JpegOp(op="jpeg", quality=75)])
    attack = AttackConfig(kind="pgd", steps=2, adaptive=True)
    config = _with(base_config, defense=defense, attack=attack)

    records = run_experiment(config, build=spy_builder)

    _assert_stamped(records, config)
    assert all(call == config.detector for call in spy_builder.calls)


def test_run_experiment_builds_surrogates_when_listed(
    base_config: ExperimentConfig, spy_builder: Any
) -> None:
    # A distinct input size tells the surrogate's config apart from the target's.
    surrogate = DetectorConfig(name="tiny", input_size=24)
    attack = AttackConfig(kind="pgd", steps=2, surrogates=[surrogate])
    config = _with(base_config, attack=attack)

    records = run_experiment(config, build=spy_builder)

    _assert_stamped(records, config)
    assert spy_builder.calls.count(surrogate) >= len(config.seeds)
    assert spy_builder.calls.count(config.detector) >= len(config.seeds)
    assert set(map(repr, spy_builder.calls)) == {repr(surrogate), repr(config.detector)}


def test_run_experiment_with_diverse_input_attack(base_config: ExperimentConfig) -> None:
    config = _with(base_config, seeds=[0], attack=AttackConfig(kind="di", steps=2))

    records = run_experiment(config)

    _assert_stamped(records, config)


def test_seed_placeholder_in_checkpoints_selects_one_checkpoint_per_seed(base_config, tmp_path):
    target = base_config.detector.model_copy(update={"checkpoint": tmp_path / "head-s{seed}.pt"})
    surrogate = DetectorConfig(name="tiny", input_size=24, checkpoint=tmp_path / "sur-{seed}.pt")
    attack = PGD.model_copy(update={"surrogates": [surrogate]})
    config = base_config.model_copy(update={"detector": target, "attack": attack})
    # The checkpoint files do not exist; the spy records the request and builds without them.
    calls: list[DetectorConfig] = []

    def spy(detector_config: DetectorConfig) -> Detector:
        calls.append(detector_config)
        return build_detector(detector_config.model_copy(update={"checkpoint": None}))

    run_experiment(config, build=spy)
    checkpoints = {call.checkpoint.name for call in calls if call.checkpoint is not None}
    expected = {f"head-s{seed}.pt" for seed in config.seeds} | {
        f"sur-{seed}.pt" for seed in config.seeds
    }
    assert checkpoints == expected
