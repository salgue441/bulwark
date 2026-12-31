import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from bulwark import evaluate as evaluate_module
from bulwark.config import (
    AttackConfig,
    DataConfig,
    DefenseConfig,
    DetectorConfig,
    ExperimentConfig,
    JpegOp,
    SplitFractions,
    config_hash,
)
from bulwark.data import dataset as dataset_module
from bulwark.data.manifest import ManifestRow, assign_splits, read_manifest, write_manifest
from bulwark.evaluate import load_split, run_experiment
from bulwark.models.base import Detector
from bulwark.models.registry import build_detector
from bulwark.processing import Chain
from bulwark.results import RunRecord
from bulwark.seeding import derive_seed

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


def test_load_split_caps_at_max_images_within_the_split(base_config: ExperimentConfig) -> None:
    data = base_config.data
    full = assign_splits(read_manifest(data.manifest), data.splits, data.split_seed)["test"]
    limited = DataConfig(**{**data.model_dump(), "max_images": 3})

    rows, _ = load_split(limited, "test")

    assert len(full) > 3
    assert len(rows) == 3
    assert set(rows) <= set(full)


# Every row lands in the test split, so these cases exercise only the max_images subset.
ALL_TEST = SplitFractions(train=0.0, val=0.0, test=1.0)
GENERATORS = ("gen_a", "gen_b", "gen_c", "gen_d")


def _manifest(tmp_path: Path, *, fakes_per_generator: int, reals: int) -> Path:
    # "fake/..." sorts before "real/...", and gen_a before the other generators, so the first
    # rows by path are all generated images from a single generator.
    rows = [
        ManifestRow(f"fake/{generator}/{index:03d}.png", 1, "lab", generator)
        for generator in GENERATORS
        for index in range(fakes_per_generator)
    ] + [ManifestRow(f"real/{index:03d}.png", 0, "photos", "camera") for index in range(reals)]
    path = tmp_path / "manifest.csv"
    write_manifest(rows, path)
    return path


def _capped(manifest: Path, max_images: int, split_seed: int = 0) -> DataConfig:
    return DataConfig(
        manifest=manifest, splits=ALL_TEST, split_seed=split_seed, max_images=max_images
    )


def _labels(rows: list[ManifestRow]) -> list[int]:
    return sorted(row.label for row in rows)


def _first_by_subsample_order(
    rows: list[ManifestRow], label: int, count: int, split_seed: int
) -> list[ManifestRow]:
    of_label = [row for row in rows if row.label == label]
    return sorted(of_label, key=lambda row: derive_seed(split_seed, "subsample", row.path))[:count]


def test_load_split_max_images_is_class_balanced(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=5, reals=20)

    rows, _ = load_split(_capped(manifest, 10), "test")

    assert _labels(rows) == [0] * 5 + [1] * 5


def test_load_split_max_images_fills_a_label_shortfall_from_the_other_label(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=5, reals=2)

    rows, _ = load_split(_capped(manifest, 10), "test")

    assert _labels(rows) == [0] * 2 + [1] * 8


def test_load_split_max_images_above_split_size_keeps_every_row(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=1, reals=2)

    rows, _ = load_split(_capped(manifest, 10), "test")

    assert rows == read_manifest(manifest)


def test_load_split_max_images_rows_are_sorted_by_path(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=5, reals=20)

    rows, _ = load_split(_capped(manifest, 10), "test")

    assert [row.path for row in rows] == sorted(row.path for row in rows)


def test_load_split_max_images_is_deterministic(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=5, reals=20)

    first, _ = load_split(_capped(manifest, 10), "test")
    second, _ = load_split(_capped(manifest, 10), "test")

    assert first == second


def test_load_split_max_images_subset_depends_on_split_seed(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=5, reals=20)

    seed_zero, _ = load_split(_capped(manifest, 10, split_seed=0), "test")
    seed_one, _ = load_split(_capped(manifest, 10, split_seed=1), "test")

    assert set(seed_zero) != set(seed_one)


@pytest.mark.parametrize("split_seed", [0, 7])
def test_load_split_max_images_picks_rows_in_subsample_seed_order(
    tmp_path: Path, split_seed: int
) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=5, reals=20)
    every_row = read_manifest(manifest)
    expected = sorted(
        _first_by_subsample_order(every_row, 1, 4, split_seed)
        + _first_by_subsample_order(every_row, 0, 4, split_seed),
        key=lambda row: row.path,
    )

    rows, _ = load_split(_capped(manifest, 8, split_seed=split_seed), "test")

    assert rows == expected


def test_load_split_max_images_is_not_the_first_rows_by_path(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, fakes_per_generator=5, reals=20)
    every_row = read_manifest(manifest)
    first_fakes_by_path = [row for row in every_row if row.label == 1][:4]

    rows, _ = load_split(_capped(manifest, 8), "test")
    fakes = [row for row in rows if row.label == 1]

    assert len(fakes) == 4
    assert fakes != first_fakes_by_path
    # The subset spans generators instead of the alphabetically first directory.
    assert len({row.generator for row in fakes}) > 1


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


# --- attack.targets ---------------------------------------------------------------------------


class _RecordingAttack:
    """Wraps the real attack and records the labels of every image it is asked to perturb."""

    def __init__(self, inner: Any, log: list[int]) -> None:
        self.inner = inner
        self.log = log

    def __call__(self, images: Any, labels: Any, /) -> Any:
        self.log.extend(int(label) for label in labels)
        return self.inner(images, labels)


def _record_attacked_labels(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    log: list[int] = []
    real_build_attack = evaluate_module.build_attack

    def build_attack(*args: Any, **kwargs: Any) -> _RecordingAttack:
        return _RecordingAttack(real_build_attack(*args, **kwargs), log)

    monkeypatch.setattr(evaluate_module, "build_attack", build_attack)
    return log


def _test_labels(config: ExperimentConfig) -> list[int]:
    rows, _ = load_split(config.data, "test")
    return sorted(row.label for row in rows)


def test_run_experiment_targets_all_attacks_real_images_too(
    base_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    attack = AttackConfig(kind="pgd", steps=2, targets="all")
    config = _with(base_config, seeds=[0], attack=attack)
    attacked = _record_attacked_labels(monkeypatch)

    run_experiment(config)

    assert sorted(attacked) == _test_labels(config)
    assert 0 in attacked


def test_run_experiment_targets_generated_leaves_real_images_untouched(
    base_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    attack = AttackConfig(kind="pgd", steps=2, targets="generated")
    config = _with(base_config, seeds=[0], attack=attack)
    attacked = _record_attacked_labels(monkeypatch)

    run_experiment(config)

    assert attacked
    assert set(attacked) == {1}
    assert len(attacked) == _test_labels(config).count(1)


# --- data.canvas_mode -------------------------------------------------------------------------


def test_run_experiment_resize_crop_loads_canvases_with_resize_side(
    base_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = DataConfig(
        **{**base_config.data.model_dump(), "canvas_mode": "resize_crop", "resize_side": 40}
    )
    config = _with(base_config, seeds=[0], data=data)
    resize_sides: list[int | None] = []
    real_load_canvas = dataset_module.load_canvas

    def load_canvas(*args: Any, **kwargs: Any) -> Any:
        resize_sides.append(kwargs.get("resize_side"))
        return real_load_canvas(*args, **kwargs)

    monkeypatch.setattr(dataset_module, "load_canvas", load_canvas)

    run_experiment(config)

    assert resize_sides
    assert set(resize_sides) == {40}


def test_run_experiment_crop_mode_loads_canvases_without_resize_side(
    base_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _with(base_config, seeds=[0])
    resize_sides: list[int | None] = []
    real_load_canvas = dataset_module.load_canvas

    def load_canvas(*args: Any, **kwargs: Any) -> Any:
        resize_sides.append(kwargs.get("resize_side"))
        return real_load_canvas(*args, **kwargs)

    monkeypatch.setattr(dataset_module, "load_canvas", load_canvas)

    run_experiment(config)

    assert resize_sides
    assert set(resize_sides) == {None}


# --- evaluation.per_generator -----------------------------------------------------------------

TWO_GENERATORS = ("gen_a", "gen_b")


@pytest.fixture
def two_generator_manifest(synthetic_manifest: Path, tmp_path: Path) -> Path:
    """The synthetic images copied under tmp_path, generated ones split across two generators."""
    root = tmp_path / "two-generators"
    rows = []
    fake_index = 0
    for row in read_manifest(synthetic_manifest):
        target = root / row.path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(synthetic_manifest.parent / row.path, target)
        if row.label == 1:
            generator = TWO_GENERATORS[fake_index % 2]
            fake_index += 1
            rows.append(ManifestRow(row.path, 1, row.source, generator))
        else:
            rows.append(row)
    manifest = root / "manifest.csv"
    write_manifest(rows, manifest)
    return manifest


@pytest.fixture
def two_generator_config(
    base_config: ExperimentConfig, two_generator_manifest: Path
) -> ExperimentConfig:
    data = DataConfig(
        manifest=two_generator_manifest, canvas=base_config.data.canvas, splits=ALL_TEST
    )
    return _with(base_config, seeds=[0, 1], data=data)


def _per_generator(config: ExperimentConfig) -> ExperimentConfig:
    evaluation = config.evaluation.model_copy(update={"per_generator": True})
    return _with(config, evaluation=evaluation)


def test_run_experiment_without_per_generator_yields_only_pooled_records(
    two_generator_config: ExperimentConfig,
) -> None:
    records = run_experiment(two_generator_config)

    _assert_stamped(records, two_generator_config)
    assert {record.generator for record in records} == {"all"}


def test_run_experiment_per_generator_adds_one_record_per_generator(
    two_generator_config: ExperimentConfig,
) -> None:
    config = _per_generator(two_generator_config)

    records = run_experiment(config)

    keys = sorted((r.seed, r.processing, r.generator) for r in records)
    expected = sorted(
        (seed, chain, generator)
        for seed in config.seeds
        for chain in config.processing
        for generator in ("all", *TWO_GENERATORS)
    )
    assert keys == expected


def test_run_experiment_per_generator_scores_each_generator_against_every_real_image(
    two_generator_config: ExperimentConfig,
) -> None:
    config = _per_generator(two_generator_config)
    rows, _ = load_split(config.data, "test")
    n_real = sum(row.label == 0 for row in rows)
    n_fake = {g: sum(row.generator == g for row in rows if row.label == 1) for g in TWO_GENERATORS}

    records = run_experiment(config)

    for record in records:
        assert record.metrics["n_real"] == n_real
        if record.generator == "all":
            assert record.metrics["n_fake"] == sum(n_fake.values())
        else:
            assert record.metrics["n_fake"] == n_fake[record.generator]
    assert all(count > 0 for count in n_fake.values())


def test_run_experiment_per_generator_keeps_the_pooled_records_unchanged(
    two_generator_config: ExperimentConfig,
) -> None:
    pooled_only = run_experiment(two_generator_config)
    with_generators = run_experiment(_per_generator(two_generator_config))
    pooled = [r for r in with_generators if r.generator == "all"]

    for seed, chain in _expected_keys(two_generator_config):
        for name in ("auroc", "tpr_at_fpr", "n_real", "n_fake"):
            assert _metric(pooled, seed, chain, name) == pytest.approx(
                _metric(pooled_only, seed, chain, name)
            )


# --- run_experiment with processing_stage: source ---------------------------------------------


def _at_stage(config: ExperimentConfig, stage: str) -> ExperimentConfig:
    # Validated rather than copied, so the stage goes through the schema as a YAML file would.
    return ExperimentConfig.model_validate({**config.model_dump(), "processing_stage": stage})


def _source_size(config: ExperimentConfig) -> tuple[int, int]:
    rows, root = load_split(config.data, "test")
    sizes = set()
    for row in rows:
        with Image.open(root / row.path) as image:
            sizes.add(image.size)
    (size,) = sizes
    return size


def _spy_chain_input_sizes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    original = Chain.__call__

    def spy(self: Chain, image: Image.Image, rng: np.random.Generator, /) -> Image.Image:
        sizes.append(image.size)
        return original(self, image, rng)

    monkeypatch.setattr(Chain, "__call__", spy)
    return sizes


def test_run_experiment_at_source_stage_returns_one_record_per_seed_and_chain(
    base_config: ExperimentConfig,
) -> None:
    config = _at_stage(base_config, "source")

    records = run_experiment(config)

    _assert_stamped(records, config)


def test_run_experiment_at_source_stage_processes_full_resolution_images(
    base_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = base_config.data.canvas
    source_size = _source_size(base_config)
    assert min(source_size) > canvas
    sizes = _spy_chain_input_sizes(monkeypatch)

    run_experiment(_at_stage(base_config, "source"))

    assert sizes
    assert set(sizes) == {source_size}


def test_run_experiment_at_canvas_stage_processes_canvas_images(
    base_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = base_config.data.canvas
    sizes = _spy_chain_input_sizes(monkeypatch)

    run_experiment(_at_stage(base_config, "canvas"))

    assert sizes
    assert set(sizes) == {(canvas, canvas)}


def test_run_experiment_at_source_stage_runs_every_chain_once_per_test_image(
    base_config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, _ = load_split(base_config.data, "test")
    sizes = _spy_chain_input_sizes(monkeypatch)

    run_experiment(_at_stage(base_config, "source"))

    assert len(sizes) == len(base_config.seeds) * len(base_config.processing) * len(rows)


def test_run_experiment_identity_chain_scores_the_same_at_either_stage(
    base_config: ExperimentConfig,
) -> None:
    # The loaded canvas is already 8-bit, so skipping the re-quantisation at the source stage
    # leaves an identity chain's images, and therefore its metrics, unchanged.
    config = _with(base_config, processing={"clean": []})

    at_canvas = run_experiment(_at_stage(config, "canvas"))
    at_source = run_experiment(_at_stage(config, "source"))

    for seed in config.seeds:
        for name in ("auroc", "tpr_at_fpr"):
            assert _metric(at_source, seed, "clean", name) == pytest.approx(
                _metric(at_canvas, seed, "clean", name), abs=1e-9
            )


def test_run_experiment_at_source_stage_is_reproducible(base_config: ExperimentConfig) -> None:
    config = _at_stage(base_config, "source")

    first = run_experiment(config)
    second = run_experiment(config)

    for seed, chain in _expected_keys(config):
        for name in ("auroc", "tpr_at_fpr"):
            assert _metric(first, seed, chain, name) == _metric(second, seed, chain, name)
