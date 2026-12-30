from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from bulwark.cli import app
from bulwark.config import (
    AugmentConfig,
    DefenseConfig,
    DetectorConfig,
    ExperimentConfig,
    config_hash,
    load_config,
)
from bulwark.data.manifest import assign_splits, manifest_hash, read_manifest
from bulwark.data.synthetic import make_synthetic_dataset
from bulwark.models.registry import build_detector, load_checkpoint
from bulwark.results import RunRecord, append_record, read_records

type WriteConfig = Callable[[ExperimentConfig, Path], Path]


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _ok(runner: CliRunner, *args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


@pytest.fixture
def small_dataset(tmp_path: Path) -> Path:
    return make_synthetic_dataset(tmp_path / "small", per_class=3, size=40, seed=0).parent


# --- synth -----------------------------------------------------------------------------------


def test_synth_writes_dataset_and_manifest(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "synthetic"

    _ok(runner, "synth", str(out), "--per-class", "3", "--size", "40", "--seed", "1")

    rows = read_manifest(out / "manifest.csv")
    assert len(rows) == 6
    assert sorted(row.label for row in rows) == [0, 0, 0, 1, 1, 1]
    assert all((out / row.path).is_file() for row in rows)


# --- manifest --------------------------------------------------------------------------------


def test_manifest_scans_a_directory(runner: CliRunner, small_dataset: Path) -> None:
    out = small_dataset / "scanned.csv"

    _ok(
        runner,
        "manifest",
        str(small_dataset / "real"),
        "--out",
        str(out),
        "--label",
        "real",
        "--source",
        "synth",
    )

    rows = read_manifest(out)
    assert len(rows) == 3
    assert all(row.label == 0 for row in rows)
    assert all(row.source == "synth" for row in rows)
    # Paths are relative to the manifest's own directory.
    assert all(row.path.startswith("real/") for row in rows)
    assert all((small_dataset / row.path).is_file() for row in rows)


def test_manifest_append_adds_rows_and_default_overwrites(
    runner: CliRunner, small_dataset: Path
) -> None:
    out = small_dataset / "scanned.csv"
    common = ["--out", str(out), "--source", "synth"]
    _ok(runner, "manifest", str(small_dataset / "real"), "--label", "real", *common)

    _ok(
        runner,
        "manifest",
        str(small_dataset / "fake"),
        "--label",
        "fake",
        "--generator",
        "gen-x",
        "--append",
        *common,
    )

    rows = read_manifest(out)
    assert len(rows) == 6
    fakes = [row for row in rows if row.label == 1]
    assert len(fakes) == 3
    assert all(row.generator == "gen-x" for row in fakes)
    assert all(row.path.startswith("fake/") for row in fakes)

    _ok(runner, "manifest", str(small_dataset / "fake"), "--label", "fake", *common)

    assert [row.label for row in read_manifest(out)] == [1, 1, 1]


def test_manifest_missing_directory_fails(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "manifest",
            str(tmp_path / "absent"),
            "--out",
            str(tmp_path / "m.csv"),
            "--label",
            "real",
            "--source",
            "synth",
        ],
    )

    assert result.exit_code != 0


# --- splits and hash -------------------------------------------------------------------------


def test_splits_prints_split_names_and_manifest_hash(
    runner: CliRunner, config_yaml: Path, base_config: ExperimentConfig
) -> None:
    rows = read_manifest(base_config.data.manifest)

    output = _ok(runner, "splits", str(config_yaml))

    assert manifest_hash(rows) in output
    for name in ("train", "val", "test"):
        assert name in output
    splits = assign_splits(rows, base_config.data.splits, base_config.data.split_seed)
    generators = {row.generator for split in splits.values() for row in split if row.generator}
    for generator in generators:
        assert generator in output


def test_hash_prints_the_config_hash(runner: CliRunner, config_yaml: Path) -> None:
    output = _ok(runner, "hash", str(config_yaml))

    assert output.strip() == config_hash(load_config(config_yaml))


@pytest.mark.parametrize("command", ["hash", "splits", "evaluate"])
def test_missing_config_fails(runner: CliRunner, tmp_path: Path, command: str) -> None:
    result = runner.invoke(app, [command, str(tmp_path / "missing.yaml")])

    assert result.exit_code != 0


def test_train_missing_config_fails(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["train", str(tmp_path / "missing.yaml"), "--seed", "0", "--out", "h.pt"]
    )

    assert result.exit_code != 0


# --- train -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "defense",
    [DefenseConfig(), DefenseConfig(kind="augment", augment=AugmentConfig(probability=1.0))],
    ids=["plain", "augment"],
)
def test_train_writes_a_loadable_head(
    runner: CliRunner,
    base_config: ExperimentConfig,
    write_config: WriteConfig,
    tmp_path: Path,
    defense: DefenseConfig,
) -> None:
    config_path = write_config(
        base_config.model_copy(update={"defense": defense}), tmp_path / "train.yaml"
    )
    out = tmp_path / "head.pt"

    _ok(runner, "train", str(config_path), "--seed", "0", "--out", str(out))

    assert out.is_file()
    state = torch.load(out, weights_only=True)
    assert set(state) == {"head.weight", "head.bias"}
    detector = build_detector(DetectorConfig(name="tiny"))
    load_checkpoint(detector, out)
    torch.testing.assert_close(detector.head.weight.detach(), state["head.weight"])
    torch.testing.assert_close(detector.head.bias.detach(), state["head.bias"])


# --- evaluate and report ---------------------------------------------------------------------


def test_evaluate_appends_stamped_records_and_prints_table(
    runner: CliRunner, config_yaml: Path, base_config: ExperimentConfig
) -> None:
    log = base_config.results_log
    per_run = len(base_config.seeds) * len(base_config.processing)

    output = _ok(runner, "evaluate", str(config_yaml))

    assert "±" in output
    records = read_records(log)
    assert len(records) == per_run
    assert {r.config_hash for r in records} == {config_hash(load_config(config_yaml))}
    assert {(r.seed, r.processing) for r in records} == {
        (seed, chain) for seed in base_config.seeds for chain in base_config.processing
    }

    _ok(runner, "evaluate", str(config_yaml))

    assert len(read_records(log)) == 2 * per_run


@pytest.fixture
def evaluated_log(runner: CliRunner, config_yaml: Path, base_config: ExperimentConfig) -> Path:
    _ok(runner, "evaluate", str(config_yaml))
    return base_config.results_log


def test_report_prints_seed_aggregated_markdown(runner: CliRunner, evaluated_log: Path) -> None:
    output = _ok(runner, "report", str(evaluated_log))

    assert "±" in output
    assert "|" in output
    assert "clean" in output
    assert "light" in output


def test_report_writes_to_out_file(runner: CliRunner, evaluated_log: Path, tmp_path: Path) -> None:
    out = tmp_path / "table.md"

    _ok(runner, "report", str(evaluated_log), "--out", str(out))

    text = out.read_text(encoding="utf-8")
    assert "±" in text
    assert "|" in text
    assert "clean" in text


def _logged_record(experiment: str, *, dirty: bool) -> RunRecord:
    return RunRecord(
        run_id=f"{experiment}-0",
        timestamp="2026-01-01T00:00:00+00:00",
        experiment=experiment,
        config_hash="0123456789ab",
        git_sha="abc123",
        git_dirty=dirty,
        seed=0,
        dataset="synthetic",
        detector="tiny",
        defense="none",
        attack="none",
        processing="clean",
        metrics={"auroc": 0.75, "tpr_at_fpr": 0.25},
        versions={},
    )


@pytest.fixture
def mixed_log(tmp_path: Path) -> Path:
    log = tmp_path / "mixed.jsonl"
    append_record(log, _logged_record("clean-tree-run", dirty=False))
    append_record(log, _logged_record("dirty-tree-run", dirty=True))
    return log


def test_report_clean_only_excludes_dirty_tree_rows(runner: CliRunner, mixed_log: Path) -> None:
    output = _ok(runner, "report", str(mixed_log), "--clean-only")

    assert "clean-tree-run" in output
    assert "dirty-tree-run" not in output


def test_report_without_clean_only_keeps_dirty_tree_rows(
    runner: CliRunner, mixed_log: Path
) -> None:
    output = _ok(runner, "report", str(mixed_log))

    assert "clean-tree-run" in output
    assert "dirty-tree-run" in output


def test_train_resolves_seed_placeholder_in_out(
    runner: CliRunner, base_config: ExperimentConfig, write_config: WriteConfig, tmp_path: Path
) -> None:
    config_path = write_config(base_config, tmp_path / "train.yaml")

    _ok(runner, "train", str(config_path), "--seed", "1", "--out", str(tmp_path / "h-{seed}.pt"))

    assert (tmp_path / "h-1.pt").is_file()
