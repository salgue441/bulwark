import json
import re
import subprocess
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import pytest

from bulwark import results
from bulwark.results import (
    RunRecord,
    append_record,
    git_state,
    package_versions,
    read_records,
    render_markdown,
    summarize_runs,
)


def make_record(
    *,
    seed: int = 0,
    processing: str = "clean",
    experiment: str = "exp",
    auroc: float = 0.8,
    tpr: float = 0.4,
) -> RunRecord:
    return RunRecord(
        run_id=f"{experiment}-{processing}-{seed}",
        timestamp="2026-01-01T00:00:00+00:00",
        experiment=experiment,
        config_hash="0123456789ab",
        git_sha="abc123",
        git_dirty=False,
        seed=seed,
        dataset="synthetic",
        detector="tiny",
        defense="none",
        attack="pgd",
        processing=processing,
        metrics={"auroc": auroc, "tpr_at_fpr": tpr},
        versions={"numpy": "2.0.0"},
    )


# --- JSONL log --------------------------------------------------------------------------------


def test_read_records_of_missing_log_is_empty(tmp_path: Path) -> None:
    assert read_records(tmp_path / "missing.jsonl") == []


def test_append_record_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "log.jsonl"
    append_record(path, make_record())
    assert path.is_file()


def test_records_round_trip_through_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    records = [make_record(seed=0), make_record(seed=1, processing="light", auroc=0.6)]
    for record in records:
        append_record(path, record)
    assert read_records(path) == records


def test_append_record_writes_one_json_object_per_line(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    append_record(path, make_record(seed=0))
    append_record(path, make_record(seed=1))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["seed"] for line in lines] == [0, 1]


def test_append_record_keeps_existing_rows(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    append_record(path, make_record(seed=0))
    before = path.read_text(encoding="utf-8")
    append_record(path, make_record(seed=1))
    assert path.read_text(encoding="utf-8").startswith(before)


# --- git_state --------------------------------------------------------------------------------


def fake_git(status_output: str) -> Callable[[list[str]], str]:
    def runner(args: list[str]) -> str:
        if "rev-parse" in args:
            return "abc123def456\n"
        return status_output

    return runner


def test_git_state_reports_clean_tree() -> None:
    assert git_state(runner=fake_git("")) == ("abc123def456", False)


def test_git_state_reports_dirty_tree() -> None:
    assert git_state(runner=fake_git(" M src/bulwark/config.py\n")) == ("abc123def456", True)


@pytest.mark.parametrize(
    "error",
    [
        subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
        FileNotFoundError("git"),
        OSError("no git"),
    ],
)
def test_git_state_on_failure_is_unknown_and_dirty(error: Exception) -> None:
    def runner(args: list[str]) -> str:
        raise error

    assert git_state(runner=runner) == ("unknown", True)


# --- package_versions -------------------------------------------------------------------------


def test_package_versions_reports_installed_versions() -> None:
    assert package_versions(["numpy", "pillow"]) == {
        "numpy": version("numpy"),
        "pillow": version("pillow"),
    }


def test_package_versions_marks_missing_packages() -> None:
    assert package_versions(["surely-not-installed-pkg-xyz"]) == {
        "surely-not-installed-pkg-xyz": "missing"
    }


# --- summarize_runs and render_markdown -------------------------------------------------------


@pytest.fixture
def records() -> list[RunRecord]:
    return [
        make_record(seed=0, processing="clean", auroc=0.8, tpr=0.4),
        make_record(seed=1, processing="clean", auroc=0.9, tpr=0.6),
        make_record(seed=0, processing="light", auroc=0.7, tpr=0.2),
    ]


def test_summarize_runs_groups_seeds_of_the_same_cell(records: list[RunRecord]) -> None:
    rows = summarize_runs(records)
    assert sorted(row.n_seeds for row in rows) == [1, 2]


@pytest.mark.parametrize(
    "field",
    [
        {"experiment": "other"},
        {"dataset": "other"},
        {"detector": "other"},
        {"defense": "other"},
        {"attack": "other"},
        {"processing": "other"},
    ],
)
def test_summarize_runs_separates_cells_that_differ_in_a_grouping_field(
    field: dict[str, str],
) -> None:
    base = make_record(seed=0)
    other = base.model_copy(update={**field, "seed": 1})
    assert len(summarize_runs([base, other])) == 2


def test_run_record_generator_defaults_to_all() -> None:
    assert make_record().generator == "all"


def test_run_record_generator_round_trips_through_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    record = RunRecord.model_validate({**make_record().model_dump(), "generator": "gen_a"})
    append_record(path, record)
    assert read_records(path) == [record]
    assert read_records(path)[0].generator == "gen_a"


def test_summarize_runs_separates_cells_that_differ_only_in_generator() -> None:
    pooled = make_record(seed=0)
    per_generator = RunRecord.model_validate(
        {**pooled.model_dump(), "run_id": "per-generator", "generator": "gen_a"}
    )

    rows = summarize_runs([pooled, per_generator])

    assert len(rows) == 2
    assert all(row.n_seeds == 1 for row in rows)


def test_summarize_runs_separates_cells_that_differ_only_in_config_hash() -> None:
    base = make_record(seed=0)
    other = base.model_copy(update={"config_hash": "fedcba987654", "run_id": "other"})

    rows = summarize_runs([base, other])

    assert len(rows) == 2
    assert {row.config_hash for row in rows} == {"0123456789ab", "fedcba987654"}
    assert all(row.n_seeds == 1 for row in rows)


def test_summarize_runs_counts_a_rerun_seed_once_with_the_latest_record_winning() -> None:
    older = make_record(seed=0, auroc=0.2).model_copy(
        update={"run_id": "old", "timestamp": "2026-01-01T00:00:00+00:00"}
    )
    newer = make_record(seed=0, auroc=0.9).model_copy(
        update={"run_id": "new", "timestamp": "2026-03-01T00:00:00+00:00"}
    )

    # The newer record comes first in the log: order must not decide, the timestamp does.
    (row,) = summarize_runs([newer, older])

    assert row.n_seeds == 1
    assert row.metrics["auroc"] == pytest.approx((0.9, 0.0))


def test_summarize_runs_n_seeds_counts_distinct_seeds() -> None:
    first = make_record(seed=0, auroc=0.6).model_copy(
        update={"run_id": "a", "timestamp": "2026-01-01T00:00:00+00:00"}
    )
    rerun = make_record(seed=0, auroc=0.8).model_copy(
        update={"run_id": "b", "timestamp": "2026-02-01T00:00:00+00:00"}
    )
    other_seed = make_record(seed=1, auroc=1.0)

    (row,) = summarize_runs([first, rerun, other_seed])

    assert row.n_seeds == 2
    assert row.metrics["auroc"][0] == pytest.approx(0.9)


def test_clean_tree_only_drops_dirty_records() -> None:
    clean = make_record(seed=0)
    dirty = make_record(seed=1).model_copy(update={"git_dirty": True})

    assert results.clean_tree_only([clean, dirty, clean]) == [clean, clean]


def test_clean_tree_only_of_no_records_is_empty() -> None:
    assert results.clean_tree_only([]) == []


def test_render_markdown_shows_the_config_hash(records: list[RunRecord]) -> None:
    table = render_markdown(summarize_runs(records))
    assert "0123456789ab" in table


def test_summarize_runs_of_no_records_is_empty() -> None:
    assert summarize_runs([]) == []


def test_render_markdown_formats_mean_and_std_to_three_decimals(
    records: list[RunRecord],
) -> None:
    table = render_markdown(summarize_runs(records))
    assert "0.850 ± 0.071" in table
    assert "0.500 ± 0.141" in table


def test_render_markdown_shows_zero_std_for_single_seed(records: list[RunRecord]) -> None:
    table = render_markdown(summarize_runs(records))
    assert "0.700 ± 0.000" in table
    assert "0.200 ± 0.000" in table


def test_render_markdown_is_a_markdown_table(records: list[RunRecord]) -> None:
    lines = render_markdown(summarize_runs(records)).strip().splitlines()
    assert all(line.startswith("|") for line in lines)
    assert re.fullmatch(r"\|(\s*:?-{3,}:?\s*\|)+", lines[1].replace(" ", ""))
    assert len(lines) == 2 + 2


def test_render_markdown_labels_each_cell(records: list[RunRecord]) -> None:
    table = render_markdown(summarize_runs(records))
    assert "clean" in table
    assert "light" in table


def test_render_markdown_includes_only_requested_metrics(records: list[RunRecord]) -> None:
    table = render_markdown(summarize_runs(records), metrics=("auroc",))
    assert "0.850 ± 0.071" in table
    assert "0.500 ± 0.141" not in table
