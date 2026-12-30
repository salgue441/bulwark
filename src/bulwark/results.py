"""Stamped run records, the JSON Lines results log and seed-aggregated report tables."""

import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from bulwark.metrics import mean_std

STAMPED_PACKAGES: tuple[str, ...] = (
    "torch",
    "numpy",
    "pillow",
    "scikit-learn",
    "open-clip-torch",
    "timm",
)
"""Distributions whose versions are stamped on every run record."""

DEFAULT_REPORT_METRICS: tuple[str, ...] = ("auroc", "tpr_at_fpr")
"""Metrics shown by :func:`render_markdown` unless others are requested."""

GROUPING_FIELDS: tuple[str, ...] = (
    "experiment",
    "config_hash",
    "dataset",
    "detector",
    "defense",
    "attack",
    "processing",
)
"""Record fields that identify one cell of the grid; seeds of the same cell are aggregated."""

type GitRunner = Callable[[list[str]], str]
"""Runs ``git`` with the given arguments and returns its stdout, raising on failure."""


class RunRecord(BaseModel):
    """One evaluated cell for one seed, stamped with everything needed to reproduce it.

    Attributes:
        run_id: Unique identifier of the record.
        timestamp: ISO 8601 time the record was produced.
        experiment: Experiment name.
        config_hash: Hash of the experiment config.
        git_sha: Commit of the code, or ``"unknown"``.
        git_dirty: Whether the working tree had uncommitted changes (or could not be checked).
        seed: Seed of the run.
        dataset: Dataset identifier.
        detector: Detector identifier.
        defense: Defense identifier.
        attack: Attack identifier.
        processing: Name of the processing chain.
        metrics: Metric name to value.
        versions: Package name to installed version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    timestamp: str
    experiment: str
    config_hash: str
    git_sha: str
    git_dirty: bool
    seed: int
    dataset: str
    detector: str
    defense: str
    attack: str
    processing: str
    metrics: dict[str, float]
    versions: dict[str, str]


def append_record(path: Path, record: RunRecord) -> None:
    """Append one record to a JSON Lines log, creating parent directories.

    Args:
        path: The log file.
        record: The record to append.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(record.model_dump_json() + "\n")


def read_records(path: Path) -> list[RunRecord]:
    """Read every record of a JSON Lines log.

    Args:
        path: The log file; a missing file reads as empty.

    Returns:
        The records in file order.

    Raises:
        pydantic.ValidationError: If a line is not a valid record.
    """
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [RunRecord.model_validate_json(line) for line in lines if line.strip()]


def _run_git(args: list[str]) -> str:
    completed = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, timeout=30
    )
    return completed.stdout


def git_state(runner: GitRunner = _run_git) -> tuple[str, bool]:
    """Report the current commit and whether the working tree is dirty.

    Args:
        runner: Executes a git argument list and returns stdout; injected so tests never shell
            out.

    Returns:
        ``(sha, dirty)``. Any failure to run git yields ``("unknown", True)``, since an unknown
        tree cannot be vouched for.
    """
    try:
        sha = runner(["rev-parse", "HEAD"]).strip()
        status = runner(["status", "--porcelain"])
    except (subprocess.SubprocessError, OSError):
        return "unknown", True
    return sha, bool(status.strip())


def package_versions(names: Iterable[str] = STAMPED_PACKAGES) -> dict[str, str]:
    """Look up installed distribution versions.

    Args:
        names: Distribution names.

    Returns:
        Name to version, with ``"missing"`` for distributions that are not installed.
    """
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "missing"
    return versions


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """One cell of the grid aggregated over seeds.

    Attributes:
        experiment: Experiment name.
        config_hash: Hash of the experiment config the records ran under.
        dataset: Dataset identifier.
        detector: Detector identifier.
        defense: Defense identifier.
        attack: Attack identifier.
        processing: Processing chain name.
        n_seeds: Number of distinct seeds aggregated.
        metrics: Metric name to ``(mean, std)`` over those seeds.
    """

    experiment: str
    config_hash: str
    dataset: str
    detector: str
    defense: str
    attack: str
    processing: str
    n_seeds: int
    metrics: Mapping[str, tuple[float, float]]


def summarize_runs(records: Iterable[RunRecord]) -> list[SummaryRow]:
    """Aggregate records over seeds, one row per cell.

    A cell is one combination of :data:`GROUPING_FIELDS`. Within a cell each seed counts once:
    the record with the latest timestamp wins, so a rerun replaces its earlier result instead of
    being pooled with it.

    Args:
        records: Records to aggregate.

    Returns:
        Rows in order of each cell's first record. Each metric present in a cell's records
        becomes ``(mean, sample std)`` over the seeds that report it.

    Raises:
        ValueError: If a record's timestamp is not ISO 8601.
    """
    groups: dict[tuple[str, ...], dict[int, RunRecord]] = {}
    for record in records:
        key = tuple(getattr(record, field) for field in GROUPING_FIELDS)
        by_seed = groups.setdefault(key, {})
        current = by_seed.get(record.seed)
        if current is None or _recorded_at(record) > _recorded_at(current):
            by_seed[record.seed] = record
    return [_summarize_group(key, list(by_seed.values())) for key, by_seed in groups.items()]


def _recorded_at(record: RunRecord) -> datetime:
    # Parsed rather than compared as text, so differing UTC offsets still order correctly.
    return datetime.fromisoformat(record.timestamp)


def clean_tree_only(records: Iterable[RunRecord]) -> list[RunRecord]:
    """Keep only records produced from a clean working tree.

    Args:
        records: Records to filter.

    Returns:
        The records without ``git_dirty``, in their original order; the published table is
        built from these alone.
    """
    return [record for record in records if not record.git_dirty]


def _summarize_group(key: tuple[str, ...], group: list[RunRecord]) -> SummaryRow:
    values: dict[str, list[float]] = {}
    for record in group:
        for name, value in record.metrics.items():
            values.setdefault(name, []).append(value)
    experiment, hash_, dataset, detector, defense, attack, processing = key
    return SummaryRow(
        experiment=experiment,
        config_hash=hash_,
        dataset=dataset,
        detector=detector,
        defense=defense,
        attack=attack,
        processing=processing,
        n_seeds=len(group),
        metrics={name: mean_std(series) for name, series in values.items()},
    )


def _format_stat(stat: tuple[float, float] | None) -> str:
    if stat is None:
        return "n/a"
    mean, std = stat
    return f"{mean:.3f} ± {std:.3f}"


def render_markdown(
    rows: Sequence[SummaryRow], metrics: Sequence[str] = DEFAULT_REPORT_METRICS
) -> str:
    """Render summary rows as a Markdown table.

    Args:
        rows: Rows from :func:`summarize_runs`.
        metrics: Metric columns, in order; a metric a row lacks shows as ``n/a``.

    Returns:
        The table, one line per row after the header and separator, with a config-hash
        column and each metric as
        ``mean ± std`` to three decimals.
    """
    header = [*GROUPING_FIELDS, "seeds", *metrics]
    lines = [_table_line(header), _table_line(["---"] * len(header))]
    for row in rows:
        labels = [row.experiment, row.config_hash, row.dataset, row.detector, row.defense]
        labels.append(row.attack)
        cells = [*labels, row.processing, str(row.n_seeds)]
        cells += [_format_stat(row.metrics.get(name)) for name in metrics]
        lines.append(_table_line(cells))
    return "\n".join(lines) + "\n"


def _table_line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"
