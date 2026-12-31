"""The ``bulwark`` command line.

This is the only module that writes to the terminal. Every command is a thin edge over the
library: it loads configuration, calls into the package and reports the outcome.
"""

import io
import sys
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError

from bulwark.config import ExperimentConfig, config_hash, load_config
from bulwark.data.manifest import (
    ManifestRow,
    assign_splits,
    manifest_hash,
    read_manifest,
    scan_images,
    write_manifest,
)
from bulwark.data.synthetic import make_synthetic_dataset
from bulwark.evaluate import SEED_PLACEHOLDER, load_split, run_experiment
from bulwark.models.registry import build_detector, save_head
from bulwark.results import (
    append_record,
    clean_tree_only,
    read_records,
    render_markdown,
    summarize_runs,
)
from bulwark.seeding import seed_everything
from bulwark.train import TrainResult, make_loader, train_head

app = typer.Typer(
    help="Robustness benchmark for AI-generated image detectors.", no_args_is_help=True
)
"""The typer application behind the ``bulwark`` console script."""

_LABELS = {"real": 0, "fake": 1}


@app.callback()
def _utf8_output() -> None:
    """Write UTF-8 to stdout whatever the platform's default encoding."""
    # Report tables contain "±", which Windows consoles and pipes mangle under a legacy code page.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")


ConfigArg = Annotated[Path, typer.Argument(help="Experiment YAML file.")]


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=1)


def _load(path: Path) -> ExperimentConfig:
    try:
        return load_config(path)
    except OSError as error:
        raise _fail(f"cannot read config {path}: {error}") from error
    except (yaml.YAMLError, ValidationError) as error:
        raise _fail(f"invalid config {path}: {error}") from error


@app.command()
def synth(
    out: Annotated[Path, typer.Argument(help="Directory to write the dataset into.")],
    per_class: Annotated[int, typer.Option(help="Images per class.")] = 200,
    size: Annotated[int, typer.Option(help="Image side in pixels.")] = 64,
    seed: Annotated[int, typer.Option(help="Generation seed.")] = 0,
) -> None:
    """Write the synthetic smoke dataset."""
    manifest = make_synthetic_dataset(out, per_class=per_class, size=size, seed=seed)
    typer.echo(f"wrote {2 * per_class} images and {manifest}")


@app.command()
def manifest(  # noqa: PLR0913 -- one parameter per documented CLI option.
    directory: Annotated[Path, typer.Argument(help="Directory of images to scan.")],
    *,
    out: Annotated[Path, typer.Option(help="Manifest CSV to write.")],
    label: Annotated[str, typer.Option(help="real or fake.")],
    source: Annotated[str, typer.Option(help="Where the images come from.")],
    generator: Annotated[str, typer.Option(help="Generator name.")] = "",
    append: Annotated[bool, typer.Option(help="Add to an existing manifest.")] = False,
) -> None:
    """Scan a directory of images into a manifest."""
    if label not in _LABELS:
        raise _fail(f"--label must be one of {sorted(_LABELS)}, got {label!r}")
    try:
        rows = scan_images(
            directory, out.parent, label=_LABELS[label], source=source, generator=generator
        )
    except (FileNotFoundError, ValueError) as error:
        raise _fail(str(error)) from error
    existing: list[ManifestRow] = read_manifest(out) if append and out.exists() else []
    write_manifest([*existing, *rows], out)
    typer.echo(f"wrote {len(rows)} rows to {out} ({len(existing) + len(rows)} in total)")


@app.command()
def splits(config_path: ConfigArg) -> None:
    """Print split sizes per generator and the manifest hash."""
    data = _load(config_path).data
    rows = read_manifest(data.manifest)
    for name, split_rows in assign_splits(rows, data.splits, data.split_seed).items():
        counts = Counter(row.generator or "-" for row in split_rows)
        detail = ", ".join(f"{generator}: {count}" for generator, count in sorted(counts.items()))
        typer.echo(f"{name}: {len(split_rows)} ({detail})")
    typer.echo(f"manifest hash: {manifest_hash(rows)}")


@app.command(name="hash")
def hash_config(config_path: ConfigArg) -> None:
    """Print the config hash."""
    typer.echo(config_hash(_load(config_path)))


@app.command()
def train(
    config_path: ConfigArg,
    seed: Annotated[int, typer.Option(help="Training seed.")],
    out: Annotated[
        Path, typer.Option(help="Where to save the trained head; {seed} is replaced by the seed.")
    ],
) -> None:
    """Train the detector head (augmented when defense.kind is augment) and save it."""
    config = _load(config_path)
    out = Path(str(out).replace(SEED_PLACEHOLDER, str(seed)))
    result = _train(config, seed, out)
    typer.echo(
        f"best epoch {result.best_epoch} with validation AUROC {result.best_val_auroc:.3f}; "
        f"saved head to {out}"
    )


def _train(config: ExperimentConfig, seed: int, out: Path) -> TrainResult:
    seed_everything(seed)
    # Training produces the checkpoint, so the configured one is not loaded.
    detector = build_detector(config.detector.model_copy(update={"checkpoint": None}))
    augment = config.defense.augment if config.defense.kind == "augment" else None
    train_rows, root = load_split(config.data, "train")
    val_rows, _ = load_split(config.data, "val")
    canvas, batch_size = config.data.canvas, config.training.batch_size
    # Training sees the same canvas transform as evaluation, so the head fits what it scores.
    resize_side = config.data.crop_resize_side
    train_loader = make_loader(
        train_rows,
        root,
        canvas,
        batch_size=batch_size,
        shuffle=True,
        augment=augment,
        seed=seed,
        resize_side=resize_side,
    )
    val_loader = make_loader(
        val_rows, root, canvas, batch_size=batch_size, shuffle=False, resize_side=resize_side
    )
    result = train_head(
        detector,
        lambda: train_loader,
        lambda: val_loader,
        epochs=config.training.epochs,
        lr=config.training.lr,
        device=config.device,
    )
    save_head(detector, out)
    return result


@app.command()
def evaluate(config_path: ConfigArg) -> None:
    """Run the experiment, append its records to the log and print the table."""
    config = _load(config_path)
    records = run_experiment(config)
    for record in records:
        append_record(config.results_log, record)
    typer.echo(render_markdown(summarize_runs(records)))
    typer.echo(f"appended {len(records)} records to {config.results_log}")


@app.command()
def report(
    log: Annotated[Path, typer.Argument(help="Results log.")] = Path("results/log.jsonl"),
    out: Annotated[Path | None, typer.Option(help="Also write the table here.")] = None,
    clean_only: Annotated[
        bool, typer.Option("--clean-only", help="Drop records from a dirty working tree.")
    ] = False,
) -> None:
    """Render the seed-aggregated table of a results log."""
    records = read_records(log)
    if clean_only:
        records = clean_tree_only(records)
    table = render_markdown(summarize_runs(records))
    typer.echo(table)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table, encoding="utf-8")
