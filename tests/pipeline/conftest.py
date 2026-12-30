from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from bulwark.config import (
    AttackConfig,
    DataConfig,
    DetectorConfig,
    EvalConfig,
    ExperimentConfig,
    JpegOp,
    ResizeOp,
    SplitFractions,
    TrainConfig,
)
from bulwark.data.synthetic import make_synthetic_dataset
from bulwark.models.base import Detector
from bulwark.models.registry import build_detector

CANVAS = 32
PER_CLASS = 20
IMAGE_SIZE = 48


@pytest.fixture(scope="session")
def synthetic_manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny separable dataset shared read-only by every pipeline test."""
    root = tmp_path_factory.mktemp("synthetic")
    return make_synthetic_dataset(root, per_class=PER_CLASS, size=IMAGE_SIZE, seed=0)


@pytest.fixture
def base_config(synthetic_manifest: Path, tmp_path: Path) -> ExperimentConfig:
    # Equal val/test fractions keep both splits large enough to contain both classes.
    return ExperimentConfig(
        name="pipeline-test",
        seeds=[0, 1],
        data=DataConfig(
            manifest=synthetic_manifest,
            canvas=CANVAS,
            splits=SplitFractions(train=0.5, val=0.25, test=0.25),
            split_seed=0,
        ),
        detector=DetectorConfig(name="tiny"),
        attack=AttackConfig(kind="none", steps=2),
        processing={
            "clean": [],
            "light": [ResizeOp(op="resize", scale=0.75), JpegOp(op="jpeg", quality=50)],
        },
        evaluation=EvalConfig(target_fpr=0.1, bootstrap=20, batch_size=8),
        training=TrainConfig(epochs=2, lr=0.01, batch_size=8),
        results_log=tmp_path / "results" / "log.jsonl",
        device="cpu",
    )


def _write_config(config: ExperimentConfig, path: Path) -> Path:
    # Absolute paths in the YAML keep the CLI independent of the working directory.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")
    return path


@pytest.fixture
def write_config() -> Callable[[ExperimentConfig, Path], Path]:
    return _write_config


@pytest.fixture
def config_yaml(base_config: ExperimentConfig, tmp_path: Path) -> Path:
    return _write_config(base_config, tmp_path / "configs" / "experiment.yaml")


class SpyBuilder:
    """A ``build`` stand-in that records every DetectorConfig it is asked to build."""

    def __init__(self, inner: Callable[[DetectorConfig], Detector] = build_detector) -> None:
        self.inner = inner
        self.calls: list[DetectorConfig] = []

    def __call__(self, config: DetectorConfig) -> Detector:
        self.calls.append(config)
        return self.inner(config)


@pytest.fixture
def spy_builder() -> SpyBuilder:
    return SpyBuilder()
