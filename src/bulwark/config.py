"""Experiment schema, fraction parsing and the config hash.

Every experiment is described by one YAML file validated into an :class:`ExperimentConfig`. The
schema is strict (unknown fields are rejected, models are frozen) so that two runs with equal
configs are guaranteed to have run the same protocol, which :func:`config_hash` makes checkable.
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

SPLIT_SUM_TOLERANCE = 1e-6
"""How far the three split fractions may sum away from 1 before they are rejected."""


def parse_fraction(value: str | float) -> float:
    """Parse a non-negative fraction written as ``"a/b"``, a decimal string or a number.

    Args:
        value: ``"8/255"``, ``"0.5"`` or a plain number.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the input is malformed, not finite, has a zero denominator or is negative.
    """
    if isinstance(value, str):
        numerator, slash, denominator = value.partition("/")
        if slash:
            top, bottom = float(numerator), float(denominator)
            if bottom == 0.0:
                raise ValueError(f"zero denominator in fraction {value!r}")
            result = top / bottom
        else:
            result = float(value)
    else:
        result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"fraction {value!r} is not finite")
    if result < 0.0:
        raise ValueError(f"fraction {value!r} is negative")
    return result


def _coerce_fraction(value: object) -> float:
    # pydantic only turns ValueError into a validation error, so other input types are
    # rejected here rather than letting float() raise TypeError.
    if isinstance(value, str | int | float):
        return parse_fraction(value)
    raise ValueError(f"expected a fraction, got {type(value).__name__}")


type Fraction = Annotated[float, BeforeValidator(_coerce_fraction)]
"""A float that may be written in configuration as ``"a/b"`` (see :func:`parse_fraction`)."""

# Paths serialise as POSIX so the config hash is the same on every platform.
type ConfigPath = Annotated[Path, PlainSerializer(Path.as_posix, return_type=str, when_used="json")]
"""A filesystem path that serialises with forward slashes."""

_STRICT = ConfigDict(frozen=True, extra="forbid")


class ResizeOp(BaseModel):
    """Rescale both sides by ``scale`` with bilinear resampling.

    Attributes:
        op: Discriminator, always ``"resize"``.
        scale: Factor in ``(0, 1]``.
    """

    model_config = _STRICT

    op: Literal["resize"] = "resize"
    scale: float = Field(gt=0.0, le=1.0)


class JpegOp(BaseModel):
    """Encode and decode as JPEG at ``quality``.

    Attributes:
        op: Discriminator, always ``"jpeg"``.
        quality: JPEG quality in ``[1, 100]``.
    """

    model_config = _STRICT

    op: Literal["jpeg"] = "jpeg"
    quality: int = Field(ge=1, le=100)


class BlurOp(BaseModel):
    """Gaussian blur.

    Attributes:
        op: Discriminator, always ``"blur"``.
        sigma: Gaussian radius in pixels, strictly positive.
    """

    model_config = _STRICT

    op: Literal["blur"] = "blur"
    sigma: float = Field(gt=0.0)


class NoiseOp(BaseModel):
    """Additive Gaussian noise.

    Attributes:
        op: Discriminator, always ``"noise"``.
        std: Standard deviation on the ``[0, 1]`` intensity scale, non-negative.
    """

    model_config = _STRICT

    op: Literal["noise"] = "noise"
    std: float = Field(ge=0.0)


type OpSpec = Annotated[ResizeOp | JpegOp | BlurOp | NoiseOp, Field(discriminator="op")]
"""One processing operation, selected by its ``op`` field."""


class SplitFractions(BaseModel):
    """Fractions of the manifest assigned to each split.

    Attributes:
        train: Training fraction in ``[0, 1]``.
        val: Validation fraction in ``[0, 1]``.
        test: Test fraction in ``[0, 1]``.

    The three must sum to 1 within :data:`SPLIT_SUM_TOLERANCE`.
    """

    model_config = _STRICT

    train: float = Field(ge=0.0, le=1.0)
    val: float = Field(ge=0.0, le=1.0)
    test: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_sum(self) -> Self:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > SPLIT_SUM_TOLERANCE:
            raise ValueError(f"split fractions sum to {total}, not 1")
        return self


class DataConfig(BaseModel):
    """Where the images come from and how they are split.

    Attributes:
        manifest: Manifest CSV; image paths inside it are relative to its directory.
        canvas: Side of the square centre crop every image is loaded as.
        canvas_mode: ``crop`` takes the centre crop at native resolution; ``resize_crop`` first
            squashes the image to ``resize_side`` x ``resize_side`` (UnivFD's own transform).
        resize_side: Side the image is resized to before cropping; read by ``resize_crop``
            only, where it must be at least ``canvas``.
        splits: Split fractions.
        split_seed: Seed of the hash-based split assignment.
        max_images: Optional cap per split; see :func:`bulwark.evaluate.load_split` for how the
            class-balanced subset is chosen.
    """

    model_config = _STRICT

    manifest: ConfigPath
    canvas: int = Field(default=256, gt=0)
    canvas_mode: Literal["crop", "resize_crop"] = "crop"
    resize_side: int = Field(default=256, gt=0)
    splits: SplitFractions = SplitFractions(train=0.6, val=0.2, test=0.2)
    split_seed: int = 0
    max_images: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_resize_side_covers_canvas(self) -> Self:
        if self.canvas_mode == "resize_crop" and self.resize_side < self.canvas:
            raise ValueError(
                f"resize_side ({self.resize_side}) must be at least canvas ({self.canvas}) "
                "with canvas_mode resize_crop"
            )
        return self

    @property
    def crop_resize_side(self) -> int | None:
        """The ``resize_side`` to load canvases with: set for ``resize_crop``, else ``None``."""
        return self.resize_side if self.canvas_mode == "resize_crop" else None


class DetectorConfig(BaseModel):
    """A detector to build from the detector registry.

    Attributes:
        name: Registry key.
        backbone: Backbone name for detectors that take one.
        checkpoint: Optional weights loaded after building.
        pretrained: Whether to start from pretrained backbone weights.
        backbone_checkpoint: Optional state dict for the ``timm`` backbone itself, such as an
            adversarially trained one.
        input_size: Overrides the backbone's input size when set.
    """

    model_config = _STRICT

    name: str
    backbone: str | None = None
    checkpoint: ConfigPath | None = None
    pretrained: bool = True
    backbone_checkpoint: ConfigPath | None = None
    input_size: int | None = Field(default=None, gt=0)


class AugmentConfig(BaseModel):
    """Random degradations applied during augmented training.

    Attributes:
        probability: Chance that each degradation is applied, independently.
        scale: Range of resize factors.
        jpeg_quality: Range of JPEG qualities.
        blur_sigma: Range of blur radii.
        noise_std: Range of noise standard deviations.

    Every range is ``(low, high)`` with ``low <= high``.
    """

    model_config = _STRICT

    probability: float = Field(default=0.5, ge=0.0, le=1.0)
    scale: tuple[float, float] = (0.5, 1.0)
    jpeg_quality: tuple[int, int] = (30, 100)
    blur_sigma: tuple[float, float] = (0.1, 3.0)
    noise_std: tuple[float, float] = (0.0, 0.03)

    @field_validator("scale", "jpeg_quality", "blur_sigma", "noise_std")
    @classmethod
    def _check_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = value
        if low > high:
            raise ValueError(f"range low {low} is above high {high}")
        return value


class DefenseConfig(BaseModel):
    """The defense under test.

    Attributes:
        kind: Which defense to apply.
        augment: Degradations for ``kind == "augment"``.
        preprocess: Processing ops for ``kind == "preprocess"``; must then be non-empty.
    """

    model_config = _STRICT

    kind: Literal["none", "augment", "robust_backbone", "preprocess"] = "none"
    augment: AugmentConfig = AugmentConfig()
    preprocess: list[OpSpec] = []

    @model_validator(mode="after")
    def _check_preprocess(self) -> Self:
        if self.kind == "preprocess" and not self.preprocess:
            raise ValueError("a preprocess defense needs at least one op")
        return self


class AttackConfig(BaseModel):
    """The evasion attack.

    Attributes:
        kind: ``none``, ``pgd`` or ``di`` (PGD with diverse inputs).
        epsilon: L-infinity budget in pixel units.
        step_size: Per-step size in pixel units.
        steps: Number of iterations.
        momentum: MI-FGSM momentum; 0 is plain PGD.
        random_start: Start from a random point in the epsilon-ball.
        di_probability: Chance of applying the DI transform per step.
        di_resize_ratio: DI canvas ratio, strictly above 1.
        surrogates: Detectors the attacker differentiates; empty means the target itself.
        adaptive: Attack through the defense (BPDA); rejected together with surrogates, since an
            adaptive attacker differentiates through the defended target itself.
        targets: ``generated`` attacks generated images only; ``all`` also pushes real images
            towards "generated", as Mavali et al. do.
    """

    model_config = _STRICT

    kind: Literal["none", "pgd", "di"] = "none"
    epsilon: Fraction = 8 / 255
    step_size: Fraction = 2 / 255
    steps: int = Field(default=10, ge=0)
    momentum: float = Field(default=0.0, ge=0.0)
    random_start: bool = True
    di_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    di_resize_ratio: float = Field(default=1.1, gt=1.0)
    surrogates: list[DetectorConfig] = []
    adaptive: bool = False
    targets: Literal["generated", "all"] = "generated"

    @model_validator(mode="after")
    def _check_adaptive_has_no_surrogates(self) -> Self:
        if self.adaptive and self.surrogates:
            raise ValueError(
                "an adaptive attack differentiates through the defended target; "
                "it cannot also use surrogates"
            )
        return self


class EvalConfig(BaseModel):
    """Evaluation settings.

    Attributes:
        target_fpr: False-positive rate at which the TPR is reported.
        bootstrap: Bootstrap replicates for the AUROC interval; 0 disables it.
        batch_size: Images per forward pass.
        per_generator: Also score each generator's images against all real images.
    """

    model_config = _STRICT

    target_fpr: float = Field(default=0.01, ge=0.0, le=1.0)
    bootstrap: int = Field(default=1000, ge=0)
    batch_size: int = Field(default=16, gt=0)
    per_generator: bool = False


class TrainConfig(BaseModel):
    """Head training settings.

    Attributes:
        epochs: Number of passes over the training split.
        lr: Adam learning rate.
        batch_size: Images per optimisation step.
    """

    model_config = _STRICT

    epochs: int = Field(default=5, gt=0)
    lr: float = Field(default=1e-3, gt=0.0)
    batch_size: int = Field(default=32, gt=0)


def _default_processing() -> dict[str, list[OpSpec]]:
    return {"clean": []}


class ExperimentConfig(BaseModel):
    """One complete experiment: every axis of the grid for one detector and defense.

    Attributes:
        name: Experiment name, stamped on every record.
        seeds: Seeds to repeat the experiment over; non-empty and unique.
        data: Dataset and splits.
        detector: Target detector.
        defense: Defense under test.
        attack: Attack.
        processing: Named processing chains applied after the attack.
        evaluation: Metric settings.
        training: Head training settings.
        results_log: JSON Lines log the records are appended to.
        device: Torch device string.
        processing_stage: ``canvas`` processes the cut (and possibly attacked) canvas;
            ``source`` processes the full-resolution image before the canvas is cut, the order
            Mavali et al.'s evaluation uses. ``source`` measures processing robustness only, so
            it is rejected together with an attack.
    """

    model_config = _STRICT

    name: str
    seeds: list[int]
    data: DataConfig
    detector: DetectorConfig
    defense: DefenseConfig = DefenseConfig()
    attack: AttackConfig = AttackConfig()
    processing: dict[str, list[OpSpec]] = Field(default_factory=_default_processing)
    evaluation: EvalConfig = EvalConfig()
    training: TrainConfig = TrainConfig()
    results_log: ConfigPath = Path("results/log.jsonl")
    device: str = "cpu"
    processing_stage: Literal["canvas", "source"] = "canvas"

    @field_validator("seeds")
    @classmethod
    def _check_seeds(cls, seeds: list[int]) -> list[int]:
        if not seeds:
            raise ValueError("at least one seed is required")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"seeds must be unique, got {seeds}")
        return seeds

    @model_validator(mode="after")
    def _check_source_stage_has_no_attack(self) -> Self:
        if self.processing_stage == "source" and self.attack.kind != "none":
            raise ValueError(
                "processing_stage 'source' processes images before the canvas is cut, where no "
                f"attack can run; attack.kind must be 'none', got {self.attack.kind!r}"
            )
        return self


def load_config(path: Path) -> ExperimentConfig:
    """Read and validate an experiment from YAML.

    Relative paths inside the file are kept as written, so they resolve against the working
    directory of whoever uses them.

    Args:
        path: YAML file.

    Returns:
        The validated experiment.

    Raises:
        OSError: If the file cannot be read.
        yaml.YAMLError: If the file is not valid YAML.
        pydantic.ValidationError: If the contents do not match the schema.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(data)


def config_hash(config: ExperimentConfig) -> str:
    """Fingerprint an experiment.

    Args:
        config: The experiment.

    Returns:
        The first 12 hex characters of SHA-256 over the config's canonical JSON (sorted keys,
        POSIX paths), so equal configs hash equal on every platform.
    """
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
