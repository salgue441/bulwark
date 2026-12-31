import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from bulwark.config import (
    AttackConfig,
    AugmentConfig,
    BlurOp,
    DataConfig,
    DefenseConfig,
    DetectorConfig,
    EvalConfig,
    ExperimentConfig,
    JpegOp,
    NoiseOp,
    OpSpec,
    ResizeOp,
    SplitFractions,
    TrainConfig,
    config_hash,
    load_config,
    parse_fraction,
)


def make_config(**overrides: Any) -> ExperimentConfig:
    fields: dict[str, Any] = {
        "name": "exp",
        "seeds": [0, 1],
        "data": {"manifest": "data/manifest.csv"},
        "detector": {"name": "tiny"},
        "defense": {},
        "attack": {},
        "evaluation": {},
        "training": {},
    }
    fields.update(overrides)
    return ExperimentConfig.model_validate(fields)


# --- parse_fraction ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("8/255", 8 / 255),
        ("2/255", 2 / 255),
        ("0.5", 0.5),
        ("1", 1.0),
        ("0", 0.0),
        (0.25, 0.25),
        (1, 1.0),
        (0, 0.0),
    ],
)
def test_parse_fraction_accepts_fractions_decimals_and_numbers(
    value: str | float, expected: float
) -> None:
    assert parse_fraction(value) == pytest.approx(expected)


def test_parse_fraction_returns_float() -> None:
    assert isinstance(parse_fraction("8/255"), float)


@pytest.mark.parametrize("value", ["", "abc", "1/2/3", "/2", "1/", "8/x", "x/255", "1.2.3"])
def test_parse_fraction_rejects_malformed_input(value: str) -> None:
    with pytest.raises(ValueError):
        parse_fraction(value)


def test_parse_fraction_rejects_zero_denominator() -> None:
    with pytest.raises(ValueError):
        parse_fraction("1/0")


@pytest.mark.parametrize("value", ["-1/255", "1/-255", "-0.5", -0.1])
def test_parse_fraction_rejects_negative_result(value: str | float) -> None:
    with pytest.raises(ValueError):
        parse_fraction(value)


# --- processing op specs ----------------------------------------------------------------------


def test_op_specs_carry_their_discriminator() -> None:
    assert ResizeOp(scale=0.5).op == "resize"
    assert JpegOp(quality=50).op == "jpeg"
    assert BlurOp(sigma=1.0).op == "blur"
    assert NoiseOp(std=0.01).op == "noise"


@pytest.mark.parametrize("scale", [1e-3, 0.5, 1.0])
def test_resize_accepts_scale_in_half_open_unit_interval(scale: float) -> None:
    assert ResizeOp(scale=scale).scale == scale


@pytest.mark.parametrize("scale", [0.0, -0.5, 1.01])
def test_resize_rejects_scale_outside_half_open_unit_interval(scale: float) -> None:
    with pytest.raises(ValidationError):
        ResizeOp(scale=scale)


@pytest.mark.parametrize("quality", [1, 50, 100])
def test_jpeg_accepts_quality_between_1_and_100(quality: int) -> None:
    assert JpegOp(quality=quality).quality == quality


@pytest.mark.parametrize("quality", [0, 101])
def test_jpeg_rejects_quality_outside_1_to_100(quality: int) -> None:
    with pytest.raises(ValidationError):
        JpegOp(quality=quality)


def test_blur_accepts_positive_sigma() -> None:
    assert BlurOp(sigma=0.5).sigma == 0.5


@pytest.mark.parametrize("sigma", [0.0, -1.0])
def test_blur_rejects_non_positive_sigma(sigma: float) -> None:
    with pytest.raises(ValidationError):
        BlurOp(sigma=sigma)


@pytest.mark.parametrize("std", [0.0, 0.01])
def test_noise_accepts_non_negative_std(std: float) -> None:
    assert NoiseOp(std=std).std == std


def test_noise_rejects_negative_std() -> None:
    with pytest.raises(ValidationError):
        NoiseOp(std=-0.01)


def test_op_specs_are_frozen() -> None:
    op = ResizeOp(scale=0.5)
    with pytest.raises(ValidationError):
        op.scale = 0.25


def test_op_specs_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ResizeOp.model_validate({"op": "resize", "scale": 0.5, "unexpected": 1})


@pytest.mark.parametrize(
    ("data", "cls"),
    [
        ({"op": "resize", "scale": 0.75}, ResizeOp),
        ({"op": "jpeg", "quality": 50}, JpegOp),
        ({"op": "blur", "sigma": 1.0}, BlurOp),
        ({"op": "noise", "std": 0.01}, NoiseOp),
    ],
)
def test_op_spec_union_dispatches_on_op_field(data: dict[str, Any], cls: type) -> None:
    assert isinstance(TypeAdapter(OpSpec).validate_python(data), cls)


def test_op_spec_union_rejects_unknown_op() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(OpSpec).validate_python({"op": "sharpen", "amount": 1.0})


# --- SplitFractions and DataConfig ------------------------------------------------------------


def test_split_fractions_accept_values_summing_to_one() -> None:
    splits = SplitFractions(train=0.7, val=0.2, test=0.1)
    assert (splits.train, splits.val, splits.test) == (0.7, 0.2, 0.1)


def test_split_fractions_tolerate_rounding_within_1e_6() -> None:
    splits = SplitFractions(train=0.5, val=0.25, test=0.25 + 5e-7)
    assert splits.test == pytest.approx(0.25, abs=1e-6)


@pytest.mark.parametrize(
    ("train", "val", "test"),
    [(0.6, 0.2, 0.1), (0.6, 0.3, 0.2), (0.5, 0.25, 0.25 + 1e-5)],
)
def test_split_fractions_reject_sum_other_than_one(train: float, val: float, test: float) -> None:
    with pytest.raises(ValidationError):
        SplitFractions(train=train, val=val, test=test)


@pytest.mark.parametrize(
    ("train", "val", "test"),
    [(1.2, -0.2, 0.0), (-0.1, 0.6, 0.5)],
)
def test_split_fractions_reject_values_outside_unit_interval(
    train: float, val: float, test: float
) -> None:
    with pytest.raises(ValidationError):
        SplitFractions(train=train, val=val, test=test)


def test_split_fractions_allow_an_empty_split() -> None:
    assert SplitFractions(train=1.0, val=0.0, test=0.0).val == 0.0


def test_data_config_defaults() -> None:
    data = DataConfig(manifest=Path("m.csv"))
    assert data.manifest == Path("m.csv")
    assert data.canvas == 256
    assert (data.splits.train, data.splits.val, data.splits.test) == pytest.approx((0.6, 0.2, 0.2))
    assert data.split_seed == 0
    assert data.max_images is None


def test_data_config_coerces_manifest_to_path() -> None:
    assert isinstance(DataConfig.model_validate({"manifest": "m.csv"}).manifest, Path)


def test_data_config_canvas_mode_defaults_to_native_crop_with_resize_side_256() -> None:
    data = DataConfig(manifest=Path("m.csv"))
    assert data.canvas_mode == "crop"
    assert data.resize_side == 256


@pytest.mark.parametrize("mode", ["crop", "resize_crop"])
def test_data_config_accepts_known_canvas_modes(mode: str) -> None:
    assert DataConfig.model_validate({"manifest": "m.csv", "canvas_mode": mode}).canvas_mode == mode


def test_data_config_rejects_unknown_canvas_mode() -> None:
    with pytest.raises(ValidationError):
        DataConfig.model_validate({"manifest": "m.csv", "canvas_mode": "pad"})


def test_data_config_resize_crop_rejects_resize_side_below_canvas() -> None:
    with pytest.raises(ValidationError):
        DataConfig.model_validate(
            {"manifest": "m.csv", "canvas": 224, "canvas_mode": "resize_crop", "resize_side": 200}
        )


@pytest.mark.parametrize("resize_side", [224, 256])
def test_data_config_resize_crop_accepts_resize_side_at_least_canvas(resize_side: int) -> None:
    data = DataConfig.model_validate(
        {
            "manifest": "m.csv",
            "canvas": 224,
            "canvas_mode": "resize_crop",
            "resize_side": resize_side,
        }
    )
    assert data.resize_side == resize_side


# --- DetectorConfig, AugmentConfig, DefenseConfig ---------------------------------------------


def test_detector_config_defaults() -> None:
    detector = DetectorConfig(name="tiny")
    assert detector.name == "tiny"
    assert detector.backbone is None
    assert detector.checkpoint is None
    assert detector.pretrained is True
    assert detector.backbone_checkpoint is None
    assert detector.input_size is None


def test_detector_config_coerces_backbone_checkpoint_to_path() -> None:
    detector = DetectorConfig.model_validate(
        {"name": "probe", "backbone": "vit", "backbone_checkpoint": "weights/robust.pt"}
    )
    assert detector.backbone_checkpoint == Path("weights/robust.pt")


def test_augment_config_defaults() -> None:
    augment = AugmentConfig()
    assert augment.probability == 0.5
    assert tuple(augment.scale) == (0.5, 1.0)
    assert tuple(augment.jpeg_quality) == (30, 100)
    assert tuple(augment.blur_sigma) == (0.1, 3.0)
    assert tuple(augment.noise_std) == (0.0, 0.03)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scale", (1.0, 0.5)),
        ("jpeg_quality", (90, 30)),
        ("blur_sigma", (2.0, 1.0)),
        ("noise_std", (0.03, 0.0)),
    ],
)
def test_augment_config_rejects_range_with_low_above_high(
    field: str, value: tuple[float, float]
) -> None:
    with pytest.raises(ValidationError):
        AugmentConfig.model_validate({field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("scale", (0.7, 0.7)), ("jpeg_quality", (50, 50)), ("noise_std", (0.0, 0.0))],
)
def test_augment_config_accepts_degenerate_range(field: str, value: tuple[float, float]) -> None:
    config = AugmentConfig.model_validate({field: value})
    assert tuple(getattr(config, field)) == value


def test_defense_config_defaults() -> None:
    defense = DefenseConfig()
    assert defense.kind == "none"
    assert defense.preprocess == []
    assert isinstance(defense.augment, AugmentConfig)


@pytest.mark.parametrize("kind", ["none", "augment", "robust_backbone"])
def test_defense_config_accepts_kinds_without_preprocess_list(kind: str) -> None:
    assert DefenseConfig.model_validate({"kind": kind}).kind == kind


def test_defense_config_rejects_unknown_kind() -> None:
    with pytest.raises(ValidationError):
        DefenseConfig.model_validate({"kind": "magic"})


def test_preprocess_defense_requires_non_empty_op_list() -> None:
    with pytest.raises(ValidationError):
        DefenseConfig.model_validate({"kind": "preprocess", "preprocess": []})


def test_preprocess_defense_parses_its_op_list() -> None:
    defense = DefenseConfig.model_validate(
        {"kind": "preprocess", "preprocess": [{"op": "jpeg", "quality": 75}]}
    )
    assert defense.preprocess == [JpegOp(quality=75)]


# --- AttackConfig, EvalConfig, TrainConfig ----------------------------------------------------


def test_attack_config_defaults() -> None:
    attack = AttackConfig()
    assert attack.kind == "none"
    assert attack.epsilon == pytest.approx(8 / 255)
    assert attack.step_size == pytest.approx(2 / 255)
    assert attack.steps == 10
    assert attack.momentum == 0.0
    assert attack.random_start is True
    assert attack.di_probability == 0.5
    assert attack.di_resize_ratio == 1.1
    assert attack.surrogates == []
    assert attack.adaptive is False


def test_attack_config_parses_fraction_strings() -> None:
    attack = AttackConfig.model_validate({"epsilon": "4/255", "step_size": "0.001"})
    assert attack.epsilon == pytest.approx(4 / 255)
    assert attack.step_size == pytest.approx(0.001)


@pytest.mark.parametrize("field", ["epsilon", "step_size"])
def test_attack_config_rejects_malformed_fraction(field: str) -> None:
    with pytest.raises(ValueError):
        AttackConfig.model_validate({field: "eight/255"})


@pytest.mark.parametrize("ratio", [1.0, 0.9])
def test_attack_config_requires_di_resize_ratio_above_one(ratio: float) -> None:
    with pytest.raises(ValidationError):
        AttackConfig(di_resize_ratio=ratio)


def test_attack_config_accepts_di_resize_ratio_above_one() -> None:
    assert AttackConfig(di_resize_ratio=1.25).di_resize_ratio == 1.25


@pytest.mark.parametrize("kind", ["none", "pgd", "di"])
def test_attack_config_accepts_known_kinds(kind: str) -> None:
    assert AttackConfig.model_validate({"kind": kind}).kind == kind


def test_attack_config_rejects_unknown_kind() -> None:
    with pytest.raises(ValidationError):
        AttackConfig.model_validate({"kind": "cw"})


def test_attack_config_parses_surrogates() -> None:
    attack = AttackConfig.model_validate({"surrogates": [{"name": "tiny", "pretrained": False}]})
    assert attack.surrogates == [DetectorConfig(name="tiny", pretrained=False)]


def test_adaptive_attack_with_surrogates_is_rejected() -> None:
    # An adaptive attacker differentiates through the defended target, not through surrogates.
    with pytest.raises(ValidationError):
        AttackConfig(adaptive=True, surrogates=[DetectorConfig(name="tiny")])


def test_adaptive_attack_without_surrogates_is_valid() -> None:
    attack = AttackConfig(kind="pgd", adaptive=True)
    assert attack.adaptive is True
    assert attack.surrogates == []


def test_surrogates_without_adaptive_are_valid() -> None:
    attack = AttackConfig(kind="pgd", surrogates=[DetectorConfig(name="tiny")])
    assert attack.adaptive is False
    assert attack.surrogates == [DetectorConfig(name="tiny")]


def test_eval_config_defaults() -> None:
    evaluation = EvalConfig()
    assert evaluation.target_fpr == 0.01
    assert evaluation.bootstrap == 1000
    assert evaluation.batch_size == 16


def test_eval_config_per_generator_defaults_to_off() -> None:
    assert EvalConfig().per_generator is False
    assert EvalConfig(per_generator=True).per_generator is True


def test_attack_config_targets_defaults_to_generated() -> None:
    assert AttackConfig().targets == "generated"


@pytest.mark.parametrize("targets", ["generated", "all"])
def test_attack_config_accepts_known_targets(targets: str) -> None:
    assert AttackConfig.model_validate({"targets": targets}).targets == targets


@pytest.mark.parametrize("targets", ["real", "none", ""])
def test_attack_config_rejects_unknown_targets(targets: str) -> None:
    with pytest.raises(ValidationError):
        AttackConfig.model_validate({"targets": targets})


def test_train_config_defaults() -> None:
    training = TrainConfig()
    assert training.epochs == 5
    assert training.lr == 1e-3
    assert training.batch_size == 32


# --- ExperimentConfig -------------------------------------------------------------------------


def test_experiment_config_defaults() -> None:
    config = make_config()
    assert config.processing == {"clean": []}
    assert config.results_log == Path("results/log.jsonl")
    assert config.device == "cpu"


def test_experiment_config_rejects_empty_seeds() -> None:
    with pytest.raises(ValidationError):
        make_config(seeds=[])


def test_experiment_config_rejects_duplicate_seeds() -> None:
    with pytest.raises(ValidationError):
        make_config(seeds=[0, 1, 0])


def test_experiment_config_parses_processing_chains() -> None:
    light = [{"op": "resize", "scale": 0.75}, {"op": "jpeg", "quality": 50}]
    config = make_config(processing={"clean": [], "light": light})
    assert config.processing["light"] == [ResizeOp(scale=0.75), JpegOp(quality=50)]


def test_experiment_config_processing_stage_defaults_to_canvas() -> None:
    assert make_config().processing_stage == "canvas"


@pytest.mark.parametrize("stage", ["canvas", "source"])
def test_experiment_config_accepts_known_processing_stages(stage: str) -> None:
    assert make_config(processing_stage=stage).processing_stage == stage


@pytest.mark.parametrize("stage", ["Source", "pre", "", "post"])
def test_experiment_config_rejects_unknown_processing_stage(stage: str) -> None:
    with pytest.raises(ValidationError) as caught:
        make_config(processing_stage=stage)
    _assert_rejected_value_not_field(caught.value)


@pytest.mark.parametrize("kind", ["pgd", "di"])
def test_source_processing_stage_rejects_an_attack(kind: str) -> None:
    # Processing before the canvas is cut measures processing robustness only.
    with pytest.raises(ValidationError, match="processing_stage") as caught:
        make_config(processing_stage="source", attack={"kind": kind})
    _assert_rejected_value_not_field(caught.value)


def _assert_rejected_value_not_field(error: ValidationError) -> None:
    # An unknown-field error would mean the schema has no processing_stage at all.
    assert all(detail["type"] != "extra_forbidden" for detail in error.errors())


def test_source_processing_stage_accepts_no_attack() -> None:
    config = make_config(processing_stage="source", attack={"kind": "none"})
    assert config.processing_stage == "source"


@pytest.mark.parametrize("kind", ["pgd", "di"])
def test_canvas_processing_stage_accepts_an_attack(kind: str) -> None:
    config = make_config(processing_stage="canvas", attack={"kind": kind})
    assert config.attack.kind == kind


def test_experiment_config_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        make_config(unexpected=True)


# --- load_config ------------------------------------------------------------------------------

YAML_CONFIG = """\
name: smoke
seeds: [0, 1, 2]
data:
  manifest: data/manifest.csv
  canvas: 64
  splits: {train: 0.5, val: 0.25, test: 0.25}
  split_seed: 3
detector:
  name: tiny
defense:
  kind: preprocess
  preprocess: [{op: jpeg, quality: 75}]
attack:
  kind: pgd
  epsilon: 8/255
  step_size: "1/255"
  steps: 3
  surrogates:
    - {name: tiny, pretrained: false}
processing:
  clean: []
  light: [{op: resize, scale: 0.75}, {op: jpeg, quality: 50}]
  heavy:
    - {op: resize, scale: 0.5}
    - {op: blur, sigma: 1.0}
    - {op: noise, std: 0.01}
    - {op: jpeg, quality: 20}
evaluation:
  bootstrap: 0
training:
  epochs: 1
results_log: out/log.jsonl
"""


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(YAML_CONFIG, encoding="utf-8")
    return path


def test_load_config_reads_scalar_fields(config_file: Path) -> None:
    config = load_config(config_file)
    assert config.name == "smoke"
    assert config.seeds == [0, 1, 2]
    assert config.data.canvas == 64
    assert config.data.split_seed == 3
    assert config.attack.steps == 3
    assert config.evaluation.bootstrap == 0
    assert config.training.epochs == 1


def test_load_config_parses_fraction_strings(config_file: Path) -> None:
    attack = load_config(config_file).attack
    assert attack.epsilon == pytest.approx(8 / 255)
    assert attack.step_size == pytest.approx(1 / 255)


def test_load_config_parses_op_lists(config_file: Path) -> None:
    config = load_config(config_file)
    assert config.processing["clean"] == []
    assert config.processing["light"] == [ResizeOp(scale=0.75), JpegOp(quality=50)]
    assert config.processing["heavy"] == [
        ResizeOp(scale=0.5),
        BlurOp(sigma=1.0),
        NoiseOp(std=0.01),
        JpegOp(quality=20),
    ]
    assert config.defense.preprocess == [JpegOp(quality=75)]


def test_load_config_parses_nested_models(config_file: Path) -> None:
    config = load_config(config_file)
    assert config.attack.surrogates == [DetectorConfig(name="tiny", pretrained=False)]
    assert config.data.splits == SplitFractions(train=0.5, val=0.25, test=0.25)


def test_load_config_keeps_relative_paths_relative(config_file: Path) -> None:
    config = load_config(config_file)
    assert config.data.manifest == Path("data/manifest.csv")
    assert config.results_log == Path("out/log.jsonl")


def test_load_config_validates_contents(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(YAML_CONFIG.replace("seeds: [0, 1, 2]", "seeds: []"), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


# --- config_hash ------------------------------------------------------------------------------


def test_config_hash_is_12_lowercase_hex_characters() -> None:
    assert re.fullmatch(r"[0-9a-f]{12}", config_hash(make_config()))


def test_config_hash_is_equal_for_equal_configs() -> None:
    assert config_hash(make_config()) == config_hash(make_config())


def test_config_hash_is_stable_across_loads(config_file: Path) -> None:
    assert config_hash(load_config(config_file)) == config_hash(load_config(config_file))


def test_config_hash_ignores_mapping_insertion_order() -> None:
    light = [{"op": "jpeg", "quality": 50}]
    first = make_config(processing={"clean": [], "light": light})
    second = make_config(processing={"light": light, "clean": []})
    assert config_hash(first) == config_hash(second)


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "other"},
        {"seeds": [0, 2]},
        {"data": {"manifest": "data/manifest.csv", "canvas": 128}},
        {"detector": {"name": "tiny", "pretrained": False}},
        {"attack": {"epsilon": "4/255"}},
        {"processing": {"clean": [], "light": [{"op": "jpeg", "quality": 51}]}},
        {"evaluation": {"target_fpr": 0.05}},
        {"device": "cpu:0"},
    ],
)
def test_config_hash_changes_when_any_field_changes(overrides: dict[str, Any]) -> None:
    assert config_hash(make_config(**overrides)) != config_hash(make_config())
