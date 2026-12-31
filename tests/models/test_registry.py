import pytest
import torch
from safetensors.torch import save_file

from bulwark.config import DetectorConfig
from bulwark.models.backbones import ClipBackbone, TimmBackbone, TinyBackbone
from bulwark.models.base import Detector
from bulwark.models.registry import (
    build_detector,
    load_checkpoint,
    register_detector,
    save_head,
)


def _fill_head(detector, weight: float, bias: float) -> None:
    with torch.no_grad():
        detector.head.weight.fill_(weight)
        detector.head.bias.fill_(bias)


def _assert_same_head(a, b) -> None:
    torch.testing.assert_close(a.head.weight, b.head.weight)
    torch.testing.assert_close(a.head.bias, b.head.bias)


# build_detector / register_detector


def test_build_tiny_detector():
    detector = build_detector(DetectorConfig(name="tiny", pretrained=False))

    assert isinstance(detector, Detector)
    assert isinstance(detector.backbone, TinyBackbone)


def test_built_tiny_detector_scores_images(images):
    detector = build_detector(DetectorConfig(name="tiny", pretrained=False))

    assert detector(images).shape == (4,)


def test_unknown_detector_raises_key_error_listing_known_names():
    with pytest.raises(KeyError) as excinfo:
        build_detector(DetectorConfig(name="no-such-detector"))

    message = str(excinfo.value)
    assert all(name in message for name in ("tiny", "univfd", "probe", "commfor"))


def test_input_size_overrides_backbone_input_size():
    detector = build_detector(DetectorConfig(name="tiny", pretrained=False, input_size=48))

    assert detector.backbone.input_size == 48


def test_input_size_override_still_scores_images(images):
    detector = build_detector(DetectorConfig(name="tiny", pretrained=False, input_size=48))

    assert detector(images).shape == (4,)


def test_checkpoint_in_config_is_loaded(make_tiny_detector, tmp_path):
    source = make_tiny_detector(seed=5)
    _fill_head(source, 0.125, -0.5)
    path = tmp_path / "head.pt"
    save_head(source, path)

    detector = build_detector(DetectorConfig(name="tiny", pretrained=False, checkpoint=path))

    _assert_same_head(detector, source)


def test_register_detector_makes_name_buildable(make_tiny_detector):
    built = make_tiny_detector()
    seen = []

    @register_detector("test-registered-detector")
    def _build(config):
        seen.append(config.name)
        return built

    detector = build_detector(DetectorConfig(name="test-registered-detector", pretrained=False))

    assert detector is built
    assert seen == ["test-registered-detector"]


def test_build_univfd_uses_clip_vit_l14_with_quickgelu(fake_open_clip):
    # The OpenAI weights were trained with QuickGELU; plain "ViT-L-14" would silently use GELU.
    detector = build_detector(DetectorConfig(name="univfd"))

    args, kwargs = fake_open_clip.calls[-1]
    model_name = kwargs.get("model_name", args[0] if args else None)
    assert model_name == "ViT-L-14-quickgelu"
    assert isinstance(detector.backbone, ClipBackbone)


def test_build_probe_uses_named_timm_backbone(fake_timm, images):
    detector = build_detector(DetectorConfig(name="probe", backbone="fake_vit"))

    args, kwargs = fake_timm.calls[-1]
    assert kwargs.get("model_name", args[0] if args else None) == "fake_vit"
    assert isinstance(detector.backbone, TimmBackbone)
    assert detector(images).shape == (4,)


def test_build_commfor_uses_timm_backbone(fake_timm, images):
    detector = build_detector(DetectorConfig(name="commfor", pretrained=False))

    assert isinstance(detector.backbone, TimmBackbone)
    assert detector(images).shape == (4,)


def _write_backbone_checkpoint(fake_timm_model, path):
    reference = fake_timm_model()
    with torch.no_grad():
        reference.proj.weight.fill_(0.3)
        reference.proj.bias.fill_(-0.7)
    torch.save(reference.state_dict(), path)
    return reference


@pytest.mark.parametrize(
    "config",
    [
        {"name": "probe", "backbone": "fake_vit", "pretrained": False},
        {"name": "probe", "backbone": "fake_vit", "pretrained": True},
        {"name": "commfor", "pretrained": False},
    ],
)
def test_backbone_checkpoint_is_loaded_into_timm_backbone(
    fake_timm, fake_timm_model, images, tmp_path, config
):
    path = tmp_path / "robust_backbone.pt"
    reference = _write_backbone_checkpoint(fake_timm_model, path)

    detector = build_detector(DetectorConfig(**config, backbone_checkpoint=path))

    assert isinstance(detector.backbone, TimmBackbone)
    with torch.no_grad():
        torch.testing.assert_close(detector.backbone.model(images), reference(images))


def test_probe_without_backbone_checkpoint_keeps_timm_weights(fake_timm, fake_timm_model, images):
    detector = build_detector(DetectorConfig(name="probe", backbone="fake_vit"))

    with torch.no_grad():
        torch.testing.assert_close(detector.backbone.model(images), fake_timm_model()(images))


def test_probe_with_random_backbone_and_no_backbone_checkpoint_raises_value_error(fake_timm):
    # A probe over randomly initialised features would train without error and mean nothing.
    with pytest.raises(ValueError):
        build_detector(DetectorConfig(name="probe", backbone="fake_vit", pretrained=False))


def test_probe_with_random_backbone_and_backbone_checkpoint_is_accepted(
    fake_timm, fake_timm_model, images, tmp_path
):
    path = tmp_path / "robust_backbone.pt"
    _write_backbone_checkpoint(fake_timm_model, path)

    detector = build_detector(
        DetectorConfig(
            name="probe", backbone="fake_vit", pretrained=False, backbone_checkpoint=path
        )
    )

    assert detector(images).shape == (4,)


# load_checkpoint / save_head


@pytest.mark.parametrize("prefix", ["", "head.", "fc."])
def test_load_checkpoint_accepts_head_only_state_dicts(make_tiny_detector, tmp_path, prefix):
    detector = make_tiny_detector()
    weight = torch.linspace(-1.0, 1.0, 16).reshape(1, 16)
    bias = torch.tensor([0.75])
    path = tmp_path / "head.pt"
    torch.save({f"{prefix}weight": weight, f"{prefix}bias": bias}, path)

    load_checkpoint(detector, path)

    torch.testing.assert_close(detector.head.weight, weight)
    torch.testing.assert_close(detector.head.bias, bias)


def test_load_checkpoint_accepts_full_detector_state_dict(make_tiny_detector, tmp_path, images):
    source = make_tiny_detector(seed=1).eval()
    target = make_tiny_detector(seed=2).eval()
    path = tmp_path / "detector.pt"
    torch.save(source.state_dict(), path)

    load_checkpoint(target, path)

    with torch.no_grad():
        torch.testing.assert_close(target(images), source(images))


def test_load_checkpoint_rejects_unrecognised_keys(make_tiny_detector, tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"something.else": torch.zeros(3)}, path)

    with pytest.raises(ValueError):
        load_checkpoint(make_tiny_detector(), path)


def test_save_head_writes_only_head_parameters(make_tiny_detector, tmp_path):
    path = tmp_path / "head.pt"

    save_head(make_tiny_detector(), path)

    assert set(torch.load(path, weights_only=True)) == {"head.weight", "head.bias"}


def test_save_head_round_trips_through_load_checkpoint(make_tiny_detector, tmp_path):
    source = make_tiny_detector(seed=3)
    _fill_head(source, -0.25, 1.5)
    target = make_tiny_detector(seed=4)
    path = tmp_path / "head.pt"

    save_head(source, path)
    load_checkpoint(target, path)

    _assert_same_head(target, source)


def test_build_probe_without_backbone_raises_value_error():
    with pytest.raises(ValueError):
        build_detector(DetectorConfig(name="probe"))


def test_tiny_backbone_is_fixed_whatever_the_global_seed():
    # A backbone is a fixed feature extractor, like pretrained weights: heads trained under one
    # seed must stay valid when evaluation rebuilds the detector under another.
    torch.manual_seed(1)
    first = build_detector(DetectorConfig(name="tiny"))
    torch.manual_seed(2)
    second = build_detector(DetectorConfig(name="tiny"))
    for a, b in zip(
        first.backbone.state_dict().values(), second.backbone.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b)


# --- Community Forensics release --------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def test_commfor_normalises_like_its_training_code_not_like_timm(fake_timm):
    # The release normalises with ImageNet statistics even though timm's config for the same
    # ViT says 0.5; the detector must follow the weights' training code.
    detector = build_detector(DetectorConfig(name="commfor", pretrained=False))

    assert detector.backbone.mean == pytest.approx(IMAGENET_MEAN)
    assert detector.backbone.std == pytest.approx(IMAGENET_STD)


def _as_commfor_release(detector):
    """Rename a detector's state dict to the released layout: ``vit.*`` with ``vit.head.*``."""
    state = {}
    for key, value in detector.state_dict().items():
        if key.startswith("head."):
            state["vit." + key] = value.clone()
        else:
            state["vit." + key.removeprefix("backbone.model.")] = value.clone()
    return state


@pytest.mark.parametrize("suffix", [".pt", ".safetensors"])
def test_load_checkpoint_accepts_the_commfor_release_layout(fake_timm, images, tmp_path, suffix):
    source = build_detector(DetectorConfig(name="commfor", pretrained=False))
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.uniform_(-1.0, 1.0)
    path = tmp_path / f"model{suffix}"
    state = _as_commfor_release(source)
    if suffix == ".safetensors":
        save_file(state, str(path))
    else:
        torch.save(state, path)

    target = build_detector(DetectorConfig(name="commfor", pretrained=False, checkpoint=path))

    source.eval()
    target.eval()
    assert torch.allclose(target(images), source(images))


def test_load_checkpoint_reads_safetensors_head_files(make_tiny_detector, images, tmp_path):
    source = make_tiny_detector()
    path = tmp_path / "head.safetensors"
    save_file({k: v.contiguous() for k, v in source.head.state_dict().items()}, str(path))
    target = make_tiny_detector()

    load_checkpoint(target, path)

    assert torch.equal(target.head.weight, source.head.weight)


# --- Mavali et al. training checkpoint --------------------------------------------------------

CLIP_FEATURES = 8


class _TinyVisual(torch.nn.Module):
    """A size-agnostic stand-in for CLIP's image tower: a conv, global pooling and a projection."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.proj = torch.nn.Linear(4, CLIP_FEATURES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(x).mean(dim=(2, 3)))


def _clip_detector(seed: int) -> Detector:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        detector = Detector(ClipBackbone(_TinyVisual(), CLIP_FEATURES, input_size=32))
    return detector.eval()


def _as_mavali_checkpoint(detector: Detector) -> dict[str, object]:
    """Wrap a detector as Mavali et al. ship UnivFD: a training checkpoint with a text tower."""
    model = {
        f"model.visual.{key}": value.clone()
        for key, value in detector.backbone.visual.state_dict().items()
    }
    # CLIP's text tower and temperature live beside the image tower and must be ignored.
    model["model.transformer.resblocks.0.attn.in_proj_weight"] = torch.ones(12, 4)
    model["model.token_embedding.weight"] = torch.ones(5, 4)
    model["model.logit_scale"] = torch.tensor(4.6)
    model["fc.weight"] = detector.head.weight.detach().clone()
    model["fc.bias"] = detector.head.bias.detach().clone()
    optimizer = {
        "state": {0: {"step": torch.tensor(7.0), "exp_avg": torch.zeros(3)}},
        "param_groups": [{"lr": 1e-4, "betas": (0.9, 0.999), "params": [0]}],
    }
    return {"model": model, "optimizer": optimizer, "total_steps": 7}


def test_load_checkpoint_accepts_the_mavali_training_checkpoint(images, tmp_path):
    source = _clip_detector(seed=1)
    target = _clip_detector(seed=2)
    path = tmp_path / "model_epoch_best.pth"
    torch.save(_as_mavali_checkpoint(source), path)
    with torch.no_grad():
        assert not torch.allclose(target(images), source(images))

    load_checkpoint(target, path)

    with torch.no_grad():
        torch.testing.assert_close(target(images), source(images))
    _assert_same_head(target, source)


def test_load_checkpoint_mavali_layout_loads_the_image_tower_weights(tmp_path):
    source = _clip_detector(seed=3)
    target = _clip_detector(seed=4)
    path = tmp_path / "model.pth"
    torch.save(_as_mavali_checkpoint(source), path)

    load_checkpoint(target, path)

    for key, value in source.backbone.visual.state_dict().items():
        torch.testing.assert_close(target.backbone.visual.state_dict()[key], value)


def test_load_checkpoint_rejects_a_training_checkpoint_whose_keys_match_nothing(tmp_path):
    path = tmp_path / "model.pth"
    torch.save({"model": {"encoder.layer.weight": torch.zeros(3)}, "total_steps": 1}, path)

    with pytest.raises(ValueError):
        load_checkpoint(_clip_detector(seed=0), path)
