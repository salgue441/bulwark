import sys

import pytest
import torch

from bulwark.models.backbones import ClipBackbone, TimmBackbone, TinyBackbone

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _call_value(call, position, name):
    args, kwargs = call
    if name in kwargs:
        return kwargs[name]
    return args[position] if len(args) > position else None


def test_tiny_backbone_defaults():
    backbone = TinyBackbone()

    assert (backbone.feature_dim, backbone.input_size) == (16, 32)


# ClipBackbone


def test_clip_backbone_uses_clip_mean_and_std(fake_timm_model):
    backbone = ClipBackbone(fake_timm_model(num_features=8), feature_dim=8)

    assert tuple(backbone.mean) == pytest.approx(CLIP_MEAN, abs=1e-4)
    assert tuple(backbone.std) == pytest.approx(CLIP_STD, abs=1e-4)


def test_clip_backbone_default_input_size_is_224(fake_timm_model):
    backbone = ClipBackbone(fake_timm_model(num_features=8), feature_dim=8)

    assert backbone.input_size == 224


def test_clip_backbone_stores_feature_dim_and_input_size(fake_timm_model):
    backbone = ClipBackbone(fake_timm_model(num_features=8), feature_dim=8, input_size=32)

    assert (backbone.feature_dim, backbone.input_size) == (8, 32)


def test_clip_backbone_forward_runs_the_visual_encoder(fake_timm_model, images):
    visual = fake_timm_model(num_features=8)
    backbone = ClipBackbone(visual, feature_dim=8, input_size=32)

    torch.testing.assert_close(backbone(images), visual(images))


def test_from_open_clip_passes_model_name_and_weights(fake_open_clip):
    ClipBackbone.from_open_clip("ViT-B-32", "openai")

    call = fake_open_clip.calls[-1]
    assert _call_value(call, 0, "model_name") == "ViT-B-32"
    assert _call_value(call, 1, "pretrained") == "openai"


def test_from_open_clip_takes_feature_dim_from_visual_output_dim(fake_open_clip):
    backbone = ClipBackbone.from_open_clip("ViT-B-32", "openai")

    assert backbone.feature_dim == 8


def test_from_open_clip_returns_working_clip_backbone(fake_open_clip, images):
    backbone = ClipBackbone.from_open_clip("ViT-B-32", "openai")

    assert isinstance(backbone, ClipBackbone)
    assert backbone(images).shape == (4, 8)


def test_from_open_clip_without_package_names_models_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "open_clip", None)

    with pytest.raises(ImportError, match="models"):
        ClipBackbone.from_open_clip("ViT-B-32", "openai")


# TimmBackbone


def test_timm_backbone_stores_constructor_values(fake_timm_model):
    backbone = TimmBackbone(
        fake_timm_model(), feature_dim=6, input_size=40, mean=(0.1, 0.2, 0.3), std=(0.4, 0.5, 0.6)
    )

    assert (backbone.feature_dim, backbone.input_size) == (6, 40)
    assert tuple(backbone.mean) == pytest.approx((0.1, 0.2, 0.3))
    assert tuple(backbone.std) == pytest.approx((0.4, 0.5, 0.6))


def test_timm_backbone_forward_runs_the_model(fake_timm_model, images):
    model = fake_timm_model()
    backbone = TimmBackbone(
        model, feature_dim=6, input_size=32, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
    )

    torch.testing.assert_close(backbone(images), model(images))


def test_from_timm_creates_feature_extractor(fake_timm):
    TimmBackbone.from_timm("fake_vit", pretrained=False)

    call = fake_timm.calls[-1]
    assert _call_value(call, 0, "model_name") == "fake_vit"
    assert call[1].get("num_classes") == 0


def test_from_timm_passes_pretrained_flag(fake_timm):
    TimmBackbone.from_timm("fake_vit", pretrained=True)

    assert _call_value(fake_timm.calls[-1], 1, "pretrained") is True


def test_from_timm_reads_preprocessing_from_pretrained_cfg(fake_timm):
    backbone = TimmBackbone.from_timm("fake_vit", pretrained=False)

    assert backbone.input_size == 40
    assert tuple(backbone.mean) == pytest.approx((0.1, 0.2, 0.3))
    assert tuple(backbone.std) == pytest.approx((0.4, 0.5, 0.6))


def test_from_timm_takes_feature_dim_from_num_features(fake_timm, images):
    backbone = TimmBackbone.from_timm("fake_vit", pretrained=False)

    assert backbone.feature_dim == 6
    assert backbone(images).shape == (4, 6)


def test_from_timm_loads_checkpoint_into_backbone(fake_timm, fake_timm_model, images, tmp_path):
    reference = fake_timm_model()
    with torch.no_grad():
        reference.proj.weight.fill_(0.3)
        reference.proj.bias.fill_(-0.7)
    path = tmp_path / "backbone.pt"
    torch.save(reference.state_dict(), path)

    backbone = TimmBackbone.from_timm("fake_vit", pretrained=False, checkpoint=path)

    torch.testing.assert_close(backbone(images), reference(images))


def test_from_timm_without_package_names_models_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "timm", None)

    with pytest.raises(ImportError, match="models"):
        TimmBackbone.from_timm("fake_vit", pretrained=False)
