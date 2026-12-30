import torch
import torch.nn.functional as F
from torch import nn

from bulwark.models.backbones import TinyBackbone
from bulwark.models.base import Detector


def _normalise(x: torch.Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (x - m) / s


def test_forward_returns_one_logit_per_image(images):
    detector = Detector(TinyBackbone())

    assert detector(images).shape == (4,)


def test_forward_keeps_batch_dimension_for_single_image(images):
    detector = Detector(TinyBackbone())

    assert detector(images[:1]).shape == (1,)


def test_default_head_is_linear_from_feature_dim_to_one():
    detector = Detector(TinyBackbone(feature_dim=12))

    assert isinstance(detector.head, nn.Linear)
    assert detector.head.in_features == 12
    assert detector.head.out_features == 1


def test_custom_head_is_applied_to_backbone_features(recording_backbone, images):
    backbone = recording_backbone()
    head = nn.Linear(3, 1)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, -2.0, 0.5]]))
        head.bias.fill_(0.25)
    detector = Detector(backbone, head)

    logits = detector(images)

    expected = head(backbone.inputs[-1].mean(dim=(2, 3))).squeeze(-1)
    torch.testing.assert_close(logits, expected)


def test_normalises_with_backbone_mean_and_std(recording_backbone, images):
    mean, std = (0.2, 0.4, 0.6), (0.5, 0.25, 0.1)
    backbone = recording_backbone(input_size=32, mean=mean, std=std)

    Detector(backbone)(images)

    torch.testing.assert_close(backbone.inputs[-1], _normalise(images, mean, std))


def test_shrinks_larger_input_with_antialiased_bilinear(recording_backbone):
    x = torch.rand(2, 3, 48, 48, generator=torch.Generator().manual_seed(1))
    backbone = recording_backbone(input_size=32)

    Detector(backbone)(x)

    resized = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False, antialias=True)
    torch.testing.assert_close(
        backbone.inputs[-1], _normalise(resized, backbone.mean, backbone.std), atol=1e-5, rtol=0
    )


def test_enlarges_smaller_input_with_bilinear(recording_backbone):
    x = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(2))
    backbone = recording_backbone(input_size=32)

    Detector(backbone)(x)

    resized = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
    torch.testing.assert_close(
        backbone.inputs[-1], _normalise(resized, backbone.mean, backbone.std), atol=1e-5, rtol=0
    )


def test_tiny_detector_accepts_inputs_of_other_sizes():
    x = torch.rand(3, 3, 48, 48, generator=torch.Generator().manual_seed(3))

    assert Detector(TinyBackbone(input_size=32))(x).shape == (3,)


def test_forward_is_differentiable_with_respect_to_input(images):
    detector = Detector(TinyBackbone())
    x = images.clone().requires_grad_(True)

    detector(x).sum().backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0


def test_freeze_backbone_disables_backbone_gradients():
    detector = Detector(TinyBackbone())

    detector.freeze_backbone()

    assert all(not p.requires_grad for p in detector.backbone.parameters())


def test_freeze_backbone_puts_backbone_in_eval_mode():
    detector = Detector(TinyBackbone())
    detector.train()

    detector.freeze_backbone()

    assert not detector.backbone.training


def test_freeze_backbone_keeps_head_trainable():
    detector = Detector(TinyBackbone())

    detector.freeze_backbone()

    assert all(p.requires_grad for p in detector.head.parameters())


def test_tiny_backbone_exposes_backbone_protocol():
    backbone = TinyBackbone(feature_dim=10, input_size=24)

    assert (backbone.feature_dim, backbone.input_size) == (10, 24)
    assert tuple(backbone.mean) == (0.5, 0.5, 0.5)
    assert tuple(backbone.std) == (0.5, 0.5, 0.5)


def test_tiny_backbone_returns_feature_vectors():
    backbone = TinyBackbone(feature_dim=10, input_size=24)
    x = torch.rand(4, 3, 24, 24, generator=torch.Generator().manual_seed(4))

    assert backbone(x).shape == (4, 10)
