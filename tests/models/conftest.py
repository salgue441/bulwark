import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
import torch
from torch import nn


class RecordingBackbone(nn.Module):
    """Parameter-free backbone that records the (normalised) input it receives."""

    def __init__(
        self,
        input_size: int = 32,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ) -> None:
        super().__init__()
        self.feature_dim = 3
        self.input_size = input_size
        self.mean = mean
        self.std = std
        self.inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.inputs.append(x.detach().clone())
        return x.mean(dim=(2, 3))


class PooledLinear(nn.Module):
    """Size-agnostic image encoder: global average pool followed by a linear map."""

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(3, out_dim)
        with torch.no_grad():
            self.proj.weight.copy_(torch.linspace(-1.0, 1.0, out_dim * 3).reshape(out_dim, 3))
            self.proj.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.mean(dim=(2, 3)))


class FakeClipVisual(PooledLinear):
    def __init__(self, output_dim: int = 8) -> None:
        super().__init__(output_dim)
        self.output_dim = output_dim
        self.image_size = (224, 224)


class FakeClipModel(nn.Module):
    def __init__(self, output_dim: int = 8) -> None:
        super().__init__()
        self.visual = FakeClipVisual(output_dim)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.visual(x)


class FakeTimmModel(PooledLinear):
    def __init__(self, num_features: int = 6, input_size: int = 40) -> None:
        super().__init__(num_features)
        self.num_features = num_features
        self.pretrained_cfg = {
            "input_size": (3, input_size, input_size),
            "mean": (0.1, 0.2, 0.3),
            "std": (0.4, 0.5, 0.6),
        }
        self.default_cfg = self.pretrained_cfg


@dataclass
class CallLog:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = field(default_factory=list)


@pytest.fixture
def recording_backbone() -> type[RecordingBackbone]:
    return RecordingBackbone


@pytest.fixture
def fake_timm_model() -> type[FakeTimmModel]:
    return FakeTimmModel


@pytest.fixture
def fake_open_clip(monkeypatch: pytest.MonkeyPatch) -> CallLog:
    log = CallLog()
    module = types.ModuleType("open_clip")

    def create_model_and_transforms(
        *args: object, **kwargs: object
    ) -> tuple[FakeClipModel, Callable[..., object], Callable[..., object]]:
        log.calls.append((args, kwargs))
        return FakeClipModel(), lambda img: img, lambda img: img

    def create_model(*args: object, **kwargs: object) -> FakeClipModel:
        log.calls.append((args, kwargs))
        return FakeClipModel()

    module.create_model_and_transforms = create_model_and_transforms
    module.create_model = create_model
    monkeypatch.setitem(sys.modules, "open_clip", module)
    return log


@pytest.fixture
def fake_timm(monkeypatch: pytest.MonkeyPatch) -> CallLog:
    log = CallLog()
    module = types.ModuleType("timm")

    def create_model(*args: object, **kwargs: object) -> FakeTimmModel:
        log.calls.append((args, kwargs))
        return FakeTimmModel()

    module.create_model = create_model
    monkeypatch.setitem(sys.modules, "timm", module)
    return log


@pytest.fixture
def make_tiny_detector() -> Callable[..., nn.Module]:
    def make(seed: int = 0, **backbone_kwargs: int) -> nn.Module:
        # Imported lazily so a missing package fails the tests, not conftest loading.
        from bulwark.models.backbones import TinyBackbone  # noqa: PLC0415
        from bulwark.models.base import Detector  # noqa: PLC0415

        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return Detector(TinyBackbone(**backbone_kwargs))

    return make


@pytest.fixture
def images() -> torch.Tensor:
    return torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(0))
