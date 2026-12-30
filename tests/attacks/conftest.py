from collections.abc import Callable

import pytest
import torch
from torch import nn


class RecordingModel(nn.Module):
    """Minimal detector stand-in that records the shape of every input it scores."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(4.0))
        self.shapes: list[tuple[int, ...]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.shapes.append(tuple(x.shape))
        return (x.mean(dim=(1, 2, 3)) - 0.5) * self.weight


@pytest.fixture
def make_detector() -> Callable[[int], nn.Module]:
    def make(seed: int = 0) -> nn.Module:
        # Imported lazily so a missing package fails the tests, not conftest loading.
        from bulwark.models.backbones import TinyBackbone  # noqa: PLC0415
        from bulwark.models.base import Detector  # noqa: PLC0415

        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return Detector(TinyBackbone()).eval()

    return make


@pytest.fixture
def make_recording_model() -> type[RecordingModel]:
    return RecordingModel


@pytest.fixture
def images() -> torch.Tensor:
    return torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(0))


@pytest.fixture
def fake_labels() -> torch.Tensor:
    return torch.ones(4)
