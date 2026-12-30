import pytest
import torch

from bulwark.config import DefenseConfig, JpegOp
from bulwark.defenses import apply_defense
from bulwark.defenses.preprocess import PreprocessedDetector
from bulwark.models.backbones import TinyBackbone
from bulwark.models.base import Detector


@pytest.fixture
def detector():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return Detector(TinyBackbone()).eval()


def test_preprocess_wraps_detector(detector):
    config = DefenseConfig(kind="preprocess", preprocess=[JpegOp(op="jpeg", quality=50)])

    assert isinstance(apply_defense(detector, config, seed=0), PreprocessedDetector)


def test_preprocessed_detector_scores_images(detector):
    config = DefenseConfig(kind="preprocess", preprocess=[JpegOp(op="jpeg", quality=50)])
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        assert apply_defense(detector, config, seed=0)(images).shape == (4,)


@pytest.mark.parametrize("kind", ["none", "augment", "robust_backbone"])
def test_other_kinds_return_detector_unchanged(detector, kind):
    assert apply_defense(detector, DefenseConfig(kind=kind), seed=0) is detector
