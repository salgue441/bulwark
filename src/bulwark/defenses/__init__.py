"""Defenses: degradation-augmented training, robust backbones and input preprocessing.

Only preprocessing acts at inference and wraps the detector; augmentation lives in training and
a robust backbone is just another detector config, so both leave the detector unchanged here.
"""

from collections.abc import Callable

from torch import nn

from bulwark.config import DefenseConfig
from bulwark.defenses.augment import RandomDegradation
from bulwark.defenses.preprocess import PreprocessedDetector, straight_through
from bulwark.processing import Chain

__all__ = ["PreprocessedDetector", "RandomDegradation", "apply_defense", "straight_through"]

type DefenseWrapper = Callable[[nn.Module, DefenseConfig, int], nn.Module]
"""Wraps a detector in an inference-time defense."""


def _wrap_preprocess(detector: nn.Module, config: DefenseConfig, seed: int) -> nn.Module:
    return PreprocessedDetector(detector, Chain.from_specs(config.preprocess), seed)


# Kinds missing here act outside inference and leave the detector as it is.
_WRAPPERS: dict[str, DefenseWrapper] = {"preprocess": _wrap_preprocess}


def apply_defense(detector: nn.Module, config: DefenseConfig, seed: int) -> nn.Module:
    """Apply a defense to a detector for inference.

    Args:
        detector: The detector to defend.
        config: The defense.
        seed: Base seed for randomised preprocessing.

    Returns:
        A :class:`PreprocessedDetector` for ``preprocess``; ``detector`` itself for every other
        kind.

    Raises:
        KeyError: If a preprocessing op is not registered.
    """
    wrap = _WRAPPERS.get(config.kind)
    return detector if wrap is None else wrap(detector, config, seed)
