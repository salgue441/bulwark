"""Build an attack from its config.

Attacks are looked up by :attr:`AttackConfig.kind`; adding one is a new builder decorated with
:func:`register_attack`, plus its kind in :class:`AttackConfig`.
"""

from collections.abc import Callable, Sequence

import torch
from torch import nn

from bulwark.attacks.base import Attack, NoAttack
from bulwark.attacks.diverse_input import DiverseInput
from bulwark.attacks.pgd import PGD, InputTransform
from bulwark.config import AttackConfig

type AttackBuilder = Callable[[AttackConfig, Sequence[nn.Module], torch.Generator | None], Attack]
"""Builds an attack from its config, the attacked models and an optional generator."""

_BUILDERS: dict[str, AttackBuilder] = {}


def register_attack(kind: str) -> Callable[[AttackBuilder], AttackBuilder]:
    """Register an attack builder under ``kind``.

    Args:
        kind: The value of ``AttackConfig.kind`` the builder handles.

    Returns:
        A decorator that registers the builder and returns it unchanged. Registering a kind
        again replaces the earlier builder.
    """

    def decorator(builder: AttackBuilder) -> AttackBuilder:
        _BUILDERS[kind] = builder
        return builder

    return decorator


def build_attack(
    config: AttackConfig, models: Sequence[nn.Module], generator: torch.Generator | None = None
) -> Attack:
    """Build the attack a config describes.

    Args:
        config: The attack config.
        models: The models the attacker differentiates (surrogates or the target).
        generator: Source of the attack's randomness (random start, DI draws).

    Returns:
        ``NoAttack`` for ``none``, ``PGD`` for ``pgd`` and ``PGD`` with a ``DiverseInput``
        transform for ``di``.

    Raises:
        KeyError: If ``config.kind`` has no registered builder.
    """
    # AttackConfig validates ``kind``, so a miss here means a kind was added without a builder.
    return _BUILDERS[config.kind](config, models, generator)


def _pgd(
    config: AttackConfig,
    models: Sequence[nn.Module],
    generator: torch.Generator | None,
    input_transform: InputTransform | None,
) -> PGD:
    return PGD(
        models,
        epsilon=config.epsilon,
        step_size=config.step_size,
        steps=config.steps,
        momentum=config.momentum,
        random_start=config.random_start,
        input_transform=input_transform,
        generator=generator,
    )


@register_attack("none")
def _build_none(
    config: AttackConfig, models: Sequence[nn.Module], generator: torch.Generator | None
) -> Attack:
    return NoAttack()


@register_attack("pgd")
def _build_pgd(
    config: AttackConfig, models: Sequence[nn.Module], generator: torch.Generator | None
) -> Attack:
    return _pgd(config, models, generator, input_transform=None)


@register_attack("di")
def _build_di(
    config: AttackConfig, models: Sequence[nn.Module], generator: torch.Generator | None
) -> Attack:
    transform = DiverseInput(config.di_probability, config.di_resize_ratio, generator)
    return _pgd(config, models, generator, input_transform=transform)
