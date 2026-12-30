"""The evasion objective, the L-infinity projection, the Attack protocol and the null attack.

Attacks work in pixel space on ``[B, 3, H, W]`` float images in ``[0, 1]``; detectors normalise
internally, so a perturbation budget means the same thing for every backbone.
"""

from typing import Protocol

import torch
import torch.nn.functional as F


class Attack(Protocol):
    """An evasion attack: ``(images, labels) -> adversarial images`` of the same shape."""

    def __call__(self, images: torch.Tensor, labels: torch.Tensor, /) -> torch.Tensor:
        """Perturb a batch.

        Args:
            images: ``[B, 3, H, W]`` float images in ``[0, 1]``.
            labels: ``[B]`` true labels, 1 for generated.

        Returns:
            The adversarial images, same shape, still in ``[0, 1]``.
        """
        ...


def evasion_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy of logits against the true labels; the attacker maximises it.

    Args:
        logits: ``[B]`` detector logits.
        labels: ``[B]`` labels, integer or float, 1 for generated.

    Returns:
        A scalar tensor.
    """
    return F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))


def project_linf(x_adv: torch.Tensor, x: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Project into the L-infinity ball of radius ``epsilon`` around ``x`` and into ``[0, 1]``.

    Args:
        x_adv: Candidate adversarial images.
        x: Original images.
        epsilon: Ball radius in pixel units.

    Returns:
        The projected images.
    """
    return torch.clamp(x_adv, min=x - epsilon, max=x + epsilon).clamp(0.0, 1.0)


class NoAttack:
    """The null attack: returns the images unchanged."""

    def __call__(self, images: torch.Tensor, labels: torch.Tensor, /) -> torch.Tensor:
        """Return ``images`` as they are.

        Args:
            images: Input batch.
            labels: Ignored.

        Returns:
            ``images``.
        """
        return images
