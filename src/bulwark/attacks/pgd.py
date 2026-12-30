"""Ensemble projected gradient descent, with MI-FGSM momentum and an optional input transform."""

from collections.abc import Callable, Sequence

import torch
from torch import nn

from bulwark.attacks.base import evasion_loss, project_linf

type InputTransform = Callable[[torch.Tensor], torch.Tensor]
"""A differentiable transform applied to the adversarial batch before each forward pass."""

# Guards the L1 normalisation against an all-zero gradient.
_MIN_NORM = 1e-12


def _identity(x: torch.Tensor) -> torch.Tensor:
    return x


class PGD:
    """L-infinity PGD maximising the mean evasion loss over an ensemble of models.

    Gradients are taken with respect to the input only. Each step accumulates the per-image
    L1-normalised gradient with ``momentum`` (MI-FGSM; ``momentum=0`` is plain PGD) and moves
    by ``step_size`` along its sign, then projects back into the epsilon-ball and ``[0, 1]``.
    """

    def __init__(  # noqa: PLR0913 - the attack's hyper-parameters are its interface
        self,
        models: Sequence[nn.Module],
        *,
        epsilon: float,
        step_size: float,
        steps: int,
        momentum: float = 0.0,
        random_start: bool = True,
        input_transform: InputTransform | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        """Configure the attack.

        Args:
            models: Differentiable detectors returning ``[B]`` logits; put in eval mode on use.
            epsilon: L-infinity budget in pixel units.
            step_size: Per-step size in pixel units.
            steps: Number of iterations.
            momentum: MI-FGSM decay factor; 0 disables momentum.
            random_start: Start from a uniform point in the epsilon-ball.
            input_transform: Applied before every forward pass, e.g. :class:`DiverseInput`.
            generator: Source of the random start.
        """
        self.models = tuple(models)
        self.epsilon = epsilon
        self.step_size = step_size
        self.steps = steps
        self.momentum = momentum
        self.random_start = random_start
        self.input_transform = input_transform if input_transform is not None else _identity
        self.generator = generator

    def __call__(self, images: torch.Tensor, labels: torch.Tensor, /) -> torch.Tensor:
        """Perturb a batch.

        Args:
            images: ``[B, 3, H, W]`` float images in ``[0, 1]``.
            labels: ``[B]`` true labels.

        Returns:
            Adversarial images within ``epsilon`` of ``images`` and in ``[0, 1]``.
        """
        for model in self.models:
            model.eval()
        x = images.detach()
        x_adv = self._start(x)
        velocity = torch.zeros_like(x)
        for _ in range(self.steps):
            gradient = self._gradient(x_adv, labels)
            norm = gradient.abs().sum(dim=(1, 2, 3), keepdim=True).clamp_min(_MIN_NORM)
            velocity = self.momentum * velocity + gradient / norm
            x_adv = project_linf(x_adv + self.step_size * velocity.sign(), x, self.epsilon)
        return x_adv

    def _start(self, x: torch.Tensor) -> torch.Tensor:
        if not self.random_start:
            return x.clone()
        # Draw where the generator lives, then move: a CPU generator cannot fill a CUDA tensor.
        device = self.generator.device if self.generator is not None else x.device
        noise = torch.rand(x.shape, generator=self.generator, dtype=x.dtype, device=device)
        noise = noise.to(x.device)
        return project_linf(x + (2.0 * noise - 1.0) * self.epsilon, x, self.epsilon)

    def _gradient(self, x_adv: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x_adv = x_adv.detach().requires_grad_(True)
        losses = [evasion_loss(model(self.input_transform(x_adv)), labels) for model in self.models]
        loss = torch.stack(losses).mean()
        (gradient,) = torch.autograd.grad(loss, x_adv)
        return gradient.detach()
