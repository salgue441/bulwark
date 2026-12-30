"""Check that bulwark's ``commfor`` detector reproduces the Community Forensics release.

Loads ``OwensLab/commfor-model-384`` (``model.safetensors``) twice: once the way the release's
own ``ViTClassifier`` does (a timm ViT with a one-logit head, ImageNet normalisation) and once
through ``build_detector``, then compares logits on identical pixel inputs.

Usage::

    uv run python scripts/check_commfor_fidelity.py weights/commfor/model.safetensors
"""

import sys
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file

from bulwark.config import DetectorConfig
from bulwark.models.registry import build_detector

IMAGENET_MEAN = (0.485, 0.456, 0.406)
"""ImageNet normalisation mean, as in the release's training code."""

IMAGENET_STD = (0.229, 0.224, 0.225)
"""ImageNet normalisation standard deviation, as in the release's training code."""


@torch.no_grad()
def main(weights: Path) -> None:
    """Print both models' logits on four random 384 x 384 images and their largest difference."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # The release's ViTClassifier: a timm ViT-S/16-384 with a one-logit head, wrapped as `vit`.
    theirs = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
    theirs.load_state_dict({k.removeprefix("vit."): v for k, v in load_file(str(weights)).items()})
    theirs.eval().to(device)

    ours = build_detector(DetectorConfig(name="commfor", pretrained=False, checkpoint=weights))
    ours.eval().to(device)

    torch.manual_seed(0)
    x = torch.rand(4, 3, 384, 384, device=device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    reference = theirs((x - mean) / std).squeeze(-1)
    logits = ours(x)
    print("release", [round(v, 4) for v in reference.tolist()])
    print("bulwark", [round(v, 4) for v in logits.tolist()])
    print("max |diff|", (reference - logits).abs().max().item())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
