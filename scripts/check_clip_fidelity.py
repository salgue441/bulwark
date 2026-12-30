"""Check that the UnivFD backbone reproduces OpenAI's CLIP ViT-L/14 image features.

Compares ``bulwark``'s open_clip backbone (``ViT-L-14-quickgelu``) with the official ``clip``
package on identical inputs, and the plain-GELU variant as a control that should drift.

Usage (needs a GPU or patience, and the official package installed without its dependencies)::

    uv pip install --no-deps git+https://github.com/openai/CLIP.git ftfy regex
    uv run python scripts/check_clip_fidelity.py
"""

import clip
import torch

from bulwark.models.backbones import ClipBackbone
from bulwark.models.base import Detector

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
"""OpenAI CLIP normalisation mean."""

CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
"""OpenAI CLIP normalisation standard deviation."""


def _normalise(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _report(name: str, features: torch.Tensor, reference: torch.Tensor) -> None:
    cosine = torch.nn.functional.cosine_similarity(features, reference).min().item()
    diff = (features - reference).abs().max().item()
    print(f"{name:34s} min cosine {cosine:.6f}  max |diff| {diff:.2e}")


@torch.no_grad()
def main() -> None:
    """Print feature agreement for the bulwark backbone, the detector path and the control."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    x = torch.rand(8, 3, 224, 224, device=device)

    official, _ = clip.load("ViT-L/14", device=device, jit=False)
    reference = official.float().eval().encode_image(_normalise(x))

    backbone = ClipBackbone.from_open_clip("ViT-L-14-quickgelu", "openai").to(device).eval()
    _report("bulwark ViT-L-14-quickgelu", backbone(_normalise(x)), reference)

    # The detector normalises internally; capture what its backbone produces from pixels.
    captured: list[torch.Tensor] = []
    detector = Detector(backbone).to(device).eval()
    hook = detector.backbone.register_forward_hook(lambda _m, _i, out: captured.append(out))
    detector(x)
    hook.remove()
    _report("bulwark Detector (pixel input)", captured[0], reference)

    control = ClipBackbone.from_open_clip("ViT-L-14", "openai").to(device).eval()
    _report("control: ViT-L-14 (plain GELU)", control(_normalise(x)), reference)


if __name__ == "__main__":
    main()
