# CLIP feature fidelity

`scripts/check_clip_fidelity.py`, run on 2026-12-30 (RTX 3060 Laptop, torch 2.11.0+cu128,
open_clip 4.3.0, official `clip` at d05afc4), 8 random 224 × 224 inputs:

| Backbone | Min cosine to official CLIP | Max abs difference |
|---|---|---|
| bulwark `ViT-L-14-quickgelu` | 1.000000 | 0 |
| bulwark `Detector` from pixels | 1.000000 | 0 |
| Control: `ViT-L-14` (plain GELU) | 0.887 | 3.49 |

The UnivFD backbone matches OpenAI's release exactly. Loading the OpenAI weights into the
plain-GELU architecture would have shifted every feature, so the QuickGELU name is required.
Peak GPU memory for the three models and 8 images: 4.0 GB.
