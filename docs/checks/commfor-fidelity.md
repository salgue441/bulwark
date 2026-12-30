# Community Forensics fidelity

`scripts/check_commfor_fidelity.py`, run on 2026-12-30 (RTX 3060 Laptop, torch 2.11.0+cu128,
timm 1.0.32) with `model.safetensors` from `OwensLab/commfor-model-384` (revision 6076002):

| Model | Logits on 4 random 384 × 384 inputs |
|---|---|
| Release's `ViTClassifier` (timm ViT-S/16-384, ImageNet normalisation) | -1.5554, -1.6512, -2.3140, -2.1107 |
| bulwark `commfor` detector from pixels | -1.5554, -1.6512, -2.3140, -2.1107 |

Maximum absolute difference: 0. The release labels real 0 and fake 1, as bulwark does, so a
positive logit means generated in both.

Two details from the authors' code that the detector had to follow: normalisation uses ImageNet
mean and standard deviation (timm's config for this ViT says 0.5), and the classifier lives at
`vit.head` inside the ViT. Their evaluation resizes the shorter side to 440 before a 384 centre
crop; bulwark crops at native resolution instead (architecture §8), which is a protocol choice
to state in the report.
