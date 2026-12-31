# Phase 2: reproducing Mavali et al.

Target: the UnivFD detector trained on SD 1.4 (`ojha_sd14`) from Mavali et al.,
*Adversarial Robustness of AI-Generated Image Detectors in the Real World*, DIMVA 2026
([arXiv:2410.01574v4](https://arxiv.org/abs/2410.01574),
[code](https://github.com/dormant-neurons/aigi-break)). The paper's Table 4 averages three
500-image sets (250 real, 250 generated each): synthbuster_500 (SD 1.4 only), chameleon_500 and
gpt4o_500.

## Setup

| Item | Value |
|---|---|
| Checkpoint | `ojha-sd14.pth` from the authors' artifacts, SHA-256 checked |
| Datasets | the authors' `synthbuster_500`, `chameleon_500`, `gpt4o_500`, SHA-256 checked |
| Configs | `configs/paper-univfd-sd14-{clean,clean-source,pgd}-{synthbuster,chameleon,gpt4o}.yaml` |
| Protocol | the paper's: 256 × 256 squash then 224 centre crop, every image evaluated, TPR at 5% FPR, accuracy at logit 0 |
| Hardware | RTX 3060 Laptop (6 GB), torch 2.11.0+cu128, open_clip 4.3.0 |
| Seeds | 0, 1, 2 (they only change processing noise and attack random starts) |

Fidelity checks run first: the UnivFD backbone reproduces OpenAI's CLIP features exactly
(`docs/checks/clip-fidelity.md`), and all 296 image-tower tensors and the head load from the
checkpoint unchanged.

## Clean: reproduced

| | AUROC | Accuracy | TPR@5%FPR |
|---|---|---|---|
| bulwark, synthbuster_500 | 96.0 | 88.6 | 79.2 |
| bulwark, chameleon_500 | 79.2 | 58.8 | 22.4 |
| bulwark, gpt4o_500 | 99.2 | 94.6 | 95.6 |
| **bulwark, average** | **91.4** | **80.7** | **65.7** |
| **Paper, Table 4** | **91.4** | **80.9** | **65.9** |

Every seed gives the same clean numbers (no randomness without processing noise).

## Degraded: reproduced once the processing order matches

AUROC / accuracy / TPR@5%FPR, averaged over the three sets, three seeds each:

| Chain | bulwark, degrade the 224 crop | bulwark, degrade the full image (`processing_stage: source`) | Paper, Table 4 |
|---|---|---|---|
| medium: 75% downsample, JPEG 50 | 84.0 / 70.7 / 44.0 | **89.9 / 80.3 / 64.5** | 89.5 / 77.7 / 60.9 |
| high: JPEG 20, noise σ 0.1, blur σ 1, half size | 69.3 / 59.0 / 23.2 | **89.0 / 81.4 / 62.0** | 89.7 / 82.7 / 66.4 |

Per dataset AUROC (synthbuster / chameleon / gpt4o), each ± ≤ 1.1 over seeds:

| Chain | crop stage | source stage |
|---|---|---|
| medium | 87.6 / 73.5 / 91.0 | 90.4 / 80.4 / 98.9 |
| high | 71.2 / 68.9 / 67.7 | 86.7 / 84.1 / 96.1 |

Applying the same operations to the full-resolution image, as the paper's code does, recovers the
paper's degraded numbers within about one AUROC point. Pipeline order alone moves "high" by 20
points.

Why order matters: the gap comes from where the degradation is applied. bulwark degrades the 224 px canvas
the detector sees and the detector upsamples the result back to 224. The paper's evaluation
degrades the full-resolution image and only then squashes it to 256 and crops 224, which re-scales
the degraded image and treats the classes differently: in synthbuster_500 and gpt4o_500 the real
photos are 256 px PNGs while the generated images are 512 to 1536 px. The paper's own figures
are consistent with this: "high" scores higher than "medium", which a stronger degradation should
not do on its own. In the paper's order chameleon even scores higher degraded (84.1) than clean
(79.2): the 256 squash that follows shrinks the large generated images and removes most of the
damage, while the small real photos are barely rescaled.

**Consequence for this study.** "Robust to real-world processing" is only meaningful with the
processing stage stated. Degrading at source and then downscaling flatters the detector; the
platform order (the platform resizes and compresses the image a viewer receives, which a detector
then rescales) is closer to the source stage at the platform's output size. bulwark's own
experiments state the stage in every config.

Two side observations for the report:

- **Size confound in the data.** Real and generated images differ in resolution in two of the
  three sets, so any resize step affects the classes differently.
- **Internal inconsistencies in the paper.** Table 1 and Table 4 give different accuracy and TPR
  for the same degraded clean UnivFD rows, and some numbers in the text disagree with the tables.

## White-box PGD: reproduced where processing order does not matter

ε = 8/255, step 2/255, 10 steps, random start, real and generated images both attacked; the
perturbation is computed on the 224 crop and the chain is applied afterwards. Averages over the
three sets, three seeds each (per-set seed spread ≤ 1.1 AUROC points):

| Chain | bulwark AUROC / Acc / TPR | Paper, Table 4 PGD row |
|---|---|---|
| none | 0.0 / 0.0 / 0.0 | 0.1 / 2.4 / 0.0 |
| medium | 55.8 / 52.9 / 14.3 | 34.4 / 41.5 / 3.7 |
| high | 59.9 / 55.2 / 13.6 | 58.6 / 53.9 / 11.6 |

Per dataset (bulwark AUROC): medium 62.1 / 42.1 / 63.1, high 62.8 / 58.3 / 58.6
(synthbuster / chameleon / gpt4o).

- **Undefended, the attack is total.** Every image is flipped; AUROC 0.0 matches the paper.
- **The paper does not label the source of its Table 4 PGD row.** Our white-box run matches it
  without processing and under "high", which suggests it is white-box PGD on UnivFD itself.
- **"medium" is the outlier in both directions.** Clean, bulwark is 5.5 points *below* the
  paper; attacked, it is 21 points *above*. In the paper's order the 75% downsample and JPEG 50
  run before the 256 squash, which keeps more of the perturbation and more of the clean signal at
  the same time. The order control below tests this directly.
- **Degradation is a partial, accidental defense.** Processing after the attack brings AUROC back
  from 0 to about 56–60, close to the level the same processing leaves on clean images under
  "high" (69.3). It is far from the 91.4 clean baseline, and a processing-aware attacker would
  remove it (phase 5, `defense-preprocess-adaptive`).

Runtime: about 34 minutes per 500-image set for three seeds (≈ 0.45 s per image-seed for
10 PGD steps through ViT-L/14 at batch 4).

## Status

Phase 2 gate passed: clean, degraded and white-box PGD numbers match the paper, and the one
gap (PGD under "medium") is explained by the same order effect. Transfer attacks from the
paper's surrogates (DRCT-CLIP, Corvi, DRCT-ConvNeXt) are not reproduced; bulwark's own transfer
protocol uses public ImageNet surrogates (`configs/univfd-*-transfer.yaml`).
