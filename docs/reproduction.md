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
| Configs | `configs/paper-univfd-sd14-{clean,pgd}-{synthbuster,chameleon,gpt4o}.yaml` |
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

## Degraded: not reproduced, and why it matters

| Chain | bulwark AUROC (avg) | Paper AUROC (Table 4) |
|---|---|---|
| medium: 75% downsample, JPEG 50 | 84.0 | 89.5 |
| high: JPEG 20, noise σ 0.1, blur σ 1, half size | 69.3 | 89.7 |

Per dataset (bulwark): medium 87.6 / 73.5 / 91.0, high 71.2 / 68.9 / 67.7
(synthbuster / chameleon / gpt4o), each ± < 0.02 over seeds.

Hypothesis: the gap comes from where the degradation is applied. bulwark degrades the 224 px canvas
the detector sees and the detector upsamples the result back to 224. The paper's evaluation
degrades the full-resolution image and only then squashes it to 256 and crops 224, which re-scales
the degraded image and treats the classes differently: in synthbuster_500 and gpt4o_500 the real
photos are 256 px PNGs while the generated images are 512 to 1536 px. The paper's own figures
are consistent with this: "high" scores higher than "medium", which a stronger degradation should
not do on its own. A controlled comparison of both orders on the same images is the next step
(`processing_stage: source`).

Two side observations for the report:

- **Size confound in the data.** Real and generated images differ in resolution in two of the
  three sets, so any resize step affects the classes differently.
- **Internal inconsistencies in the paper.** Table 1 and Table 4 give different accuracy and TPR
  for the same degraded clean UnivFD rows, and some numbers in the text disagree with the tables.

## White-box PGD

Running.
