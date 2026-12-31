<div align="center">

# bulwark

**Do cheap defenses still keep AI-image detectors honest once images are compressed, resized and attacked?**

[![CI](https://github.com/salgue441/bulwark/actions/workflows/ci.yml/badge.svg)](https://github.com/salgue441/bulwark/actions/workflows/ci.yml)
![status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange)
![python: 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)
![mypy: strict](https://img.shields.io/badge/mypy-strict-2a6db2)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

[How it works](#how-it-works) · [Quickstart](#quickstart) · [Running the study](#running-the-study) · [Architecture](docs/architecture.md) · [Roadmap](#roadmap)

</div>

---

bulwark is a small, reproducible benchmark for **defenses** of AI-generated image detectors. It
runs one fixed protocol (same splits, seeds, processing chains and attack budget for every cell)
across detectors, defenses, attacks and social-media style processing, and reports how much each
defense buys under attack and what it costs on clean images.

> **Status: pre-alpha.** The pipeline is complete and tested end to end on a synthetic dataset.
> No results on real detectors are reported yet: every hypothesis below is still open.

## Why

That detectors break under resizing, JPEG and adversarial noise is already published. What is
not settled is **which low-cost defenses hold up**, on **recent detectors and generators**, and at
**what price in clean accuracy**. [Mavali et al. (DIMVA 2026)](https://arxiv.org/abs/2410.01574)
list exactly this comparison under a common threat model as future work. bulwark is built to run it.

| | Hypothesis |
|---|---|
| **H1** | A recent strong detector (Community Forensics) also loses much of its accuracy under transferred adversarial perturbations. |
| **H2** | Degradation-augmented training helps against resizing and compression, but not much against adversarial perturbations. |
| **H3** | An adversarially pre-trained backbone helps against perturbations, at a cost of a few points of clean accuracy. |

## How it works

```mermaid
flowchart LR
    D[(Dataset<br/>manifest)] --> S[Fixed split<br/>hash of path + seed]
    S --> A{Attack<br/>generated images}
    A -- PGD / DI-MI-FGSM<br/>on surrogates --> Q[Save as 8-bit]
    A -- none --> Q
    Q --> P[Processing chain<br/>clean · light · heavy]
    P --> F[Defense<br/>preprocess?]
    F --> T[Detector<br/>backbone + linear head]
    T --> M[AUROC · TPR@1%FPR<br/>bootstrap CI]
    M --> L[(Stamped JSONL log)]
    L --> R[Report<br/>mean ± std, 3 seeds]
```

The attacker perturbs a generated image and uploads it; the platform resizes and re-encodes it;
the detector, possibly defended, scores it. Every result row records the config hash, git commit,
seed and library versions that produced it.

### The protocol

| Axis | Values |
|---|---|
| Detectors | [UnivFD](https://github.com/WisconsinAIVision/UniversalFakeDetect) (reproduction), [Community Forensics](https://github.com/JeongsooP/Community-Forensics) |
| Data | Synthbuster, Chameleon, and one 2025–2026 generator set (e.g. OpenFake) |
| Processing | **clean**; **light**: 75% downsample + JPEG 50; **heavy**: 50% downsample, blur, noise, JPEG 20 |
| Attacks | PGD and diverse-input MI-FGSM on surrogate models, L∞ ε = 8/255; adaptive BPDA against preprocessing |
| Defenses | Degradation-augmented training · robust (adversarially pre-trained) backbone · input preprocessing |
| Metrics | AUROC, TPR at 1% FPR (never interpolated), clean-accuracy cost, 95% bootstrap intervals |

### Design principles

- **The protocol is data, not code.** One YAML file per experiment, hashed into every result.
  Comparing two defenses means comparing two configs that differ in one block.
- **Pixel space everywhere.** Normalisation lives inside the detector, so ε-balls, quantisation and
  processing all act on real pixels.
- **No silent resampling.** Images are centre-cropped at native resolution to the detector's input
  size; resizing happens only where the protocol says the platform resizes.
- **Defenses face an attacker who knows them.** Preprocessing is also evaluated against a
  white-box attacker using straight-through gradients.
- **Runs without a GPU.** The full pipeline runs on a CPU against a synthetic dataset, so anyone can
  check the code before downloading a single weight.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/salgue441/bulwark && cd bulwark
uv sync --extra cpu            # or --extra cu128 for a CUDA 12.8 build of torch

# End-to-end smoke run on a synthetic dataset (CPU, seconds)
uv run bulwark synth data/synthetic
for seed in 0 1 2; do
  uv run bulwark train configs/smoke.yaml --seed $seed --out "runs/smoke/head-s{seed}.pt"
done
uv run bulwark evaluate configs/smoke-clean.yaml   # no attack
uv run bulwark evaluate configs/smoke.yaml         # white-box PGD, ε = 8/255
uv run bulwark report results/smoke.jsonl
```

`report` aggregates the three seeds into the same kind of table the study will publish. On a
CPU the whole run takes a few minutes and prints something like:

| experiment | attack | processing | seeds | auroc |
| --- | --- | --- | --- | --- |
| smoke-clean | none | clean | 3 | 0.741 ± 0.004 |
| smoke-clean | none | heavy | 3 | 0.516 ± 0.001 |
| smoke | pgd | clean | 3 | 0.279 ± 0.002 |
| smoke | pgd | heavy | 3 | 0.494 ± 0.007 |

These numbers come from a toy detector on synthetic images and only show that every stage is
wired up: heavy processing erases the high-frequency cue the toy detector relies on, and PGD drives
it below chance. They say nothing about real detectors.

`{seed}` in a checkpoint path is replaced by the seed, so each seed evaluates the head trained
under that seed.

## Running the study

```bash
uv sync --extra cu128 --extra models      # open_clip + timm for the real detectors
```

1. **Get data and weights** (see the table below), and build a manifest per dataset:

   ```bash
   uv run bulwark manifest data/synthbuster/raise --out data/synthbuster/manifest.csv --label real --source synthbuster
   uv run bulwark manifest data/synthbuster/dalle3 --out data/synthbuster/manifest.csv --label fake --source synthbuster --generator dalle3 --append
   uv run bulwark splits configs/univfd-clean.yaml        # split sizes + manifest hash
   ```

2. **Reproduce the baseline**, then the transferred attacks:

   ```bash
   uv run bulwark train configs/surrogate-resnet50.yaml --seed 0 --out runs/surrogates/resnet50-head.pt
   uv run bulwark train configs/surrogate-vitb16.yaml   --seed 0 --out runs/surrogates/vitb16-head.pt
   uv run bulwark evaluate configs/univfd-clean.yaml
   uv run bulwark evaluate configs/univfd-pgd-transfer.yaml
   uv run bulwark evaluate configs/univfd-di-transfer.yaml
   uv run bulwark evaluate configs/univfd-whitebox.yaml
   ```

3. **Compare defenses against their paired baselines.** Every compared config shares the
   processing chains and the surrogate ensemble, so a difference is the defense's doing:

   | Defense config | Paired baseline | What differs |
   |---|---|---|
   | `defense-augment.yaml` | `univfd-retrained.yaml` | Augmentation only; both heads trained by `bulwark train` per seed |
   | `defense-robust-backbone.yaml` | `probe-resnet50.yaml` | Adversarial pretraining only; same ResNet-50 architecture |
   | `defense-preprocess-adaptive.yaml` | `univfd-whitebox.yaml` | Preprocessing in front of the detector, white-box attacker in both |

   ```bash
   for seed in 0 1 2; do
     uv run bulwark train configs/univfd-retrained.yaml --seed $seed --out "runs/retrained/head-s{seed}.pt"
     uv run bulwark train configs/defense-augment.yaml  --seed $seed --out "runs/augment/head-s{seed}.pt"
   done
   uv run bulwark evaluate configs/univfd-retrained.yaml
   uv run bulwark evaluate configs/defense-augment.yaml
   uv run bulwark report results/log.jsonl --clean-only --out results/main-table.md
   ```


| Command | What it does |
|---|---|
| `bulwark synth OUT` | Write the synthetic smoke dataset |
| `bulwark manifest DIR --out FILE --label real\|fake --source NAME` | Index a directory of images |
| `bulwark splits CONFIG` | Show split sizes per generator and the manifest hash |
| `bulwark hash CONFIG` | Print the config hash stamped on results |
| `bulwark train CONFIG --seed K --out FILE` | Train a detector head (augmented when the config says so); `{seed}` in `FILE` is replaced |
| `bulwark evaluate CONFIG` | Run the protocol and append stamped rows to the log |
| `bulwark report [LOG] [--clean-only]` | Aggregate seeds into a Markdown table; reruns replace earlier rows |

### Data and weights

Nothing here is redistributed. Check each licence before use; the code only reads local copies.

| Resource | Used for | Where | Licence |
|---|---|---|---|
| Synthbuster | 9 diffusion generators × 1000 images | [Zenodo 10066460](https://zenodo.org/records/10066460) (12.4 GB) | CC BY-NC-SA 4.0 |
| RAISE-1k | The real photos Synthbuster is paired with | [RAISE download page](https://loki.disi.unitn.it/RAISE/download.html) | Non-commercial research |
| Chameleon | Hard, human-misjudged generated images | Yan et al., ICLR 2025 | See its release |
| OpenFake (or similar) | 2025–2026 generators | Its dataset card | See its card |
| RAID | Ready-made transferable adversarial images | Its release page | See its release |
| UnivFD `fc_weights.pth` → `weights/univfd/` | Linear head over CLIP ViT-L/14 | [UnivFD repository](https://github.com/WisconsinAIVision/UniversalFakeDetect/tree/main/pretrained_weights) | MIT |
| Community Forensics `model.safetensors` → `weights/commfor/` | Recent detector for H1 | [OwensLab/commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) | MIT |

Both detectors are verified against their authors' code: `scripts/check_clip_fidelity.py` and
`scripts/check_commfor_fidelity.py` reproduce the released features and logits exactly
([results](docs/checks/)).

## Results

None yet. The main table will appear here once phase 4 is complete, with every number traceable
to a config hash and commit in `results/log.jsonl`.

## Roadmap

| Phase | 2027 | Output | Gate before moving on |
|---|---|---|---|
| 1. Read and set up | Jan | Related-work notes, data access, this repository | The question is still open; licences allow the use |
| 2. Reproduce | Feb–Mar | UnivFD under one attack | Numbers close to the paper's, or the gap explained |
| 3. Extend | Apr | Community Forensics and newer generators | Clean results sensible before any attack |
| 4. Defend | May | Three defenses compared | Each result repeats across 3 seeds |
| 5. Write | Jun | 6–8 page report | Read by a referee |
| 6. Release | Jul | Code and preprint | A stranger can rerun the main table |

If time runs short, input preprocessing is dropped first, then the newer generator set.

**Phase 2 done:** the paper's UnivFD numbers are reproduced (clean AUROC 91.4 against 91.4,
white-box PGD 0.0 against 0.1), and the degraded results only match when processing runs on the
full-resolution image. Details in [docs/reproduction.md](docs/reproduction.md).

## Project layout

```
configs/            one YAML per experiment; the processing chains are the shared protocol
docs/architecture.md how it is built: threat model, protocol, module contracts, decisions
src/bulwark/
  config.py         experiment schema and config hash
  processing.py     resize, JPEG, blur, noise as registered ops
  data/             manifests, deterministic splits, canvas loading, synthetic data
  models/           detector = resize → normalise → backbone → linear head
  attacks/          PGD / MI-FGSM, diverse inputs
  defenses/         augmentation, straight-through preprocessing
  metrics.py        AUROC, TPR@FPR, bootstrap
  results.py        stamped run log and report tables
  train.py          head training with validation-based selection
  evaluate.py       the protocol, end to end
tests/              offline CPU tests for every module contract
```

## Development

```bash
uv sync --extra cpu
uv run pytest            # 95% line + branch coverage floor
uv run mypy              # strict
uv run ruff check . && uv run ruff format --check .
```

See [docs/architecture.md](docs/architecture.md) for module contracts and how to add a detector,
attack, defense or processing op.

## Responsible use

Attacks in this repository are run only against models the experimenter hosts. They are not
meant for, and must not be used against, commercial detection services or real moderation
systems. The goal is to measure which defenses work so detectors can be made sturdier.

## References

- Mavali, Ricker, Pape, Fischer, Schönherr. Adversarial Robustness of AI-Generated Image Detectors in the Real World. DIMVA 2026. [arXiv:2410.01574](https://arxiv.org/abs/2410.01574), [code](https://github.com/dormant-neurons/aigi-break).
- Ojha, Li, Lee. Towards Universal Fake Image Detectors that Generalize Across Generative Models. CVPR 2023.
- Park, Owens. Community Forensics: Using Thousands of Generators to Train Fake Image Detectors. CVPR 2025.
- Bammey. Synthbuster: Towards Detection of Diffusion Model Generated Images. IEEE OJSP 2023.
- Yan et al. A Sanity Check for AI-generated Image Detection. ICLR 2025.
- Wang et al. CNN-generated images are surprisingly easy to spot… for now. CVPR 2020.
- Madry et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR 2018.
- Dong et al. Boosting Adversarial Attacks with Momentum. CVPR 2018.
- Xie et al. Improving Transferability of Adversarial Examples with Input Diversity. CVPR 2019.
- Athalye, Carlini, Wagner. Obfuscated Gradients Give a False Sense of Security. ICML 2018.

## Citing

See [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
