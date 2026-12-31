# Architecture

This document describes how bulwark is built: the evaluation protocol it implements, the threat
model behind it, the modules that make up the package, the contract of each one, and the choices
that keep results reproducible. Read it before changing the protocol or adding a detector,
attack or defense.

- [1. What the system has to do](#1-what-the-system-has-to-do)
- [2. Threat model](#2-threat-model)
- [3. The evaluation protocol](#3-the-evaluation-protocol)
- [4. Package layout](#4-package-layout)
- [5. Module contracts](#5-module-contracts)
- [6. Configuration](#6-configuration)
- [7. Reproducibility](#7-reproducibility)
- [8. Design decisions](#8-design-decisions)
- [9. Extending bulwark](#9-extending-bulwark)
- [10. Testing strategy](#10-testing-strategy)

## 1. What the system has to do

The research question is whether low-cost defenses still protect AI-image detectors when the
detector is recent, the generator is recent and the image has been processed the way social
media processes it. Answering it takes one fixed experiment repeated over a grid:

```
detectors × defenses × attacks × processing chains × datasets × seeds
```

Every cell yields AUROC and the true-positive rate at 1% false positives, and every defended
cell is paired with its undefended baseline so the clean-accuracy cost of the defense can be read
off directly. The system therefore has four jobs:

1. **Hold the protocol still.** Splits, seeds, processing parameters and attack budgets are fixed
   in configuration and hashed, so two defenses are only ever compared under identical
   conditions.
2. **Make each axis pluggable.** A detector, attack, defense or processing operation is added by
   registering one implementation, never by editing the pipeline.
3. **Stamp every number.** Each result row carries the config hash, git commit, seed and package
   versions that produced it.
4. **Run anywhere.** The full pipeline runs on a CPU against a synthetic dataset in seconds, so
   tests and newcomers never need a GPU or a dataset licence to check that it works.

## 2. Threat model

| Aspect | Choice | Why |
|---|---|---|
| Attacker goal | Evasion: a generated image is scored as real | The harmful case for a detector deployed in moderation |
| Attacker knowledge (default) | Black-box transfer: gradients of surrogate detectors the attacker trains, not of the target | Matches Mavali et al. and realistic deployments |
| Attacker knowledge (adaptive) | White-box on the defended model, with BPDA through non-differentiable preprocessing | A defense that only works against an unaware attacker is not a defense |
| Budget | L∞, ε = 8/255, on the canvas (the detector input size: 224 px for UnivFD) | Standard budget; visible artefacts are rare at this level |
| Images attacked | Generated images only | Pushing real images to "fake" is a different (and cheaper) attack |
| Channel | Perturb → save as 8-bit PNG → platform processing → detector | The attacker controls the upload, the platform controls everything after it |
| Out of scope | Commercial detection services; attacks on training data | Only models we run ourselves are attacked |

## 3. The evaluation protocol

```mermaid
flowchart LR
    M[(Manifest<br/>path, label,<br/>source, generator)] --> S[Hash-based split<br/>train / val / test]
    S --> L[Load canvas<br/>centre crop at the<br/>detector input size]
    L --> A{Attack<br/>fakes only}
    A -- none --> Q[Quantise to uint8]
    A -- PGD / DI on surrogates --> Q
    Q --> P1[clean]
    Q --> P2[light<br/>75% resize, JPEG 50]
    Q --> P3[heavy<br/>50% resize, blur,<br/>noise, JPEG 20]
    P1 & P2 & P3 --> D[Defended detector<br/>preprocess? → resize →<br/>normalise → backbone → head]
    D --> R[Scores]
    R --> MT[AUROC, TPR@1%FPR,<br/>bootstrap CI]
    MT --> LOG[(results/log.jsonl<br/>stamped rows)]
    LOG --> REP[Report<br/>mean ± std over seeds]
```

The three defenses enter at different points:

| Defense | Where it acts | Realised by |
|---|---|---|
| Degradation-augmented training | Training of the detector head | `bulwark train` with `defense.kind: augment`, then evaluate with that checkpoint |
| Robust backbone | Feature extractor | A `probe` detector over an adversarially pre-trained `timm` backbone |
| Input preprocessing | Inference, before the detector | `PreprocessedDetector` wraps the detector; the adaptive attacker differentiates through it with BPDA |

Phases of the study map onto configurations rather than code: phase 2 is
`configs/univfd-pgd-transfer.yaml`, phase 3 adds detector and dataset entries, phase 4 adds one config per
defense. The code is complete for every phase; what changes is data and weights.

## 4. Package layout

```
src/bulwark/
├── config.py            experiment schema (pydantic), fraction parsing, config hash
├── seeding.py           global seeding and stable derived seeds
├── processing.py        PIL processing ops, op registry, chains, batch processing
├── metrics.py           AUROC, TPR@FPR, stratified bootstrap, seed aggregation
├── results.py           stamped run records, JSONL log, report tables
├── train.py             head training with model selection on validation AUROC
├── evaluate.py          the protocol: split → attack → process → score → record
├── cli.py               `bulwark` command line (typer)
├── data/
│   ├── manifest.py      manifest rows, image discovery, CSV I/O, deterministic splits
│   ├── dataset.py       canvas loading, torch Dataset
│   └── synthetic.py     tiny offline dataset for smoke runs and tests
├── models/
│   ├── base.py          Detector = resize → normalise → backbone → linear head
│   ├── backbones.py     Tiny, CLIP (open_clip) and timm backbones
│   └── registry.py      detector registry and checkpoint loading
├── attacks/
│   ├── base.py          evasion loss, L∞ projection, the Attack protocol, NoAttack
│   ├── pgd.py           ensemble PGD / MI-FGSM with an optional input transform
│   ├── diverse_input.py random resize-and-pad transform (DI)
│   └── registry.py      build an attack from its config
└── defenses/
    ├── augment.py       random degradations for augmented training
    ├── preprocess.py    straight-through (BPDA) wrapper around a processing chain
    └── __init__.py      apply a defense to a detector
```

Dependencies point one way: `config` and `seeding` at the bottom; `processing`, `metrics`,
`data`, `models` above them; `attacks` and `defenses` above `models`; `train` and `evaluate`
above everything; `cli` at the edge. Only `cli` touches the terminal and only `models.backbones`
imports `open_clip` or `timm`, lazily, so the core installs and tests without either.

## 5. Module contracts

Conventions everywhere:

- Images are `torch.float32` tensors of shape `[B, 3, H, W]` with values in `[0, 1]`.
  Normalisation happens **inside** the detector, so attacks and projections work in pixel space.
- A detector returns one logit per image, shape `[B]`; **positive means generated**. Label 1 is
  generated, label 0 is real.
- File formats are pydantic v2 models with `ConfigDict(frozen=True, extra="forbid")`; value
  objects are `@dataclass(frozen=True, slots=True)`.
- Randomness is passed in (`numpy.random.Generator`, `torch.Generator` or an integer seed); no
  module reads global random state except `seeding.seed_everything`.

### `bulwark.config`

| Item | Contract |
|---|---|
| `parse_fraction(value: str \| float) -> float` | Accepts `"8/255"`, `"0.5"` or a number. Raises `ValueError` on malformed input, a zero denominator or a negative result. |
| `ResizeOp(op="resize", scale)` | `0 < scale <= 1`. |
| `JpegOp(op="jpeg", quality)` | `1 <= quality <= 100`. |
| `BlurOp(op="blur", sigma)` | `sigma > 0`, Gaussian radius in pixels. |
| `NoiseOp(op="noise", std)` | `std >= 0`, standard deviation on the `[0, 1]` scale. |
| `OpSpec` | Discriminated union of the four ops on the field `op`. |
| `SplitFractions(train, val, test)` | Each in `[0, 1]`, summing to 1 within `1e-6`. |
| `DataConfig` | `manifest: Path`, `canvas: int = 256`, `canvas_mode: "crop" \| "resize_crop" = "crop"`, `resize_side: int = 256` (used by `resize_crop` only, must be at least `canvas`), `splits: SplitFractions = 0.6/0.2/0.2`, `split_seed: int = 0`, `max_images: int \| None = None` (per split; see `load_split`). |
| `DetectorConfig` | `name: str` (registry key), `backbone: str \| None`, `checkpoint: Path \| None`, `pretrained: bool = True`, `backbone_checkpoint: Path \| None` (state dict for the `timm` backbone itself, e.g. an adversarially trained one), `input_size: int \| None` (overrides the backbone's). |
| `AugmentConfig` | `probability: float = 0.5`; ranges `scale = (0.5, 1.0)`, `jpeg_quality = (30, 100)`, `blur_sigma = (0.1, 3.0)`, `noise_std = (0.0, 0.03)`, each `(low, high)` with `low <= high`. |
| `DefenseConfig` | `kind: "none" \| "augment" \| "robust_backbone" \| "preprocess" = "none"`, `augment: AugmentConfig`, `preprocess: list[OpSpec] = []`. `kind == "preprocess"` requires a non-empty `preprocess` list. |
| `AttackConfig` | `kind: "none" \| "pgd" \| "di" = "none"`, `epsilon = 8/255`, `step_size = 2/255` (both through `parse_fraction`), `steps: int = 10`, `momentum: float = 0.0`, `random_start: bool = True`, `di_probability: float = 0.5`, `di_resize_ratio: float = 1.1` (`> 1`), `surrogates: list[DetectorConfig] = []`, `adaptive: bool = False`, `targets: "generated" \| "all" = "generated"` (`all` also pushes real images towards "generated", as Mavali et al. do). `adaptive` with surrogates is rejected: an adaptive attacker differentiates through the defended target itself. |
| `EvalConfig` | `target_fpr: float = 0.01`, `bootstrap: int = 1000`, `batch_size: int = 16`, `per_generator: bool = False` (also score each generator's images against all real images). |
| `TrainConfig` | `epochs: int = 5`, `lr: float = 1e-3`, `batch_size: int = 32`. |
| `ExperimentConfig` | `name`, `seeds: list[int]` (non-empty, unique), `data`, `detector`, `defense`, `attack`, `processing: dict[str, list[OpSpec]] = {"clean": []}`, `evaluation`, `training`, `results_log: Path = results/log.jsonl`, `device: str = "cpu"`, `processing_stage: "canvas" | "source" = "canvas"`. `source` applies each processing chain to the full-resolution image before the canvas is cut, the order Mavali et al.'s evaluation uses; it measures processing robustness only, so it requires `attack.kind == "none"`. |
| `load_config(path) -> ExperimentConfig` | Reads YAML. Relative paths inside stay relative to the working directory. |
| `config_hash(config) -> str` | First 12 hex characters of SHA-256 over canonical JSON (sorted keys). Equal configs hash equal; any field change changes it. |

### `bulwark.seeding`

| Item | Contract |
|---|---|
| `seed_everything(seed)` | Seeds `random`, NumPy and torch, and turns on deterministic cuDNN. |
| `derive_seed(seed, *keys) -> int` | Stable across processes and platforms (SHA-256, not `hash()`), in `[0, 2**31)`. Different keys give different seeds. |

### `bulwark.data.manifest`

| Item | Contract |
|---|---|
| `ManifestRow(path, label, source, generator)` | `path` is POSIX and relative to the manifest's directory; `label` is 0 or 1. |
| `IMAGE_SUFFIXES` | `.png .jpg .jpeg .webp .bmp`, matched case-insensitively. |
| `scan_images(directory, root, *, label, source, generator) -> list[ManifestRow]` | Recursive, sorted by path, paths relative to `root`. Raises `FileNotFoundError` for a missing directory. |
| `write_manifest(rows, path)` / `read_manifest(path)` | CSV with header `path,label,source,generator`. Reading rejects a wrong header or a label outside {0, 1} with `ValueError`. |
| `assign_splits(rows, fractions, seed) -> dict[str, list[ManifestRow]]` | Keys `train`, `val`, `test`. A row's split depends only on `(seed, path)`: independent of row order, and adding rows never moves existing ones. Lists sorted by path. |
| `manifest_hash(rows) -> str` | 12-hex SHA-256 over the sorted rows. |

### `bulwark.data.dataset`

| Item | Contract |
|---|---|
| `load_canvas(path, canvas, *, resize_side=None) -> Tensor[3, canvas, canvas]` | RGB. Without `resize_side`, images whose shorter side is at least `canvas` are centre-cropped **without resampling**; smaller ones are first upscaled (bicubic) so the shorter side equals `canvas`. With `resize_side`, the image is first resized to `resize_side × resize_side` (bilinear, antialiased, aspect ratio not kept) and then centre-cropped to `canvas`, which is UnivFD's own evaluation transform. |
| `ImageDataset(rows, root, canvas, *, resize_side=None, source_transform=None)` | `dataset[i] -> (image, label, i)`; `resize_side` is passed to `load_canvas`. `source_transform(image, i)` (PIL in, PIL out) runs on the full-resolution RGB image before the canvas is cut. |

### `bulwark.data.synthetic`

| Item | Contract |
|---|---|
| `make_synthetic_dataset(root, *, per_class, size, seed) -> Path` | Writes `real/` (noise-textured images) and `fake/` (smooth images with a periodic upsampling pattern) as PNG, plus `manifest.csv`; returns the manifest path. Deterministic in `seed`. A linear probe separates the classes, which is all a smoke run needs. |

### `bulwark.processing`

| Item | Contract |
|---|---|
| `Op` | Protocol: `(image: PIL.Image, rng: numpy.random.Generator) -> PIL.Image`. |
| `register_op(name)` / `build_op(spec) -> Op` | Registry keyed by `spec.op`; unknown names raise `KeyError`. |
| resize | New size `max(1, round(side * scale))`, bilinear. |
| jpeg | In-memory encode at `quality`, decode, RGB. |
| blur | `ImageFilter.GaussianBlur(sigma)`. |
| noise | Adds `N(0, std)` on the `[0, 1]` scale from `rng`, clips, rounds to 8 bits. |
| `Chain(ops)` / `Chain.from_specs(specs)` | `chain(image, rng)` applies the ops in order; an empty chain is the identity. |
| `to_pil(tensor)` / `to_tensor(image)` | `[3, H, W]` float ↔ 8-bit RGB, rounding to nearest. |
| `process_batch(images, chain, seeds) -> Tensor` | Each image is quantised to 8 bits, processed with `numpy.random.default_rng(seeds[i])` and converted back. `len(seeds)` must equal the batch size (`ValueError` otherwise). Even the empty chain quantises, so clean and processed images pass through the same 8-bit channel. |

### `bulwark.models`

| Item | Contract |
|---|---|
| `Backbone` | Protocol for an `nn.Module` with `feature_dim`, `input_size`, `mean`, `std` (RGB triples) and `forward(normalised) -> [B, feature_dim]`. |
| `Detector(backbone, head=None)` | `forward(x) -> [B]` logits: bilinear resize to `input_size` if needed (antialiased when shrinking), normalise with the backbone's mean and std, extract features, apply the head (`nn.Linear(feature_dim, 1)` by default). Differentiable end to end. |
| `Detector.freeze_backbone()` | Sets `requires_grad=False` on backbone parameters and puts the backbone in eval mode. |
| `TinyBackbone(feature_dim=16, input_size=32)` | Small CNN for tests and smoke runs; mean and std 0.5. The `tiny` detector initialises it from a fixed seed, independent of global random state, so it behaves like pretrained weights. |
| `ClipBackbone(visual, feature_dim, input_size=224)` / `ClipBackbone.from_open_clip(model_name, pretrained)` | CLIP image encoder with CLIP mean and std. The factory imports `open_clip` lazily and raises `ImportError` naming the `models` extra. |
| `TimmBackbone(model, feature_dim, input_size, mean, std)` / `TimmBackbone.from_timm(model_name, pretrained, checkpoint=None)` | Feature extractor (`num_classes=0`); mean, std and input size come from `pretrained_cfg`. An optional state dict is loaded into the backbone. |
| `register_detector(name)` / `build_detector(config) -> Detector` | Registry: `tiny`, `univfd` (CLIP ViT-L/14 with QuickGELU, as the OpenAI weights were trained, `open_clip` name `ViT-L-14-quickgelu`; linear head), `probe` (linear head over the `timm` backbone named in `config.backbone`), `commfor` (Community Forensics; a `timm` ViT, `vit_small_patch16_384` unless `config.backbone` says otherwise, whose full state dict comes from `checkpoint`, normalised with ImageNet statistics as its training code does, not with the 0.5 that timm reports for the same ViT). `probe` and `commfor` pass `backbone_checkpoint` to `from_timm`. `probe` without a backbone raises `ValueError`, and so does `probe` with `pretrained: false` and no `backbone_checkpoint`, which would silently be a probe over random features. Unknown names raise `KeyError` listing the known ones. `config.input_size` overrides the backbone's. If `config.checkpoint` is set it is loaded with `load_checkpoint`. |
| `load_checkpoint(detector, path)` | Accepts a head-only state dict (`weight`/`bias`, as UnivFD ships `fc_weights.pth`, or `head.weight`/`head.bias`, or `fc.*`), a full detector state dict (`backbone.*` and `head.*`), the Community Forensics release (`vit.*`, classifier at `vit.head.*`), or a training checkpoint as Mavali et al. ship UnivFD (a dict whose `model` entry is the state dict; inside, `model.visual.*` becomes `backbone.visual.*`, `fc.*` becomes `head.*`, and the text tower `model.*` is dropped; other entries such as `optimizer` are ignored). `.safetensors` files are read with safetensors. Raises `ValueError` when no layout matches. |
| `save_head(detector, path)` | Writes `{"head.weight", "head.bias"}`. |

### `bulwark.attacks`

| Item | Contract |
|---|---|
| `Attack` | Protocol: `(images, labels) -> adversarial images` of the same shape. |
| `evasion_loss(logits, labels) -> Tensor` | Mean binary cross-entropy of the logits against the true labels. The attacker maximises it. |
| `project_linf(x_adv, x, epsilon) -> Tensor` | Clips into the ε-ball around `x` and into `[0, 1]`. |
| `NoAttack` | Returns the images unchanged. |
| `PGD(models, *, epsilon, step_size, steps, momentum=0.0, random_start=True, input_transform=None, generator=None)` | Maximises the mean `evasion_loss` over `models` (an ensemble). Gradients are taken with respect to the input only; model parameters receive no gradient. With `momentum > 0` the update follows MI-FGSM (L1-normalised gradient accumulation). `input_transform` is applied before every forward pass (DI). The output always satisfies the ε-ball and `[0, 1]`. Models are put in eval mode. |
| `DiverseInput(probability, resize_ratio, generator=None)` | With probability `p`, resizes the batch to a random side in `[s, ⌊s·ratio⌋)` and zero-pads at a random offset to `⌊s·ratio⌋`; otherwise returns the input. Differentiable. One draw per batch. |
| `register_attack(kind)` / `build_attack(config, models, generator=None) -> Attack` | Registry keyed by `config.kind`: `none` → `NoAttack`; `pgd` → `PGD`; `di` → `PGD` with a `DiverseInput` transform. With `momentum = 0` the MI-FGSM update reduces exactly to PGD, so both share one code path. |

### `bulwark.defenses`

| Item | Contract |
|---|---|
| `straight_through(x, fn) -> Tensor` | Forward value `fn(x)`, gradient of the identity (BPDA). Shapes must match. |
| `PreprocessedDetector(detector, chain, seed)` | `forward(x)`: runs `process_batch` on a detached copy, resizes the result back to `x`'s size, and combines with `straight_through`. Per-image seeds come from `derive_seed(seed, call_index, i)`, so randomised chains behave like expectation over transformation across calls. |
| `RandomDegradation(config)` | `(image, rng) -> image` of the **same size**: each of resize (then back up), blur, noise and JPEG applies independently with `config.probability`, parameters drawn uniformly from their ranges, in that order. |
| `apply_defense(detector, config, seed) -> nn.Module` | `preprocess` → `PreprocessedDetector`; every other kind returns the detector unchanged (those defenses live in training or in the backbone). |

### `bulwark.metrics`

| Item | Contract |
|---|---|
| `auroc(scores, labels) -> float` | `ValueError` if only one class is present. |
| `tpr_at_fpr(scores, labels, target_fpr) -> float` | TPR at the largest ROC operating point whose FPR does not exceed the target; no interpolation, so the figure is never optimistic. |
| `bootstrap_ci(scores, labels, metric, *, n, seed, alpha=0.05) -> (low, high)` | Resamples real and generated images separately so every replicate has both classes. |
| `MetricSummary` | `auroc`, `auroc_low`, `auroc_high`, `tpr_at_fpr`, `target_fpr`, `accuracy` (fraction correct with the decision threshold at logit 0), `n_real`, `n_fake`; `as_dict()` flattens to floats. |
| `summarize(scores, labels, *, target_fpr, bootstrap, seed) -> MetricSummary` | `bootstrap = 0` skips the interval (low = high = point estimate). |
| `mean_std(values) -> (mean, std)` | Sample standard deviation; 0 for a single value. |
| `clean_cost(baseline, defended) -> float` | `baseline - defended`; positive means the defense costs clean accuracy. |

### `bulwark.results`

| Item | Contract |
|---|---|
| `RunRecord` | `run_id`, `timestamp`, `experiment`, `config_hash`, `git_sha`, `git_dirty`, `seed`, `dataset`, `generator: str = "all"`, `detector`, `defense`, `attack`, `processing`, `metrics: dict[str, float]`, `versions: dict[str, str]`. |
| `append_record(path, record)` / `read_records(path)` | JSON Lines, append-only, parent directories created. A missing log reads as empty. |
| `git_state(runner=...) -> (sha, dirty)` | `runner` executes a git argument list and returns stdout; any failure yields `("unknown", True)`. |
| `package_versions(names) -> dict[str, str]` | `"missing"` for packages that are not installed. |
| `summarize_runs(records) -> list[SummaryRow]` | Groups by experiment, config hash, dataset, generator, detector, defense, attack and processing. Within a group each seed counts once, the record with the latest timestamp winning, so a rerun replaces rather than pools. Each metric becomes `(mean, std)` over seeds; `n_seeds` counts distinct seeds. `SummaryRow` carries `config_hash`. |
| `clean_tree_only(records) -> list[RunRecord]` | Drops records with `git_dirty`; the published table uses only these. |
| `render_markdown(rows, metrics=("auroc", "tpr_at_fpr")) -> str` | A Markdown table with a config-hash column and `mean ± std` to three decimals. |

### `bulwark.train`

| Item | Contract |
|---|---|
| `score_batches(model, batches, device) -> (scores, labels)` | Logits and labels as NumPy arrays, under `torch.no_grad`. |
| `train_head(detector, train_batches, val_batches, *, epochs, lr, device) -> TrainResult` | Freezes the backbone and trains only the head with Adam and BCE. `train_batches` and `val_batches` are zero-argument callables returning fresh iterables, so each epoch re-draws augmentation. After training, the head holds the weights of the epoch with the best validation AUROC. `TrainResult` holds `best_epoch`, `best_val_auroc` and the per-epoch `history`. |
| `make_loader(rows, root, canvas, *, batch_size, shuffle, augment=None, seed=0)` | A `DataLoader` over `ImageDataset`; with `augment`, each image passes through `RandomDegradation` with a per-image, per-epoch derived seed. |

### `bulwark.evaluate`

| Item | Contract |
|---|---|
| `for_seed(detector_config, seed) -> DetectorConfig` | Replaces `{seed}` in the checkpoint path, so each seed loads the head trained under it. Applied to the target and every surrogate. |
| `load_split(data_config, split) -> (rows, root)` | Reads the manifest and splits it. With `max_images`, keeps a class-balanced subset: up to half of the cap from each label (the other label fills any shortfall), chosen within each label by `derive_seed(split_seed, "subsample", path)` order, so the subset spans generators instead of the first directories alphabetically. Rows sorted by path; `root` is the manifest's directory. |
| `run_experiment(config, *, build=build_detector) -> list[RunRecord]` | For each seed: seed everything, build the target detector and apply the defense, build the attacked models (surrogates if any; otherwise the target itself, wrapped in the defense when `adaptive` and bare when not), attack generated test images only, then for every processing chain process, score with the defended detector and summarise. One record per seed and chain (`generator = "all"`); with `evaluation.per_generator`, also one per seed, chain and generator, scoring that generator's images against all real images. `attack.targets` decides whether only generated images or all images are attacked. `data.canvas_mode: resize_crop` loads with `resize_side`. With `processing_stage: source`, each chain gets its own pass over the data: the chain runs on the full-resolution image (per-image seed `derive_seed(seed, chain, index)`), then the canvas is cut, then the detector scores it; images are not quantised again afterwards. `build` is injected so tests run on the tiny detector. |

### `bulwark.cli`

| Command | Does |
|---|---|
| `bulwark synth OUT [--per-class N] [--size S] [--seed K]` | Write the synthetic smoke dataset. |
| `bulwark manifest DIR --out FILE --label real\|fake --source NAME [--generator NAME] [--append]` | Scan a directory into a manifest. |
| `bulwark splits CONFIG` | Print split sizes per generator and the manifest hash. |
| `bulwark hash CONFIG` | Print the config hash. |
| `bulwark train CONFIG --seed K --out FILE` | Train the head on the train split, select on the val split (augmented when `defense.kind == augment`) and save it; `{seed}` in `FILE` is replaced. |
| `bulwark evaluate CONFIG` | Run the experiment, append records to the log and print the table. |
| `bulwark report [LOG] [--out FILE] [--clean-only]` | Render the seed-aggregated table; `--clean-only` drops dirty-tree rows. |

## 6. Configuration

One YAML file describes one experiment; see `configs/`. The processing chains are part of the
protocol and must be identical across every config that is compared:

```yaml
processing:
  clean: []
  light: [{op: resize, scale: 0.75}, {op: jpeg, quality: 50}]
  heavy:
    - {op: resize, scale: 0.5}
    - {op: blur, sigma: 1.0}
    - {op: noise, std: 0.01}
    - {op: jpeg, quality: 20}
```

JPEG is always last because the platform encodes after it resizes. Blur σ = 1.0 and noise σ = 0.01
are fixed here, before any defense is compared, and must not be tuned on test data.

## 7. Reproducibility

- **Splits** are a pure function of `(split_seed, path)`; the manifest hash is printed by
  `bulwark splits` and should be recorded in the lab notes.
- **Seeds**: each seed trains its own head (`{seed}` in checkpoint paths) and re-runs random
  starts, DI draws, processing noise and the bootstrap. Per-image processing seeds are
  `derive_seed(seed, chain, index)`; the attack generator is `derive_seed(seed, "attack")` and the
  bootstrap seed `derive_seed(seed, "bootstrap", chain)`.
- **Stamps**: every `RunRecord` carries the config hash, git SHA and dirty flag, and the versions
  of torch, numpy, pillow, scikit-learn, open-clip-torch and timm. A dirty tree is recorded, not
  refused, so pilots stay cheap; the report should only use clean-tree rows.
- **Tuning discipline**: thresholds, augmentation strength and checkpoints are chosen on the
  validation split; `evaluate` only ever reads the test split.

## 8. Design decisions

**Crop, don't resize, when loading.** Generator fingerprints live in high frequencies, and a
resampling step on load would act like a defense applied to every image, clean or not. The canvas
is a native-resolution centre crop, and each config sets `canvas` to the detector's input size
(224 for UnivFD and the surrogates, 384 for Community Forensics), so clean images reach the
backbone without resampling. The detector resizes only images the protocol has already resized,
and any config whose canvas differs from the input size accepts one resampling step on every
image.

**Normalisation inside the model.** Attacks, ε-balls and quantisation all live in pixel space. A
detector that expected normalised input would make every attack carry per-backbone constants.

**Attack before processing, and quantise in between.** The attacker cannot see the platform's
pipeline, and an adversarial image has to survive being saved as 8-bit PNG. Quantising every image,
clean or attacked, keeps the comparison fair.

**Straight-through gradients for preprocessing.** JPEG and median-style filters have no useful
gradient. BPDA (forward the real operation, backward the identity) is the standard adaptive attack,
and per-call seeds make randomised preprocessing behave like expectation over transformation.

**One detector shape.** Every detector is resize → normalise → backbone → linear head. UnivFD is a
linear probe on CLIP; the robust-backbone defense is the same probe on a different backbone;
surrogates are probes on whatever backbones the attacker has. Swapping a backbone is the defense,
so it should be a one-line config change.

**Registries over conditionals.** Ops, detectors and attacks are looked up by name. Adding one is a
new function with a decorator; the pipeline never grows a branch.

**Injected edges.** Git, model downloads and detector construction are passed in, which keeps the
default test run offline, fast and deterministic.

## 9. Extending bulwark

- **A processing op:** add a frozen pydantic model to `OpSpec` in `config.py` and a
  `@register_op("name")` factory in `processing.py`.
- **A detector:** write a backbone (or reuse `TimmBackbone`) and a `@register_detector("name")`
  builder in `models/registry.py`. If the released weights use other key names, convert them in
  the builder or teach `load_checkpoint` the layout, as was done for the Community Forensics
  release. Check the release's own preprocessing too: Community Forensics normalises with
  ImageNet statistics although timm's config for its ViT says otherwise. Each released detector
  gets a fidelity script in `scripts/` that compares its logits with the authors' code.
- **An attack:** implement the `Attack` protocol, add its kind to `AttackConfig` and register a
  builder with `@register_attack("kind")`.
- **A defense:** if it acts at inference, wrap the detector in `apply_defense`; if it acts in
  training, extend `train.py` and keep the evaluation path untouched.

## 10. Testing strategy

- Tests run offline on CPU in seconds, using `TinyBackbone` and the synthetic dataset.
- Each module is tested through its public contract above, not its internals: splits are stable
  under reordering, PGD never leaves the ε-ball and does raise the loss, the metric functions
  match hand-computed values, the protocol produces one stamped record per seed and chain.
- `open_clip` and `timm` are replaced by fakes in the tests that cover their adapters; real weights
  are exercised only by the configs, on purpose, outside the test suite.
- The gate is `uv run pytest` (95% line and branch coverage), `uv run mypy` (strict),
  `uv run ruff check .` and `uv run ruff format --check .`.
- Released weights are checked against their authors' code on the GPU by the scripts in
  `scripts/`, with results in `docs/checks/`: the UnivFD backbone matches OpenAI's CLIP exactly and
  the Community Forensics detector reproduces the release's logits exactly.
