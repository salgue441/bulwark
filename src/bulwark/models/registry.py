"""Detector registry, checkpoint loading and head saving.

Detectors are looked up by :attr:`DetectorConfig.name`. Adding one is a new builder decorated
with :func:`register_detector`; :func:`build_detector` never grows a branch.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors

from bulwark.config import DetectorConfig
from bulwark.models.backbones import ClipBackbone, TimmBackbone, TinyBackbone
from bulwark.models.base import RGB, Detector

type DetectorBuilder = Callable[[DetectorConfig], Detector]
"""Builds a detector from its config, before input-size overrides and checkpoints."""

UNIVFD_MODEL = "ViT-L-14-quickgelu"
"""``open_clip`` architecture of UnivFD; QuickGELU, as the OpenAI weights were trained."""

UNIVFD_WEIGHTS = "openai"
"""``open_clip`` weights tag of UnivFD."""

IMAGENET_MEAN: RGB = (0.485, 0.456, 0.406)
"""ImageNet normalisation mean, used by the Community Forensics training code."""

IMAGENET_STD: RGB = (0.229, 0.224, 0.225)
"""ImageNet normalisation standard deviation, used by the Community Forensics training code."""

COMMFOR_BACKBONE = "vit_small_patch16_384"
"""``timm`` model of Community Forensics, used when the config names no backbone."""

_HEAD_PREFIXES = ("", "head.", "fc.")
_HEAD_KEYS = {"weight", "bias"}
_DETECTOR_PREFIXES = {"backbone", "head"}

_BUILDERS: dict[str, DetectorBuilder] = {}


def register_detector(name: str) -> Callable[[DetectorBuilder], DetectorBuilder]:
    """Register a detector builder under ``name``.

    Args:
        name: Registry key, matched against ``DetectorConfig.name``.

    Returns:
        A decorator that registers the builder and returns it unchanged. Registering a name
        again replaces the earlier builder.
    """

    def decorator(builder: DetectorBuilder) -> DetectorBuilder:
        _BUILDERS[name] = builder
        return builder

    return decorator


def build_detector(config: DetectorConfig) -> Detector:
    """Build the detector a config describes.

    ``config.input_size`` overrides the backbone's input size, and ``config.checkpoint`` is
    loaded with :func:`load_checkpoint` after building.

    Args:
        config: The detector config.

    Returns:
        The detector.

    Raises:
        KeyError: If ``config.name`` is not registered; the message lists the known names.
        ValueError: If the config is incomplete for that detector or the checkpoint is not
            recognised.
        ImportError: If the detector needs the ``models`` extra and it is not installed.
    """
    try:
        builder = _BUILDERS[config.name]
    except KeyError:
        known = ", ".join(sorted(_BUILDERS))
        raise KeyError(f"unknown detector {config.name!r}; known detectors: {known}") from None
    detector = builder(config)
    if config.input_size is not None:
        detector.backbone.input_size = config.input_size
    if config.checkpoint is not None:
        load_checkpoint(detector, config.checkpoint)
    return detector


def load_checkpoint(detector: Detector, path: Path) -> None:
    """Load weights into a detector.

    Accepts a head-only state dict (``weight``/``bias``, ``head.weight``/``head.bias`` or
    ``fc.weight``/``fc.bias``), a full detector state dict (``backbone.*`` and ``head.*``), the
    Community Forensics release layout (``vit.*`` with the classifier at ``vit.head.*``), or a
    training checkpoint as Mavali et al. ship UnivFD: a dict whose ``model`` entry is the state
    dict, with the image tower at ``model.visual.*`` (loaded as ``backbone.visual.*``), the
    classifier at ``fc.*`` (loaded as ``head.*``) and CLIP's text tower under the remaining
    ``model.*`` keys (dropped); other entries such as ``optimizer`` are ignored. Files ending in
    ``.safetensors`` are read with safetensors, anything else with ``torch.load`` restricted to
    tensors and plain containers (``weights_only=True``), so a checkpoint cannot run code.

    Args:
        detector: The detector to load into, in place.
        path: A state dict saved with ``torch.save`` or safetensors.

    Raises:
        ValueError: If the keys match no layout.
        RuntimeError: If the keys match but the tensor shapes do not.
    """
    state = _from_commfor_release(_read_state_dict(path))
    for prefix in _HEAD_PREFIXES:
        head_state = {
            key.removeprefix(prefix): value
            for key, value in state.items()
            if key.startswith(prefix)
        }
        if len(head_state) == len(state) and set(head_state) == _HEAD_KEYS:
            detector.head.load_state_dict(head_state)
            return
    if {key.partition(".")[0] for key in state} == _DETECTOR_PREFIXES:
        detector.load_state_dict(state)
        return
    raise ValueError(
        f"checkpoint {path} is neither a head-only nor a full detector state dict; "
        f"keys: {sorted(state)[:8]}"
    )


_COMMFOR_PREFIX = "vit."
_COMMFOR_HEAD_PREFIX = "vit.head."


def _read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_safetensors(str(path))
    state: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    wrapped: object = state.get(_TRAINING_MODEL_ENTRY)
    if isinstance(wrapped, Mapping):
        return _from_training_checkpoint(wrapped)
    return state


_TRAINING_MODEL_ENTRY = "model"
_TRAINING_KEY_MAP = (("model.visual.", "backbone.visual."), ("fc.", "head."))
_TRAINING_DROPPED_PREFIX = "model."


def _from_training_checkpoint(model: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # Mavali et al. save the whole CLIP model beside the linear head; the detector keeps only
    # the image tower, so the text tower and logit scale are dropped.
    state: dict[str, torch.Tensor] = {}
    for key, value in model.items():
        renamed = _training_key(key)
        if renamed is not None:
            state[renamed] = value
    return state


def _training_key(key: str) -> str | None:
    for source, target in _TRAINING_KEY_MAP:
        if key.startswith(source):
            return target + key.removeprefix(source)
    return None if key.startswith(_TRAINING_DROPPED_PREFIX) else key


def _from_commfor_release(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # The release wraps a timm ViT as ``vit`` and keeps its classifier inside it; bulwark's
    # detector holds the same ViT at ``backbone.model`` and the classifier at ``head``.
    if not state or not all(key.startswith(_COMMFOR_PREFIX) for key in state):
        return state
    return {_commfor_key(key): value for key, value in state.items()}


def _commfor_key(key: str) -> str:
    if key.startswith(_COMMFOR_HEAD_PREFIX):
        return "head." + key.removeprefix(_COMMFOR_HEAD_PREFIX)
    return "backbone.model." + key.removeprefix(_COMMFOR_PREFIX)


def save_head(detector: Detector, path: Path) -> None:
    """Save the head's parameters as ``head.weight`` and ``head.bias``.

    Parent directories are created.

    Args:
        detector: The detector whose head is saved.
        path: Destination file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {f"head.{key}": value for key, value in detector.head.state_dict().items()}
    torch.save(state, path)


TINY_BACKBONE_SEED = 0
"""Fixed initialisation seed of the ``tiny`` backbone."""


@register_detector("tiny")
def _build_tiny(config: DetectorConfig) -> Detector:
    # The tiny backbone stands in for pretrained weights, so it must not depend on the global
    # seed: a head trained under one seed has to stay valid under every other.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(TINY_BACKBONE_SEED)
        return Detector(TinyBackbone())


@register_detector("univfd")
def _build_univfd(config: DetectorConfig) -> Detector:
    weights = UNIVFD_WEIGHTS if config.pretrained else None
    return Detector(ClipBackbone.from_open_clip(UNIVFD_MODEL, weights))


@register_detector("probe")
def _build_probe(config: DetectorConfig) -> Detector:
    if config.backbone is None:
        raise ValueError("the probe detector needs a timm model name in detector.backbone")
    if not config.pretrained and config.backbone_checkpoint is None:
        raise ValueError(
            "the probe detector with pretrained: false needs detector.backbone_checkpoint; "
            "otherwise it would be a linear probe over random features"
        )
    return Detector(_timm_backbone(config.backbone, config))


@register_detector("commfor")
def _build_commfor(config: DetectorConfig) -> Detector:
    backbone = _timm_backbone(config.backbone or COMMFOR_BACKBONE, config)
    # The release was trained with ImageNet statistics, not the 0.5 that timm's config for the
    # same ViT reports; the weights' training code decides.
    backbone.mean, backbone.std = IMAGENET_MEAN, IMAGENET_STD
    return Detector(backbone)


def _timm_backbone(model_name: str, config: DetectorConfig) -> TimmBackbone:
    return TimmBackbone.from_timm(
        model_name, pretrained=config.pretrained, checkpoint=config.backbone_checkpoint
    )
