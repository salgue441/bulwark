"""Detectors: one shape (resize, normalise, backbone, linear head) over pluggable backbones."""

from bulwark.models.backbones import ClipBackbone, TimmBackbone, TinyBackbone
from bulwark.models.base import Backbone, Detector
from bulwark.models.registry import build_detector, load_checkpoint, register_detector, save_head

__all__ = [
    "Backbone",
    "ClipBackbone",
    "Detector",
    "TimmBackbone",
    "TinyBackbone",
    "build_detector",
    "load_checkpoint",
    "register_detector",
    "save_head",
]
