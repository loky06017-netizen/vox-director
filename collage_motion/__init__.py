"""Deterministic, offline motion graphics for layered paper collages."""

from . import camera, cutout, marks, morph, paper, reveal, trajectory, type_motion
from .catalog import V2_EFFECTS
from .core import EFFECTS, Camera, Context, Pose, Timeline, load_scene, register
from .video import render_mp4

__all__ = [
    "EFFECTS",
    "V2_EFFECTS",
    "Camera",
    "Context",
    "Pose",
    "Timeline",
    "camera",
    "cutout",
    "load_scene",
    "marks",
    "morph",
    "paper",
    "register",
    "render_mp4",
    "reveal",
    "trajectory",
    "type_motion",
]
