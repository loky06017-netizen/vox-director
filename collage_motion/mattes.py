"""Stable four-direction masks for refined scenes."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@lru_cache(maxsize=48)
def edge_profile(length, seed):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, length)
    anchors = np.linspace(0, 1, 21)
    folds = np.interp(y, anchors, rng.uniform(-1, 1, len(anchors)))
    fibers = np.interp(y, np.linspace(0, 1, 181), rng.uniform(-1, 1, 181))
    return 0.64 * folds + 0.23 * fibers + 0.13 * np.sin(17 * y)


def directional_wipe(size, progress, args, seed):
    from .core import unit

    p = unit(progress)
    if p in (0, 1):
        return Image.new("L", size, int(p * 255))
    w, h = size
    shape = args.get("shape", "ripped")
    direction = args.get("direction", "right")
    if shape == "iris":
        x, y = args.get("center", (0.5, 0.5))
        x, y = x * w, y * h
        radius = math.hypot(max(x, w - x), max(y, h - y)) * p
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).ellipse(
            (x - radius, y - radius, x + radius, y + radius), fill=255
        )
    else:
        vertical = direction in ("up", "down")
        reach, span = (h, w) if vertical else (w, h)
        count = max(2, min(512, span))
        t = np.linspace(0, span, count)
        if shape in {"ripped", "torn"}:
            perturbation = edge_profile(count, seed + int(args.get("seed", 0)))
        elif shape == "diagonal":
            perturbation = np.linspace(-1, 1, count)
        else:
            perturbation = np.zeros(count)
        intensity = min(0.28, max(0, float(args.get("intensity", 0.095))))
        front = np.clip(
            (p + perturbation * intensity * math.sin(math.pi * p)) * reach, 0, reach
        )
        mask = Image.new("L", (reach, span))
        edge = list(zip(front, t, strict=True))
        ImageDraw.Draw(mask).polygon([(0, 0), *edge, (0, span)], fill=255)
        if direction in ("up", "left"):
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if vertical:
            mask = mask.transpose(Image.Transpose.TRANSPOSE)
    feather = max(0, float(args.get("feather", 1.5)))
    return mask.filter(ImageFilter.GaussianBlur(feather)) if feather else mask
