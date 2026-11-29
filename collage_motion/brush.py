"""Directional textured footprint accumulation for authored brushes."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
from PIL import Image, ImageChops

from .core import smooth, unit
from .geometry import mask_image
from .vectors import bezier_points, pixels, resample


def default_strokes(size, args):
    count = max(1, min(16, int(args.get("strokes", 5))))
    h = size[1]
    direction = args.get("direction", "right")
    strokes = []
    for i in range(count):
        y = (i + 0.60) / count
        spread = (i / count - 0.5) * 0.32
        path = [
            (-0.1, y + spread),
            (0.32, y - 0.07),
            (0.62, y + 0.03),
            (1.12, y - spread),
        ]
        if direction in {"left", "up"}:
            path.reverse()
        if direction in {"up", "down"}:
            path = [(y, x) for x, y in path]
        strokes.append(
            {
                "path": path,
                "width": h / count * 1.64,
                "start": i * 0.54 / count,
                "duration": 0.42,
                "pressure": [0.64, 1.1, 0.83, 0.44],
                "flow": 0.79,
                "dry": 0.3 + 0.13 * (i % 2),
            }
        )
    return strokes


def brush_tip(diameter, aspect, dry, seed):
    n = max(5, round(diameter))
    stretch = max(3, round(n * aspect))
    xx, yy = np.meshgrid(np.linspace(-1, 1, stretch), np.linspace(-1, 1, n))
    rng = np.random.default_rng(seed)
    ridge = rng.uniform(0.82, 1.02, (n, 1))
    field = (xx * xx + yy * yy / (ridge * ridge)) ** 0.5
    roughness = np.clip((1.07 - field) * 4.3, 0, 1)
    bristles = 0.62 + 0.38 * rng.random((n, 1))
    pores = rng.uniform(0, 1, (n, stretch))
    rim = np.clip((field - 0.52) * 1.9, 0, 1)
    density = roughness * bristles * (1 - dry * (rim * 0.68 + 0.31) * pores)
    return Image.fromarray(np.uint8(255 * density))


def footprints(size, args, seed):
    strokes = args.get("strokes")
    if not isinstance(strokes, list):
        strokes = default_strokes(size, args)
    plans = []
    for i, stroke in enumerate(strokes):
        width = max(3, float(stroke.get("width", size[1] / 6)))
        if "beziers" in stroke:
            sampled = bezier_points(
                tuple(tuple(pixels(c, size)) for c in stroke["beziers"]), 36
            )
        else:
            sampled = pixels(stroke["path"], size)
        sampled = resample(sampled, max(2.5, width * 0.12))
        if len(sampled) < 2:
            raise ValueError("A brush path needs an actual stroke")
        tangents = np.gradient(sampled, axis=0)
        pressure = stroke.get("pressure", [0.64, 1, 0.78, 0.36])
        aspects = max(0.2, min(1.5, float(stroke.get("aspect", 0.65))))
        flow = unit(float(stroke.get("flow", 0.83)))
        dry = unit(float(stroke.get("dry", 0.48)))
        stamps = []
        for index, ((x, y), (dx, dy)) in enumerate(zip(sampled, tangents, strict=True)):
            progress = index / (len(sampled) - 1)
            q = max(
                0.07,
                float(np.interp(progress, np.linspace(0, 1, len(pressure)), pressure)),
            )
            diameter = min(max(size) * 1.9, width * q)
            alpha = brush_tip(diameter, aspects, dry, seed + 301 * i)
            alpha = alpha.rotate(
                -math.degrees(math.atan2(dy, dx)), Image.Resampling.BICUBIC, expand=True
            )
            opacity = flow * (0.47 + 0.5 * min(1, q))
            alpha = alpha.point(lambda n, strength=opacity: round(n * strength))
            stamps.append(
                (alpha, round(x - alpha.width / 2), round(y - alpha.height / 2))
            )
        plans.append(
            (
                float(stroke.get("layer", i)),
                float(stroke.get("start", i * 0.15)),
                max(0.005, float(stroke.get("duration", 0.52))),
                stamps,
            )
        )
    return sorted(plans, key=lambda plan: plan[0])


def deposit(mask, tip, x, y):
    rectangle = (
        max(0, x),
        max(0, y),
        min(mask.width, x + tip.width),
        min(mask.height, y + tip.height),
    )
    left, top, right, bottom = rectangle
    if right <= left or bottom <= top:
        return
    sample = tip.crop((left - x, top - y, right - x, bottom - y))
    mask.paste(ImageChops.screen(mask.crop(rectangle), sample), (left, top))


def brush_matte(size, p, args, ctx):
    seed = ctx.seed + int(args.get("seed", 53))
    key = ("brush-footprints", size, seed, json.dumps(args, sort_keys=True))
    plans = ctx.remember(key, lambda: footprints(size, args, seed))
    mask = Image.new("L", size)
    for _, start, duration, stamps in plans:
        local = smooth((p - start) / duration)
        scaled = len(stamps) * local
        count = int(scaled)
        for tip, x, y in stamps[:count]:
            deposit(mask, tip, x, y)
        if count < len(stamps) and scaled > count:
            tip, x, y = stamps[count]
            deposit(
                mask,
                tip.point(lambda n, amount=scaled - count: round(n * amount)),
                x,
                y,
            )
    if args.get("finish", "strict") == "full" and p > 0.89:
        return Image.blend(mask, Image.new("L", size, 255), smooth((p - 0.89) / 0.11))
    return mask


def brush_reveal(pose, p, args, ctx):
    return replace(
        pose, image=mask_image(pose.image, brush_matte(pose.image.size, p, args, ctx))
    )
