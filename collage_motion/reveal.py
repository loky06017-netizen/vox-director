"""Length-based strokes and alpha reveals with deterministic spatial masks."""

import math
import random
from dataclasses import replace
from functools import lru_cache
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .core import register, smooth, unit
from .geometry import mask_image


def points_for(image, path):
    w, h = image.size
    return [(float(x) * w, float(y) * h) for x, y in path]


def draw_path(draw, points, p, *, fill, width):
    lengths = [math.dist(a, b) for a, b in pairwise(points)]
    remaining = p * sum(lengths)
    if remaining <= 0:
        return
    trace = [points[0]]
    for start, end, length in zip(points, points[1:], lengths):
        if remaining < length:
            f = remaining / length
            trace.append(tuple(a + (b - a) * f for a, b in zip(start, end)))
            break
        trace.append(end)
        remaining -= length
    draw.line(trace, fill=fill, width=width, joint="curve")
    radius = width / 2
    x, y = trace[-1]
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)


def outline(image):
    alpha = np.asarray(image.getchannel("A"))
    if alpha.max() == 0:
        return [(0, 0), (1, 1)]
    step = max(1, image.height // 70)
    rows = []
    for y in range(1, image.height - 1, step):
        indices = np.flatnonzero(alpha[y, :] >= 128)
        if len(indices):
            left, right = indices[0], indices[-1]
            rows.append(
                (
                    (max(1, left) / image.width, y / image.height),
                    (min(image.width - 2, right) / image.width, y / image.height),
                )
            )
    if not rows:
        return [(0, 0), (1, 1)]
    path = [row[0] for row in rows] + [row[1] for row in reversed(rows)]
    return path + [path[0]]


@register("stroke_reveal")
def stroke_reveal(pose, p, args, ctx):
    plate = Image.new("RGBA", pose.image.size)
    draw_path(
        ImageDraw.Draw(plate),
        points_for(pose.image, args.get("path") or outline(pose.image)),
        p,
        fill=args.get("color", "#142b43"),
        width=max(1, round(float(args.get("width", 8)))),
    )
    return replace(pose, image=plate)


def sketch(image):
    """Render registered graphite strokes and hatching from tonal structure."""
    mono = ImageOps.grayscale(image)
    tone = np.asarray(mono, dtype=np.float32)
    local = np.asarray(mono.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)
    yy, xx = np.ogrid[: image.height, : image.width]
    ridge = np.maximum(0, local - tone) * 3.4
    hatch = (np.sin((xx + yy * 0.73) * 1.08) > 0.62) * (255 - local) * 0.37
    graphite = np.clip(245 - ridge - hatch - (255 - local) * 0.22, 12, 255)
    paper = ImageOps.colorize(
        Image.fromarray(graphite.astype(np.uint8)), "#22333c", "#f7e9cb"
    ).convert("RGBA")
    paper.putalpha(image.getchannel("A"))
    return paper


@register("hand_draw_reveal")
def hand_draw_reveal(pose, p, args, ctx):
    image = pose.image
    art = Image.new("RGBA", image.size)
    rng = random.Random(ctx.seed + int(args.get("seed", 37)))
    width = max(1, round(float(args.get("width", 4))))
    defaults = [outline(image)]
    for i, path in enumerate(args.get("paths", defaults)):
        points = points_for(image, path)
        for wobble in (1.7, 0.55):
            traced = [
                (x + rng.uniform(-wobble, wobble), y + rng.uniform(-wobble, wobble))
                for x, y in points
            ]
            draw_path(
                ImageDraw.Draw(art),
                traced,
                unit((p - i * 0.094) / max(0.15, 1 - i * 0.094)),
                fill=args.get("color", "#233145"),
                width=max(1, round(width * wobble)),
            )
    return replace(pose, image=art)


@lru_cache(maxsize=36)
def ink_field(width, height, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    x /= width
    y /= height
    granulation = (
        np.asarray(
            Image.fromarray(rng.integers(0, 256, (27, 24), dtype=np.uint8)).resize(
                (width, height), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
        / 255
    )
    wave = 0.037 * np.sin(89 * x + 7 * np.sin(y * 33)) + 0.029 * np.cos(
        y * 111 + x * 37
    )
    field = np.full_like(x, 3)
    for i, (cx, cy) in enumerate(
        ((0.16, 0.40), (0.58, 0.26), (0.72, 0.74), (0.36, 0.81))
    ):
        distance = np.hypot((x - cx) * 1.08, (y - cy) * 0.88)
        field = np.minimum(field, distance + i * 0.129)
    field += 0.17 * granulation + wave
    normalized = (field - field.min()) / max(0.001, field.max() - field.min())
    return normalized


def field_mask(image, p, seed, softness=0.05):
    if p <= 0 or p >= 1:
        return Image.new("L", image.size, 0 if p <= 0 else 255)
    w, h = (min(440, n) for n in image.size)
    field = ink_field(w, h, seed)
    mask = np.clip((p * (1 + softness) - field) / max(0.001, softness), 0, 1)
    return Image.fromarray(np.uint8(mask * 255)).resize(
        image.size, Image.Resampling.BILINEAR
    )


@register("sketch_to_photo")
def sketch_to_photo(pose, p, args, ctx):
    if p >= 1:
        return pose
    image = pose.image
    drawing = ctx.assets.get(args.get("drawing"))
    if args.get("drawing") and drawing is None:
        raise ValueError(f"Unknown registered drawing {args['drawing']!r}")
    if drawing is None:
        drawing = sketch(image)
    elif drawing.size != image.size:
        raise ValueError("Sketch and photo must be registered to the same pixel canvas")
    if p <= 0:
        return replace(pose, image=drawing)
    if args.get("shape"):
        matte = wipe(image, p, args)
    else:
        matte = field_mask(image, p, ctx.seed + int(args.get("seed", 0)), 0.11)
    return replace(pose, image=Image.composite(image, drawing, matte))


@register("halftone_reveal")
def halftone_reveal(pose, p, args, ctx):
    if p >= 1:
        return pose
    art = pose.image
    spacing = max(5, min(160, round(float(args.get("spacing", 22)))))
    mask = Image.new("L", art.size)
    draw = ImageDraw.Draw(mask)
    direction = args.get("direction", "right")
    for j, y in enumerate(range(0, art.height + spacing, spacing)):
        for x in range(-spacing // 2, art.width + spacing, spacing):
            xx = x + j % 2 * spacing // 2
            along = xx / art.width if direction in ("left", "right") else y / art.height
            phase = along if direction in ("right", "down") else 1 - along
            growth = smooth((p - 0.57 * phase) / 0.43)
            r = 0.73 * spacing * growth
            if r > 0.4:
                draw.ellipse((xx - r, y - r, xx + r, y + r), fill=255)
    return replace(
        pose, image=mask_image(art, mask.filter(ImageFilter.GaussianBlur(0.55)))
    )


@register("ink_reveal")
def ink_reveal(pose, p, args, ctx):
    matte = field_mask(
        pose.image,
        p,
        ctx.seed + int(args.get("seed", 3)),
        float(args.get("softness", 0.04)),
    )
    return replace(pose, image=mask_image(pose.image, matte))


@register("brush_reveal")
def brush_reveal(pose, p, args, ctx):
    if p >= 1:
        return pose
    art = pose.image
    mask = Image.new("L", art.size)
    draw = ImageDraw.Draw(mask)
    count = min(18, max(2, int(args.get("strokes", 6))))
    rng = random.Random(ctx.seed + int(args.get("seed", 53)))
    for i in range(count):
        y = (i + 0.45) / count
        direction = (
            1 if (i % 2 == 0) == (args.get("direction", "right") == "right") else -1
        )
        delay = i / count * 0.63
        length = smooth((p - delay) / 0.38)
        if not length:
            continue
        for _ in range(19):
            y0 = y + rng.uniform(-0.69, 0.69) / count
            y1 = y0 + rng.uniform(-0.25, 0.25) / count
            x0 = -0.06 if direction > 0 else 1.06
            draw_path(
                draw,
                points_for(
                    art, [(x0, y0), (x0 + direction * rng.uniform(0.96, 1.17), y1)]
                ),
                length,
                fill=rng.randint(135, 255),
                width=max(1, round(art.height / count * rng.uniform(0.08, 0.20))),
            )
    if p > 0.82:
        mask = Image.blend(
            mask, Image.new("L", art.size, 255), smooth((p - 0.82) / 0.18)
        )
    return replace(pose, image=mask_image(art, mask))


@register("erase_reveal")
def erase_reveal(pose, p, args, ctx):
    mask = field_mask(pose.image, p, ctx.seed + int(args.get("seed", 8)), 0.018)
    return replace(pose, image=mask_image(pose.image, ImageOps.invert(mask)))


def wipe(image, p, args):
    w, h = image.size
    if p <= 0 or p >= 1:
        return Image.new("L", image.size, 0 if p <= 0 else 255)
    mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask)
    if args.get("shape", "ripped") == "iris":
        x, y = args.get("center", (0.5, 0.5))
        x, y = x * w, y * h
        r = math.hypot(max(x, w - x), max(y, h - y)) * p
        draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    else:
        edge = []
        for index in range(55):
            y = index * h / 54
            perturb = (
                w
                * float(args.get("intensity", 0.085))
                * math.sin(index * 0.83)
                * math.sin(math.pi * p)
            )
            edge.append((w * p + perturb + y * math.sin(math.pi * p) * 0.11, y))
        draw.polygon([(0, 0), *edge, (0, h)], fill=255)
    if args.get("direction", "right") == "left":
        mask = ImageOps.mirror(mask)
    feather = max(0, float(args.get("feather", 1.5)))
    return mask.filter(ImageFilter.GaussianBlur(feather)) if feather else mask


@register("mask_reveal")
def mask_reveal(pose, p, args, ctx):
    return replace(pose, image=mask_image(pose.image, wipe(pose.image, p, args)))
