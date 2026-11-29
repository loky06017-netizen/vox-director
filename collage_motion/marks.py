"""Pressure-sensitive marks, staged sketching, textured brushes and ink fields."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from functools import lru_cache
from itertools import pairwise

import numpy as np
from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageFilter

from .core import register, smooth, unit
from .geometry import mask_image
from .vectors import path_points, pixels, polygon_closed, resample

STYLES = {
    "pencil": (0.60, 1.10, 2.0),
    "ink": (0.95, 0.42, 0.70),
    "marker": (0.76, 0.70, 3.5),
}


@lru_cache(maxsize=48)
def plan_strokes(paths, size, seed, speed, jitter):
    rng = random.Random(seed)
    schedules = []
    total = 0.0
    for path in paths:
        sampled = resample(pixels(path, size), 3.8)
        if len(sampled) < 2:
            continue
        direction = np.gradient(sampled, axis=0)
        lengths = np.linalg.norm(direction, axis=1, keepdims=True)
        direction = direction / np.maximum(lengths, 1e-5)
        normal = np.column_stack((-direction[:, 1], direction[:, 0]))
        turns = np.linalg.norm(np.gradient(direction, axis=0), axis=1)
        count = len(sampled)
        frequency = np.arange(count)
        wobble = (
            np.sin(frequency * 0.43 + rng.random() * math.tau)
            + 0.39 * np.sin(frequency * 0.91 + rng.random() * math.tau)
        ) * jitter
        irregular = sampled + wobble[:, None] * normal
        tempo = np.maximum(
            0.35,
            1
            + speed * np.sin(frequency * 0.11 + rng.random() * math.tau)
            - 0.56 * turns,
        )
        dt = np.r_[
            0, np.cumsum(np.linalg.norm(np.diff(sampled, axis=0), axis=1) / tempo[1:])
        ]
        force = 0.42 + 0.58 * np.sin(np.linspace(0, math.pi, count)) ** 0.46
        force *= 0.91 + 0.10 * np.sin(frequency * 0.33 + rng.random() * math.tau)
        schedules.append((irregular, dt + total, force))
        total += dt[-1] + 7
    return schedules, total


@lru_cache(maxsize=12)
def paper_tooth(size, seed):
    # The same static surface is sampled in every frame. No frame-wise flicker.
    rng = np.random.default_rng(seed)
    w, h = size
    return rng.integers(13, 255, (h, w), dtype=np.uint8)


def line_mask(
    size,
    paths,
    p,
    width,
    seed,
    medium,
    variation,
    irregularity,
    pressure=None,
    *,
    cap="round",
):
    mask = Image.new("L", size)
    if not paths or p <= 0:
        return mask
    alpha, jitter, tooth = STYLES[medium]
    schedules, total = plan_strokes(paths, size, seed, variation, jitter * irregularity)
    draw = ImageDraw.Draw(mask)
    upto = p * total
    if pressure:
        if isinstance(pressure[0], (list, tuple)):
            pressure_points, pressure_values = zip(*pressure)
            if any(b <= a for a, b in pairwise(pressure_points)):
                raise ValueError("Stroke pressure keyframes must increase")
        else:
            pressure_points, pressure_values = (
                np.linspace(0, 1, len(pressure)),
                pressure,
            )
    for coordinates, clock, force in schedules:
        if upto < clock[0]:
            break
        count = min(len(coordinates), int(np.searchsorted(clock, upto, side="right")))
        for i in range(1, min(count + 1, len(coordinates))):
            a, b = coordinates[i - 1 : i + 1]
            if i == count:
                f = (upto - clock[i - 1]) / max(0.001, clock[i] - clock[i - 1])
                if f <= 0.01:
                    break
                b = a + (b - a) * min(1, f)
            weight = force[i - 1]
            if pressure:
                weight *= float(
                    np.interp(
                        i / (len(coordinates) - 1), pressure_points, pressure_values
                    )
                )
            if cap == "taper":
                along = i / max(1, len(coordinates) - 1)
                weight *= 0.36 + 0.64 * min(1, along * 8, (1 - along) * 8)
            pixels_w = max(1, round(width * weight))
            density = round(255 * alpha * min(1, 0.72 + 0.27 * force[i - 1]))
            draw.line((tuple(a), tuple(b)), fill=density, width=pixels_w)
            r = pixels_w * 0.49
            x, y = b
            if cap != "butt" or i < count - 1:
                draw.ellipse((x - r, y - r, x + r, y + r), fill=density)
    if tooth > 1:
        layer = np.asarray(mask, dtype=np.float32)
        grit = paper_tooth(size, seed).astype(np.float32) / 255
        color = np.clip(
            layer * (1 - (1 - grit) * (0.26 if medium == "pencil" else 0.12)), 0, 255
        )
        mask = Image.fromarray(color.astype(np.uint8))
    return mask


def ink_layer(size, color, mask):
    ink = Image.new("RGBA", size, ImageColor.getcolor(color, "RGBA"))
    ink.putalpha(ImageChops.multiply(ink.getchannel("A"), mask))
    return ink


def path_matte(size, paths):
    result = Image.new("L", size)
    for path in paths:
        if len(path) >= 3:
            loop = Image.new("L", size)
            ImageDraw.Draw(loop).polygon(pixels(path, size), fill=255)
            result = ImageChops.difference(result, loop)
    return result


def stroke_art(pose, p, args, ctx, fallback):
    size = pose.image.size
    paths = path_points(ctx, args) or fallback
    details = path_points(
        ctx, args, plural="details", single="detail", vector="detail_svg"
    )
    medium = args.get("medium", "ink")
    if medium not in STYLES:
        raise ValueError("Stroke medium must be pencil, ink, or marker")
    width = max(1, float(args.get("width", 8)))
    speed = min(0.55, max(0.0, float(args.get("speed_variation", 0.24))))
    jitter = float(args.get("irregularity", 1))
    seed = ctx.seed + int(args.get("seed", 31))
    fill_start = unit(float(args.get("fill_start", 0.74)))
    fill = args.get("fill_asset")
    line_progress = unit(p / max(0.14, fill_start)) if fill else p
    paths = tuple(tuple(tuple(v) for v in path) for path in paths)
    if details:
        outlines = line_mask(
            size,
            paths,
            unit(line_progress / 0.74),
            width,
            seed,
            medium,
            speed,
            jitter,
            args.get("pressure"),
        )
        detail = line_mask(
            size,
            details,
            unit((line_progress - 0.39) / 0.61),
            width * 0.68,
            seed + 41,
            medium,
            speed,
            jitter,
        )
        outlines = ImageChops.lighter(outlines, detail)
    else:
        outlines = line_mask(
            size,
            paths,
            line_progress,
            width,
            seed,
            medium,
            speed,
            jitter,
            args.get("pressure"),
        )
    result = Image.new("RGBA", size)
    if fill and p > fill_start:
        loops = tuple(path for path in paths if polygon_closed(path))
        if not loops:
            raise ValueError("A photograph fill needs a closed contour")
        texture = ctx.assets[fill].resize(size, Image.Resampling.LANCZOS)
        matte = path_matte(size, loops)
        strength = smooth((p - fill_start) / max(0.001, 1 - fill_start))
        result.alpha_composite(
            mask_image(texture, matte.point(lambda n: round(n * strength)))
        )
    result.alpha_composite(ink_layer(size, args.get("color", "#202c35"), outlines))
    return replace(pose, image=result)


def hatch_paths(image, size, seed, spacing):
    rng = random.Random(seed)
    w, h = size
    spacing = max(7, spacing)
    art = image.convert("L")
    lines = []
    for y in range(spacing, h - spacing, spacing):
        for x in range(spacing, w - spacing, spacing):
            tone = art.getpixel((x, y))
            if tone < 180 and image.getpixel((x, y))[3] > 25:
                run = spacing * rng.uniform(0.42, 1.15) * (1.3 - tone / 255)
                lines.append(((x / w, y / h), ((x + run) / w, (y - run * 0.69) / h)))
    # Scanline ordering gives the artist a consistent way to build tone.
    return tuple(lines)


@register("hand_draw_animation")
def hand_draw_animation(pose, p, args, ctx):
    from .reveal import outline

    if ctx.refined:
        from .drawing import draw_groups

        return draw_groups(pose, p, args, ctx)

    art = pose.image
    size = art.size
    seed = ctx.seed + int(args.get("seed", 63))
    paths = path_points(ctx, args)
    if not paths:
        paths = (tuple(outline(art)),)
    construction = path_points(
        ctx, args, plural="construction", single="guide", vector="guide_svg"
    )
    details = path_points(
        ctx, args, plural="details", single="detail", vector="detail_svg"
    )
    sketched = Image.new("RGBA", size)
    width = float(args.get("width", 5))
    for lines, progress, color, w, b in (
        (construction or paths, unit(p / 0.36), "#8a7c69", width * 0.55, 0),
        (paths, unit((p - 0.14) / 0.46), args.get("color", "#242c33"), width, 19),
        (
            details,
            unit((p - 0.38) / 0.52),
            args.get("color", "#242c33"),
            width * 0.66,
            39,
        ),
    ):
        mask = line_mask(size, lines, progress, w, seed + b, "pencil", 0.33, 1.1)
        sketched.alpha_composite(ink_layer(size, color, mask))
    if p > 0.49:
        spacing = int(args.get("spacing", 23))
        reference = (
            ctx.assets[args["texture_asset"]] if "texture_asset" in args else art
        )
        key = ("hatch", id(reference), size, seed, spacing)

        def prepare():
            source = (
                reference.resize(size, Image.Resampling.LANCZOS)
                if reference.size != size
                else reference
            )
            return reference, hatch_paths(source, size, seed, spacing)

        _, hatches = ctx.remember(key, prepare)
        mask = line_mask(
            size,
            hatches,
            unit((p - 0.49) / 0.51),
            width * 0.47,
            seed + 8,
            "pencil",
            0.22,
            0.50,
        )
        sketched.alpha_composite(
            ink_layer(size, args.get("hatch_color", "#625349"), mask)
        )
    return replace(pose, image=sketched)


def brush_effect(pose, p, args, ctx):
    if p >= 1:
        return pose
    image = pose.image
    h = image.height
    strokes = args.get("strokes", 7)
    if isinstance(strokes, int):
        count = min(18, max(2, strokes))
        sign = 1 if args.get("direction", "right") == "right" else -1
        strokes = [
            {
                "path": [
                    [-0.09 if direction > 0 else 1.09, (i + 0.27) / count],
                    [0.46, (i + 0.77) / count],
                    [1.12 if direction > 0 else -0.12, (i + 0.37) / count],
                ],
                "width": h / count * 1.24,
                "start": 0.59 * i / count,
            }
            for i in range(count)
            for direction in (sign * (-1) ** i,)
        ]
    mask = Image.new("L", image.size)
    rng = random.Random(ctx.seed + int(args.get("seed", 53)))
    for n, stroke in enumerate(strokes):
        points = tuple(tuple(point) for point in stroke["path"])
        start = float(stroke.get("start", 0.55 * n / max(1, len(strokes) - 1)))
        span = float(stroke.get("duration", 0.43))
        progress = smooth((p - start) / max(0.02, span))
        width = float(stroke.get("width", h / max(2, len(strokes))))
        # Persistent individual bristles generate dry gaps and ragged edges.
        bristles = tuple(
            (rng.uniform(-0.62, 0.62), rng.uniform(0.7, 1.55), rng.uniform(0.62, 1))
            for _ in range(max(9, int(stroke.get("bristles", 18))))
        )
        draw = ImageDraw.Draw(mask)
        if progress <= 0:
            continue
        pixel_path = pixels(points, image.size)
        sampled = resample(pixel_path, max(2.8, width * 0.12))
        count = max(2, min(len(sampled), round(len(sampled) * progress)))
        if len(sampled) < 2:
            continue
        tangent = np.gradient(sampled, axis=0)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / np.maximum(
            0.01, np.linalg.norm(tangent, axis=1, keepdims=True)
        )
        for offset, variation, density in bristles:
            ridge = (sampled + normal * offset * width)[:count]
            draw.line(
                [tuple(point) for point in ridge],
                fill=round(255 * density),
                width=max(1, round(width * variation / 13)),
                joint="curve",
            )
    raw = np.asarray(mask, dtype=np.float32)
    grain = paper_tooth(image.size, ctx.seed + 23) / 255
    matte = Image.fromarray(np.uint8(np.clip(raw * (0.82 + 0.23 * grain), 0, 255)))
    if p > 0.86:
        matte = Image.blend(
            matte, Image.new("L", image.size, 255), smooth((p - 0.86) / 0.14)
        )
    return replace(pose, image=mask_image(image, matte))


@lru_cache(maxsize=24)
def absorption_field(width, height, seed, sources, roughness, anisotropy):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xx /= max(1, width - 1)
    yy /= max(1, height - 1)
    speed = Image.fromarray(rng.integers(0, 255, (27, 31), dtype=np.uint8)).resize(
        (width, height), Image.Resampling.BICUBIC
    )
    uptake = np.asarray(speed, dtype=np.float32) / 255
    grain = rng.random((height, width))
    cellular = np.sin(xx * 89 + yy * 65) * np.cos(xx * 44 - yy * 111)
    field = np.full((height, width), 100, dtype=np.float32)
    for cx, cy, delay in sources:
        radius = np.hypot((xx - cx) * anisotropy, yy - cy)
        resistance = 1 + roughness * (0.49 + uptake * 0.74 + 0.16 * cellular)
        field = np.minimum(field, radius * resistance + delay)
    field += (grain - 0.5) * roughness * 0.028
    return (field - field.min()) / max(1e-6, field.max() - field.min()), uptake


@register("ink_spread")
def ink_spread(pose, p, args, ctx):
    image = pose.image
    if p >= 1 and args.get("mode", "reveal") == "reveal":
        return pose
    if p <= 0:
        return replace(pose, opacity=0)
    w, h = (min(405, n) for n in image.size)
    sources = tuple(
        tuple(s)
        for s in args.get(
            "sources", [[0.17, 0.46, 0], [0.55, 0.37, 0.18], [0.76, 0.69, 0.33]]
        )
    )
    roughness = unit(float(args.get("roughness", 0.52)))
    rise, porosity = absorption_field(
        w,
        h,
        ctx.seed + int(args.get("seed", 95)),
        sources,
        roughness,
        max(0.2, float(args.get("anisotropy", 1.1))),
    )
    softness = max(0.009, float(args.get("softness", 0.055)))
    wet = np.clip((p * (1 + softness) - rise) / softness, 0, 1)
    load = np.clip((p - rise) * 5.3, 0, 1)
    density = unit(float(args.get("density", 0.94)))
    alpha = wet * (0.59 + 0.32 * load + 0.12 * (1 - porosity)) * density
    if args.get("mode", "reveal") == "reveal":
        alpha = np.minimum(1, alpha + wet * smooth((p - 0.61) / 0.38))
    mask = Image.fromarray(np.uint8(np.clip(alpha * 255, 0, 255))).resize(
        image.size, Image.Resampling.BILINEAR
    )
    if args.get("mode", "reveal") == "ink":
        return replace(
            pose,
            image=ink_layer(
                image.size,
                args.get("color", "#263542"),
                ImageChops.multiply(mask, image.getchannel("A")),
            ),
        )
    return replace(pose, image=mask_image(image, mask))


def single_mask(size, spec, p, ctx):
    w, h = size
    shape = spec.get("shape", "ellipse")
    x, y = spec.get("center", (0.5, 0.5))
    shift = spec.get("offset", (-0.30, 0))
    scale = float(spec.get("scale", 1))
    if spec.get("operation", "grow") == "move":
        x += shift[0] * (1 - p)
        y += shift[1] * (1 - p)
    else:
        scale *= p
    mask = Image.new("L", size)
    if scale <= 0:
        return mask
    draw = ImageDraw.Draw(mask)
    if shape in {"ellipse", "rect"}:
        rx, ry = spec.get("radii", (0.43, 0.43))
        box = (
            (x - rx * scale) * w,
            (y - ry * scale) * h,
            (x + rx * scale) * w,
            (y + ry * scale) * h,
        )
        if shape == "ellipse":
            draw.ellipse(box, fill=255)
        else:
            draw.rounded_rectangle(
                box, radius=round(float(spec.get("radius", 14)) * scale), fill=255
            )
    elif shape in {"paper", "torn"}:
        rng = random.Random(ctx.seed + int(spec.get("seed", 16)))
        rx, ry = spec.get("radii", (0.45, 0.42))
        rim = []
        for i in range(80):
            angle = math.tau * i / 80
            power = 0.43 if shape == "paper" else 0.65
            r = 1 + rng.uniform(-0.045, 0.045) + 0.06 * math.sin(angle * 6)
            sx = math.copysign(abs(math.cos(angle)) ** power, math.cos(angle))
            sy = math.copysign(abs(math.sin(angle)) ** power, math.sin(angle))
            rim.append(((x + rx * scale * r * sx) * w, (y + ry * scale * r * sy) * h))
        draw.polygon(rim, fill=255)
    elif shape in {"curve", "svg"}:
        paths = path_points(ctx, spec)
        transformed = tuple(
            tuple((x + (u - 0.5) * scale, y + (v - 0.5) * scale) for u, v in path)
            for path in paths
        )
        mask = path_matte(size, transformed)
    else:
        raise ValueError(f"Unknown mask shape {shape!r}")
    feather = max(0, float(spec.get("feather", 1.1)))
    return mask.filter(ImageFilter.GaussianBlur(feather)) if feather else mask


@register("dynamic_mask")
def dynamic_mask(pose, p, args, ctx):
    size = pose.image.size
    specs = args.get("masks", [args])
    matte = None
    for spec in specs:
        start = float(spec.get("start", 0))
        span = max(0.001, float(spec.get("duration", 1 - start)))
        progress = smooth((p - start) / span)
        layer = single_mask(size, spec, progress, ctx)
        op = spec.get("combine", "union")
        if matte is None:
            matte = ImageChops.invert(layer) if op == "subtract" else layer
        elif op == "union":
            matte = ImageChops.lighter(matte, layer)
        elif op == "intersect":
            matte = ImageChops.multiply(matte, layer)
        elif op == "subtract":
            matte = ImageChops.subtract(matte, layer)
        else:
            raise ValueError(f"Unknown mask operation {op!r}")
    if matte is None:
        return replace(pose, opacity=0)
    return replace(pose, image=mask_image(pose.image, matte))
