"""Author-timed construction, contour and tone groups for drawn motion."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from PIL import Image, ImageChops, ImageFilter

from .core import EASINGS, unit
from .vectors import path_points, polygon_closed

GROUP_KEYS = "id kind start duration ease svg paths path mask_svg mask_paths reverse width color medium pressure irregularity variation cap angle spacing"


def outline_groups(args, ctx):
    if "groups" in args:
        return args["groups"]
    outline = path_points(ctx, args)
    keys = {
        "construction": path_points(
            ctx, args, plural="construction", single="guide", vector="guide_svg"
        ),
        "detail": path_points(
            ctx, args, plural="details", single="detail", vector="detail_svg"
        ),
    }
    return [
        {
            "kind": "construction",
            "paths": keys["construction"] or outline,
            "start": 0,
            "duration": 0.36,
        },
        {"kind": "silhouette", "paths": outline, "start": 0.14, "duration": 0.46},
        {"kind": "detail", "paths": keys["detail"], "start": 0.38, "duration": 0.52},
        {"kind": "tone", "start": 0.48, "duration": 0.51},
    ]


def check_groups(args, ctx):
    from .contracts import choice, finite, unknown

    groups = outline_groups(args, ctx)
    if not isinstance(groups, list) or not groups:
        raise ValueError("hand_draw_animation.groups must be a non-empty list")
    names = set()
    for index, group in enumerate(groups):
        title = f"hand_draw_animation.groups[{index}]"
        unknown(group, GROUP_KEYS, title)
        choice(
            group,
            "kind",
            {"construction", "silhouette", "detail", "tone", "background"},
            title,
        )
        choice(group, "cap", {"round", "taper", "butt"}, title)
        choice(group, "medium", {"pencil", "ink", "marker"}, title)
        choice(group, "ease", set(EASINGS), title)
        finite(group.get("start", 0), title + ".start", minimum=0, maximum=1)
        if finite(group.get("duration", 1), title + ".duration", minimum=0) > 0:
            path_points(ctx, group)
            path_points(ctx, group, plural="mask_paths", vector="mask_svg")
        else:
            raise ValueError(f"{title}.duration must be positive")
        name = group.get("id")
        if name and name in names:
            raise ValueError(f"Duplicate drawing group {name}")
        names.add(name)


def tonal_paths(reference, matte, size, spacing, angle, seed):
    w, h = size
    image = reference.resize(size, Image.Resampling.BILINEAR)
    luminance = np.asarray(
        image.convert("L").filter(ImageFilter.GaussianBlur(2)), dtype=float
    )
    ay, ax = np.gradient(luminance)
    silhouette = np.asarray(matte)
    rng = np.random.default_rng(seed)
    direction = math.radians(angle)
    candidates = []
    for y in range(spacing, h - spacing, spacing):
        for x in range(spacing, w - spacing, spacing):
            j = min(w - 1, int(x + rng.uniform(-0.29, 0.29) * spacing))
            i = min(h - 1, int(y + rng.uniform(-0.29, 0.29) * spacing))
            value = luminance[i, j]
            if silhouette[i, j] < 128 or value >= 211:
                continue
            strength = min(0.75, math.hypot(ax[i, j], ay[i, j]) / 55)
            tangent = math.atan2(-ax[i, j], ay[i, j])
            delta = (tangent - direction + math.pi / 2) % math.pi - math.pi / 2
            theta = direction + strength * delta
            reach = spacing * (1.32 - value / 255) * rng.uniform(0.60, 1.15)
            dx, dy = math.cos(theta) * reach, math.sin(theta) * reach
            candidates.append(
                (
                    ((j - dx * 0.23) / w, (i - dy * 0.23) / h),
                    ((j + dx) / w, (i + dy) / h),
                )
            )
    return tuple(candidates)


def draw_groups(pose, p, args, ctx):
    from .marks import ink_layer, line_mask, path_matte

    stock = pose.image
    size = stock.size
    groups = outline_groups(args, ctx)
    base_paths = path_points(ctx, args)
    silhouettes = tuple(
        contour
        for group in groups
        if group.get("kind") == "silhouette"
        for contour in path_points(ctx, group)
        if polygon_closed(contour)
    ) or tuple(path for path in base_paths if polygon_closed(path))
    matte = path_matte(size, silhouettes) if silhouettes else stock.getchannel("A")
    if not silhouettes and matte.getextrema() == (255, 255):
        matte = Image.new("L", size)
    reference = ctx.assets[args["texture_asset"]] if "texture_asset" in args else stock
    seed = ctx.seed + int(args.get("seed", 63))
    width = float(args.get("width", 5))
    result = Image.new("RGBA", size)
    styles = {
        "construction": (0.55, "#8a7c69"),
        "silhouette": (1, args.get("color", "#242c33")),
        "detail": (0.66, args.get("color", "#242c33")),
        "tone": (0.46, args.get("hatch_color", "#625349")),
        "background": (0.34, args.get("hatch_color", "#625349")),
    }
    for i, group in enumerate(groups):
        kind = group.get("kind", "detail")
        progress = EASINGS[group.get("ease", "linear")](
            unit((p - group.get("start", 0)) / group.get("duration", 1))
        )
        if progress <= 0:
            continue
        paths = path_points(ctx, group)
        clipping = path_points(ctx, group, plural="mask_paths", vector="mask_svg")
        clip = path_matte(size, clipping) if clipping else matte
        if kind in {"tone", "background"} and not paths:
            if kind == "background" and not clipping:
                clip = Image.new("L", size, 255)
            spacing = max(5, int(group.get("spacing", args.get("spacing", 19))))
            angle = float(group.get("angle", -39))
            key = (
                "tonal-paths",
                id(reference),
                size,
                seed,
                i,
                spacing,
                angle,
                clip.tobytes(),
            )
            paths = ctx.remember(
                key,
                lambda matte=clip, stride=spacing, slope=angle, offset=i: tonal_paths(
                    reference, matte, size, stride, slope, seed + offset
                ),
            )
        if group.get("reverse"):
            paths = tuple(tuple(reversed(path)) for path in reversed(paths))
        multiplier, default_ink = styles[kind]
        mask = line_mask(
            size,
            paths,
            progress,
            float(group.get("width", width * multiplier)),
            seed + i * 17,
            group.get("medium", "pencil"),
            float(group.get("variation", 0.25)),
            float(group.get("irregularity", 0.65)),
            group.get("pressure"),
            cap=group.get("cap", "taper"),
        )
        if kind == "tone" or clipping:
            mask = ImageChops.multiply(mask, clip)
        result.alpha_composite(ink_layer(size, group.get("color", default_ink), mask))
    return replace(pose, image=result)
