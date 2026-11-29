"""Depth-sensitive camera tracks and image-to-image edit effects."""

import math
from dataclasses import replace

from PIL import Image, ImageOps

from .core import register, smooth, unit
from .reveal import wipe


def framing(camera, args, ctx):
    if not ctx.refined:
        return camera
    target = args.get("target")
    return replace(
        camera,
        target=tuple(target) if target is not None else camera.target,
        subpixel=bool(args.get("subpixel", camera.subpixel)),
    )


@register("camera_pan", target="camera")
def camera_pan(camera, p, args, ctx):
    x, y = args.get("offset", [84, 0])
    return framing(replace(camera, x=camera.x + x * p, y=camera.y + y * p), args, ctx)


@register("multi_layer_parallax", target="camera")
def multi_layer_parallax(camera, p, args, ctx):
    x, y = args.get("offset", [98, -28])
    arc = math.sin(math.pi * p) * float(args.get("arc", 28))
    updated = replace(
        camera,
        x=camera.x + x * p,
        y=camera.y + y * p + arc,
        zoom=camera.zoom * (1 + float(args.get("zoom", 0.14)) * p),
        perspective=unit(float(args.get("perspective", camera.perspective))),
    )
    return framing(updated, args, ctx)


@register("camera_push_in", target="camera")
def camera_push_in(camera, p, args, ctx):
    updated = replace(
        camera, zoom=camera.zoom * (1 + float(args.get("zoom", 0.24)) * p)
    )
    return framing(updated, args, ctx)


@register("camera_pull_out", target="camera")
def camera_pull_out(camera, p, args, ctx):
    return camera_push_in(camera, 1 - p, args, ctx)


@register("camera_orbit", target="camera")
def camera_orbit(camera, p, args, ctx):
    yaw = float(args.get("degrees", 21)) * p
    return replace(
        camera,
        yaw=camera.yaw + yaw,
        x=camera.x + math.sin(math.radians(yaw)) * float(args.get("radius", 55)),
    )


@register("rack_focus", target="camera")
def rack_focus(camera, p, args, ctx):
    from_depth, to_depth = args.get("depths", [-0.45, 0.65])
    if args.get("return", False):
        p = smooth(2 * p) if p < 0.5 else smooth(2 * (1 - p))
    return replace(
        camera,
        focus=from_depth + (to_depth - from_depth) * p,
        aperture=max(0.0, float(args.get("aperture", 12))),
        focus_limit=max(0.0, float(args.get("max_blur", 40))),
    )


def registered_cut(frame, p, cut, args, factor, color):
    """Keep the incoming subject's position, scale and roll aligned at the cut."""
    source = args.get("from_subject")
    target = args.get("to_subject")
    if not source or not target or p >= 1:
        return frame
    hold = max(0, float(args.get("hold", 0.09)))
    strength = 1 - smooth((p - cut - hold) / max(0.001, 1 - cut - hold))
    source_width, target_width = float(source["width"]), float(target["width"])
    if min(source_width, target_width) <= 0:
        raise ValueError("Match cut subject widths must be positive")
    ratio = source_width / target_width
    zoom = 1 + (ratio - 1) * strength
    theta = (
        math.radians(float(source.get("angle", 0)) - float(target.get("angle", 0)))
        * strength
    )
    cosine, sine = math.cos(theta) / zoom, math.sin(theta) / zoom
    tx, ty = (float(v) * factor for v in target["position"])
    sx, sy = (float(v) * factor for v in source["position"])
    px, py = tx + (sx - tx) * strength, ty + (sy - ty) * strength
    matrix = (
        cosine,
        -sine,
        tx - cosine * px + sine * py,
        sine,
        cosine,
        ty - sine * px - cosine * py,
    )
    return frame.transform(
        frame.size,
        Image.Transform.AFFINE,
        matrix,
        Image.Resampling.BICUBIC,
        fillcolor=color,
    )


@register("match_cut")
def match_cut(pose, p, args, ctx):
    at = unit(float(args.get("cut_at", 0.50)))
    if p < at:
        return pose
    match = ImageOps.fit(
        ctx.assets[args["asset"]], pose.image.size, Image.Resampling.LANCZOS
    )
    dx, dy = args.get("register", [0, 0])
    return replace(pose, image=match, x=pose.x + dx, y=pose.y + dy)


def transition_frames(source, destination, progress, args, ctx=None):
    """Composite two registered frames with a deterministic, feathered matte."""
    if progress <= 0:
        return source
    if progress >= 1:
        return destination
    mask = wipe(source, progress, dict(args, feather=args.get("feather", 25)), ctx)
    return Image.composite(destination, source, mask)


@register("seamless_transition")
def seamless_transition(pose, p, args, ctx):
    if p <= 0:
        return pose
    match = ImageOps.fit(
        ctx.assets[args["asset"]], pose.image.size, Image.Resampling.LANCZOS
    )
    return replace(pose, image=transition_frames(pose.image, match, p, args, ctx))
