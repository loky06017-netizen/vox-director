"""Depth-sensitive camera tracks and image-to-image edit effects."""

import math
from dataclasses import replace

from PIL import Image, ImageOps

from .core import register, unit
from .reveal import wipe


@register("camera_pan", target="camera")
def camera_pan(camera, p, args, ctx):
    x, y = args.get("offset", [84, 0])
    return replace(camera, x=camera.x + x * p, y=camera.y + y * p)


@register("multi_layer_parallax", target="camera")
def multi_layer_parallax(camera, p, args, ctx):
    x, y = args.get("offset", [98, -28])
    arc = math.sin(math.pi * p) * float(args.get("arc", 28))
    return replace(
        camera,
        x=camera.x + x * p,
        y=camera.y + y * p + arc,
        zoom=camera.zoom * (1 + float(args.get("zoom", 0.14)) * p),
    )


@register("camera_push_in", target="camera")
def camera_push_in(camera, p, args, ctx):
    return replace(camera, zoom=camera.zoom * (1 + float(args.get("zoom", 0.24)) * p))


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
    near, far = args.get("depths", [-0.45, 0.65])
    return replace(
        camera, focus=near + (far - near) * p, aperture=float(args.get("aperture", 12))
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


def transition_frames(source, destination, progress, args):
    """Composite two registered frames with a deterministic, feathered matte."""
    if progress <= 0:
        return source
    if progress >= 1:
        return destination
    mask = wipe(source, progress, dict(args, feather=args.get("feather", 25)))
    return Image.composite(destination, source, mask)


@register("seamless_transition")
def seamless_transition(pose, p, args, ctx):
    if p <= 0:
        return pose
    match = ImageOps.fit(
        ctx.assets[args["asset"]], pose.image.size, Image.Resampling.LANCZOS
    )
    return replace(pose, image=transition_frames(pose.image, match, p, args))
