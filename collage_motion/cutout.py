"""Rigid cutout choreography, layered joints, and registered photo changes."""

import math
import random
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .core import register, smooth, unit
from .geometry import mask_image, reverse_paper
from .paper import make_surface, page_chart


@register("cutout_drop")
def cutout_drop(pose, p, args, ctx):
    fall = min(1, p / 0.67)
    rebound = max(0, (p - 0.67) / 0.33)
    height = float(args.get("height", 240))
    lift = (
        height * (1 - fall * fall)
        + height * 0.21 * math.sin(rebound * math.pi * 2.3) ** 2 * (1 - rebound) ** 2
    )
    tilt = float(args.get("angle", 12)) * (1 - smooth(p))
    return replace(
        pose,
        y=pose.y - lift,
        angle=pose.angle + tilt,
        opacity=pose.opacity * smooth(p / 0.19),
        lift=pose.lift + lift,
        shadow=max(pose.shadow, float(args.get("shadow", 0.33))),
    )


@register("cutout_flip")
def cutout_flip(pose, p, args, ctx):
    if p >= 1:
        return pose
    # Rotate the back first. Portraits stay on a rigid plane and can be
    # withheld during the edge-on phases with protect_portrait.
    state = pose
    if args.get("protect_portrait", True) and p < 0.94:
        back = reverse_paper(pose.image, args.get("back", "#dcc59c"))
        art = Image.blend(back, pose.image, smooth((p - 0.77) / 0.17))
        state = replace(pose, image=art)
    flip = dict(args, intensity=0)
    state = make_surface(state, flip, page_chart, 1 - p)
    w = pose.image.width
    shift = w * 0.50 * (1 - math.cos(math.pi * (1 - p)))
    direction = args.get("direction", "right")
    dx, dy = {
        "right": (shift, 0),
        "left": (-shift, 0),
        "down": (0, shift),
        "up": (0, -shift),
    }[direction]
    return replace(state, origin=(state.origin[0] + dx, state.origin[1] + dy))


def trajectory(controls, progress):
    if len(controls) < 2:
        raise ValueError("A trajectory requires at least two points")
    scaled = unit(progress) * (len(controls) - 1)
    segment = min(len(controls) - 2, int(scaled))
    f = scaled - segment
    a, b = controls[segment], controls[segment + 1]
    return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)


@register("cutout_slide")
def cutout_slide(pose, p, args, ctx):
    spring = min(0.65, max(0, float(args.get("elasticity", 0.26))))
    settle = (1 - p) ** 3 - spring * math.sin(math.pi * p) ** 2 * (1 - p) * smooth(
        (p - 0.23) / 0.48
    )
    dx, dy = args.get("offset", [-240, 90])
    if args.get("trajectory"):
        dx, dy = trajectory(args["trajectory"], p)
    else:
        dx, dy = float(dx) * settle, float(dy) * settle
    return replace(
        pose,
        x=pose.x + dx,
        y=pose.y + dy,
        angle=pose.angle + float(args.get("angle", 11)) * settle,
        opacity=pose.opacity * smooth(p / 0.20),
    )


@register("collage_assembly")
def collage_assembly(pose, p, args, ctx):
    order = max(0, int(args.get("order", 0)))
    count = max(order + 1, int(args.get("count", 6)))
    lag = (
        min(0.70, max(0, float(args.get("stagger", 0.53)))) * order / max(1, count - 1)
    )
    local = unit((p - lag) / (1 - lag))
    distance = float(args.get("distance", 182))
    defaults = {
        "offset": [distance * (1 if order % 2 else -1), distance * 0.31],
        "angle": (1 if order % 2 else -1) * 14,
    }
    defaults.update(args)
    return (
        cutout_drop(pose, local, defaults, ctx)
        if args.get("entrance") == "drop"
        else cutout_slide(pose, local, defaults, ctx)
    )


@register("stop_motion")
def stop_motion(pose, p, args, ctx):
    fps = max(1, float(args.get("fps", 10)))
    number = math.floor(pose.time * fps + 1e-8)
    rng = random.Random(ctx.seed + int(args.get("seed", 2)) * 193 + number * 17111)
    intensity = max(0, float(args.get("jitter", args.get("intensity", 1.3))))
    return replace(
        pose,
        time=number / fps,
        x=pose.x + rng.uniform(-intensity, intensity),
        y=pose.y + rng.uniform(-intensity, intensity),
        angle=pose.angle
        + rng.uniform(-1, 1) * float(args.get("rotation", intensity * 0.3)),
    )


@register("puppet_animation")
def puppet_animation(pose, p, args, ctx):
    if args.get("rig"):
        from .rig import render_rig

        return render_rig(pose, p, args, ctx)
    w, h = pose.image.size
    result = pose.image.copy()
    for part in args.get("parts", []):
        image = ctx.assets[part["asset"]]
        if image.size != (w, h):
            raise ValueError("Puppet parts must be registered to the rig's canvas")
        pivot = part["pivot"][0] * w, part["pivot"][1] * h
        wave = math.sin(
            math.tau * (p * float(part.get("cycles", 1)) + float(part.get("phase", 0)))
        )
        angle = float(part.get("angle", 13)) * wave
        dx, dy = part.get("offset", [0, 0])
        art = image.rotate(
            angle,
            Image.Resampling.BICUBIC,
            center=pivot,
            translate=(dx * wave, dy * wave),
        )
        result.alpha_composite(art)
    return replace(pose, image=result)


def warp_triangles(image, source, destination, triangles):
    result = Image.new("RGBA", image.size)
    for face in triangles:
        from_ = [source[i] for i in face]
        to = [destination[i] for i in face]
        left, top = [math.floor(min(p[k] for p in to)) for k in range(2)]
        right, bottom = [math.ceil(max(p[k] for p in to)) + 1 for k in range(2)]
        normalized = [(x - left, y - top) for x, y in to]
        matrix = np.array([(x, y, 1) for x, y in normalized], dtype=float)
        try:
            coeffs = np.linalg.solve(matrix, np.asarray(from_)).T.flatten()
        except np.linalg.LinAlgError:
            continue
        stamp = image.transform(
            (right - left, bottom - top),
            Image.Transform.AFFINE,
            coeffs,
            Image.Resampling.BICUBIC,
        )
        mask = Image.new("L", stamp.size)
        ImageDraw.Draw(mask).polygon(normalized, fill=255)
        result.alpha_composite(mask_image(stamp, mask), (left, top))
    return result


@register("photo_morph")
def photo_morph(pose, p, args, ctx):
    before = pose.image
    after = ImageOps.fit(
        ctx.assets[args["asset"]], before.size, Image.Resampling.LANCZOS
    )
    if p <= 0:
        return pose
    if p >= 1:
        return replace(pose, image=after)
    if args.get("triangles") and not args.get("protect_portrait", True):
        w, h = before.size
        left = [(x * w, y * h) for x, y in args["from_points"]]
        right = [(x * w, y * h) for x, y in args["to_points"]]
        goal = [
            (u + (x - u) * p, v + (y - v) * p) for (u, v), (x, y) in zip(left, right)
        ]
        before = warp_triangles(before, left, goal, args["triangles"])
        after = warp_triangles(after, right, goal, args["triangles"])
    mixed = Image.blend(before.convert("RGBa"), after.convert("RGBa"), p).convert(
        "RGBA"
    )
    return replace(pose, image=mixed)


@register("cutout_shadow")
def cutout_shadow(pose, p, args, ctx):
    height = float(args.get("height", 75)) * math.sin(math.pi * p)
    return replace(
        pose,
        lift=pose.lift + height,
        shadow=max(0, float(args.get("strength", 0.36))),
        x=pose.x + float(args.get("travel", 0)) * p,
        y=pose.y - height,
    )
