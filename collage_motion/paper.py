"""Animated hinged planes, curved sheets, ragged tears and paper pieces."""

import math
import random
from dataclasses import replace
from itertools import pairwise

from PIL import Image, ImageDraw

from .core import register, smooth, unit
from .geometry import mask_image, strip_points


def orient(sheet, direction):
    transposes = {
        "right": (None, None),
        "left": (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_LEFT_RIGHT),
        "down": (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270),
        "up": (Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_90),
    }
    if direction not in transposes:
        raise ValueError(f"Unknown paper direction {direction!r}")
    forward, inverse = transposes[direction]
    return (sheet.transpose(forward) if forward is not None else sheet), inverse


def restore(pose, result, offset, inverse):
    x, y = offset
    if inverse is not None:
        result = result.transpose(inverse)
    if inverse == Image.Transpose.FLIP_LEFT_RIGHT:
        x = -x
    elif inverse == Image.Transpose.ROTATE_270:
        x, y = -y, x
    elif inverse == Image.Transpose.ROTATE_90:
        x, y = y, -x
    return replace(pose, image=result, origin=(pose.origin[0] + x, pose.origin[1] + y))


def make_surface(pose, args, geometry, progress):
    sheet, inverse = orient(pose.image, args.get("direction", "right"))
    w, h = sheet.size
    focal = max(w, h) * max(0.85, float(args.get("perspective", 2.65)))
    guide, bins = geometry(w, progress, args)
    result, offset = strip_points(
        sheet,
        guide,
        bins,
        focal,
        args.get("back", "#f4dec2"),
        unit(float(args.get("shadow", 0.22))),
    )
    return restore(pose, result, offset, inverse)


def hinged(w, amount, args):
    hinge = min(w - 1, max(1, round(w * float(args.get("hinge", 0.55)))))
    angle = math.radians(min(174, max(1, float(args.get("intensity", 153))))) * amount

    def guide(u):
        center = hinge - w / 2
        return (
            (u - w / 2, 0)
            if u <= hinge
            else (center + (u - hinge) * math.cos(angle), (u - hinge) * math.sin(angle))
        )

    return guide, (0, hinge, w)


@register("paper_fold")
def paper_fold(pose, p, args, ctx):
    return make_surface(pose, args, hinged, p) if p > 0.0001 else pose


def concertina(w, amount, args):
    count = min(9, max(2, int(args.get("panels", 4))))
    bins = sorted({round(i * w / count) for i in range(count + 1)})
    angle = math.radians(min(86, max(1, float(args.get("intensity", 76))))) * amount
    x = -w / 2 + 0.50 * w * (1 - math.cos(angle))
    z = 0.0
    joints = {0: (x, z)}
    for i, (left, right) in enumerate(pairwise(bins)):
        d = right - left
        x += d * math.cos(angle)
        z += (-1) ** i * d * math.sin(angle)
        joints[right] = (x, z)
    return joints.__getitem__, bins


@register("paper_unfold")
def paper_unfold(pose, p, args, ctx):
    return make_surface(pose, args, concertina, 1 - p) if p < 0.9999 else pose


def curl_chart(w, amount, args):
    start = min(w - 1, max(1, round(w * float(args.get("hinge", 0.63)))))
    turn = math.radians(min(245, max(1, float(args.get("intensity", 152))))) * amount
    radius = (w - start) / max(0.001, turn)
    bins = sorted(
        {0, start, *(round(start + i * (w - start) / 23) for i in range(1, 24))}
    )

    def guide(u):
        theta = (u - start) / radius
        return (
            (u - w / 2, 0)
            if u <= start
            else (
                start - w / 2 + radius * math.sin(theta),
                radius * (1 - math.cos(theta)),
            )
        )

    return guide, bins


@register("paper_curl")
def paper_curl(pose, p, args, ctx):
    """Bend an edge or corner along a cylindrical neutral surface."""
    bounce = unit(float(args.get("elasticity", 0.28)))
    if args.get("settle", True):
        lift = math.sin(math.pi * p) ** 0.87
        ramp = unit((p - 0.48) / 0.52)
        lift += bounce * 0.28 * math.sin(4 * math.pi * ramp) * ramp * (1 - ramp)
        lift = unit(lift)
    else:
        lift = unit(p + bounce * 0.12 * math.sin(math.tau * p) * math.sin(math.pi * p))
    if lift <= 0.0001:
        return pose
    corner = args.get("corner")
    angle = 0.0
    if corner:
        axes = {
            "top-right": -45,
            "top-left": -135,
            "bottom-left": 135,
            "bottom-right": 45,
        }
        if corner not in axes:
            raise ValueError(f"Unknown paper corner {corner!r}")
        angle = axes[corner] + float(args.get("crease_angle", 0))
        sheet = pose.image.rotate(angle, Image.Resampling.BICUBIC, expand=True)
        inverse = None
    else:
        sheet, inverse = orient(pose.image, args.get("direction", "right"))
    settings = dict(args)
    settings.setdefault("hinge", 0.67 if corner else 0.59)
    w, h = sheet.size
    focal = max(w, h) * max(1.0, float(settings.get("perspective", 2.8)))
    guide, bins = curl_chart(w, lift, settings)
    image, (x, y) = strip_points(
        sheet,
        guide,
        bins,
        focal,
        settings.get("back", "#eee0bf"),
        unit(float(settings.get("shadow", 0.28))),
        contact=True,
    )
    if angle:
        image = image.rotate(-angle, Image.Resampling.BICUBIC, expand=True)
        radians = math.radians(angle)
        x, y = (
            math.cos(radians) * x - math.sin(radians) * y,
            math.sin(radians) * x + math.cos(radians) * y,
        )
    return restore(pose, image, (x, y), inverse)


def roll_chart(w, progress, args):
    front = min(w - 1, max(0, round(w * (0.06 + 0.94 * progress))))
    base_radius = max(2, w * min(0.20, max(0.025, float(args.get("radius", 0.079)))))
    bins = sorted(
        {0, front, *(round(front + (w - front) * i / 43) for i in range(1, 44))}
    )

    def guide(u):
        if u <= front:
            return u - w / 2, 0
        dist = u - front
        growth = 0.017
        rad = base_radius + growth * dist
        theta = math.log(rad / base_radius) / growth
        return front - w / 2 + rad * math.sin(theta), base_radius - rad * math.cos(
            theta
        )

    return guide, bins


@register("paper_roll")
def paper_roll(pose, p, args, ctx):
    return make_surface(pose, args, roll_chart, p) if p < 0.9999 else pose


def page_chart(w, p, args):
    bins = sorted({round(w * i / 29) for i in range(30)})
    curl = min(1.2, max(0, float(args.get("intensity", 0.66))))
    angle = math.pi * p
    x, z = -w / 2, 0.0
    guide = {0: (x, z)}
    for left, right in pairwise(bins):
        theta = angle + curl * math.sin(math.pi * p) * ((left + right) / w - 1)
        x += (right - left) * math.cos(theta)
        z += (right - left) * math.sin(theta)
        guide[right] = (x, z)
    return guide.__getitem__, bins


@register("page_turn")
def page_turn(pose, p, args, ctx):
    return make_surface(pose, args, page_chart, p) if p > 0.0001 else pose


@register("paper_crumple")
def paper_crumple(pose, p, args, ctx):
    from .surface import crumple_surface

    return crumple_surface(pose, p, args, ctx)


@register("paper_tear")
def paper_tear(pose, p, args, ctx):
    if p <= 0:
        return pose
    if p >= 1:
        return replace(pose, opacity=0)
    image, inverse = orient(pose.image, args.get("direction", "right"))
    w, h = image.size
    rng = random.Random(ctx.seed + int(args.get("seed", 83)))
    count = max(22, round(h / 9))
    tip = (h * 1.16) * smooth(p / 0.45)
    pull = smooth((p - 0.22) / 0.78)
    loudness = float(args.get("intensity", 1.0))
    line = []
    for i in range(count + 1):
        f = i / count
        x = w * (0.65 - 0.30 * f + 0.042 * math.sin(f * 17)) + rng.uniform(-7, 7)
        line.append((x, h * f))
    gutter = math.ceil(max(w, h) * 1.05)
    surface = Image.new("RGBA", (w + 2 * gutter, h + 2 * gutter))
    weights = [rng.uniform(3, 10) for _ in line]
    for sign in (-1, 1):
        track = [(x + sign * (1 + 19 * p) * smooth((tip - y) / 88), y) for x, y in line]
        inner = [
            (x + sign * weights[i] * smooth((tip - y) / 57), y)
            for i, (x, y) in enumerate(track)
        ]
        outer = 0 if sign < 0 else w
        matte = Image.new("L", image.size)
        ImageDraw.Draw(matte).polygon([(outer, 0), *track, (outer, h)], fill=255)
        art = image.copy()
        draw = ImageDraw.Draw(art)
        split = [(a, b) for a, b in zip(track, inner) if a[1] < tip]
        if len(split) > 1:
            edge, cream = zip(*split)
            draw.polygon([*edge, *reversed(cream)], fill=args.get("fiber", "#fff0d3"))
            for a, b in split[::2]:
                draw.line((a, b), fill="#e0be9a")
        art = mask_image(art, matte)
        art = art.rotate(sign * pull * 13, Image.Resampling.BICUBIC, expand=True)
        dx = gutter + (w - art.width) / 2 + sign * w * 0.93 * pull * loudness
        dy = (
            gutter + (h - art.height) / 2 + (h * 0.23 if sign > 0 else -h * 0.11) * pull
        )
        surface.alpha_composite(art, (round(dx), round(dy)))
    draw = ImageDraw.Draw(surface)
    for i, (x, y) in enumerate(line[4:-4:5]):
        f = unit((tip - y) / h)
        if 0 < f < 0.57:
            sign = (-1) ** i
            x, y = x + gutter + sign * w * 0.7 * f, y + gutter + f * f * h * 0.35
            n = 1 + 6 * (1 - f)
            draw.polygon(
                ((x, y), (x - n, y + n * 0.66), (x + n * 0.8, y + n * 1.2)),
                fill="#f7e0b3",
            )
    return restore(pose, surface, (0, 0), inverse)


@register("paper_fragment_assembly")
def paper_fragment_assembly(pose, p, args, ctx):
    if ctx.refined and "pieces" in args:
        from .piece_layout import layout

        return layout(pose, p, args, ctx)
    if args.get("entrances") or args.get("fragments"):
        from .assembly import assemble_fragments

        return assemble_fragments(pose, p, args, ctx)
    if p >= 0.9999:
        return pose
    image = pose.image
    w, h = image.size
    columns, rows = [max(2, min(8, int(n))) for n in args.get("grid", [4, 3])]
    rng = random.Random(ctx.seed + int(args.get("seed", 106)))
    corners = {}
    for i in range(columns + 1):
        for j in range(rows + 1):
            dx = w / columns * rng.uniform(-0.32, 0.32) if i not in (0, columns) else 0
            dy = h / rows * rng.uniform(-0.31, 0.31) if j not in (0, rows) else 0
            corners[i, j] = round(i * w / columns + dx), round(j * h / rows + dy)
    pad = math.ceil(max(w, h) * 0.68)
    canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad))
    for j in range(rows):
        for i in range(columns):
            poly = [
                corners[point]
                for point in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            ]
            left, top = (min(q[k] for q in poly) for k in (0, 1))
            right, bottom = (max(q[k] for q in poly) + 1 for k in (0, 1))
            art = image.crop((left, top, right, bottom))
            mask = Image.new("L", art.size)
            ImageDraw.Draw(mask).polygon(
                [(x - left, y - top) for x, y in poly], fill=255
            )
            art = mask_image(art, mask)
            delays = rng.uniform(0, 0.39)
            settle = smooth((p - delays) / (1 - delays))
            direction = rng.uniform(0, math.tau)
            distance = (1 - settle) * pad * float(args.get("intensity", 0.78))
            angle = (1 - settle) * rng.uniform(-69, 69)
            if settle <= 0 and args.get("stagger", True):
                continue
            scrap = art.rotate(angle, Image.Resampling.BICUBIC, expand=True)
            cx = pad + (left + right - scrap.width) / 2 + distance * math.cos(direction)
            cy = (
                pad + (top + bottom - scrap.height) / 2 + distance * math.sin(direction)
            )
            canvas.alpha_composite(scrap, (round(cx), round(cy)))
    return restore(pose, canvas, (0, 0), None)
