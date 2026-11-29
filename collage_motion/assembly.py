"""Authorable fragment entrances and overlaps for one registered paper collage."""

import json
import math
import random
from dataclasses import replace

from PIL import Image, ImageDraw

from .core import Camera, Pose, paint, smooth, unit
from .geometry import mask_image
from .trajectory import sample_path
from .vectors import pixels


def pieces_for(image, args, ctx):
    key = ("fragments", id(image), json.dumps(args, sort_keys=True))
    return ctx.remember(key, lambda: (image, prepare_pieces(image, args, ctx.seed)))[1]


def prepare_pieces(image, args, seed):
    w, h = image.size
    rng = random.Random(seed + int(args.get("seed", 106)))
    if args.get("fragments"):
        rows = args["fragments"]
    else:
        columns, lines = (min(8, max(2, int(n))) for n in args.get("grid", [4, 2]))
        nodes = {
            (x, y): (
                (x + (rng.uniform(-0.27, 0.27) if x not in (0, columns) else 0))
                / columns,
                (y + (rng.uniform(-0.23, 0.23) if y not in (0, lines) else 0)) / lines,
            )
            for y in range(lines + 1)
            for x in range(columns + 1)
        }
        rows = [
            {
                "polygon": [
                    nodes[x, y],
                    nodes[x + 1, y],
                    nodes[x + 1, y + 1],
                    nodes[x, y + 1],
                ]
            }
            for y in range(lines)
            for x in range(columns)
        ]
    modes = args.get(
        "entrances",
        ["unfold", "flip", "drop", "stroke", "halftone", "mask", "under", "tear"],
    )
    pieces = []
    for index, row in enumerate(rows):
        polygon = pixels(row["polygon"], (w, h))
        l, t = [max(0, math.floor(min(pt[i] for pt in polygon))) for i in (0, 1)]
        r, b = [
            min((w, h)[i], math.ceil(max(pt[i] for pt in polygon)) + 1) for i in (0, 1)
        ]
        if r <= l or b <= t:
            raise ValueError("Fragment polygon does not intersect the source")
        image_piece = image.crop((l, t, r, b))
        matte = Image.new("L", image_piece.size)
        ImageDraw.Draw(matte).polygon([(x - l, y - t) for x, y in polygon], fill=255)
        art = mask_image(image_piece, matte)
        mode = row.get("entrance", modes[index % len(modes)])
        delay = unit(float(row.get("start", 0.38 * index / max(1, len(rows) - 1))))
        span = max(0.02, float(row.get("duration", 1 - delay)))
        angle = rng.randrange(-18, 18)
        heading = float(row.get("direction", index * 137.508 + rng.randrange(-10, 10)))
        distance = (
            float(row.get("distance", 0.37))
            * max(w, h)
            * float(args.get("intensity", 0.70))
        )
        radians = math.radians(heading)
        offset = (math.cos(radians) * distance, math.sin(radians) * distance)
        pieces.append(
            (art, (l + r) / 2, (t + b) / 2, mode, delay, span, angle, offset, row)
        )
    return pieces


def appearance(stamp, mode, p, ctx):
    from .cutout import cutout_flip
    from .paper import paper_tear, paper_unfold
    from .reveal import halftone_reveal, stroke_reveal, wipe

    image = stamp.image
    if mode == "unfold":
        return paper_unfold(
            stamp,
            p,
            {"panels": 3, "intensity": 73, "shadow": 0.16, "perspective": 3.25},
            ctx,
        )
    if mode == "flip":
        return cutout_flip(
            stamp,
            p,
            {"direction": "down", "shadow": 0.16, "protect_portrait": False},
            ctx,
        )
    if mode == "stroke":
        drawing = stroke_reveal(
            stamp,
            unit(p / 0.61),
            {"width": 4, "medium": "ink", "color": "#b39a73"},
            ctx,
        )
        art = drawing.image.copy()
        painted = image.copy()
        opacity = smooth((p - 0.43) / 0.57)
        painted.putalpha(painted.getchannel("A").point(lambda n: round(n * opacity)))
        art.alpha_composite(painted)
        return replace(stamp, image=art)
    if mode == "halftone":
        return halftone_reveal(
            stamp, p, {"spacing": max(9, image.height / 10), "direction": "down"}, ctx
        )
    if mode == "mask":
        return replace(
            stamp,
            image=mask_image(image, wipe(image, p, {"intensity": 0.17, "feather": 1})),
        )
    if mode == "under":
        under = wipe(image, p, {"shape": "ripped", "direction": "left", "feather": 1})
        return replace(stamp, image=mask_image(image, under))
    if mode == "tear" and p < 1:
        lid = Image.new("RGBA", image.size, "#dbbb88")
        lid.putalpha(image.getchannel("A"))
        tearing = paper_tear(Pose(lid, 0, 0), unit(p * 1.11), {"intensity": 1.26}, ctx)
        art = image.copy()
        x = round((art.width - tearing.image.width) / 2 + tearing.origin[0])
        y = round((art.height - tearing.image.height) / 2 + tearing.origin[1])
        if tearing.opacity:
            art.alpha_composite(tearing.image, (x, y))
        return replace(stamp, image=art)
    if mode in {"drop", "tear"}:
        return stamp
    raise ValueError(f"Unknown fragment entrance {mode!r}")


def assemble_fragments(pose, p, args, ctx):
    original = pose.image
    w, h = original.size
    if p >= 0.9999 and args.get("final", "original") == "original":
        return pose
    pad = math.ceil(max(w, h) * 0.55)
    canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad))
    stamps = []
    for art, x, y, mode, start, span, angle, (dx, dy), row in pieces_for(
        original, args, ctx
    ):
        q = unit((p - start) / span)
        if q <= 0:
            continue
        travel = 1 - smooth(q)
        elasticity = unit(float(row.get("elasticity", args.get("elasticity", 0.18))))
        rebound = math.sin(math.pi * unit((q - 0.75) / 0.25)) * (1 - q) * elasticity
        dx, dy = dx * (travel - rebound), dy * (travel - rebound)
        if row.get("trajectory"):
            controls = tuple(tuple(v) for v in row["trajectory"])
            (tx, ty), _ = sample_path((), controls, smooth(q))
            dx, dy = tx * w, ty * h
        if mode == "drop":
            dy += -max(w, h) * 0.21 * (1 - q * q)
        if mode == "under":
            dx += -0.28 * w * travel
        strength = float(row.get("shadow", args.get("shadow", 0.29))) * (
            1 - smooth((q - 0.80) / 0.20)
        )
        stamp = Pose(
            art,
            x + pad + dx,
            y + pad + dy,
            scale=float(row.get("scale", 1)),
            angle=angle * (travel - rebound),
            opacity=smooth(q / 0.19),
            shadow=strength,
            lift=80 * travel,
        )
        natural_depth = start - 1 if mode == "under" else start
        stamps.append(
            (
                float(row.get("z", natural_depth)) + travel * 0.13,
                appearance(stamp, mode, q, ctx),
            )
        )
    for _, stamp in sorted(stamps, key=lambda entry: entry[0]):
        paint(canvas, stamp, Camera(), 1)
    if p > 0.94 and args.get("final", "original") == "original":
        full = Image.new("RGBA", canvas.size)
        full.alpha_composite(original, (pad, pad))
        canvas = Image.blend(
            canvas.convert("RGBa"), full.convert("RGBa"), smooth((p - 0.94) / 0.06)
        ).convert("RGBA")
    return replace(pose, image=canvas)
