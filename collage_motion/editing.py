"""Composition-local clocks, matched motion and explicit paper occlusion."""

from __future__ import annotations

import cmath
import math
from dataclasses import replace

from PIL import Image, ImageChops, ImageFilter

from .contracts import finite, unknown
from .core import project_layer, smooth, unit
from .mattes import directional_wipe
from .rig import normalized_offset, world_point


def pair(composition, name):
    for layer in composition.layers:
        if layer.name == name:
            return layer
    raise ValueError(f"Transition needs a named layer {name!r}")


def check_transition(source, transition, ctx):
    options = transition.cue.options
    if transition.cue.effect.name == "match_cut":
        spec = options["registration"]
        unknown(spec, "from to from_points to_points", "match_cut.registration")
        pair(source, spec["from"])
        pair(transition.destination, spec["to"])
        for field in ("from_points", "to_points"):
            a, b = spec.get(field, ((0.25, 0.5), (0.75, 0.5)))
            if len(a) != 2 or len(b) != 2 or math.dist(a, b) < 0.001:
                raise ValueError(
                    "Match cut requires two distinct XY anchors on each layer"
                )
            for point in (a, b):
                for value in point:
                    finite(value, "match cut anchor")
        if transition.cue.reverse:
            raise ValueError(
                "For a reverse cut, exchange the registered compositions and timing"
            )
        finite(options.get("hold", 0), "match_cut.hold", minimum=0)
        if finite(options.get("release", 0.65), "match_cut.release", minimum=0) == 0:
            raise ValueError("match_cut.release must be positive")
    elif options.get("cover"):
        unknown(options["cover"], "asset span thickness", "seamless_transition.cover")
        finite(options["cover"].get("span", 1.18), "cover.span", minimum=1, maximum=3)
        finite(
            options["cover"].get("thickness", 0.19),
            "cover.thickness",
            minimum=0.02,
            maximum=1,
        )
        if options.get("shape") == "iris":
            raise ValueError("A translated paper cover needs a directional mask")
        if options["cover"].get("asset") not in ctx.assets:
            raise ValueError("The transition cover must name a prepared paper asset")


def cut_time(cue, cut):
    low, high = cue.start, cue.end
    for _ in range(34):
        t = (low + high) / 2
        if cue.progress(t) < cut:
            low = t
        else:
            high = t
    return (low + high) / 2


def onscreen(pose, camera, size, factor):
    x, y, zoom, blur = project_layer(pose, camera, size, factor)
    return replace(
        pose,
        x=x / factor,
        y=y / factor,
        scale=pose.scale * zoom,
        screen_space=True,
        blur=pose.blur + blur / factor,
    )


def registered_pose(outgoing, incoming, from_points, to_points, amount):
    a, b = (
        complex(*world_point(outgoing, normalized_offset(outgoing, p)))
        for p in from_points
    )
    c, d = (
        complex(*world_point(incoming, normalized_offset(incoming, p)))
        for p in to_points
    )
    gain = (b - a) / (d - c)
    z = complex(incoming.x, incoming.y)
    destination = a + (z - c) * gain
    at = z + (destination - z) * amount
    angle = incoming.angle - math.degrees(cmath.phase(gain)) * amount
    scale = incoming.scale * (1 + (abs(gain) - 1) * amount)
    return replace(incoming, x=at.real, y=at.imag, angle=angle, scale=scale)


def motion_match(timeline, shot, t, source_time, incoming_time, cut):
    trans = shot.transition
    settings = trans.cue.options
    spec = settings["registration"]
    hold = float(settings.get("hold", 0))
    release = float(settings.get("release", 0.65))
    amount = 1 - smooth((t - cut - hold) / release)
    if amount <= 0:
        return timeline.draw_composition(trans.destination, incoming_time)
    source = shot.composition
    target = trans.destination
    old = pair(source, spec["from"]).evaluate(source_time, timeline.context)
    new = pair(target, spec["to"]).evaluate(incoming_time, timeline.context)
    dims = (timeline.width, timeline.height)
    factor = timeline.width / timeline.design_width
    outgoing = onscreen(old, timeline.camera_at(source, source_time), dims, factor)
    incoming = onscreen(new, timeline.camera_at(target, incoming_time), dims, factor)
    points = ((0.25, 0.5), (0.75, 0.5))
    fitted = registered_pose(
        outgoing,
        incoming,
        spec.get("from_points", points),
        spec.get("to_points", points),
        amount,
    )
    return timeline.draw_composition(target, incoming_time, (spec["to"], fitted))


def cover_matte(canvas, matte, p, args, ctx):
    cover = args["cover"]
    horizontal = args.get("direction", "right") in {"left", "right"}
    direction = args.get("direction", "right")
    if horizontal:
        reach, span = canvas.width, canvas.height
    else:
        reach, span = canvas.height, canvas.width
    source = ctx.assets[cover["asset"]]
    lengths = (
        round(reach * cover.get("thickness", 0.19)),
        round(span * cover.get("span", 1.18)),
    )
    source = source.resize(lengths, Image.Resampling.BICUBIC)
    shift = lengths[0] / 2 + 2
    front = (reach + 2 * shift) * p - shift
    if direction in ("left", "up"):
        front = reach - front
        source = source.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    x, y = round(front - lengths[0] / 2), round((span - lengths[1]) / 2)
    if not horizontal:
        source = source.transpose(Image.Transpose.TRANSPOSE)
        x, y = y, x
    canvas.alpha_composite(source, (x, y))
    return canvas


def paper_edge(canvas, matte, args):
    width = max(0, min(16, int(args.get("edge_width", 0))))
    if not width:
        return canvas
    front = matte.filter(ImageFilter.MaxFilter(2 * width + 1))
    band = ImageChops.subtract(front, matte)
    ink = Image.new("RGBA", canvas.size, args.get("edge_color", "#f7e5c4"))
    ink.putalpha(band)
    canvas.alpha_composite(ink)
    return canvas


def edit_frame(timeline, shot, t, p):
    transition = shot.transition
    cue = transition.cue
    settings = cue.options
    source_time = max(0, t + transition.source_offset)
    if cue.effect.name == "match_cut":
        fraction = unit(float(settings.get("cut_at", 0.5)))
        cut = cut_time(cue, fraction)
        if p + 1e-9 < fraction:
            return timeline.draw_composition(shot.composition, source_time)
        start = 0 if transition.destination_at is None else transition.destination_at
        return motion_match(
            timeline, shot, t, source_time, max(0, start + t - cut), cut
        )
    start = 0 if transition.destination_at is None else transition.destination_at
    incoming_time = max(0, start + t - cue.start)
    if p <= 0:
        return timeline.draw_composition(shot.composition, source_time)
    destination = timeline.draw_composition(transition.destination, incoming_time)
    if p >= 1:
        return destination
    original = timeline.draw_composition(shot.composition, source_time)
    matte = directional_wipe(original.size, p, settings, timeline.context.seed)
    canvas = Image.composite(destination, original, matte)
    if "cover" in settings:
        return cover_matte(canvas, matte, p, settings, timeline.context)
    return paper_edge(canvas, matte, settings)
