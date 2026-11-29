"""Vector trajectories with arc-length timing, holds, and tangent orientation."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .core import register, smooth, unit
from .vectors import bezier_points, path_points


@lru_cache(maxsize=48)
def curve_table(curves, polyline):
    points = bezier_points(curves, 40) if curves else np.asarray(polyline, dtype=float)
    if len(points) < 2:
        raise ValueError("Motion path needs at least two distinct points")
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distance[-1] < 1e-4:
        raise ValueError("Motion path must have nonzero length")
    keep = np.r_[True, np.diff(distance) > 1e-6]
    return points[keep], distance[keep] / distance[-1]


def with_holds(progress, holds):
    stops = sorted(
        (unit(float(marker["at"])), max(0.0, float(marker["hold"]))) for marker in holds
    )
    idle = sum(length for _, length in stops)
    if idle >= 1:
        raise ValueError("Path holds together must occupy less than 100% of the cue")
    past = 0.0
    for at, hold in stops:
        arrival = (1 - idle) * at + past
        if progress < arrival:
            break
        if progress <= arrival + hold:
            return at
        past += hold
    return unit((progress - past) / (1 - idle))


def sample_path(curves, points, progress):
    vertices, clock = curve_table(curves, points)
    index = int(
        np.clip(np.searchsorted(clock, progress, side="right"), 1, len(clock) - 1)
    )
    a, b = vertices[index - 1 : index + 1]
    p = (unit(progress) - clock[index - 1]) / (clock[index] - clock[index - 1])
    return a + (b - a) * p, b - a


@register("motion_path")
def motion_path(pose, p, args, ctx):
    if args.get("speed_profile"):
        profile = args["speed_profile"]
        p = unit(
            float(
                np.interp(p, [row[0] for row in profile], [row[1] for row in profile])
            )
        )
    holds = args.get("stops", [])
    p = with_holds(p, holds)
    elasticity = unit(float(args.get("elasticity", 0)))
    spring_start = max(
        0.70, max((unit(float(stop["at"])) for stop in holds), default=0)
    )
    if elasticity and p > spring_start:
        tail = unit((p - spring_start) / (1 - spring_start))
        p = unit(p + elasticity * 0.074 * math.sin(math.tau * tail) * (1 - tail) ** 1.2)
    curves = tuple(
        tuple(tuple(point) for point in curve) for curve in args.get("beziers", [])
    )
    vectors = path_points(ctx, args)
    if "svg" in args and len(vectors) != 1:
        raise ValueError(
            "A motion path SVG must contain exactly one continuous contour"
        )
    points = vectors[0] if vectors else ((0.0, 0.0), (180.0, -62.0))
    if "svg" in args:
        w, h = args.get("extent", (300, 220))
        points = tuple(
            (w * (x - points[0][0]), h * (y - points[0][1])) for x, y in points
        )
    (x, y), (dx, dy) = sample_path(curves, points, p)
    angle = (
        float(args.get("angle_offset", 0))
        + float(args.get("rotation_cycles", 0)) * 360 * p
    )
    if args.get("orient", False):
        angle -= math.degrees(math.atan2(dy, dx))
    scale = 1 + float(args.get("zoom", 0)) * smooth(p)
    return replace(
        pose,
        x=pose.x + float(x),
        y=pose.y + float(y),
        angle=pose.angle + angle,
        scale=pose.scale * max(0.02, scale),
    )
