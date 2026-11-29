"""Registration and continuous orientation checks for a star-shaped morph mesh."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .vectors import path_points


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def contour(paths, name):
    if len(paths) != 1:
        raise ValueError(
            f"{name} needs one closed outline. Use match_cut for multiple components or holes."
        )
    points = np.asarray(paths[0], dtype=float)
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or len(points) < 3
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"{name}: invalid contour")
    if np.allclose(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 3 or np.any(
        np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1) < 1e-7
    ):
        raise ValueError(f"{name}: repeated contour vertex")
    ends = np.roll(points, -1, axis=0)
    signed = float(cross(points, ends).sum())
    if abs(signed) < 1e-6:
        raise ValueError(f"{name}: degenerate contour")
    for i, (a, b) in enumerate(zip(points, ends, strict=True)):
        c, d = points[i + 2 :], ends[i + 2 :]
        if i == 0:
            c, d = c[:-1], d[:-1]
        a_side, b_side = cross(d - c, a - c), cross(d - c, b - c)
        c_side, d_side = cross(b - a, c - a), cross(b - a, d - a)
        if np.any((a_side * b_side < -1e-13) & (c_side * d_side < -1e-13)):
            raise ValueError(f"{name}: contour crosses itself")
    return points if signed > 0 else points[np.r_[0, np.arange(len(points) - 1, 0, -1)]]


def table(points):
    closed = np.vstack([points, points[0]])
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    return distance / distance[-1], closed


def at(table_data, phase):
    clock, vertices = table_data
    return np.stack([np.interp(phase % 1, clock, axis) for axis in vertices.T], axis=-1)


def normalize(points):
    centered = points - points.mean(0)
    return centered / max(1e-9, np.sqrt((centered**2).sum() / len(points)))


def pairing(left, right, args):
    count = max(12, min(72, int(args.get("samples", 32))))
    phases = np.arange(count) / count
    if "correspondence" in args:
        if "phase" in args:
            raise ValueError("object_morph: choose phase or correspondence")
        pairs = np.asarray(args["correspondence"], dtype=float)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or len(pairs) < 2
            or not np.isfinite(pairs).all()
            or not np.isclose(pairs[0, 0], 0)
            or not np.isclose(pairs[-1, 0], 1)
            or not np.isclose(pairs[-1, 1] - pairs[0, 1], 1)
            or np.any(np.diff(pairs, axis=0) <= 0)
        ):
            raise ValueError(
                "object_morph: correspondence needs increasing [source,target] phases spanning one turn"
            )
        unwrapped = (right[0][:-1] - pairs[0, 1]) % 1 + pairs[0, 1]
        destination_vertices = np.interp(unwrapped, pairs[:, 1], pairs[:, 0])
        knots = phases_with_vertices(phases, left[0][:-1], destination_vertices, pairs[:-1, 0])
        right_phases = np.interp(knots, pairs[:, 0], pairs[:, 1])
    else:
        if "phase" in args:
            phase = float(args["phase"]) % 1
        else:
            reference = normalize(at(left, phases))
            oriented = normalize(at(right, phases))
            distances = [
                np.square(reference - np.roll(oriented, -i, axis=0)).sum()
                for i in range(count)
            ]
            phase = float(np.argmin(distances)) / count
        destination_vertices = (right[0][:-1] - phase) % 1
        knots = phases_with_vertices(phases, left[0][:-1], destination_vertices)
        right_phases = knots + phase
    return at(left, knots), at(right, right_phases)


def phases_with_vertices(samples, left, right, extra=()):
    """Keep corner landmarks and drop subpixel slivers between nearly equal knots."""
    required = sorted({0.0, *left, *right, *extra})
    eps=0.00035
    result = []
    for point in required:
        if point < 1 - eps and (not result or point - result[-1] >= eps):
            result.append(float(point))
    result.extend(float(p) for p in samples if min(abs(np.asarray(result)-p))>=eps)
    return np.asarray(sorted(result))


def triangle_areas(rim, anchor):
    return cross(rim - anchor, np.roll(rim, -1, axis=0) - anchor)


def minimum_signed_area(left, right, left_center, right_center):
    start = triangle_areas(left, left_center)
    end = triangle_areas(right, right_center)
    half = triangle_areas((left + right) / 2, (left_center + right_center) / 2)
    a = 2 * (start + end - 2 * half)
    b = end - start - a
    vertex = np.divide(-b, 2 * a, out=np.zeros_like(a), where=a > 1e-10)
    inside = (a > 1e-10) & (vertex > 0) & (vertex < 1)
    minima = np.minimum(start, end)
    minima[inside] = start[inside] + vertex[inside] * (
        b[inside] + a[inside] * vertex[inside]
    )
    return minima


@dataclass(frozen=True)
class Mesh:
    before: np.ndarray
    after: np.ndarray
    destination: Image.Image
    area: float


def registered_alpha(image, ring, name):
    shape = Image.new("L", image.size)
    ImageDraw.Draw(shape).polygon(list(map(tuple, ring)), fill=255)
    original = np.asarray(image.getchannel("A"))
    outer = np.asarray(shape.filter(ImageFilter.MaxFilter(9)))
    inner = np.asarray(shape.filter(ImageFilter.MinFilter(9)))
    if np.any((original >= 128) & (outer == 0)) or np.any(
        (original == 0) & (inner == 255)
    ):
        raise ValueError(
            f"{name}: RGBA is not registered to the outline (four pixel edge tolerance)"
        )


def prepare(pose, args, ctx):
    before = pose.image
    after = ctx.assets[args["asset"]]
    if before.size != after.size:
        raise ValueError("object_morph: source and target must share an RGBA canvas")
    l = contour(
        path_points(
            ctx, args, plural="from_paths", single="from_path", vector="from_svg"
        ),
        "Source",
    )
    r = contour(
        path_points(ctx, args, plural="to_paths", single="to_path", vector="to_svg"),
        "Target",
    )
    l, r = pairing(table(l), table(r), args)
    cl = np.asarray(args.get("from_anchor", l.mean(0)), dtype=float)
    cr = np.asarray(args.get("to_anchor", r.mean(0)), dtype=float)
    if cl.shape != (2,) or cr.shape != (2,) or not np.isfinite([cl, cr]).all():
        raise ValueError("object_morph: anchors need two finite normalized coordinates")
    minimum = float(minimum_signed_area(l, r, cl, cr).min())
    if minimum <= 1e-6:
        raise ValueError(
            "object_morph: fold or degeneration inside the interpolation. Supply star-shaped outlines and compatible anchors, or use match_cut."
        )
    w, h = before.size
    start = np.vstack([l, cl]) * (w, h)
    end = np.vstack([r, cr]) * (w, h)
    registered_alpha(before, start[:-1], "Source")
    registered_alpha(after, end[:-1], "Target")
    return before, Mesh(start, end, after, minimum * w * h / 2)


def verified_mesh(pose, args, ctx):
    key = ("morph-mesh", id(pose.image), json.dumps(args, sort_keys=True))
    return ctx.remember(key, lambda: prepare(pose, args, ctx))[1]


def transport(image, points, target):
    result = Image.new("RGBA", image.size)
    count = len(points) - 1
    for i in range(count):
        index = [i, (i + 1) % count, count]
        pair = target[index]
        l, t = np.floor(pair.min(axis=0)).astype(int)
        r, b = np.ceil(pair.max(axis=0)).astype(int) + 1
        local = pair - (l, t)
        coefficients = np.linalg.solve(
            np.column_stack([local, np.ones(3)]), points[index]
        ).T.ravel()
        patch = image.transform(
            (r - l, b - t),
            Image.Transform.AFFINE,
            coefficients,
            Image.Resampling.BICUBIC,
        )
        mask = Image.new("L", patch.size)
        ImageDraw.Draw(mask).polygon(list(map(tuple, local)), fill=255)
        result.paste(patch, (int(l), int(t)), mask)
    return result


def morph(pose, p, args, ctx):
    mesh = verified_mesh(pose, args, ctx)
    if p <= 0:
        return pose
    if p >= 1:
        return replace(pose, image=mesh.destination)
    target = mesh.before + p * (mesh.after - mesh.before)
    a = transport(pose.image, mesh.before, target)
    b = transport(mesh.destination, mesh.after, target)
    return replace(
        pose, image=Image.blend(a.convert("RGBa"), b.convert("RGBa"), p).convert("RGBA")
    )
