"""Registered non-portrait contour morphs that also transport the texture."""

from dataclasses import replace

import numpy as np
from PIL import Image, ImageOps

from .core import register
from .geometry import mask_image
from .marks import path_matte
from .vectors import arc_lengths, path_points


def match_contours(path, count):
    points = np.asarray(path, dtype=float)
    if len(points) < 3:
        raise ValueError("A morph needs at least three contour points")
    if not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[0]])
    distance = np.r_[0.0, np.cumsum(arc_lengths(points))]
    if distance[-1] < 1e-4:
        raise ValueError("Degenerate morph contour")
    phase = np.arange(count) / count
    return np.stack(
        [np.interp(phase, distance / distance[-1], axis) for axis in points.T], axis=1
    )


@register("object_morph")
def object_morph(pose, p, args, ctx):
    from .cutout import warp_triangles

    if args.get("subject", "object") != "object":
        raise ValueError("Object morph is for non-portrait objects")
    if ctx.refined:
        from .verified_morph import morph

        return morph(pose, p, args, ctx)
    if p <= 0:
        return pose
    before = pose.image
    after = ImageOps.fit(
        ctx.assets[args["asset"]], before.size, Image.Resampling.LANCZOS
    )
    if p >= 1:
        return replace(pose, image=after)
    w, h = before.size
    initial_paths = path_points(
        ctx, args, plural="from_paths", single="from_path", vector="from_svg"
    )
    final_paths = path_points(
        ctx, args, plural="to_paths", single="to_path", vector="to_svg"
    )
    if len(initial_paths) != 1 or len(final_paths) != 1:
        raise ValueError("Specify one contour for each morph endpoint")
    sample_count = min(64, max(8, int(args.get("samples", 24))))
    left = match_contours(initial_paths[0], sample_count)
    right = match_contours(final_paths[0], sample_count)
    center_l = args.get("from_anchor", left.mean(0))
    center_r = args.get("to_anchor", right.mean(0))
    left = np.vstack([left, center_l]) * (w, h)
    right = np.vstack([right, center_r]) * (w, h)
    target = left + (right - left) * p
    tris = [(i, (i + 1) % sample_count, sample_count) for i in range(sample_count)]
    before = warp_triangles(before, left, target, tris)
    after = warp_triangles(after, right, target, tris)
    art = Image.blend(before.convert("RGBa"), after.convert("RGBa"), p).convert("RGBA")
    ring = tuple(tuple(point) for point in (target[:-1] / (w, h)))
    return replace(pose, image=mask_image(art, path_matte(art.size, (ring,))))
