"""Rigid image joints with hierarchical transforms and bounded angular tracks."""

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
from PIL import Image

from .core import EASINGS, unit


def rotation_about(pivot, angle):
    x, y = pivot
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [cosine, sine, x - cosine * x - sine * y],
            [-sine, cosine, y + sine * x - cosine * y],
            [0, 0, 1],
        ],
        dtype=float,
    )


def joint_angle(part, phase):
    lo, hi = map(float, part.get("limits", [-20, 20]))
    if lo > hi:
        raise ValueError(f"Invalid joint limits for {part['name']}")
    keys = part.get("keys")
    if keys:
        for earlier, later in pairwise(keys):
            if later[0] <= earlier[0]:
                raise ValueError(f"Joint keys must increase for {part['name']}")
        high = int(np.searchsorted([cell[0] for cell in keys], phase, side="right"))
        if high == 0:
            angle = keys[0][1]
        elif high == len(keys):
            angle = keys[-1][1]
        else:
            t0, a = keys[high - 1][:2]
            t1, b = keys[high][:2]
            ease = EASINGS[keys[high][2] if len(keys[high]) > 2 else "smooth"]
            angle = a + (b - a) * ease(unit((phase - t0) / (t1 - t0)))
    else:
        phase_offset = float(part.get("phase", 0))
        angle = float(part.get("angle", 8)) * math.sin(
            math.tau * (phase * float(part.get("cycles", 1)) + phase_offset)
        )
    return min(hi, max(lo, float(angle)))


def joint_frames(parts, width, height, p):
    transforms = {}
    for part in parts:
        name, parent = part["name"], part.get("parent")
        if name in transforms:
            raise ValueError(f"Duplicate joint {name!r}")
        if parent and parent not in transforms:
            raise ValueError(f"Joint {name!r} must follow its parent {parent!r}")
        x, y = part["pivot"]
        angle = math.radians(joint_angle(part, p))
        local = rotation_about((x * width, y * height), angle)
        transforms[name] = transforms[parent] @ local if parent else local
    return transforms


def stamp_affine(canvas, image, matrix):
    w, h = image.size
    corners = np.array(((0, 0, 1), (w, 0, 1), (0, h, 1), (w, h, 1)), dtype=float)
    transformed = (matrix @ corners.T).T[:, :2]
    left, top = np.maximum((0, 0), np.floor(transformed.min(axis=0))).astype(int)
    right, bottom = np.minimum(canvas.size, np.ceil(transformed.max(axis=0))).astype(
        int
    )
    if right <= left or bottom <= top:
        return
    reverse = np.linalg.inv(matrix)
    reverse[:, 2] += reverse[:, 0] * left + reverse[:, 1] * top
    art = image.transform(
        (right - left, bottom - top),
        Image.Transform.AFFINE,
        reverse[:2].ravel(),
        Image.Resampling.BICUBIC,
    )
    canvas.alpha_composite(art, (int(left), int(top)))


def render_rig(pose, p, args, ctx):
    parts = args["rig"]
    result = pose.image.copy()
    w, h = result.size
    transforms = joint_frames(parts, w, h, p)
    for part in sorted(parts, key=lambda row: row.get("z", 0)):
        image = ctx.assets[part["asset"]]
        x, y = part.get("origin", (0, 0))
        place = np.array([[1.0, 0.0, x * w], [0.0, 1.0, y * h], [0.0, 0.0, 1.0]])
        stamp_affine(result, image, transforms[part["name"]] @ place)
    return replace(pose, image=result)
