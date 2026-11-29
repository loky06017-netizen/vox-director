"""Rigid pose alternatives, planted anchors and local quality checks."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageChops

from .contracts import choice, finite, unknown
from .core import EASINGS, smooth
from .rig import joint_angle, rotation_about, stamp_affine

PART_FIELDS = "name parent asset origin pivot z angle keys phase cycles limits markers min_overlap"
KEY_FIELDS = "angle asset origin z visible"


@dataclass(frozen=True)
class RigPlan:
    rows: tuple
    times: tuple
    poses: tuple
    padding: tuple[int, int]
    base_mode: str
    pins: tuple


@dataclass(frozen=True)
class Joint:
    name: str
    art: Image.Image
    matrix: np.ndarray
    sort: float
    pivot: np.ndarray
    parent: str | None
    overlap: int


def xy(value, title):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{title}: expected two finite coordinates")
    return point


def prepare(args, ctx):
    rows = args.get("rig", [])
    if not rows:
        raise ValueError("puppet_animation: a refined rig requires at least one part")
    names = set()
    markers = set()
    for row in rows:
        unknown(row, PART_FIELDS, "rig part")
        name = row["name"]
        if name in names or row.get("parent") and row["parent"] not in names:
            raise ValueError(f"Rig part {name!r} must be unique and follow its parent")
        names.add(name)
        if row["asset"] not in ctx.assets:
            raise ValueError(f"Unknown rig asset {row['asset']!r}")
        xy(row["pivot"], name + ".pivot")
        xy(row.get("origin", (0, 0)), name + ".origin")
        joint_angle(row, 0)
        for marker, point in row.get("markers", {}).items():
            if marker in markers:
                raise ValueError(f"Duplicate rig marker {marker!r}")
            markers.add(marker)
            xy(point, marker)
    tsv = []
    poses = []
    for key in args.get("poses", []):
        unknown(key, "at parts ease", "rig pose")
        phase = finite(key["at"], "pose.at", minimum=0, maximum=1)
        if tsv and phase <= tsv[-1]:
            raise ValueError("Rig poses must be strictly time-ordered")
        choice(key, "ease", set(EASINGS), "rig pose")
        state = {n: dict(v) for n, v in poses[-1][0].items()} if poses else {}
        for name, properties in key["parts"].items():
            if name not in names:
                raise ValueError(f"Unknown keyed joint {name!r}")
            unknown(properties, KEY_FIELDS, "keyed joint")
            if "asset" in properties and properties["asset"] not in ctx.assets:
                raise ValueError(f"Unknown alternate rig asset {properties['asset']!r}")
            if "origin" in properties:
                xy(properties["origin"], f"{name}.origin")
            if "angle" in properties:
                finite(properties["angle"], f"{name}.angle")
            state.setdefault(name, {}).update(properties)
        tsv.append(phase)
        poses.append((state, key.get("ease", "smooth")))
    pad = args.get("padding", [0, 0])
    if not isinstance(pad, (list, tuple)) or len(pad) != 2:
        raise ValueError("puppet_animation.padding must be [extra_x,extra_y]")
    padding = tuple(
        int(finite(x, "puppet_animation.padding", minimum=0, maximum=1500)) for x in pad
    )
    choice(args, "base_mode", {"replace", "overlay"}, "puppet_animation")
    pins = sorted(args.get("pins", []), key=lambda item: item.get("start", 0))
    last = -1
    for pin in pins:
        unknown(pin, "marker target start end fade", "rig pin")
        if pin["marker"] not in markers:
            raise ValueError(f"Unknown pinned marker {pin['marker']!r}")
        xy(pin["target"], "rig pin target")
        begin = finite(pin.get("start", 0), "pin.start", minimum=0, maximum=1)
        till = finite(pin.get("end", 1), "pin.end", minimum=0, maximum=1)
        if till <= begin or begin < last:
            raise ValueError("Pin windows must be ordered, positive and disjoint")
        last = till
        finite(pin.get("fade", 0), "pin.fade", minimum=0, maximum=(till - begin) / 2)
    return RigPlan(
        tuple(rows),
        tuple(tsv),
        tuple(poses),
        padding,
        args.get("base_mode", "replace"),
        tuple(pins),
    )


def plan(args, ctx):
    key = ("rig-plan", json.dumps(args, sort_keys=True))
    return ctx.remember(key, lambda: prepare(args, ctx))


def pose_keys(rig, p):
    i = bisect_right(rig.times, p)
    left = rig.poses[i - 1][0] if i else {}
    if not i or i == len(rig.times):
        return left, {}, 0
    right, ease = rig.poses[i]
    first, last = rig.times[i - 1 : i + 1]
    return left, right, EASINGS[ease]((p - first) / (last - first))


def translation(offset):
    mat = np.identity(3)
    mat[:2, 2] = offset
    return mat


def joint_state(rig, size, p, ctx):
    start, end, amount = pose_keys(rig, p)
    transforms = {}
    joints = []
    markers = {}
    for row in rig.rows:
        name, parent = row["name"], row.get("parent")
        now = start.get(name, {})
        later = end.get(name, now)
        default = joint_angle(row, p) if "keys" in row or "angle" in row else 0
        a = now.get("angle", default)
        b = later.get("angle", a)
        lower, upper = row.get("limits", [-20, 20])
        angle = min(upper, max(lower, a + (b - a) * amount))
        pivot = xy(row["pivot"], name + ".pivot") * size
        local = rotation_about(pivot, math.radians(angle))
        joint = transforms[parent] @ local if parent else local
        transforms[name] = joint
        for marker, point in row.get("markers", {}).items():
            markers[marker] = (joint @ np.r_[xy(point, marker) * size, 1])[:2]
        if now.get("visible", True):
            art = ctx.assets[now.get("asset", row["asset"])]
            shift = (
                xy(now.get("origin", row.get("origin", (0, 0))), name + ".origin")
                * size
            )
            joints.append(
                Joint(
                    name,
                    art,
                    joint @ translation(shift),
                    float(now.get("z", row.get("z", 0))),
                    (joint @ np.r_[pivot, 1])[:2],
                    parent,
                    int(row.get("min_overlap", 0)),
                )
            )
    shift = np.zeros(2)
    for pin in rig.pins:
        a, b = pin.get("start", 0), pin.get("end", 1)
        if a <= p <= b:
            fade = pin.get("fade", 0)
            weight = smooth(min((p - a) / fade, (b - p) / fade)) if fade else 1
            shift = (
                xy(pin["target"], "pin.target") * size - markers[pin["marker"]]
            ) * weight
            break
    return joints, markers, shift


def stamped_bounds(joint):
    left, top, right, bottom = joint.art.getchannel("A").getbbox() or (0, 0, 0, 0)
    corners = np.array(
        ((left, top, 1), (right, top, 1), (right, bottom, 1), (left, bottom, 1))
    )
    return (joint.matrix @ corners.T).T[:, :2]


def inspect(pose, p, args, ctx, *, check_seams=False):
    rig = plan(args, ctx)
    size = np.asarray(pose.image.size)
    pad = np.asarray(rig.padding)
    joints, markers, shift = joint_state(rig, size, p, ctx)
    canvas_size = tuple(size + 2 * pad)
    anchor_map = {
        name: tuple(point + shift - size / 2) for name, point in markers.items()
    }
    masks = {}
    for index, joint in enumerate(joints):
        full = replace(
            joint,
            matrix=translation(shift + pad) @ joint.matrix,
            pivot=joint.pivot + shift + pad,
        )
        joints[index] = full
        box = stamped_bounds(full)
        if np.any(box.min(0) < -0.5) or np.any(
            box.max(0) > np.asarray(canvas_size) + 0.5
        ):
            raise ValueError(
                f"Rig joint {joint.name!r} is clipped at pose {p:.3f}. Add padding or re-register the part."
            )
        if check_seams and any(row.get("min_overlap", 0) for row in rig.rows):
            tile = Image.new("RGBA", canvas_size)
            stamp_affine(tile, full.art, full.matrix)
            masks[joint.name] = tile.getchannel("A")
    if masks:
        for joint in joints:
            if joint.overlap and joint.parent:
                if joint.parent not in masks:
                    raise ValueError(
                        f"Rig joint {joint.name!r} needs a visible parent to overlap."
                    )
                x, y = joint.pivot
                box = (round(x) - 20, round(y) - 20, round(x) + 20, round(y) + 20)
                parent = masks[joint.parent].crop(box)
                child = masks[joint.name].crop(box)
                intersection = np.count_nonzero(
                    np.asarray(ImageChops.darker(parent, child)) >= 128
                )
                if intersection < joint.overlap:
                    raise ValueError(
                        f"Rig joint {joint.name!r} overlap {intersection} < {joint.overlap} at {p:.3f}"
                    )
    return rig, joints, canvas_size, anchor_map


def render(pose, p, args, ctx):
    rig, joints, canvas_size, markers = inspect(pose, p, args, ctx, check_seams=True)
    result = Image.new("RGBA", canvas_size)
    if rig.base_mode == "overlay":
        result.alpha_composite(pose.image, rig.padding)
    for joint in sorted(joints, key=lambda item: item.sort):
        stamp_affine(result, joint.art, joint.matrix)
    return replace(pose, image=result, anchors=markers)
