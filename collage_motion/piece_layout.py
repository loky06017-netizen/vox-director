"""Independent, registered pieces with explicitly composited occluders and exits."""

from __future__ import annotations

import json
from dataclasses import replace

from PIL import Image

from .assembly import appearance
from .contracts import choice, finite, unknown
from .core import Camera, Pose, paint, smooth, unit
from .geometry import mask_image
from .mattes import directional_wipe
from .trajectory import sample_path

ENTRANCES = {
    "still",
    "unfold",
    "flip",
    "drop",
    "stroke",
    "halftone",
    "mask",
    "under",
    "tear",
}
EXITS = {"under", "slide", "tear", "fold", "roll", "mask"}
MOVE_FIELDS = "kind start duration offset path angle occluder shadow"


def check_motion(row, modes, label):
    unknown(row, MOVE_FIELDS, label)
    choice(row, "kind", modes, label)
    finite(row.get("start", 0), f"{label}.start", minimum=0, maximum=1)
    if not finite(row.get("duration", 1), f"{label}.duration", minimum=0):
        raise ValueError(f"{label}.duration must be positive")
    if row.get("kind") == "under" and not row.get("occluder"):
        raise ValueError(f"{label}: under requires a named opaque occluder")
    if "occluder" in row and row.get("kind") != "under":
        raise ValueError(f"{label}: occluder only applies to under")


def check_pieces(args, ctx):
    pieces = args.get("pieces")
    if not isinstance(pieces, list) or not pieces:
        raise ValueError("Independent assembly needs at least one piece")
    names = {}
    for row in pieces:
        unknown(
            row,
            "id asset position width z angle shadow entrance exit",
            "assembly piece",
        )
        if row["id"] in names:
            raise ValueError(f"Duplicate piece {row['id']!r}")
        names[row["id"]] = row
        if row["asset"] not in ctx.assets:
            raise ValueError(f"Unknown piece asset {row['asset']!r}")
        x, y = row["position"]
        finite(x, "piece.position.x")
        finite(y, "piece.position.y")
        if not finite(row["width"], "piece.width", minimum=0, maximum=3):
            raise ValueError("piece.width must be positive")
    for row in pieces:
        for cue, modes in (("entrance", ENTRANCES), ("exit", EXITS)):
            if cue not in row:
                continue
            movement = row[cue]
            check_motion(movement, modes, "piece." + cue)
            if "occluder" in movement:
                upper = names.get(movement["occluder"])
                if not upper or upper.get("z", 0) <= row.get("z", 0):
                    raise ValueError("The occluder must exist above the moving piece")
                if ctx.assets[upper["asset"]].getchannel("A").getextrema()[1] < 200:
                    raise ValueError(
                        "An under entrance needs an opaque area on the occluder"
                    )
    return sorted(pieces, key=lambda row: row.get("z", 0))


def motion_progress(p, row):
    return unit((p - float(row.get("start", 0))) / float(row.get("duration", 1)))


def offset_for(motion, p, dimensions, then):

    if "path" in motion:
        path = tuple(tuple(x) for x in motion["path"])
        offset, _ = sample_path((), path, smooth(p))
        return offset * dimensions
    dx, dy = motion.get("offset", (-0.29, 0.07) if not then else (0.39, 0.15))
    t = smooth(p)
    if not then:
        t = 1 - t
    return (dx * dimensions[0] * t, dy * dimensions[1] * t)


def enter_piece(stamp, kind, t, ctx):
    if kind in {"still", "under", "drop"}:
        return stamp
    return appearance(stamp, kind, t, ctx)


def leave_piece(stamp, kind, t, ctx):
    from .paper import paper_fold, paper_roll, paper_tear

    if kind == "tear":
        return paper_tear(stamp, t, {"direction": "up", "intensity": 1.1}, ctx)
    if kind == "fold":
        return paper_fold(
            stamp, t, {"direction": "left", "hinge": 0.46, "intensity": 152}, ctx
        )
    if kind == "roll":
        return paper_roll(stamp, 1 - t, {"direction": "left", "radius": 0.068}, ctx)
    if kind == "mask":
        matte = directional_wipe(
            stamp.image.size, 1 - t, {"shape": "iris", "feather": 2}, ctx.seed
        )
        return replace(stamp, image=mask_image(stamp.image, matte))
    return stamp


def layout(pose, p, args, ctx):
    size = pose.image.size
    canvas = Image.new("RGBA", size)
    key = ("piece-layout", json.dumps(args, sort_keys=True))
    ordered = ctx.remember(key, lambda: check_pieces(args, ctx))
    for item in ordered:
        entrance = item.get("entrance", {"kind": "still"})
        exit_ = item.get("exit")
        kind = entrance["kind"]
        q = 1 if kind == "still" else motion_progress(p, entrance)
        departing = motion_progress(p, exit_) if exit_ else 0
        if q <= 0 or departing >= 1:
            continue
        image = ctx.assets[item["asset"]]
        x, y = item["position"]
        dx, dy = (0, 0) if kind == "still" else offset_for(entrance, q, size, False)
        lift = 0
        if kind == "drop":
            dy -= size[1] * 0.28 * (1 - q * q)
            lift = 100 * (1 - q)
        if departing:
            ex, ey = (
                offset_for(exit_, departing, size, True)
                if exit_["kind"] in {"under", "slide", "fold", "roll"}
                else (0, 0)
            )
            dx, dy = dx + ex, dy + ey
        stamp = Pose(
            image,
            x * size[0] + dx,
            y * size[1] + dy,
            scale=float(item["width"]) * size[0] / image.width,
            angle=float(item.get("angle", 0))
            + float(entrance.get("angle", 0)) * (1 - q)
            + (float(exit_.get("angle", 0)) * departing if departing else 0),
            opacity=1 if kind in {"still", "under"} else smooth(q / 0.16),
            lift=lift,
            shadow=float(item.get("shadow", 0.18)),
        )
        stamp = enter_piece(stamp, kind, q, ctx) if q < 1 else stamp
        if departing:
            stamp = leave_piece(stamp, exit_["kind"], departing, ctx)
        paint(canvas, stamp, Camera(), 1)
    return replace(pose, image=canvas)
