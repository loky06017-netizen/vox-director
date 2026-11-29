"""Check authored references and nested settings before opening an encoder."""

from .contracts import KEYS, choice, finite, unknown

MATTE_FIELDS = KEYS["dynamic_mask"].replace(" masks", "")


def verify_masks(options, ctx):
    from .vectors import path_points

    masks = options.get("masks", [options])
    if not isinstance(masks, list) or not masks:
        raise ValueError("dynamic_mask.masks must be a non-empty list")
    for mask in masks:
        unknown(mask, MATTE_FIELDS, "dynamic mask")
        choice(
            mask,
            "shape",
            {"ellipse", "rect", "paper", "torn", "curve", "svg"},
            "dynamic mask",
        )
        choice(mask, "combine", {"union", "intersect", "subtract"}, "dynamic mask")
        choice(mask, "operation", {"move", "grow"}, "dynamic mask")
        if mask.get("shape") in {"curve", "svg"} and not path_points(ctx, mask):
            raise ValueError("An SVG/curve mask requires a path")
        for key in ("duration", "scale", "feather"):
            if key in mask:
                finite(mask[key], f"dynamic_mask.{key}", minimum=0)


def check_layer(pose, cues, ctx):
    from .drawing import check_groups
    from .piece_layout import check_pieces
    from .pose_rig import plan
    from .verified_morph import verified_mesh

    for cue in cues:
        effect, options = cue.effect.name, cue.options
        for key in ("asset", "texture_asset", "drawing", "fill_asset"):
            if key in options and options[key] not in ctx.assets:
                raise ValueError(f"{effect}: unknown asset {options[key]!r}")
        for key, value in options.items():
            if (key == "svg" or key.endswith("_svg")) and value not in ctx.vectors:
                raise ValueError(f"{effect}: unknown SVG {value!r}")
        if effect == "object_morph":
            verified_mesh(pose, options, ctx)
        elif effect == "puppet_animation":
            plan(options, ctx)
        elif effect == "paper_fragment_assembly" and "pieces" in options:
            check_pieces(options, ctx)
        elif effect == "hand_draw_animation":
            check_groups(options, ctx)
        elif effect == "dynamic_mask":
            verify_masks(options, ctx)
        elif effect == "brush_reveal":
            check_brush(options)


def check_brush(options):
    rows = options.get("strokes", 5)
    if isinstance(rows, int) and not isinstance(rows, bool) and 1 <= rows <= 16:
        return
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            "brush_reveal.strokes needs 1–16 or a non-empty list of authored strokes"
        )
    for i, row in enumerate(rows):
        title = f"brush_reveal.strokes[{i}]"
        if ("path" in row) == ("beziers" in row):
            raise ValueError(f"{title}: choose one path or beziers")
        for key in ("flow", "dry", "start"):
            if key in row:
                finite(row[key], f"{title}.{key}", minimum=0, maximum=1)
        for key in ("width", "duration", "aspect"):
            if key in row and not finite(row[key], f"{title}.{key}", minimum=0):
                raise ValueError(f"{title}.{key} must be positive")
        if "pressure" in row:
            if not isinstance(row["pressure"], list) or not row["pressure"]:
                raise ValueError(f"{title}.pressure must be a non-empty list")
            for value in row["pressure"]:
                finite(value, f"{title}.pressure", minimum=0, maximum=3)
