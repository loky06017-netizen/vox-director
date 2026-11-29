"""Parameter and channel contracts for authored refinement scenes."""

from __future__ import annotations

import math

from .catalog import GEOMETRY, MASKS

SURFACE = "direction perspective shadow back"
WIPE = "shape direction feather intensity seed center edge_color edge_width"
OUTLINE = "svg paths path detail_svg details detail"
KEYS = {
    "paper_unfold": SURFACE + " panels intensity",
    "paper_fold": SURFACE + " hinge intensity",
    "paper_roll": SURFACE + " radius",
    "paper_curl": SURFACE + " hinge intensity elasticity settle corner crease_angle",
    "page_turn": SURFACE + " intensity",
    "paper_tear": "direction fiber intensity seed",
    "paper_crumple": "back grid intensity perspective seed shadow",
    "stroke_reveal": OUTLINE
    + " color fill_asset fill_start irregularity medium pressure seed speed_variation width",
    "hand_draw_animation": OUTLINE
    + " guide_svg construction guide color hatch_color seed spacing texture_asset width groups",
    "hand_draw_reveal": "color paths seed width",
    "sketch_to_photo": WIPE + " drawing",
    "brush_reveal": "direction seed strokes finish",
    "ink_spread": "anisotropy color density mode roughness seed softness sources",
    "halftone_reveal": "direction spacing step",
    "dynamic_mask": "center feather offset operation radii radius scale seed shape combine duration masks start svg path paths",
    "paper_fragment_assembly": "entrances fragments grid intensity seed elasticity final shadow stagger pieces",
    "puppet_animation": "parts rig poses padding base_mode pins",
    "object_morph": (
        "asset from_anchor to_anchor samples subject from_svg from_paths from_path "
        "to_svg to_paths to_path phase correspondence"
    ),
    "stop_motion": "fps jitter rotation seed tracks effects ramp holds",
    "kinetic_typography": "baseline color fill font mode paper seed size text groups",
    "motion_path": "angle_offset beziers elasticity extent orient rotation_cycles speed_profile stops zoom svg path paths",
    "multi_layer_parallax": "arc offset perspective zoom target subpixel",
    "rack_focus": "aperture depths max_blur return",
    "match_cut": "asset cut_at register from_subject to_subject hold registration release",
    "seamless_transition": WIPE + " asset cover",
    "cutout_drop": "angle height shadow",
    "cutout_flip": "back direction protect_portrait",
    "cutout_slide": "angle elasticity offset trajectory",
    "collage_assembly": "count distance entrance order stagger",
    "photo_morph": "asset from_points to_points triangles protect_portrait",
    "cutout_shadow": "height strength travel",
    "ink_reveal": "seed softness",
    "erase_reveal": "seed",
    "mask_reveal": WIPE,
    "camera_pan": "offset target subpixel",
    "camera_push_in": "zoom target subpixel",
    "camera_pull_out": "zoom target subpixel",
    "camera_orbit": "degrees radius",
}
ORDER = {
    "clock": 0,
    "geometry": 1,
    "position": 2,
    "scale": 3,
    "rotation": 4,
    "mask": 5,
    "opacity": 6,
    "style": 7,
    "camera": 8,
}
POSITION = {"motion_path", "cutout_drop", "cutout_slide", "collage_assembly"}
# These operations replace a raster and should precede downstream transforms.
GEOMETRY_WRITERS = GEOMETRY | {
    "stroke_reveal",
    "hand_draw_animation",
    "hand_draw_reveal",
    "kinetic_typography",
}
DIRECTIONS = {"right", "left", "up", "down"}


def channel_for(effect, target):
    if target == "camera":
        return "camera"
    if effect == "stop_motion":
        return "clock"
    if effect in GEOMETRY_WRITERS:
        return "geometry"
    if effect in MASKS:
        return "mask"
    if effect in POSITION:
        return "position"
    return "style"


def unknown(mapping, allowed, label):
    if not isinstance(mapping, dict):
        raise ValueError(f"{label}: expected an object")  # noqa: TRY004
    extra = set(mapping) - set(allowed.split())
    if extra:
        raise ValueError(f"{label}: unknown parameter(s) {', '.join(sorted(extra))}")


def finite(value, name, *, minimum=None, maximum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (minimum is not None and value < minimum)
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"{name}: invalid numeric value {value!r}")
    return float(value)


def choice(mapping, key, allowed, label):
    if key in mapping and (
        not isinstance(mapping[key], str) or mapping[key] not in allowed
    ):
        raise ValueError(f"{label}.{key}: expected one of {', '.join(sorted(allowed))}")


def normalize(effect, arguments, *, composition=False):
    if effect not in KEYS:
        raise ValueError(f"{effect}: no parameter contract for refined scenes")
    unknown(arguments, KEYS[effect], effect)
    params = dict(arguments)
    if effect == "halftone_reveal":
        if "step" in params:
            step = params.pop("step")
            if "spacing" in params and params["spacing"] != step:
                raise ValueError("halftone_reveal: step and spacing disagree")
            params["spacing"] = step
        if "spacing" in params:
            finite(params["spacing"], "halftone_reveal.spacing", minimum=5, maximum=160)
    choice(params, "direction", DIRECTIONS, effect)
    if any(key in params for key in ("edge_color", "edge_width")) and not composition:
        raise ValueError(f"{effect}: a fiber edge requires a composition transition")
    if "cover" in params and any(key in params for key in ("edge_color", "edge_width")):
        raise ValueError(f"{effect}: a paper cover supplies its own edge")
    if effect in {"seamless_transition", "sketch_to_photo", "mask_reveal"}:
        choice(
            params, "shape", {"linear", "ripped", "torn", "diagonal", "iris"}, effect
        )
        shape = params.get("shape", "ripped")
        if shape == "iris" and "direction" in params:
            raise ValueError(f"{effect}: an iris has a center rather than a direction")
        if (
            "seed" in params
            and shape != "ripped"
            and shape != "torn"
            and "shape" in params
        ):
            raise ValueError(f"{effect}: seed controls a ripped edge")
    if effect == "stop_motion":
        finite(params.get("fps", 10), "stop_motion.fps", minimum=1, maximum=120)
        for key in ("ramp", "jitter", "rotation"):
            if key in params:
                finite(params[key], f"stop_motion.{key}", minimum=0)
        for prop in params.get("tracks", []):
            if prop not in {
                "position",
                "scale",
                "rotation",
                "opacity",
                "depth",
                "shadow",
                "lift",
                "blur",
            }:
                raise ValueError(f"stop_motion: unknown track {prop}")
        for selected in params.get("effects", []):
            if selected not in ORDER and selected not in KEYS:
                raise ValueError(f"stop_motion: unknown effect selection {selected}")
    if effect == "brush_reveal":
        choice(params, "finish", {"strict", "full"}, effect)
        for i, stroke in enumerate(
            params.get("strokes", []) if isinstance(params.get("strokes"), list) else []
        ):
            unknown(
                stroke,
                "path beziers width start duration pressure flow dry aspect layer",
                f"brush_reveal.strokes[{i}]",
            )
    if effect == "object_morph" and params.get("subject", "object") != "object":
        raise ValueError("object_morph: refined morph supports authored objects only")
    if effect == "photo_morph" and not params.get("protect_portrait", True):
        raise ValueError(
            "photo_morph: unprotected portrait warps require a legacy scene"
        )
    if effect == "puppet_animation" and "parts" in params:
        raise ValueError(
            "puppet_animation: refined scenes need rig and explicit base_mode"
        )
    if effect == "match_cut" and composition and "registration" not in params:
        raise ValueError("match_cut: refined composition cut needs a registration")
    if effect == "seamless_transition" and "cover" in params and not composition:
        raise ValueError("seamless_transition: cover requires two compositions")
    return params


def active_interval(cue):
    start = float("-inf") if cue.fill in {"both", "backwards"} else cue.start
    end = cue.end + cue.hold if cue.fill in {"both", "forwards"} else cue.end
    return start, end


def check_sequence(cues):
    for i, first in enumerate(cues):
        start, stop = active_interval(first)
        for second in cues[i + 1 :]:
            if first.channel != second.channel:
                continue
            other_start, other_stop = active_interval(second)
            if max(start, other_start) >= min(stop, other_stop):
                continue
            channel = first.channel
            if channel == "position" and first.compose == second.compose == "add":
                continue
            if channel == "mask" and first.compose == second.compose == "multiply":
                continue
            if channel in {"clock", "geometry", "position", "mask"}:
                raise ValueError(
                    f"Overlapping {channel} cues (including fill): "
                    f"{first.effect.name} and {second.effect.name}"
                )
