"""Build repeatable artistic test scenes from the pinned v2.0 release."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from collage_motion import V2_EFFECTS

from .build_showreel import font
from .build_v2 import background, cue, layer, track, visible, write_json
from .refinement_art import make_art

RELEASE = "1c5771bdb2ebfa38e17ca53b8b044901850f6a8b"
ROOT = Path(__file__).resolve().parents[2]
PINNED = ROOT / "artifacts/collage-motion-v2/scenes"
TITLES = {
    "D01": ("Шарнирная анимация", "puppet_animation", 16),
    "D02": ("Ручная прорисовка", "hand_draw_animation", 9),
    "D03": ("Проявление кистью", "brush_reveal", 11),
    "D04": ("Перекладка по позам", "stop_motion", 18),
    "D05": ("Морфинг объектов", "object_morph", 17),
    "D06": ("Заломы и кромки", "paper_crumple", 7),
    "D07": ("Независимые фрагменты", "paper_fragment_assembly", 15),
    "D08": ("Кадраж и параллакс", "multi_layer_parallax", 21),
    "D09": ("Ассоциативная склейка", "match_cut", 23),
    "D10": ("Направление и шаг", "seamless_transition", None),
    "D11": ("Печатная типографика", "kinetic_typography", None),
    "D12": ("Контакт стопы и мяча", "motion_path", None),
    "D13": ("Сочетание каналов", "puppet_animation", None),
}
VIDEO_SIZE = (1080, 1920)
FPS = 30
FRAMES_PER_SLOT = 126


def describe(output, shots, refined, *, events=None):
    folder = output / "assets"
    return {
        "version": 1,
        "engine_mode": "refined" if refined else "legacy",
        "size": list(VIDEO_SIZE),
        "design_width": 540,
        "fps": FPS,
        "seed": 684,
        "assets": {p.stem: f"assets/{p.name}" for p in sorted(folder.glob("*.png"))},
        "vectors": {p.stem: f"assets/{p.name}" for p in sorted(folder.glob("*.svg"))},
        "shots": shots,
        **({"events": events} if events else {}),
    }


def save(output, name, shots, refined=True, *, events=None):
    path = output / f"{name}.json"
    write_json(path, describe(output, shots, refined, events=events))
    return path


def label(assets, key, title, subtitle, mode):
    canvas = Image.new("RGBA", VIDEO_SIZE)
    draw = ImageDraw.Draw(canvas)
    left, right = 88, 992
    colors = ("#263939", "#9d472f", "#516863")
    draw.line((left, 140, right, 140), fill=colors[2], width=2)
    draw.text((left, 167), "COLLAGE MOTION ENGINE", font=font(25, True), fill=colors[0])
    draw.text((right, 166), mode, font=font(24, True), fill=colors[1], anchor="ra")
    draw.line((left, 1552, right, 1552), fill=colors[2], width=2)
    draw.text((left, 1584), title, font=font(47, True), fill=colors[0])
    draw.text((left, 1662), subtitle, font=font(23, True), fill=colors[1])
    canvas.save(assets / f"{key}.png")


def pair(output, key, a, b, events=None):
    title, effect, _ = TITLES[key]
    for variant, shot in (("a", a), ("b", b)):
        name = f"{key.lower()}-{variant}"
        label(
            output / "assets",
            name,
            title,
            effect.replace("_", " ").upper(),
            f"{key}  /  {'A · v2.0' if variant == 'a' else 'B · ДОВОДКА'}",
        )
        shot["overlays"] = [layer(name, 270, 480, 540, screen_space=True)]
        save(
            output,
            name,
            [shot],
            variant == "b",
            events=events if variant == "b" else None,
        )


def shot(layers, color="#ead5ad", **settings):
    return {"duration": 4.2, "color": color, "layers": layers, **settings}


def phase(effect, start=0.35, length=3.44, ease="smoother", **parameters):
    return cue(effect, start, length, ease, **parameters)


def joint_parameters(parts, *, extended=False):
    if not extended:
        # The A probe shares the same image cuts and uses the v2 single-pose style.
        pars = copy.deepcopy(parts)
        for index, row in enumerate(pars):
            row["angle"] = (1.4, 4.2, 5.1, 2.4, 5.8, 4.1, 3.1)[index]
            row["phase"] = 0.24 + index * 0.09
        return {"rig": pars}
    assignments = [
        (0, (0, -2, 1, 0, 7, 3, 1)),
        (0.24, (-4, -6, 6, 1, -36, 28, -22)),
        (0.42, (-2, -9, 7, 1, -24, 29, -15)),
        (0.57, (5, 4, -4, -1, 32, -13, 20)),
        (0.77, (4, 5, -2, 0, 16, 9, -7)),
        (1, (0, 0, 0, 0, 7, 3, 1)),
    ]
    keys = []
    for at, angles in assignments:
        props = {
            row["name"]: {"angle": angle}
            for row, angle in zip(parts, angles, strict=True)
        }
        if at == 0.57:
            props["near_foot"].update(asset="r-test-near_foot-strike", z=8)
        if at >= 0.77:
            props["near_foot"].update(asset="r-test-near_foot", z=5)
        keys.append({"at": at, "parts": props, "ease": "smooth"})
    return {
        "rig": parts,
        "poses": keys,
        "padding": [65, 48],
        "base_mode": "replace",
        "pins": [
            {"marker": "sole", "target": [350 / 560, 548 / 660], "start": 0, "end": 1}
        ],
    }


def rig_and_clock(output, material):
    parts = material["rig"]
    title = "r-rig-test-id"
    canvas = Image.new("RGBA", (770, 77))
    d = ImageDraw.Draw(canvas)
    d.text((12, 6), "ТЕХНИЧЕСКАЯ ВЫРЕЗКА", font=font(29, True), fill="#333c34")
    d.line((12, 53, 558, 53), fill="#a54e35", width=2)
    canvas.save(output / "assets" / f"{title}.png")
    tag = layer(title, 272, 258, 400, screen_space=True)

    def pose_layer(which, cues, clock=False):
        result = layer(
            "r-test-rig",
            278,
            470,
            315,
            id="legs",
            depth=0.24,
            shadow=0.17,
            effects=[
                phase(
                    "puppet_animation",
                    0.30,
                    3.5,
                    "linear",
                    **joint_parameters(parts, extended=which),
                )
            ],
        )
        result["effects"].extend(cues)
        if clock:
            result["tracks"] = {
                "position": track((0, [-35, 0]), (0.20, [-35, 0]), (3.8, [33, 0]))
            }
        return result

    a = [background(0), tag, pose_layer(False, [])]
    b = [background(0), tag, pose_layer(True, [])]
    pair(output, "D01", shot(a), shot(b))
    old_cues = [
        dict(
            phase(
                "stop_motion", 0.23, 3.60, "linear", fps=10, jitter=1.5, rotation=0.7
            ),
            priority=-10,
            channel="clock",
            fill="none",
        )
    ]
    new_cues = [
        phase(
            "stop_motion",
            0.20,
            3.60,
            "linear",
            fps=10,
            jitter=0,
            tracks=["position"],
            effects=["puppet_animation"],
            holds=[
                {"start": 0.79, "duration": 0.29},
                {"start": 2.16, "duration": 0.32},
            ],
            ramp=0.16,
        )
    ]
    pair(
        output,
        "D04",
        shot([background(0), tag, pose_layer(False, old_cues, True)]),
        shot([background(0), tag, pose_layer(True, new_cues, True)]),
    )


def mark_cases(output):
    old_opts = [
        (
            "r-architectural",
            256,
            454,
            344,
            "r-bell-shape",
            "r-bell-lines",
            "madeira-church",
        ),
        ("r-blank", 393, 610, 128, "r-draw-ball", "r-ball-seams", "madeira-ball"),
    ]
    a = [background(2)]
    b = [background(2)]
    for asset, x, y, width, outline, details, photo in old_opts:
        params = {
            "svg": outline,
            "detail_svg": details,
            "texture_asset": photo,
            "spacing": 17,
            "width": 6,
        }
        a.append(
            layer(
                asset,
                x,
                y,
                width,
                effects=[phase("hand_draw_animation", 0.30, 3.42, "linear", **params)],
            )
        )
        tuned = dict(
            params,
            groups=[
                {
                    "id": "geste",
                    "kind": "construction",
                    "svg": details,
                    "start": 0,
                    "duration": 0.39,
                    "width": 3.3,
                    "reverse": True,
                },
                {
                    "id": "limite",
                    "kind": "silhouette",
                    "svg": outline,
                    "start": 0.09,
                    "duration": 0.51,
                },
                {
                    "id": "détail",
                    "kind": "detail",
                    "svg": details,
                    "start": 0.37,
                    "duration": 0.43,
                    "width": 4.8,
                },
                {
                    "id": "ombre",
                    "kind": "tone",
                    "mask_svg": outline,
                    "start": 0.50,
                    "duration": 0.49,
                    "angle": -35,
                    "spacing": 15,
                    "color": "#756049",
                },
            ],
        )
        b.append(
            layer(
                asset,
                x,
                y,
                width,
                effects=[phase("hand_draw_animation", 0.30, 3.42, "linear", **tuned)],
            )
        )
    b.append(
        layer(
            "r-blank",
            146,
            609,
            158,
            effects=[
                phase(
                    "stroke_reveal",
                    2.16,
                    1.19,
                    "linear",
                    svg="r-annotation",
                    medium="ink",
                    width=10,
                    color="#924733",
                    pressure=[0.38, 1.12, 0.61, 0.29],
                )
            ],
        )
    )
    a.append(copy.deepcopy(b[-1]))
    pair(output, "D02", shot(a), shot(b))
    strokes = [
        {
            "path": [
                [-0.09, 0.63],
                [0.15, 0.49],
                [0.31, 0.33],
                [0.53, 0.29],
                [0.81, 0.15],
                [1.08, 0.23],
            ],
            "width": 219,
            "pressure": [0.43, 1.03, 1.21, 0.42],
            "flow": 0.8,
            "dry": 0.45,
            "start": 0,
            "duration": 0.65,
            "layer": 0,
        },
        {
            "beziers": [
                [[0.74, -0.14], [0.60, 0.15], [0.67, 0.42], [0.54, 0.62]],
                [[0.54, 0.62], [0.52, 0.72], [0.49, 0.83], [0.45, 0.97]],
            ],
            "width": 151,
            "pressure": [0.48, 0.90, 1.22, 0.30],
            "flow": 0.72,
            "dry": 0.75,
            "start": 0.21,
            "duration": 0.70,
            "layer": 1,
        },
        {
            "path": [
                [1.08, 0.69],
                [0.92, 0.67],
                [0.78, 0.68],
                [0.64, 0.84],
                [0.27, 0.89],
            ],
            "width": 184,
            "pressure": [0.26, 1.18, 0.95, 0.46],
            "flow": 0.92,
            "dry": 0.28,
            "start": 0.41,
            "duration": 0.55,
            "layer": 2,
        },
    ]
    for mode in (False, True):
        params = (
            {"strokes": 7} if not mode else {"strokes": strokes, "finish": "strict"}
        )
        stk = shot(
            [
                background(3),
                layer(
                    "field",
                    270,
                    462,
                    398,
                    effects=[phase("brush_reveal", 0.33, 3.51, "linear", **params)],
                ),
            ]
        )
        if not mode:
            a = stk
        else:
            pair(output, "D03", a, stk)


def morph_and_paper(output, material):
    def transforms(refined):
        layers = [background(2)]
        for x, y, width, asset, path, at in (
            (258, 422, 330, "diamond", material["diamond"], 0.37),
            (327, 655, 174, "arrow", material["arrow"], 0.94),
        ):
            options = {
                "asset": f"r-morph-{asset}",
                "from_path": material["circle"],
                "to_path": path,
                "from_anchor": [0.5, 0.5],
                "to_anchor": [0.52, 0.5],
                "samples": 45,
                "subject": "object",
            }
            layers.append(
                layer(
                    "r-morph-round",
                    x,
                    y,
                    width,
                    shadow=0.19,
                    effects=[
                        phase("object_morph", at, 2.87 if at < 0.5 else 2.32, **options)
                    ],
                )
            )
        return shot(layers)

    pair(output, "D05", transforms(False), transforms(True))
    settings = {"grid": 7, "intensity": 1.0, "shadow": 0.25, "seed": 44}
    crumple = shot(
        [
            background(0),
            layer(
                "field",
                270,
                466,
                397,
                effects=[phase("paper_crumple", 0.39, 3.44, "linear", **settings)],
            ),
        ]
    )
    pair(output, "D06", copy.deepcopy(crumple), copy.deepcopy(crumple))


def layout_pieces():
    return [
        {
            "id": "arch",
            "asset": "madeira-church",
            "position": [0.66, 0.41],
            "width": 0.31,
            "z": 1,
            "entrance": {
                "kind": "under",
                "occluder": "news",
                "start": 0.12,
                "duration": 0.35,
                "offset": [-0.47, 0.015],
            },
        },
        {
            "id": "news",
            "asset": "r-news",
            "position": [0.33, 0.41],
            "width": 0.53,
            "z": 3,
            "entrance": {
                "kind": "unfold",
                "start": 0,
                "duration": 0.37,
                "offset": [-0.10, -0.10],
                "angle": -9,
            },
        },
        {
            "id": "ball",
            "asset": "r-news-red",
            "position": [0.49, 0.68],
            "width": 0.44,
            "z": 4,
            "entrance": {
                "kind": "flip",
                "start": 0.33,
                "duration": 0.40,
                "offset": [0.34, 0.26],
                "angle": 19,
            },
        },
        {
            "id": "tag",
            "asset": "r-tag",
            "position": [0.74, 0.69],
            "width": 0.20,
            "z": 6,
            "angle": -9,
            "entrance": {
                "kind": "drop",
                "start": 0.43,
                "duration": 0.35,
                "offset": [-0.06, 0.04],
            },
            "exit": {"kind": "mask", "start": 0.80, "duration": 0.17},
        },
    ]


def assembly(output):
    a = shot(
        [
            background(2),
            layer(
                "r-legacy-layout",
                270,
                464,
                420,
                effects=[
                    phase(
                        "paper_fragment_assembly",
                        0.32,
                        3.50,
                        "linear",
                        grid=[4, 2],
                        entrances=["drop", "flip", "under", "tear"],
                        intensity=0.72,
                    )
                ],
            ),
        ]
    )
    b = shot(
        [
            background(2),
            layer(
                "r-action-space",
                270,
                464,
                420,
                depth=0.26,
                effects=[
                    phase(
                        "paper_fragment_assembly",
                        0.32,
                        3.50,
                        "linear",
                        pieces=layout_pieces(),
                    ),
                    phase(
                        "dynamic_mask",
                        0.26,
                        1.19,
                        "linear",
                        shape="paper",
                        scale=1.9,
                        radii=[0.48, 0.49],
                    ),
                ],
            ),
        ],
        camera=[
            phase(
                "multi_layer_parallax",
                0.85,
                2.87,
                zoom=0.055,
                offset=[-12, 4],
                perspective=0.54,
                subpixel=True,
            )
        ],
    )
    pair(output, "D07", a, b)
    variants = [
        ("unfold", "roll", [-0.28, 0.03], [0.57, 0.10]),
        ("flip", "tear", [0.35, -0.17], [0.40, -0.15]),
        ("drop", "slide", [0.06, 0], [0.65, -0.25]),
        ("under", "under", [-0.52, 0], [-0.57, 0]),
    ]
    for index, (arrival, exit_, in_move, out_move) in enumerate(variants, 1):
        name = f"piece-study-{index}"
        label(
            output / "assets",
            name,
            "Вход и выход вырезки",
            f"{arrival.upper()}  /  {exit_.upper()}",
            "СБОРКА",
        )
        moves = [
            {
                "id": "card",
                "asset": "r-news-red",
                "position": [0.61, 0.55],
                "width": 0.57,
                "z": 1,
                "entrance": {
                    "kind": arrival,
                    "start": 0.04,
                    "duration": 0.41,
                    "offset": in_move,
                },
                "exit": {
                    "kind": exit_,
                    "start": 0.56,
                    "duration": 0.40,
                    "offset": out_move,
                },
            },
        ]
        if arrival == "under":
            moves.append(
                {
                    "id": "folder",
                    "asset": "r-news",
                    "position": [0.23, 0.52],
                    "width": 0.53,
                    "z": 3,
                }
            )
            moves[0]["entrance"]["occluder"] = "folder"
            moves[0]["exit"]["occluder"] = "folder"
        story = shot(
            [
                background(0),
                layer(
                    "r-action-space",
                    270,
                    448,
                    421,
                    effects=[
                        phase(
                            "paper_fragment_assembly",
                            0.20,
                            3.75,
                            "linear",
                            pieces=moves,
                        )
                    ],
                ),
            ],
            overlays=[layer(name, 270, 480, 540, screen_space=True)],
        )
        save(output, name, [story])


def staging_cases(output, legacy):
    old = copy.deepcopy(legacy["shots"][20])
    old.pop("overlays", None)
    old["layers"][0] = background(2)
    a = copy.deepcopy(old)
    old["camera"][0]["params"].update(
        offset=[47, -11], zoom=0.13, perspective=0.60, target=[308, 430], subpixel=True
    )
    old["camera"].append(
        phase(
            "rack_focus",
            0.59,
            3.1,
            "linear",
            depths=[0.48, -0.5],
            aperture=9,
            max_blur=12,
            return_=True,
        )
    )
    old["camera"][-1]["params"]["return"] = old["camera"][-1]["params"].pop("return_")
    a["camera"] = copy.deepcopy(old["camera"])
    pair(output, "D08", a, old)
    typography = copy.deepcopy(legacy["shots"][18])
    typography.pop("overlays", None)
    pair(output, "D11", copy.deepcopy(typography), copy.deepcopy(typography))


def ball_action(start, length, distance=156):
    return phase(
        "motion_path",
        start,
        length,
        "linear",
        beziers=[
            [[0, 0], [distance * 0.29, -74], [distance * 0.68, -137], [distance, -98]]
        ],
        rotation_cycles=-0.48,
    )


def matching(output):
    photo = "madeira-ball"
    source = shot(
        [
            background(0),
            layer("r-news", 251, 340, 245, angle=8, shadow=0.15),
            layer(
                photo,
                132,
                540,
                100,
                id="flying",
                depth=0.15,
                shadow=0.32,
                effects=[ball_action(0, 4.12, 245)],
            ),
            layer("r-tag", 198, 571, 122, angle=-9, depth=0.3, shadow=0.22),
        ]
    )
    incoming = {
        "color": "#dfb478",
        "layers": [
            background(3),
            layer(
                "r-morph-round",
                315,
                435,
                150,
                id="dial",
                angle=-23,
                depth=0.25,
                shadow=0.22,
                effects=[
                    phase(
                        "motion_path",
                        0,
                        4.10,
                        "linear",
                        path=[[0, 0], [93, -18]],
                        rotation_cycles=-0.16,
                    )
                ],
            ),
            layer("madeira-coast", 249, 603, 315, angle=5, shadow=0.23),
        ],
    }
    cut = {
        "effect": "match_cut",
        "start": 0.24,
        "duration": 3.88,
        "ease": "linear",
        "to": incoming,
    }
    a = copy.deepcopy(source)
    a["transition"] = {
        **copy.deepcopy(cut),
        "params": {
            "cut_at": 0.49,
            "from_subject": {"position": [200, 467], "width": 100, "angle": 0},
            "to_subject": {"position": [315, 435], "width": 150, "angle": -23},
            "hold": 0.03,
        },
    }
    b = copy.deepcopy(source)
    b["transition"] = {
        **copy.deepcopy(cut),
        "destination_at": 0.18,
        "source_offset": 0,
        "params": {
            "cut_at": 0.49,
            "hold": 0.35,
            "release": 0.79,
            "registration": {
                "from": "flying",
                "to": "dial",
                "from_points": [[0.25, 0.5], [0.75, 0.5]],
                "to_points": [[0.25, 0.5], [0.75, 0.5]],
            },
        },
    }
    pair(output, "D09", a, b)
    for refined in (False, True):
        outgoing = shot(
            [
                background(0),
                layer("r-news", 201, 472, 280, angle=-8, shadow=0.15),
                layer(
                    "rover",
                    358,
                    475,
                    210,
                    depth=0.16,
                    shadow=0.21,
                    effects=[
                        phase(
                            "halftone_reveal",
                            0.1,
                            1.53,
                            "linear",
                            step=13,
                            direction="up",
                        )
                    ],
                ),
            ]
        )
        incoming = {
            "color": "#cfb698",
            "layers": [
                background(2),
                layer("r-news-red", 270, 467, 367, angle=2, shadow=0.19),
            ],
        }
        params = {
            "shape": "torn",
            "direction": "down",
            "seed": 104,
            "feather": 2.4,
            "intensity": 0.079,
        }
        if refined:
            params["cover"] = {"asset": "r-news", "thickness": 0.22, "span": 1.15}
        outgoing["transition"] = {
            **phase("seamless_transition", 1.55, 2.38, **params),
            "to": incoming,
        }
        if not refined:
            before = outgoing
        else:
            pair(output, "D10", before, outgoing)


def base_portrait(legacy):
    original = next(
        l
        for l in legacy["shots"][15]["layers"]
        if any(c["effect"] == "puppet_animation" for c in l.get("effects", []))
    )
    rows = copy.deepcopy(original["effects"][0]["params"]["rig"])
    next(x for x in rows if x["name"] == "near_foot")["markers"] = {
        "portrait_toe": [0.13, 0.958]
    }
    return rows


def combined_cases(output, legacy):
    originals = base_portrait(legacy)
    for key in ("D12", "D13"):
        old = shot(
            [
                background(0),
                layer("madeira-coast", 383, 356, 269, depth=-0.24, shadow=0.22),
            ]
        )
        new = copy.deepcopy(old)
        both = (old, new)
        for description, refined in zip(both, (False, True), strict=True):
            args = {"rig": originals}
            if refined:
                args["padding"] = [42, 65]
            figure = layer(
                "madeira-joint-base",
                263,
                469,
                296,
                id="figure",
                shadow=0.21,
                depth=0.22,
                effects=[phase("puppet_animation", 0.45, 3.2, "linear", **args)],
            )
            if key == "D13":
                mask = phase(
                    "halftone_reveal", 0.38, 1.8, "linear", spacing=18, direction="up"
                )
                if refined:
                    figure["effects"].insert(0, dict(mask, priority=-10))
                else:
                    figure["effects"].append(mask)
                description["camera"] = [
                    phase(
                        "multi_layer_parallax",
                        0.71,
                        2.78,
                        offset=[-10, 5],
                        perspective=0.55,
                        zoom=0.08,
                    )
                ]
            description["layers"].append(figure)
            if key == "D12":
                ball = layer(
                    "madeira-ball",
                    216,
                    702,
                    104,
                    id="ball",
                    depth=0.22,
                    shadow=0.32,
                    effects=[ball_action("contact" if refined else 1.67, 1.98, 184)],
                )
                description["layers"].append(ball)
                if refined:
                    description["contacts"] = [
                        {
                            "event": "contact",
                            "driver": "figure",
                            "marker": "portrait_toe",
                            "follower": "ball",
                            "anchor": [0.18, 0.51],
                        }
                    ]
        pair(output, key, old, new, events={"contact": 1.67} if key == "D12" else None)


def image_context(assets):
    art = Image.new("RGBA", (1080, 1920))
    d = ImageDraw.Draw(art)
    d.text((97, 184), "МАДЕЙРА", font=font(33, True), fill="#23352d")
    d.line((98, 252, 482, 252), fill="#23352d", width=3)
    art.save(assets / "r-film-title.png")
    art = Image.new("RGBA", (1080, 1920))
    d = ImageDraw.Draw(art)
    d.line((85, 170, 982, 170), fill="#695443", width=2)
    d.text((87, 187), "ТЕСТ ДВИЖЕНИЯ", font=font(23, True), fill="#7a402e")
    d.text(
        (90, 1594),
        "УСЛОВНЫЕ ВЫРЕЗКИ ДЛЯ КАДРА СО СТОПОЙ",
        font=font(21, True),
        fill="#554738",
    )
    art.save(assets / "r-film-test-id.png")


def cinematic(output, material):
    image_context(output / "assets")
    doc = json.loads((PINNED / "cinematic-test.json").read_text())
    old = doc["shots"][0]["layers"]
    scene = [layer("madeira-background", 270, 480, 540, screen_space=True)]
    map_ = copy.deepcopy(next(l for l in old if l["asset"] == "madeira-panorama"))
    map_["tracks"] = {
        "position": track((0, [0, 20]), (1.55, [0, 0]), (3.6, [168, -150])),
        "scale": track((0, 1), (1.6, 1), (3.6, 0.58)),
        "opacity": track((0, 1), (2.48, 1), (3.85, 0)),
    }
    map_["effects"] = [
        phase("paper_unfold", 0.22, 1.91, panels=4, intensity=77, shadow=0.24)
    ]
    scene.append(map_)
    times = {
        "madeira-coast": (
            1.99,
            1.85,
            "mask_reveal",
            {"shape": "ripped", "direction": "left", "feather": 5, "seed": 17},
        ),
        "madeira-church": (
            1.83,
            2.06,
            "cutout_slide",
            {"offset": [-90, 32], "angle": 8, "elasticity": 0.26},
        ),
        "madeira-houses": (
            3.17,
            1.65,
            "paper_unfold",
            {"direction": "left", "panels": 3, "intensity": 77, "shadow": 0.27},
        ),
        "madeira-friends": (
            4.0,
            1.42,
            "cutout_slide",
            {"offset": [-58, 40], "angle": 4},
        ),
    }
    for index, item in enumerate(old):
        if item["asset"] in {
            "madeira-background",
            "madeira-joint-base",
            "madeira-ball",
            "madeira-panorama",
        }:
            continue
        item = copy.deepcopy(item)
        item.pop("effects", None)
        item.pop("tracks", None)
        name = item["asset"]
        at, span, effect, args = times.get(
            name, (2.56 + 0.16 * (index % 5), 1.22, None, {})
        )
        item["tracks"] = {"opacity": visible(at, at + span * 0.84)}
        if effect:
            item["effects"] = [phase(effect, at, span, **args)]
        else:
            direction = -1 if item["position"][0] < 270 else 1
            item["tracks"]["position"] = track(
                (0, [direction * 37, 14]),
                (at, [direction * 37, 14]),
                (at + span, [0, 0]),
            )
        scene.append(item)
    torso = layer(
        "madeira-joint-base",
        266,
        515,
        337,
        depth=0.27,
        z=20,
        shadow=0.22,
        effects=[
            phase(
                "puppet_animation",
                4.3,
                3.5,
                "linear",
                rig=base_portrait(
                    {
                        "shots": json.loads(
                            (PINNED / "full-showreel-v2.json").read_text()
                        )["shots"]
                    }
                ),
                padding=[42, 65],
            ),
            phase("halftone_reveal", 4.41, 2.14, spacing=15, direction="up"),
        ],
    )
    torso["tracks"] = {
        "position": track((0, [10, 26]), (4.4, [10, 26]), (7.7, [0, -13]))
    }
    scene.append(torso)
    first = {
        "duration": 8.0,
        "layers": scene,
        "camera": [
            phase(
                "multi_layer_parallax",
                2.14,
                5.7,
                offset=[-15, -10],
                target=[293, 424],
                zoom=0.15,
                perspective=0.52,
                subpixel=True,
            )
        ],
        "overlays": [
            layer(
                "r-film-title",
                270,
                480,
                540,
                screen_space=True,
                tracks={"opacity": track((0, 1), (2.98, 1), (4.3, 0))},
            )
        ],
    }
    legs = layer(
        "r-test-rig",
        240,
        491,
        363,
        id="leg",
        depth=0.20,
        shadow=0.18,
        effects=[
            phase(
                "puppet_animation",
                0.10,
                4.63,
                "linear",
                **joint_parameters(material["rig"], extended=True),
            )
        ],
    )
    kick_at = 82 / 30
    ball = layer(
        "madeira-ball",
        330,
        649,
        120,
        id="football",
        depth=0.2,
        shadow=0.34,
        effects=[ball_action("kick", 2.10, 110)],
        tracks={"lift": track((0, 0), (kick_at, 0), (3.7, 27), (4.6, 12))},
    )
    stage = layer("r-warm-stage", 270, 480, 540, screen_space=True)
    second = {
        "duration": 5.0,
        "layers": [
            stage,
            layer("madeira-pavement", 270, 661, 573, depth=0.20),
            layer("r-news", 435, 347, 223, depth=0.06, angle=9, shadow=0.22),
            layer("madeira-plants", 38, 689, 168, depth=-0.08, shadow=0.25),
            legs,
            ball,
        ],
        "camera": [
            phase(
                "multi_layer_parallax",
                0.15,
                4.62,
                "smoother",
                offset=[29, -6],
                arc=5,
                target=[285, 502],
                zoom=0.12,
                perspective=0.58,
                subpixel=True,
            )
        ],
        "contacts": [
            {
                "event": "kick",
                "driver": "leg",
                "marker": "toe",
                "follower": "football",
                "anchor": [0.12, 0.28],
            }
        ],
        "overlays": [layer("r-film-test-id", 270, 480, 540, screen_space=True)],
    }
    opening = {
        "layers": [
            stage,
            layer("r-news", 168, 377, 274, angle=8, depth=0.1, shadow=0.23),
            layer(
                "madeira-ball",
                394,
                468,
                147,
                depth=0.26,
                id="close-ball",
                shadow=0.27,
                effects=[
                    phase(
                        "motion_path",
                        0,
                        3.84,
                        "linear",
                        beziers=[[[0, 0], [44, -37], [62, 10], [160, 45]]],
                        rotation_cycles=-0.43,
                    )
                ],
            ),
            layer("r-tag", 386, 674, 187, angle=-13, depth=0.44, shadow=0.2),
        ],
        "duration": 5.0,
    }
    second["transition"] = {
        **phase(
            "match_cut",
            3.70,
            0.88,
            "linear",
            cut_at=0.5,
            hold=0.14,
            release=0.62,
            registration={"from": "football", "to": "close-ball"},
        ),
        "destination_at": 0.24,
        "to": {"layers": copy.deepcopy(opening["layers"])},
    }
    opening["transition"] = {
        **phase(
            "seamless_transition",
            2.47,
            2.09,
            "smoother",
            direction="down",
            shape="torn",
            seed=104,
            intensity=0.085,
            feather=2,
            cover={"asset": "r-news", "span": 1.23, "thickness": 0.22},
        ),
        "destination_at": 0,
        "source_offset": 1.10,
        "to": {"layers": [layer("madeira-end", 270, 480, 540, screen_space=True)]},
    }
    save(
        output,
        "madeira-artistic-test",
        [first, second, opening],
        events={"kick": kick_at},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for file in (PINNED / "assets").iterdir():
        shutil.copyfile(file, assets / file.name)
    legacy = json.loads((PINNED / "full-showreel-v2.json").read_text())
    material = make_art(assets)
    rig_and_clock(out, material)
    mark_cases(out)
    morph_and_paper(out, material)
    assembly(out)
    staging_cases(out, legacy)
    matching(out)
    combined_cases(out, legacy)
    cinematic(out, material)
    cases = {
        key: {
            "title": title,
            "effect": effect,
            "catalog_slot": slot,
            "before": f"{key.lower()}-a.json",
            "after": f"{key.lower()}-b.json",
            "before_start_frame": index * 2 * FRAMES_PER_SLOT,
            "after_start_frame": (index * 2 + 1) * FRAMES_PER_SLOT,
        }
        for index, (key, (title, effect, slot)) in enumerate(TITLES.items())
    }
    replacements = {
        case["catalog_slot"]: Path(case["after"]).with_suffix(".mp4").name
        for case in cases.values()
        if case["catalog_slot"] is not None
    }
    catalog = [
        {
            "slot": slot,
            "effect": effect,
            "start_frame": (slot - 1) * FRAMES_PER_SLOT,
            "end_frame_exclusive": slot * FRAMES_PER_SLOT,
            "source_clip": replacements.get(slot, f"legacy-{slot:02d}.mp4"),
        }
        for slot, effect in enumerate(V2_EFFECTS, 1)
    ]
    manifest = {
        "baseline_sha": RELEASE,
        "cases": cases,
        "protected_slots": [1, 2, 3, 5, 6, 10, 13, 24],
        "catalog_slots": len(catalog),
        "frames_per_slot": FRAMES_PER_SLOT,
        "fps": FPS,
        "catalog": catalog,
        "extras": [f"piece-study-{i}.json" for i in range(1, 5)],
        "integration": "madeira-artistic-test.json",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
