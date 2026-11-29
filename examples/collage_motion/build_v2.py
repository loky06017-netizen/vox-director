"""Prepare reproducible scenarios and local art for the Collage Motion Engine v2 suite."""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageOps

from collage_motion import V2_EFFECTS

from . import build_photo_showreel as archive
from .build_showreel import font, paper, polygon_mask

LABELS = (
    "Разворачивание бумаги",
    "Складывание бумаги",
    "Разворачивание рулона",
    "Загибание края",
    "Перелистывание страницы",
    "Разрыв бумаги",
    "Смятие бумаги",
    "Прорисовка контура",
    "Ручная прорисовка",
    "От рисунка к фотографии",
    "Проявление мазками",
    "Растекание чернил",
    "Проявление через растр",
    "Динамическая маска",
    "Сборка из фрагментов",
    "Шарнирная анимация",
    "Трансформация объекта",
    "Перекладная анимация",
    "Кинетическая типографика",
    "Движение по траектории",
    "Многоплановый параллакс",
    "Перенос фокуса",
    "Ассоциативный монтаж",
    "Переход между композициями",
)
VECTORS = {
    "disk": "M 500,76 C 735,76 924,265 924,500 S 735,924 500,924 76,735 76,500 265,76 500,76 Z",
    "disk-detail": "M 252,445 C 279,355 448,347 467,438 S 390,546 337,519 293,459 341,422 "
    "M 596,556 C 636,498 749,525 752,596 S 668,650 634,614 "
    "M 483,164 Q 581,204 604,292 M 232,634 Q 265,713 366,752",
    "rover-outline": "M 125,631 Q 139,551 225,565 L 314,478 340,364 387,341 422,455 "
    "L 576,465 588,319 563,272 647,253 703,282 624,321 620,471 "
    "L 769,509 886,563 904,643 828,649 792,690 214,704 169,677 Z",
    "rover-details": "M 275 606 a 78 78 0 1 1 -156 0 a 78 78 0 1 1 156 0 Z "
    "M 556 622 a 81 81 0 1 1 -162 0 a 81 81 0 1 1 162 0 Z "
    "M 877 619 a 83 83 0 1 1 -166 0 a 83 83 0 1 1 166 0 Z "
    "M 277 610 L 397 617 M 554 615 L 709 616 M 331 475 L 618 490 755 526 "
    "M 354 470 L 382 397 406 479 M 605 474 L 614 315 M 284 521 L 708 548 "
    "M 149 731 Q 437 727 683 746 T 902 731",
    "mask-shard": "M 20,468 Q 218,45 468,159 T 975,339 L 897,672 Q 641,795 416,931 "
    "L 226,849 84,730 Z",
    "diamond": "M 500,70 L 935,500 500,930 65,500 Z",
}
MADEIRA_LAYERS = (
    "background",
    "ball",
    "church",
    "coast",
    "friends",
    "halftone",
    "hero",
    "houses",
    "pavement",
    "plants",
    "red_left",
    "red_mid",
    "red_low",
    "yellow_low",
    "yellow_top",
)


def cue(effect, start=0.48, duration=2.95, ease="smoother", **params):
    return {
        "effect": effect,
        "start": start,
        "duration": duration,
        "ease": ease,
        "params": params,
    }


def layer(asset, x=270, y=463, width=390, **properties):
    return dict(asset=asset, position=[x, y], width=width, **properties)


def background(index):
    return layer(f"stock-{index}", 270, 480, 540, screen_space=True)


def track(*keys):
    return [{"time": time, "value": value, "ease": "smoother"} for time, value in keys]


def visible(at, end):
    return track((0, 0), (at, 0), (end, 1))


def document(root, shots, *, size=(1080, 1920)):
    return {
        "version": 1,
        "size": list(size),
        "design_width": 540,
        "fps": 30,
        "seed": 684,
        "assets": {
            asset.stem: str(asset.relative_to(root))
            for asset in sorted((root / "assets").glob("*.png"))
        },
        "vectors": {
            asset.stem: str(asset.relative_to(root))
            for asset in sorted((root / "assets").glob("*.svg"))
        },
        "shots": shots,
    }


def write_json(path, data):
    paths = set()

    def collect(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key not in {"assets", "vectors"}:
                    collect(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                collect(value)
        elif isinstance(node, str):
            paths.add(node)

    collect(data)
    if "assets" in data:
        data["assets"] = {
            name: path for name, path in data["assets"].items() if name in paths
        }
    if "vectors" in data:
        data["vectors"] = {
            name: path for name, path in data["vectors"].items() if name in paths
        }
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def label_asset(assets, index, theme):
    art = Image.new("RGBA", (1080, 1920))
    draw = ImageDraw.Draw(art)
    dark = theme == 1
    text = "#f2e6ce" if dark else "#20343c"
    muted = "#dbc6a3" if dark else "#405858"
    accent = "#f89371" if dark else "#8f3527"
    left, right = 90, 990
    draw.line((left, 128, right, 128), fill=muted, width=2)
    draw.text((left, 156), "COLLAGE MOTION ENGINE", font=font(28, True), fill=text)
    draw.text(
        (right, 157),
        f"{index + 1:02d} / 24",
        anchor="ra",
        font=font(25, True),
        fill=accent,
    )
    draw.line((left, 1549, right, 1549), fill=muted, width=2)
    draw.text((left, 1581), LABELS[index], font=font(46, True), fill=text)
    draw.text(
        (left, 1663),
        V2_EFFECTS[index].replace("_", " ").upper(),
        font=font(24, True),
        fill=accent,
    )
    if index != 15:
        draw.text((left, 1750), "ФОТОАРХИВ NASA", font=font(19), fill=muted)
    else:
        draw.text((left, 1750), "МАДЕЙРА · АВТОРСКИЙ КОЛЛАЖ", font=font(19), fill=muted)
    art.save(assets / f"detail-{index + 1:02d}.png")


def add_graphic_assets(assets):
    for name, d in VECTORS.items():
        (assets / f"{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000"><path d="{d}"/></svg>\n',
            encoding="utf-8",
        )
    for name, size in (("blank-square", (640, 640)), ("blank-type", (750, 112))):
        Image.new("RGBA", size).save(assets / f"{name}.png")
    moon = Image.open(assets / "moon.png").convert("RGBA")
    moon = ImageOps.contain(moon, (554, 554), Image.Resampling.LANCZOS)
    atlas = Image.new("RGBA", (640, 640))
    atlas.alpha_composite(moon, ((640 - moon.width) // 2, (640 - moon.height) // 2))
    atlas.save(assets / "morph-round.png")
    rover = ImageOps.fit(archive.load_photo("apollo15-lrv.webp"), atlas.size)
    diamond = Image.new("L", atlas.size)
    ImageDraw.Draw(diamond).polygon(
        [(320, 45), (598, 320), (320, 595), (42, 320)], fill=255
    )
    rover.putalpha(diamond)
    rover.save(assets / "morph-diamond.png")
    photo = ImageOps.fit(
        archive.load_photo("moon-nearside-lroc-pia14011.webp"), atlas.size
    )
    archive.print_grade(photo, True).save(assets / "lunar-texture.png")
    crease = Image.new("RGBA", (1080, 1920))
    draw = ImageDraw.Draw(crease)
    draw.ellipse((172, 552, 912, 1292), outline="#c8af7b", width=2)
    draw.ellipse((111, 491, 973, 1353), outline="#b39b6c", width=1)
    draw.line((540, 458, 540, 1386), fill="#b39b6c", width=1)
    draw.line((75, 921, 1005, 921), fill="#b39b6c", width=1)
    crease.save(assets / "orbit-guide.png")


def shared_art(assets, plates):
    if plates is None:
        archive.prepare(assets.parent)
    else:
        for path in sorted(plates.glob("*.png")):
            if not path.stem.startswith("label-"):
                shutil.copyfile(path, assets / path.name)
    add_graphic_assets(assets)


def rig_material(assets, source):
    # Vertex positions are measured in the registered 941 × 1672 artwork.
    # Narrow overlaps keep the joint seams closed when small rigid angles change.
    parts = [
        (
            "torso",
            None,
            (484, 876),
            [
                (263, 485),
                (491, 439),
                (665, 466),
                (796, 550),
                (817, 744),
                (658, 797),
                (732, 997),
                (657, 1030),
                (326, 1006),
                (257, 945),
                (311, 841),
                (274, 771),
                (221, 692),
            ],
            6,
            1.25,
            0,
        ),
        (
            "head",
            "torso",
            (438, 514),
            [
                (228, 162),
                (552, 159),
                (569, 330),
                (543, 469),
                (534, 512),
                (485, 554),
                (437, 565),
                (385, 546),
                (332, 502),
                (316, 457),
                (255, 430),
                (233, 345),
            ],
            8,
            1.85,
            0.30,
        ),
        (
            "rear_shoulder",
            "torso",
            (303, 590),
            [
                (241, 511),
                (344, 491),
                (366, 573),
                (328, 653),
                (320, 712),
                (207, 700),
                (199, 626),
            ],
            3,
            2.8,
            0.34,
        ),
        (
            "rear_arm",
            "rear_shoulder",
            (265, 670),
            [
                (219, 621),
                (321, 639),
                (325, 721),
                (279, 806),
                (215, 833),
                (174, 804),
                (195, 736),
            ],
            2,
            3.2,
            0.42,
        ),
        (
            "rear_forearm",
            "rear_arm",
            (228, 798),
            [
                (195, 743),
                (268, 779),
                (248, 851),
                (226, 902),
                (207, 922),
                (151, 909),
                (140, 877),
            ],
            2,
            3.6,
            0.55,
        ),
        (
            "rear_hand",
            "rear_forearm",
            (187, 908),
            [(166, 868), (236, 882), (243, 933), (211, 1011), (145, 1016), (128, 953)],
            2,
            3.4,
            0.62,
        ),
        (
            "near_shoulder",
            "torso",
            (613, 574),
            [
                (565, 488),
                (674, 473),
                (747, 521),
                (801, 589),
                (810, 675),
                (726, 697),
                (653, 646),
                (603, 603),
            ],
            9,
            2.15,
            0.72,
        ),
        (
            "near_arm",
            "near_shoulder",
            (687, 614),
            [
                (622, 516),
                (737, 532),
                (783, 598),
                (798, 721),
                (735, 752),
                (671, 719),
                (672, 665),
                (628, 612),
            ],
            10,
            4.15,
            0.78,
        ),
        (
            "near_forearm",
            "near_arm",
            (728, 727),
            [
                (663, 679),
                (782, 658),
                (796, 756),
                (748, 804),
                (677, 843),
                (619, 862),
                (559, 847),
                (575, 805),
                (647, 778),
            ],
            11,
            5.6,
            0.85,
        ),
        (
            "near_hand",
            "near_forearm",
            (601, 837),
            [
                (581, 806),
                (637, 806),
                (670, 842),
                (638, 882),
                (591, 938),
                (517, 933),
                (478, 876),
                (511, 830),
            ],
            12,
            4.0,
            0.92,
        ),
        (
            "rear_thigh",
            "torso",
            (549, 968),
            [
                (443, 937),
                (663, 940),
                (682, 1039),
                (615, 1160),
                (556, 1250),
                (472, 1233),
                (418, 1159),
            ],
            1,
            3.2,
            0.57,
        ),
        (
            "rear_shin",
            "rear_thigh",
            (530, 1204),
            [
                (471, 1155),
                (609, 1169),
                (575, 1282),
                (515, 1358),
                (463, 1407),
                (392, 1369),
                (398, 1316),
                (438, 1245),
            ],
            1,
            5,
            0.66,
        ),
        (
            "rear_foot",
            "rear_shin",
            (437, 1348),
            [
                (427, 1278),
                (500, 1325),
                (493, 1406),
                (423, 1497),
                (296, 1514),
                (292, 1438),
                (342, 1341),
                (392, 1305),
            ],
            1,
            4,
            0.75,
        ),
        (
            "near_thigh",
            "torso",
            (391, 956),
            [
                (274, 926),
                (395, 875),
                (485, 912),
                (521, 1000),
                (500, 1102),
                (432, 1186),
                (318, 1212),
                (228, 1116),
                (257, 1052),
            ],
            5,
            3.25,
            0.20,
        ),
        (
            "near_shin",
            "near_thigh",
            (355, 1103),
            [
                (311, 1052),
                (441, 1070),
                (450, 1146),
                (404, 1245),
                (325, 1356),
                (247, 1396),
                (174, 1342),
                (192, 1266),
                (239, 1159),
            ],
            5,
            4.5,
            0.30,
        ),
        (
            "near_foot",
            "near_shin",
            (232, 1338),
            [
                (189, 1286),
                (279, 1301),
                (333, 1360),
                (301, 1436),
                (262, 1483),
                (253, 1609),
                (159, 1650),
                (82, 1616),
                (81, 1538),
                (128, 1402),
            ],
            5,
            4,
            0.38,
        ),
    ]
    hero = source.convert("RGBA")
    w, h = hero.size
    if (w, h) != (941, 1672):
        raise ValueError("The registered Madeira layer export must be 941 × 1672")
    rect = (65, 145, 823, 1640)
    rig_size = rect[2] - rect[0], rect[3] - rect[1]
    base = Image.new("RGBA", rig_size)
    base.save(assets / "madeira-joint-base.png")
    rig = []
    for name, parent, pivot, points, z, angle, phase in parts:
        mask = Image.new("L", hero.size)
        ImageDraw.Draw(mask).polygon(points, fill=255)
        isolated = hero.copy()
        isolated.putalpha(ImageChops.multiply(hero.getchannel("A"), mask))
        isolated = isolated.crop(rect)
        box = isolated.getchannel("A").getbbox()
        if box is None:
            raise ValueError(f"Missing image data for joint {name}")
        key = f"madeira-joint-{name}"
        isolated.crop(box).save(assets / f"{key}.png")
        rig.append(
            {
                "name": name,
                "asset": key,
                "parent": parent,
                "pivot": [(pivot[i] - rect[i]) / rig_size[i] for i in range(2)],
                "origin": [box[i] / rig_size[i] for i in range(2)],
                "z": z,
                "limits": [-angle, angle],
                "keys": [
                    [0, 0],
                    [0.30, round(math.sin(math.tau * phase) * angle, 3)],
                    [0.64, round(-math.sin(math.tau * (phase + 0.16)) * angle, 3)],
                    [1, 0],
                ],
            }
        )
    return rect, rig


def madeira_material(assets, source):
    if source is None:
        raise ValueError(
            "Supply the registered Madeira RGBA layers with --madeira-layers"
        )
    metadata = {}
    for name in MADEIRA_LAYERS:
        with Image.open(source / f"{name}.png") as file:
            image = file.convert("RGBA")
        bounds = image.getchannel("A").getbbox()
        if bounds is None:
            raise ValueError(f"Empty Madeira layer {name!r}")
        view = image.crop(bounds)
        clean = Image.new("RGBA", view.size)
        clean.paste(view, mask=view.getchannel("A").point(lambda a: 255 if a else 0))
        clean.save(assets / f"madeira-{name}.png")
        metadata[name] = bounds
        if name == "hero":
            metadata["joint-base"], metadata["rig"] = rig_material(assets, image)
    sized = Image.open(assets / "madeira-coast.png").convert("RGBA")
    scenic = ImageOps.contain(sized, (515, 445), Image.Resampling.LANCZOS)
    profile = paper((528, 502), "#e8d6aa", 3188)
    profile.alpha_composite(scenic, ((528 - scenic.width) // 2, 34))
    draw = ImageDraw.Draw(profile)
    draw.line((27, 471, 501, 471), fill="#7d6653", width=2)
    draw.text((27, 476), "АРХИПЕЛАГ МАДЕЙРА", font=font(15, True), fill="#343b39")
    profile.putalpha(
        polygon_mask(profile.size, [(4, 4), (523, 7), (522, 497), (6, 495)], 45, 3.0)
    )
    profile.save(assets / "madeira-panorama.png")
    end = paper((1080, 1920), "#f1dfb9", 215)
    scenic = ImageOps.contain(sized, (940, 920), Image.Resampling.LANCZOS)
    end.alpha_composite(scenic, ((1080 - scenic.width) // 2, 415))
    draw = ImageDraw.Draw(end)
    ink = "#293731"
    draw.line((99, 190, 981, 190), fill=ink, width=2)
    draw.text((99, 223), "МАДЕЙРА", font=font(26, True), fill=ink)
    draw.text((99, 1345), "Футбольная", font=font(94, True), fill=ink)
    draw.text((99, 1450), "мечта", font=font(94, True), fill=ink)
    draw.line((100, 1607, 982, 1607), fill=ink, width=2)
    end.save(assets / "madeira-end.png")
    return metadata


def parallax_planes(*, y=458, clipped=False):
    ratio = 0.69 if clipped else 1
    return [
        layer("night-panel", 270, y, 466 * ratio, depth=-0.65, z=1, shadow=0.12),
        layer(
            "earth",
            391 if not clipped else 349,
            y - 133 * ratio,
            136 * ratio,
            depth=-0.34,
            z=2,
        ),
        layer(
            "terrain", 270, y + 99 * ratio, 460 * ratio, depth=-0.05, z=3, shadow=0.13
        ),
        layer(
            "moon-card",
            401 if not clipped else 357,
            y + 53 * ratio,
            158 * ratio,
            depth=0.24,
            z=4,
            angle=-10,
            shadow=0.24,
        ),
        layer(
            "astronaut",
            207 if not clipped else 219,
            y + 12 * ratio,
            179 * ratio,
            depth=0.48,
            z=5,
            angle=7,
            shadow=0.31,
        ),
        layer(
            "strip",
            197 if not clipped else 225,
            y + 142 * ratio,
            303 * ratio,
            depth=0.74,
            z=6,
            angle=3,
            shadow=0.21,
        ),
    ]


def plate_showreel(root, metadata):
    old = json.loads((archive.HERE / "photo-showreel.json").read_text())["shots"]
    themes = [0, 2, 1, 0, 2, 3, 0, 0, 2, 0, 1, 0, 1, 2, 2, 3, 1, 0, 0, 2, 1, 1, 0, 0]
    old_shots = dict(zip((1, 2, 3, 4, 5, 6, 8, 10, 13, 15, 21, 24), old))
    sequence = []
    for i, (effect, theme) in enumerate(zip(V2_EFFECTS, themes), 1):
        label_asset(root / "assets", i - 1, theme)
        shot = {"name": effect, "duration": 4.2, "layers": [background(theme)]}
        layers = shot["layers"]
        if i in {1, 2, 3, 5, 6, 10, 13, 24}:
            shot.update(copy.deepcopy(old_shots[i]))
            shot["name"] = effect
            shot["duration"] = 4.2
        elif i == 4:
            layers.append(
                layer(
                    "moon-card",
                    effects=[
                        cue(
                            effect,
                            0.32,
                            3.30,
                            "linear",
                            corner="bottom-right",
                            intensity=217,
                            elasticity=0.37,
                            shadow=0.47,
                        )
                    ],
                )
            )
        elif i == 7:
            layers.append(
                layer(
                    "field",
                    width=400,
                    effects=[
                        cue(effect, 0.50, 2.92, grid=7, intensity=0.99, shadow=0.38)
                    ],
                )
            )
        elif i == 8:
            layers.extend(
                [
                    layer("orbit-guide", 270, 480, 540, screen_space=True),
                    layer(
                        "blank-square",
                        width=415,
                        effects=[
                            cue(
                                effect,
                                0.37,
                                3.40,
                                "linear",
                                svg="disk",
                                detail_svg="disk-detail",
                                fill_asset="lunar-texture",
                                fill_start=0.73,
                                medium="ink",
                                pressure=[
                                    [0, 0.62],
                                    [0.21, 1.45],
                                    [0.4, 0.61],
                                    [0.72, 1.36],
                                    [1, 0.55],
                                ],
                                width=7.4,
                            )
                        ],
                    ),
                ]
            )
        elif i == 9:
            layers.append(
                layer(
                    "blank-square",
                    width=460,
                    effects=[
                        cue(
                            effect,
                            0.25,
                            3.57,
                            "linear",
                            svg="rover-outline",
                            detail_svg="rover-details",
                            texture_asset="rover",
                            width=5.9,
                            spacing=17,
                        )
                    ],
                )
            )
        elif i == 11:
            layers.append(
                layer(
                    "field",
                    width=425,
                    shadow=0.21,
                    effects=[cue(effect, 0.35, 3.25, strokes=8)],
                )
            )
        elif i == 12:
            layers.append(
                layer(
                    "astronaut",
                    width=419,
                    shadow=0.17,
                    effects=[
                        cue(
                            effect,
                            0.3,
                            3.38,
                            sources=[
                                [0.24, 0.46, 0],
                                [0.58, 0.36, 0.17],
                                [0.68, 0.67, 0.28],
                            ],
                            roughness=0.75,
                            softness=0.095,
                        )
                    ],
                )
            )
        elif i == 14:
            layers.append(
                layer(
                    "earthrise",
                    width=465,
                    shadow=0.30,
                    effects=[
                        cue(
                            effect,
                            0.36,
                            3.46,
                            masks=[
                                {
                                    "shape": "ellipse",
                                    "center": [0.34, 0.33],
                                    "radii": [0.30, 0.27],
                                    "duration": 0.67,
                                },
                                {
                                    "shape": "torn",
                                    "center": [0.66, 0.62],
                                    "radii": [0.34, 0.31],
                                    "start": 0.20,
                                    "duration": 0.8,
                                },
                                {
                                    "shape": "svg",
                                    "svg": "mask-shard",
                                    "center": [0.42, 0.68],
                                    "scale": 0.58,
                                    "start": 0.36,
                                    "duration": 0.61,
                                },
                            ],
                        )
                    ],
                )
            )
        elif i == 15:
            layers.extend(
                [
                    layer(
                        "rover",
                        width=376,
                        shadow=0.09,
                        effects=[
                            cue(
                                effect,
                                0.21,
                                3.56,
                                "linear",
                                entrances=[
                                    "unfold",
                                    "flip",
                                    "drop",
                                    "stroke",
                                    "halftone",
                                    "mask",
                                    "under",
                                    "tear",
                                ],
                                grid=[4, 2],
                                intensity=0.81,
                                shadow=0.38,
                            )
                        ],
                    ),
                ]
            )
        elif i == 16:
            layers.extend(
                [
                    layer("madeira-coast", 348, 362, 248, shadow=0.20, angle=-7),
                    layer(
                        "madeira-joint-base",
                        267,
                        477,
                        305,
                        shadow=0.31,
                        effects=[
                            cue(effect, 0.41, 3.22, "linear", rig=metadata["rig"])
                        ],
                    ),
                ]
            )
        elif i == 17:
            layers.extend(
                [
                    layer(
                        "orbit-guide", 270, 480, 540, screen_space=True, opacity=0.60
                    ),
                    layer(
                        "morph-round",
                        width=435,
                        shadow=0.21,
                        effects=[
                            cue(
                                effect,
                                0.40,
                                3.13,
                                asset="morph-diamond",
                                from_svg="disk",
                                to_svg="diamond",
                                from_anchor=[0.5, 0.5],
                                to_anchor=[0.5, 0.5],
                                samples=32,
                            )
                        ],
                    ),
                ]
            )
        elif i == 18:
            layers.extend(
                [
                    layer(
                        "rover",
                        270,
                        433,
                        380,
                        shadow=0.26,
                        effects=[
                            dict(
                                cue(
                                    effect,
                                    0.32,
                                    3.32,
                                    "linear",
                                    fps=9,
                                    jitter=1.75,
                                    rotation=0.55,
                                ),
                                priority=0,
                                channel="clock",
                                fill="none",
                            ),
                            dict(
                                cue(
                                    "cutout_slide",
                                    0.35,
                                    3.25,
                                    "smooth",
                                    offset=[-129, 61],
                                    elasticity=0.40,
                                    angle=19,
                                ),
                                priority=10,
                            ),
                        ],
                        tracks={"rotation": track((0, 0), (2.5, 5), (3.65, -2))},
                    ),
                ]
            )
        elif i == 19:
            for no, (mode, title) in enumerate(
                [
                    ("draw", "ЛУННЫЙ АРХИВ"),
                    ("unfold", "FIELD NOTES"),
                    ("print", "ОТПЕЧАТОК"),
                    ("letters", "LUNAR"),
                    ("words", "КАРТА ЛУНЫ"),
                    ("newsprint", "APOLLO 15"),
                    ("fragments", "ФРАГМЕНТЫ"),
                ]
            ):
                layers.append(
                    layer(
                        "blank-type",
                        270,
                        266 + no * 67,
                        366,
                        effects=[
                            cue(
                                effect,
                                0.19 + no * 0.16,
                                2.33,
                                "linear",
                                text=title,
                                mode=mode,
                                size=45 if mode in {"draw", "newsprint"} else 48,
                                color="#24373d",
                                paper="#e9cf9a",
                            )
                        ],
                    )
                )
        elif i == 20:
            layers.extend(
                [
                    layer("orbit-guide", 270, 480, 540, screen_space=True),
                    layer(
                        "moon",
                        124,
                        543,
                        128,
                        shadow=0.27,
                        effects=[
                            cue(
                                effect,
                                0.30,
                                3.50,
                                "smooth",
                                beziers=[
                                    [[0, 0], [24, -146], [78, -216], [138, -149]],
                                    [[138, -149], [183, -98], [180, 88], [292, 25]],
                                ],
                                orient=True,
                                rotation_cycles=0.34,
                                elasticity=0.72,
                                zoom=0.29,
                                stops=[{"at": 0.52, "hold": 0.12}],
                            )
                        ],
                    ),
                ]
            )
        elif i in {21, 22}:
            layers.extend(parallax_planes())
            shot["camera"] = (
                [
                    cue(
                        effect,
                        0.25,
                        3.62,
                        "smoother",
                        offset=[77, -27],
                        arc=12,
                        zoom=0.17,
                        perspective=0.62,
                    )
                ]
                if i == 21
                else [
                    cue(
                        effect,
                        0.22,
                        3.74,
                        "linear",
                        depths=[0.60, -0.65],
                        return_=True,
                        aperture=17,
                        max_blur=19,
                    )
                ]
            )
            if i == 22:
                shot["camera"][0]["params"]["return"] = shot["camera"][0]["params"].pop(
                    "return_"
                )
        elif i == 23:
            layers.extend(
                [
                    layer("orbit-guide", 270, 480, 540, screen_space=True),
                    layer("moon", 259, 458, 246, angle=12, shadow=0.26),
                ]
            )
            shot["transition"] = {
                **cue(
                    effect,
                    0.54,
                    2.83,
                    "linear",
                    cut_at=0.48,
                    hold=0.13,
                    from_subject={"position": [259, 458], "width": 246, "angle": 12},
                    to_subject={"position": [289, 482], "width": 232, "angle": -8},
                ),
                "to": {
                    "color": "#dfb779",
                    "layers": [
                        background(3),
                        layer("earth", 289, 482, 232, angle=-8, shadow=0.24),
                        layer("strip", 280, 650, 322, angle=-4, shadow=0.16),
                    ],
                },
            }
        shot["overlays"] = [layer(f"detail-{i:02d}", 270, 480, 540, screen_space=True)]
        sequence.append(shot)
    write_json(root / "full-showreel-v2.json", document(root, sequence))


def comparison(root):
    rows = []
    plate = lambda name, width, effect: layer(name, 270, 196, width, effects=[effect])
    cases = {
        "paper_curl": [
            plate(
                "moon-card",
                252,
                cue(
                    "paper_curl",
                    0.7,
                    7.4,
                    "linear",
                    direction="down",
                    corner="bottom-right",
                    intensity=210,
                    elasticity=0.39,
                    shadow=0.44,
                ),
            )
        ],
        "stroke_reveal": [
            plate(
                "blank-square",
                285,
                cue(
                    "stroke_reveal",
                    0.72,
                    7.5,
                    "linear",
                    path=[
                        [
                            0.5 + 0.424 * math.sin(math.tau * i / 22),
                            0.5 - 0.424 * math.cos(math.tau * i / 22),
                        ]
                        for i in range(23)
                    ],
                    svg="disk",
                    detail_svg="disk-detail",
                    medium="pencil",
                    fill_asset="lunar-texture",
                    fill_start=0.74,
                    width=10,
                    pressure=[
                        [0, 0.7],
                        [0.28, 1.55],
                        [0.54, 0.67],
                        [0.79, 1.44],
                        [1, 0.70],
                    ],
                ),
            )
        ],
        "paper_fragment_assembly": [
            plate(
                "rover",
                253,
                cue(
                    "paper_fragment_assembly",
                    0.5,
                    7.63,
                    "linear",
                    entrances=[
                        "unfold",
                        "flip",
                        "drop",
                        "stroke",
                        "halftone",
                        "mask",
                        "under",
                        "tear",
                    ],
                    grid=[4, 2],
                    intensity=0.76,
                    shadow=0.35,
                ),
            )
        ],
        "multi_layer_parallax": parallax_planes(y=202, clipped=True),
    }
    for i, (name, layers) in enumerate(cases.items()):
        row = {
            "name": name,
            "duration": 9.0,
            "color": ["#eddfbd", "#d9dfcc", "#daae78", "#273c48"][i],
            "layers": layers,
        }
        if name == "multi_layer_parallax":
            row["camera"] = [
                cue(
                    name,
                    0.58,
                    7.87,
                    "smoother",
                    offset=[75, -35],
                    arc=12,
                    zoom=0.19,
                    perspective=0.72,
                )
            ]
        rows.append(row)
    write_json(root / "before-after.json", document(root, rows, size=(1080, 784)))


def cinematic(root, metadata):
    unit = 540 / 941
    specs = [
        ("background", -0.84),
        ("coast", -0.59),
        ("yellow_top", -0.52),
        ("red_left", -0.43),
        ("church", -0.34),
        ("red_mid", -0.25),
        ("friends", -0.21),
        ("houses", -0.12),
        ("halftone", -0.08),
        ("pavement", 0.03),
        ("plants", 0.06),
        ("yellow_low", 0.10),
        ("red_low", 0.14),
        ("joint-base", 0.31),
        ("ball", 0.58),
    ]
    times = {
        "coast": (2.66, 4.52),
        "yellow_top": (3.1, 4.45),
        "red_left": (3.14, 4.18),
        "church": (2.32, 4.64),
        "red_mid": (3.22, 5.0),
        "friends": (4.72, 6.18),
        "houses": (3.65, 5.8),
        "halftone": (4.4, 6.4),
        "pavement": (4.02, 6.60),
        "plants": (4.56, 6.58),
        "yellow_low": (4.2, 6.6),
        "red_low": (4.4, 6.61),
    }
    layers = []
    for z, (name, depth) in enumerate(specs):
        left, top, right, bottom = metadata[name]
        x, y = (left + right) * unit / 2, (top + bottom) * unit / 2
        item = layer("madeira-" + name, x, y, (right - left) * unit, depth=depth, z=z)
        if name == "background":
            item.update(position=[270, 480], width=540, screen_space=True)
        elif name in times:
            at, end = times[name]
            item["tracks"] = {"opacity": visible(at, end)}
            if name != "halftone":
                dx = -44 if x < 260 else 48
                item["tracks"]["position"] = track(
                    (0, [dx, 16]), (at, [dx, 16]), (end, [0, 0])
                )
                item["tracks"]["rotation"] = track(
                    (0, 2.6 if dx < 0 else -2.4), (end, 0)
                )
            if name in {"church", "houses", "friends", "coast"}:
                item["effects"] = [
                    cue("halftone_reveal", at, end - at, spacing=22, direction="up")
                ]
                item["shadow"] = 0.14
        elif name == "joint-base":
            item["tracks"] = {
                "position": track(
                    (0, [4, 30]), (5.55, [4, 30]), (9.35, [0, 0]), (13.3, [-5, -10])
                ),
                "rotation": track((0, -1.1), (11.8, 0), (14, 1.2)),
            }
            item["effects"] = [
                dict(
                    cue("puppet_animation", 6.65, 7.2, "linear", rig=metadata["rig"]),
                    priority=10,
                ),
                dict(
                    cue(
                        "halftone_reveal",
                        5.77,
                        3.31,
                        "smoother",
                        spacing=22,
                        direction="up",
                    ),
                    channel="mask",
                    priority=30,
                ),
            ]
            item["shadow"] = 0.23
        elif name == "ball":
            item["tracks"] = {
                "opacity": visible(8.18, 9.12),
                "position": track((0, [-18, -80]), (14.7, [-4, -88])),
                "scale": track((0, 0.77), (14.67, 0.91)),
            }
            item["effects"] = [
                dict(
                    cue(
                        "motion_path",
                        9.12,
                        5.55,
                        "smoother",
                        beziers=[
                            [[0, 0], [18, 10], [27, -6], [38, -16]],
                            [[38, -16], [52, -111], [84, -114], [110, -20]],
                            [[110, -20], [127, 11], [143, -17], [173, -35]],
                        ],
                        rotation_cycles=-1.32,
                        zoom=0.16,
                        stops=[{"at": 0.15, "hold": 0.045}],
                    ),
                    priority=20,
                    channel="position",
                )
            ]
            item["shadow"] = 0.37
        layers.append(item)
    layers.insert(
        1,
        layer(
            "madeira-panorama",
            270,
            410,
            376,
            depth=-0.59,
            z=0.5,
            shadow=0.33,
            tracks={
                "opacity": track((0, 1), (2.29, 1), (4.30, 0)),
                "position": track((0, [0, 0]), (2.21, [0, 0]), (4.47, [110, -102])),
                "scale": track((0, 1), (2.26, 1), (4.50, 0.58)),
            },
            effects=[
                cue(
                    "paper_unfold",
                    0.22,
                    2.72,
                    "smoother",
                    panels=4,
                    intensity=84,
                    shadow=0.29,
                )
            ],
        ),
    )
    title = Image.new("RGBA", (1080, 1920))
    draw = ImageDraw.Draw(title)
    draw.text((99, 176), "Детство на Мадейре", font=font(48, True), fill="#193532")
    draw.line((100, 250, 457, 250), fill="#28423a", width=2)
    title.save(root / "assets" / "madeira-film-title.png")
    film = {
        "name": "madeira",
        "duration": 18,
        "color": "#0db1be",
        "layers": layers,
        "camera": [
            cue(
                "multi_layer_parallax",
                3.08,
                10.4,
                "smoother",
                offset=[-24, -31],
                arc=7,
                zoom=0.105,
                perspective=0.55,
            ),
            cue("camera_push_in", 8.55, 5.85, "smoother", zoom=0.12),
        ],
        "overlays": [
            layer(
                "madeira-film-title",
                270,
                480,
                540,
                screen_space=True,
                tracks={
                    "opacity": track((0, 0), (0.48, 0), (1.23, 1), (3.08, 1), (5.10, 0))
                },
            )
        ],
        "transition": {
            **cue(
                "seamless_transition",
                14.67,
                2.20,
                "smoother",
                shape="ripped",
                direction="right",
                feather=16,
            ),
            "to": {
                "color": "#edd5ad",
                "layers": [layer("madeira-end", 270, 480, 540, screen_space=True)],
            },
        },
    }
    write_json(root / "cinematic-test.json", document(root, [film]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--madeira-layers", type=Path, required=True)
    parser.add_argument("--prepared-archive-assets", type=Path)
    args = parser.parse_args()
    assets = args.output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shared_art(assets, args.prepared_archive_assets)
    metadata = madeira_material(assets, args.madeira_layers)
    plate_showreel(args.output, metadata)
    comparison(args.output)
    cinematic(args.output, metadata)
    if not (args.output / "reference-baseline.txt").exists():
        (args.output / "reference-baseline.txt").write_text(
            "9511fbc7dd41e45dfdbcad804cfe722423a862e2\n", encoding="ascii"
        )


if __name__ == "__main__":
    main()
