"""Original paper tests assembled from existing textures and local vector drawings."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .build_showreel import font, paper, polygon_mask


def image(path):
    with Image.open(path) as source:
        return source.convert("RGBA")


def stock(size, color, seed):
    return paper(size, color, seed).convert("RGBA")


def svg(assets, name, path, w=1000, h=1000):
    (assets / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><path d="{path}"/></svg>\n'
    )


def prepared_silhouette(assets, name, size, points, texture, colors):
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).polygon(
        [(round(x * size[0]), round(y * size[1])) for x, y in points], fill=255
    )
    shade = ImageOps.fit(ImageOps.grayscale(texture), size, Image.Resampling.LANCZOS)
    art = ImageOps.colorize(shade, *colors).convert("RGBA")
    art.putalpha(mask)
    art.save(assets / f"{name}.png")


def paper_card(assets, name, color, rule, label, seed, *, crop=None):
    size = (420, 485)
    art = stock(size, color, seed)
    draw = ImageDraw.Draw(art)
    draw.line((26, 31, 394, 31), fill=rule, width=3)
    draw.text((26, 50), label, font=font(37, True), fill=rule)
    for number, y in enumerate(range(106, 448, 17)):
        endpoint = 391 - (number * 29 + 47) % 142
        draw.line((27, y, endpoint, y), fill=rule, width=1 + (number % 4 == 0))
    if crop:
        photo = ImageOps.fit(
            image(assets / f"{crop}.png"), (357, 235), Image.Resampling.LANCZOS
        )
        art.alpha_composite(photo, (31, 107))
    draw.line((27, 451, 392, 451), fill=rule, width=2)
    art.putalpha(
        polygon_mask(size, [(6, 6), (412, 9), (415, 480), (7, 475)], seed + 14, 3.1)
    )
    art.save(assets / f"{name}.png")


def rig_art(assets):
    """Stable pivots in a 560×660 coordinate system shared by every rigid part."""
    canvas = (560, 660)
    Image.new("RGBA", canvas).save(assets / "r-test-rig.png")
    source = image(assets / "madeira-background.png")
    palette = {
        "pants": ("#283139", "#6a7276"),
        "sock": ("#746759", "#eddfc0"),
        "shoe": ("#161c1a", "#576356"),
        "trim": ("#8d3823", "#d09060"),
    }
    parts = [
        (
            "hips",
            None,
            (271, 137),
            [
                (137, 65),
                (338, 66),
                (380, 179),
                (332, 234),
                (261, 220),
                (210, 228),
                (155, 199),
            ],
            "pants",
            3,
            [-7, 7],
        ),
        (
            "far_upper",
            "hips",
            (312, 171),
            [
                (277, 146),
                (378, 166),
                (382, 246),
                (357, 343),
                (301, 363),
                (276, 317),
                (275, 251),
            ],
            "pants",
            0,
            [-38, 30],
        ),
        (
            "far_shin",
            "far_upper",
            (328, 327),
            [(293, 301), (360, 299), (368, 393), (350, 511), (302, 518), (290, 410)],
            "sock",
            0,
            [-34, 33],
        ),
        (
            "far_foot",
            "far_shin",
            (324, 492),
            [
                (298, 469),
                (347, 475),
                (367, 505),
                (419, 523),
                (425, 554),
                (304, 555),
                (282, 541),
            ],
            "shoe",
            1,
            [-20, 20],
        ),
        (
            "near_upper",
            "hips",
            (208, 176),
            [
                (158, 150),
                (260, 148),
                (282, 220),
                (266, 319),
                (231, 362),
                (168, 334),
                (149, 281),
            ],
            "pants",
            4,
            [-55, 48],
        ),
        (
            "near_shin",
            "near_upper",
            (205, 321),
            [(169, 295), (249, 298), (237, 441), (227, 506), (177, 511), (160, 420)],
            "sock",
            4,
            [-42, 40],
        ),
        (
            "near_foot",
            "near_shin",
            (199, 492),
            [
                (173, 469),
                (229, 472),
                (247, 509),
                (314, 524),
                (328, 554),
                (174, 555),
                (154, 537),
            ],
            "shoe",
            5,
            [-27, 27],
        ),
    ]
    rows = []
    for index, (name, parent, pivot, polygon, material, z, limits) in enumerate(parts):
        key = f"r-test-{name}"
        lw, lt = np.min(polygon, axis=0) - 5
        lr, lb = np.max(polygon, axis=0) + 6
        size = (int(lr - lw), int(lb - lt))
        texture = ImageOps.fit(
            ImageOps.grayscale(source), size, Image.Resampling.LANCZOS
        )
        art = ImageOps.colorize(texture, *palette[material]).convert("RGBA")
        d = ImageDraw.Draw(art)
        if material == "pants":
            d.line(
                (size[0] * 0.65, 0, size[0] * 0.72, size[1]), fill="#b1674d", width=7
            )
            d.line(
                (size[0] * 0.62, 0, size[0] * 0.69, size[1]), fill="#2c332f", width=2
            )
        if material == "sock":
            for sy in (44, 53, 62, size[1] - 16):
                d.line((7, sy, size[0] - 4, sy), fill="#746158", width=2)
        if material == "shoe":
            d.line(
                (5, size[1] - 15, size[0] - 7, size[1] - 15), fill="#bb8a52", width=4
            )
            for shift in (0, 10, 20):
                d.line((53 + shift, 44, 63 + shift, 37), fill="#dcc9a5", width=2)
        mask = polygon_mask(
            size, [(int(x - lw), int(y - lt)) for x, y in polygon], 207 + index, 1.25
        )
        art.putalpha(mask)
        art.save(assets / f"{key}.png")
        if name == "near_foot":
            lifted = art.copy()
            stripe = Image.new("RGBA", size, "#9a5544")
            stripe.putalpha(art.getchannel("A"))
            lifted = Image.blend(lifted, stripe, 0.18)
            lifted.save(assets / "r-test-near_foot-strike.png")
        props = {
            "name": name,
            "asset": key,
            "pivot": [pivot[0] / canvas[0], pivot[1] / canvas[1]],
            "origin": [int(lw) / canvas[0], int(lt) / canvas[1]],
            "z": z,
            "limits": limits,
        }
        if parent is not None:
            props.update(parent=parent, min_overlap=16)
        if name == "far_foot":
            props["markers"] = {"sole": [350 / canvas[0], 548 / canvas[1]]}
        if name == "near_foot":
            props["markers"] = {"toe": [315 / canvas[0], 537 / canvas[1]]}
        rows.append(props)
    return rows


def make_art(assets: Path):
    for name, size in (
        ("r-blank", (640, 640)),
        ("r-architectural", (620, 730)),
        ("r-action-space", (780, 820)),
        ("r-text", (690, 110)),
    ):
        Image.new("RGBA", size).save(assets / f"{name}.png")
    svg(
        assets,
        "r-bell-shape",
        "M 230,895 L 230,397 182,397 182,349 290,258 290,192 333,192 333,71 365,34 "
        "401,76 401,192 443,192 443,258 570,345 570,396 526,396 526,898 Z "
        "M 304,513 Q 377,370 448,513 L 448,650 304,650 Z "
        "M 306,738 L 350,738 350,805 306,805 Z M 401,738 L 448,738 448,805 401,805 Z "
        "M 521,887 L 521,620 698,470 889,617 889,887 Z "
        "M 645,706 Q 694,622 742,706 L 742,822 645,822 Z",
    )
    svg(
        assets,
        "r-bell-lines",
        "M 238,409 L 521,409 M 238,421 L 514,421 M 190,365 L 561,365 "
        "M 309,257 L 421,257 M 364,39 L 364,236 M 385,228 L 385,337 M 315,280 L 225,347 "
        "M 497,364 L 471,342 M 238,699 L 518,699 M 247,832 L 519,832 "
        "M 572,633 L 699,517 853,640 M 575,665 L 856,665 M 574,856 L 852,856",
    )
    svg(
        assets,
        "r-draw-ball",
        "M 500,150 C 693,150 850,307 850,500 S 693,850 500,850 150,693 150,500 307,150 500,150 Z",
    )
    svg(
        assets,
        "r-ball-seams",
        "M 390,411 L 506,347 628,423 594,552 455,581 Z M 506,347 L 510,151 M 628,423 L 819,380 "
        "M 594,552 Q 703,622 754,746 M 455,581 L 340,786 M 390,411 L 230,330",
    )
    svg(
        assets,
        "r-annotation",
        "M 90,752 C 149,673 221,679 296,641 428,577 513,487 693,364 "
        "M 589,374 Q 651,381 704,350 L 651,457",
    )
    svg(
        assets,
        "r-rim",
        "M 160,489 C 276,151 700,45 873,335 987,559 661,931 372,847 258,814 211,651 160,489 Z",
    )
    r = assets / "r-morph-round.png"
    circle = [
        (
            0.5 + 0.34 * math.sin(i * math.tau / 64),
            0.5 - 0.34 * math.cos(i * math.tau / 64),
        )
        for i in range(64)
    ]
    diamond = [(0.50, 0.14), (0.87, 0.5), (0.50, 0.86), (0.13, 0.5)]
    arrow = [
        (0.48, 0.17),
        (0.87, 0.5),
        (0.48, 0.83),
        (0.48, 0.64),
        (0.16, 0.64),
        (0.16, 0.36),
        (0.48, 0.36),
    ]
    prepared_silhouette(
        assets,
        r.stem,
        (460, 460),
        circle,
        image(assets / "moon.png"),
        ("#343e43", "#d4cec0"),
    )
    prepared_silhouette(
        assets,
        "r-morph-diamond",
        (460, 460),
        diamond,
        image(assets / "field.png"),
        ("#784332", "#e2bb72"),
    )
    prepared_silhouette(
        assets,
        "r-morph-arrow",
        (460, 460),
        arrow,
        image(assets / "rover.png"),
        ("#182833", "#9db9af"),
    )
    paper_card(
        assets, "r-news", "#e2ca96", "#323733", "ILHA", 1875, crop="madeira-coast"
    )
    paper_card(
        assets, "r-news-red", "#bd5137", "#f8e6bf", "CAMPO", 1927, crop="madeira-ball"
    )
    paper_card(assets, "r-tag", "#e6d7af", "#514336", "EDIÇÃO", 1943)
    backdrop = stock((1080, 1920), "#d9c3a1", 1471)
    draw = ImageDraw.Draw(backdrop)
    for i in range(8):
        top = 317 + i * 145
        draw.line((85, top, 1000, top), fill="#a38d70", width=2)
    backdrop.save(assets / "r-warm-stage.png")
    flat = Image.new("RGBA", (780, 820))
    sizes = [
        ("r-news", 0.33, 0.41, 0.53),
        ("madeira-church", 0.66, 0.41, 0.31),
        ("r-news-red", 0.49, 0.68, 0.44),
    ]
    for name, x, y, width in sizes:
        art = image(assets / f"{name}.png")
        art = art.resize(
            (round(width * 780), round(width * 780 * art.height / art.width)),
            Image.Resampling.LANCZOS,
        )
        flat.alpha_composite(
            art, (round(x * 780 - art.width / 2), round(y * 820 - art.height / 2))
        )
    flat.save(assets / "r-legacy-layout.png")
    return {
        "rig": rig_art(assets),
        "circle": circle,
        "diamond": diamond,
        "arrow": arrow,
    }
