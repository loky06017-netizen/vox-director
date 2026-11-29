"""Create the showreel's original print artwork and copy its editable timeline."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SIZE = (1080, 1920)
INK = "#153241"
PAPER = "#f4e5cb"
BLUE = "#294ab0"
PERSIMMON = "#ed5939"
TURQUOISE = "#169da5"
YELLOW = "#f4bb42"

LABELS = [
    ("01", "PAPER", "UNFOLD", "СКЛАДКИ РАЗВОРАЧИВАЮТСЯ ПО ОСЯМ", "paper"),
    ("02", "PAPER", "FOLD", "СГИБ МЕНЯЕТ СИЛУЭТ И ТЕНЬ", "paper"),
    ("03", "PAPER", "ROLL", "РУЛОН РАСКРЫВАЕТ ЛИСТ ПО ДУГЕ", "paper"),
    ("04", "PAPER", "CURL", "КРАЙ ПРИПОДНИМАЕТСЯ И ЗАГИБАЕТСЯ", "paper"),
    ("05", "PAPER", "TEAR", "РАЗРЫВ ОТКРЫВАЕТ НИЖНИЙ СЛОЙ", "paper"),
    ("06", "PAGE", "TURN", "ЛИСТ ПЕРЕВОРАЧИВАЕТСЯ В ПЕРСПЕКТИВЕ", "paper"),
    ("07", "FRAGMENT", "ASSEMBLY", "ФРАГМЕНТЫ СХОДЯТСЯ С РАЗНЫХ СТОРОН", "paper"),
    ("08", "STROKE", "REVEAL", "ШТРИХ ДВИЖЕТСЯ ПО ДЛИНЕ КОНТУРА", "ink"),
    ("09", "HAND DRAW", "REVEAL", "ЛИНИИ ПРОЯВЛЯЮТСЯ ОТДЕЛЬНЫМИ ШТРИХАМИ", "ink"),
    ("10", "HALFTONE", "REVEAL", "ИЗОБРАЖЕНИЕ СОБИРАЕТСЯ ИЗ РАСТРОВЫХ ТОЧЕК", "ink"),
    ("11", "CUTOUT", "DROP", "ВЫРЕЗКА ПАДАЕТ, ПРУЖИНИТ И ОСЕДАЕТ", "depth"),
    ("12", "MULTI-LAYER", "PARALLAX", "ПЛАНЫ СМЕЩАЮТСЯ С РАЗНОЙ СКОРОСТЬЮ", "depth"),
]


def font(size, display=False):
    candidates = (
        ("DejaVuSansCondensed-Bold.ttf", "DejaVuSans-Bold.ttf")
        if display
        else ("DejaVuSans.ttf",)
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def paper(size, color, seed):
    from PIL import ImageColor

    rng = np.random.default_rng(seed)
    w, h = size
    base = ImageColor.getrgb(color)
    grain = rng.normal(0, 2.4, (h, w)).astype(np.float32)
    clouds = Image.fromarray(
        rng.integers(16, 224, (max(3, h // 69), max(3, w // 69)), dtype=np.uint8)
    )
    broad = (
        np.asarray(clouds.resize(size, Image.Resampling.BICUBIC), dtype=np.float32)
        - 125
    ) * 0.065
    rgb = np.clip(
        np.asarray(base, dtype=float)[None, None, :] + (grain + broad)[:, :, None],
        0,
        255,
    )
    art = Image.fromarray(rgb.astype(np.uint8)).convert("RGBA")
    draw = ImageDraw.Draw(art)
    for i in range(w * h // 920):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        d = int(rng.integers(-15, 15))
        shade = tuple(max(0, min(255, value + d)) for value in base)
        draw.line(
            (x, y, x + int(rng.integers(1, 6)), y + int(rng.integers(-1, 2))),
            fill=shade,
        )
    return art


def polygon_mask(size, points, seed, rough=2.3):
    rng = random.Random(seed)
    rim = []
    for a, b in zip(points, points[1:] + points[:1]):
        n = max(1, math.ceil(math.dist(a, b) / 10))
        for i in range(n):
            q = i / n
            rim.append(
                (
                    a[0] + (b[0] - a[0]) * q + rng.uniform(-rough, rough),
                    a[1] + (b[1] - a[1]) * q + rng.uniform(-rough, rough),
                )
            )
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).polygon(rim, fill=255)
    return mask


def cut(size, vertices, color, seed):
    piece = paper(size, color, seed)
    piece.putalpha(polygon_mask(size, vertices, seed))
    return piece


def dots(draw, bounds, radius, pitch, color):
    x0, y0, x1, y1 = bounds
    for j, y in enumerate(range(y0, y1, pitch)):
        for x in range(x0 + (j % 2) * pitch // 2, x1, pitch):
            factor = 0.35 + 0.65 * (y - y0) / max(1, y1 - y0)
            r = radius * factor
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def card(variant):
    w, h = 754, 778
    primary, accent, bottom = (
        (BLUE, PERSIMMON, "#162859") if variant == 0 else (TURQUOISE, YELLOW, "#11676d")
    )
    page = paper((w, h), PAPER, 101 + variant)
    draw = ImageDraw.Draw(page)
    draw.rectangle((31, 31, w - 32, h - 32), fill=primary)
    piece = paper((w - 64, h - 64), primary, 65 + variant)
    page.alpha_composite(piece, (32, 32))
    draw = ImageDraw.Draw(page)
    draw.ellipse((365, 112, 657, 404), fill=accent)
    dots(draw, (370, 233, 650, 398), 2.2, 10, "#183640")
    summit = [
        (30, 478),
        (196, 353),
        (282, 394),
        (387, 288),
        (478, 336),
        (570, 367),
        (720, 433),
        (720, 710),
        (30, 710),
    ]
    page.alpha_composite(
        cut(page.size, summit, "#566a83" if variant == 0 else "#749481", 89 + variant)
    )
    slope = [
        (31, 523),
        (133, 490),
        (238, 424),
        (321, 451),
        (415, 419),
        (537, 499),
        (717, 549),
        (718, 739),
        (31, 739),
    ]
    page.alpha_composite(cut(page.size, slope, bottom, 52 + variant))
    draw = ImageDraw.Draw(page)
    for shift in (0, 13, 30, 50, 76, 100):
        points = [
            (56, 587 + shift),
            (246, 571 + shift),
            (377, 585 + shift),
            (520, 575 + shift),
            (698, 568 + shift),
        ]
        draw.line(points, fill="#9fadc0" if variant == 0 else "#b6c5ac", width=2)
    draw.polygon([(246, 538), (259, 340), (306, 338), (320, 539)], fill=PAPER)
    draw.polygon([(245, 344), (282, 308), (320, 343)], fill=accent)
    draw.rectangle((259, 346, 303, 374), fill="#203a53")
    draw.polygon([(253, 434), (309, 417), (313, 454), (252, 470)], fill=accent)
    draw.line((40, 91, 714, 91), fill=PAPER, width=2)
    draw.text(
        (52, 47),
        "MERIDIAN  /  FIELD STUDY" if variant == 0 else "TIDELINE  /  FIELD STUDY",
        fill=PAPER,
        font=font(20, True),
    )
    draw.text((65, 682), "36°  /  PAPER & INK", fill=PAPER, font=font(17))
    mask = polygon_mask(
        page.size, [(4, 5), (748, 7), (749, 769), (5, 774)], 991 + variant, 3.7
    )
    page.putalpha(mask)
    return page


def landscape_pieces():
    size = (810, 718)
    coast = cut(
        size,
        [
            (12, 408),
            (93, 375),
            (189, 409),
            (365, 261),
            (471, 316),
            (584, 225),
            (696, 304),
            (796, 347),
            (795, 682),
            (11, 686),
        ],
        "#647b91",
        147,
    )
    near = cut(
        size,
        [
            (5, 521),
            (167, 470),
            (315, 520),
            (471, 471),
            (588, 536),
            (801, 496),
            (803, 708),
            (5, 711),
        ],
        "#153b68",
        151,
    )
    foreshore = ImageDraw.Draw(near)
    for offset in (0, 17, 41, 69, 97):
        foreshore.line(
            (
                (15, 573 + offset),
                (193, 561 + offset),
                (399, 589 + offset),
                (592, 574 + offset),
                (791, 582 + offset),
            ),
            fill="#82a5bb",
            width=3,
        )
    disk = Image.new("RGBA", size)
    rgba = paper(size, PERSIMMON, 472)
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).ellipse((451, 81, 731, 361), fill=255)
    rgba.putalpha(mask)
    disk.alpha_composite(rgba)
    specks = Image.new("RGBA", size)
    dots(ImageDraw.Draw(specks), (505, 254, 725, 356), 3.2, 12, "#a82b20")
    specks.putalpha(Image.composite(specks.getchannel("A"), Image.new("L", size), mask))
    disk.alpha_composite(specks)
    tower_points = [
        (269, 636),
        (284, 375),
        (276, 370),
        (313, 327),
        (349, 369),
        (342, 374),
        (366, 634),
    ]
    tower = cut(size, tower_points, PAPER, 368)
    details = Image.new("RGBA", size)
    draw = ImageDraw.Draw(details)
    draw.polygon(((271, 374), (314, 328), (354, 370)), fill=PERSIMMON)
    draw.polygon(((280, 467), (348, 451), (352, 501), (277, 516)), fill=PERSIMMON)
    draw.rectangle((294, 375, 332, 418), fill=INK)
    draw.line((313, 378, 313, 412), fill=PAPER, width=3)
    details.putalpha(
        Image.composite(
            details.getchannel("A"), Image.new("L", size), tower.getchannel("A")
        )
    )
    tower.alpha_composite(details)
    return {"disk": disk, "coast": coast, "near": near, "tower": tower}


def typography(row, style):
    index, before, after, tagline, _ = row
    ground, accent, label = style
    plate = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(plate)
    draw.line((104, 121, 978, 121), fill=label, width=2)
    draw.text((104, 150), "COLLAGE MOTION ENGINE", font=font(26, True), fill=label)
    draw.text((976, 151), f"{index} / 12", font=font(26, True), fill=label, anchor="ra")
    face = font(117, True)
    for line, y, color in ((before, 214, ground), (after, 345, accent)):
        if face.getlength(line) > 867:
            face = font(round(117 * 867 / face.getlength(line)), True)
        draw.text((98, y), line, font=face, fill=color)
    draw.line((103, 1577, 977, 1577), fill=label, width=2)
    draw.text((104, 1613), tagline, font=font(26, True), fill=ground)
    draw.text(
        (104, 1692),
        "MOTION STUDIES    /    PAPER · INK · DEPTH",
        font=font(20),
        fill=label,
    )
    return plate


def opening():
    plate = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(plate)
    draw.line((107, 141, 975, 141), fill=PAPER, width=2)
    draw.text(
        (105, 165), "A CATALOGUE OF MOTION STUDIES", font=font(24, True), fill=PAPER
    )
    for label, y in (("COLLAGE", 244), ("MOTION", 380), ("ENGINE", 517)):
        draw.text(
            (94, y), label, font=font(141, True), fill=PAPER if y < 500 else YELLOW
        )
    draw.text((102, 1617), "SHOWREEL", font=font(122, True), fill=PAPER)
    draw.text(
        (112, 1768), "12 EFFECTS  /  PAPER · INK · DEPTH", font=font(23), fill=PAPER
    )
    return plate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    options = parser.parse_args()
    output = options.directory
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    paper(SIZE, PAPER, 31).save(assets / "cream.png")
    paper(SIZE, INK, 43).save(assets / "ink.png")
    paper(SIZE, "#d8ab59", 58).save(assets / "ochre.png")
    paper(SIZE, "#d5ded0", 57).save(assets / "reed.png")
    for index, name in enumerate(("meridian", "tideline")):
        card(index).save(assets / f"{name}.png")
    for name, art in landscape_pieces().items():
        art.save(assets / f"{name}.png")
    opening().save(assets / "title.png")
    styles = (
        (INK, "#bb411e", "#73624f"),
        (PAPER, "#ffb955", "#ccba9f"),
        (INK, "#a13631", "#71502d"),
        (INK, "#285f78", "#4a625c"),
    )
    themes = (0, 3, 1, 0, 2, 3, 1, 0, 3, 1, 2, 3)
    for row, theme in zip(LABELS, themes):
        typography(row, styles[theme]).save(assets / f"label-{row[0]}.png")
    transparent = Image.new("RGBA", (810, 718))
    transparent.save(assets / "blank.png")
    (output / "showreel.json").write_bytes((HERE / "showreel.json").read_bytes())


if __name__ == "__main__":
    main()
