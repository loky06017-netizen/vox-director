"""Prepare original paper layouts around the included NASA archival photographs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from collage_motion.reveal import sketch

from .build_showreel import font, paper, polygon_mask

HERE = Path(__file__).resolve().parent

SIZE = (1080, 1920)
INK = "#172934"
CREAM = "#f4e7cd"
BLUE = "#b6d1d0"
AMBER = "#e4b575"
ACCENT = "#d2583e"
PHOTO_DIR = HERE / "photos"
LABELS = (
    ("Разворачивание бумаги", "PAPER UNFOLD"),
    ("Складывание бумаги", "PAPER FOLD"),
    ("Разворачивание рулона", "PAPER ROLL"),
    ("Загибание края", "PAPER CURL"),
    ("Перелистывание страницы", "PAGE TURN"),
    ("Разрыв бумаги", "PAPER TEAR"),
    ("Прорисовка контура", "STROKE REVEAL"),
    ("Превращение рисунка в фотографию", "SKETCH TO PHOTO"),
    ("Проявление через растровые точки", "HALFTONE REVEAL"),
    ("Сборка коллажа из фрагментов", "FRAGMENT ASSEMBLY"),
    ("Многоплановый параллакс", "MULTI-LAYER PARALLAX"),
    ("Переход между композициями", "COMPOSITION TRANSITION"),
)
THEMES = (0, 2, 1, 0, 2, 3, 1, 0, 1, 2, 1, 0)


def torn_edges(image, vertices, seed, roughness=3.5):
    image.putalpha(polygon_mask(image.size, vertices, seed, roughness))
    return image


def load_photo(name):
    with Image.open(PHOTO_DIR / name) as file:
        return ImageOps.exif_transpose(file).convert("RGB")


def print_grade(image, cool=False):
    photo = ImageEnhance.Contrast(image).enhance(1.08)
    if cool:
        blue = ImageOps.colorize(ImageOps.grayscale(photo), "#17242b", "#eaddc0")
        photo = Image.blend(photo, blue, 0.34)
    return photo


def print_plate(
    photo, title, index, *, size=(770, 800), center=(0.5, 0.50), tint=CREAM, cool=False
):
    w, h = size
    art = paper(size, tint, 100 + index)
    draw = ImageDraw.Draw(art)
    draw.line((40, 48, 135, 48), fill=ACCENT, width=8)
    draw.text((154, 33), title, font=font(21, True), fill=INK)
    draw.text(
        (w - 38, 33), f"PL. {index:02}", font=font(20, True), fill=INK, anchor="ra"
    )
    photo = ImageOps.fit(
        print_grade(photo, cool),
        (w - 76, h - 133),
        Image.Resampling.LANCZOS,
        centering=center,
    )
    art.paste(photo, (38, 76))
    draw.line((39, h - 43, w - 39, h - 43), fill=INK, width=1)
    draw.text((40, h - 35), "LUNAR FIELD NOTES  /  NASA", font=font(13, True), fill=INK)
    return torn_edges(
        art, [(7, 7), (w - 9, 11), (w - 10, h - 12), (9, h - 6)], 73 + index
    )


def frame_labels(index):
    label, english = LABELS[index]
    dark = THEMES[index] == 1
    primary = CREAM if dark else INK
    secondary = "#dec6a1" if dark else "#47595a"
    accent = "#f58d65" if dark else "#a23d2c"
    art = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(art)
    left, right = 107, 973
    draw.line((left, 143, right, 143), fill=secondary, width=2)
    draw.text((left, 171), "COLLAGE MOTION ENGINE", font=font(25, True), fill=primary)
    draw.text(
        (left, 213), "SHOWREEL  /  LUNAR FIELD NOTES", font=font(19), fill=secondary
    )
    draw.text(
        (right, 171),
        f"{index + 1:02} / 12",
        font=font(26, True),
        fill=accent,
        anchor="ra",
    )
    draw.line((left, 1530, right, 1530), fill=secondary, width=2)
    heading = font(48, True)
    if heading.getlength(label) > right - left:
        heading = font(int(48 * (right - left) / heading.getlength(label)), True)
    draw.text((left, 1561), label, font=heading, fill=primary)
    draw.text((left + 1, 1643), english, font=font(20, True), fill=accent)
    draw.text(
        (left + 1, 1744), "АРХИВНЫЕ ФОТОГРАФИИ NASA", font=font(17), fill=secondary
    )
    return art


def nightfield():
    art = paper(SIZE, INK, 542)
    layer = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(layer)
    rng = np.random.default_rng(718)
    for x, y, radius in zip(
        rng.integers(130, 950, 137),
        rng.integers(270, 1500, 137),
        rng.uniform(0.6, 2.2, 137),
    ):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#81928e")
    for radius in (128, 201, 306, 418):
        bounds = (540 - radius, 906 - radius, 540 + radius, 906 + radius)
        draw.arc(bounds, 167, 293, fill="#597172", width=2)
        draw.arc(bounds, 8, 102, fill="#597172", width=2)
    art.alpha_composite(layer)
    return art


def lunar_disk(photo):
    size = (720, 720)
    # Crop out the credits from the bottom-left outside the disk.
    surface = ImageOps.fit(
        photo.crop((13, 9, 710, 706)), (672, 672), Image.Resampling.LANCZOS
    )
    art = Image.new("RGBA", size)
    circular = Image.new("L", size)
    ImageDraw.Draw(circular).ellipse((26, 26, 694, 694), fill=255)
    art.paste(print_grade(surface, cool=True), (24, 24))
    art.putalpha(circular)
    return art


def earth_disk(photo):
    # Isolate the illuminated disk from the original, preserving its aspect.
    view = photo.crop((456, 427, 633, 564)).convert("RGBA")
    channels = np.asarray(view)[:, :, :3].max(axis=2).astype(np.float32)
    alpha = Image.fromarray(
        (np.clip((channels - 13) / 29, 0, 1) * 255).astype(np.uint8)
    )
    view.putalpha(alpha)
    globe = view.crop(alpha.getbbox())
    return globe.resize(
        (465, round(globe.height * 465 / globe.width)), Image.Resampling.LANCZOS
    )


def terrain(earthrise):
    size = (990, 455)
    scene = ImageOps.fit(
        earthrise.crop((0, 747, 960, 960)),
        size,
        Image.Resampling.LANCZOS,
        centering=(0.5, 0.70),
    )
    scene = print_grade(scene, cool=True).convert("RGBA")
    path = [
        (6, 175),
        (145, 163),
        (251, 181),
        (356, 150),
        (474, 152),
        (598, 184),
        (689, 191),
        (785, 205),
        (882, 201),
        (987, 246),
        (989, 446),
        (8, 447),
    ]
    return torn_edges(scene, path, 112, 4.2)


def paper_strip():
    size = (592, 140)
    strip = torn_edges(
        paper(size, "#da684f", 720),
        [(3, 28), (218, 14), (590, 6), (588, 125), (21, 137)],
        46,
        3,
    )
    label = Image.new("RGBA", size)
    draw = ImageDraw.Draw(label)
    draw.line((20, 79, 568, 49), fill="#f2d7ba", width=3)
    return Image.alpha_composite(strip, label)


def empty_folio():
    size = (650, 800)
    art = paper(size, CREAM, 698)
    draw = ImageDraw.Draw(art)
    draw.text((43, 36), "LUNAR FIELD NOTES", font=font(23, True), fill=INK)
    draw.line((44, 92, 602, 92), fill="#9f9d86", width=2)
    for y in range(154, 722, 34):
        draw.line((48, y, 596, y), fill="#c2b690", width=1)
    draw.line((60, 130, 60, 747), fill="#c08372", width=2)
    return torn_edges(art, [(8, 7), (641, 9), (644, 790), (9, 793)], 792)


def mounted_album(photos):
    earth, rover, panel = photos
    size = (780, 820)
    art = paper(size, "#c5d2c8", 782)
    draw = ImageDraw.Draw(art)
    draw.text((40, 41), "LUNAR SURVEY  /  CONTACT SHEET", font=font(22, True), fill=INK)
    draw.line((41, 87, 734, 87), fill=INK, width=2)
    for index, (image, w, h, pos, angle) in enumerate(
        (
            (earth, 416, 413, (34, 117), -6),
            (rover, 431, 420, (298, 184), 8),
            (panel, 443, 310, (162, 481), -3),
        )
    ):
        piece = paper((w, h), CREAM, index + 321)
        shot = ImageOps.fit(
            print_grade(image, cool=True), (w - 33, h - 36), Image.Resampling.LANCZOS
        )
        piece.paste(shot, (16, 16))
        torn_edges(
            piece, [(5, 4), (w - 6, 8), (w - 7, h - 6), (4, h - 7)], 326 + index, 3.1
        )
        art.alpha_composite(
            piece.rotate(angle, Image.Resampling.BICUBIC, expand=True), pos
        )
    return torn_edges(art, [(10, 10), (767, 7), (770, 807), (8, 811)], 316, 4.4)


def prepare(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    earth = load_photo("earthrise.jpg")
    rover = load_photo("apollo15-lrv.webp")
    field = load_photo("apollo17.webp")
    astronaut = load_photo("apollo11-descent.webp")
    near_side = load_photo("moon-nearside-lroc-pia14011.webp")
    plates = {
        "earthrise": print_plate(
            earth, "EARTHRISE  /  APOLLO 8", 1, center=(0.54, 0.59)
        ),
        "rover": print_plate(rover, "LUNAR ROVER  /  APOLLO 15", 2, cool=True),
        "field": print_plate(field, "FIELD STATION  /  APOLLO 17", 3, size=(710, 840)),
        "astronaut": print_plate(
            astronaut, "DESCENT STAGE  /  APOLLO 11", 4, cool=True
        ),
        "moon-card": print_plate(
            near_side, "LUNAR NEARSIDE  /  LROC", 5, tint="#e6d2a8"
        ),
    }
    for name, image in plates.items():
        image.save(assets / f"{name}.png")
    sketch(plates["astronaut"]).save(assets / "astronaut-drawing.png")
    lunar_disk(near_side).save(assets / "moon.png")
    earth_disk(earth).save(assets / "earth.png")
    terrain(earth).save(assets / "terrain.png")
    paper_strip().save(assets / "strip.png")
    empty_folio().save(assets / "folio.png")
    night = nightfield()
    night.save(assets / "night.png")
    panel = night.crop((65, 451, 1015, 1401))
    torn_edges(panel, [(5, 11), (944, 7), (939, 938), (8, 942)], 501).save(
        assets / "night-panel.png"
    )
    mounted_album((earth, rover, astronaut)).save(assets / "album.png")
    for index, color in enumerate((CREAM, INK, BLUE, AMBER)):
        paper(SIZE, color, 421 + index * 19).save(assets / f"stock-{index}.png")
    for index in range(len(LABELS)):
        frame_labels(index).save(assets / f"label-{index + 1:02}.png")
    (output / "showreel.json").write_bytes((HERE / "photo-showreel.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)


if __name__ == "__main__":
    main()
