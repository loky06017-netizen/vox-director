"""Kinetic typography using real TrueType outlines and raster glyph masks."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from functools import lru_cache

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from .core import register, smooth
from .marks import ink_layer, line_mask, paper_tooth
from .vectors import ContourPen


def face_for(text, size, font_name, max_width):
    font = ImageFont.truetype(font_name, size)
    width = font.getlength(text)
    if width > max_width:
        font = ImageFont.truetype(font_name, max(8, int(size * max_width / width)))
    return font


@lru_cache(maxsize=8)
def glyph_paths(font_name, characters):
    outlines = {}
    with TTFont(font_name) as font_file:
        cmap = font_file.getBestCmap()
        font_units = font_file["head"].unitsPerEm
        glyphs = font_file.getGlyphSet()
        for char in set(characters):
            name = cmap.get(ord(char))
            if not name:
                raise ValueError(f"Font has no glyph for {char!r}")
            pen = ContourPen(glyphs, step=font_units / 46)
            glyphs[name].draw(pen)
            pen.endPath()
            outlines[char] = pen.contours
    return font_units, outlines


def outlines(text, font, size, x, y):
    w, h = size
    units, glyphs = glyph_paths(font.path, text)
    scale = font.size / units
    paths = []
    for i, char in enumerate(text):
        origin = x + font.getlength(text[:i])
        paths.extend(
            tuple(((origin + u * scale) / w, (y - v * scale) / h) for u, v in contour)
            for contour in glyphs[char]
        )
    return tuple(paths)


def printed_text(image, text, font, x, y, color, p, seed, coarse=False):
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).text((x, y), text, font=font, fill=255, anchor="ls")
    if p < 1 or coarse:
        h, w = image.height, image.width
        raw = np.asarray(mask, dtype=np.float32)
        tooth = paper_tooth((w, h), seed).astype(np.float32) / 255
        xx = np.linspace(0, 1, w)[None, :]
        spread = np.clip((p * 1.37 - xx - 0.14 * tooth) / 0.19, 0, 1)
        if coarse:
            yy, zz = np.ogrid[:h, :w]
            spread *= 0.78 + 0.22 * np.cos((zz + yy * 0.63) * 1.45) ** 2
        mask = Image.fromarray(np.uint8(raw * spread))
    return ink_layer(image.size, color, mask)


@register("kinetic_typography")
def kinetic_typography(pose, p, args, ctx):
    from .paper import paper_fragment_assembly, paper_unfold

    mode = args.get("mode", "letters")
    text = args.get("text", "АРХИВ / NOTES")
    if not text or "\n" in text:
        raise ValueError("Kinetic typography uses one line per layer")
    size = pose.image.size
    w, h = size
    font = face_for(
        text,
        max(8, int(args.get("size", h * 0.52))),
        args.get("font", "DejaVuSans-Bold.ttf"),
        w * 0.90,
    )
    if any(
        char != " " and glyph_paths(font.path, text)[1].get(char) is None
        for char in text
    ):
        raise ValueError("Typeface does not cover supplied text")
    x = (w - font.getlength(text)) / 2
    y = h * float(args.get("baseline", 0.68))
    color = args.get("color", "#192c37")
    seed = ctx.seed + int(args.get("seed", 71))
    if mode == "draw":
        paths = outlines(text, font, size, x, y)
        matte = line_mask(
            size, paths, p, max(1, font.size * 0.040), seed, "ink", 0.19, 0.39
        )
        art = ink_layer(size, color, matte)
        if p > 0.79 and args.get("fill", True):
            fill = printed_text(pose.image, text, font, x, y, color, 1, seed)
            fill.putalpha(
                fill.getchannel("A").point(
                    lambda n: round(n * smooth((p - 0.79) / 0.21))
                )
            )
            art.alpha_composite(fill)
        return replace(pose, image=art)
    if mode in {"letters", "words"}:
        units = (
            list(enumerate(text))
            if mode == "letters"
            else [(m.start(), m[0]) for m in re.finditer(r"\S+", text)]
        )
        art = Image.new("RGBA", size)
        mask = Image.new("L", size)
        draw = ImageDraw.Draw(mask)
        for order, (index, glyph) in enumerate(units):
            delay = 0.57 * order / max(1, len(units) - 1)
            q = smooth((p - delay) / 0.43)
            if q:
                baseline = (
                    y
                    + (1 - q) * font.size * 0.29
                    + math.sin(math.pi * 2 * q) * (1 - q) * font.size * 0.055
                )
                draw.text(
                    (x + font.getlength(text[:index]), baseline),
                    glyph,
                    font=font,
                    fill=round(255 * q),
                    anchor="ls",
                )
        art.alpha_composite(ink_layer(size, color, mask))
        return replace(pose, image=art)
    if mode in {"print", "newsprint"}:
        print_ = printed_text(
            pose.image, text, font, x, y, color, p, seed, mode == "newsprint"
        )
        if mode == "print":
            return replace(pose, image=print_)
        stock = Image.new("RGBA", size, args.get("paper", "#e9d5a9"))
        rules = ImageDraw.Draw(stock)
        rules.line((w * 0.045, h * 0.14, w * 0.955, h * 0.14), fill="#665945", width=1)
        rules.line((w * 0.045, h * 0.86, w * 0.955, h * 0.86), fill="#665945", width=1)
        stock.alpha_composite(print_)
        return replace(pose, image=stock)
    if mode in {"unfold", "fragments"}:
        stock = Image.new("RGBA", size, args.get("paper", "#f4deab"))
        stock.alpha_composite(
            printed_text(pose.image, text, font, x, y, color, 1, seed)
        )
        backed = replace(pose, image=stock)
        if mode == "unfold":
            return paper_unfold(
                backed, p, {"panels": 3, "intensity": 76, "shadow": 0.25}, ctx
            )
        return paper_fragment_assembly(
            backed, p, {"grid": [4, 2], "intensity": 0.57}, ctx
        )
    raise ValueError(f"Unknown kinetic typography mode {mode!r}")
