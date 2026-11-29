"""Rasterize projected textured 3D strips and small polygonal panels."""

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps


@dataclass(frozen=True)
class Panel:
    texture: Image.Image
    corners: tuple[tuple[float, float, float], ...]
    light: float = 1.0
    back: bool = False


def project(point, focal):
    x, y, z = point
    factor = focal / max(focal * 0.20, focal - z)
    return x * factor, y * factor


def projective_quad(
    image: Image.Image, polygon
) -> tuple[Image.Image, tuple[int, int]] | None:
    left, top = (
        math.floor(min(x for x, _ in polygon)),
        math.floor(min(y for _, y in polygon)),
    )
    right, bottom = (
        math.ceil(max(x for x, _ in polygon)),
        math.ceil(max(y for _, y in polygon)),
    )
    size = right - left, bottom - top
    if min(size) < 1:
        return None
    w, h = image.size
    target = ((0, 0), (w, 0), (w, h), (0, h))
    matrix, values = [], []
    for (x, y), (u, v) in zip(polygon, target):
        x, y = x - left, y - top
        matrix.extend(
            ((x, y, 1, 0, 0, 0, -u * x, -u * y), (0, 0, 0, x, y, 1, -v * x, -v * y))
        )
        values.extend((u, v))
    try:
        coefficients = np.linalg.solve(matrix, values)
    except np.linalg.LinAlgError:
        return None
    warped = image.transform(
        size, Image.Transform.PERSPECTIVE, coefficients, Image.Resampling.BICUBIC
    )
    return warped, (left, top)


def reverse_paper(image, tint):
    cream = Image.new("RGBA", image.size, tint)
    given = ImageOps.colorize(ImageOps.grayscale(image), "#885f4c", tint).convert(
        "RGBA"
    )
    cream = Image.blend(cream, given, 0.17)
    cream.putalpha(image.getchannel("A"))
    return cream


def render_panels(panels, focal, paper_back, shadow=0.0, contact=False):
    if not panels:
        return Image.new("RGBA", (1, 1)), (0.0, 0.0)
    quads = [
        tuple(project(vertex, focal) for vertex in panel.corners) for panel in panels
    ]
    left = math.floor(min(x for quad in quads for x, _ in quad)) - 5
    top = math.floor(min(y for quad in quads for _, y in quad)) - 5
    right = math.ceil(max(x for quad in quads for x, _ in quad)) + 5
    bottom = math.ceil(max(y for quad in quads for _, y in quad)) + 5
    if shadow:
        points = [
            tuple(
                (vx + z * 0.36, vy + z * 0.38)
                for (vx, vy), (_, _, z) in zip(quad, panel.corners)
            )
            for panel, quad in zip(panels, quads)
        ]
        pad = 19
        right = max(right, math.ceil(max(x for quad in points for x, _ in quad)) + pad)
        bottom = max(
            bottom, math.ceil(max(y for quad in points for _, y in quad)) + pad
        )
        left = min(left, math.floor(min(x for quad in points for x, _ in quad)) - pad)
        top = min(top, math.floor(min(y for quad in points for _, y in quad)) - pad)
    result = Image.new("RGBA", (right - left, bottom - top))
    if shadow:
        height = max(abs(z) for panel in panels for _, _, z in panel.corners)
        radius = min(18, 2.4 + height * 0.041) if contact else 7
        strength = shadow * (1 / (1 + height * 0.0018) if contact else 1)
        shadow_mask = Image.new("L", result.size)
        for panel, quad in zip(panels, points):
            polygon = [(x - left, y - top) for x, y in quad]
            alpha = panel.texture.getchannel("A")
            if alpha.getextrema() == (255, 255):
                ImageDraw.Draw(shadow_mask).polygon(polygon, fill=255)
            else:
                mapped = projective_quad(alpha, polygon)
                if mapped:
                    patch, (dx, dy) = mapped
                    box = (dx, dy, dx + patch.width, dy + patch.height)
                    combined = ImageChops.lighter(shadow_mask.crop(box), patch)
                    shadow_mask.paste(combined, (dx, dy))
        shade = Image.new("RGBA", result.size, "#211717")
        shade.putalpha(
            shadow_mask.filter(ImageFilter.GaussianBlur(radius)).point(
                lambda n: round(n * strength)
            )
        )
        result.alpha_composite(shade)
    order = sorted(
        range(len(panels)),
        key=lambda index: sum(vertex[2] for vertex in panels[index].corners),
    )
    for index in order:
        panel = panels[index]
        sheet = (
            reverse_paper(panel.texture, paper_back) if panel.back else panel.texture
        )
        if abs(panel.light - 1) > 0.005:
            shaded = ImageEnhance.Brightness(sheet.convert("RGB")).enhance(panel.light)
            shaded.putalpha(sheet.getchannel("A"))
            sheet = shaded
        quad = [(x - left, y - top) for x, y in quads[index]]
        raster = projective_quad(sheet, quad)
        if raster:
            result.alpha_composite(*raster)
    return result, ((left + right) / 2, (top + bottom) / 2)


def strip_points(image, guide, bins, focal, back, shadow, contact=False):
    """Skin a ruled strip surface with a two-sided paper texture."""
    h = image.height
    panels = []
    for left, right in pairwise(bins):
        if right <= left:
            continue
        x0, z0 = guide(left)
        x1, z1 = guide(right)
        theta = math.atan2(z1 - z0, x1 - x0)
        normal = math.cos(theta)
        light = 0.68 + 0.38 * abs(normal) + 0.19 * math.sin(theta)
        texture = image.crop((left, 0, right, h))
        panels.append(
            Panel(
                texture,
                ((x0, -h / 2, z0), (x1, -h / 2, z1), (x1, h / 2, z1), (x0, h / 2, z0)),
                max(0.42, min(1.19, light)),
                normal < 0,
            )
        )
    return render_panels(panels, focal, back, shadow, contact)


def mask_image(image: Image.Image, mask: Image.Image) -> Image.Image:
    result = image.copy()
    result.putalpha(ImageChops.multiply(image.getchannel("A"), mask))
    return result
