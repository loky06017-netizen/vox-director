"""Read local SVG geometry and sample curves without a browser engine."""

from __future__ import annotations

import math
import re
from itertools import pairwise
from xml.etree import ElementTree

import numpy as np
from fontTools.misc.transform import Identity
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen
from fontTools.svgLib.path import parse_path
from fontTools.svgLib.path.shapes import PathBuilder

NUMBERS = re.compile(r"[-+]?(?:[0-9]*\.[0-9]+|[0-9]+\.?)(?:[eE][-+]?\d+)?")
TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^)]*)\)")


def numbers(value):
    return [float(v) for v in NUMBERS.findall(value)]


class ContourPen(BasePen):
    def __init__(self, glyphs=None, step=3):
        super().__init__(glyphs)
        self.contours = []
        self.points = []
        self.step = max(0.05, step)

    def _moveTo(self, p):
        self._endPath()
        self.points.append(p)

    def _lineTo(self, p):
        self.points.append(p)

    def _curveToOne(self, a, b, c):
        start = self.points[-1]
        length = math.dist(start, a) + math.dist(a, b) + math.dist(b, c)
        n = min(180, max(6, math.ceil(length / self.step)))
        for t in (i / n for i in range(1, n + 1)):
            q = 1 - t
            self.points.append(
                tuple(
                    q**3 * x + 3 * q * q * t * y + 3 * q * t * t * z + t**3 * w
                    for x, y, z, w in zip(start, a, b, c)
                )
            )

    def _qCurveToOne(self, a, b):
        start = self.points[-1]
        length = math.dist(start, a) + math.dist(a, b)
        n = min(140, max(5, math.ceil(length / self.step)))
        for t in (i / n for i in range(1, n + 1)):
            q = 1 - t
            self.points.append(
                tuple(
                    q * q * x + 2 * q * t * y + t * t * z
                    for x, y, z in zip(start, a, b)
                )
            )

    def _closePath(self):
        if self.points and self.points[-1] != self.points[0]:
            self.points.append(self.points[0])
        self._endPath()

    def _endPath(self):
        if len(self.points) > 1:
            self.contours.append(tuple(self.points))
        self.points = []


def transform_value(value):
    matrix = Identity
    for op, text in TRANSFORM.findall(value):
        values = numbers(text)
        if op == "matrix" and len(values) == 6:
            matrix = matrix.transform(values)
        elif op == "translate" and 1 <= len(values) <= 2:
            matrix = matrix.translate(values[0], values[1] if len(values) == 2 else 0)
        elif op == "scale" and 1 <= len(values) <= 2:
            matrix = matrix.scale(*values)
        elif op == "rotate" and len(values) in (1, 3):
            angle = math.radians(values[0])
            x, y = values[1:] if len(values) == 3 else (0, 0)
            matrix = matrix.translate(x, y).rotate(angle).translate(-x, -y)
        elif op in {"skewX", "skewY"} and len(values) == 1:
            angle = math.radians(values[0])
            matrix = matrix.skew(angle, 0) if op == "skewX" else matrix.skew(0, angle)
        else:
            raise ValueError(f"Unsupported SVG transform {op}({text})")
    return matrix


def read_svg(path):
    root = ElementTree.parse(path).getroot()
    if root.tag.split("}")[-1] != "svg":
        raise ValueError(f"Expected an SVG root in {path}")
    view = numbers(root.get("viewBox", ""))
    if len(view) == 4:
        x, y, w, h = view
    else:
        width, height = numbers(root.get("width", "")), numbers(root.get("height", ""))
        if not width or not height:
            raise ValueError(f"SVG {path} needs a viewBox or numeric dimensions")
        x, y, w, h = 0, 0, width[0], height[0]
    if min(w, h) <= 0:
        raise ValueError(f"Invalid SVG dimensions in {path}")
    pen = ContourPen(step=max(w, h) / 350)

    def visit(node, parent):
        tag = node.tag.split("}")[-1]
        if node.get("display") == "none" or tag in {
            "defs",
            "clipPath",
            "mask",
            "metadata",
            "title",
            "desc",
        }:
            return
        parent = parent.transform(transform_value(node.get("transform", "")))
        if tag in {"path", "line", "rect", "circle", "ellipse", "polygon", "polyline"}:
            element = ElementTree.Element(
                tag,
                {
                    key: value
                    for key, value in node.attrib.items()
                    if key != "transform"
                },
            )
            builder = PathBuilder()
            builder.add_path_from_element(element)
            for segment in builder.paths:
                parse_path(segment, TransformPen(pen, parent))
                pen.endPath()
        for child in node:
            visit(child, parent)

    visit(root, Identity)
    return tuple(
        tuple(((u - x) / w, (v - y) / h) for u, v in contour)
        for contour in pen.contours
    )


def path_points(ctx, options, *, plural="paths", single="path", vector="svg"):
    if vector in options:
        name = options[vector]
        if name not in ctx.vectors:
            raise ValueError(f"Unknown SVG asset {name!r}")
        return ctx.vectors[name]
    if plural in options:
        return tuple(tuple(tuple(p) for p in path) for path in options[plural])
    if single in options:
        return (tuple(tuple(point) for point in options[single]),)
    return ()


def pixels(path, size):
    return [(float(x) * size[0], float(y) * size[1]) for x, y in path]


def resample(points, spacing):
    """Return regularly spaced points along a piecewise linear arc-length table."""
    values = np.asarray(points, dtype=np.float64)
    if len(values) < 2:
        return values
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(values, axis=0), axis=1))]
    full = distances[-1]
    if full < 1e-6:
        return values[:1]
    units = min(4096, max(2, math.ceil(full / spacing) + 1))
    steps = np.linspace(0, full, units)
    return np.stack([np.interp(steps, distances, axis) for axis in values.T], axis=1)


def bezier_points(curves, steps=32):
    """Flatten joined cubic Bézier segments, preserving both endpoints."""
    parts = []
    for index, segment in enumerate(curves):
        if len(segment) != 4:
            raise ValueError("Each cubic needs four [x,y] control points")
        a, b, c, d = (np.asarray(point, dtype=float) for point in segment)
        if index and not np.allclose(a, parts[-1][-1], atol=1e-6):
            raise ValueError("Adjacent cubic segments must share their endpoint")
        u = np.linspace(0, 1, steps + 1)[index != 0 :][:, None]
        v = 1 - u
        parts.append(v**3 * a + 3 * v * v * u * b + 3 * v * u * u * c + u**3 * d)
    return np.concatenate(parts) if parts else np.empty((0, 2))


def polygon_closed(path):
    return len(path) > 3 and math.dist(path[0], path[-1]) < 0.018


def arc_lengths(points):
    return [math.dist(a, b) for a, b in pairwise(points)]
