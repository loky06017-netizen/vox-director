"""A fold mesh with shared vertices and projected texture triangles."""

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .core import smooth, unit
from .geometry import mask_image, project, reverse_paper


def triangle_patch(texture, uv, points):
    left, top = np.floor(np.min(points, axis=0)).astype(int)
    right, bottom = np.ceil(np.max(points, axis=0)).astype(int) + 1
    if right <= left or bottom <= top:
        return None
    local = points - (left, top)
    matrix = np.column_stack([local, np.ones(3)])
    try:
        mapping = np.linalg.solve(matrix, np.asarray(uv)).T.ravel()
    except np.linalg.LinAlgError:
        return None
    image = texture.transform(
        (right - left, bottom - top),
        Image.Transform.AFFINE,
        mapping,
        Image.Resampling.BICUBIC,
    )
    alpha = Image.new("L", image.size)
    ImageDraw.Draw(alpha).polygon([tuple(p) for p in local], fill=255)
    return mask_image(image, alpha), (int(left), int(top))


def crumple_mesh(width, height, cells, amount, seed):
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(
        np.linspace(0, width, cells + 1), np.linspace(0, height, cells + 1)
    )
    uv = np.stack([xx, yy], axis=-1)
    vertices = np.concatenate(
        [uv - [width / 2, height / 2], np.zeros_like(xx)[..., None]], axis=-1
    )
    xy = vertices[:, :, :2]
    angular = rng.uniform(-math.pi, math.pi, 5)
    offsets = rng.uniform(-0.29, 0.29, 5) * min(width, height)
    ridge = np.zeros_like(xx)
    for angle, offset in zip(angular, offsets):
        across = (
            xy[:, :, 0] * math.cos(angle) + xy[:, :, 1] * math.sin(angle) - offset
        ) / min(width, height)
        ridge += 0.4 / (1 + 40 * abs(across))
    depth_folds = (0.12 + ridge + 0.2 * (-1) ** (np.indices(xx.shape).sum(0))) * min(
        width, height
    )
    vertices[:, :, 2] = depth_folds * amount
    jitter = rng.uniform(-1, 1, xy.shape) * min(width, height) / cells * 0.36
    vertices[:, :, :2] = xy * (1 - 0.54 * amount) + jitter * amount
    # Two rounds of bounded nearest-neighbour length correction preserve shared
    # creases while allowing compression in projection.
    for _ in range(2):
        for axis in (0, 1):
            differences = np.diff(vertices, axis=axis)
            lengths = np.linalg.norm(differences, axis=-1, keepdims=True)
            rest = (height if axis == 0 else width) / cells
            correction = (
                differences
                * (lengths - rest)
                / np.maximum(lengths, 1e-4)
                * (0.09 * amount)
            )
            if axis == 0:
                vertices[:-1] += correction
                vertices[1:] -= correction
            else:
                vertices[:, :-1] += correction
                vertices[:, 1:] -= correction
    return uv, vertices


@lru_cache(maxsize=16)
def grid_triangles(cells):
    cells_indices = []
    for y in range(cells):
        for x in range(cells):
            a = y * (cells + 1) + x
            b, c, d = a + 1, a + cells + 2, a + cells + 1
            cells_indices.extend(
                ((a, b, d), (b, c, d)) if (x + y) % 2 else ((a, b, c), (a, c, d))
            )
    return tuple(cells_indices)


def minimum_projected_area(mesh, cells, focal):
    projected = np.array([project(v, focal) for v in mesh.reshape(-1, 3)])
    a, b, c = projected[np.asarray(grid_triangles(cells))].transpose(1, 0, 2)
    u, v = b - a, c - a
    return float(np.min(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]))


@lru_cache(maxsize=64)
def crumple_limit(width, height, cells, focal, seed):
    """Stop before the first near-zero projected triangle for this sheet."""
    floor = 0.065 * width * height / cells**2
    prev = 0.0
    for amount in np.linspace(0.015, 1, 80):
        _, mesh = crumple_mesh(width, height, cells, amount, seed)
        if minimum_projected_area(mesh, cells, focal) < floor:
            before, after = prev, amount
            for _ in range(12):
                mid = (before + after) / 2
                _, mesh = crumple_mesh(width, height, cells, mid, seed)
                if minimum_projected_area(mesh, cells, focal) < floor:
                    after = mid
                else:
                    before = mid
            return float(before * 0.98)
        prev = amount
    return 1.0


def crumple_surface(pose, p, args, ctx):
    if p <= 1e-5:
        return pose
    image = pose.image
    w, h = image.size
    if min(w, h) < 3 or image.getchannel("A").getbbox() is None:
        return pose
    cells = min(9, max(3, int(args.get("grid", 6))))
    intensity = unit(float(args.get("intensity", 0.91)))
    seed = ctx.seed + int(args.get("seed", 44))
    focal = max(w, h) * max(1.4, float(args.get("perspective", 2.8)))
    if ctx.refined:
        intensity = min(intensity, crumple_limit(w, h, cells, focal, seed))
    factor = smooth(p) * intensity
    uv, mesh = crumple_mesh(w, h, cells, factor, seed)
    vertices = mesh.reshape(-1, 3)
    texture = uv.reshape(-1, 2)
    surface = np.asarray([project(vertex, focal) for vertex in vertices])
    left, top = np.floor(surface.min(0)).astype(int) - 24
    right, bottom = np.ceil(surface.max(0)).astype(int) + 34
    size = (right - left, bottom - top)
    canvas = Image.new("RGBA", size)
    back = reverse_paper(image, args.get("back", "#eacda4"))
    local = surface - (left, top)
    triangles = grid_triangles(cells)
    order = sorted(triangles, key=lambda indices: np.mean(vertices[list(indices), 2]))
    for tri in order:
        idx = list(tri)
        a, b, c = vertices[idx]
        normal = np.cross(b - a, c - a)
        normal = normal / max(1e-6, np.linalg.norm(normal))
        amount = 0.73 + 0.45 * abs(normal[2]) + 0.31 * normal[1] - 0.24 * normal[0]
        patch = triangle_patch(
            image if normal[2] >= 0 else back, texture[idx], local[idx]
        )
        if patch:
            art, position = patch
            light = ImageEnhance.Brightness(art).enhance(max(0.40, min(1.24, amount)))
            canvas.alpha_composite(light, position)
    shadow_strength = unit(float(args.get("shadow", 0.30)))
    if shadow_strength:
        backdrop = Image.new("RGBA", canvas.size)
        shade = Image.new("RGBA", canvas.size, "#2d2525")
        shade.putalpha(
            canvas.getchannel("A")
            .filter(ImageFilter.GaussianBlur(7 + factor * 6))
            .point(lambda n: round(n * shadow_strength))
        )
        backdrop.alpha_composite(shade, (5, round(7 + factor * 8)))
        backdrop.alpha_composite(canvas)
        canvas = backdrop
    return replace(
        pose,
        image=canvas,
        origin=(
            pose.origin[0] + (left + right) / 2,
            pose.origin[1] + (top + bottom) / 2,
        ),
    )
