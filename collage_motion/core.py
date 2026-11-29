"""Timeline, effect registry, and scene compositing for Collage Motion Engine."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageColor, ImageFilter, ImageOps

from .catalog import GEOMETRY, MASKS


def unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def smooth(value: float) -> float:
    value = unit(value)
    return value * value * (3 - 2 * value)


def spring(value: float, strength: float = 0.17) -> float:
    value = unit(value)
    return value + strength * math.sin(math.tau * value) * math.sin(math.pi * value)


EASINGS = {
    "linear": unit,
    "smooth": smooth,
    "smoother": lambda t: t * t * t * (t * (6 * t - 15) + 10),
    "in": lambda t: t * t,
    "out": lambda t: 1 - (1 - t) ** 3,
    "spring": spring,
}


@dataclass(frozen=True)
class Pose:
    image: Image.Image
    x: float
    y: float
    scale: float = 1.0
    angle: float = 0.0
    opacity: float = 1.0
    depth: float = 0.0
    shadow: float = 0.0
    lift: float = 0.0
    blur: float = 0.0
    screen_space: bool = False
    time: float = 0.0
    # Offsets stay anchored to the original full-size surface.
    origin: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class Camera:
    x: float = 0.0
    y: float = 0.0
    zoom: float = 1.0
    yaw: float = 0.0
    focus: float | None = None
    aperture: float = 0.0
    perspective: float = 0.0
    focus_limit: float = 40.0


@dataclass(frozen=True)
class Context:
    assets: Mapping[str, Image.Image]
    seed: int
    vectors: Mapping = field(default_factory=dict)
    cache: OrderedDict = field(default_factory=OrderedDict, compare=False, repr=False)

    def remember(self, key, build):
        if key not in self.cache:
            self.cache[key] = build()
            if len(self.cache) > 24:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]


@dataclass(frozen=True)
class Effect:
    name: str
    function: Callable
    target: str


EFFECTS: dict[str, Effect] = {}


def register(name: str, *, target: str = "layer"):
    """Register an effect taking (pose_or_camera, progress, options, context)."""
    if target not in ("layer", "camera"):
        raise ValueError(f"Unknown target {target!r}")

    def add(function):
        if name in EFFECTS:
            raise ValueError(f"Duplicate effect {name!r}")
        EFFECTS[name] = Effect(name, function, target)
        return function

    return add


@dataclass(frozen=True)
class Cue:
    effect: Effect
    start: float
    end: float
    easing: Callable
    reverse: bool
    options: dict
    priority: int = 0
    channel: str = "style"
    fill: str = "both"

    @classmethod
    def parse(cls, value: dict, target: str) -> Cue:
        name = value["effect"]
        if name not in EFFECTS or EFFECTS[name].target != target:
            raise ValueError(f"Unknown {target} effect {name!r}")
        start = float(value.get("start", 0))
        length = float(value["duration"])
        speed = float(value.get("speed", 1))
        easing = value.get("ease", "smooth")
        if (
            not all(map(math.isfinite, (start, length, speed)))
            or start < 0
            or length <= 0
            or speed <= 0
        ):
            raise ValueError(
                f"{name}: start must be nonnegative and duration/speed positive"
            )
        if easing not in EASINGS:
            raise ValueError(f"{name}: unknown easing {easing!r}")
        fill = value.get("fill", "both")
        if fill not in {"both", "none", "forwards", "backwards"}:
            raise ValueError(f"{name}: invalid fill {fill!r}")
        default_channel = (
            "geometry" if name in GEOMETRY else "mask" if name in MASKS else target
        )
        channel = value.get("channel", default_channel)
        allowed = {
            "layer",
            "camera",
            "geometry",
            "position",
            "scale",
            "rotation",
            "opacity",
            "mask",
            "style",
            "clock",
        }
        if channel not in allowed:
            raise ValueError(f"{name}: invalid animation channel {channel!r}")
        return cls(
            EFFECTS[name],
            start,
            start + length / speed,
            EASINGS[easing],
            bool(value.get("reverse", False)),
            dict(value.get("params", {})),
            int(value.get("priority", 0)),
            channel,
            fill,
        )

    def progress(self, t: float) -> float:
        value = self.easing(unit((t - self.start) / (self.end - self.start)))
        return 1 - value if self.reverse else value

    def apply(self, state, t: float, ctx: Context):
        if t < self.start and self.fill not in {"both", "backwards"}:
            return state
        if t > self.end and self.fill not in {"both", "forwards"}:
            return state
        return self.effect.function(state, self.progress(t), self.options, ctx)


@dataclass(frozen=True)
class Track:
    property: str
    times: tuple[float, ...]
    values: tuple[tuple[float, ...], ...]
    easings: tuple[Callable, ...]

    @classmethod
    def parse(cls, name, keys):
        widths = {
            "position": 2,
            "scale": 1,
            "rotation": 1,
            "opacity": 1,
            "depth": 1,
            "shadow": 1,
            "lift": 1,
            "blur": 1,
        }
        if name not in widths or not keys:
            raise ValueError(f"Unknown or empty property track {name!r}")
        times, values, easings = [], [], []
        for key in keys:
            time = float(key["time"])
            if not math.isfinite(time) or time < 0 or (times and time <= times[-1]):
                raise ValueError(
                    f"{name}: track times must be nonnegative and strictly increasing"
                )
            raw = key["value"]
            value = tuple(map(float, raw if isinstance(raw, list) else [raw]))
            if len(value) != widths[name] or not all(map(math.isfinite, value)):
                raise ValueError(f"{name}: invalid keyframe value")
            if name in {"scale", "opacity", "shadow", "blur"} and value[0] < 0:
                raise ValueError(f"{name}: values must be nonnegative")
            ease = key.get("ease", "smooth")
            if ease not in EASINGS:
                raise ValueError(f"{name}: unknown easing {ease!r}")
            times.append(time)
            values.append(value)
            easings.append(EASINGS[ease])
        return cls(name, tuple(times), tuple(values), tuple(easings))

    def apply(self, pose):
        index = bisect_right(self.times, pose.time)
        if index == 0:
            value = self.values[0]
        elif index == len(self.times):
            value = self.values[-1]
        else:
            low, high = self.times[index - 1 : index + 1]
            p = self.easings[index]((pose.time - low) / (high - low))
            value = tuple(
                a + (b - a) * p
                for a, b in zip(self.values[index - 1], self.values[index])
            )
        name = self.property
        if name == "position":
            return replace(pose, x=pose.x + value[0], y=pose.y + value[1])
        if name in {"scale", "opacity"}:
            return replace(pose, **{name: getattr(pose, name) * value[0]})
        if name == "rotation":
            return replace(pose, angle=pose.angle + value[0])
        return replace(pose, **{name: value[0]})


def sort_cues(cues, target):
    results = tuple(
        sorted(
            (Cue.parse(effect, target) for effect in cues), key=lambda cue: cue.priority
        )
    )
    # Legacy serialized lists keep their original order and composition semantics.
    authored = any("channel" in item or "priority" in item for item in cues)
    if authored and target == "layer":
        geometry = [cue for cue in results if cue.channel == "geometry"]
        for index, a in enumerate(geometry):
            for b in geometry[index + 1 :]:
                if a.priority == b.priority and max(a.start, b.start) < min(
                    a.end, b.end
                ):
                    raise ValueError(
                        "Overlapping geometry cues require distinct priorities"
                    )
    return results


@dataclass(frozen=True)
class Layer:
    base: Pose
    cues: tuple[Cue, ...]
    tracks: tuple[Track, ...] = ()
    order: float | None = None

    def evaluate(self, t: float, ctx: Context):
        stamp = replace(self.base, time=t)
        for cue in self.cues:
            stamp = cue.apply(stamp, stamp.time, ctx)
        for track in self.tracks:
            stamp = track.apply(stamp)
        return stamp

    def draw(
        self, canvas: Image.Image, t: float, camera: Camera, ctx: Context, factor: float
    ):
        stamp = self.evaluate(t, ctx)
        if stamp.opacity > 0 and stamp.scale > 0:
            paint(canvas, stamp, camera, factor)


@dataclass(frozen=True)
class Composition:
    color: tuple[int, ...]
    layers: tuple[Layer, ...]
    camera: tuple[Cue, ...]
    depth_order: bool = False


@dataclass(frozen=True)
class CompositionTransition:
    cue: Cue
    destination: Composition


@dataclass(frozen=True)
class Shot:
    frames: int
    composition: Composition
    shutter: float
    samples: int
    transition: CompositionTransition | None
    overlays: tuple[Layer, ...]


def hold_images(paths: dict, folder: Path) -> dict[str, Image.Image]:
    images = {}
    for name, relative in paths.items():
        with Image.open(folder / relative) as file:
            images[name] = ImageOps.exif_transpose(file).convert("RGBA")
    return images


def parse_layer(description: dict, assets: dict, presets=None) -> Layer:
    presets = presets or {}
    selected = description.get("presets", [])
    cues = []
    tracks = {}
    for name in selected:
        if name not in presets:
            raise ValueError(f"Unknown preset {name!r}")
        cues.extend(presets[name].get("effects", []))
        tracks.update(presets[name].get("tracks", {}))
    cues.extend(description.get("effects", []))
    tracks.update(description.get("tracks", {}))
    image = assets[description["asset"]]
    x, y = map(float, description["position"])
    scale = float(description.get("width", image.width)) / image.width
    if not all(map(math.isfinite, (x, y, scale))) or scale <= 0:
        raise ValueError("Layer position must be finite and width positive")
    pose = Pose(
        image,
        x,
        y,
        scale,
        float(description.get("angle", 0)),
        float(description.get("opacity", 1)),
        float(description.get("depth", 0)),
        float(description.get("shadow", 0)),
        screen_space=bool(description.get("screen_space", False)),
    )
    return Layer(
        pose,
        sort_cues(cues, "layer"),
        tuple(Track.parse(name, keys) for name, keys in tracks.items()),
        float(description["z"]) if "z" in description else None,
    )


class Timeline:
    """A frame-addressable timeline with independent layer tracks per shot."""

    def __init__(self, document: dict, directory: Path = Path(".")):
        if document.get("version") != 1:
            raise ValueError("A scene must declare version 1")
        self.width, self.height = map(int, document["size"])
        self.fps = int(document["fps"])
        self.design_width = float(document.get("design_width", self.width))
        if min(self.width, self.height, self.fps, self.design_width) <= 0:
            raise ValueError("Width, height, design width and FPS must be positive")
        if self.width % 2 or self.height % 2:
            raise ValueError("MP4 canvas dimensions must be even")
        from .vectors import read_svg

        paths = {
            name: read_svg(directory / relative)
            for name, relative in document.get("vectors", {}).items()
        }
        self.context = Context(
            hold_images(document["assets"], directory),
            int(document.get("seed", 17)),
            paths,
        )
        self.presets = document.get("presets", {})
        self._backgrounds = OrderedDict()
        self.shots = tuple(self.parse_shot(row) for row in document["shots"])
        self.frames = sum(shot.frames for shot in self.shots)
        if not self.frames:
            raise ValueError("A scene must have at least one shot")

    def parse_shot(self, row: dict) -> Shot:
        frames = round(float(row["duration"]) * self.fps)
        samples = int(row.get("motion_samples", 1))
        shutter = float(row.get("shutter", 0.5))
        if frames <= 0 or samples not in range(1, 9) or not 0 <= shutter <= 1:
            raise ValueError("Shot length, motion samples or shutter is invalid")
        transition = None
        if "transition" in row:
            value = row["transition"]
            if value["effect"] not in {"seamless_transition", "match_cut"}:
                raise ValueError(
                    "A composition transition must use seamless_transition or match_cut"
                )
            cue = Cue.parse(value, "layer")
            if cue.end > frames / self.fps:
                raise ValueError("The composition transition extends beyond its shot")
            transition = CompositionTransition(cue, self.parse_composition(value["to"]))
        overlays = tuple(
            parse_layer(
                dict(layer, screen_space=True), self.context.assets, self.presets
            )
            for layer in sorted(
                row.get("overlays", []), key=lambda layer: layer.get("z", 0)
            )
        )
        return Shot(
            frames, self.parse_composition(row), shutter, samples, transition, overlays
        )

    def parse_composition(self, row: dict) -> Composition:
        key = "depth" if row.get("depth_order") else "z"
        layers = sorted(
            row["layers"], key=lambda layer: layer.get("z", layer.get(key, 0))
        )
        return Composition(
            ImageColor.getcolor(row.get("color", "#f5ead4"), "RGBA"),
            tuple(
                parse_layer(layer, self.context.assets, self.presets)
                for layer in layers
            ),
            sort_cues(row.get("camera", []), "camera"),
            bool(row.get("depth_order", False)),
        )

    def frame(self, index: int) -> Image.Image:
        if not 0 <= index < self.frames:
            raise IndexError(index)
        for shot in self.shots:
            if index < shot.frames:
                break
            index -= shot.frames
        t = index / self.fps
        if shot.samples == 1:
            return self.draw(shot, t)
        result = None
        for step in range(shot.samples):
            shift = ((step + 0.5) / shot.samples - 0.5) * shot.shutter / self.fps
            sample = self.draw(
                shot, min((shot.frames - 1) / self.fps, max(0, t + shift))
            )
            result = (
                sample
                if result is None
                else Image.blend(result, sample, 1 / (step + 1))
            )
        return result

    def draw(self, shot: Shot, t: float) -> Image.Image:
        from .camera import registered_cut, transition_frames

        transition = shot.transition
        amount = transition.cue.progress(t) if transition else 0
        if transition and transition.cue.effect.name == "match_cut":
            options = transition.cue.options
            cut = unit(float(options.get("cut_at", 0.5)))
            if amount < cut:
                canvas = self.draw_composition(shot.composition, t)
            else:
                canvas = self.draw_composition(transition.destination, t)
                canvas = registered_cut(
                    canvas,
                    amount,
                    cut,
                    options,
                    self.width / self.design_width,
                    transition.destination.color,
                )
        elif amount >= 1:
            canvas = self.draw_composition(transition.destination, t)
        else:
            canvas = self.draw_composition(shot.composition, t)
            if amount > 0:
                other = self.draw_composition(transition.destination, t)
                canvas = transition_frames(
                    canvas, other, amount, transition.cue.options
                )
        camera = Camera()
        factor = self.width / self.design_width
        for layer in shot.overlays:
            layer.draw(canvas, t, camera, self.context, factor)
        return canvas

    def static_background(self, composition, factor):
        key = id(composition)
        cached = self._backgrounds.get(key)
        if cached is not None:
            self._backgrounds.move_to_end(key)
            return cached
        canvas = Image.new("RGBA", (self.width, self.height), composition.color)
        count = 0
        for layer in composition.layers:
            if (
                layer.cues
                or layer.tracks
                or (composition.camera and not layer.base.screen_space)
            ):
                break
            layer.draw(canvas, 0, Camera(), self.context, factor)
            count += 1
        self._backgrounds[key] = (canvas, count)
        if len(self._backgrounds) > 5:
            self._backgrounds.popitem(last=False)
        return canvas, count

    def draw_composition(self, composition: Composition, t: float) -> Image.Image:
        camera = Camera()
        for cue in composition.camera:
            camera = cue.apply(camera, t, self.context)
        factor = self.width / self.design_width
        if composition.depth_order and any(
            track.property == "depth" and layer.order is None
            for layer in composition.layers
            for track in layer.tracks
        ):
            canvas = Image.new("RGBA", (self.width, self.height), composition.color)
            poses = [
                (layer.order, layer.evaluate(t, self.context))
                for layer in composition.layers
            ]
            order = lambda item: item[1].depth if item[0] is None else item[0]
            for _, pose in sorted(poses, key=order):
                if pose.opacity > 0 and pose.scale > 0:
                    paint(canvas, pose, camera, factor)
            return canvas
        background, first = self.static_background(composition, factor)
        canvas = background.copy()
        for layer in composition.layers[first:]:
            layer.draw(canvas, t, camera, self.context, factor)
        return canvas


def load_scene(path: str | Path) -> Timeline:
    path = Path(path).resolve()
    return Timeline(json.loads(path.read_text(encoding="utf-8")), path.parent)


@lru_cache(maxsize=128)
def lookup_table(opacity: int):
    return tuple(n * opacity // 255 for n in range(256))


def project_layer(pose, camera, size, factor):
    cx, cy = size[0] / 2, size[1] / 2
    x, y = pose.x * factor, pose.y * factor
    if pose.screen_space:
        return x, y, 1.0, 0.0
    depth = max(-0.95, pose.depth)
    yaw = math.radians(camera.yaw)
    if camera.perspective > 0:
        plane = 1 - min(0.85, max(-1.8, depth * camera.perspective))
        moving = max(0.14, plane + 1 / max(0.05, camera.zoom) - 1)
        zoom = plane / moving
        x -= (camera.x + 172 * math.sin(yaw) * depth) * factor / plane
        y -= camera.y * factor / plane
    else:
        zoom = max(0.05, 1 + (camera.zoom - 1) * (1 + depth * 0.61))
        x -= (camera.x * (1 + depth * 0.84) + 172 * math.sin(yaw) * depth) * factor
        y -= camera.y * (1 + depth * 0.84) * factor
    x, y = cx + (x - cx) * zoom, cy + (y - cy) * zoom
    focus = (
        0
        if camera.focus is None
        else abs(depth - camera.focus) * camera.aperture * factor
    )
    return x, y, zoom, min(camera.focus_limit, focus)


def paint(canvas, pose: Pose, camera: Camera, factor: float):
    x, y, zoom, focus = project_layer(pose, camera, canvas.size, factor)
    angle = math.radians(pose.angle)
    scale = pose.scale * factor * zoom
    rx, ry = pose.origin
    x += scale * (math.cos(angle) * rx + math.sin(angle) * ry)
    y += scale * (-math.sin(angle) * rx + math.cos(angle) * ry)
    blur = min(40, max(0, pose.blur * factor + focus))
    stamp = pose.image
    size = max(1, round(stamp.width * scale)), max(1, round(stamp.height * scale))
    if size != stamp.size:
        stamp = stamp.resize(size, Image.Resampling.BICUBIC)
    if pose.angle:
        stamp = stamp.rotate(pose.angle, Image.Resampling.BICUBIC, expand=True)
    if blur >= 0.5:
        pad = math.ceil(blur * 2.5)
        stamp = ImageOps.expand(stamp, (pad, pad, pad, pad))
        stamp = (
            stamp.convert("RGBa").filter(ImageFilter.GaussianBlur(blur)).convert("RGBA")
        )
    if pose.opacity < 1:
        stamp = stamp.copy()
        stamp.putalpha(
            stamp.getchannel("A").point(lookup_table(round(unit(pose.opacity) * 255)))
        )
    dest = round(x - stamp.width / 2), round(y - stamp.height / 2)
    if pose.shadow > 0:
        radius = min(30, (4 + max(0, pose.lift) * 0.041) * factor)
        shift = min(33, (5 + max(0, pose.lift) * 0.084) * factor)
        pad = math.ceil(radius * 2.5)
        alpha = ImageOps.expand(stamp.getchannel("A"), (pad,) * 4)
        shadow = Image.new("RGBA", alpha.size, "#162128")
        shadow.putalpha(
            alpha.filter(ImageFilter.GaussianBlur(radius)).point(
                lookup_table(round(unit(pose.shadow) * 255))
            )
        )
        canvas.alpha_composite(
            shadow, (dest[0] - pad + round(shift * 0.57), dest[1] - pad + round(shift))
        )
    canvas.alpha_composite(stamp, dest)
