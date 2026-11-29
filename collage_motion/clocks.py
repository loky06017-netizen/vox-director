"""A layer-local sample clock for hand-placed animation."""

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class LayerClock:
    sample: float
    effects: tuple
    tracks: tuple
    jitter: tuple


def sample_clock(time, start, end, args, seed):
    from .core import smooth

    fps = float(args.get("fps", 10))
    t = min(end, max(start, time))
    for item in args.get("holds", []):
        if item["start"] <= t - start < item["start"] + item["duration"]:
            t = start + item["start"]
            break
    slot = math.floor((t - start) * fps + 1e-8)
    sample = start + slot / fps
    ramp = float(args.get("ramp", 0))
    weight = smooth(min((time - start) / ramp, (end - time) / ramp)) if ramp else 1
    # Evaluate one coherent, seeded wobble curve at the held pose number.
    phases = [
        random.Random(seed + 101 * index).uniform(0, math.tau) for index in range(3)
    ]
    amplitude = float(args.get("jitter", 0))
    twist = float(args.get("rotation", amplitude * 0.22))
    jitter = tuple(
        magnitude * weight * math.sin(slot * 0.71 + phase)
        for magnitude, phase in zip((amplitude, amplitude, twist), phases, strict=True)
    )
    return LayerClock(
        sample,
        tuple(args.get("effects", ("geometry", "position"))),
        tuple(args.get("tracks", ())),
        jitter,
    )


def evaluate_layer(layer, time, ctx):
    from dataclasses import replace

    pose = replace(layer.base, time=time)
    clock = None
    for cue in layer.cues:
        if not cue.active(time):
            continue
        if cue.channel == "clock":
            seed = ctx.seed + int(cue.options.get("seed", 2))
            clock = sample_clock(time, cue.start, cue.end, cue.options, seed)
            continue
        selector = (cue.channel, cue.effect.name)
        sample = (
            clock.sample
            if clock and any(x in clock.effects for x in selector)
            else time
        )
        pose = cue.apply(replace(pose, time=sample), time, ctx, sample=sample)
    for track in layer.tracks:
        sample = clock.sample if clock and track.property in clock.tracks else time
        pose = track.apply(replace(pose, time=sample))
    if clock:
        dx, dy, angle = clock.jitter
        pose = replace(pose, x=pose.x + dx, y=pose.y + dy, angle=pose.angle + angle)
    return replace(pose, time=time)
