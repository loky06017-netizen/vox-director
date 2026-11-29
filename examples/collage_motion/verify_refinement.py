"""Verify artistic comparison media, contacts and the legacy frame range."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.append(str(ROOT))

from examples.collage_motion.render_refinement import (
    BASELINE_SHA,
    PINNED,
    check_baseline,
    digest,
)
from examples.collage_motion.verify_v2 import APPROVED_SHOTS


def hashes(scene):
    from collage_motion import Timeline

    document = json.loads(scene.read_text(encoding="utf-8"))
    document["shots"] = [document["shots"][i - 1] for i in APPROVED_SHOTS]
    renderer = Timeline(document, scene.parent)
    cursor = 0
    output = {}
    for raw, shot in zip(document["shots"], renderer.shots, strict=True):
        output[raw["name"]] = [
            hashlib.sha256(renderer.frame(cursor + i).tobytes()).hexdigest()
            for i in range(shot.frames)
        ]
        cursor += shot.frames
    return output


def compare_rgba(old, out):
    scene = old / PINNED.parent.parent / "scenes" / "full-showreel-v2.json"
    results = []
    for repo, name in ((old, "baseline"), (ROOT, "legacy")):
        env = dict(os.environ, PYTHONPATH=str(repo), OPENBLAS_NUM_THREADS="1")
        data = subprocess.check_output(
            [sys.executable, str(Path(__file__).resolve()), "_rgba", str(scene)],
            cwd=repo,
            env=env,
        )
        results.append(json.loads(data))
        (out / f"{name}-1008.json").write_bytes(data + b"\n")
    if results[0] != results[1]:
        raise ValueError("Protected historical frame sequence changed")
    return historical(results[1])


def historical(result):
    known = json.loads(
        (
            ROOT / "docs/collage-motion-v2-verification/approved-rgba-sha256.json"
        ).read_text()
    )
    checkpoint = sum(len(value) for value in known.values())
    for name, frames in known.items():
        for index, expected in frames.items():
            if result[name][int(index)] != expected:
                raise ValueError(f"Historical control frame {name}/{index} differs")
    return {
        "legacy_frames_exact": sum(map(len, result.values())),
        "historical_frames_exact": checkpoint,
    }


def verify_video(path, frames):
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames:format=duration,size",
                "-of",
                "json",
                path,
            ]
        )
    )
    streams = data["streams"]
    if len(streams) != 1:
        raise ValueError(f"{path.name}: expected one video stream and no audio")
    stream = streams[0]
    expected = ("h264", 1080, 1920, "30/1", "30/1", frames)
    observed = (
        stream["codec_name"],
        stream["width"],
        stream["height"],
        stream["avg_frame_rate"],
        stream["r_frame_rate"],
        int(stream["nb_frames"]),
    )
    if (
        observed != expected
        or abs(float(data["format"]["duration"]) - frames / 30) > 0.004
    ):
        raise ValueError(
            f"{path.name}: MP4 parameters {observed} differ from {expected}"
        )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-threads",
            "1",
            "-v",
            "error",
            "-xerror",
            "-i",
            path,
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return {
        "decode_exit": 0,
        "frames": frames,
        "duration": float(data["format"]["duration"]),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "codec": "H.264",
        "size": [1080, 1920],
        "fps": 30,
        "audio": False,
    }


def proof(scenes, output):
    from collage_motion import load_scene
    from collage_motion.core import project_layer
    from collage_motion.editing import cut_time, onscreen, registered_pose
    from collage_motion.rig import normalized_offset, world_point

    scene = load_scene(scenes / "madeira-artistic-test.json")
    shot = scene.shots[1]
    names = {layer.name: layer for layer in shot.composition.layers if layer.name}
    t = scene.events["kick"]
    anchor = (0.12, 0.28)
    leg = names["leg"].evaluate(t, scene.context)
    ball = names["football"].evaluate(t, scene.context)
    factor = scene.width / scene.design_width
    dims = (scene.width, scene.height)
    camera = scene.camera_at(shot.composition, t)
    a, b = (onscreen(p, camera, dims, factor) for p in (leg, ball))
    toe = world_point(a, a.anchors["toe"]) * factor
    rim = world_point(b, normalized_offset(b, anchor)) * factor
    error = float(np.linalg.norm(toe - rim))
    if error > 3:
        raise ValueError("The cinematic foot and ball exceed contact tolerance")
    before_cut = round((8 + t) * 30)
    art = scene.frame(before_cut)
    draw = ImageDraw.Draw(art)
    x, y = toe
    draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline="#eb572c", width=4)
    draw.line((x - 59, y, x + 59, y), fill="#eb572c", width=2)
    draw.line((x, y - 59, x, y + 59), fill="#eb572c", width=2)
    art.save(output / "madeira-contact-diagnostic.png")
    sample_times = np.arange(151) / 30
    sole = [
        world_point(p, p.anchors["sole"])
        for p in [names["leg"].evaluate(float(t), scene.context) for t in sample_times]
    ]
    drift = float(np.max(np.linalg.norm(np.array(sole) - sole[0], axis=1)))
    if drift > 1e-5:
        raise ValueError("Planted sole in the action shot drifts")
    paving = scene.context.assets["madeira-pavement"]
    ground = next(
        layer.evaluate(t, scene.context)
        for layer in shot.composition.layers
        if layer.base.image is paving
    )
    x, y = sole[0]
    column = round((x - ground.x) / ground.scale + paving.width / 2)
    values = np.asarray(paving.getchannel("A"))[:, column]
    edge = int(np.flatnonzero(values >= 128)[0])
    ground_y = ground.y + (edge - paving.height / 2) * ground.scale
    _, _, depth_scale, _ = project_layer(ground, camera, dims, factor)
    sole_floor_error = abs(y - ground_y) * factor * depth_scale
    if sole_floor_error > 3:
        raise ValueError("Planted sole is above or below the visible ground edge")
    transition = shot.transition
    timecode = cut_time(transition.cue, transition.cue.options["cut_at"])
    destination = next(
        layer for layer in transition.destination.layers if layer.name == "close-ball"
    )
    left = names["football"].evaluate(timecode, scene.context)
    right = destination.evaluate(transition.destination_at, scene.context)
    source = onscreen(left, scene.camera_at(shot.composition, timecode), dims, factor)
    target = onscreen(
        right,
        scene.camera_at(transition.destination, transition.destination_at),
        dims,
        factor,
    )
    anchors = ((0.25, 0.5), (0.75, 0.5))
    aligned = registered_pose(source, target, anchors, anchors, 1)
    rail = [
        float(
            np.linalg.norm(
                world_point(source, normalized_offset(source, p))
                - world_point(aligned, normalized_offset(aligned, p))
            )
            * factor
        )
        for p in anchors
    ]
    # The "after" velocity uses the actual held registration curve.
    ticks = []
    for step in (-2, -1, 0, 1, 2):
        local = timecode + step / 30
        first = names["football"].evaluate(local, scene.context)
        visible = onscreen(
            first, scene.camera_at(shot.composition, local), dims, factor
        )
        if step >= 0:
            incoming = destination.evaluate(
                transition.destination_at + step / 30, scene.context
            )
            visible = registered_pose(
                visible,
                onscreen(
                    incoming,
                    scene.camera_at(
                        transition.destination, transition.destination_at + step / 30
                    ),
                    dims,
                    factor,
                ),
                anchors,
                anchors,
                1,
            )
        ticks.append(np.array([visible.x, visible.y]) * factor)
    velocity = float(np.linalg.norm((ticks[2] - ticks[0]) - (ticks[4] - ticks[2])) * 15)
    if max(rail) > 3 or velocity > 30:
        raise ValueError(
            f"Registered cinematic cut: anchor {max(rail):.3f}, velocity {velocity:.3f}"
        )
    measured = {
        "contact_frame_zero_based": before_cut,
        "contact_seconds": 8 + t,
        "contact_error_px": error,
        "planted_sole_drift_design_px": drift,
        "sole_to_visible_ground_px": sole_floor_error,
        "cut_seconds": 8 + timecode,
        "cut_anchor_error_px": max(rail),
        "cut_velocity_delta_px_per_sec": velocity,
    }
    (output / "contact-and-cut.json").write_text(json.dumps(measured, indent=2) + "\n")
    return measured


def contact_sheet(path, selected, output):
    w, h = 168, 298
    selector = "+".join(f"eq(n,{number})" for number in selected)
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            path,
            "-vf",
            f"select='{selector}',scale={w}:{h}",
            "-fps_mode",
            "vfr",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    images = min(len(selected), len(raw) // (w * h * 3))
    sheet = Image.new("RGB", (w * 6, (h + 21) * ((images + 5) // 6)), "#25342e")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 13)
    for j, k in enumerate(selected[:images]):
        column, row = j % 6, j // 6
        x, y = column * w, row * (h + 21)
        frame = raw[j * w * h * 3 : (j + 1) * w * h * 3]
        sheet.paste(Image.frombytes("RGB", (w, h), frame), (x, y))
        draw.text(
            (x + 6, y + h + 2), f"{k / 30:.2f} s  /  {k}", fill="#f3dec0", font=font
        )
    sheet.save(output, quality=91)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_rgba":
        print(json.dumps(hashes(Path(sys.argv[2])), indent=2))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", required=True, type=Path)
    parser.add_argument("--renders", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-hashes", type=Path)
    args = parser.parse_args()
    check_baseline(args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    from jsonschema import Draft202012Validator

    manifest = json.loads((args.scenes / "manifest.json").read_text())
    if manifest["baseline_sha"] != BASELINE_SHA:
        raise ValueError("Scene manifest baseline mismatch")
    schema = Draft202012Validator(
        json.loads((ROOT / "collage_motion/scene.schema.json").read_text())
    )
    files = sorted(p for p in args.scenes.glob("*.json") if p.name != "manifest.json")
    for path in files:
        schema.validate(json.loads(path.read_text(encoding="utf-8")))
    if args.legacy_hashes:
        legacy = json.loads(
            (args.legacy_hashes / "refined-tree-legacy-1008.json").read_text()
        )
        immutable = json.loads((args.legacy_hashes / "baseline-1008.json").read_text())
        if legacy != immutable:
            raise ValueError("Protected full-range hashes differ")
        history = historical(legacy)
    else:
        history = compare_rgba(args.baseline.resolve(), args.output)
    bases = {}
    for path in sorted((args.baseline / PINNED.parent).glob("*.mp4")):
        video = {
            "collage-motion-full-showreel-v2": 3024,
            "collage-motion-before-after": 1080,
            "madeira-cinematic-test": 540,
        }[path.stem]
        bases[path.name] = verify_video(path, video)
    materials = {}
    length = manifest["frames_per_slot"]
    movies = {
        "full-showreel-artistic-refinement.mp4": length * manifest["catalog_slots"],
        "before-after-artistic-refinement.mp4": length * 2 * len(manifest["cases"]),
        "madeira-artistic-test.mp4": 540,
        "paper-entrances-and-exits.mp4": length * len(manifest["extras"]),
    }
    report = {
        "baseline_sha": BASELINE_SHA,
        **history,
        "valid_scene_schema": len(files),
        "baseline_video": bases,
    }
    for name, frames in movies.items():
        data = verify_video(args.renders / name, frames)
        materials[name] = data
        print(name, frames, data["sha256"], flush=True)
    report["videos"] = materials
    shorts = {}
    for path in sorted((args.renders / "clips").glob("*.mp4")):
        frames = 540 if path.name == "madeira-artistic-test.mp4" else 126
        shorts[path.name] = verify_video(path, frames)
    report["separate_tests"] = shorts
    report["contact_and_cut"] = proof(args.scenes, args.output)
    contact_sheet(
        args.renders / "madeira-artistic-test.mp4",
        [
            20,
            62,
            112,
            184,
            230,
            260,
            294,
            321,
            322,
            330,
            353,
            364,
            373,
            390,
            430,
            479,
            510,
            538,
        ],
        args.output / "madeira-contact-sheet.jpg",
    )
    for j in range(3):
        range_ = range(j * 8, (j + 1) * 8)
        contact_sheet(
            args.renders / "full-showreel-artistic-refinement.mp4",
            [126 * i + sample for i in range_ for sample in (20, 57, 106)],
            args.output / f"catalog-{j + 1}.jpg",
        )
    (args.output / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"{len(shorts)} separate scenes; {history}", flush=True)


if __name__ == "__main__":
    main()
