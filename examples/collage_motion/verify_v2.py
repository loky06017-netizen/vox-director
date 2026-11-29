"""Verify approved baseline pixels, current scene fixtures and all encoded v2 frames."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APPROVED_SHOTS = (1, 2, 3, 5, 6, 10, 13, 24)
EFFECTS = (
    "paper_unfold",
    "paper_fold",
    "paper_roll",
    "page_turn",
    "paper_tear",
    "sketch_to_photo",
    "halftone_reveal",
    "seamless_transition",
)


def baseline_sample(scene):
    from collage_motion import Timeline

    document = json.loads(scene.read_text(encoding="utf-8"))
    selected = []
    for number in APPROVED_SHOTS:
        shot = document["shots"][number - 1]
        selected.append(shot)
    document["shots"] = selected
    timeline = Timeline(document, scene.parent)
    frames = {}
    offset = 0
    for name, shot in zip(EFFECTS, timeline.shots, strict=True):
        samples = [
            0,
            round(shot.frames * 0.23),
            round(shot.frames * 0.46),
            round(shot.frames * 0.71),
            shot.frames - 1,
        ]
        frames[name] = {
            frame: hashlib.sha256(timeline.frame(offset + frame).tobytes()).hexdigest()
            for frame in samples
        }
        offset += shot.frames
    print(json.dumps(frames))


def sample_with(repo, scene):
    environment = dict(
        os.environ, PYTHONPATH=str(repo), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    run = subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve()), "sample", str(scene)],
        cwd=repo,
        env=environment,
        text=True,
    )
    return json.loads(run)


def load_verifier():
    path = ROOT / ".agents/skills/collage-motion-director/scripts/check_render.py"
    spec = importlib.util.spec_from_file_location("check_render", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(args):
    from jsonschema import Draft202012Validator

    scenes = args.scenes.resolve()
    results = args.renders.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    schema = json.loads(
        (ROOT / "collage_motion/scene.schema.json").read_text(encoding="utf-8")
    )
    validator = Draft202012Validator(schema)
    identities = []
    for path in (
        *sorted(scenes.glob("*.json")),
        *sorted(
            (ROOT / ".agents/skills/collage-motion-director/examples").glob("*.json")
        ),
        *sorted((ROOT / "examples/collage_motion").glob("*.json")),
    ):
        validator.validate(json.loads(path.read_text(encoding="utf-8")))
        identities.append(path.name)
    (output / "schema.json").write_text(
        json.dumps(identities, indent=2) + "\n", encoding="utf-8"
    )
    print(f"schema: {len(identities)} valid scenarios", flush=True)
    if args.baseline:
        comparison = scenes / "full-showreel-v2.json"
        old_frames = sample_with(args.baseline.resolve(), comparison)
        new_frames = sample_with(ROOT, comparison)
        if old_frames != new_frames:
            changed = [name for name in EFFECTS if old_frames[name] != new_frames[name]]
            raise ValueError(f"Approved frames differ: {changed!r}")
        (output / "approved-rgba-sha256.json").write_text(
            json.dumps(new_frames, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"baseline: {sum(map(len, new_frames.values()))} RGBA frames identical",
            flush=True,
        )
    if not args.decode:
        return
    verifier = load_verifier()
    for name, movie, scene, frames, duration in (
        (
            "full",
            "collage-motion-full-showreel-v2.mp4",
            "full-showreel-v2.json",
            3024,
            100.8,
        ),
        ("compare", "collage-motion-before-after.mp4", "before-after.json", 1080, 36.0),
        ("cinematic", "madeira-cinematic-test.mp4", "cinematic-test.json", 540, 18.0),
    ):
        timeline = scenes / scene
        if name == "compare":
            document = json.loads(timeline.read_text(encoding="utf-8"))
            # The comparison scene defines each panel. The export stacks two panels.
            layout = {
                "size": [1080, 1920],
                "fps": document["fps"],
                "shots": document["shots"],
            }
            timeline = output / "comparison-layout.json"
            timeline.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
        arguments = argparse.Namespace(
            video=results / movie,
            scene=timeline,
            width=1080,
            height=1920,
            fps=30,
            min_seconds=duration,
            max_seconds=duration,
            silent=True,
            min_changing_frames=20,
            contact=None,
        )
        report = verifier.verify(arguments)
        if report["frames"] != frames:
            raise ValueError(f"Expected {frames} decoded frames for {name}")
        (output / f"{name}-decode.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"{name}: {frames} decoded frames, {duration:.1f} s, sha256 {report['sha256']}",
            flush=True,
        )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "sample":
        baseline_sample(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--decode", action="store_true")
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
