"""Render 13 instrumented A/B pairs, a 24-slot catalog and the Madeira test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASELINE_SHA = "1c5771bdb2ebfa38e17ca53b8b044901850f6a8b"
ROOT = Path(__file__).resolve().parents[2]
PINNED = Path("artifacts/collage-motion-v2/videos/collage-motion-full-showreel-v2.mp4")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def capture(*args, **kwargs):
    return subprocess.check_output(args, **kwargs)


def ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", *map(str, args)], check=True
    )


def worker(scene, output):
    from collage_motion import load_scene, render_mp4

    start = time.perf_counter()
    timeline = load_scene(scene)
    render_mp4(timeline, output, preset="veryfast", crf=18, threads=1)
    print(
        json.dumps(
            {
                "frames": timeline.frames,
                "seconds": round(time.perf_counter() - start, 3),
                "peak_python_mib": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2
                ),
                "peak_ffmpeg_mib": round(
                    resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 2
                ),
                "size_bytes": output.stat().st_size,
                "sha256": digest(output),
            }
        )
    )


def tree_signature(repo):
    seq = hashlib.sha256()
    for path in sorted((repo / "collage_motion").glob("*.py")):
        seq.update(path.name.encode())
        seq.update(path.read_bytes())
    return seq.hexdigest()


def render(repo, scene, out, signature):
    job = {
        "engine_signature": signature,
        "scene_sha256": digest(scene),
        "materials": {
            rel: digest(scene.parent / rel)
            for group in ("assets", "vectors")
            for rel in json.loads(scene.read_text(encoding="utf-8"))
            .get(group, {})
            .values()
        },
    }
    sidecar = out.with_suffix(".json")
    if out.is_file() and sidecar.is_file():
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
        if previous.get("input") == job and previous["sha256"] == digest(out):
            return previous
    env = dict(
        os.environ, PYTHONPATH=str(repo), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    process = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "_worker",
            str(scene),
            str(out),
        ],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode:
        raise RuntimeError(f"{scene.name}: {process.stderr}")
    report = {"input": job, **json.loads(process.stdout)}
    sidecar.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def check_baseline(repo):
    result = capture("git", "-C", str(repo), "rev-parse", "HEAD", text=True).strip()
    status = capture(
        "git",
        "-C",
        str(repo),
        "status",
        "--porcelain",
        "--",
        "collage_motion",
        text=True,
    ).strip()
    if result != BASELINE_SHA or status:
        raise ValueError("Provide an exact clean checkout of the published v2.0 engine")
    archive = repo / PINNED
    if (
        digest(archive)
        != "5a7e2fa6d684ad049957c5e74d0beed68f29764daa28d5362aba55e2f91d875f"
    ):
        raise ValueError("Unexpected baseline MP4 hash")
    return archive


def concat(files, output):
    manifest = output.with_suffix(".concat")
    listing = []
    for filename in files:
        quoted = str(filename).replace("'", "'\\''")
        listing.append(f"file '{quoted}'")
    manifest.write_text("\n".join(listing) + "\n")
    try:
        ffmpeg(
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            manifest,
            "-map",
            "0:v",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            output,
        )
    finally:
        manifest.unlink(missing_ok=True)


def cut_baseline(archive, destination):
    destination.mkdir(exist_ok=True)
    times = ",".join(f"{4.2 * i:.1f}" for i in range(1, 24))
    ffmpeg(
        "-i",
        archive,
        "-map",
        "0:v",
        "-c",
        "copy",
        "-f",
        "segment",
        "-segment_times",
        times,
        "-segment_time_delta",
        "0.012",
        "-reset_timestamps",
        "1",
        destination / "legacy-%02d.mp4",
    )
    files = sorted(destination.glob("legacy-*.mp4"))
    if len(files) != 24:
        raise ValueError(f"Expected 24 legacy clips, have {len(files)}")
    for path in files:
        frames = int(
            capture(
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                str(path),
                text=True,
            )
        )
        if frames != 126:
            raise ValueError(f"{path}: expected 126 frames, got {frames}")
    return files


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", default=2, type=int)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    scenes, baseline, out = (
        args.scenes.resolve(),
        args.baseline.resolve(),
        args.out.resolve(),
    )
    archive = check_baseline(baseline)
    manifest = json.loads((scenes / "manifest.json").read_text())
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    signatures = {ROOT: tree_signature(ROOT), baseline: tree_signature(baseline)}
    suite = [(ROOT, manifest["integration"])]
    for case in manifest["cases"].values():
        suite.extend([(baseline, case["before"]), (ROOT, case["after"])])
    suite.extend((ROOT, example) for example in manifest["extras"])
    if args.only:
        suite = [
            (repo, scene) for repo, scene in suite if Path(scene).stem in args.only
        ]
        if not suite:
            raise ValueError("--only selected no scenes")
    began = time.perf_counter()
    measures = {}
    errors = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = {}
        for repo, name in suite:
            target = clips / (Path(name).stem + ".mp4")
            tasks[
                pool.submit(render, repo, scenes / name, target, signatures[repo])
            ] = target.name
        for done in as_completed(tasks):
            name = tasks[done]
            try:
                report = done.result()
            except (RuntimeError, OSError, ValueError) as error:
                errors.append(name)
                print(str(error), file=sys.stderr, flush=True)
                continue
            measures[name] = report
            print(name, report["frames"], report["seconds"], flush=True)
    if errors:
        raise SystemExit(f"Renders failed: {', '.join(errors)}")
    if args.only:
        return
    try:
        copies = cut_baseline(archive, clips / "pinned")
        for case in manifest["cases"].values():
            if case["catalog_slot"]:
                copies[case["catalog_slot"] - 1] = clips / (
                    Path(case["after"]).stem + ".mp4"
                )
        suites = {
            "full-showreel-artistic-refinement.mp4": copies,
            "before-after-artistic-refinement.mp4": [
                clips / (Path(case[version]).stem + ".mp4")
                for case in manifest["cases"].values()
                for version in ("before", "after")
            ],
            "paper-entrances-and-exits.mp4": [
                clips / (Path(name).stem + ".mp4") for name in manifest["extras"]
            ],
        }
        joined = {}
        for name, paths in suites.items():
            start = time.perf_counter()
            concat(paths, out / name)
            joined[name] = {
                "assembly_seconds": round(time.perf_counter() - start, 3),
                "size_bytes": (out / name).stat().st_size,
                "sha256": digest(out / name),
            }
        target = out / "madeira-artistic-test.mp4"
        media = clips / target.name
        if not target.exists() or digest(target) != measures[target.name]["sha256"]:
            from shutil import copyfile

            copyfile(media, target)
    finally:
        (out / "render-timing.json").write_text(
            json.dumps(
                {
                    "wall_seconds": round(time.perf_counter() - began, 3),
                    "jobs": args.jobs,
                    "parts": measures,
                    "assembled": locals().get("joined", {}),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
