"""Render and benchmark the three v2 acceptance videos with local FFmpeg."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASELINE_REVISION = "9511fbc7dd41e45dfdbcad804cfe722423a862e2"
NAMES = (
    "paper_curl",
    "stroke_reveal",
    "paper_fragment_assembly",
    "multi_layer_parallax",
)
TITLES = (
    "Загибание края",
    "Прорисовка контура",
    "Сборка из фрагментов",
    "Многоплановый параллакс",
)


class SingleShot:
    def __init__(self, timeline, number):
        self.timeline = timeline
        self.number = number
        self.width, self.height, self.fps = (
            timeline.width,
            timeline.height,
            timeline.fps,
        )
        self.frames = timeline.shots[number].frames
        self.offset = sum(shot.frames for shot in timeline.shots[:number])

    def frame(self, index):
        return self.timeline.frame(self.offset + index)


def worker(args):
    from collage_motion import load_scene
    from collage_motion.video import render_mp4

    started = time.perf_counter()
    timeline = load_scene(args.scene)
    shot = SingleShot(timeline, args.number)
    if args.preview:
        target = args.destination
        target.mkdir(parents=True, exist_ok=True)
        for frame in sorted(
            {
                0,
                round(shot.frames * 0.21),
                round(shot.frames * 0.41),
                round(shot.frames * 0.63),
                round(shot.frames * 0.83),
                shot.frames - 1,
            }
        ):
            art = shot.frame(frame)
            width = 270 if art.height == 1920 else 360
            art.resize(
                (width, round(art.height * width / art.width)), Image.Resampling.LANCZOS
            ).convert("RGB").save(target / f"{frame:04d}.jpg", quality=90)
        return
    options = {"threads": 1} if args.engine == "v2" else {}
    render_mp4(shot, args.destination, preset="veryfast", crf=18, **options)
    print(
        json.dumps(
            {
                "engine": args.engine,
                "frames": shot.frames,
                "seconds": round(time.perf_counter() - started, 3),
                "worker_peak_mib": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2
                ),
                "largest_child_peak_mib": round(
                    resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 2
                ),
                "bytes": args.destination.stat().st_size,
            }
        )
    )


def job(engine, repo, scene, number, destination, preview):
    environment = dict(
        os.environ, PYTHONPATH=str(repo), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        str(scene),
        str(number),
        str(destination),
        "--engine",
        engine,
    ]
    if preview:
        command.append("--preview")
    result = subprocess.run(
        command, cwd=repo, env=environment, text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise RuntimeError(f"{engine} {scene.name} #{number + 1}\n{result.stderr}")
    return {} if preview else json.loads(result.stdout)


def ffmpeg(*arguments):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", *map(str, arguments)],
        check=True,
    )


def concatenate(parts, output):
    manifest = output.with_suffix(".concat")
    entries = [str(path).replace("'", "'\\''") for path in parts]
    manifest.write_text(
        "".join(f"file '{entry}'\n" for entry in entries),
        encoding="utf-8",
    )
    try:
        ffmpeg(
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            manifest,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            output,
        )
    finally:
        manifest.unlink(missing_ok=True)


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def bands(folder, index):
    accent, ink, muted, paper = "#97472f", "#20343c", "#576c67", "#efe2c8"
    header = Image.new("RGB", (1080, 194), paper)
    draw = ImageDraw.Draw(header)
    draw.text(
        (74, 38),
        "COLLAGE MOTION ENGINE  /  BEFORE & AFTER",
        font=font(22, True),
        fill=muted,
    )
    draw.text(
        (1004, 38),
        f"{index + 1:02d} / 04",
        font=font(22, True),
        fill=accent,
        anchor="ra",
    )
    draw.text((74, 75), TITLES[index], font=font(43, True), fill=ink)
    draw.line((72, 141, 1008, 141), fill=muted, width=2)
    draw.text((74, 155), "ПРЕДЫДУЩАЯ ВЕРСИЯ", font=font(19, True), fill=accent)
    divider = Image.new("RGB", (1080, 76), paper)
    draw = ImageDraw.Draw(divider)
    draw.line((72, 19, 1008, 19), fill=muted, width=2)
    draw.text((74, 33), "ВЕРСИЯ 2.0", font=font(21, True), fill=accent)
    footer = Image.new("RGB", (1080, 82), paper)
    draw = ImageDraw.Draw(footer)
    draw.text((74, 23), "ОДИН ИСТОЧНИК · ОДИН ТАЙМИНГ", font=font(17), fill=muted)
    paths = []
    for name, image in (("header", header), ("divider", divider), ("footer", footer)):
        path = folder / f"{name}-{index:02d}.png"
        image.save(path)
        paths.append(path)
    return paths


def stack_compare(old, new, destination, band_paths):
    started = time.perf_counter()
    header, divider, footer = band_paths
    ffmpeg(
        "-i",
        old,
        "-i",
        new,
        "-loop",
        "1",
        "-framerate",
        "30",
        "-i",
        header,
        "-loop",
        "1",
        "-framerate",
        "30",
        "-i",
        divider,
        "-loop",
        "1",
        "-framerate",
        "30",
        "-i",
        footer,
        "-filter_complex_threads",
        "1",
        "-filter_complex",
        "[2:v]format=yuv420p[h];[3:v]format=yuv420p[m];[4:v]format=yuv420p[f];"
        "[h][0:v][m][1:v][f]vstack=inputs=5:shortest=1[v]",
        "-map",
        "[v]",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        destination,
    )
    return round(time.perf_counter() - started, 3)


def run(args):
    repo = Path(__file__).resolve().parents[2]
    baseline = args.baseline.resolve()
    if not args.preview and "compare" in args.suites:
        current = subprocess.check_output(
            ["git", "-C", str(baseline), "rev-parse", "HEAD"], text=True
        ).strip()
        clean = subprocess.check_output(
            [
                "git",
                "-C",
                str(baseline),
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "collage_motion",
            ],
            text=True,
        ).strip()
        if current != BASELINE_REVISION or clean:
            raise ValueError(
                f"Before & After requires clean engine sources at {BASELINE_REVISION}"
            )
    scene_root, output = args.scenes.resolve(), args.output.resolve()
    parts = output / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    tasks = []
    if "cine" in args.suites:
        tasks.append(("cine", 0, "v2", "cinematic-test.json"))
    if "full" in args.suites:
        tasks.extend(
            ("full", i, "v2", "full-showreel-v2.json")
            for i in range(24)
            if not args.effect or args.effect == i + 1
        )
    if "compare" in args.suites:
        tasks.extend(
            ("compare", i, engine, "before-after.json")
            for engine in ("v1", "v2")
            for i in range(4)
        )
    measured = {}
    started = time.perf_counter()
    first = {}
    last = {}
    filenames = {}

    def render(task):
        _, index, engine, scene = task
        start = time.perf_counter()
        path = filenames[task]
        row = job(
            engine,
            repo if engine == "v2" else baseline,
            scene_root / scene,
            index,
            path,
            args.preview,
        )
        return start, time.perf_counter(), row

    for suite, index, engine, scene in tasks:
        suffix = "" if args.preview else ".mp4"
        filenames[(suite, index, engine, scene)] = (
            parts / f"{suite}-{index + 1:02d}-{engine}{suffix}"
        )
    errors = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        ongoing = {pool.submit(render, task): task for task in tasks}
        for done in as_completed(ongoing):
            task = ongoing[done]
            suite, index, engine, _ = task
            try:
                start, finish, row = done.result()
            except (RuntimeError, OSError, ValueError) as error:
                print(error, file=sys.stderr, flush=True)
                errors.append(task)
                continue
            first[suite] = min(start, first.get(suite, start))
            last[suite] = max(finish, last.get(suite, finish))
            measured[(suite, index, engine)] = row
            print(
                f"{suite} {index + 1:02d} {engine} {row.get('seconds', 'preview')}",
                flush=True,
            )
    if errors:
        raise SystemExit(f"{len(errors)} render job(s) failed")
    if args.preview:
        return

    movie_reports = {}
    if "cine" in args.suites:
        target = output / "madeira-cinematic-test.mp4"
        (parts / "cine-01-v2.mp4").replace(target)
        movie_reports["cinematic"] = {
            "file": target.name,
            "bytes": target.stat().st_size,
            "wall_seconds": round(last["cine"] - first["cine"], 3),
        }
    if "full" in args.suites and not args.effect:
        target = output / "collage-motion-full-showreel-v2.mp4"
        then = time.perf_counter()
        clips = [parts / f"full-{i + 1:02d}-v2.mp4" for i in range(24)]
        concatenate(clips, target)
        movie_reports["full"] = {
            "file": target.name,
            "bytes": target.stat().st_size,
            "wall_seconds": round(
                last["full"] - first["full"] + time.perf_counter() - then, 3
            ),
        }
    if "compare" in args.suites:
        then = time.perf_counter()
        output_parts = [parts / f"stack-{i + 1:02d}.mp4" for i in range(4)]
        joined = [
            (
                parts / f"compare-{i + 1:02d}-v1.mp4",
                parts / f"compare-{i + 1:02d}-v2.mp4",
                path,
                bands(parts, i),
            )
            for i, path in enumerate(output_parts)
        ]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            durations = list(pool.map(lambda a: stack_compare(*a), joined))
        target = output / "collage-motion-before-after.mp4"
        concatenate(output_parts, target)
        movie_reports["compare"] = {
            "file": target.name,
            "bytes": target.stat().st_size,
            "stack_seconds": durations,
            "wall_seconds": round(
                last["compare"] - first["compare"] + time.perf_counter() - then, 3
            ),
        }
    reports = {
        "baseline": BASELINE_REVISION,
        "suite_wall_seconds": round(time.perf_counter() - started, 3),
        "jobs": args.jobs,
        "movies": movie_reports,
        "segments": [
            {"suite": suite, "number": i + 1, **row}
            for (suite, i, _), row in sorted(measured.items())
        ],
    }
    suffix = f"-{args.effect:02d}" if args.effect else ""
    (output / f"render-timing{suffix}.json").write_text(
        json.dumps(reports, indent=2) + "\n", encoding="utf-8"
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        parser = argparse.ArgumentParser()
        parser.add_argument("scene", type=Path)
        parser.add_argument("number", type=int)
        parser.add_argument("destination", type=Path)
        parser.add_argument("--engine", choices=("v1", "v2"), required=True)
        parser.add_argument("--preview", action="store_true")
        worker(parser.parse_args(sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path.cwd())
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("full", "compare", "cine"),
        default=["full", "compare", "cine"],
    )
    parser.add_argument("--effect", type=int, choices=range(1, 25))
    parser.add_argument("--preview", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
