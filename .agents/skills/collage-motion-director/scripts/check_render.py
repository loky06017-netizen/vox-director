"""Check an encoded collage video and sample its effect phases."""

import argparse
import hashlib
import io
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def run_capture(command):
    return subprocess.check_output(command)


def shot_cues(shot, presets):
    cues = list(shot.get("camera", []))
    for layer in [*shot["layers"], *shot.get("overlays", [])]:
        for name in layer.get("presets", []):
            cues.extend(presets[name].get("effects", []))
        cues.extend(layer.get("effects", []))
    if "transition" in shot:
        cues.append(shot["transition"])
    return cues


def shot_report(scene, hashes, fps, minimum):
    cursor = 0
    sections = []
    if scene is None:
        return sections
    for index, shot in enumerate(scene["shots"]):
        count = round(shot["duration"] * fps)
        distinct = len(set(hashes[cursor : cursor + count]))
        if distinct < minimum:
            raise ValueError(f"Shot {index + 1}: only {distinct} distinct frames")
        cues = shot_cues(shot, scene.get("presets", {}))
        main_cue = min(cues, key=lambda cue: cue.get("start", 0), default=None)
        if main_cue:
            through = main_cue["duration"] / main_cue.get("speed", 1) * 0.42
            motion_frame = min(
                count - 1, round(fps * (main_cue.get("start", 0) + through))
            )
        else:
            motion_frame = count // 2
        sections.append(
            {
                "shot": index + 1,
                "first_frame": cursor,
                "frames": count,
                "motion_frame": cursor + motion_frame,
                "distinct_frames": distinct,
                "effects": list(dict.fromkeys(cue["effect"] for cue in cues)),
            }
        )
        cursor += count
    if len(hashes) != cursor:
        raise ValueError(f"Scene expects {cursor} frames, received {len(hashes)}")
    return sections


def make_contact(video, sections, path):
    samples = []
    stamps = {}
    for shot in sections:
        count = shot["frames"]
        phases = (
            ("onset", shot["first_frame"] + min(count - 1, round(count * 0.07))),
            ("motion", shot["motion_frame"]),
            ("settled", shot["first_frame"] + min(count - 1, round(count * 0.94))),
        )
        for phase, frame in phases:
            samples.append((frame, shot["shot"], phase))
            stamps.setdefault(frame, None)
    order = sorted(stamps)
    tile_width = 180
    tile_height = 320
    size = tile_width * tile_height * 3
    selector = "+".join(f"eq(n,{frame})" for frame in order)
    sequence = run_capture(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video,
            "-vf",
            f"select='{selector}',scale={tile_width}:{tile_height}",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    if len(sequence) != len(order) * size:
        raise ValueError("FFmpeg returned an unexpected number of thumbnails")
    for index, frame in enumerate(order):
        stamps[frame] = Image.frombytes(
            "RGB",
            (tile_width, tile_height),
            sequence[index * size : (index + 1) * size],
        )
    columns = 6
    pitch = tile_height + 29
    sheet = Image.new(
        "RGB",
        (tile_width * columns, pitch * ((len(samples) + columns - 1) // columns)),
        "#142630",
    )
    draw = ImageDraw.Draw(sheet)
    face = ImageFont.load_default(size=13)
    for index, (frame, shot, phase) in enumerate(samples):
        x = (index % columns) * tile_width
        y = (index // columns) * pitch
        draw.text(
            (x + 7, y + 6), f"{shot:02}  {phase}  #{frame}", font=face, fill="white"
        )
        sheet.paste(stamps[frame], (x, y + 29))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def verify(main):
    scene = json.loads(main.scene.read_text()) if main.scene else None
    width, height = scene["size"] if scene else (main.width, main.height)
    fps = scene["fps"] if scene else main.fps
    probe = json.loads(
        run_capture(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                main.video,
            ]
        )
    )
    tracks = [s for s in probe["streams"] if s["codec_type"] == "video"]
    audio = [s["codec_name"] for s in probe["streams"] if s["codec_type"] == "audio"]
    duration = float(probe["format"]["duration"])
    if "mp4" not in probe["format"]["format_name"].split(","):
        raise ValueError("Expected an MP4 container")
    if len(tracks) != 1:
        raise ValueError("Expected one video stream")
    stream = tracks[0]
    if (stream["codec_name"], stream["width"], stream["height"]) != (
        "h264",
        width,
        height,
    ):
        raise ValueError(f"Expected H.264 at {width}x{height} pixels")
    if any(Fraction(stream[key]) != fps for key in ("avg_frame_rate", "r_frame_rate")):
        raise ValueError(f"Expected a constant {fps} FPS")
    if not main.min_seconds <= duration <= main.max_seconds:
        raise ValueError(f"Duration {duration:g}s outside the requested bounds")
    if main.silent and audio:
        raise ValueError(f"The silent export has audio tracks {audio!r}")
    raw = run_capture(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            main.video,
            "-map",
            "0:v:0",
            "-f",
            "framemd5",
            "-",
        ]
    ).decode()
    hashes = [
        row.rsplit(",", 1)[-1].strip()
        for row in io.StringIO(raw)
        if row.strip() and not row.startswith("#")
    ]
    if not hashes or abs(len(hashes) / fps - duration) > 1 / fps:
        raise ValueError("Decoded frame count and duration disagree")
    sections = shot_report(scene, hashes, fps, main.min_changing_frames)
    if main.contact:
        if not sections:
            raise ValueError("--contact requires --scene")
        make_contact(main.video, sections, main.contact)
    digest = hashlib.sha256()
    with main.video.open("rb") as video:
        for block in iter(lambda: video.read(1 << 20), b""):
            digest.update(block)
    return {
        "codec": "h264",
        "width": width,
        "height": height,
        "fps": fps,
        "duration_seconds": duration,
        "frames": len(hashes),
        "audio_streams": audio,
        "size_bytes": main.video.stat().st_size,
        "sha256": digest.hexdigest(),
        "shots": sections,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--min-seconds", type=float, default=0)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--min-changing-frames", type=int, default=1)
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--contact", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Quality check failed: {error}\n")


if __name__ == "__main__":
    main()
