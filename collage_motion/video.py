"""Stream frames to FFmpeg and publish atomically on successful encoding."""

import os
import subprocess
import tempfile
from pathlib import Path


def render_mp4(
    timeline, destination, *, crf=17, preset="fast", progress=None, threads=4
):
    path = Path(destination)
    if path.suffix.lower() != ".mp4":
        raise ValueError("Output must use the .mp4 extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(
            dir=path.parent, prefix=".collage-"
        ) as temporary:
            stage = Path(temporary) / "render.mp4"
            command = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                f"{timeline.width}x{timeline.height}",
                "-framerate",
                str(timeline.fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-threads",
                str(max(1, int(threads))),
                stage,
            ]
            with (
                tempfile.TemporaryFile() as errors,
                subprocess.Popen(
                    command, stdin=subprocess.PIPE, stderr=errors
                ) as ffmpeg,
            ):
                sent = 0
                try:
                    for index in range(timeline.frames):
                        ffmpeg.stdin.write(
                            timeline.frame(index).convert("RGB").tobytes()
                        )
                        sent += 1
                        if progress:
                            progress(sent, timeline.frames)
                except BrokenPipeError:
                    pass
                finally:
                    try:
                        ffmpeg.stdin.close()
                    except BrokenPipeError:
                        pass
                if ffmpeg.wait() or sent != timeline.frames or not stage.is_file():
                    errors.seek(0)
                    raise RuntimeError(
                        errors.read().decode(errors="replace").strip()
                        or "FFmpeg failed"
                    )
            os.replace(stage, path)
    except FileNotFoundError as error:
        if error.filename == "ffmpeg":
            raise RuntimeError(
                "Install a local FFmpeg build with libx264 support"
            ) from error
        raise
    return path
