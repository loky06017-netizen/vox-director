"""Offline shot adapter for Vox Director's existing beats.json format."""

import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from .core import load_scene
from .video import render_mp4


def render_vox_project(directory, *, beat_id=None, progress=None):
    """Render shots that declare collage_scene and update their clip_path/dur."""
    directory = Path(directory).resolve()
    manifest = directory / "beats.json"
    original = manifest.read_bytes()
    document = json.loads(original)
    entries = [
        (beat_index, shot_index, shot)
        for beat_index, beat in enumerate(document["beats"])
        if beat_id is None or str(beat.get("id")) == str(beat_id)
        for shot_index, shot in enumerate(beat.get("shots") or [beat])
        if "collage_scene" in shot
    ]
    if not entries:
        raise ValueError("No matching shots with collage_scene in beats.json")

    clips = directory / "clips"
    clips.mkdir(exist_ok=True)
    batch = Path(mkdtemp(dir=clips, prefix="collage-"))
    outgoing = None
    destinations = []
    try:
        for beat_index, shot_index, shot in entries:
            timeline = load_scene(directory / shot["collage_scene"])
            destination = render_mp4(
                timeline,
                batch / f"{beat_index:02}-{shot_index:02}.mp4",
                progress=progress,
            )
            shot["clip_path"] = str(destination)
            shot["dur"] = timeline.frames / timeline.fps
            destinations.append(destination)
        if manifest.read_bytes() != original:
            raise RuntimeError(
                "beats.json changed during rendering. Run the batch again with its current contents."
            )
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=".beats-", delete=False
        ) as file:
            outgoing = Path(file.name)
            json.dump(document, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.chmod(outgoing, manifest.stat().st_mode & 0o777)
        os.replace(outgoing, manifest)
    except BaseException:
        if outgoing is not None:
            outgoing.unlink(missing_ok=True)
        shutil.rmtree(batch)
        raise
    return destinations
