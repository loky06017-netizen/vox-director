import argparse
from pathlib import Path

from . import EFFECTS, V2_EFFECTS, load_scene, render_mp4
from .vox import render_vox_project


def main():
    parser = argparse.ArgumentParser(
        description="Render paper-collage timelines locally"
    )
    sub = parser.add_subparsers(dest="method", required=True)
    render = sub.add_parser("render")
    render.add_argument("scene", type=Path)
    render.add_argument("output", type=Path)
    render.add_argument("--crf", type=int, default=17)
    render.add_argument("--preset", default="fast")
    sample = sub.add_parser("frame")
    sample.add_argument("scene", type=Path)
    sample.add_argument("index", type=int)
    sample.add_argument("output", type=Path)
    vox = sub.add_parser(
        "vox", help="Render collage_scene entries in Vox Director beats.json"
    )
    vox.add_argument("directory", type=Path)
    vox.add_argument("--beat")
    effects = sub.add_parser("effects")
    effects.add_argument("--v2", action="store_true", help="List the 24 v2 effects")
    effects.add_argument(
        "--params", action="store_true", help="List accepted refined parameters"
    )
    validate = sub.add_parser(
        "validate", help="Load and preflight a scene before rendering"
    )
    validate.add_argument("scene", type=Path)
    options = parser.parse_args()
    if options.method == "effects":
        from .contracts import KEYS

        for name in V2_EFFECTS if options.v2 else EFFECTS:
            suffix = f"\t{KEYS.get(name, '')}" if options.params else ""
            print(f"{name}\t{EFFECTS[name].target}{suffix}")
        return
    try:
        if options.method == "vox":
            for path in render_vox_project(options.directory, beat_id=options.beat):
                print(path)
            return
        timeline = load_scene(options.scene)
        if options.method == "validate":
            print(
                f"{timeline.frames} frames at {timeline.fps} fps, {timeline.width}x{timeline.height}"
            )
        elif options.method == "frame":
            options.output.parent.mkdir(parents=True, exist_ok=True)
            timeline.frame(options.index).save(options.output)
        else:

            def report(frame, count):
                if frame % (timeline.fps * 2) == 0 or frame == count:
                    print(f"{frame}/{count} frames", flush=True)

            render_mp4(
                timeline,
                options.output,
                crf=options.crf,
                preset=options.preset,
                progress=report,
            )
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
