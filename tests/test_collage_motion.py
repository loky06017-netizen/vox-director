import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from collage_motion import EFFECTS, Camera, Context, Pose, Timeline, render_mp4
from collage_motion.core import Cue, paint
from collage_motion.paper import hinged, roll_chart
from collage_motion.reveal import draw_path
from collage_motion.vox import render_vox_project


class EffectsTest(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGBA", (112, 124))
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((7, 10, 103, 112), fill="#294ab0")
        draw.ellipse((41, 22, 85, 66), fill="#f35a31")
        self.other = Image.new("RGBA", (112, 124), "#176f77")
        self.context = Context({"a": self.image, "b": self.other}, 24)
        self.pose = Pose(self.image, 96, 96)

    def test_all_named_effects_process_endpoints_and_middle(self):
        self.assertEqual(len(EFFECTS), 32)
        for name, effect in EFFECTS.items():
            kwargs = {"asset": "b"}
            if name == "puppet_animation":
                kwargs["parts"] = [
                    {"asset": "a", "pivot": [0.5, 0.5], "offset": [2, -5]}
                ]
            state = self.pose if effect.target == "layer" else Camera()
            for progress in (0, 0.31, 0.73, 1):
                with self.subTest(effect=name, progress=progress):
                    result = effect.function(state, progress, kwargs, self.context)
                    self.assertIsInstance(result, type(state))
                    if isinstance(result, Pose):
                        self.assertEqual(result.image.mode, "RGBA")
                        self.assertTrue(
                            all(
                                math.isfinite(x) for x in (*result.origin, result.scale)
                            )
                        )
                    else:
                        self.assertTrue(math.isfinite(result.zoom))

    def test_hinge_keeps_length_and_moves_into_depth(self):
        guide, _ = hinged(160, 0.66, {"hinge": 0.5, "intensity": 146})
        joint, tip = guide(80), guide(160)
        self.assertAlmostEqual(math.dist(joint, tip), 80)
        self.assertGreater(tip[1], 30)
        coil, _ = roll_chart(160, 0.37, {"radius": 0.07})
        self.assertGreater(abs(coil(120)[1]), 3)

    def test_unfold_reaches_original_pixels(self):
        effect = EFFECTS["paper_unfold"].function
        folded = effect(self.pose, 0, {}, self.context)
        self.assertNotEqual(folded.image.size, self.image.size)
        self.assertEqual(
            effect(self.pose, 1, {}, self.context).image.tobytes(), self.image.tobytes()
        )

    def test_reveal_reverse_and_repeatability(self):
        task = {
            "effect": "ink_reveal",
            "start": 0.25,
            "duration": 1.5,
            "ease": "linear",
        }
        forward = Cue.parse(task, "layer")
        reverse = Cue.parse(dict(task, reverse=True), "layer")
        beginning = forward.apply(self.pose, 0, self.context)
        ending = reverse.apply(self.pose, 2, self.context)
        self.assertIsNone(beginning.image.getbbox())
        self.assertIsNone(ending.image.getbbox())
        found = forward.apply(self.pose, 1, self.context).image.tobytes()
        self.assertEqual(
            found, reverse.apply(self.pose, 1, self.context).image.tobytes()
        )
        self.assertNotEqual(
            found, forward.apply(self.pose, 1, Context({}, 1235)).image.tobytes()
        )

    def test_stroke_uses_arc_length(self):
        image = Image.new("L", (140, 10))
        draw_path(
            ImageDraw.Draw(image), [(5, 4), (15, 4), (135, 4)], 0.25, fill=255, width=3
        )
        self.assertTrue(image.getpixel((36, 4)))
        self.assertFalse(image.getpixel((62, 4)))

    def test_pan_translation_depends_on_depth_without_distorting_sprite(self):
        image = Image.new("RGBA", (16, 12), "red")
        xs = []
        for depth in (-0.6, 0.9):
            canvas = Image.new("RGBA", (216, 220))
            paint(canvas, Pose(image, 108, 110, depth=depth), Camera(x=22), 1)
            left, top, right, bottom = canvas.getbbox()
            self.assertEqual((right - left, bottom - top), image.size)
            xs.append(left)
        self.assertLess(xs[1], xs[0] - 20)

    def test_morph_with_explicit_triangles(self):
        options = {
            "asset": "b",
            "protect_portrait": False,
            "triangles": [[0, 1, 2], [0, 2, 3]],
            "from_points": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "to_points": [[0, 0], [1, 0], [1, 0.94], [0, 1]],
        }
        actual = EFFECTS["photo_morph"].function(self.pose, 0.5, options, self.context)
        self.assertEqual(actual.image.size, self.image.size)
        self.assertEqual(
            EFFECTS["photo_morph"]
            .function(self.pose, 1, options, self.context)
            .image.tobytes(),
            self.other.tobytes(),
        )


class PipelineTest(unittest.TestCase):
    def make_scene(self, where):
        Image.new("RGBA", (80, 80), "#e8a456").save(where / "card.png")
        scene = {
            "version": 1,
            "size": [160, 240],
            "fps": 10,
            "assets": {"a": "card.png"},
            "shots": [
                {
                    "duration": 0.7,
                    "layers": [
                        {
                            "asset": "a",
                            "position": [80, 120],
                            "width": 84,
                            "effects": [{"effect": "paper_fold", "duration": 0.7}],
                        }
                    ],
                }
            ],
        }
        (where / "scene.json").write_text(json.dumps(scene))
        return scene

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_vox_adapter_renders_then_updates_only_selected_shot(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            self.make_scene(project)
            beats = {
                "beats": [
                    {
                        "id": "offline",
                        "shots": [
                            {"dur": 2, "collage_scene": "scene.json"},
                            {"dur": 9, "clip_path": "remote.mp4"},
                        ],
                    },
                    {"id": "skip", "collage_scene": "scene.json"},
                ]
            }
            (project / "beats.json").write_text(json.dumps(beats))
            (rendered,) = render_vox_project(project, beat_id="offline")
            self.assertTrue(rendered.is_file())
            result = json.loads((project / "beats.json").read_text())
            self.assertEqual(result["beats"][0]["shots"][0]["dur"], 0.7)
            self.assertEqual(result["beats"][0]["shots"][0]["clip_path"], str(rendered))
            self.assertEqual(
                result["beats"][0]["shots"][1], beats["beats"][0]["shots"][1]
            )
            self.assertEqual(result["beats"][1], beats["beats"][1])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_failed_frame_does_not_replace_existing_video(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            timeline = Timeline(self.make_scene(directory), directory)
            target = directory / "existing.mp4"
            target.write_bytes(b"existing file")
            original = timeline.frame

            def fail(index):
                if index:
                    raise ValueError("broken effect")
                return original(index)

            timeline.frame = fail
            with self.assertRaisesRegex(ValueError, "broken effect"):
                render_mp4(timeline, target)
            self.assertEqual(target.read_bytes(), b"existing file")

    def test_invalid_cue_does_not_silently_disappear(self):
        with self.assertRaisesRegex(ValueError, "effect"):
            Cue.parse({"effect": "typo", "duration": 1}, "layer")
        with self.assertRaisesRegex(ValueError, "duration"):
            Cue.parse({"effect": "paper_fold", "duration": 0}, "layer")


if __name__ == "__main__":
    unittest.main()
