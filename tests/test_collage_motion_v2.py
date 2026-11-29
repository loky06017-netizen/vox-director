import io
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from collage_motion import EFFECTS, V2_EFFECTS, Camera, Context, Pose, Timeline
from collage_motion.camera import registered_cut
from collage_motion.core import Cue, project_layer
from collage_motion.marks import line_mask
from collage_motion.paper import curl_chart
from collage_motion.rig import joint_frames
from collage_motion.trajectory import with_holds
from collage_motion.vectors import read_svg

ROUND = [
    [0.5, 0.14],
    [0.83, 0.24],
    [0.91, 0.5],
    [0.83, 0.76],
    [0.5, 0.86],
    [0.17, 0.76],
    [0.09, 0.5],
    [0.17, 0.24],
    [0.5, 0.14],
]
DIAMOND = [[0.5, 0.07], [0.94, 0.5], [0.5, 0.93], [0.06, 0.5], [0.5, 0.07]]
RING = (tuple(map(tuple, ROUND)),)


class EffectV2Test(unittest.TestCase):
    def setUp(self):
        self.photograph = Image.new("RGBA", (96, 100))
        draw = ImageDraw.Draw(self.photograph)
        draw.ellipse((11, 9, 85, 92), fill="#407399")
        draw.polygon(((16, 76), (43, 38), (72, 75)), fill="#e9aa65")
        self.blank = Image.new("RGBA", self.photograph.size)
        self.sprite = Image.new("RGBA", (31, 28), "#7f9652")
        self.ctx = Context(
            {"photo": self.photograph, "blank": self.blank, "part": self.sprite},
            81,
            {"outline": RING},
        )
        self.pose = Pose(self.photograph, 66, 60)

    def effect(self, name, p, **kwargs):
        return EFFECTS[name].function(self.pose, p, kwargs, self.ctx)

    def test_v2_has_exactly_24_unique_public_effects(self):
        self.assertEqual(len(set(V2_EFFECTS)), 24)
        self.assertTrue(set(V2_EFFECTS) <= EFFECTS.keys())

    def test_svg_nested_transforms_subpaths_and_curves(self):
        paths = read_svg(
            io.BytesIO(b"""
          <svg xmlns="http://www.w3.org/2000/svg" viewBox="10 20 100 100">
            <g transform="translate(10 20)">
              <path d="M 0,0 C 65 0, 65 100, 100 100 A 15 12 0 0 0 100 70 Z"/>
              <g transform="translate(10 0) scale(2)">
                <line x1="10" y1="20" x2="30" y2="30"/>
              </g>
            </g>
          </svg>
        """)
        )
        self.assertEqual(len(paths), 2)
        self.assertGreater(len(paths[0]), 20)
        self.assertEqual(paths[0][0], paths[0][-1])
        self.assertEqual(paths[1], ((0.3, 0.4), (0.7, 0.6)))

    def test_curl_curvature_shading_direction_and_return(self):
        guide, _ = curl_chart(100, 0.83, {"hinge": 0.4, "intensity": 208})
        self.assertGreater(abs(guide(75)[1] - guide(55)[1]), 7)
        downward = self.effect(
            "paper_curl", 0.53, direction="down", intensity=215, shadow=0.55
        )
        corner = self.effect(
            "paper_curl", 0.53, corner="bottom-left", intensity=215, shadow=0.55
        )
        self.assertNotEqual(downward.image.tobytes(), corner.image.tobytes())
        self.assertEqual(
            self.effect("paper_curl", 1, elasticity=0.5).image.tobytes(),
            self.photograph.tobytes(),
        )

    def test_pressure_and_materials_change_stroke_and_fill_respects_path(self):
        outputs = [
            line_mask(
                self.photograph.size,
                RING,
                0.61,
                6,
                3,
                medium,
                0.27,
                0.7,
                [[0, 0.45], [0.43, 1.6], [1, 0.7]],
            ).tobytes()
            for medium in ("pencil", "ink", "marker")
        ]
        self.assertEqual(len(set(outputs)), 3)
        before = self.effect("stroke_reveal", 0.58, svg="outline", fill_asset="photo")
        after = self.effect("stroke_reveal", 1, svg="outline", fill_asset="photo")
        self.assertEqual(before.image.getpixel((47, 53))[3], 0)
        self.assertEqual(after.image.getpixel((47, 53))[3], 255)
        self.assertEqual(after.image.getpixel((1, 1))[3], 0)

    def test_hand_draw_has_photo_derived_hatching(self):
        options = {
            "svg": "outline",
            "detail": [[0.2, 0.7], [0.5, 0.4], [0.75, 0.67]],
            "spacing": 9,
        }
        pose = replace(self.pose, image=self.blank)
        draw = EFFECTS["hand_draw_animation"].function
        early = draw(pose, 0.30, dict(options, texture_asset="photo"), self.ctx)
        no_hatch = draw(pose, 1, options, self.ctx)
        final = draw(pose, 1, dict(options, texture_asset="photo"), self.ctx)
        self.assertTrue(early.image.getbbox())
        self.assertNotEqual(no_hatch.image.tobytes(), final.image.tobytes())
        self.assertGreater(
            np.count_nonzero(np.asarray(final.image.getchannel("A"))),
            np.count_nonzero(np.asarray(early.image.getchannel("A"))),
        )

    def test_eight_fragment_entrances_register_back_to_original_alpha(self):
        modes = [
            "unfold",
            "flip",
            "drop",
            "stroke",
            "halftone",
            "mask",
            "under",
            "tear",
        ]
        original = self.photograph.tobytes()
        outputs = set()
        for mode in modes:
            kwargs = {"grid": [2, 2], "entrances": [mode], "shadow": 0.4}
            first = self.effect("paper_fragment_assembly", 0, **kwargs)
            middle = self.effect("paper_fragment_assembly", 0.45, **kwargs)
            self.assertFalse(first.image.getbbox())
            self.assertTrue(middle.image.getbbox())
            outputs.add(middle.image.tobytes())
            self.assertEqual(
                self.effect("paper_fragment_assembly", 1, **kwargs).image.tobytes(),
                original,
            )
        self.assertEqual(len(outputs), 8)

    def test_pressure_reveals_respect_alpha_and_ink_modes_differ(self):
        for name in ["brush_reveal", "ink_spread"]:
            with self.subTest(effect=name):
                mid = self.effect(name, 0.50, direction="left", roughness=0.7)
                self.assertTrue(mid.image.getbbox())
                self.assertEqual(mid.image.getpixel((0, 0))[3], 0)
                self.assertEqual(
                    self.effect(name, 1).image.tobytes(), self.photograph.tobytes()
                )
        ink = self.effect("ink_spread", 0.50, mode="ink", color="#163842")
        revealed = self.effect("ink_spread", 0.50)
        self.assertNotEqual(ink.image.tobytes(), revealed.image.tobytes())

    def test_matte_boolean_opens_real_svg_and_preserves_hole(self):
        visible = self.effect(
            "dynamic_mask",
            1,
            masks=[
                {"shape": "svg", "svg": "outline"},
                {"shape": "ellipse", "radii": [0.1, 0.2], "combine": "subtract"},
            ],
        ).image
        self.assertEqual(visible.getpixel((48, 50))[3], 0)
        self.assertGreater(visible.getpixel((48, 25))[3], 200)
        comp = self.effect(
            "dynamic_mask",
            1,
            masks=[
                {"shape": "rect", "radii": [0.40, 0.42]},
                {"shape": "paper", "radii": [0.2, 0.2], "combine": "intersect"},
            ],
        ).image
        self.assertEqual(comp.getpixel((48, 25))[3], 0)
        self.assertTrue(comp.getpixel((48, 50))[3])

    def test_rig_child_inherits_rigid_parent_and_uses_bounded_angles(self):
        parts = [
            {
                "name": "torso",
                "pivot": [0.5, 0.5],
                "keys": [[0, 0], [1, 72]],
                "limits": [-12, 12],
            },
            {
                "name": "head",
                "parent": "torso",
                "pivot": [0.5, 0.2],
                "keys": [[0, 0], [1, 18]],
                "limits": [-4, 4],
            },
        ]
        transforms = joint_frames(parts, 100, 100, 1)
        for matrix in transforms.values():
            self.assertAlmostEqual(np.linalg.det(matrix), 1)
        root, child = transforms.values()
        self.assertAlmostEqual(math.degrees(math.acos(root[0, 0])), 12)
        coords = np.array([50, 20, 1])
        np.testing.assert_allclose(root @ coords, child @ coords)
        child_art = dict(parts[0], asset="part", origin=[0.51, 0.41])
        fn = EFFECTS["puppet_animation"].function
        start = fn(
            replace(self.pose, image=self.blank), 0, {"rig": [child_art]}, self.ctx
        )
        end = fn(
            replace(self.pose, image=self.blank), 1, {"rig": [child_art]}, self.ctx
        )
        self.assertNotEqual(start.image.tobytes(), end.image.tobytes())

    def test_morph_contains_transported_texture_and_rejects_faces(self):
        kwargs = {
            "asset": "photo",
            "from_path": ROUND,
            "to_path": DIAMOND,
            "samples": 16,
        }
        result = self.effect("object_morph", 0.5, **kwargs)
        self.assertTrue(result.image.getbbox())
        self.assertEqual(result.image.getpixel((0, 0))[3], 0)
        self.assertNotEqual(result.image.tobytes(), self.photograph.tobytes())
        with self.assertRaisesRegex(ValueError, "non-portrait"):
            self.effect("object_morph", 0.5, **kwargs, subject="portrait")

    def test_cubic_motion_uses_holds_orientation_and_final_endpoint(self):
        self.assertAlmostEqual(with_holds(0.48, [{"at": 0.5, "hold": 0.2}]), 0.5)
        self.assertAlmostEqual(with_holds(0.62, [{"at": 0.5, "hold": 0.2}]), 0.525)
        args = {"beziers": [[[0, 0], [0, -24], [68, -28], [73, 0]]], "elasticity": 0.9}
        end = self.effect("motion_path", 1, **args)
        self.assertAlmostEqual(end.x, self.pose.x + 73)
        self.assertAlmostEqual(end.y, self.pose.y)
        turning = self.effect("motion_path", 0.20, **args, orient=True)
        nonturning = self.effect("motion_path", 0.20, **args)
        self.assertNotEqual(turning.angle, nonturning.angle)

    def test_match_cut_registration_colocates_object_then_releases(self):
        frame = Image.new("RGBA", (100, 100), "white")
        ImageDraw.Draw(frame).rectangle((57, 47, 63, 53), fill="red")
        args = {
            "from_subject": {"width": 20, "position": [36, 40], "angle": 12},
            "to_subject": {"width": 10, "position": [60, 50], "angle": -8},
        }
        at_cut = registered_cut(frame, 0.5, 0.5, args, 1, (255, 255, 255, 255))
        self.assertEqual(at_cut.getpixel((36, 40)), (255, 0, 0, 255))
        self.assertEqual(
            registered_cut(frame, 1, 0.5, args, 1, "white").tobytes(), frame.tobytes()
        )

    def test_focus_return_and_six_projected_spatial_planes(self):
        pan = EFFECTS["multi_layer_parallax"].function
        focus = EFFECTS["rack_focus"].function
        settings = {"depths": [0.67, -0.67], "aperture": 12, "max_blur": 17}
        camera = pan(
            Camera(), 0.75, {"perspective": 0.69, "offset": [50, -12]}, self.ctx
        )
        points = [
            project_layer(replace(self.pose, depth=z), camera, (144, 160), 1)
            for z in (-0.70, -0.43, -0.19, 0.14, 0.4, 0.65)
        ]
        self.assertEqual(len({round(point[0], 4) for point in points}), 6)
        self.assertEqual(len({round(point[2], 4) for point in points}), 6)
        mid = focus(camera, 0.5, dict(settings, **{"return": True}), self.ctx)
        end = focus(camera, 1, dict(settings, **{"return": True}), self.ctx)
        self.assertAlmostEqual(mid.focus, -0.67)
        self.assertAlmostEqual(end.focus, 0.67)
        self.assertEqual(
            project_layer(replace(self.pose, depth=0.67), end, (144, 160), 1)[3], 0
        )

    def test_type_styles_and_both_alphabets_produce_marks(self):
        variants = [
            "draw",
            "letters",
            "words",
            "print",
            "newsprint",
            "unfold",
            "fragments",
        ]
        plate = replace(self.pose, image=Image.new("RGBA", (314, 70)))
        effect = EFFECTS["kinetic_typography"].function
        for variant in variants:
            with self.subTest(variant=variant):
                style = {"text": "ФУТБОЛ / FOOTBALL", "mode": variant}
                mid = effect(plate, 0.50, style, self.ctx).image
                final = effect(plate, 1, style, self.ctx).image
                self.assertTrue(final.getbbox())
                self.assertNotEqual(mid.tobytes(), final.tobytes())

    def test_present_effects_are_repeatable_and_reverse_progress_is_symmetric(self):
        asset = self.photograph
        opts = {
            "stroke_reveal": {"svg": "outline", "medium": "marker"},
            "paper_curl": {"corner": "top-right", "settle": False},
            "paper_fragment_assembly": {"entrances": ["under", "tear"], "grid": [2, 2]},
            "puppet_animation": {
                "rig": [{"name": "arm", "asset": "part", "pivot": [0.5, 0.4]}]
            },
            "hand_draw_animation": {
                "svg": "outline",
                "detail": DIAMOND,
                "texture_asset": "photo",
            },
            "object_morph": {"asset": "photo", "from_path": ROUND, "to_path": DIAMOND},
            "paper_crumple": {"grid": 3},
            "kinetic_typography": {"text": "КАДР / FRAME", "mode": "draw"},
            "seamless_transition": {"asset": "photo", "shape": "torn"},
            "match_cut": {"asset": "photo", "register": [1, 2]},
        }
        for name in V2_EFFECTS:
            if name == "stop_motion":
                continue
            kind = EFFECTS[name].target
            base = replace(self.pose, image=asset) if kind == "layer" else Camera()
            task = {
                "effect": name,
                "duration": 1,
                "ease": "linear",
                "params": dict(
                    asset="photo",
                    **{k: v for k, v in opts.get(name, {}).items() if k != "asset"},
                ),
            }
            a = Cue.parse(task, kind)
            b = Cue.parse(dict(task, reverse=True), kind)
            with self.subTest(effect=name):
                left = a.apply(base, 0.375, self.ctx)
                right = b.apply(base, 0.625, self.ctx)
                repeat = a.apply(base, 0.375, self.ctx)
                if kind == "camera":
                    self.assertEqual(left, right)
                    self.assertEqual(left, repeat)
                else:
                    self.assertEqual(left.image.tobytes(), right.image.tobytes())
                    self.assertEqual(left.image.tobytes(), repeat.image.tobytes())
                    self.assertEqual(left.origin, right.origin)
                    self.assertEqual(
                        (left.x, left.y, left.angle, left.scale, left.opacity),
                        (right.x, right.y, right.angle, right.scale, right.opacity),
                    )

    def test_three_effects_share_geometry_mask_and_motion_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.photograph.save(root / "photo.png")
            cues = [
                {
                    "effect": "paper_curl",
                    "duration": 1.1,
                    "priority": 10,
                    "params": {"settle": False},
                },
                {"effect": "halftone_reveal", "duration": 1.4, "priority": 20},
                {
                    "effect": "motion_path",
                    "duration": 1.4,
                    "priority": 30,
                    "channel": "position",
                    "params": {"path": [[0, 0], [25, -10]]},
                },
            ]
            description = {
                "asset": "photo",
                "position": [48, 63],
                "width": 84,
                "presets": ["land"],
            }
            doc = {
                "version": 1,
                "size": [170, 180],
                "fps": 20,
                "assets": {"photo": "photo.png"},
                "presets": {
                    "land": {
                        "effects": cues,
                        "tracks": {"rotation": [{"time": 0, "value": 1}]},
                    }
                },
                "shots": [{"duration": 1.5, "layers": [description]}],
            }
            timeline = Timeline(doc, root)
            a, b, c = (timeline.frame(frame).tobytes() for frame in (0, 12, 29))
            self.assertEqual(len({a, b, c}), 3)
            self.assertEqual(timeline.frame(12).tobytes(), b)
            description["effects"] = [
                {"effect": "paper_fold", "duration": 0.8, "priority": 10}
            ]
            with self.assertRaisesRegex(ValueError, "distinct priorities"):
                Timeline(doc, root)

    def test_stop_motion_freezes_clock_with_seeded_microjitter(self):
        fn = EFFECTS["stop_motion"].function
        a, b = [
            fn(replace(self.pose, time=t), 0.50, {"fps": 10, "jitter": 1.2}, self.ctx)
            for t in (0.31, 0.36)
        ]
        self.assertEqual((a.x, a.y, a.angle, a.time), (b.x, b.y, b.angle, b.time))
        self.assertEqual(a.time, 0.3)
        self.assertLessEqual(abs(a.x - self.pose.x), 1.2)

    def test_animated_depth_reorders_visible_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGBA", (12, 12), "red").save(root / "red.png")
            Image.new("RGBA", (12, 12), "blue").save(root / "blue.png")
            doc = {
                "version": 1,
                "fps": 10,
                "size": [40, 40],
                "assets": {"red": "red.png", "blue": "blue.png"},
                "shots": [
                    {
                        "duration": 1.2,
                        "depth_order": True,
                        "layers": [
                            {"asset": "red", "position": [20, 20], "depth": 0.3},
                            {
                                "asset": "blue",
                                "position": [20, 20],
                                "depth": -0.7,
                                "tracks": {
                                    "depth": [
                                        {"time": 0, "value": -0.7},
                                        {"time": 1, "value": 0.8},
                                    ]
                                },
                            },
                        ],
                    }
                ],
            }
            timeline = Timeline(doc, root)
            self.assertEqual(timeline.frame(0).getpixel((20, 20)), (255, 0, 0, 255))
            self.assertEqual(timeline.frame(11).getpixel((20, 20)), (0, 0, 255, 255))
