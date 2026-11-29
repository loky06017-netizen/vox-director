"""Checks on the behavior introduced by the artistic refinement mode."""

import copy
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from collage_motion import EFFECTS, Camera, Context, Pose, Timeline
from collage_motion.brush import brush_matte
from collage_motion.clocks import sample_clock
from collage_motion.contracts import KEYS
from collage_motion.core import Cue, Layer, Track, paint, project_layer, sort_cues
from collage_motion.drawing import draw_groups
from collage_motion.editing import onscreen, registered_pose
from collage_motion.mattes import directional_wipe
from collage_motion.piece_layout import check_pieces, layout
from collage_motion.pose_rig import inspect, render
from collage_motion.rig import normalized_offset, world_point
from collage_motion.surface import crumple_limit, crumple_mesh, minimum_projected_area
from collage_motion.verified_morph import verified_mesh
from collage_motion.vox import render_vox_project


def rc(name, start=0, duration=1, **args):
    return {
        "effect": name,
        "start": start,
        "duration": duration,
        "ease": "linear",
        "params": args,
    }


def alpha(image):
    return np.asarray(image.getchannel("A"))


def closed_shape(size, path, color):
    art = Image.new("RGBA", size)
    ImageDraw.Draw(art).polygon(
        [(x * size[0], y * size[1]) for x, y in path], fill=color
    )
    return art


class ContractsTest(unittest.TestCase):
    def test_registered_effects_have_parameter_contracts(self):
        self.assertEqual(set(KEYS), set(EFFECTS))

    def test_halftone_alias_and_diagnostic_are_load_time(self):
        opt = Cue.parse(rc("halftone_reveal", step=9), "layer", refined=True).options
        self.assertEqual(opt, {"spacing": 9})
        with self.assertRaisesRegex(ValueError, "disagree"):
            Cue.parse(rc("halftone_reveal", step=13, spacing=22), "layer", refined=True)
        with self.assertRaisesRegex(ValueError, "unknown parameter.*spacin"):
            Cue.parse(rc("halftone_reveal", spacin=13), "layer", refined=True)
        with self.assertRaisesRegex(ValueError, "ir[i]s has a center"):
            Cue.parse(
                rc("mask_reveal", shape="iris", direction="down"), "layer", refined=True
            )
        art = Image.new("RGBA", (214, 140), "white")
        ctx = Context({}, 4, refined=True)
        a, b = [
            Cue.parse(rc("halftone_reveal", step=width), "layer", refined=True)
            .apply(Pose(art, 0, 0), 0.49, ctx)
            .image
            for width in (9, 31)
        ]

        def components(im):
            line = alpha(im)[36] > 100
            return np.count_nonzero(line[:-1] != line[1:])

        self.assertGreater(components(a), components(b) + 4)

    def test_four_directions_seed_and_timing(self):
        w, h = 130, 214
        expectations = {
            "right": (0, 0),
            "down": (0, 0),
            "left": (129, 0),
            "up": (0, 213),
        }
        for direction, (x, y) in expectations.items():
            current = directional_wipe(
                (w, h),
                0.4,
                {"shape": "linear", "direction": direction, "feather": 0},
                42,
            )
            self.assertEqual(current.getpixel((x, y)), 255)
            other = (w - 1 - x, y) if direction in ("left", "right") else (x, h - 1 - y)
            self.assertEqual(current.getpixel(other), 0)
        opts = {"shape": "ripped", "direction": "down", "feather": 0, "seed": 3}
        a = directional_wipe((w, h), 0.37, opts, 15)
        self.assertEqual(
            a.tobytes(), directional_wipe((w, h), 0.37, opts, 15).tobytes()
        )
        self.assertNotEqual(
            a.tobytes(),
            directional_wipe((w, h), 0.37, dict(opts, seed=8), 15).tobytes(),
        )
        prior = np.zeros((h, w), dtype=np.uint8)
        for t in np.linspace(0, 1, 127):
            here = np.asarray(directional_wipe((w, h), t, opts, 15))
            self.assertTrue(np.all(here >= prior))
            prior = here

    def test_holds_conflicts_and_valid_multiplication(self):
        first = dict(rc("paper_fold", 0, 1), fill="forwards", hold=0.2)
        with self.assertRaisesRegex(ValueError, "geometry cues"):
            sort_cues(
                [first, dict(rc("paper_curl", 1.1, 1), fill="none")],
                "layer",
                refined=True,
            )
        sort_cues(
            [first, dict(rc("paper_curl", 1.23, 1), fill="none")], "layer", refined=True
        )
        cue = Cue.parse(first, "layer", refined=True)
        self.assertTrue(cue.active(1.19))
        self.assertFalse(cue.active(1.21))
        slots = [
            dict(
                rc("dynamic_mask", 0.1, 1, shape="ellipse"),
                compose="multiply",
                priority=-20,
            ),
            dict(rc("halftone_reveal", 0.2, 1, spacing=13), compose="multiply"),
            dict(rc("motion_path", 0.1, 1, path=[[0, 0], [40, 0]]), priority=-50),
            dict(rc("paper_unfold", 0.1, 1), priority=20),
        ]
        self.assertEqual(
            [c.channel for c in sort_cues(slots, "layer", refined=True)],
            ["geometry", "position", "mask", "mask"],
        )
        slots[1].pop("compose")
        with self.assertRaisesRegex(ValueError, "mask cues"):
            sort_cues(slots, "layer", refined=True)
        with self.assertRaisesRegex(ValueError, "channel"):
            Cue.parse(
                dict(rc("stop_motion"), channel="position"), "layer", refined=True
            )

    def test_stop_motion_holds_selected_tracks_in_30fps_playback(self):
        art = Image.new("RGBA", (12, 12), "red")
        for rate, block in ((6, 5), (10, 3), (15, 2)):
            cue = rc(
                "stop_motion", 0, 1, fps=rate, jitter=0, tracks=["position"], effects=[]
            )
            pose = Pose(art, 0, 0)
            tracks = (
                Track.parse(
                    "position",
                    [
                        {"time": 0, "value": [0, 0]},
                        {"time": 1, "value": [90, 0], "ease": "linear"},
                    ],
                ),
                Track.parse(
                    "opacity",
                    [
                        {"time": 0, "value": 0},
                        {"time": 1, "value": 1, "ease": "linear"},
                    ],
                ),
            )
            layer = Layer(pose, sort_cues([cue], "layer", refined=True), tracks)
            ctx = Context({}, 8, refined=True)
            states = [layer.evaluate(i / 30, ctx) for i in range(30)]
            self.assertEqual(
                [round(state.x, 6) for state in states],
                [round((index // block) * 90 / rate, 6) for index in range(30)],
            )
            self.assertEqual(
                [state.opacity for state in states], [i / 30 for i in range(30)]
            )
            self.assertTrue(all(state.angle == state.y == 0 for state in states))
        args = {
            "fps": 10,
            "holds": [{"start": 0.2, "duration": 0.25}],
            "jitter": 1.1,
            "ramp": 0.1,
        }
        records = [sample_clock(frame / 30, 0, 1, args, 58) for frame in range(30)]
        self.assertEqual({s.sample for s in records[6:13]}, {0.2})
        self.assertEqual(records[7], sample_clock(7 / 30, 0, 1, args, 58))
        self.assertTrue(all(abs(c) < 1.11 for sample in records for c in sample.jitter))


class MediaAlgorithmsTest(unittest.TestCase):
    def test_tone_is_clipped_to_multiple_components_with_hole(self):
        outline = [
            [[0.1, 0.08], [0.61, 0.08], [0.61, 0.9], [0.1, 0.9], [0.1, 0.08]],
            [[0.27, 0.34], [0.45, 0.34], [0.45, 0.64], [0.27, 0.64], [0.27, 0.34]],
            [[0.7, 0.51], [0.9, 0.51], [0.9, 0.9], [0.7, 0.9], [0.7, 0.51]],
        ]
        art = Image.new("RGBA", (200, 200))
        tone = Image.new("RGBA", art.size, "#504640")
        ctx = Context({"tone": tone}, 584, refined=True)
        settings = {
            "texture_asset": "tone",
            "groups": [
                {
                    "kind": "tone",
                    "mask_paths": outline,
                    "start": 0,
                    "duration": 1,
                    "spacing": 8,
                    "angle": -35,
                },
            ],
        }
        pose = Pose(art, 0, 0)
        last = alpha(draw_groups(pose, 1, settings, ctx).image)
        self.assertFalse(last[:, 0:18].any())
        self.assertFalse(last[74:124, 58:88].any())
        self.assertGreater(np.count_nonzero(last[109:177, 146:177]), 100)
        self.assertGreater(np.count_nonzero(last[25:64, 28:106]), 100)
        first = alpha(draw_groups(pose, 0.25, settings, ctx).image)
        self.assertLess(np.count_nonzero(first), np.count_nonzero(last))

    def test_brush_accumulates_without_revealing_untouched_pixel(self):
        strokes = [
            {
                "path": [[0.06, 0.62], [0.30, 0.29], [0.65, 0.22]],
                "width": 28,
                "flow": 0.9,
                "dry": 0.62,
                "pressure": [0.3, 1, 0.5],
                "start": 0,
                "duration": 0.56,
            },
            {
                "path": [[0.49, 0.06], [0.54, 0.53]],
                "width": 23,
                "flow": 0.57,
                "dry": 0.75,
                "start": 0.24,
                "duration": 0.54,
            },
            {
                "path": [[0.88, 0.42], [0.67, 0.50], [0.38, 0.77]],
                "width": 35,
                "flow": 0.8,
                "dry": 0.3,
                "start": 0.55,
                "duration": 0.43,
            },
        ]
        size = (170, 120)
        ctx = Context({}, 31, refined=True)
        opts = {"strokes": strokes, "finish": "strict"}
        previous = np.zeros(size[::-1], dtype=np.uint8)
        for index in range(127):
            matte = np.asarray(brush_matte(size, index / 126, opts, ctx))
            self.assertTrue(np.all(matte >= previous))
            self.assertEqual(matte[116, 164], 0)
            previous = matte
        self.assertGreater(matte[37, 53], 90)
        self.assertGreater(matte[62, 110], 45)
        self.assertEqual(
            matte.tobytes(), np.asarray(brush_matte(size, 1, opts, ctx)).tobytes()
        )
        self.assertEqual(
            brush_matte(size, 1, dict(opts, finish="full"), ctx).getextrema(),
            (255, 255),
        )

    def test_registered_morph_survives_full_range_and_reversal(self):
        circle = [
            (
                0.5 + 0.37 * math.sin(i * math.tau / 32),
                0.5 - 0.37 * math.cos(i * math.tau / 32),
            )
            for i in range(32)
        ]
        concave = [
            (0.48, 0.14),
            (0.91, 0.49),
            (0.48, 0.86),
            (0.48, 0.64),
            (0.17, 0.64),
            (0.17, 0.36),
            (0.48, 0.36),
        ]
        size = (128, 128)
        first = closed_shape(size, circle, "#394a69")
        after = closed_shape(size, concave, "#be704c")
        pose = Pose(first, 0, 0)
        ctx = Context({"a": after}, 23, refined=True)
        params = {
            "asset": "a",
            "from_path": circle,
            "to_path": concave,
            "from_anchor": [0.5, 0.5],
            "to_anchor": [0.53, 0.5],
            "samples": 25,
        }
        mesh = verified_mesh(pose, params, ctx)
        self.assertGreater(mesh.area, 0.2)
        forward = Cue.parse(rc("object_morph", 0, 4, **params), "layer", refined=True)
        reverse = Cue.parse(
            dict(rc("object_morph", 0, 4, **params), reverse=True),
            "layer",
            refined=True,
        )
        for index in range(121):
            f = index / 120
            frame = forward.apply(pose, index / 30, ctx).image
            if index in (0, 120):
                self.assertEqual(
                    frame.tobytes(), (first if index == 0 else after).tobytes()
                )
            else:
                shape = Image.new("L", size)
                rim = mesh.before[:-1] + f * (mesh.after[:-1] - mesh.before[:-1])
                ImageDraw.Draw(shape).polygon(list(map(tuple, rim)), fill=255)
                inside = np.asarray(shape.filter(ImageFilter.MinFilter(7))) == 255
                self.assertTrue(np.all(alpha(frame)[inside] > 210), index)
            if index % 10 == 0:
                second = reverse.apply(pose, (120 - index) / 30, ctx).image
                self.assertLessEqual(
                    np.abs(
                        np.asarray(frame, dtype=int) - np.asarray(second, dtype=int)
                    ).max(),
                    2,
                )
        with self.assertRaisesRegex(ValueError, "components or holes"):
            verified_mesh(pose, dict(params, to_paths=[concave, circle]), ctx)
        with self.assertRaisesRegex(ValueError, "fold or degeneration"):
            verified_mesh(pose, dict(params, phase=0.5), ctx)

    def test_physical_occluder_takes_priority_and_exit_removes_only_piece(self):
        blank = Image.new("RGBA", (200, 180))
        paper = Image.new("RGBA", (80, 120), "#774812")
        photo = Image.new("RGBA", (40, 54), "#ef4922")
        pose = Pose(blank, 0, 0)
        ctx = Context({"paper": paper, "photo": photo}, 582, refined=True)
        rows = [
            {
                "id": "sheet",
                "asset": "paper",
                "position": [0.26, 0.5],
                "width": 0.45,
                "z": 5,
                "shadow": 0,
            },
            {
                "id": "photo",
                "asset": "photo",
                "position": [0.66, 0.5],
                "width": 0.25,
                "z": 1,
                "shadow": 0,
                "entrance": {
                    "kind": "under",
                    "occluder": "sheet",
                    "start": 0,
                    "duration": 0.49,
                    "offset": [-0.46, 0],
                },
                "exit": {
                    "kind": "under",
                    "occluder": "sheet",
                    "start": 0.63,
                    "duration": 0.37,
                    "offset": [-0.46, 0],
                },
            },
        ]
        for fraction in np.linspace(0, 1, 127):
            image = layout(pose, float(fraction), {"pieces": rows}, ctx).image
            self.assertEqual(image.getpixel((52, 90)), (119, 72, 18, 255))
        self.assertEqual(
            layout(pose, 0.54, {"pieces": rows}, ctx).image.getpixel((130, 90)),
            (239, 73, 34, 255),
        )
        self.assertEqual(
            layout(pose, 1, {"pieces": rows}, ctx).image.getpixel((130, 90))[3], 0
        )
        with self.assertRaisesRegex(ValueError, "above"):
            check_pieces({"pieces": [dict(rows[0], z=0), rows[1]]}, ctx)

    def test_new_camera_sampling_tracks_fractional_motion(self):
        sprite = Image.new("RGBA", (20, 20), "black")
        xcoord = np.arange(80)

        def read(pos, subpixel):
            canvas = Image.new("RGBA", (80, 80))
            paint(canvas, Pose(sprite, pos, 41), Camera(subpixel=subpixel), 1)
            a = alpha(canvas).sum(0)
            return float((a * xcoord).sum() / a.sum())

        self.assertEqual(read(40, False), read(40.38, False))
        self.assertAlmostEqual(read(40.38, True) - read(40, True), 0.38, delta=0.08)
        camera = Camera(x=0, zoom=1.12, target=(120, 70), perspective=0.6)
        self.assertEqual(
            project_layer(Pose(sprite, 120, 70, depth=0.54), camera, (240, 320), 1)[:2],
            (120, 70),
        )
        self.assertEqual(
            project_layer(
                Pose(sprite, 36, 22, screen_space=True), camera, (240, 320), 1
            )[:2],
            (36, 22),
        )

    def test_stress_grid_obeys_minimum_area_in_both_directions(self):
        cells = 7
        w, h, seed = 710, 840, 728
        focal = 2.8 * h
        safe = crumple_limit(w, h, cells, focal, seed)
        self.assertLess(safe, 1)
        self.assertLess(
            minimum_projected_area(crumple_mesh(w, h, cells, 1, seed)[1], cells, focal),
            0,
        )
        for p in np.linspace(0, safe, 127):
            mesh = crumple_mesh(w, h, cells, p, seed)[1]
            self.assertGreater(
                minimum_projected_area(mesh, cells, focal), 0.06 * w * h / cells**2
            )


class RigAndCompositionTest(unittest.TestCase):
    def test_rig_parts_are_rigid_pinned_and_prepare_alternative_foot(self):
        w = h = 126
        base = Image.new("RGBA", (w, h), "#b89a72")
        thigh = Image.new("RGBA", (32, 52), "#324759")
        foot = Image.new("RGBA", (29, 28), "#2e331c")
        alternate = Image.new("RGBA", foot.size, "#864433")
        ctx = Context({"leg": thigh, "foot": foot, "alt": alternate}, 42, refined=True)
        rig = [
            {
                "name": "upper",
                "asset": "leg",
                "pivot": [0.5, 0.25],
                "origin": [0.36, 0.17],
                "limits": [-20, 20],
            },
            {
                "name": "shoe",
                "asset": "foot",
                "parent": "upper",
                "pivot": [0.5, 0.55],
                "origin": [0.43, 0.47],
                "limits": [-25, 25],
                "markers": {"plant": [0.57, 0.65]},
                "min_overlap": 28,
            },
        ]
        args = {
            "rig": rig,
            "poses": [
                {"at": 0, "parts": {"upper": {"angle": -16}}},
                {
                    "at": 0.50,
                    "parts": {"upper": {"angle": 10}, "shoe": {"asset": "alt", "z": 4}},
                },
                {"at": 1, "parts": {"upper": {"angle": 16}}},
            ],
            "pins": [{"marker": "plant", "target": [0.59, 0.7]}],
            "padding": [10, 10],
        }
        pose = Pose(base, 70, 80)
        for f in np.linspace(0, 1, 121):
            _, joints, _, anchors = inspect(pose, f, args, ctx, check_seams=True)
            np.testing.assert_allclose(
                world_point(pose, anchors["plant"]),
                [70 + 0.09 * w, 80 + 0.2 * h],
                atol=1e-6,
            )
            for joint in joints:
                self.assertAlmostEqual(np.linalg.det(joint.matrix[:2, :2]), 1, places=6)
        _, a, _, _ = inspect(pose, 0.49, args, ctx)
        _, b, _, _ = inspect(pose, 0.50, args, ctx)
        self.assertIs(a[-1].art, foot)
        self.assertIs(b[-1].art, alternate)
        self.assertEqual(render(pose, 0.47, args, ctx).image.getpixel((0, 0))[3], 0)
        from collage_motion.rig import render_rig

        self.assertEqual(
            render_rig(pose, 0.47, args, Context(ctx.assets, 42)).image.getpixel(
                (0, 0)
            )[3],
            255,
        )
        outside = copy.deepcopy(args)
        outside["rig"][0]["origin"] = [1.4, 1.2]
        with self.assertRaisesRegex(ValueError, "clipped"):
            inspect(pose, 0.1, outside, ctx)

    def test_contact_is_bound_at_authored_event_and_cut_moves_subject_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            size = (80, 80)
            Image.new("RGBA", size).save(root / "blank.png")
            red = Image.new("RGBA", (20, 20), "red")
            red.save(root / "red.png")
            Image.new("RGBA", (20, 20), "#264439").save(root / "shoe.png")
            first_args = {
                "rig": [
                    {
                        "name": "shoe",
                        "asset": "shoe",
                        "pivot": [0.5, 0.5],
                        "origin": [0.36, 0.40],
                        "markers": {"toe": [0.58, 0.50]},
                        "limits": [-15, 15],
                    }
                ]
            }
            outgoing = {
                "duration": 2,
                "color": "#f2dabc",
                "contacts": [
                    {
                        "event": "kick",
                        "driver": "rig",
                        "marker": "toe",
                        "follower": "ball",
                    }
                ],
                "layers": [
                    {
                        "asset": "blank",
                        "id": "rig",
                        "position": [85, 117],
                        "depth": 0.16,
                        "effects": [rc("puppet_animation", 0, 1.5, **first_args)],
                    },
                    {
                        "asset": "red",
                        "id": "ball",
                        "position": [120, 118],
                        "depth": 0.16,
                        "effects": [
                            rc("motion_path", "kick", 1.4, path=[[0.0, 0], [84.0, 0]])
                        ],
                    },
                ],
            }
            incoming = {
                "color": "#396876",
                "layers": [
                    {
                        "asset": "red",
                        "id": "cap",
                        "position": [75, 90],
                        "width": 37,
                        "effects": [rc("motion_path", 0, 1, path=[[0.0, 0], [22, 30]])],
                    },
                ],
            }
            outgoing["transition"] = {
                **rc(
                    "match_cut",
                    1.0,
                    0.8,
                    cut_at=0.5,
                    hold=0.24,
                    release=0.3,
                    registration={"from": "ball", "to": "cap"},
                ),
                "destination_at": 0.2,
                "to": incoming,
            }
            doc = {
                "version": 1,
                "engine_mode": "refined",
                "size": [240, 300],
                "fps": 30,
                "assets": {"blank": "blank.png", "red": "red.png", "shoe": "shoe.png"},
                "events": {"kick": 0.4},
                "shots": [outgoing],
            }
            timeline = Timeline(doc, root)
            scene = timeline.shots[0].composition
            rig, ball = (l.evaluate(0.4, timeline.context) for l in scene.layers)
            center = np.array([ball.x, ball.y])
            np.testing.assert_allclose(
                world_point(rig, rig.anchors["toe"]), center, atol=1e-6
            )
            first = onscreen(ball, Camera(), (240, 300), 1)
            incoming_pose = replace(first, x=23, y=34, angle=21, scale=1.4)
            points = ((0.25, 0.5), (0.75, 0.5))
            mapped = registered_pose(first, incoming_pose, points, points, 1)
            for mark in points:
                np.testing.assert_allclose(
                    world_point(first, normalized_offset(first, mark)),
                    world_point(mapped, normalized_offset(mapped, mark)),
                    atol=1e-6,
                )

            def at(index):
                image = timeline.frame(index)
                rgb = np.asarray(image)
                hit = np.all(rgb == [255, 0, 0, 255], axis=2)
                return rgb[0, 0, :3], np.where(hit)[1].mean()

            prev, pos = at(41)
            fresh, new = at(42)
            later, next_pos = at(43)
            self.assertTupleEqual(tuple(prev), (242, 218, 188))
            self.assertTupleEqual(tuple(fresh), (57, 104, 118))
            self.assertEqual(tuple(fresh), tuple(later))
            self.assertLess(abs((new - pos) - (next_pos - new)), 1.01)
            self.assertAlmostEqual(30 * (next_pos - new), 60, delta=30)

    def test_refined_vox_adapter_preserves_unrelated_shot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGBA", (28, 30), "orange").save(root / "card.png")
            scene = {
                "version": 1,
                "engine_mode": "refined",
                "size": [90, 140],
                "fps": 30,
                "assets": {"sample": "card.png"},
                "shots": [
                    {
                        "duration": 0.4,
                        "layers": [
                            {
                                "asset": "sample",
                                "position": [45, 65],
                                "effects": [
                                    rc(
                                        "halftone_reveal",
                                        0,
                                        0.3,
                                        step=7,
                                        direction="down",
                                    )
                                ],
                            }
                        ],
                    }
                ],
            }
            (root / "sample.json").write_text(json.dumps(scene))
            untouched = {"dur": 3.5, "clip_path": "preexisting.mp4"}
            (root / "beats.json").write_text(
                json.dumps(
                    {
                        "beats": [
                            {
                                "id": "clip",
                                "shots": [{"collage_scene": "sample.json"}, untouched],
                            }
                        ]
                    }
                )
            )
            result = render_vox_project(root, beat_id="clip")
            self.assertTrue(result[0].is_file())
            data = json.loads((root / "beats.json").read_text())
            self.assertEqual(data["beats"][0]["shots"][0]["dur"], 0.4)
            self.assertEqual(data["beats"][0]["shots"][1], untouched)
