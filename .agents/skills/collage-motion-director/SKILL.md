---
name: collage-motion-director
description: Turn a director's script into a visual beat plan and a runnable Collage Motion Engine JSON scene for Vox Director. Use for choosing and combining editorial paper-collage effects, composing layered photographs, fitting camera and transition timing, rendering local H.264 MP4, and checking individual effects and the finished video. Подходит для режиссуры бумажных коллажей и локального рендера их анимации.
license: MIT
compatibility: Codex or another Agent Skills host, Vox Director with collage_motion, Python 3.10+, Pillow, NumPy, FFmpeg and ffprobe. The render runs offline.
---

# Collage Motion Director

Turn the brief, director's script, or storyboard into visual beats, a scene JSON, and a checked render. Work in the user's repository and use its supplied photographs and paper elements. Keep the requested framing, runtime, language, and publication scope.

## Direct the scene

1. Read the brief as a sequence of changes in what the viewer should notice. For each beat, identify the subject, a key action or reveal, the relevant assets, the surrounding planes, the entrance, and the outgoing frame.
2. Choose the principal effect with [the effect catalog](references/effects.md) and [the direction rules](references/direction.md). Use a secondary effect only when it supports the same cue. Choose a cut when the scene already reads without a transition.
3. Record the choices in the scene JSON. Give each layer a registered position and depth, and each cue its own start, duration, and easing. Put captions in `overlays` to anchor them independently of the camera. Preview the assembled frame before animating it.
4. When a script requests an effect by name, use the corresponding module and inspect intermediate poses. If the required art or geometry is missing, report the exact missing asset or capability. Describe a substitute as a substitution.
5. Use [the rendering and QA workflow](references/render-and-qc.md). Inspect each effect at its onset, middle, and settled state. Run the final decode and check the actual file before delivering it.

## Choose the working example

- [Layered reveal](examples/layered-reveal.json) shows a registered reveal and a slow depth move.
- [Composition transition](examples/composition-transition.json) shows two independent layer stacks with a screen overlay option.
- The repository's `examples/collage_motion/photo-showreel.json` demonstrates the 12 priority techniques individually. `docs/collage-motion-engine-delivery.md` records the verified export and renderer limits.

## Handle assets and delivery

Use the repository's local renderer. Document licenses and attribution for photographs. Use rigid photo layers for people and use independently supplied registered parts for puppet animation. Keep publication separate from local output and obtain authorization for the repository, branch, and files before pushing externally.
