# AR Virtual Painter

A virtual drawing canvas that uses MediaPipe and OpenCV to track hand gestures and render brush strokes in real time. The drawing pipeline runs on the CPU and supports two hands, shape recognition and mirrored strokes.

Follow the [gesture recognizer](core/gestures.py), [camera pipeline](core/pipeline.py) and [canvas](paint/canvas.py) to see how a hand movement becomes a stroke.

## Run locally

```bash
pip install -r requirements.txt
python tools/download_models.py
python app.py
```

Press **H** in the window for the gesture and key reference.

---

## Gestures

| Gesture | Action |
|---|---|
| Index finger up | Paint |
| Index + middle up | Move the cursor / hover a tool |
| …then touch thumb to index | **Air tap** — click instantly instead of waiting |
| Pinch thumb + index, then spread | Set brush size |
| **Pinch with both hands** | Grab the artwork: move, scale and rotate it |
| Both hands drawing | Paint with two hands at once |
| Closed fist (hold ~1s) | Clear the canvas |

**Keys** — `S` save · `Z` undo · `C` clear · `E` eraser · `B` shape snapping ·
`M` symmetry · `I` index focus · `G` curve smoothing · `P` pressure ·
`K` hand overlay · `[` `]` brush size · `Tab` fullscreen · `H` help · `Q` quit

Saving writes two files to `captures/`: the artwork as a **transparent PNG** and
a flattened screenshot.

---

## Clean lines

Three independent things make a drawn line look hand-drawn instead of digitised,
and all three are needed:

**A calmer filter for the painting fingertip.** The overlay and the brush want
opposite trades — the skeleton should feel instant, but a drawn line is
permanent and is worth a little latency for a steadier hand. So the fingertip
runs through its own One Euro filter, tuned much smoother than the one driving
the overlay, fed from the *raw* landmark rather than the already-smoothed one so
the two don't compound.

**Curve fitting instead of a polyline** (`G`). Samples arrive once per frame, so
joining them with straight lines leaves a visible corner every 33 ms. Each new
sample instead extends a quadratic curve running between the midpoints of
consecutive samples, with the sample itself as the control point — smooth across
every join, for half a sample of latency.

**A deadband.** A fingertip is never perfectly still. Without a minimum move
distance, holding position keeps stacking samples on one spot and the pressure
ramp turns the end of every stroke into a blob.

Strokes also ignore the first couple of frames after the draw pose engages,
because the fingertip is still travelling from whatever pose preceded it — that
was putting a small hook on the start of every line.

## Index focus

Only one finger does the drawing, so only one finger should compete for
attention. In focus mode (`I`, on by default) the index chain keeps full
brightness with tighter, faster-flowing dots and gains a rotating targeting
reticle on the fingertip; the rest of the hand drops to a faint outline that
frames it rather than crowding it.

## The hand features

**Two-handed painting.** Each hand gets its own track id, its own smoothing
filter and its own in-progress stroke, so both can paint simultaneously without
the strokes joining up.

**Pressure-sensitive strokes.** Width responds to how fast you move and how
close your hand is. Move slowly and deliberately for a fat stroke; flick and it
tapers thin. Reach toward the camera and the line thickens — hand distance
stands in for pen pressure. Segments are drawn as tapered quads, so the width
ramps continuously instead of stepping.

**Shape snapping** (`B`). Drawing a straight line in mid-air is genuinely hard —
there is nothing to brace against. So rather than demanding precision, a
finished stroke is examined and, if you clearly meant a line, circle, rectangle
or triangle, it is replaced with the exact version. Anything ambiguous is left
untouched: guessing wrong is far more annoying than not guessing.

**Kaleidoscope symmetry** (`M`). Cycles 1 → 2 → 4 → 6 → 8-fold. Every stroke is
mirrored and rotated about the canvas centre, with faint guide spokes showing
where. One casual squiggle becomes a mandala.

**Two-hand grab.** Pinch with both hands to move, scale and rotate the whole
artwork, with a live percentage and angle readout. Two points give exactly the
translation, uniform scale and rotation you'd expect from grabbing something
with both hands.

**Air tap.** Dwell-to-select is safe but slow. With the cursor pose held, touch
your thumb to your index finger to fire the button under the cursor
immediately. Hold-to-confirm buttons (clear canvas) deliberately refuse it.

---

## How it works

```
core/     camera (threaded), hand tracker, One Euro filters,
          gesture classification, the tracking pipeline
paint/    the RGB + alpha canvas, and the shape recogniser
ui/       theme primitives, neon skeleton, dock, HUD
app.py    main loop and interaction wiring
config.py every tunable in one place
```

Some decisions worth explaining:

**One Euro filtering, not a moving average.** It smooths hard when the hand is
nearly still, where jitter is most visible, and backs off when the hand moves
fast, where lag is most visible. A fixed-strength filter has to trade one
against the other; this one doesn't.

**An explicit alpha channel instead of the threshold-mask trick.** The usual
OpenCV painter thresholds a black canvas into a mask and bitwise-ORs it onto the
frame. That destroys anti-aliasing, cannot draw dark colours (they fall under
the threshold and read as background), and makes "erasing" really mean
"painting black". Keeping an 8-bit coverage channel next to the colour channel
fixes all three and gives transparent PNG export for free.

**A two-stage pipeline.** Inference costs ~20 ms and rendering ~25 ms. Run them
in sequence and the ceiling is ~22 FPS. A worker thread tracks frame N+1 while
the main thread renders frame N, so the frame rate becomes the slower of the
two rather than their sum. The worker publishes each frame together with the
landmarks computed *from* that frame, so the overlay never drifts behind the
hand it belongs to.

**Rotation-invariant finger detection.** The common `tip.y < pip.y` test only
works with the hand upright. Comparing each fingertip's distance from the wrist
against its middle joint's works at any hand angle, because a curled finger
folds its tip back toward the wrist.

The `reach` term exists for one specific reason: a closed fist also puts the
thumb and index tips together, so distance alone reads a fist as a pinch. A
pinch holds the fingers out in front of the palm; a fist folds them onto it.

**Shape recognition tests corners before roundness, then checks the fit.**
Counting corners alone cannot tell a square from a circle — reduce a circle to
four points and you get four corners at almost exactly 90°. Radial spread alone
can't either: a square's distance-from-centre only varies by about 10% between
its half-side and its half-diagonal, which passes most circle tests. What does
separate them is whether the stroke *hugs* the polygon: a circle bulges away
from its inscribed square between the corners, a real square stays on its edges.

**Live transforms always resample from the original.** Warping the canvas
in place each frame would compound interpolation error and smear the artwork
within seconds, so the grab snapshots the artwork once and every frame maps
that original through the current transform.

### Look

Neon elements render onto a separate black layer that is blurred at quarter
resolution and added back, so they emit light rather than sitting flatly on the
video. Bones are chains of dots whose phase advances with time, making light
appear to flow from wrist to fingertips; joints scale with landmark depth and
breathe on a slow sine. Panels are frosted glass — the camera feed behind them
is blurred, tinted and clipped to a rounded rectangle — so the UI sits *in* the
scene.

---

## Performance

Measured at 1280×720 on CPU:

| Stage | Cost |
|---|---|
| Hand tracking (2 hands) | ~18 ms |
| Render, two hands on screen | ~28 ms |
| Render, no hands on screen | ~15 ms |
| **Effective** | **~30 FPS**, camera-limited |

Inference runs on a 640×360 copy. Lowering that further does *not* help —
MediaPipe resizes to a fixed input internally, so the cost is flat with respect
to source resolution.

## Tuning

Everything lives in `config.py`. The ones worth touching first:

| Setting | Effect |
|---|---|
| `DRAW_MIN_CUTOFF` | Lower = cleaner lines, more lag while drawing |
| `MIN_SAMPLE_DIST` | Deadband before a stroke point is added |
| `FILTER_MIN_CUTOFF` | Same trade, for the overlay rather than the brush |
| `FOCUS_DIM` | How far the non-index fingers drop back |
| `PRESSURE_WIDTH_SLOW` / `_FAST` | How dramatic the taper is |
| `DWELL_SECONDS` | Hover time to trigger a button |
| `SHAPE_HUG_TOL` | How forgiving shape snapping is |
| `BLOOM_STRENGTH` | Neon glow intensity |
| `CAM_INDEX` | Webcam to use (or `--camera N`) |

## Requirements

Python 3.9–3.13, a webcam, `mediapipe` / `opencv-python` / `numpy`.
The hand model is fetched by `tools/download_models.py` (~7 MB).
