"""Central tunables and theme for the AR Virtual Painter.

Everything that is worth tweaking lives here so the rest of the code stays
free of magic numbers. All colours are BGR because OpenCV.
"""

import math

# ---------------------------------------------------------------- capture ---
CAM_INDEX = 0
WIDTH, HEIGHT = 1280, 720
CAMERA_FPS = 30

# "auto" opens the camera through every backend the platform offers, measures
# what each actually delivers and keeps the fastest. This is worth the ~0.5s at
# startup: on Windows the same camera can run at 30 FPS through Media
# Foundation and 8 FPS through DirectShow, and which one wins varies by device.
# Force one with "msmf", "dshow" or "any" if you already know.
CAMERA_BACKEND = "auto"
CAMERA_GOOD_FPS = 24.0   # a backend this fast is accepted without trying others

# Inference runs on a downscaled frame; landmarks are normalised so they map
# straight back onto the full-resolution frame.
INFER_WIDTH, INFER_HEIGHT = 640, 360

# ---------------------------------------------------------------- models ----
HAND_MODEL = "hand_landmarker.task"

MAX_HANDS = 2
# Lower detection confidence re-acquires the hand faster after motion blur,
# which is exactly when a stroke is most likely to break.
HAND_DET_CONF = 0.5
HAND_PRESENCE_CONF = 0.5
HAND_TRACK_CONF = 0.5

# ------------------------------------------------------------- smoothing ----
# One Euro filter. Lower min_cutoff = steadier when the hand is still,
# higher beta = less lag when the hand moves fast.
FILTER_MIN_CUTOFF = 1.4
FILTER_BETA = 0.045
FILTER_D_CUTOFF = 1.0

# A gesture must be seen this many frames in a row before it takes effect.
# Entering is deliberately cheap and leaving a stroke is deliberately dear:
# a dropped frame mid-line should not chop the line in half.
GESTURE_STABLE_FRAMES = 1
GESTURE_DRAW_EXIT_FRAMES = 4

# How strongly a finger must be extended. The gap between these two is a dead
# zone: a half-curled middle finger sits in it and cannot flicker the gesture
# between "draw" and "select" from frame to frame.
FINGER_UP_MARGIN = 0.04
FINGER_STRONG_MARGIN = 0.14

# The painting fingertip gets its own, calmer filter than the one driving the
# overlay. A drawn line is permanent, so it is worth trading a little extra
# latency for a steadier hand; the skeleton wants the opposite trade.
DRAW_MIN_CUTOFF = 1.7
DRAW_BETA = 0.050
DRAW_D_CUTOFF = 1.0

# ---------------------------------------------------------------- stroke ----
SMOOTH_STROKES = True     # fit curves through the samples instead of corners
MIN_SAMPLE_DIST = 1.6     # px the fingertip must move before a point is added
CURVE_STEP = 4.0          # px between samples along a fitted curve
CURVE_MAX_STEPS = 14      # cap, so a fast flick cannot flood the renderer
STROKE_SETTLE_FRAMES = 1  # frames ignored at stroke start while the pose settles
STROKE_GRACE_FRAMES = 4   # frames a stroke survives while tracking is lost
MAX_STROKE_JUMP = 170.0   # px; a bigger jump starts a new stroke, not a streak

# ---------------------------------------------------------------- brush -----
BRUSH_MIN, BRUSH_MAX = 4, 72
BRUSH_DEFAULT = 14
ERASER_SIZE = 60

# Pinch distance (normalised by palm size) mapped onto brush size.
PINCH_NEAR, PINCH_FAR = 0.28, 1.45
PINCH_CLICK = 0.42       # thumb/index distance below this counts as "pinching"
PINCH_MIN_REACH = 0.95   # index tip must be this far from the palm (palm widths)

# ------------------------------------------------------------- pressure -----
# Stroke width responds to how fast you move and how close your hand is, the
# way a real brush responds to speed and pressure.
PRESSURE = True
PRESSURE_SPEED_SLOW = 130.0     # px/s at or below which strokes are fattest
PRESSURE_SPEED_FAST = 1500.0    # px/s at or above which strokes are thinnest
PRESSURE_WIDTH_SLOW = 1.35      # width multiplier when moving slowly
PRESSURE_WIDTH_FAST = 0.50      # width multiplier when moving fast
PRESSURE_DEPTH_REF = 190.0      # palm size (px) treated as "normal" distance
PRESSURE_DEPTH_MIN = 0.70       # clamp for a hand far from the camera
PRESSURE_DEPTH_MAX = 1.50       # clamp for a hand close to the camera
PRESSURE_SMOOTHING = 0.35       # EMA on the width, so it never steps

# -------------------------------------------------------------- symmetry ----
# Kaleidoscope orders offered by the symmetry button, in cycle order.
SYMMETRY_MODES = (1, 2, 4, 6, 8)

# --------------------------------------------------------------- shapes -----
# Rough strokes snap to clean geometry when this is on.
BEAUTIFY = False
SHAPE_MIN_POINTS = 10
SHAPE_MIN_SIZE = 45            # px, bbox diagonal below which we don't bother
SHAPE_CLOSE_RATIO = 0.28       # endpoint gap / bbox diagonal to count as closed
SHAPE_LINE_TOL = 0.055         # max perpendicular deviation / stroke length
SHAPE_CIRCLE_TOL = 0.125       # radius spread / mean radius
SHAPE_POLY_TOL = 0.045         # approxPolyDP epsilon / perimeter
SHAPE_ANGLE_TOL = 22.0         # degrees a corner may deviate from square
SHAPE_HUG_TOL = 0.035          # mean stroke-to-outline distance / bbox diagonal

# ------------------------------------------------------------- transform ----
TRANSFORM_MIN_SPAN = 60.0      # px between grab points before scaling engages

# ------------------------------------------------------------------ UI ------
DWELL_SECONDS = 0.45  # hover-and-hold time to trigger a button
HOLD_SECONDS = 1.10   # hold time for destructive actions (clear canvas)
TAP_PINCH = 0.52      # thumb-to-index contact this close, on a button, clicks it
UNDO_LEVELS = 15

DOCK_W = 96
DOCK_TOP = 96
DOCK_PITCH = 78
DOCK_MARGIN = 18

ACTION_H = 66
ACTION_W = 76
ACTION_GAP = 12
ACTION_BOTTOM_MARGIN = 26

# ---------------------------------------------------------------- theme -----
GLASS_TINT = (28, 18, 24)   # dark violet wash behind frosted panels
GLASS_ALPHA = 0.62
GLASS_BLUR = 21

TEXT = (245, 245, 245)
TEXT_DIM = (168, 162, 172)
STROKE_DIM = (86, 78, 92)

ACCENT = (255, 170, 60)     # electric blue
ACCENT_ALT = (200, 80, 255) # hot magenta
DANGER = (80, 80, 255)
OK = (120, 240, 120)

# Painting palette, in dock order.
PALETTE = [
    ("pink", (147, 20, 255)),
    ("cyan", (255, 220, 40)),
    ("lime", (90, 255, 140)),
    ("amber", (40, 190, 255)),
    ("violet", (255, 90, 150)),
    ("white", (250, 250, 250)),
]

# Per-hand skeleton colours: index 0 = first tracked hand, 1 = second.
HAND_COLORS = [
    (255, 220, 40),   # cyan
    (200, 80, 255),   # magenta
]

# ------------------------------------------------------------- skeleton -----
BONE_DOT_SPACING = 13     # px between the flowing dots along a bone
BONE_DOT_RADIUS = 2
BONE_FLOW_SPEED = 34.0    # px/second the dots travel along the bone
JOINT_RADIUS = 4
TIP_RADIUS = 7
TRAIL_LENGTH = 14

# Index-focus overlay: the drawing finger stays lit, the rest of the hand
# drops back so it frames the fingertip instead of competing with it.
INDEX_FOCUS = True
FOCUS_DIM = 0.28          # brightness of everything that is not the index
FOCUS_RETICLE_R = 21      # radius of the targeting ring on the fingertip
BLOOM_STRENGTH = 0.85
BLOOM_SCALE = 4           # bloom is computed at 1/N resolution

# --------------------------------------------------------------- output -----
EXPORT_DIR = "captures"

CENTRE = (WIDTH * 0.5, HEIGHT * 0.5)
TAU = 2.0 * math.pi
