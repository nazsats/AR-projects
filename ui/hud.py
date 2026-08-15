"""Status bar, cursors, toasts and the help overlay."""

import math
import time

import cv2
import numpy as np

import config
from core.gestures import LABELS as GESTURE_LABELS
from ui import theme

HELP_ROWS = [
    ("Index finger up", "Paint - press harder by moving slower"),
    ("Index + middle up", "Move cursor / hover a tool"),
    ("...then touch thumb", "Tap to click instantly"),
    ("Pinch thumb + index", "Set brush size"),
    ("Pinch with BOTH hands", "Move, scale and rotate the artwork"),
    ("Both hands drawing", "Paint with two hands at once"),
    ("Closed fist (hold)", "Clear the canvas"),
    ("", ""),
    ("B", "Shape snapping    M  Symmetry"),
    ("I", "Index focus    G  Curve smoothing"),
    ("P", "Pressure    K  Hand overlay"),
    ("S", "Save    Z  Undo    C  Clear    E  Eraser"),
    ("[  ]", "Brush size    Tab  Fullscreen"),
    ("D", "Pipeline diagnostics"),
    ("H", "Toggle this help    Q / Esc  Quit"),
]


class Toast:
    """Short-lived status message in the lower middle of the screen."""

    def __init__(self):
        self._text = ""
        self._until = 0.0
        self._colour = config.TEXT

    def show(self, text: str, seconds: float = 1.8, colour=None) -> None:
        self._text = text
        self._until = time.perf_counter() + seconds
        self._colour = colour or config.TEXT

    def draw(self, frame: np.ndarray, y: int) -> None:
        remaining = self._until - time.perf_counter()
        if remaining <= 0 or not self._text:
            return

        tw, th = theme.text_size(self._text, 0.6, 1)
        w, h = tw + 44, th + 26
        x = frame.shape[1] // 2 - w // 2
        theme.glass(frame, (x, y, w, h), radius=h // 2,
                    border=self._colour, border_alpha=0.5)
        theme.text(frame, self._text, (x + w // 2, y + h // 2 + 6), 0.6,
                   self._colour, 1, center=True)


def draw_status(frame: np.ndarray, *, fps: float, hands, gestures: dict,
                brush: int, erasing: bool, colour, symmetry: int,
                beautify: bool, pressure: bool, focus: bool = False) -> None:
    W = frame.shape[1]
    rect = (config.DOCK_MARGIN, 16, W - 2 * config.DOCK_MARGIN, 62)
    theme.glass(frame, rect, radius=20)
    x, y, w, h = rect
    cy = y + h // 2

    theme.text(frame, "AR PAINT", (x + 22, cy - 3), 0.72, config.TEXT, 1)
    theme.text(frame, "two-handed hand tracking", (x + 22, cy + 17), 0.4,
               config.TEXT_DIM, 1, theme.FONT_ALT)

    # Current brush: a real-size dot, so the size is legible at a glance.
    bx = x + 232
    swatch = (255, 255, 255) if erasing else colour
    r = max(3, min(brush, 40) // 2)
    cv2.circle(frame, (bx, cy), r + 2, (16, 16, 18), cv2.FILLED, cv2.LINE_AA)
    cv2.circle(frame, (bx, cy), r, swatch, 2 if erasing else cv2.FILLED, cv2.LINE_AA)
    theme.text(frame, f"{'ERASER' if erasing else 'BRUSH'}  {brush}px",
               (bx + 32, cy + 5), 0.46, config.TEXT_DIM, 1, theme.FONT_ALT)

    # Active modes.
    badge_x = x + 400
    for label, on, tint in (("SYM x%d" % symmetry, symmetry > 1, config.ACCENT_ALT),
                            ("SHAPE", beautify, config.OK),
                            ("PRESSURE", pressure, config.ACCENT),
                            ("FOCUS", focus, config.ACCENT)):
        if not on:
            continue
        tw, _ = theme.text_size(label, 0.4, 1, theme.FONT_ALT)
        theme.rounded_rect(frame, (badge_x, cy - 13, tw + 20, 26), 13,
                           theme.scale_color(tint, 0.32), -1)
        theme.text(frame, label, (badge_x + 10, cy + 5), 0.4, tint, 1,
                   theme.FONT_ALT)
        badge_x += tw + 30

    # Per-hand chips.
    chip_x = max(badge_x + 12, x + 620)
    if not hands:
        theme.text(frame, "show a hand to start", (chip_x, cy + 5), 0.46,
                   config.TEXT_DIM, 1, theme.FONT_ALT)
    for hand in hands:
        hc = config.HAND_COLORS[hand.tid % len(config.HAND_COLORS)]
        label = GESTURE_LABELS.get(gestures.get(hand.tid), "Idle")
        s = f"{hand.label}: {label}"
        tw, _ = theme.text_size(s, 0.44, 1, theme.FONT_ALT)
        theme.rounded_rect(frame, (chip_x, cy - 15, tw + 30, 30), 15,
                           theme.scale_color(hc, 0.35), -1)
        theme.rounded_rect(frame, (chip_x, cy - 15, tw + 30, 30), 15, hc, 1)
        cv2.circle(frame, (chip_x + 14, cy), 5, hc, cv2.FILLED, cv2.LINE_AA)
        theme.text(frame, s, (chip_x + 24, cy + 5), 0.44, config.TEXT, 1,
                   theme.FONT_ALT)
        chip_x += tw + 42

    right = x + w - 20
    fps_text = f"{fps:4.0f} FPS"
    tw, _ = theme.text_size(fps_text, 0.5, 1)
    fps_colour = config.OK if fps >= 22 else (60, 200, 255) if fps >= 14 else config.DANGER
    theme.text(frame, fps_text, (right - tw, cy + 5), 0.5, fps_colour, 1)


def draw_symmetry_guides(frame: np.ndarray, order: int) -> None:
    """Faint spokes showing where the kaleidoscope will mirror your stroke."""
    if order <= 1:
        return
    cx, cy = int(config.CENTRE[0]), int(config.CENTRE[1])
    radius = int(math.hypot(cx, cy))
    for k in range(order):
        angle = math.pi * k / order
        dx, dy = math.cos(angle) * radius, math.sin(angle) * radius
        cv2.line(frame, (cx - int(dx), cy - int(dy)), (cx + int(dx), cy + int(dy)),
                 config.STROKE_DIM, 1, cv2.LINE_AA)
    theme.ring(frame, (cx, cy), 7, config.STROKE_DIM, 1)


def draw_cursor(frame: np.ndarray, point, colour, progress: float = 0.0,
                radius: int = 16, armed: bool = False) -> None:
    """Crosshair cursor with the dwell ring around it."""
    p = (int(point[0]), int(point[1]))
    if armed:
        colour = (255, 255, 255)
    theme.ring(frame, p, radius, colour, 2)
    cv2.circle(frame, p, 2, colour, cv2.FILLED, cv2.LINE_AA)
    for dx, dy in ((radius + 6, 0), (-radius - 6, 0), (0, radius + 6), (0, -radius - 6)):
        cv2.line(frame, (p[0] + dx // 2, p[1] + dy // 2),
                 (p[0] + dx, p[1] + dy), colour, 1, cv2.LINE_AA)
    if armed:
        theme.ring(frame, p, radius + 10, (255, 255, 255), 2)
    elif progress > 0:
        theme.progress_ring(frame, p, radius + 12, progress, colour, 4)


def draw_brush_preview(frame: np.ndarray, point, size: float, colour,
                       erasing: bool) -> None:
    p = (int(point[0]), int(point[1]))
    r = max(2, int(size) // 2)
    if erasing:
        theme.ring(frame, p, r, (255, 255, 255), 2)
        cv2.circle(frame, p, 2, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
    else:
        cv2.circle(frame, p, r, colour, cv2.FILLED, cv2.LINE_AA)
        theme.ring(frame, p, r + 4, theme.scale_color(colour, 0.7), 1)


def draw_size_gauge(frame: np.ndarray, point, size: int, colour) -> None:
    """Live readout while pinching to resize."""
    p = (int(point[0]), int(point[1]))
    theme.ring(frame, p, max(4, size // 2), colour, 2)
    theme.ring(frame, p, max(4, size // 2) + 8, theme.scale_color(colour, 0.4), 1)
    label = f"{size}px"
    tw, _ = theme.text_size(label, 0.5, 1)
    theme.text(frame, label, (p[0] - tw // 2, p[1] - max(4, size // 2) - 16),
               0.5, config.TEXT, 1)


def draw_transform(frame: np.ndarray, a, b, scale: float, degrees: float) -> None:
    """The rubber band between two grabbing hands, with a live readout."""
    pa = (int(a[0]), int(a[1]))
    pb = (int(b[0]), int(b[1]))
    theme.dotted_line(frame, a, b, config.ACCENT, spacing=11, radius=2,
                      phase=time.perf_counter() * 60.0)
    for p in (pa, pb):
        theme.ring(frame, p, 15, config.ACCENT, 2)
        cv2.circle(frame, p, 3, config.ACCENT, cv2.FILLED, cv2.LINE_AA)

    mid = ((pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2)
    label = f"{scale * 100:.0f}%  {degrees:+.0f}deg"
    tw, th = theme.text_size(label, 0.5, 1)
    theme.glass(frame, (mid[0] - tw // 2 - 16, mid[1] - th - 20, tw + 32, th + 22),
                radius=(th + 22) // 2, border=config.ACCENT, border_alpha=0.5)
    theme.text(frame, label, (mid[0], mid[1] - 6), 0.5, config.TEXT, 1, center=True)


def draw_diagnostics(frame: np.ndarray, stats: dict) -> None:
    """Where the frame time is actually going. Toggle with D.

    Worth having permanently: a stuttering overlay can be the renderer, the
    tracker, or the camera handing over frames at a quarter of its rated
    speed, and those look identical from the outside.
    """
    rows = [
        ("camera", f"{stats.get('camera_fps', 0):.1f} fps",
         stats.get("camera_fps", 0) >= 24),
        ("backend", str(stats.get("backend", "?")), True),
        ("tracking", f"{stats.get('track_fps', 0):.1f} fps  "
                     f"{stats.get('track_ms', 0):.0f} ms",
         stats.get("track_fps", 0) >= 20),
        ("render", f"{stats.get('render_ms', 0):.1f} ms",
         stats.get("render_ms", 99) <= 33),
        ("displayed", f"{stats.get('fps', 0):.1f} fps",
         stats.get("fps", 0) >= 24),
    ]

    w, h = 300, 40 + len(rows) * 26
    x = frame.shape[1] - w - config.DOCK_MARGIN
    y = config.DOCK_TOP
    theme.glass(frame, (x, y, w, h), radius=16)
    theme.text(frame, "PIPELINE", (x + 18, y + 26), 0.46, config.TEXT, 1)

    row_y = y + 52
    for label, value, ok in rows:
        theme.text(frame, label, (x + 18, row_y), 0.42, config.TEXT_DIM, 1,
                   theme.FONT_ALT)
        theme.text(frame, value, (x + 120, row_y), 0.42,
                   config.OK if ok else config.DANGER, 1, theme.FONT_ALT)
        row_y += 26


def draw_help(frame: np.ndarray) -> None:
    w, h = 600, 96 + len(HELP_ROWS) * 30
    x = frame.shape[1] // 2 - w // 2
    y = frame.shape[0] // 2 - h // 2
    theme.glass(frame, (x, y, w, h), radius=24, alpha=0.78, border=config.ACCENT,
                border_alpha=0.45)

    theme.text(frame, "GESTURES & KEYS", (x + 28, y + 40), 0.62, config.TEXT, 1)
    row_y = y + 76
    for left, right in HELP_ROWS:
        if left:
            theme.text(frame, left, (x + 28, row_y), 0.46, config.ACCENT, 1,
                       theme.FONT_ALT)
            theme.text(frame, right, (x + 250, row_y), 0.46, config.TEXT_DIM, 1,
                       theme.FONT_ALT)
        row_y += 30
