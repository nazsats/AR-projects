"""Hover-and-hold toolbars.

There is no click in mid-air, so selection is *dwell based*: rest the cursor on
a button and it fills from the bottom; when it is full, it fires. That single
change removes almost every accidental tool switch, because passing a hand over
the toolbar on the way somewhere else no longer does anything.

A button will not re-fire until the cursor leaves it, so holding still on
"undo" undoes once, not thirty times.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

import config
from ui import theme


@dataclass
class Button:
    id: str
    kind: str                 # "color" | "eraser" | "action" | "toggle"
    rect: tuple               # (x, y, w, h)
    payload: object = None
    label: str = ""
    icon: str = ""
    hold: bool = False        # long-press (destructive actions)

    def contains(self, pt, pad: int = 6) -> bool:
        x, y, w, h = self.rect
        return (x - pad <= pt[0] <= x + w + pad
                and y - pad <= pt[1] <= y + h + pad)

    @property
    def centre(self) -> tuple:
        x, y, w, h = self.rect
        return x + w // 2, y + h // 2


@dataclass
class Dock:
    buttons: list
    radius: int = 20
    pad: int = 12
    _progress: dict = field(default_factory=dict)
    _armed: dict = field(default_factory=dict)

    # -- geometry ----------------------------------------------------------

    @property
    def panel_rect(self) -> tuple:
        xs0 = min(b.rect[0] for b in self.buttons)
        ys0 = min(b.rect[1] for b in self.buttons)
        xs1 = max(b.rect[0] + b.rect[2] for b in self.buttons)
        ys1 = max(b.rect[1] + b.rect[3] for b in self.buttons)
        p = self.pad
        return xs0 - p, ys0 - p, (xs1 - xs0) + 2 * p, (ys1 - ys0) + 2 * p

    def hit(self, pt):
        for b in self.buttons:
            if b.contains(pt):
                return b
        return None

    # -- interaction -------------------------------------------------------

    def update(self, cursors, dt: float) -> list:
        """Advance dwell timers. Returns the ids of buttons that fired."""
        hovered = set()
        for pt in cursors:
            b = self.hit(pt)
            if b is not None:
                hovered.add(b.id)

        fired = []
        for b in self.buttons:
            need = config.HOLD_SECONDS if b.hold else config.DWELL_SECONDS
            if b.id in hovered:
                if self._armed.get(b.id, True):
                    self._progress[b.id] = self._progress.get(b.id, 0.0) + dt
                    if self._progress[b.id] >= need:
                        fired.append(b.id)
                        self._progress[b.id] = 0.0
                        self._armed[b.id] = False   # must leave before re-firing
            else:
                self._armed[b.id] = True
                # Decay rather than snap, so a momentary tracking blip does not
                # throw away the progress the user already built up.
                self._progress[b.id] = max(0.0, self._progress.get(b.id, 0.0) - dt * 2.2)

        return fired

    def tap(self, point):
        """Fire whatever button is under `point` right now, or return None.

        This is the air-tap shortcut. Hold-to-confirm buttons deliberately
        refuse it - the whole point of the hold is that it cannot happen by
        accident.
        """
        b = self.hit(point)
        if b is None or b.hold:
            return None
        self._progress[b.id] = 0.0
        self._armed[b.id] = False   # stop the dwell timer firing it again
        return b.id

    def progress(self, button_id: str) -> float:
        b = next((x for x in self.buttons if x.id == button_id), None)
        if b is None:
            return 0.0
        need = config.HOLD_SECONDS if b.hold else config.DWELL_SECONDS
        return float(np.clip(self._progress.get(button_id, 0.0) / need, 0.0, 1.0))

    def hovered_progress(self, cursors) -> tuple:
        """(button, 0..1) for whichever button a cursor is currently on."""
        for pt in cursors:
            b = self.hit(pt)
            if b is not None:
                return b, self.progress(b.id)
        return None, 0.0

    # -- rendering ---------------------------------------------------------

    def draw(self, frame: np.ndarray, state: dict) -> None:
        theme.glass(frame, self.panel_rect, radius=self.radius + 6)

        for b in self.buttons:
            active = self._is_active(b, state)
            enabled = state.get("enabled", {}).get(b.id, True)
            prog = self.progress(b.id)

            accent = config.ACCENT
            if b.kind == "color":
                accent = b.payload
            elif b.id == "clear":
                accent = config.DANGER

            if active:
                theme.rounded_rect(frame, b.rect, self.radius,
                                   theme.scale_color(accent, 0.30), -1)

            if prog > 0:
                _fill_from_bottom(frame, b.rect, self.radius, prog,
                                  theme.scale_color(accent, 0.85))

            border = accent if active else config.STROKE_DIM
            theme.rounded_rect(frame, b.rect, self.radius, border,
                               2 if active else 1)

            colour = config.TEXT if enabled else config.STROKE_DIM
            _draw_content(frame, b, colour if not active else accent, active, state)

    @staticmethod
    def _is_active(b: Button, state: dict) -> bool:
        if b.kind == "color":
            return state.get("color") == b.payload and not state.get("erasing")
        if b.kind == "eraser":
            return bool(state.get("erasing"))
        if b.kind == "toggle":
            return bool(state.get("toggles", {}).get(b.id))
        return False


def _fill_from_bottom(frame: np.ndarray, rect, radius: int, t: float,
                      colour) -> None:
    x, y, w, h = (int(v) for v in rect)
    fh = int(h * float(np.clip(t, 0.0, 1.0)))
    if fh <= 0:
        return
    H, W = frame.shape[:2]
    y0 = max(0, y + h - fh)
    x0, x1, y1 = max(0, x), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return

    sub = frame[y0:y1, x0:x1]
    mask = theme.rounded_mask(w, h, radius)[(y0 - y):(y1 - y), (x0 - x):(x1 - x)]
    m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    solid = np.empty_like(sub)
    solid[:] = colour
    tinted = cv2.addWeighted(sub, 0.45, solid, 0.55, 0)
    sub[:] = cv2.add(cv2.multiply(sub, cv2.bitwise_not(m3), scale=1 / 255.0),
                     cv2.multiply(tinted, m3, scale=1 / 255.0))


# --------------------------------------------------------------- content ---

def _draw_content(frame, b: Button, colour, active: bool, state: dict) -> None:
    cx, cy = b.centre

    if b.kind == "color":
        r = 17 if active else 14
        cv2.circle(frame, (cx, cy), r + 3, (18, 18, 20), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), r, b.payload, cv2.FILLED, cv2.LINE_AA)
        if active:
            theme.ring(frame, (cx, cy), r + 7, (255, 255, 255), 2)
        return

    icon = _ICONS.get(b.icon)
    if icon is not None:
        icon(frame, cx, cy - (6 if b.label else 0), 15, colour)
    if b.label:
        tw, _ = theme.text_size(b.label, 0.38, 1, theme.FONT_ALT)
        theme.text(frame, b.label, (cx - tw // 2, cy + 22), 0.38, colour, 1,
                   theme.FONT_ALT)


def _icon_eraser(img, cx, cy, s, c):
    pts = np.array([[cx - s, cy + s // 2], [cx, cy - s],
                    [cx + s, cy - s // 2], [cx, cy + s]], np.int32)
    cv2.polylines(img, [pts], True, c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - s // 2, cy + s // 4), (cx + s // 2, cy - s // 2),
             c, 1, cv2.LINE_AA)


def _icon_undo(img, cx, cy, s, c):
    cv2.ellipse(img, (cx, cy + 2), (s, s - 3), 0, 160, 380, c, 2, cv2.LINE_AA)
    tip = (cx - s, cy + 2)
    cv2.line(img, tip, (tip[0] + 7, tip[1] - 6), c, 2, cv2.LINE_AA)
    cv2.line(img, tip, (tip[0] + 7, tip[1] + 5), c, 2, cv2.LINE_AA)


def _icon_trash(img, cx, cy, s, c):
    cv2.rectangle(img, (cx - s + 3, cy - s + 7), (cx + s - 3, cy + s), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - s, cy - s + 5), (cx + s, cy - s + 5), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - 4, cy - s + 1), (cx + 4, cy - s + 1), c, 2, cv2.LINE_AA)
    for dx in (-5, 0, 5):
        cv2.line(img, (cx + dx, cy - s + 12), (cx + dx, cy + s - 4), c, 1, cv2.LINE_AA)


def _icon_save(img, cx, cy, s, c):
    cv2.line(img, (cx, cy - s), (cx, cy + 3), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy + 3), (cx - 6, cy - 4), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy + 3), (cx + 6, cy - 4), c, 2, cv2.LINE_AA)
    cv2.line(img, (cx - s, cy + s - 2), (cx + s, cy + s - 2), c, 2, cv2.LINE_AA)


def _icon_skeleton(img, cx, cy, s, c):
    nodes = [(cx, cy + s - 2), (cx - s + 3, cy), (cx, cy - 3), (cx + s - 3, cy),
             (cx - s + 5, cy - s + 2), (cx, cy - s), (cx + s - 5, cy - s + 2)]
    for a, b_ in ((0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)):
        cv2.line(img, nodes[a], nodes[b_], c, 1, cv2.LINE_AA)
    for n in nodes:
        cv2.circle(img, n, 2, c, cv2.FILLED, cv2.LINE_AA)


def _icon_shape(img, cx, cy, s, c):
    """A wobbly stroke resolving into a clean circle."""
    wobble = np.array([[cx - s, cy + 4], [cx - s + 5, cy - 3], [cx - 2, cy + 2],
                       [cx + 3, cy - 5]], np.int32)
    cv2.polylines(img, [wobble], False, theme.scale_color(c, 0.55), 1, cv2.LINE_AA)
    theme.ring(img, (cx + 3, cy + 1), s - 5, c, 2)


def _icon_symmetry(img, cx, cy, s, c):
    """Mirrored wings either side of a dashed axis."""
    for k in range(-s, s + 1, 5):
        cv2.line(img, (cx, cy + k), (cx, cy + k + 2),
                 theme.scale_color(c, 0.6), 1, cv2.LINE_AA)
    for sign in (-1, 1):
        wing = np.array([[cx + sign * 3, cy + s - 2], [cx + sign * s, cy],
                         [cx + sign * 4, cy - s + 2]], np.int32)
        cv2.polylines(img, [wing], True, c, 2, cv2.LINE_AA)


_ICONS = {
    "eraser": _icon_eraser,
    "undo": _icon_undo,
    "trash": _icon_trash,
    "save": _icon_save,
    "skeleton": _icon_skeleton,
    "shape": _icon_shape,
    "symmetry": _icon_symmetry,
}
