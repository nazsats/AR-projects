"""The neon hand overlay.

Everything here is drawn onto a black *glow layer* which the app later blooms
and adds onto the frame, so the skeleton emits light instead of sitting flatly
on top of the video.

What makes it read as "alive" rather than "a wireframe":

* bones are chains of dots whose phase advances with time, so light appears to
  flow from the wrist out to the fingertips;
* joints breathe with a slow sine and scale with the landmark's depth, so the
  hand has real dimensionality as it moves toward the camera;
* fingertips carry a fading motion trail;
* a slowly rotating arc orbits the palm.

In **focus mode** the index finger keeps full brightness and gains a targeting
reticle, while the rest of the hand drops back to a faint outline. Only one
finger does the drawing, so only one finger should be competing for attention -
the rest of the hand is there to frame it.
"""

import time
from collections import deque

import cv2
import numpy as np

import config
from core.gestures import Gesture
from core.hands import (BONE_A, BONE_A_INDEX, BONE_A_OTHER, BONE_B,
                        BONE_B_INDEX, BONE_B_OTHER, INDEX_CHAIN, INDEX_TIP,
                        TIPS)
from ui import theme

_INDEX_JOINTS = frozenset(INDEX_CHAIN)


class SkeletonRenderer:
    def __init__(self, focus: bool = config.INDEX_FOCUS):
        self.focus = focus
        self._trails: dict[int, deque] = {}
        self._spin = 0.0
        self._last_t = time.perf_counter()

    def reset(self) -> None:
        self._trails.clear()

    def trail_bounds(self):
        """(x0, y0, x1, y1) covering every live trail, or None."""
        pts = [p for trail in self._trails.values() for p in trail]
        if not pts:
            return None
        a = np.asarray(pts, dtype=np.float32)
        return (float(a[:, 0].min()), float(a[:, 1].min()),
                float(a[:, 0].max()), float(a[:, 1].max()))

    def draw(self, layer: np.ndarray, hands, gestures: dict) -> None:
        now = time.perf_counter()
        dt = min(0.1, now - self._last_t)
        self._last_t = now
        self._spin = (self._spin + dt * 55.0) % 360.0

        live = {h.tid for h in hands}
        for tid in list(self._trails):
            if tid not in live:
                # Let an orphaned trail fade out instead of vanishing.
                if self._trails[tid]:
                    self._trails[tid].popleft()
                else:
                    del self._trails[tid]

        for hand in hands:
            self._draw_hand(layer, hand, gestures.get(hand.tid, Gesture.IDLE), now)

    # -- internals ---------------------------------------------------------

    def _draw_hand(self, layer, hand, gesture, now) -> None:
        base = config.HAND_COLORS[hand.tid % len(config.HAND_COLORS)]
        pts = hand.pts
        focus = self.focus
        back = config.FOCUS_DIM if focus else 1.0

        # Depth -> size multiplier. z is relative to the wrist and negative
        # toward the camera, so closer landmarks come out larger.
        rel = hand.depth - float(hand.depth.mean())
        depth_k = np.clip(1.0 - rel * 7.0, 0.55, 1.8)

        breathe = 0.85 + 0.15 * np.sin(now * 3.4)
        phase = now * config.BONE_FLOW_SPEED

        # --- bones: dots flowing outward from the wrist ---
        if focus:
            theme.dotted_segments(layer, pts[BONE_A_OTHER], pts[BONE_B_OTHER],
                                  theme.scale_color(base, 0.75 * back),
                                  spacing=config.BONE_DOT_SPACING,
                                  radius=1, phase=phase)
            # The drawing finger: tighter dots, faster flow, full brightness.
            theme.dotted_segments(layer, pts[BONE_A_INDEX], pts[BONE_B_INDEX],
                                  base, spacing=8,
                                  radius=config.BONE_DOT_RADIUS,
                                  phase=phase * 1.5)
        else:
            theme.dotted_segments(layer, pts[BONE_A], pts[BONE_B],
                                  theme.scale_color(base, 0.75),
                                  spacing=config.BONE_DOT_SPACING,
                                  radius=config.BONE_DOT_RADIUS, phase=phase)

        # --- palm: rotating arc + soft core ---
        centre = hand.palm_center
        r = max(10, int(hand.palm_size * 0.62))
        theme.ring(layer, centre, r, theme.scale_color(base, 0.45 * back), 1)
        for sweep in (0, 180):
            theme.ring(layer, centre, r, theme.scale_color(base, back), 2,
                       self._spin + sweep, self._spin + sweep + 62)
        cv2.circle(layer, _i(centre), max(2, int(3 * breathe)),
                   theme.scale_color(base, 0.6 * back), cv2.FILLED, cv2.LINE_AA)

        # --- joints ---
        for i, p in enumerate(pts):
            if i in TIPS:
                continue
            lit = (not focus) or i in _INDEX_JOINTS
            rad = max(1, int(config.JOINT_RADIUS * depth_k[i] * 0.75))
            cv2.circle(layer, _i(p), rad if lit else max(1, rad - 1),
                       base if lit else theme.scale_color(base, back),
                       cv2.FILLED, cv2.LINE_AA)

        # --- fingertips ---
        for slot, tip in enumerate(TIPS):
            if focus and tip == INDEX_TIP:
                continue  # drawn below, with the reticle
            extended = hand.fingers[slot]
            p = pts[tip]
            k = depth_k[tip] * (1.0 if extended else 0.65)
            rad = max(2, int(config.TIP_RADIUS * k * breathe))
            strength = back if focus else (1.0 if extended else 0.45)
            colour = theme.scale_color(base, strength)
            cv2.circle(layer, _i(p), rad, colour, cv2.FILLED, cv2.LINE_AA)
            if extended and not focus:
                theme.ring(layer, p, rad + 5, theme.scale_color(base, 0.7), 1)

        # --- index trail ---
        trail = self._trails.setdefault(hand.tid, deque(maxlen=config.TRAIL_LENGTH))
        trail.append(pts[INDEX_TIP].copy())
        self._draw_trail(layer, trail, base)

        if focus:
            self._draw_reticle(layer, pts[INDEX_TIP], base,
                               depth_k[INDEX_TIP] * breathe,
                               gesture == Gesture.DRAW)

        # --- active-tool emphasis ---
        if gesture == Gesture.DRAW and not focus:
            theme.ring(layer, pts[INDEX_TIP], 18, base, 2)
        elif gesture == Gesture.PINCH:
            a, b = pts[4], pts[INDEX_TIP]
            theme.dotted_line(layer, a, b, (255, 255, 255), spacing=7,
                              radius=2, phase=phase * 1.6)
            cv2.circle(layer, _i(hand.pinch_point), 5, (255, 255, 255),
                       cv2.FILLED, cv2.LINE_AA)

    def _draw_reticle(self, layer, point, base, scale: float,
                      active: bool) -> None:
        """Targeting ring on the drawing fingertip."""
        r = max(9, int(config.FOCUS_RETICLE_R * scale))
        colour = (255, 255, 255) if active else base

        cv2.circle(layer, _i(point), max(2, int(4 * scale)), colour,
                   cv2.FILLED, cv2.LINE_AA)
        theme.ring(layer, point, r, theme.scale_color(colour, 0.85), 2)

        # Four arcs with gaps, counter-rotating so the tip reads as "locked on".
        spin = -self._spin * (2.2 if active else 1.0)
        for k in range(4):
            start = spin + k * 90.0
            theme.ring(layer, point, r + 7, theme.scale_color(base, 0.75), 2,
                       start, start + 46)
        if active:
            theme.ring(layer, point, r + 14, theme.scale_color(base, 0.4), 1)

    @staticmethod
    def _draw_trail(layer, trail, base) -> None:
        n = len(trail)
        if n < 2:
            return
        for i in range(1, n):
            t = i / n                      # newest points are brightest
            colour = theme.scale_color(base, 0.15 + 0.55 * t)
            cv2.line(layer, _i(trail[i - 1]), _i(trail[i]), colour,
                     max(1, int(1 + 3 * t)), cv2.LINE_AA)


def _i(p) -> tuple:
    return int(p[0]), int(p[1])
