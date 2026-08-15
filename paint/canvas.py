"""An RGB + alpha paint layer.

The classic OpenCV painter trick is to keep a black canvas, threshold it into a
mask and bitwise it onto the frame. That approach has three problems: it
destroys anti-aliasing, it cannot draw dark colours (they fall under the
threshold and read as background), and erasing is really "painting black".

Keeping an explicit 8-bit coverage channel next to the colour channel fixes all
three at once, and gives transparent PNG export for free.

Each hand gets its own in-progress stroke keyed by track id, so both hands can
paint simultaneously without their strokes joining up.
"""

import os
import time

import cv2
import numpy as np

import config
from paint import shapes


class Canvas:
    def __init__(self, width: int = config.WIDTH, height: int = config.HEIGHT,
                 undo_levels: int = config.UNDO_LEVELS):
        self.width = width
        self.height = height
        self.undo_levels = undo_levels

        self.rgb = np.zeros((height, width, 3), np.uint8)
        self.alpha = np.zeros((height, width), np.uint8)

        self.beautify = config.BEAUTIFY
        self.smooth = config.SMOOTH_STROKES
        self._symmetry = 1
        self._sym = _symmetry_matrices(1, width, height)

        # Per-hand in-progress stroke state.
        self._last: dict[int, np.ndarray] = {}
        self._last_w: dict[int, float] = {}
        self._mid: dict[int, np.ndarray] = {}
        self._points: dict[int, list] = {}
        self._bases: dict[int, tuple] = {}
        self._styles: dict[int, tuple] = {}
        self._serials: dict[int, int] = {}
        self._serial = 0

        self._undo: list[tuple] = []
        self._has_content = False
        self._transform_base: tuple | None = None
        # Bounding box of everything painted so far, so compositing only ever
        # touches the part of the frame that actually has paint on it.
        self._bbox: list | None = None

    # -- state -------------------------------------------------------------

    @property
    def empty(self) -> bool:
        return not self._has_content

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def symmetry(self) -> int:
        return self._symmetry

    @symmetry.setter
    def symmetry(self, order: int) -> None:
        order = max(1, int(order))
        self._symmetry = order
        self._sym = _symmetry_matrices(order, self.width, self.height)

    @property
    def drawing(self) -> bool:
        return bool(self._last)

    def last_point(self, tid: int):
        """Where this hand's stroke currently ends, or None if it isn't drawing."""
        return self._last.get(tid)

    # -- history -----------------------------------------------------------

    def _snapshot(self) -> tuple:
        entry = (self.rgb.copy(), self.alpha.copy(),
                 list(self._bbox) if self._bbox else None)
        self._undo.append(entry)
        if len(self._undo) > self.undo_levels:
            self._undo.pop(0)
        return entry

    def undo(self) -> bool:
        if not self._undo:
            return False
        rgb, alpha, box = self._undo.pop()
        self.rgb[:] = rgb
        self.alpha[:] = alpha
        self._bbox = list(box) if box else None
        self._has_content = box is not None and bool(alpha.any())
        self._reset_strokes()
        return True

    def clear(self) -> None:
        if self._has_content:
            self._snapshot()
        self.rgb[:] = 0
        self.alpha[:] = 0
        self._reset_strokes()
        self._has_content = False
        self._bbox = None

    def _reset_strokes(self) -> None:
        self._last.clear()
        self._last_w.clear()
        self._mid.clear()
        self._points.clear()
        self._bases.clear()
        self._styles.clear()
        self._serials.clear()

    # -- drawing -----------------------------------------------------------

    def stroke(self, tid: int, point, color, thickness: float,
               opacity: int = 255) -> None:
        """Extend (or start) this hand's stroke to `point`.

        Samples arrive once per frame, so joining them with straight lines
        leaves a visible corner every 33 ms. Instead each new sample extends a
        quadratic curve: the curve runs between the midpoints of consecutive
        samples, using the sample itself as the control point. That is smooth
        across joins and costs only half a sample of latency.

        `thickness` may change from call to call - consecutive widths are
        blended along the curve, which is what gives strokes their taper.
        """
        p = np.asarray(point, dtype=np.float32)
        w = max(1.0, float(thickness))
        prev = self._last.get(tid)

        if prev is None:
            self._begin(tid, color, w, opacity)
            for m in self._sym:
                self._dot(_apply(m, p), w, color, opacity)
            self._mid[tid] = p.copy()
            self._record(tid, p, w)
            return

        # Ignore sub-pixel wobble. Without this, holding still keeps stacking
        # samples on the same spot and the pressure ramp turns it into a blob.
        if float(np.linalg.norm(p - prev)) < config.MIN_SAMPLE_DIST:
            return

        pw = self._last_w.get(tid, w)
        if self.smooth:
            new_mid = (prev + p) * 0.5
            curve = _quad_bezier(self._mid.get(tid, prev), prev, new_mid)
            self._draw_curve(curve, pw, w, color, opacity)
            self._mid[tid] = new_mid
        else:
            for m in self._sym:
                self._segment(_apply(m, prev), _apply(m, p), pw, w, color, opacity)

        self._record(tid, p, w)

    def _record(self, tid: int, p: np.ndarray, w: float) -> None:
        self._last[tid] = p
        self._last_w[tid] = w
        pts = self._points.get(tid)
        if pts is not None:
            pts.append(p)
        self._grow_bbox(p, w)
        self._has_content = True

    def _draw_curve(self, curve: np.ndarray, w0: float, w1: float, color,
                    opacity: int) -> None:
        n = len(curve) - 1
        if n < 1:
            return
        widths = np.linspace(w0, w1, n + 1, dtype=np.float32)
        for m in self._sym:
            mapped = _apply_many(m, curve)
            for i in range(n):
                self._segment(mapped[i], mapped[i + 1], widths[i], widths[i + 1],
                              color, opacity)

    def erase(self, tid: int, point, thickness: float) -> None:
        p = np.asarray(point, dtype=np.float32)
        w = max(1.0, float(thickness))
        prev = self._last.get(tid)

        if prev is None:
            self._snapshot()
            for m in self._sym:
                q = _apply(m, p)
                cv2.circle(self.alpha, _i(q), int(w / 2), 0, cv2.FILLED, cv2.LINE_AA)
        else:
            for m in self._sym:
                a, b = _apply(m, prev), _apply(m, p)
                cv2.line(self.alpha, _i(a), _i(b), 0, int(w), cv2.LINE_AA)
                cv2.circle(self.alpha, _i(b), int(w / 2), 0, cv2.FILLED, cv2.LINE_AA)

        self._last[tid] = p
        self._last_w[tid] = w

    def lift(self, tid: int):
        """End this hand's stroke. Returns a `Shape` if the stroke was snapped."""
        points = self._points.pop(tid, None)
        base = self._bases.pop(tid, None)
        style = self._styles.pop(tid, None)
        serial = self._serials.pop(tid, None)
        self._last.pop(tid, None)
        self._last_w.pop(tid, None)
        self._mid.pop(tid, None)

        if not (self.beautify and points and base and style):
            return None
        # Rewinding to the pre-stroke snapshot is only safe while nothing else
        # has drawn since - otherwise beautifying one hand's circle would erase
        # what the other hand painted underneath it.
        if self._last or serial != self._serial:
            return None

        shape = shapes.recognise(np.asarray(points, dtype=np.float32))
        if shape is None:
            return None

        rgb0, alpha0, box0 = base
        self.rgb[:] = rgb0
        self.alpha[:] = alpha0
        self._bbox = list(box0) if box0 else None
        self.polyline(shape.points, style[0], style[1], shape.closed, style[2])
        return shape

    def lift_all(self) -> None:
        for tid in list(self._last):
            self.lift(tid)
        self._reset_strokes()

    def polyline(self, points, color, thickness: float, closed: bool = False,
                 opacity: int = 255) -> None:
        """Draw a constant-width polyline, mirrored through the symmetry set."""
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 2:
            return
        w = max(1.0, float(thickness))
        seq = np.vstack([pts, pts[:1]]) if closed else pts

        for m in self._sym:
            mapped = _apply_many(m, seq)
            for a, b in zip(mapped[:-1], mapped[1:]):
                self._segment(a, b, w, w, color, opacity)

        for p in seq:
            self._grow_bbox(p, w)
        self._has_content = True

    def _begin(self, tid: int, color, w: float, opacity: int) -> None:
        self._serial += 1
        self._serials[tid] = self._serial
        base = self._snapshot()
        if self.beautify:
            self._bases[tid] = base
            self._points[tid] = []
            self._styles[tid] = (color, w, opacity)

    # -- primitives --------------------------------------------------------

    def _dot(self, p, w: float, color, opacity: int) -> None:
        r = max(1, int(w / 2))
        cv2.circle(self.rgb, _i(p), r, color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(self.alpha, _i(p), r, opacity, cv2.FILLED, cv2.LINE_AA)

    def _segment(self, a, b, w0: float, w1: float, color, opacity: int) -> None:
        """A segment whose width ramps from w0 to w1, with round end caps."""
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 0.5:
            self._dot(b, w1, color, opacity)
            return

        normal = np.array([-d[1], d[0]], dtype=np.float32) / length
        h0, h1 = w0 * 0.5, w1 * 0.5
        quad = np.array([a + normal * h0, b + normal * h1,
                         b - normal * h1, a - normal * h0], dtype=np.int32)
        cv2.fillConvexPoly(self.rgb, quad, color, cv2.LINE_AA)
        cv2.fillConvexPoly(self.alpha, quad, opacity, cv2.LINE_AA)
        self._dot(b, w1, color, opacity)

    # -- two-hand transform ------------------------------------------------

    def begin_transform(self) -> bool:
        """Snapshot the artwork so a live grab can resample from the original."""
        if self.empty:
            return False
        self._snapshot()
        self._transform_base = (self.rgb.copy(), self.alpha.copy())
        self._reset_strokes()
        return True

    def update_transform(self, matrix: np.ndarray) -> None:
        if self._transform_base is None:
            return
        rgb0, alpha0 = self._transform_base
        size = (self.width, self.height)
        # Always resample from the original, never from the previous frame -
        # compounding warps would smear the artwork within a couple of seconds.
        cv2.warpAffine(rgb0, matrix, size, dst=self.rgb, flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        cv2.warpAffine(alpha0, matrix, size, dst=self.alpha,
                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
        self._bbox = [0, 0, self.width, self.height]

    def end_transform(self) -> None:
        self._transform_base = None
        self._refresh_bbox()

    @property
    def transforming(self) -> bool:
        return self._transform_base is not None

    # -- bookkeeping -------------------------------------------------------

    def _grow_bbox(self, point, pad: float) -> None:
        x, y = int(point[0]), int(point[1])
        pad = int(pad) + 2
        box = [x - pad, y - pad, x + pad, y + pad]
        if self._bbox is None:
            self._bbox = box
        else:
            b = self._bbox
            b[0] = min(b[0], box[0])
            b[1] = min(b[1], box[1])
            b[2] = max(b[2], box[2])
            b[3] = max(b[3], box[3])

    def _refresh_bbox(self) -> None:
        x, y, w, h = cv2.boundingRect(self.alpha)
        if w and h:
            self._bbox = [x, y, x + w, y + h]
            self._has_content = True
        else:
            self._bbox = None
            self._has_content = False

    def _clipped_bbox(self) -> tuple | None:
        if self._bbox is None:
            return None
        x0 = max(0, self._bbox[0])
        y0 = max(0, self._bbox[1])
        x1 = min(self.width, self._bbox[2])
        y1 = min(self.height, self._bbox[3])
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    # -- output ------------------------------------------------------------

    def composite(self, frame: np.ndarray) -> np.ndarray:
        """Alpha-blend the paint layer over `frame`, in place."""
        box = self._clipped_bbox()
        if self.empty or box is None:
            return frame
        x0, y0, x1, y1 = box

        roi = frame[y0:y1, x0:x1]
        a3 = cv2.cvtColor(self.alpha[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        inv = cv2.bitwise_not(a3)
        cv2.add(cv2.multiply(roi, inv, scale=1.0 / 255.0),
                cv2.multiply(self.rgb[y0:y1, x0:x1], a3, scale=1.0 / 255.0),
                dst=roi)
        return frame

    def to_bgra(self) -> np.ndarray:
        b, g, r = cv2.split(self.rgb)
        return cv2.merge((b, g, r, self.alpha))

    def save(self, frame: np.ndarray | None = None,
             directory: str = config.EXPORT_DIR) -> list[str]:
        """Write the artwork as a transparent PNG, plus a flattened capture."""
        os.makedirs(directory, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")

        written = []
        art_path = os.path.join(directory, f"art-{stamp}.png")
        cv2.imwrite(art_path, self.to_bgra())
        written.append(art_path)

        if frame is not None:
            shot_path = os.path.join(directory, f"scene-{stamp}.png")
            cv2.imwrite(shot_path, frame)
            written.append(shot_path)

        return written


# --------------------------------------------------------------- helpers ----

def _i(p) -> tuple:
    return int(p[0]), int(p[1])


def _apply(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return m[:, :2] @ p + m[:, 2]


def _apply_many(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def _quad_bezier(p0: np.ndarray, control: np.ndarray,
                 p1: np.ndarray) -> np.ndarray:
    """Sample a quadratic curve densely enough to look continuous."""
    span = (float(np.linalg.norm(control - p0))
            + float(np.linalg.norm(p1 - control)))
    steps = int(np.clip(span / config.CURVE_STEP, 2, config.CURVE_MAX_STEPS))
    t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None]
    inv = 1.0 - t
    return inv * inv * p0 + 2.0 * inv * t * control + t * t * p1


def _symmetry_matrices(order: int, width: int, height: int) -> list:
    """Rotations about the canvas centre, each also mirrored.

    Order 1 is the identity (symmetry off). Higher orders give the
    kaleidoscope: `order` rotational copies, each paired with a reflected twin
    so the result is mirror-symmetric rather than merely spun.
    """
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    if order <= 1:
        return [identity]

    cx, cy = width * 0.5, height * 0.5
    # Reflection across the vertical axis through the centre.
    mirror = np.array([[-1.0, 0.0, 2.0 * cx],
                       [0.0, 1.0, 0.0],
                       [0.0, 0.0, 1.0]], dtype=np.float32)

    out = []
    for k in range(order):
        angle = 360.0 * k / order
        rot = np.vstack([cv2.getRotationMatrix2D((cx, cy), angle, 1.0),
                         [0.0, 0.0, 1.0]]).astype(np.float32)
        out.append(rot[:2].copy())
        out.append((rot @ mirror)[:2].astype(np.float32))
    return out
