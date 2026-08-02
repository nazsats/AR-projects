"""Turn a rough hand-drawn stroke into clean geometry.

Drawing a straight line in mid-air is genuinely hard - there is no surface to
brace against. So instead of asking for precision, this looks at the finished
stroke and asks "what were you clearly trying to draw?", then replaces it with
the exact version.

The tests run cheapest-first and each one has to *earn* the match; anything
that doesn't clearly fit is left exactly as drawn. Guessing wrong is far more
annoying than not guessing at all.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class Shape:
    kind: str            # "line" | "circle" | "rectangle" | "triangle"
    points: np.ndarray   # polyline vertices, already in pixel coords
    closed: bool

    @property
    def label(self) -> str:
        return self.kind.capitalize()


def recognise(points) -> Shape | None:
    """Best-effort shape match for a finished stroke, or None to leave it be."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) < config.SHAPE_MIN_POINTS:
        return None

    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if diag < config.SHAPE_MIN_SIZE:
        return None

    gap = float(np.linalg.norm(pts[-1] - pts[0]))
    closed = gap < config.SHAPE_CLOSE_RATIO * diag

    if not closed:
        line = _as_line(pts)
        if line is not None:
            return line
        return None

    # Polygons must be tested first. A square's distance-from-centre only
    # varies between the half-side and the half-diagonal - a spread of about
    # 10% - so it slips through the circle test comfortably. Corner detection
    # has no such ambiguity, and a hand-drawn circle does not reduce to three
    # or four near-right-angled corners.
    polygon = _as_polygon(pts, diag)
    if polygon is not None:
        return polygon

    return _as_circle(pts)


# ----------------------------------------------------------------- tests ----

def _as_line(pts: np.ndarray) -> Shape | None:
    a, b = pts[0], pts[-1]
    span = b - a
    length = float(np.linalg.norm(span))
    if length < config.SHAPE_MIN_SIZE:
        return None

    # Perpendicular distance of every sample from the chord a->b.
    normal = np.array([-span[1], span[0]], dtype=np.float32) / length
    deviation = np.abs((pts - a) @ normal).max()
    if deviation > config.SHAPE_LINE_TOL * length:
        return None
    return Shape("line", np.stack([a, b]), closed=False)


def _as_circle(pts: np.ndarray) -> Shape | None:
    centre = pts.mean(axis=0)
    radii = np.linalg.norm(pts - centre, axis=1)
    mean_r = float(radii.mean())
    if mean_r < config.SHAPE_MIN_SIZE * 0.35:
        return None
    if float(radii.std()) / mean_r > config.SHAPE_CIRCLE_TOL:
        return None

    steps = max(48, int(mean_r))
    theta = np.linspace(0.0, config.TAU, steps, endpoint=False, dtype=np.float32)
    ring = np.stack([centre[0] + mean_r * np.cos(theta),
                     centre[1] + mean_r * np.sin(theta)], axis=1)
    return Shape("circle", ring.astype(np.float32), closed=True)


def _as_polygon(pts: np.ndarray, diag: float) -> Shape | None:
    contour = pts.reshape(-1, 1, 2).astype(np.float32)
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    approx = cv2.approxPolyDP(contour, config.SHAPE_POLY_TOL * perimeter, True)
    corners = approx.reshape(-1, 2).astype(np.float32)

    if len(corners) == 3 and _hugs(pts, corners, diag):
        return Shape("triangle", corners, closed=True)

    if len(corners) == 4 and _is_square_ish(corners):
        # minAreaRect gives a properly rectangular result even when the drawn
        # corners are a little off, and it handles rotated rectangles.
        box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32)
        if _hugs(pts, box, diag):
            return Shape("rectangle", box, closed=True)

    return None


def _hugs(pts: np.ndarray, corners: np.ndarray, diag: float) -> bool:
    """Did the stroke actually follow this polygon's outline?

    Corner counting alone is not enough to tell a square from a circle: reduce
    a circle to four points and you get four corners at almost exactly 90
    degrees. The difference is that a circle bulges away from that square in
    between the corners, while a real square stays on its edges.
    """
    contour = corners.reshape(-1, 1, 2).astype(np.float32)
    distances = [abs(cv2.pointPolygonTest(contour, (float(x), float(y)), True))
                 for x, y in pts]
    return float(np.mean(distances)) <= config.SHAPE_HUG_TOL * diag


def _is_square_ish(corners: np.ndarray) -> bool:
    n = len(corners)
    for i in range(n):
        prev = corners[i - 1] - corners[i]
        nxt = corners[(i + 1) % n] - corners[i]
        lp, ln = np.linalg.norm(prev), np.linalg.norm(nxt)
        if lp < 1e-3 or ln < 1e-3:
            return False
        cosine = float(np.clip(np.dot(prev, nxt) / (lp * ln), -1.0, 1.0))
        angle = math.degrees(math.acos(cosine))
        if abs(angle - 90.0) > config.SHAPE_ANGLE_TOL:
            return False
    return True
