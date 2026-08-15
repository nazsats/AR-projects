"""Drawing primitives that give the interface its look.

Two ideas do most of the work:

* **Frosted glass** - blur whatever the camera sees behind a panel, wash it with
  a dark tint, clip it to a rounded rectangle. Panels then sit *in* the scene
  instead of on top of it, which is what sells the AR feel.
* **Additive bloom** - draw the neon elements onto a separate black layer,
  blur a downscaled copy of it and add it back. Bright things bleed light into
  the frame the way real emissive things do.
"""

import cv2
import numpy as np

import config

FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_ALT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------- shapes ---

_MASK_CACHE: dict = {}


def rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    """Cached rounded-rectangle mask. Callers must treat it as read-only."""
    radius = int(max(0, min(radius, min(w, h) // 2)))
    key = (w, h, radius)
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        return cached

    m = np.zeros((h, w), np.uint8)
    if radius == 0:
        m[:] = 255
    else:
        cv2.rectangle(m, (radius, 0), (w - radius, h), 255, cv2.FILLED)
        cv2.rectangle(m, (0, radius), (w, h - radius), 255, cv2.FILLED)
        for cx, cy in ((radius, radius), (w - radius, radius),
                       (radius, h - radius), (w - radius, h - radius)):
            cv2.circle(m, (cx, cy), radius, 255, cv2.FILLED, cv2.LINE_AA)

    if len(_MASK_CACHE) > 128:
        _MASK_CACHE.clear()
    _MASK_CACHE[key] = m
    return m


def rounded_rect(img: np.ndarray, rect, radius: int, color,
                 thickness: int = 2) -> None:
    """Rounded rectangle outline (thickness > 0) or fill (thickness < 0)."""
    x, y, w, h = (int(v) for v in rect)
    radius = int(max(0, min(radius, min(w, h) // 2)))

    if thickness < 0:
        sub = img[y:y + h, x:x + w]
        if sub.size == 0:
            return
        mask = rounded_mask(sub.shape[1], sub.shape[0], radius)
        solid = np.empty_like(sub)
        solid[:] = color
        m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        sub[:] = cv2.add(cv2.multiply(sub, cv2.bitwise_not(m3), scale=1 / 255.0),
                         cv2.multiply(solid, m3, scale=1 / 255.0))
        return

    x2, y2 = x + w, y + h
    cv2.line(img, (x + radius, y), (x2 - radius, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + radius), (x, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
    for (cx, cy), a0 in (((x + radius, y + radius), 180),
                         ((x2 - radius, y + radius), 270),
                         ((x2 - radius, y2 - radius), 0),
                         ((x + radius, y2 - radius), 90)):
        cv2.ellipse(img, (cx, cy), (radius, radius), 0, a0, a0 + 90,
                    color, thickness, cv2.LINE_AA)


def glass(img: np.ndarray, rect, radius: int = 20,
          tint=config.GLASS_TINT, alpha: float = config.GLASS_ALPHA,
          blur: int = config.GLASS_BLUR, border=(255, 255, 255),
          border_alpha: float = 0.22) -> None:
    """Frosted-glass panel drawn in place."""
    x, y, w, h = (int(v) for v in rect)
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return

    roi = img[y0:y1, x0:x1]
    # Blur a quarter-size copy and scale it back up. Visually indistinguishable
    # from a full-resolution blur at this radius, and several times cheaper -
    # the status bar alone is 1244px wide.
    rh, rw = roi.shape[:2]
    sw, sh = max(1, rw // 4), max(1, rh // 4)
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(1.0, blur / 4.0))
    frosted = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)

    wash = np.empty_like(roi)
    wash[:] = tint
    frosted = cv2.addWeighted(frosted, 1.0 - alpha, wash, alpha, 0)

    mask = rounded_mask(roi.shape[1], roi.shape[0], radius)
    m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    roi[:] = cv2.add(cv2.multiply(roi, cv2.bitwise_not(m3), scale=1 / 255.0),
                     cv2.multiply(frosted, m3, scale=1 / 255.0))

    if border_alpha > 0:
        # Blend the outline within the panel ROI only - copying the whole frame
        # for every panel costs more than everything else in the UI combined.
        edge = roi.copy()
        rounded_rect(edge, (x - x0, y - y0, w, h), radius, border, 2)
        cv2.addWeighted(edge, border_alpha, roi, 1.0 - border_alpha, 0, dst=roi)


def ring(img: np.ndarray, center, radius: int, color, thickness: int = 2,
         start: float = 0.0, end: float = 360.0) -> None:
    cv2.ellipse(img, (int(center[0]), int(center[1])), (int(radius), int(radius)),
                0, start, end, color, thickness, cv2.LINE_AA)


def progress_ring(img: np.ndarray, center, radius: int, t: float, color,
                  thickness: int = 4, track=config.STROKE_DIM) -> None:
    """Radial dwell indicator: `t` runs 0 -> 1."""
    t = float(np.clip(t, 0.0, 1.0))
    ring(img, center, radius, track, max(1, thickness - 2))
    if t > 0:
        ring(img, center, radius, color, thickness, -90, -90 + 360 * t)


def dots(img: np.ndarray, points, color, radius: int = 1) -> None:
    """Stamp many small dots at once.

    A per-dot `cv2.circle` call is fine for a handful of points, but two
    skeletons draw many hundreds per frame, where the Python call overhead
    dominates. Writing the pixels directly with numpy fancy
    indexing turns that into a few vectorised assignments. These dots are tiny
    and get bloomed afterwards, so losing anti-aliasing costs nothing visually.
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return
    pts = pts.reshape(-1, 2)

    h, w = img.shape[:2]
    r = max(0, int(radius))
    xs = pts[:, 0].astype(np.int32)
    ys = pts[:, 1].astype(np.int32)
    keep = (xs >= r) & (xs < w - r) & (ys >= r) & (ys < h - r)
    xs, ys = xs[keep], ys[keep]
    if xs.size == 0:
        return

    if r == 0:
        img[ys, xs] = color
        return
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            img[ys + dy, xs + dx] = color


def dotted_segments(img: np.ndarray, starts, ends, color, spacing: int = 12,
                    radius: int = 2, phase: float = 0.0) -> None:
    """Dotted lines over many segments at once, all sharing a phase offset.

    Advancing `phase` over time makes the dots crawl along each segment, which
    is what makes the skeleton read as alive rather than drawn on.
    """
    a = np.asarray(starts, dtype=np.float32).reshape(-1, 2)
    b = np.asarray(ends, dtype=np.float32).reshape(-1, 2)
    if a.size == 0:
        return

    lengths = np.linalg.norm(b - a, axis=1)
    valid = lengths > 1e-3
    if not valid.any():
        return
    a, b, lengths = a[valid], b[valid], lengths[valid]
    dirs = (b - a) / lengths[:, None]

    start = float(phase) % spacing
    span = float(lengths.max()) - start
    if span < 0:
        return
    steps = start + np.arange(int(span // spacing) + 1, dtype=np.float32) * spacing

    # (segments, samples, 2), masked down to the samples inside each segment.
    pts = a[:, None, :] + dirs[:, None, :] * steps[None, :, None]
    inside = steps[None, :] <= lengths[:, None]
    dots(img, pts[inside], color, radius)


def dotted_line(img: np.ndarray, p0, p1, color, spacing: int = 12,
                radius: int = 2, phase: float = 0.0) -> None:
    dotted_segments(img, [p0], [p1], color, spacing, radius, phase)


# ------------------------------------------------------------------ text ---

def text(img: np.ndarray, s: str, org, scale: float = 0.55,
         color=config.TEXT, thickness: int = 1, font=FONT,
         shadow: bool = True, center: bool = False) -> tuple:
    (tw, th), _ = cv2.getTextSize(s, font, scale, thickness)
    x, y = int(org[0]), int(org[1])
    if center:
        x -= tw // 2
    if shadow:
        # A heavier stroke drawn *behind* the glyphs, not offset from them:
        # offsetting a bolder shadow leaves a smear down one side.
        cv2.putText(img, s, (x, y), font, scale, (0, 0, 0),
                    thickness + 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return tw, th


def text_size(s: str, scale: float = 0.55, thickness: int = 1,
              font=FONT) -> tuple:
    (tw, th), _ = cv2.getTextSize(s, font, scale, thickness)
    return tw, th


# ----------------------------------------------------------------- bloom ---

def bloom(frame: np.ndarray, layer: np.ndarray,
          strength: float = config.BLOOM_STRENGTH,
          scale: int = config.BLOOM_SCALE, box=None) -> np.ndarray:
    """Add `layer` to `frame` with a soft halo around its bright parts.

    `box` restricts the work to the region the layer actually occupies. The
    glow only ever covers the hands, so blooming the whole frame spends most
    of its time adding zero to zero. Callers are expected to know whether the
    layer has anything on it at all; testing that here costs a full scan.
    """
    if box is None:
        x0, y0 = 0, 0
        y1, x1 = layer.shape[:2]
    else:
        x0, y0, x1, y1 = (int(v) for v in box)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return frame

    sub_frame = frame[y0:y1, x0:x1]
    sub_glow = layer[y0:y1, x0:x1]
    h, w = sub_glow.shape[:2]

    small = cv2.resize(sub_glow, (max(1, w // scale), max(1, h // scale)),
                       interpolation=cv2.INTER_AREA)
    cv2.GaussianBlur(small, (0, 0), 5, dst=small)
    halo = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    out = cv2.add(sub_frame, sub_glow)
    cv2.addWeighted(out, 1.0, halo, strength, 0.0, dst=out)
    frame[y0:y1, x0:x1] = out
    return frame


def lerp_color(c0, c1, t: float):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))


def scale_color(c, k: float):
    return tuple(int(np.clip(v * k, 0, 255)) for v in c)
