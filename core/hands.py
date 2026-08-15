"""Hand landmark tracking on top of the MediaPipe Tasks API.

Three things this adds over calling the task directly:

1. **Stable identity.** MediaPipe hands out detections in arbitrary order and
   its handedness label flips occasionally. We assign each detection to a
   persistent track by nearest wrist, so a hand keeps the same `tid` (and
   therefore the same smoothing filter and the same in-progress stroke) across
   frames.
2. **Smoothing.** One filter per track, applied to all 21 points at once.
3. **Rotation-invariant finger state.** The usual `tip.y < pip.y` test only
   works with the hand upright; comparing distances from the wrist works at
   any hand angle.
"""

from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config
from core.filters import OneEuroFilter

WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
INDEX_TIP, INDEX_PIP, INDEX_MCP = 8, 6, 5
MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP = 12, 10, 9
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP, PINKY_MCP = 20, 18, 17

TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
PIPS = (THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)

BONES = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
BONE_A = np.array([a for a, _ in BONES], dtype=np.int32)
BONE_B = np.array([b for _, b in BONES], dtype=np.int32)

# The index finger chain, split out so the overlay can foreground the finger
# that actually does the drawing.
INDEX_CHAIN = (0, 5, 6, 7, 8)
INDEX_BONES = ((0, 5), (5, 6), (6, 7), (7, 8))
_IS_INDEX = np.array([(a, b) in INDEX_BONES or (b, a) in INDEX_BONES
                      for a, b in BONES])
BONE_A_INDEX, BONE_B_INDEX = BONE_A[_IS_INDEX], BONE_B[_IS_INDEX]
BONE_A_OTHER, BONE_B_OTHER = BONE_A[~_IS_INDEX], BONE_B[~_IS_INDEX]


@dataclass
class Hand:
    """One tracked hand for the current frame, in full-resolution pixels."""

    tid: int                      # persistent track id (0 or 1)
    label: str                    # "Left" / "Right", from the user's point of view
    pts: np.ndarray               # (21, 2) float32, smoothed pixel coords
    raw: np.ndarray               # (21, 2) float32, unsmoothed
    depth: np.ndarray             # (21,) relative z, negative = closer to camera
    fingers: tuple                # 5 bools: thumb, index, middle, ring, pinky
    extension: np.ndarray         # (5,) how far each finger is extended
    palm_size: float              # px, wrist -> middle knuckle
    pinch: float                  # thumb-index distance / palm size
    score: float

    def extended(self, finger: int, strong: bool = False) -> bool:
        margin = (config.FINGER_STRONG_MARGIN if strong
                  else config.FINGER_UP_MARGIN)
        return bool(self.extension[finger] > margin)

    @property
    def index_tip(self) -> np.ndarray:
        return self.pts[INDEX_TIP]

    @property
    def middle_tip(self) -> np.ndarray:
        return self.pts[MIDDLE_TIP]

    @property
    def wrist(self) -> np.ndarray:
        return self.pts[WRIST]

    @property
    def palm_center(self) -> np.ndarray:
        return self.pts[[WRIST, INDEX_MCP, PINKY_MCP, MIDDLE_MCP]].mean(axis=0)

    @property
    def pinch_point(self) -> np.ndarray:
        """Midpoint of the thumb/index pinch - the natural 'grab' anchor."""
        return (self.pts[THUMB_TIP] + self.pts[INDEX_TIP]) * 0.5

    @property
    def up_count(self) -> int:
        return sum(self.fingers)

    @property
    def reach(self) -> float:
        """How far the index tip sits from the palm, in palm widths.

        This is what separates a pinch from a fist: both put the thumb and
        index tips together, but a pinch holds them out in front of the palm
        while a fist folds them onto it.
        """
        return float(np.linalg.norm(self.pts[INDEX_TIP] - self.palm_center)
                     / (self.palm_size or 1.0))


@dataclass
class _Track:
    tid: int
    filt: OneEuroFilter
    last_wrist: np.ndarray
    missed: int = 0
    trail: list = field(default_factory=list)


class HandTracker:
    def __init__(self, model_path: str = config.HAND_MODEL,
                 max_hands: int = config.MAX_HANDS):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=config.HAND_DET_CONF,
            min_hand_presence_confidence=config.HAND_PRESENCE_CONF,
            min_tracking_confidence=config.HAND_TRACK_CONF,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.max_hands = max_hands
        self._tracks: dict[int, _Track] = {}

    # -- public ------------------------------------------------------------

    def process(self, bgr_small: np.ndarray, timestamp_ms: int,
                out_w: int, out_h: int, mirrored: bool = True) -> list[Hand]:
        """Detect on the small frame, return hands in output-frame pixels."""
        rgb = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        detections = []
        if result.hand_landmarks:
            for i, lms in enumerate(result.hand_landmarks):
                pts = np.array([[lm.x * out_w, lm.y * out_h] for lm in lms],
                               dtype=np.float32)
                depth = np.array([lm.z for lm in lms], dtype=np.float32)

                label, score = "Right", 1.0
                if result.handedness and i < len(result.handedness):
                    cat = result.handedness[i][0]
                    label, score = cat.category_name, cat.score
                    # We detect on the mirrored frame, so MediaPipe's idea of
                    # left/right is the reverse of the user's.
                    if mirrored:
                        label = "Left" if label == "Right" else "Right"

                detections.append((pts, depth, label, score))

        return self._assign(detections, timestamp_ms / 1000.0, out_w)

    def reset(self) -> None:
        self._tracks.clear()

    # -- track bookkeeping -------------------------------------------------

    def _assign(self, detections, t: float, out_w: int) -> list[Hand]:
        """Greedily match detections to existing tracks by wrist proximity."""
        unmatched = list(range(len(detections)))
        pairs: list[tuple[int, int]] = []  # (tid, detection index)
        max_jump = config.WIDTH * 0.35

        for tid, track in self._tracks.items():
            best, best_d = None, max_jump
            for di in unmatched:
                d = float(np.linalg.norm(detections[di][0][WRIST] - track.last_wrist))
                if d < best_d:
                    best, best_d = di, d
            if best is not None:
                pairs.append((tid, best))
                unmatched.remove(best)

        for di in unmatched:
            # A brand new hand takes the lowest track id that is currently free.
            taken = {p[0] for p in pairs} | set(self._tracks.keys())
            tid = next((c for c in range(self.max_hands) if c not in taken), None)
            if tid is None:
                break
            self._tracks[tid] = _Track(
                tid=tid,
                filt=OneEuroFilter(config.FILTER_MIN_CUTOFF, config.FILTER_BETA,
                                   config.FILTER_D_CUTOFF),
                last_wrist=detections[di][0][WRIST].copy(),
            )
            pairs.append((tid, di))

        hands: list[Hand] = []
        matched_tids = set()
        for tid, di in pairs:
            track = self._tracks.get(tid)
            if track is None:
                continue
            matched_tids.add(tid)
            track.missed = 0

            raw, depth, label, score = detections[di]
            smooth = track.filt(raw, t).astype(np.float32)
            track.last_wrist = smooth[WRIST].copy()

            palm = float(np.linalg.norm(smooth[MIDDLE_MCP] - smooth[WRIST])) or 1.0
            pinch = _pinch_distance(smooth, depth, out_w) / palm
            ext = _extensions(smooth)

            hands.append(Hand(
                tid=tid,
                label=label,
                pts=smooth,
                raw=raw,
                depth=depth,
                fingers=tuple(bool(v > config.FINGER_UP_MARGIN) for v in ext),
                extension=ext,
                palm_size=palm,
                pinch=pinch,
                score=score,
            ))

        # Retire tracks that have been missing for a few frames. The grace
        # period stops a single dropped detection from resetting the filter.
        for tid in list(self._tracks):
            if tid in matched_tids:
                continue
            self._tracks[tid].missed += 1
            if self._tracks[tid].missed > 6:
                del self._tracks[tid]

        hands.sort(key=lambda h: h.tid)
        return hands

    def close(self) -> None:
        self.detector.close()


def _pinch_distance(pts: np.ndarray, depth: np.ndarray, width: int) -> float:
    """Thumb-to-index distance in pixels, including depth.

    Measured flat on the image, a hand tilted toward the camera can put the
    thumb visually on top of the index while the two are nowhere near
    touching - which reads as a pinch and interrupts whatever you were doing.
    MediaPipe's z is roughly in the same units as x, so scaling it by the
    frame width puts it back on the same footing as the pixel coordinates.
    """
    dxy = pts[THUMB_TIP] - pts[INDEX_TIP]
    dz = float(depth[THUMB_TIP] - depth[INDEX_TIP]) * width
    return float(np.sqrt(dxy[0] ** 2 + dxy[1] ** 2 + dz ** 2))


def _extensions(pts: np.ndarray) -> np.ndarray:
    """How far each finger is extended, in palm widths. Negative = curled.

    A curled finger folds its tip back toward the wrist, so "how much further
    from the wrist is the tip than the middle joint" holds at any hand angle.
    The thumb folds sideways instead, so it is measured against the pinky
    knuckle.

    This is deliberately a continuous measure rather than a boolean. A finger
    resting near the threshold would otherwise flip state every frame and take
    the whole gesture with it; callers can instead demand real clearance
    before acting on a change.
    """
    wrist = pts[WRIST]
    scale = float(np.linalg.norm(pts[MIDDLE_MCP] - wrist)) or 1.0

    thumb_ref = pts[PINKY_MCP]
    out = [(float(np.linalg.norm(pts[THUMB_TIP] - thumb_ref))
            - float(np.linalg.norm(pts[THUMB_IP] - thumb_ref))) / scale - 0.02]
    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        out.append((float(np.linalg.norm(pts[tip] - wrist))
                    - float(np.linalg.norm(pts[pip] - wrist))) / scale)
    return np.array(out, dtype=np.float32)


def _fingers_up(pts: np.ndarray) -> tuple:
    """Boolean view of `_extensions`, for callers that just want up/down."""
    return tuple(bool(v > config.FINGER_UP_MARGIN) for v in _extensions(pts))
