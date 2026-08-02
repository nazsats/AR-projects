"""Turn a `Hand` into a discrete gesture, with hysteresis.

Raw per-frame classification flickers on the boundary between poses (a finger
hovering half-curled will toggle every other frame). The stabiliser only
commits to a new gesture once it has been seen `GESTURE_STABLE_FRAMES` times in
a row, which is the difference between a tool that feels solid and one that
feels possessed.
"""

from enum import Enum

import config
from core.hands import Hand


class Gesture(str, Enum):
    IDLE = "idle"
    DRAW = "draw"         # index only -> paint
    CURSOR = "cursor"     # index + middle -> move / select
    PINCH = "pinch"       # thumb + index touching -> brush size
    FIST = "fist"         # closed hand -> hold to clear
    PALM = "palm"         # open hand -> toggle UI


LABELS = {
    Gesture.IDLE: "Idle",
    Gesture.DRAW: "Draw",
    Gesture.CURSOR: "Select",
    Gesture.PINCH: "Brush size",
    Gesture.FIST: "Clear (hold)",
    Gesture.PALM: "Menu",
}


def classify(hand: Hand) -> Gesture:
    thumb, index, middle, ring, pinky = hand.fingers

    # Pinch wins over everything: during a pinch the index curls toward the
    # thumb, which would otherwise read as a fist. The reach test is what keeps
    # a real fist - where the thumb and index tips also touch - out of here.
    # Requiring the other three fingers to be down keeps this as a deliberate
    # two-finger pose, and leaves thumb-to-index contact free to mean "tap"
    # while the cursor pose (index + middle) is held.
    if (hand.pinch < config.PINCH_CLICK
            and hand.reach > config.PINCH_MIN_REACH
            and not (middle or ring or pinky)):
        return Gesture.PINCH

    if index and middle and not ring and not pinky:
        return Gesture.CURSOR

    if index and not middle:
        return Gesture.DRAW

    if hand.up_count >= 4:
        return Gesture.PALM

    if hand.up_count == 0:
        return Gesture.FIST

    return Gesture.IDLE


class GestureStabiliser:
    """Per-track debouncing of the raw classification."""

    def __init__(self, stable_frames: int = config.GESTURE_STABLE_FRAMES):
        self.stable_frames = stable_frames
        self._current: dict[int, Gesture] = {}
        self._candidate: dict[int, Gesture] = {}
        self._count: dict[int, int] = {}

    def update(self, hand: Hand) -> Gesture:
        tid = hand.tid
        raw = classify(hand)
        current = self._current.get(tid, Gesture.IDLE)

        if raw == current:
            self._candidate[tid] = raw
            self._count[tid] = 0
            return current

        if self._candidate.get(tid) == raw:
            self._count[tid] = self._count.get(tid, 0) + 1
        else:
            self._candidate[tid] = raw
            self._count[tid] = 1

        if self._count[tid] >= self.stable_frames:
            self._current[tid] = raw
            self._count[tid] = 0
            return raw

        return current

    def forget(self, tid: int) -> None:
        self._current.pop(tid, None)
        self._candidate.pop(tid, None)
        self._count.pop(tid, None)
