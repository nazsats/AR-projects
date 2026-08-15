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


THUMB, INDEX, MIDDLE, RING, PINKY = range(5)


def classify(hand: Hand) -> Gesture:
    index = hand.extended(INDEX)
    ring = hand.extended(RING)
    pinky = hand.extended(PINKY)
    # The middle finger decides between drawing and selecting, so it has to
    # clear a higher bar than "not quite curled" before it flips the mode.
    middle_strong = hand.extended(MIDDLE, strong=True)
    middle_any = hand.extended(MIDDLE)

    # Pinch has to be tested first, because during a pinch the index curls
    # toward the thumb and would otherwise read as a fist. But the tests below
    # are all satisfied by ordinary pointing too, so the thumb must be clearly
    # extended toward the index as well: a pointing hand with the thumb tucked
    # in is the single most common way to hold this pose, and reading that as a
    # pinch stops your stroke dead and starts resizing the brush instead.
    if (hand.pinch < config.PINCH_CLICK
            and hand.reach > config.PINCH_MIN_REACH
            and hand.extended(THUMB)
            and not (middle_any or ring or pinky)):
        return Gesture.PINCH

    if index and middle_strong and not ring and not pinky:
        return Gesture.CURSOR

    if index and not middle_strong:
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

        # Leaving a stroke costs more evidence than entering one. A single
        # bad frame in the middle of a line should not end the line.
        need = (config.GESTURE_DRAW_EXIT_FRAMES if current == Gesture.DRAW
                else self.stable_frames)
        if self._count[tid] >= need:
            self._current[tid] = raw
            self._count[tid] = 0
            return raw

        return current

    def forget(self, tid: int) -> None:
        self._current.pop(tid, None)
        self._candidate.pop(tid, None)
        self._count.pop(tid, None)
