"""Background tracking stage.

Landmark inference costs ~20 ms and rendering costs ~25 ms. Run them one after
the other on the main thread and the best you can ever do is ~22 FPS. Run them
as a two-stage pipeline - a worker tracking frame N+1 while the main thread
renders frame N - and the frame rate becomes the *slower* of the two rather
than their sum.

The worker publishes the frame together with the landmarks computed from it,
so what gets rendered is always a matched pair: the skeleton never drifts a
frame behind the hand it belongs to.
"""

import threading
import time

import cv2

import config


class TrackingWorker:
    def __init__(self, camera, hand_tracker):
        self.camera = camera
        self.hands = hand_tracker

        self._seq = 0
        self._result = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._running = False
        self._thread = None
        self._error: BaseException | None = None

        self._ts_ms = 0
        self._t0 = time.perf_counter()
        self._cam_seq = -1
        self._track_ms = 0.0
        self.rate = 0.0

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "TrackingWorker":
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    @property
    def error(self):
        return self._error

    # -- consumption -------------------------------------------------------

    def latest(self, since: int, timeout: float = 0.25):
        """Block until a result newer than `since` exists, then return it.

        Returns (seq, frame, hands) or None on timeout.
        """
        deadline = time.perf_counter() + timeout
        while self._running or self._result is not None:
            with self._lock:
                if self._result is not None and self._seq > since:
                    return (self._seq, *self._result)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return None
            self._new.wait(min(0.01, remaining))
            self._new.clear()
        return None

    # -- worker ------------------------------------------------------------

    def _next_timestamp(self) -> int:
        """Strictly increasing ms - MediaPipe VIDEO mode rejects repeats."""
        ms = int((time.perf_counter() - self._t0) * 1000)
        if ms <= self._ts_ms:
            ms = self._ts_ms + 1
        self._ts_ms = ms
        return ms

    @property
    def track_ms(self) -> float:
        return self._track_ms

    def _run(self) -> None:
        counted = 0
        window_start = time.perf_counter()
        try:
            while self._running:
                # Only ever track a frame the camera has actually replaced.
                # Re-running inference on the same image costs ~20 ms and
                # tells us nothing new.
                got = self.camera.read_new(self._cam_seq)
                if got is None:
                    time.sleep(0.002)
                    continue
                self._cam_seq, frame = got

                started = time.perf_counter()
                frame = self._prepare(frame)
                small = cv2.resize(frame, (config.INFER_WIDTH, config.INFER_HEIGHT))
                hands = self.hands.process(small, self._next_timestamp(),
                                           config.WIDTH, config.HEIGHT)
                elapsed = (time.perf_counter() - started) * 1000.0
                self._track_ms += (elapsed - self._track_ms) * 0.1

                counted += 1
                window = time.perf_counter() - window_start
                if window >= 0.5:
                    self.rate = counted / window
                    counted = 0
                    window_start += window

                with self._lock:
                    self._result = (frame, hands)
                    self._seq += 1
                self._new.set()
        except BaseException as exc:  # surface it on the main thread
            self._error = exc
            self._running = False
            self._new.set()

    @staticmethod
    def _prepare(frame):
        if frame.shape[1] != config.WIDTH or frame.shape[0] != config.HEIGHT:
            frame = cv2.resize(frame, (config.WIDTH, config.HEIGHT))
        return cv2.flip(frame, 1)  # mirror, so moving right moves right
