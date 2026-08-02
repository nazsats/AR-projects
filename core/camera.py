"""Threaded webcam capture.

`cap.read()` blocks until the driver hands over a frame, which on most webcams
means the main loop sits idle for ~15 ms per frame. Pulling frames on a
background thread and always using the newest one keeps the render loop busy
and removes the input latency of a queued frame backlog.
"""

import sys
import threading
import time

import cv2


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.index = index
        self.width = width
        self.height = height

        # DirectShow opens far faster than the default MSMF backend on Windows
        # and actually honours the resolution we ask for.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    @property
    def opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def start(self) -> "Camera":
        if not self.opened:
            raise RuntimeError(
                f"Could not open camera {self.index}. Close any other app "
                f"using the webcam, or try a different CAM_INDEX in config.py."
            )
        self._running = True
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

        # Wait briefly for the first frame so the caller never sees None.
        deadline = time.time() + 5.0
        while self._frame is None and time.time() < deadline:
            time.sleep(0.01)
        if self._frame is None:
            self.release()
            raise RuntimeError("Camera opened but delivered no frames.")
        return self

    def _pump(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame

    def read(self):
        """Return the most recent frame (a copy, safe to draw on)."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.release()
        return False
