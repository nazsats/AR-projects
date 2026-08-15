"""Threaded webcam capture.

Two things here matter more than they look.

**Backend choice.** On Windows, OpenCV can talk to a webcam through Media
Foundation or DirectShow, and which one you get can change the frame rate by
4x. DirectShow often negotiates an uncompressed pixel format (YUY2), and at
720p that saturates the USB bus: the same camera that manages 30 FPS through
Media Foundation crawls at 8 FPS through DirectShow. Since neither backend is
reliably better across machines, the only honest approach is to open the camera
both ways at startup, measure what each actually delivers, and keep the winner.

**Threading.** `cap.read()` blocks until the driver hands over a frame. Pulling
frames on a background thread and always using the newest keeps the render loop
busy, and a frame counter lets consumers skip frames they have already seen
instead of re-tracking the same image.
"""

import os

# Must be set before OpenCV opens a Media Foundation capture. MSMF otherwise
# spends ~8 seconds negotiating hardware transforms it does not end up using;
# with this off the same camera opens in half a second at the same frame rate.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import sys          # noqa: E402  - must follow the environment setup above
import threading    # noqa: E402
import time         # noqa: E402

import cv2          # noqa: E402

import config       # noqa: E402


def _candidate_backends():
    if sys.platform == "win32":
        # Media Foundation first: it is the one that usually negotiates a
        # compressed format and hits the camera's rated frame rate.
        return [(cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DSHOW")]
    return [(cv2.CAP_ANY, "default")]


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 backend: str = config.CAMERA_BACKEND):
        self.index = index
        self.width = width
        self.height = height

        self.cap, self.backend, self.measured_fps = self._open(backend)

        self._frame = None
        self._seq = 0
        self._rate = 0.0
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    # -- opening -----------------------------------------------------------

    def _configure(self, cap) -> None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    @staticmethod
    def _measure(cap, frames: int = 10) -> float:
        """Frames per second this capture actually delivers."""
        for _ in range(5):                 # let exposure and buffers settle
            if not cap.read()[0]:
                return 0.0
        start = time.perf_counter()
        got = 0
        for _ in range(frames):
            if not cap.read()[0]:
                break
            got += 1
        elapsed = time.perf_counter() - start
        return got / elapsed if elapsed > 0 else 0.0

    def _open(self, preference: str):
        forced = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW,
                  "any": cv2.CAP_ANY}.get(preference.lower())
        if forced is not None:
            cap = cv2.VideoCapture(self.index, forced)
            if not cap.isOpened():
                raise RuntimeError(self._open_error())
            self._configure(cap)
            return cap, preference.upper(), self._measure(cap)

        best = None
        for backend, name in _candidate_backends():
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            self._configure(cap)
            fps = self._measure(cap)

            if fps >= config.CAMERA_GOOD_FPS:
                if best is not None:
                    best[0].release()
                return cap, name, fps
            if best is None or fps > best[2]:
                if best is not None:
                    best[0].release()
                best = (cap, name, fps)
            else:
                cap.release()

        if best is None:
            raise RuntimeError(self._open_error())
        return best

    def _open_error(self) -> str:
        return (f"Could not open camera {self.index}. Close any other app using "
                f"the webcam, or try a different index with --camera N.")

    # -- lifecycle ---------------------------------------------------------

    @property
    def opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    @property
    def rate(self) -> float:
        """Live delivery rate, updated as frames arrive."""
        return self._rate

    def start(self) -> "Camera":
        if not self.opened:
            raise RuntimeError(self._open_error())
        self._running = True
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

        deadline = time.time() + 5.0
        while self._frame is None and time.time() < deadline:
            time.sleep(0.01)
        if self._frame is None:
            self.release()
            raise RuntimeError("Camera opened but delivered no frames.")
        return self

    def _pump(self) -> None:
        # Counted over a window rather than averaged from instantaneous gaps:
        # buffered reads return immediately and would inflate the average well
        # above the rate the camera is really delivering.
        counted = 0
        window_start = time.perf_counter()
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue

            with self._lock:
                self._frame = frame
                self._seq += 1

            counted += 1
            elapsed = time.perf_counter() - window_start
            if elapsed >= 0.5:
                self._rate = counted / elapsed
                counted = 0
                window_start += elapsed

    # -- consumption -------------------------------------------------------

    def read(self):
        """The most recent frame (a copy, safe to draw on), or None."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def read_new(self, since: int):
        """(seq, frame) if a frame newer than `since` exists, else None.

        Lets the tracker skip images it has already processed rather than
        burning inference on a frame the camera has not replaced yet.
        """
        with self._lock:
            if self._frame is None or self._seq <= since:
                return None
            return self._seq, self._frame.copy()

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
