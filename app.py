"""AR Virtual Painter - two-handed air painting with hand tracking.

    python app.py

Run `python app.py --help` for options, or press H in the window for the
gesture and key reference.
"""

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

import config
from core.camera import Camera
from core.filters import OneEuroFilter
from core.gestures import Gesture, GestureStabiliser
from core.hands import INDEX_TIP, HandTracker
from core.pipeline import TrackingWorker
from paint.canvas import Canvas
from ui import hud, theme
from ui.dock import Button, Dock
from ui.skeleton import SkeletonRenderer

WINDOW = "AR Virtual Painter"


class ARPaintApp:
    def __init__(self, cam_index: int = config.CAM_INDEX):
        self.camera = Camera(cam_index, config.WIDTH, config.HEIGHT)
        self.hands = HandTracker()
        self.worker: TrackingWorker | None = None

        self.canvas = Canvas()
        self.skeleton = SkeletonRenderer()
        self.stabiliser = GestureStabiliser()
        self.toast = hud.Toast()

        # --- interaction state ---
        self.color = config.PALETTE[0][1]
        self.erasing = False
        self.brush = config.BRUSH_DEFAULT
        self.pressure = config.PRESSURE
        self.show_skeleton = True
        self.show_help = False
        self.show_debug = False
        self.fullscreen = False
        self._render_ms = 0.0
        self._sym_index = 0

        self._sizing: dict[int, bool] = {}      # track id -> pinch-resizing
        self._fist_hold: dict[int, float] = {}  # track id -> seconds held
        self._prev_tip: dict[int, np.ndarray] = {}
        self._width: dict[int, float] = {}      # smoothed stroke width
        self._tapping: dict[int, bool] = {}
        self._draw_filter: dict[int, OneEuroFilter] = {}
        self._settle: dict[int, int] = {}
        self._grace: dict[int, int] = {}
        self._glow_box: tuple | None = None
        self._transform: tuple | None = None
        self._transform_hud: tuple | None = None

        self._fps = 0.0
        self._glow = None       # reused neon layer, allocated on first render

        self.palette_dock, self.action_dock = self._build_docks()

    # ------------------------------------------------------------- layout --

    def _build_docks(self) -> tuple:
        bw = config.DOCK_W - 32
        x = config.DOCK_MARGIN + 16
        y = config.DOCK_TOP

        buttons = []
        for name, colour in config.PALETTE:
            buttons.append(Button(f"color:{name}", "color", (x, y, bw, bw),
                                  payload=colour))
            y += config.DOCK_PITCH
        buttons.append(Button("eraser", "eraser", (x, y, bw, bw),
                              icon="eraser", label="ERASE"))
        palette = Dock(buttons, radius=18)

        actions = [
            ("undo", "action", "undo", "UNDO", False),
            ("clear", "action", "trash", "CLEAR", True),
            ("save", "action", "save", "SAVE", False),
            ("shape", "toggle", "shape", "SHAPE", False),
            ("symmetry", "toggle", "symmetry", "SYM", False),
            ("skeleton", "toggle", "skeleton", "HAND", False),
        ]
        total = len(actions) * config.ACTION_W + (len(actions) - 1) * config.ACTION_GAP
        ax = config.WIDTH // 2 - total // 2
        ay = config.HEIGHT - config.ACTION_H - config.ACTION_BOTTOM_MARGIN

        btns = []
        for bid, kind, icon, label, hold in actions:
            btns.append(Button(bid, kind, (ax, ay, config.ACTION_W, config.ACTION_H),
                               icon=icon, label=label, hold=hold))
            ax += config.ACTION_W + config.ACTION_GAP
        return palette, Dock(btns, radius=18)

    def _over_ui(self, pt) -> bool:
        for dock in (self.palette_dock, self.action_dock):
            x, y, w, h = dock.panel_rect
            if x <= pt[0] <= x + w and y <= pt[1] <= y + h:
                return True
        return pt[1] <= 16 + 62  # top status bar

    # --------------------------------------------------------------- loop --

    def run(self) -> None:
        self.camera.start()
        print(f"Camera: {self.camera.backend} backend, "
              f"{self.camera.measured_fps:.1f} fps at "
              f"{self.camera.width}x{self.camera.height}")
        if self.camera.measured_fps < config.CAMERA_GOOD_FPS:
            print("  Warning: that is well under 30 fps. The overlay can only "
                  "be as smooth as the camera.\n"
                  "  Try a lower WIDTH/HEIGHT in config.py.")
        self.worker = TrackingWorker(self.camera, self.hands).start()

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, config.WIDTH, config.HEIGHT)

        seq = 0
        last = time.perf_counter()
        try:
            while True:
                update = self.worker.latest(seq)
                if update is None:
                    if self.worker.error is not None:
                        raise RuntimeError(f"tracking failed: {self.worker.error}")
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                    continue
                seq, frame, hands = update

                now = time.perf_counter()
                dt = min(0.2, now - last)
                last = now
                self._fps += (1.0 / max(dt, 1e-4) - self._fps) * 0.12

                gestures = {h.tid: self.stabiliser.update(h) for h in hands}
                self._forget_missing(hands)
                self._interact(hands, gestures, dt)

                started = time.perf_counter()
                out = self._render(frame, hands, gestures)
                self._render_ms += ((time.perf_counter() - started) * 1000.0
                                    - self._render_ms) * 0.1
                cv2.imshow(WINDOW, out)

                if not self._handle_key(cv2.waitKey(1) & 0xFF, out):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.close()

    def _forget_missing(self, hands) -> None:
        live = {h.tid for h in hands}
        for tid in live:
            self._grace.pop(tid, None)

        stale = (set(self._sizing) | set(self._fist_hold) | set(self._prev_tip)
                 | set(self._width) | set(self._tapping)
                 | set(self._draw_filter) | set(self._settle)) - live
        for tid in stale:
            # Tracking drops a frame now and then, especially through fast
            # movement. Ending the stroke on the first missed frame chops
            # lines in half; wait a few frames to see if the hand comes back.
            held = self._grace.get(tid, 0) + 1
            if held <= config.STROKE_GRACE_FRAMES:
                self._grace[tid] = held
                continue
            self._grace.pop(tid, None)
            self._sizing.pop(tid, None)
            self._fist_hold.pop(tid, None)
            self._prev_tip.pop(tid, None)
            self._width.pop(tid, None)
            self._tapping.pop(tid, None)
            self._draw_filter.pop(tid, None)
            self._settle.pop(tid, None)
            self._lift(tid)
            self.stabiliser.forget(tid)

    # -------------------------------------------------------- interaction --

    def _interact(self, hands, gestures: dict, dt: float) -> None:
        if self._update_transform(hands):
            return

        cursors = [h.index_tip for h in hands
                   if gestures.get(h.tid) in (Gesture.CURSOR, Gesture.PALM)]

        for fired in self.palette_dock.update(cursors, dt):
            self._activate(fired)
        for fired in self.action_dock.update(cursors, dt):
            self._activate(fired)

        for hand in hands:
            self._interact_hand(hand, gestures.get(hand.tid, Gesture.IDLE), dt)

    def _is_grab(self, hand) -> bool:
        _, _, middle, ring, pinky = hand.fingers
        return (not (middle or ring or pinky)
                and hand.pinch < config.PINCH_CLICK
                and hand.reach > config.PINCH_MIN_REACH
                and hand.fingers[0])   # thumb out: pointing is not grabbing

    def _update_transform(self, hands) -> bool:
        """Grab the artwork with both hands to move, scale and rotate it."""
        grabs = [h.pinch_point for h in hands if self._is_grab(h)]

        if len(grabs) != 2:
            if self._transform is not None:
                self.canvas.end_transform()
                self._transform = None
                self._transform_hud = None
                self.toast.show("Artwork placed")
            return False

        a, b = grabs
        if self._transform is None:
            for tid in list(self._sizing):
                self._sizing[tid] = False
            if not self.canvas.begin_transform():
                return False
            self._transform = (a.copy(), b.copy())
            self.toast.show("Grabbed - move, scale or rotate",
                            colour=config.ACCENT)
            return True

        a0, b0 = self._transform
        matrix, scale, degrees = _similarity(a0, b0, a, b)
        self.canvas.update_transform(matrix)
        self._transform_hud = (a, b, scale, degrees)
        return True

    def _interact_hand(self, hand, gesture, dt: float) -> None:
        tid = hand.tid
        tip = hand.index_tip
        prev_tip = self._prev_tip.get(tid)
        self._prev_tip[tid] = tip.copy()

        # --- pinch-to-resize -------------------------------------------------
        # Entering needs a real pinch; staying in it just needs the other
        # fingers down, so you can spread wide open to reach the big sizes.
        _, _, middle, ring, pinky = hand.fingers
        others_down = not (middle or ring or pinky)
        if self._sizing.get(tid):
            if not others_down or hand.pinch > config.PINCH_FAR * 1.1:
                self._sizing[tid] = False
        elif (others_down and hand.pinch < config.PINCH_CLICK
                and hand.reach > config.PINCH_MIN_REACH
                and hand.fingers[0]):   # same guard as classify(): thumb out
            self._sizing[tid] = True

        if self._sizing.get(tid):
            t = (hand.pinch - config.PINCH_NEAR) / (config.PINCH_FAR - config.PINCH_NEAR)
            t = float(np.clip(t, 0.0, 1.0))
            self.brush = int(config.BRUSH_MIN + t * (config.BRUSH_MAX - config.BRUSH_MIN))
            self._lift(tid)
            self._fist_hold.pop(tid, None)
            return

        # --- air tap: touch thumb to index while the cursor is up ------------
        if gesture in (Gesture.CURSOR, Gesture.PALM):
            touching = hand.pinch < config.TAP_PINCH
            if touching and not self._tapping.get(tid, False):
                for dock in (self.palette_dock, self.action_dock):
                    hit = dock.tap(tip)
                    if hit:
                        self._activate(hit)
                        break
            self._tapping[tid] = touching
        else:
            self._tapping[tid] = False

        # --- hold a fist to clear -------------------------------------------
        if gesture == Gesture.FIST:
            held = self._fist_hold.get(tid, 0.0) + dt
            self._fist_hold[tid] = held
            if held >= config.HOLD_SECONDS:
                self._fist_hold[tid] = 0.0
                self.canvas.clear()
                self.toast.show("Canvas cleared", colour=config.DANGER)
        else:
            self._fist_hold.pop(tid, None)

        # --- painting --------------------------------------------------------
        if gesture == Gesture.DRAW and not self._over_ui(tip):
            point = self._draw_point(hand, tid)

            # The fingertip is still travelling from whatever pose preceded
            # this one. Painting immediately hooks a little tail onto the
            # start of every stroke, so give the pose a couple of frames.
            settled = self._settle.get(tid, 0)
            if settled < config.STROKE_SETTLE_FRAMES:
                self._settle[tid] = settled + 1
                return

            # A tracking glitch can teleport the fingertip. Continuing the
            # stroke through that draws a streak across the artwork, so treat
            # an impossible jump as the start of a new stroke instead.
            last = self.canvas.last_point(tid)
            if last is not None and float(np.linalg.norm(point - last)) > config.MAX_STROKE_JUMP:
                self._lift(tid)

            width = self._stroke_width(hand, tid, prev_tip, dt)
            if self.erasing:
                self.canvas.erase(tid, point, config.ERASER_SIZE)
            else:
                self.canvas.stroke(tid, point, self.color, width)
        else:
            self._settle[tid] = 0
            # Drop the filter so the next stroke starts where the finger
            # actually is, instead of easing in from the last one.
            self._draw_filter.pop(tid, None)
            self._lift(tid)

    def _draw_point(self, hand, tid: int) -> np.ndarray:
        """The painting position: raw index tip through its own filter."""
        filt = self._draw_filter.get(tid)
        if filt is None:
            filt = OneEuroFilter(config.DRAW_MIN_CUTOFF, config.DRAW_BETA,
                                 config.DRAW_D_CUTOFF)
            self._draw_filter[tid] = filt
        return filt(hand.raw[INDEX_TIP], time.perf_counter())

    def _stroke_width(self, hand, tid: int, prev_tip, dt: float) -> float:
        """Brush width from movement speed and how close the hand is.

        Slow, deliberate movement lays down a fat stroke and a quick flick
        leaves a thin one, the way a real brush behaves. Hand distance acts
        like pressure: reach toward the camera and the line thickens.
        """
        if not self.pressure:
            self._width[tid] = float(self.brush)
            return float(self.brush)

        speed = 0.0
        if prev_tip is not None and dt > 1e-4:
            speed = float(np.linalg.norm(hand.index_tip - prev_tip)) / dt

        t = (speed - config.PRESSURE_SPEED_SLOW) / (
            config.PRESSURE_SPEED_FAST - config.PRESSURE_SPEED_SLOW)
        t = float(np.clip(t, 0.0, 1.0))
        speed_k = config.PRESSURE_WIDTH_SLOW + t * (
            config.PRESSURE_WIDTH_FAST - config.PRESSURE_WIDTH_SLOW)

        depth_k = float(np.clip(hand.palm_size / config.PRESSURE_DEPTH_REF,
                                config.PRESSURE_DEPTH_MIN,
                                config.PRESSURE_DEPTH_MAX))

        target = self.brush * speed_k * depth_k
        current = self._width.get(tid, target)
        width = current + (target - current) * config.PRESSURE_SMOOTHING
        self._width[tid] = width
        return float(np.clip(width, 1.5, config.BRUSH_MAX * 1.6))

    def _lift(self, tid: int) -> None:
        shape = self.canvas.lift(tid)
        if shape is not None:
            self.toast.show(f"{shape.label} snapped", colour=config.OK)

    # -------------------------------------------------------------- tools --

    def _activate(self, button_id: str) -> None:
        if button_id.startswith("color:"):
            name = button_id.split(":", 1)[1]
            self.color = dict(config.PALETTE)[name]
            self.erasing = False
            self.toast.show(f"{name.capitalize()} brush", colour=self.color)
            return

        if button_id == "eraser":
            self.erasing = not self.erasing
            self.toast.show("Eraser on" if self.erasing else "Brush on")
        elif button_id == "undo":
            ok = self.canvas.undo()
            self.toast.show("Undone" if ok else "Nothing to undo",
                            colour=config.TEXT if ok else config.TEXT_DIM)
        elif button_id == "clear":
            self.canvas.clear()
            self.toast.show("Canvas cleared", colour=config.DANGER)
        elif button_id == "save":
            self._save()
        elif button_id == "shape":
            self._toggle_beautify()
        elif button_id == "symmetry":
            self._cycle_symmetry()
        elif button_id == "skeleton":
            self.show_skeleton = not self.show_skeleton
            self.toast.show(f"Hand overlay {'on' if self.show_skeleton else 'off'}")

    def _toggle_beautify(self) -> None:
        self.canvas.beautify = not self.canvas.beautify
        self.toast.show(
            "Shape snapping on - draw a circle, box, triangle or line"
            if self.canvas.beautify else "Shape snapping off",
            seconds=2.2, colour=config.OK if self.canvas.beautify else config.TEXT)

    def _cycle_symmetry(self) -> None:
        self._sym_index = (self._sym_index + 1) % len(config.SYMMETRY_MODES)
        order = config.SYMMETRY_MODES[self._sym_index]
        self.canvas.symmetry = order
        for b in self.action_dock.buttons:
            if b.id == "symmetry":
                b.label = f"SYM x{order}" if order > 1 else "SYM"
        self.toast.show("Symmetry off" if order == 1 else f"{order}-fold symmetry",
                        colour=config.ACCENT_ALT)

    def _toggle_pressure(self) -> None:
        self.pressure = not self.pressure
        self.toast.show(f"Pressure {'on' if self.pressure else 'off'}")

    def _toggle_focus(self) -> None:
        self.skeleton.focus = not self.skeleton.focus
        self.toast.show("Index focus on" if self.skeleton.focus
                        else "Full hand overlay")

    def _toggle_smoothing(self) -> None:
        self.canvas.smooth = not self.canvas.smooth
        self.toast.show(f"Curve smoothing {'on' if self.canvas.smooth else 'off'}")

    def _save(self, frame: np.ndarray | None = None) -> None:
        if self.canvas.empty:
            self.toast.show("Nothing to save yet", colour=config.TEXT_DIM)
            return
        paths = self.canvas.save(frame)
        self.toast.show(f"Saved to {os.path.dirname(paths[0]) or '.'}/",
                        seconds=2.4, colour=config.OK)

    # ------------------------------------------------------------- render --

    def _render(self, frame, hands, gestures: dict) -> np.ndarray:
        hud.draw_symmetry_guides(frame, self.canvas.symmetry)
        frame = self.canvas.composite(frame)

        # Neon elements go on their own layer so they can bloom together.
        # Skipped entirely with no hands on screen - bloom is two full-frame
        # passes and there would be nothing on the layer to glow.
        if self.show_skeleton and hands:
            glow = self._glow
            if glow is None or glow.shape != frame.shape:
                glow = self._glow = np.zeros_like(frame)
            elif self._glow_box is not None:
                # Only the region drawn last frame can be dirty.
                gx0, gy0, gx1, gy1 = self._glow_box
                glow[gy0:gy1, gx0:gx1] = 0
            else:
                glow[:] = 0

            self.skeleton.draw(glow, hands, gestures)
            self._glow_box = self._glow_region(hands)
            frame = theme.bloom(frame, glow, box=self._glow_box)

        state = {
            "color": self.color,
            "erasing": self.erasing,
            "toggles": {
                "skeleton": self.show_skeleton,
                "shape": self.canvas.beautify,
                "symmetry": self.canvas.symmetry > 1,
            },
            "enabled": {"undo": self.canvas.can_undo},
        }
        self.palette_dock.draw(frame, state)
        self.action_dock.draw(frame, state)

        self._render_hand_ui(frame, hands, gestures)

        if self._transform_hud is not None and self._transform is not None:
            a, b, scale, degrees = self._transform_hud
            hud.draw_transform(frame, a, b, scale, degrees)

        hud.draw_status(frame, fps=self._fps, hands=hands, gestures=gestures,
                        brush=self.brush, erasing=self.erasing, colour=self.color,
                        symmetry=self.canvas.symmetry, beautify=self.canvas.beautify,
                        pressure=self.pressure, focus=self.skeleton.focus)
        self.toast.draw(frame, config.HEIGHT - 190)

        if self.show_debug:
            hud.draw_diagnostics(frame, {
                "camera_fps": self.camera.rate,
                "backend": f"{self.camera.backend} {self.camera.measured_fps:.0f}fps",
                "track_fps": self.worker.rate if self.worker else 0.0,
                "track_ms": self.worker.track_ms if self.worker else 0.0,
                "render_ms": self._render_ms,
                "fps": self._fps,
            })
        if self.show_help:
            hud.draw_help(frame)
        return frame

    def _glow_region(self, hands) -> tuple:
        """Bounding box of everything the skeleton just drew, padded.

        Computed after drawing so it includes the motion trails, which reach
        well beyond the hand itself when you move quickly.
        """
        xs0 = ys0 = float("inf")
        xs1 = ys1 = float("-inf")
        for hand in hands:
            p = hand.pts
            xs0 = min(xs0, float(p[:, 0].min()))
            ys0 = min(ys0, float(p[:, 1].min()))
            xs1 = max(xs1, float(p[:, 0].max()))
            ys1 = max(ys1, float(p[:, 1].max()))

        trail = self.skeleton.trail_bounds()
        if trail is not None:
            xs0, ys0 = min(xs0, trail[0]), min(ys0, trail[1])
            xs1, ys1 = max(xs1, trail[2]), max(ys1, trail[3])

        pad = 80
        return (max(0, int(xs0) - pad), max(0, int(ys0) - pad),
                min(config.WIDTH, int(xs1) + pad),
                min(config.HEIGHT, int(ys1) + pad))

    def _render_hand_ui(self, frame, hands, gestures: dict) -> None:
        for hand in hands:
            gesture = gestures.get(hand.tid, Gesture.IDLE)
            hc = config.HAND_COLORS[hand.tid % len(config.HAND_COLORS)]

            if self._transform is not None:
                continue

            if self._sizing.get(hand.tid):
                hud.draw_size_gauge(frame, hand.pinch_point, self.brush,
                                    (255, 255, 255) if self.erasing else self.color)
                continue

            if gesture in (Gesture.CURSOR, Gesture.PALM):
                progress = 0.0
                for dock in (self.palette_dock, self.action_dock):
                    _, p = dock.hovered_progress([hand.index_tip])
                    progress = max(progress, p)
                hud.draw_cursor(frame, hand.index_tip, hc, progress,
                                armed=self._tapping.get(hand.tid, False))

            elif gesture == Gesture.DRAW and not self._over_ui(hand.index_tip):
                hud.draw_brush_preview(frame, hand.index_tip,
                                       self._width.get(hand.tid, self.brush),
                                       self.color, self.erasing)

            elif gesture == Gesture.FIST:
                held = self._fist_hold.get(hand.tid, 0.0)
                if held > 0.05:
                    theme.progress_ring(frame, hand.palm_center, 40,
                                        held / config.HOLD_SECONDS,
                                        config.DANGER, 5)
                    theme.text(frame, "CLEAR", hand.palm_center + np.array([0, 62]),
                               0.5, config.DANGER, 1, center=True)

    # ---------------------------------------------------------------- keys --

    def _handle_key(self, key: int, frame: np.ndarray) -> bool:
        if key in (255, -1):
            return True
        ch = chr(key) if 32 <= key < 127 else ""

        if key == 27 or ch in "qQ":
            return False
        if ch in "hH":
            self.show_help = not self.show_help
        elif ch in "zZ":
            self._activate("undo")
        elif ch in "cC":
            self._activate("clear")
        elif ch in "eE":
            self._activate("eraser")
        elif ch in "kK":
            self._activate("skeleton")
        elif ch in "bB":
            self._toggle_beautify()
        elif ch in "mM":
            self._cycle_symmetry()
        elif ch in "pP":
            self._toggle_pressure()
        elif ch in "iI":
            self._toggle_focus()
        elif ch in "gG":
            self._toggle_smoothing()
        elif ch in "dD":
            self.show_debug = not self.show_debug
        elif ch in "sS":
            self._save(frame)
        elif ch == "\t":
            self._toggle_fullscreen()
        elif ch in "[]":
            step = -2 if ch == "[" else 2
            self.brush = int(np.clip(self.brush + step, config.BRUSH_MIN,
                                     config.BRUSH_MAX))
        return True

    def _toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        cv2.setWindowProperty(
            WINDOW, cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)

    # --------------------------------------------------------------- close --

    def close(self) -> None:
        if self.worker is not None:
            self.worker.stop()   # must stop before the detector it uses closes
            self.worker = None
        self.camera.release()
        self.hands.close()
        cv2.destroyAllWindows()


def _similarity(a0, b0, a1, b1) -> tuple:
    """Affine matrix taking the grab pair (a0, b0) onto (a1, b1).

    Two points define a translation, a uniform scale and a rotation - exactly
    the degrees of freedom you get from grabbing something with both hands.
    """
    v0, v1 = b0 - a0, b1 - a1
    l0 = float(np.linalg.norm(v0))
    l1 = float(np.linalg.norm(v1))

    scale = 1.0
    if l0 > config.TRANSFORM_MIN_SPAN and l1 > config.TRANSFORM_MIN_SPAN:
        scale = l1 / l0
    scale = float(np.clip(scale, 0.2, 6.0))

    theta = math.atan2(v1[1], v1[0]) - math.atan2(v0[1], v0[0])
    cos = scale * math.cos(theta)
    sin = scale * math.sin(theta)

    m0 = (a0 + b0) * 0.5
    m1 = (a1 + b1) * 0.5
    tx = m1[0] - (cos * m0[0] - sin * m0[1])
    ty = m1[1] - (sin * m0[0] + cos * m0[1])

    matrix = np.array([[cos, -sin, tx], [sin, cos, ty]], dtype=np.float32)
    return matrix, scale, math.degrees(theta)


def _check_models() -> bool:
    if os.path.exists(config.HAND_MODEL):
        return True
    print(f"Missing model file: {config.HAND_MODEL}")
    print("Run:  python tools/download_models.py")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=config.CAM_INDEX,
                        help="webcam index (default: %(default)s)")
    args = parser.parse_args()

    if not _check_models():
        return 1

    try:
        ARPaintApp(cam_index=args.camera).run()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
