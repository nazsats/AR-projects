"""Signal smoothing.

The One Euro filter is the reason the strokes look hand-drawn instead of
jittery: it smooths hard when the hand is nearly still (where jitter is most
visible) and backs off when the hand moves fast (where lag is most visible).

Reference: Casiez, Roussel, Vogel - "1 Euro Filter" (CHI 2012).
"""

import math

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Adaptive low-pass filter over a scalar or a numpy array.

    The same instance keeps filtering whatever shape it saw first, so one
    filter can smooth an entire (21, 2) landmark array at once.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0,
                 d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x, t: float):
        x = np.asarray(x, dtype=np.float32)

        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = np.zeros_like(x)
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 0.0:
            dt = 1e-3
        self._t_prev = t

        # Filtered derivative.
        dx = (x - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        # Speed-dependent cutoff: fast movement -> higher cutoff -> less lag.
        speed = np.abs(dx_hat)
        cutoff = self.min_cutoff + self.beta * speed
        a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)

        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat


class EMA:
    """Plain exponential moving average, for values that don't need One Euro."""

    def __init__(self, alpha: float = 0.2, initial=None):
        self.alpha = alpha
        self.value = initial

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32) if not np.isscalar(x) else float(x)
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
