"""Regression: a bright, slowly evolving streamer must not void the star-drift measurement.

On 2026-12-12 a C2 streamer produced many near-stationary detection pairs; the mode search
picked zero velocity and the drift went unmeasured for every C2 window that day."""
import numpy as np

from hunter.config import DriftParams
from hunter.detect import Detections
from hunter.drift import estimate_drift


def _frame(xy: np.ndarray) -> Detections:
    n = len(xy)
    return Detections(xy[:, 0].copy(), xy[:, 1].copy(), np.full(n, 20.0), np.ones(n), np.ones(n), np.ones(n))


def test_stationary_clutter_does_not_hide_star_drift():
    rng = np.random.default_rng(3)
    v = np.array([12.8, 0.0])                       # px/h, C2-like
    hours = np.arange(30) * 0.2
    stars = rng.uniform(100, 900, size=(25, 2))
    blob = np.array([640.0, 680.0]) + rng.normal(0, 40, size=(120, 2))   # streamer knots, barely moving
    dets = []
    for t in hours:
        jitter = rng.normal(0, 0.3, size=blob.shape)
        dets.append(_frame(np.vstack([stars + v * t, blob + jitter])))
    res = estimate_drift(dets, hours, (12.8, 0.0), DriftParams())
    assert res.measured
    assert abs(res.vx - 12.8) < 0.6 and abs(res.vy) < 0.6
