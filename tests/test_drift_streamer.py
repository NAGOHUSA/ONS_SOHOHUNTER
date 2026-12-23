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


def test_known_orientation_overrules_bad_pixel_lines():
    """2026-12-22, CCOR-1: residue of a re-pointing "moved" at right angles to the stars and won the vote."""
    rng = np.random.default_rng(5)
    hours = np.arange(30) * 0.25
    stars = rng.uniform(100, 900, size=(25, 2))
    junk = rng.uniform(100, 900, size=(150, 2))
    dets = [_frame(np.vstack([stars + np.array([3.9, 0.07]) * t, junk + np.array([0.0, -2.9]) * t])) for t in hours]
    res = estimate_drift(dets, hours, (3.94, 0.07), DriftParams(), oriented=True)
    assert abs(res.vx - 3.9) < 0.6 and abs(res.vy) < 0.6


def test_frames_of_another_pointing_are_left_out(tmp_path):
    import json

    from hunter.config import INSTRUMENTS
    from hunter.preprocess import steady_frames
    paths = []
    for i in range(32):
        c = [469.3, 582.4] if i < 11 else [501.35, 474.05] if i < 29 else [481.9, 582.5]
        p = tmp_path / f"f{i:02d}.npz"
        p.with_suffix(".json").write_text(json.dumps({"sun_center": c}))
        paths.append(p)
    assert steady_frames(paths, INSTRUMENTS["CCOR1"]) == list(range(11, 29))
    assert steady_frames(paths[:11], INSTRUMENTS["CCOR1"]) == list(range(11))
    assert steady_frames(paths, INSTRUMENTS["C3"]) == list(range(32))
