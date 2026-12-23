"""Tracks built on fixed structure (reused pixels) or along the edge of usable sky are marked down."""
from types import SimpleNamespace

import numpy as np

from hunter.config import HunterConfig
from hunter.detect import Detections
from hunter.scoring import edge_fraction, score_features, spot_reuse
from hunter.tracking import Track


def _track(xs, ys, frames, hours):
    xs, ys, frames = np.array(xs, float), np.array(ys, float), np.array(frames)
    t = hours[frames]
    cx = np.polyfit(t - t[0], xs, 1)[::-1]
    cy = np.polyfit(t - t[0], ys, 1)[::-1]
    z = np.zeros(len(xs))
    return Track(frames, z.astype(int), t, xs, ys, z + 8, z + 100, z + 1, z + 0.8, "linear",
                 np.array([cx[0], cx[1], 0.0]), np.array([cy[0], cy[1], 0.0]), float(t[0]), 0.3, 0.3, 2.0)


def _dets(points):
    x = np.array([p[0] for p in points], float)
    y = np.array([p[1] for p in points], float)
    one = np.ones(len(points))
    return Detections(x, y, one * 8, one * 100, one, one * 0.8)


def _stack(n=10, size=200):
    fov = np.zeros((size, size), bool)
    fov[20:180, 20:180] = True
    return SimpleNamespace(hours=np.arange(n) * 0.25, extra={}, fov=fov)


def test_a_mover_reuses_nothing_but_a_track_on_fixed_spots_does():
    st = _stack()
    comet = _track([50 + 4 * k for k in range(6)], [60] * 6, list(range(6)), st.hours)
    # every frame also holds detections on two fixed spots that a noise track links
    spots = [(120.0, 100.0), (126.0, 100.0)]
    pool = [_dets([(50 + 4 * f, 60.0)] + spots if f < 6 else spots) for f in range(10)]
    noise = _track([120, 121.5, 123, 124.5, 126], [100] * 5, [2, 3, 4, 5, 6], st.hours)
    assert spot_reuse(comet, st, pool) == 0.0
    assert spot_reuse(noise, st, pool) >= 0.4


def test_edge_fraction():
    st = _stack()
    edge = _track([21, 21.5, 22, 22.5], [50, 60, 70, 80], [0, 1, 2, 3], st.hours)
    inner = _track([90, 92, 94, 96], [90, 90, 90, 90], [0, 1, 2, 3], st.hours)
    assert edge_fraction(edge, st) == 1.0 and edge_fraction(inner, st) == 0.0


def test_score_penalty():
    cfg = HunterConfig()
    f = dict(n=8, coverage=1.0, rms=0.3, forced_n=0, forced_z=0.0, pad_z=3.0, median_snr=9.0, expected_chance=1e-6,
             speed_ratio=0.5, speed_jitter=0.1, conc=0.78, streak_frac=0.0, quality=1.0, radial_cos=0.0, sunward=True,
             kepler_ratio=0.5, sidereal_sep_sigma=10.0, model="linear", reuse_frac=0.0, edge_frac=0.0)
    clean, _, flags = score_features(f, cfg)
    assert clean >= cfg.score.strong and not flags
    for key, flag in (("reuse_frac", "reused_spots"), ("edge_frac", "hugs_mask_edge")):
        s, _, fl = score_features({**f, key: 0.8}, cfg)
        assert flag in fl and s < cfg.score.strong
