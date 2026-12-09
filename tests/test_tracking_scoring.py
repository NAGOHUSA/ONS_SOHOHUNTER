import numpy as np
import pytest

from hunter.config import HunterConfig, TrackParams
from hunter.detect import Detections
from hunter.scoring import score_features, tier
from hunter.tracking import Track, fit_motion, link_tracks, same_path


def _dets(points):
    a = np.array(points, float).reshape(-1, 2)
    n = len(a)
    return Detections(a[:, 0], a[:, 1], np.full(n, 8.0), np.full(n, 50.0), np.ones(n), np.full(n, 0.8))


def test_fit_linear_exact():
    t = np.arange(6) * 0.2
    model, cx, cy, t_ref, rms, _ = fit_motion(t, 100 + 10 * t, 50 - 4 * t)
    assert model == "linear" and rms < 1e-9
    assert cx[1] == pytest.approx(10.0) and cy[1] == pytest.approx(-4.0)


def test_fit_switches_to_quadratic_when_accelerating():
    t = np.arange(8) * 0.2
    model, cx, cy, *_ = fit_motion(t, 100 + 10 * t + 6 * t * t, 50 + 0 * t)
    assert model == "quadratic" and cx[2] == pytest.approx(6.0, rel=1e-6)


def test_quadratic_not_used_on_short_tracks():
    t = np.arange(5) * 0.2
    assert fit_motion(t, 100 + 10 * t + 6 * t * t, 50 + 0 * t)[0] == "linear"


def _link(frames, hours, **kw):
    p = TrackParams(**kw)
    return link_tracks(frames, np.asarray(hours, float), p, 0.5, lambda x, y: np.full(np.shape(x), 40.0),
                       lambda f, x, y: True)


def test_links_a_mover_through_noise_and_a_missed_frame():
    rng = np.random.default_rng(0)
    hours = np.arange(8) * 0.2
    frames = []
    for k, h in enumerate(hours):
        pts = rng.uniform(0, 400, (60, 2)).tolist()
        if k != 3:                                             # one missed detection
            pts.append([50 + 20 * h + rng.normal(0, 0.2), 200 - 8 * h + rng.normal(0, 0.2)])
        frames.append(_dets(pts))
    tracks, stats = _link(frames, hours)
    best = max(tracks, key=len)
    assert len(best) == 7
    vx, vy = best.velocity(best.t_ref)
    assert float(vx) == pytest.approx(20.0, abs=0.5) and float(vy) == pytest.approx(-8.0, abs=0.5)
    assert stats["n_seed_pairs"] > 0


def test_pure_noise_gives_no_long_tracks():
    rng = np.random.default_rng(1)
    hours = np.arange(10) * 0.2
    frames = [_dets(rng.uniform(0, 600, (150, 2))) for _ in hours]
    tracks, _ = _link(frames, hours)
    assert all(len(t) <= 5 for t in tracks)


def test_track_stops_after_too_many_misses():
    hours = np.arange(10) * 0.2
    frames = [_dets([[10 + 30 * h, 10]]) if k < 4 or k > 7 else _dets(np.zeros((0, 2))) for k, h in enumerate(hours)]
    tracks, _ = _link(frames, hours, max_misses=2)
    assert tracks and max(len(t) for t in tracks) == 4          # 4 frames gap > max_misses: not bridged


def test_invalid_frames_do_not_count_as_misses():
    hours = np.arange(10) * 0.2
    frames = [_dets([[10 + 30 * h, 10]]) if k < 4 or k > 7 else _dets(np.zeros((0, 2))) for k, h in enumerate(hours)]
    p = TrackParams(max_misses=2)
    tracks, _ = link_tracks(frames, hours, p, 0.5, lambda x, y: np.full(np.shape(x), 40.0),
                            lambda f, x, y: not (4 <= f <= 7))  # those frames have no data there
    assert max(len(t) for t in tracks) == 6


def test_stationary_points_are_not_tracks():
    hours = np.arange(8) * 0.2
    tracks, _ = _link([_dets([[100, 100]]) for _ in hours], hours)
    assert tracks == []


def test_same_path_merges_duplicates():
    def mk(x0):
        t = np.arange(6) * 0.2
        x, y = x0 + 10 * t, 50 + 0 * t
        m, cx, cy, tr, rms, r1 = fit_motion(t, x, y)
        return Track(np.arange(6), np.arange(6), t, x, y, *(np.ones(6),) * 4, m, cx, cy, tr, rms, r1, 1.6)
    assert same_path(mk(100.0), mk(101.0), 3.0)
    assert not same_path(mk(100.0), mk(110.0), 3.0)


BASE = dict(n=8, coverage=0.9, rms=0.4, forced_n=3, forced_z=5.0, pad_n=2, pad_z=3.0, median_snr=7.0,
            expected_chance=1e-4, speed_ratio=0.5, speed_jitter=0.1, conc=0.78, streak_frac=0.0, quality=1.0,
            radial_cos=0.2, sunward=True, sidereal_sep_sigma=20.0, kepler_ratio=0.5, model="linear")


def _score(**kw):
    return score_features({**BASE, **kw}, HunterConfig())


def test_good_track_is_strong():
    s, breakdown, flags = _score()
    assert tier(s, HunterConfig()) == "strong" and not flags
    assert sum(breakdown.values()) == pytest.approx(s, abs=0.5)


@pytest.mark.parametrize("worse", [dict(n=4), dict(rms=1.5), dict(forced_z=0.0), dict(conc=0.5), dict(expected_chance=5.0),
                                   dict(speed_ratio=1.6), dict(streak_frac=0.8), dict(quality=0.3),
                                   dict(radial_cos=0.99, sunward=False), dict(kepler_ratio=0.05), dict(sidereal_sep_sigma=1.0)])
def test_each_weakness_lowers_the_score(worse):
    assert _score(**worse)[0] < _score()[0] - 2.0


def test_flags_explain_penalties():
    assert "radial_outflow" in _score(radial_cos=0.99, sunward=False)[2]
    assert "no_signal_between_detections" in _score(forced_z=0.2)[2]
    assert "faster_than_escape_speed" in _score(speed_ratio=1.5)[2]
    assert "diffuse" in _score(conc=0.5)[2]
    assert "chance_alignment_likely" in _score(expected_chance=3.0)[2]
    assert "slower_than_freefall" in _score(kepler_ratio=0.05)[2]


def test_score_bounded():
    assert 0.0 <= _score(n=40, median_snr=60.0)[0] <= 100.0
    assert _score(n=4, rms=3.0, forced_z=-3, conc=0.3, expected_chance=1e4, quality=0.1)[0] < 35.0
