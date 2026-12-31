import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hunter import twocam as T
from hunter.timeutil import iso

T0 = datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc)
A = {"plate_scale": 38.6641, "sun_center": (501.1, 474.3), "roll_deg": -4.6, "radial": None, "rsun_arcsec": 975.0, "observer_hae_au": (-0.1700, 0.9680, 0.0001)}
B = {"plate_scale": 48.5468, "sun_center": (502.6, 492.7), "roll_deg": -0.28, "radial": None, "rsun_arcsec": 984.0, "observer_hae_au": (-0.1680, 0.9590, 0.0010)}
POS = [{"t": iso(T0 + timedelta(minutes=15 * k)), "x": 300.0 + 2 * k, "y": 700.0 - 4 * k} for k in range(12)]


def test_a_position_survives_the_trip_there_and_back():
    x, y = np.array([300.0, 420.0, 700.0]), np.array([700.0, 300.0, 610.0])
    go = lambda x, y, g, h, d: T.carry_over(x, y, T.camera(g), g["observer_hae_au"], T.camera(h), h["observer_hae_au"], d)
    bx, by = go(x, y, A, B, 0.0)
    assert np.hypot(bx - x, by - y).min() > 5                            # the cameras differ in scale and roll
    ax, ay = go(bx, by, B, A, 0.0)
    assert np.allclose(ax, x, atol=0.3) and np.allclose(ay, y, atol=0.3)
    dx, dy = go(x, y, A, B, 24.0)
    assert np.hypot(dx - bx, dy - by).max() < 1.0                        # depth hardly matters


def sky(g, xi, eta, rng):
    img = rng.normal(100, 1, (960, 1024)).astype(np.float32)
    x, y = T.camera(g).offsets_to_pixel(xi, eta)
    yy, xx = np.mgrid[-3:4, -3:4]
    for a, b in zip(x, y - 32):
        i, j = int(round(a)), int(round(b))
        if 20 < i < 1004 and 20 < j < 940:
            img[j - 3:j + 4, i - 3:i + 4] += 60 * np.exp(-((xx - a + i) ** 2 + (yy - b + j) ** 2) / 1.6)
    return img


def test_stars_give_the_pointing_error_between_the_cameras():
    rng = np.random.default_rng(1)
    bx, by = rng.uniform(40, 980, 150), rng.uniform(60, 960, 150)
    ax, ay = T.carry_over(bx, by, T.camera(B), B["observer_hae_au"], T.camera(A), A["observer_hae_au"], T.FAR)
    a, b = sky(A, *T.camera(A).pixel_to_offsets(ax, ay), rng), sky(B, *T.camera(B).pixel_to_offsets(bx, by), rng)
    off = {**B, "sun_center": (B["sun_center"][0] - 2.5, B["sun_center"][1] + 1.5)}        # the header is wrong by this much
    shift, n = T.star_shift([(a, A, b, off)])
    assert n > 40 and shift == pytest.approx((2.5, -1.5), abs=0.25)
    assert T.star_shift([(a, A, sky(B, *T.camera(B).pixel_to_offsets(rng.uniform(40, 980, 150), rng.uniform(60, 960, 150)), rng), B)])[0] is None


def cuts(level=0.0, part=slice(None), n=14, seed=5):
    w = 2 * T.SIDE + 11
    v = np.random.default_rng(seed).normal(0, 1, (n, w, w)).astype(np.float32)
    v[part, w // 2, w // 2 + 1] += level
    return np.clip(v, -4, 4), np.ones(v.shape, bool), np.zeros(v.shape, bool)


def test_a_comet_is_seen_also_when_it_shines_for_half_the_time():
    assert T.seen(T.judge(*cuts(2.5))) and T.seen(T.judge(*cuts(3.0, slice(7, 14))))
    assert not T.seen(T.judge(*cuts()))


def test_noise_is_hardly_ever_seen():
    assert sum(T.seen(T.judge(*cuts(seed=s))) for s in range(60)) <= 2      # smoothed like real frames: 2 of 1,000 (2026-12-31)


def test_one_cosmic_ray_is_not_a_comet():
    v, ok, hit = cuts()
    m = v.shape[1] // 2
    v[3, m, m], v[8, m, m], hit[3, m, m], hit[8, m, m] = 4, 4, True, True
    assert not T.seen(T.judge(v, ok, hit))


def test_behind_the_occulter_says_nothing():
    v, ok, hit = cuts(3.0)
    ok[:, 20:80, 20:80] = False
    assert T.judge(v, ok, hit)["usable"] is False


def entry(**kw):
    return {"id": "CCOR1-1", "instrument": "CCOR1", "class": "candidate", "method": "stacked", "look": False, "early": 2, "why": ["too weak"], **kw}


@pytest.mark.parametrize("better, state", [(0, "seen"), (7, "not_seen")])
def test_it_can_only_speak_for_a_find(monkeypatch, cfg, tmp_path, better, state):
    calls = []
    monkeypatch.setattr(T, "look", lambda *a: calls.append(1) or {"frames": 12, "usable": True, "sigma": 4.5, "paths": 201, "beside": 4.3, "better": better})
    for look in (False, True, True):
        e = entry(look=look, why=[] if look else ["too weak"])
        T.second_look(tmp_path, [e], {"CCOR1-1": POS}, None, None, cfg, T0 + timedelta(hours=4))
        assert e["second"]["state"] == state and e["look"] == (look or state == "seen")
        assert e["why"] == ([] if e["look"] else ["too weak"])
    assert len(calls) == 1 and json.loads((tmp_path / "second_camera.json").read_text())["checks"]["CCOR1-1"]["state"] == state


def test_closed_reported_old_and_other_cameras_are_left_alone(monkeypatch, cfg, tmp_path):
    monkeypatch.setattr(T, "look", lambda *a: pytest.fail("should not be looked at"))
    es = [entry(cleared=True), entry(**{"class": "reported"}), entry(instrument="C2"), entry(method=None)]
    T.second_look(tmp_path, es, {"CCOR1-1": POS}, None, None, cfg, T0 + timedelta(hours=4))
    T.second_look(tmp_path, [entry()], {"CCOR1-1": POS}, None, None, cfg, T0 + timedelta(hours=40))
    assert not any("second" in e for e in es)


def test_trouble_with_the_frames_changes_nothing(monkeypatch, cfg, tmp_path):
    def broken(*a):
        raise OSError("no frames")
    monkeypatch.setattr(T, "look", broken)
    e = entry()
    T.second_look(tmp_path, [e], {"CCOR1-1": POS}, None, None, cfg, T0 + timedelta(hours=4))
    assert not e["look"] and e["second"] == {"camera": "CCOR2", "state": "no_view"}
