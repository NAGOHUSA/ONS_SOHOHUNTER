import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from hunter import joint as J
from hunter.followup import follow_up
from hunter.triage import triage
from hunter.twocam import camera, second_look
from hunter.config import HunterConfig
from hunter.timeutil import iso

T0 = datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc)
A = {"plate_scale": 38.6641, "sun_center": (501.1, 474.3), "roll_deg": -4.6, "radial": None, "rsun_arcsec": 975.0, "observer_hae_au": (-0.1700, 0.9680, 0.0001)}
B = {"plate_scale": 48.5468, "sun_center": (502.6, 492.7), "roll_deg": -0.28, "radial": None, "rsun_arcsec": 984.0, "observer_hae_au": (-0.1680, 0.9590, 0.0010)}
SHAPE = (1920, 2048)


def still(dx=0.0, dy=0.0):
    p = J.Pointing(np.zeros((12, 2)), (2048, 1920), 0.0, 1.0, 999, 0.1)
    p.coef[0] = dx, dy
    return p


def test_the_turn_lands_where_the_headers_say():
    at, err = J.turn(A, B, still(), 0.0, (0, 32), (0, 32), SHAPE)
    assert err < 0.05
    for xb, yb in ((300.0, 700.0), (620.0, 250.0)):
        ax, ay = J.carry_over(xb, yb, camera(B), B["observer_hae_au"], camera(A), A["observer_hae_au"])
        row, col = at[:, round((yb - 32) * 2), round(xb * 2)]                   # half a pixel of rounding is allowed for
        assert abs((col - 0.5) / 2 - ax[0]) < 0.5 and abs((row - 0.5) / 2 + 32 - ay[0]) < 0.5


def test_pointing_is_read_from_the_stars():
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[-4:5, -4:5]

    def sky(places):
        img = rng.normal(100, 1, SHAPE).astype(np.float32)
        for x, y in places:
            i, j = int(round(x)), int(round(y))
            if 20 < i < 2028 and 20 < j < 1900:
                img[j - 4:j + 5, i - 4:i + 5] += 60 * np.exp(-((xx - x + i) ** 2 + (yy - y + j) ** 2) / 2.5)
        return img

    a = np.column_stack([rng.uniform(300, 1700, 350), rng.uniform(300, 1600, 350)])
    bx, by = J.carry_over((a[:, 0] - 0.5) / 2, (a[:, 1] - 0.5) / 2 + 32, camera(A), A["observer_hae_au"], camera(B), B["observer_hae_au"], J.FAR)
    b = np.column_stack([bx * 2 + 0.5 + 3.4, (by - 32) * 2 + 0.5 - 2.1])
    p = J.pointing([(t, sky(a), A, sky(b), B) for t in (0.0, 4.0)])
    dx, dy = p(np.array([900.0]), np.array([900.0]), 2.0)
    assert p.stars > 400 and abs(dx[0] - 3.4) < 0.15 and abs(dy[0] + 2.1) < 0.15
    assert J.pointing([(0.0, rng.normal(0, 1, SHAPE).astype(np.float32), A, rng.normal(0, 1, SHAPE).astype(np.float32), B)]) is None


def test_together_gains_root_two_and_one_camera_alone_stays():
    a, b = np.full((3, 3), 2.0), np.full((3, 3), 2.0)
    wa, wb = np.ones((3, 3)), np.ones((3, 3))
    wa[0], wb[2] = 0, 0
    z, w = J.merge(a, wa, b, wb, 4.0)
    assert np.allclose(z[1], 2 * np.sqrt(2)) and np.allclose(z[[0, 2]], 2.0) and w.all()


def test_both_cameras_have_to_carry_it():
    assert J.agree([3.0, 4.0]) and not J.agree([6.5, 2.9]) and not J.agree([7.5, None])


def test_every_second_run():
    now = T0 + timedelta(hours=5)
    assert J.due({}, now) and J.due({"at": iso(now - timedelta(minutes=40))}, now) and not J.due({"at": iso(now - timedelta(minutes=20))}, now)


def entry(**k):
    return {"id": "CCOR2-20261215-0100-0300-0700", "instrument": "CCOR2", "class": "candidate", "tier": "strong", "method": "stacked", "flags": [], "why": [], **k}


def test_it_waits_for_a_later_scan_then_counts():
    j = {"shares": [4.1, 5.0], "confirmed": False}
    assert not triage(entry(joint=j, tier="possible", flags=["two_cameras", "unconfirmed"]), None)["look"]
    assert triage(entry(joint=j, flags=["two_cameras"]), None)["look"]


def test_single_camera_checks_leave_it_alone(tmp_path):
    """The other camera's light is already in the sum: 'the other camera shows it too' would prove nothing."""
    pos = [{"t": iso(T0 + timedelta(minutes=15 * k)), "x": 300.0 + 2 * k, "y": 700.0 - 4 * k} for k in range(12)]
    boom = lambda *a: (_ for _ in ()).throw(AssertionError("must not be asked"))
    now = T0 + timedelta(hours=4)
    for look in (True, False):
        e = entry(joint={"shares": [4.0, 5.0], "confirmed": look}, look=look)
        second_look(tmp_path, [e], {e["id"]: pos}, boom, boom, HunterConfig(), now)
        follow_up(tmp_path, [e], {e["id"]: pos}, boom, HunterConfig(), now)
        assert e["look"] is look and "second" not in e and "followup" not in e
    assert json.loads((tmp_path / "second_camera.json").read_text())["checks"] == {}


def test_a_find_is_confirmed_only_an_hour_later():
    from dataclasses import replace
    from hunter.config import for_instrument
    from hunter.stacksearch import StackHit, update_watch
    p = replace(for_instrument(HunterConfig(), "CCOR2").stacked, watch_sigma=J.WATCH_SIGMA, watch_best_sigma=J.MIN_SIGMA, confirm_min=J.CONFIRM_MIN, any_confirm_min=J.CONFIRM_MIN)

    def run(end, old):
        times = [T0 + timedelta(minutes=15 * k) for k in range(end - 16, end + 1)]
        k = np.arange(end - 16, end + 1, dtype=float)
        h = StackHit(7.3, 7.3, 300 + 2 * k, 700 - 4 * k, np.arange(17), 8.0, -16.0, "", 0.0, (), 1.0, 0.1, free=True)
        watch, _ = update_watch(old, [h], SimpleNamespace(times=times), p)
        return h.confirmed, watch

    first, w = run(16, [])
    soon, w = run(18, w)
    later, w = run(20, w)
    assert (first, soon, later) == (False, False, True)
