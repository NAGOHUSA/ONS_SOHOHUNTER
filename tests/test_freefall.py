"""Faint comets of no known family: any path the Sun's gravity allows, on frames with the stars taken out."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as N

import numpy as np

from hunter import freefall as FF
from hunter.config import HunterConfig, for_instrument

P = replace(for_instrument(HunterConfig(), "CCOR2").stacked, any_min_sigma=6.5, any_step=0.5, any_mask=())
HOURS = np.arange(17) * 0.25
T0 = datetime(2026, 12, 14, 10, tzinfo=timezone.utc)
STACK = N(hours=HOURS, times=[T0 + timedelta(hours=float(h)) for h in HOURS])
SUN, RSUN, DRIFT = (150.0, -60.0), 20.28, (3.13, 0.0)


def sky(amp=0.0, back=False, stars=0.0, seed=1):
    """300x300 full-size pixels of noise; a comet of no family falling towards the Sun above, ``amp`` sigma a frame."""
    rng = np.random.default_rng(seed)
    cube = rng.normal(0, 1, (17, 300, 300)).astype(np.float32)
    yy, xx = np.mgrid[0:300, 0:300]
    dot = lambda x, y, a: a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.3 ** 2)).astype(np.float32)      # noqa: E731
    dt = (HOURS - 2.0) * (-1 if back else 1)
    x, y = 90 + 14.0 * dt, 190 - 18.0 * dt
    for k in range(17):
        cube[k] += dot(x[k], y[k], amp)
        for sx, sy in ((40, 60), (100, 220), (170, 120), (10, 150)):
            cube[k] += dot(sx + 2 * DRIFT[0] * HOURS[k], sy, stars)
    return cube, np.ones_like(cube), x, y


def search(cube, wt):
    return FF.freefall_search(cube, wt, STACK, (0.0, 0.0), SUN, RSUN, DRIFT, P)


def test_a_comet_of_no_family_is_found():
    cube, wt, x, y = sky(amp=2.6)
    res = search(cube, wt)
    top = res["hits"][0]
    assert top.free and top.s >= res["threshold"]
    assert np.median(np.hypot(2 * top.x + 0.5 - x, 2 * top.y + 0.5 - y)) < 3.0


def test_nothing_in_noise_and_nothing_flying_outwards():
    for args in ({}, {"amp": 2.6, "back": True}):
        res = search(*sky(**args)[:2])
        assert not [h for h in res["hits"] if h.s >= res["threshold"]], args


def test_stars_are_taken_out_and_the_comet_stays():
    cube, wt, x, y = sky(amp=2.6, stars=1.4)
    FF.remove_stars(cube, wt, HOURS, (2 * DRIFT[0], 0.0))
    on = lambda px, py: float(np.mean([cube[k, int(round(py[k])), int(round(px[k]))] for k in range(17)]))       # noqa: E731
    assert on(100 + 2 * DRIFT[0] * HOURS, np.full(17, 220.0)) < 0.5
    assert on(x, y) > 1.9


def test_speeds_stay_within_what_gravity_allows():
    v, a = FF.velocities(np.array([0.0, 811.0]), 40.56, 0.75, 10.0, (6.3, 0.0), 60.0)      # 20 solar radii below the Sun
    s = np.hypot(*v.T)
    assert s.max() <= 1.03 * np.sqrt(2 * FF.GM / 20.0) * 40.56 and s.min() >= 10.0
    assert (v[:, 1] < 0).all() and (a[:, 1] < 0).all()                    # towards the Sun, and pulled there


def test_a_cosmic_ray_on_the_path_is_left_out():
    cube, wt, x, y = sky(amp=2.6)
    specks = np.zeros(cube.shape, bool)
    i, j, k = int(round(x[9])), int(round(y[9])), 9
    cube[k, j - 1:j + 2, i - 1:i + 2], specks[k, j - 1:j + 2, i - 1:i + 2] = 4.0, True
    top = FF.freefall_search(cube, wt, STACK, (0.0, 0.0), SUN, RSUN, DRIFT, P, specks)["hits"][0]
    assert np.median(np.hypot(2 * top.x + 0.5 - x, 2 * top.y + 0.5 - y)) < 3.0 and k not in top.frames
