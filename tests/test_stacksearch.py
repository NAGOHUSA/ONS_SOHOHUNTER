"""Stacked Kreutz search: finds what single frames cannot, and stays quiet on noise and streaks."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hunter import geometry as G
from hunter import stacksearch as SS
from hunter.config import INSTRUMENTS, HunterConfig, for_instrument
from hunter.preprocess import stack_from_arrays

INST = INSTRUMENTS["CCOR2"]
CFG = for_instrument(HunterConfig(), "CCOR2")
P = replace(CFG.stacked, half_px=10, dv_max=0.5, max_checked=1500)      # smaller reach than live: the test only needs to be quick
TIMES = [datetime(2026, 12, 17, 6, tzinfo=timezone.utc) + timedelta(minutes=15 * k) for k in range(32)]


def scene(amp=0.0, streak=False, seed=3):
    """Noise frames; optionally a comet of peak ``amp`` sigma on a catalogued Kreutz path."""
    rng = np.random.default_rng(seed)
    sun = G.sun_state_meeus(TIMES[16], INST.observer_fraction)
    cam = G.Camera(INST.plate_scale, INST.sun_center, 0.0, INST.size)
    cors = [c for c in G.group_corridors(TIMES[16], cam, observer_fraction=INST.observer_fraction) if c.group == "Kreutz"]
    cor = SS.pick_orbits(cors, cam.center, "Kreutz", P.half_px)[0]
    data = 100.0 + rng.normal(0, 1, (32, 1024, 1024)).astype(np.float32)
    o = np.argsort(cor.tau_days)
    r = cam.radius_rsun(cor.xy[o, 0], cor.xy[o, 1], sun.rsun_arcsec)
    inc = cor.tau_days[o] < 0
    mid = np.interp(-13.0, -r[inc], cor.tau_days[o][inc]) * 24.0         # passes 13 solar radii mid-window
    hours = np.arange(32) * 0.25
    x = np.interp(mid + hours - 3.875, cor.tau_days[o] * 24, cor.xy[o, 0]) + 2
    y = np.interp(mid + hours - 3.875, cor.tau_days[o] * 24, cor.xy[o, 1]) - 1
    yy, xx = np.mgrid[0:1024, 0:1024]
    if amp:
        for k in range(32):
            d2 = (xx - x[k]) ** 2 + (0 if streak else (yy - y[k]) ** 2)
            data[k] += amp * np.exp(-d2 / (2 * 0.7 ** 2)) * (np.abs(yy - y[k]) < (30 if streak else 5))
    stack = stack_from_arrays(data, TIMES, [f"{k}" for k in range(32)], INST, sun.rsun_arcsec, CFG.detect, INST.sun_center)
    return stack, cors, cam, sun, x, y


def test_comet_too_faint_for_single_frames_is_found_on_its_path():
    stack, cors, cam, sun, x, y = scene(amp=1.6)
    k = np.arange(32)
    per_frame = [float(stack.snr[i][int(round(y[i])), int(round(x[i]))]) for i in k]
    assert np.median(per_frame) < 3.0                                     # the normal detector needs 5
    res = SS.stacked_search(stack, cors, cam, sun, P)
    found = SS.leads(res, P)
    assert len(found) == 1
    f = found[0].frames
    assert np.median(np.hypot(found[0].x[f] - x[f], found[0].y[f] - y[f])) < 1.5
    assert found[0].streak < P.max_streak


def test_noise_gives_no_lead():
    stack, cors, cam, sun, *_ = scene()
    assert SS.leads(SS.stacked_search(stack, cors, cam, sun, P), P) == []


def test_a_streak_along_the_path_is_not_a_lead():
    stack, cors, cam, sun, *_ = scene(amp=1.5, streak=True)
    assert SS.leads(SS.stacked_search(stack, cors, cam, sun, P), P) == []


def test_only_ccor_cameras_run_it():
    on = {k for k in INSTRUMENTS if for_instrument(HunterConfig(), k).stacked.enabled}
    assert on == {"CCOR1", "CCOR2"}
