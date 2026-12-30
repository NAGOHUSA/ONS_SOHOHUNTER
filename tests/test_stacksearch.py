"""Stacked Kreutz search: finds what single frames cannot, and stays quiet on noise and streaks."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hunter import geometry as G
from hunter import stacksearch as SS
from hunter.config import INSTRUMENTS, HunterConfig, for_instrument
from hunter.preprocess import stack_from_arrays
from hunter.report import build_stacked_candidate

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
    cand, _ = build_stacked_candidate(found[0], stack, cam, sun, 1.0, CFG, 0.0)      # and can be published
    assert cand["group"]["name"] == "Kreutz" and cand["fit"]["model"] == "kreutz orbit"


def test_noise_gives_no_lead():
    stack, cors, cam, sun, *_ = scene()
    assert SS.leads(SS.stacked_search(stack, cors, cam, sun, P), P) == []


def test_a_streak_along_the_path_is_not_a_lead():
    stack, cors, cam, sun, *_ = scene(amp=1.5, streak=True)
    assert SS.leads(SS.stacked_search(stack, cors, cam, sun, P), P) == []


def test_cameras_that_run_it():
    on = {k for k in INSTRUMENTS if for_instrument(HunterConfig(), k).stacked.enabled}
    assert on == {"C2", "CCOR1", "CCOR2"}


def _faint(end_h, s, x0=400.0):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace as N
    t0 = datetime(2026, 12, 20, 8, tzinfo=timezone.utc)
    times = [t0 + timedelta(hours=end_h - 8 + 0.25 * i) for i in range(33)]
    h = np.array([(t - t0).total_seconds() / 3600 for t in times])
    return N(times=times), N(s=s, x=x0 + h, y=700.0 - 12 * h, frames=np.arange(33), free=False)


def test_early_watch_needs_the_same_path_in_a_later_run():
    from dataclasses import replace
    p = replace(CFG.stacked if "CFG" in globals() else SS.StackSearchParams(), watch_sigma=5.0, watch_best_sigma=5.5)
    st, h = _faint(8, 5.1)
    w, early = SS.update_watch([], [h], st, p)
    assert len(w) == 1 and not early
    assert not SS.update_watch(w, [_faint(8, 5.9)[1]], st, p)[1]            # same frames again
    st2, h2 = _faint(9, 5.6)
    assert [n for _, n in SS.update_watch(w, [h2], st2, p)[1]] == [2]
    assert h2.confirmed and not h.confirmed                                 # goes on in frames an hour newer
    w7, _ = SS.update_watch([], [_faint(8, 7.2)[1]], st, p)
    for minutes, sure in ((30, False), (45, True)):                         # any-path finds have to hold out longer, and give no early watch
        st6, h6 = _faint(8 + minutes / 60, 7.2)
        h6.free = True
        early = SS.update_watch(w7, [h6], st6, p)[1]
        assert h6.confirmed is sure and not early
    st3, h3 = _faint(9, 5.6, x0=430.0)
    assert not SS.update_watch(w, [h3], st3, p)[1]                          # another path
    st4, h4 = _faint(9, 5.3)
    assert not SS.update_watch(w, [h4], st4, p)[1]                          # never strong enough
    st5, h5 = _faint(12, 5.6)
    assert not SS.update_watch(w, [h5], st5, p)[1]                          # too long ago


def test_a_cosmic_ray_does_not_count_towards_a_faint_path():
    p = replace(CFG.stacked, clip=5.0, min_frames=6)
    # C2, 2026-12-30: seven frames, 8.4 sigma, one of them a cosmic ray of 59 sigma (clipped to 5)
    faint, hit = np.array([5.0, 3.5, 1.8, 3.6, 1.2, 1.9, 5.0]), np.array([False] * 6 + [True])
    s, keep = SS.without_specks(8.4, faint, hit, p)
    assert 6.5 < s < 7.6 and keep.sum() == 6                               # judged again without it: no lead
    assert SS.without_specks(8.4, faint, np.zeros(7, bool), p)[0] == 8.4   # nothing to leave out
    bright = np.array([5.0, 4.8, 5.0, 4.1, 5.0, 5.0, 5.0])
    s, keep = SS.without_specks(12.0, bright, np.ones(7, bool) & (bright == 5.0), p)
    assert s == 12.0 and keep.all()                                        # a bright comet is no cosmic ray
    assert SS.without_specks(8.4, faint[1:], hit[1:], p)[0] == 0.0         # too few frames left to judge


def test_specks_are_marked_where_one_frame_is_far_too_bright():
    z = np.zeros((9, 9), np.float32)
    z[4, 4], z[1, 7] = 40.0, 9.0
    m = SS.mark_specks(z, CFG.stacked)
    assert m[3:6, 3:6].all() and m.sum() == 9
    assert not SS.mark_specks(z, replace(CFG.stacked, speck_sigma=0.0)).any()


def test_a_comet_hit_by_a_cosmic_ray_is_still_found():
    stack, cors, cam, sun, x, y = scene(amp=1.8)
    k = 12
    stack.data[k, int(round(y[k])), int(round(x[k]))] += 60.0
    found = SS.leads(SS.stacked_search(stack, cors, cam, sun, P), P)
    assert len(found) == 1 and k not in found[0].frames
    f = found[0].frames
    assert np.median(np.hypot(found[0].x[f] - x[f], found[0].y[f] - y[f])) < 1.5
