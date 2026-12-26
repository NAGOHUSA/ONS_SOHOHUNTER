"""What was hiding real comets in December 2026: the C2 corner mask, coarse noise, and a search tied to single orbits."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from hunter import fieldsearch as FS
from hunter import geometry as G
from hunter import stacksearch as SS
from hunter.config import INSTRUMENTS, HunterConfig, for_instrument
from hunter.preprocess import find_text, stack_from_arrays, temporal_noise
from hunter.sources import ccor_swpc

C2 = INSTRUMENTS["C2"]
CFG = for_instrument(HunterConfig(), "C2")
P = replace(CFG.stacked, groups=("Kreutz",), spans_h=(2.4,), span_dv=(2.4,), reach_px=70.0)     # smaller than live: quick
TIMES = [datetime(2026, 12, 18, 8, tzinfo=timezone.utc) + timedelta(minutes=12 * k) for k in range(20)]
HOURS = np.arange(20) * 0.2


def digits(img, minute):
    """A crude timestamp: fixed strokes, and one tall stroke whose place depends on the minute."""
    img[985:1010, 20:24] = 255
    img[985:1010, 60:64] = 255
    img[985:1010, 300 + 12 * (minute % 4):303 + 12 * (minute % 4)] = 255


def c2_scene(amp=0.0, shift=40.0, backwards=False, seed=5):
    """C2-like noise with a timestamp; optionally a faint comet moving as a Kreutz member does, ``shift`` px off its orbit."""
    rng = np.random.default_rng(seed)
    sun = G.sun_state_meeus(TIMES[10], C2.observer_fraction)
    cam = G.Camera(C2.plate_scale, C2.sun_center, 0.0, C2.size)
    cors = [c for c in G.group_corridors(TIMES[10], cam, observer_fraction=C2.observer_fraction) if c.group == "Kreutz"]
    cor = cors[0]
    o = np.argsort(cor.tau_days)
    tau, xy = cor.tau_days[o] * 24.0, cor.xy[o]
    inc = tau < 0
    r = cam.radius_rsun(xy[:, 0], xy[:, 1], sun.rsun_arcsec)
    mid = float(np.interp(-5.5, -r[inc], tau[inc]))
    t = mid + (HOURS - 1.9) * (-1 if backwards else 1)
    x, y = np.interp(t, tau, xy[:, 0]) + shift, np.interp(t, tau, xy[:, 1])
    data = 90.0 + rng.normal(0, 3, (20, 1024, 1024)).astype(np.float32)
    yy, xx = np.mgrid[0:1024, 0:1024]
    for k in range(20):
        data[k] += amp * np.exp(-((xx - x[k]) ** 2 + (yy - y[k]) ** 2) / (2 * 0.8 ** 2))
        digits(data[k], k)
    data = np.clip(data, 0, 255)
    return stack_from_arrays(data, TIMES, [str(k) for k in range(20)], C2, sun.rsun_arcsec, CFG.detect, C2.sun_center), cors, cam, sun, x, y


def test_c2_sees_the_corner_where_winter_kreutz_comets_enter():
    stack, *_ = c2_scene()
    # positions of comets reported on 2026-12-18, 12-21 and 12-02 that used to fall outside the searched area
    for x, y in ((51, 887), (145, 978), (389, 1017), (244, 1008)):
        assert stack.fov[y - 1:y + 2, x - 1:x + 2].mean() > 0.6, (x, y)
    assert not stack.fov[997, 21]                       # a fixed stroke of the timestamp
    assert stack.missing[0, 997, 301] and not stack.missing[1, 997, 301]      # a digit that is there in some frames only


def test_a_saturated_star_beside_the_timestamp_is_not_text():
    data = np.full((8, 1024, 1024), 90.0, np.float32)
    for k in range(8):
        digits(data[k], k)
        data[k, 1000:1004, 200 + 3 * k:204 + 3 * k] = 255.0
    text = find_text(data, C2.overlay_boxes)
    assert text[0, 997, 22] and not text[2, 1002, 208]


def test_noise_that_changes_within_a_tile_is_measured_where_it_is():
    rng = np.random.default_rng(1)
    scale = np.ones((128, 128), np.float32)
    scale[:, 70:80] = 5.0                               # a loud strip narrower than a noise tile
    m = rng.normal(0, 1, (30, 128, 128)) * scale
    s = temporal_noise(m, np.ones(m.shape, bool))
    assert 0.8 < np.median(s[:, 20:50]) < 1.2
    assert np.median(s[:, 73:77]) > 3.5


def test_faint_comet_away_from_every_catalogued_orbit_is_found():
    stack, cors, cam, sun, x, y = c2_scene(amp=8.0)
    snr = [float(stack.snr[k][int(round(y[k])), int(round(x[k]))]) for k in range(20)]
    assert np.median(snr) < CFG.detect.k_detect         # too faint for the frame-by-frame detector
    found = SS.leads(FS.field_search(stack, cors, cam, sun, P), P)
    assert found
    f = found[0].frames
    assert np.median(np.hypot(found[0].x[f] - x[f], found[0].y[f] - y[f])) < 2.0
    assert found[0].group == "Kreutz"


def test_noise_and_outbound_motion_give_no_lead():
    for scene in (c2_scene(), c2_scene(amp=8.0, backwards=True)):
        stack, cors, cam, sun, *_ = scene
        assert SS.leads(FS.field_search(stack, cors, cam, sun, P), P) == []


def test_frames_without_a_full_size_copy_fall_back(tmp_path):
    f = tmp_path / "20261218_0800_ccor2_1024.npz"
    np.savez_compressed(f, img=np.zeros((960, 1024), np.float32))
    assert not ccor_swpc.has_full(f)
    np.savez_compressed(f, img=np.zeros((960, 1024), np.float32), full=np.zeros((1920, 2048), np.int16))
    assert ccor_swpc.has_full(f)
