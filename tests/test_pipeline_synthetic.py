"""End-to-end behaviour on a scene where the truth is known."""
from datetime import datetime

import numpy as np


def _hours(scene, iso):
    return (datetime.fromisoformat(iso.replace("Z", "+00:00")) - scene.times[0]).total_seconds() / 3600.0


def _matches(scene, cand, comet, tol=2.0):
    p = cand["positions"][0]
    h = _hours(scene, p["t"])
    return abs(p["x"] - (comet["x0"] + comet["vx"] * h)) < tol and abs(p["y"] - (comet["y0"] + comet["vy"] * h)) < tol


def test_planted_comets_are_the_top_candidates(scene, scene_report):
    rep, _ = scene_report
    top = rep["candidates"][: len(scene.comets)]
    for comet in scene.comets:
        assert any(_matches(scene, c, comet) for c in top)
    assert all(c["tier"] == "strong" for c in top)


def test_no_false_strong_candidates(scene, scene_report):
    rep, _ = scene_report
    extra = [c for c in rep["candidates"] if not any(_matches(scene, c, k) for k in scene.comets)]
    assert not [c for c in extra if c["tier"] == "strong"]


def test_measured_velocity_and_fit(scene, scene_report):
    rep, _ = scene_report
    for comet in scene.comets:
        c = next(c for c in rep["candidates"] if _matches(scene, c, comet))
        assert abs(c["motion"]["vx_px_h"] - comet["vx"]) < 0.3
        assert abs(c["motion"]["vy_px_h"] - comet["vy"]) < 0.3
        assert c["fit"]["rms_px"] < 0.6
        assert c["n"] >= 8


def test_star_drift_measured_not_assumed(scene, scene_report):
    rep, _ = scene_report
    cal = rep["calibration"]["star_drift_px_h"]
    assert cal["measured"] is not None
    assert abs(cal["measured"][0] - scene.star_drift[0]) < 0.1 and abs(cal["measured"][1]) < 0.1
    assert rep["noise"]["sidereal_fraction"] > 0.3            # stars found and set aside


def test_masks(scene, scene_report):
    _, stack = scene_report
    cx, cy = (int(round(v)) for v in stack.sun_center)
    assert not stack.fov[cy, cx]                               # occulter
    assert not stack.fov[5, 5]                                 # outside the field stop
    assert stack.fov[450, 300]                                 # sky
    assert stack.missing[5, 730, 360] and not stack.missing[4, 730, 360]    # the planted drop-out block, that frame only
    assert stack.quality[5] < 1.0


def test_gap_is_reported(scene_report):
    rep, _ = scene_report
    assert len(rep["window"]["gaps"]) == 1 and rep["window"]["gaps"][0]["minutes"] == 48.0


def test_hot_pixel_and_clutter_line_do_not_become_candidates(scene_report):
    rep, _ = scene_report
    for c in rep["candidates"]:
        p = c["positions"][0]
        assert not (abs(p["x"] - 200) < 3 and abs(p["y"] - 600) < 3), "static hot pixel leaked through"
        if 635 <= p["x"] <= 705 and 320 <= p["y"] <= 385:
            assert c["tier"] != "strong", "stationary clutter line produced a strong candidate"


def test_report_shape(scene_report):
    rep, _ = scene_report
    assert rep["schema"] == 2 and rep["instrument"] == "C3"
    c = rep["candidates"][0]
    for key in ("id", "class", "tier", "score", "breakdown", "flags", "motion", "fit", "evidence", "positions", "sungrazer_lines"):
        assert key in c
    assert abs(sum(c["breakdown"].values()) - c["score"]) < 30          # score = components x multipliers (+ bonus)
    hhmm, x, y = c["sungrazer_lines"][0].split()
    assert len(hhmm) == 4 and x.isdigit() and y.isdigit()
    assert set(rep["corridors"]) <= {"Kreutz", "Meyer", "Marsden", "Kracht"}


def test_cosmic_ray_only_scene_yields_nothing_strong(cfg):
    from hunter.pipeline import run_window
    from hunter.sources.base import FrameRef
    from hunter.synthetic import make_scene, scene_stack
    sc = make_scene("C3", comets=[], seed=11, cr_per_frame=150)
    refs = [FrameRef("C3", t, n, "synthetic://" + n) for t, n in zip(sc.times, sc.names)]
    rep = run_window("C3", refs, [], cfg, sun=sc.sun, stack=scene_stack(sc, "C3", cfg)).report
    assert rep["summary"]["strong"] == 0
    assert rep["summary"]["possible"] <= 1


def test_injection_harness_recovers_bright_and_reports_table(scene, cfg):
    from hunter import geometry as G
    from hunter.config import INSTRUMENTS
    from hunter.inject import Injected, inject, match_truth
    from hunter.pipeline import run_window
    from hunter.preprocess import stack_from_arrays
    from hunter.sources.base import FrameRef
    from hunter.synthetic import make_scene, scene_stack
    sc = make_scene("C3", comets=[], seed=3)
    base = scene_stack(sc, "C3", cfg)
    comets = [Injected(10.0, 0.0, float(base.hours[-1]), 250.0, 700.0, 9.0, -6.0),
              Injected(2.0, 0.0, float(base.hours[-1]), 800.0, 300.0, -8.0, 7.0)]       # far below threshold
    st = stack_from_arrays(inject(base, comets, cfg), sc.times, sc.names, INSTRUMENTS["C3"], sc.sun.rsun_arcsec,
                           cfg.detect, sc.center)
    refs = [FrameRef("C3", t, n, "synthetic://" + n) for t, n in zip(sc.times, sc.names)]
    rep = run_window("C3", refs, [], cfg, sun=sc.sun, stack=st).report
    found, _ = match_truth(rep["candidates"], comets,
                           lambda s: (datetime.fromisoformat(s.replace("Z", "+00:00")) - sc.times[0]).total_seconds() / 3600.0)
    assert found[0] is not None and found[0]["tier"] in ("strong", "possible")
    assert found[1] is None                                     # honesty check: SNR 2 is not recoverable
