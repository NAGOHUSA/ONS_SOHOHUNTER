import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from hunter import followup as F
from hunter.timeutil import iso

T0 = datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc)
TIMES = [T0 + timedelta(minutes=12 * k) for k in range(16)]
POS = [{"t": iso(TIMES[k]), "x": 60.0 + 0.4 * k, "y": 150.0 - 8.0 * k} for k in range(12)]


@pytest.fixture
def fake(monkeypatch):
    """Noise cubes with a comet, two cosmic rays, a stretch without neighbours, or nothing on the path."""
    def make(kind, blind=False, level=3.0):
        cube = np.random.default_rng(3).normal(0, 1, (16, 200, 200)).astype(np.float32)
        for k in range(16):
            if (kind == "comet" and k < 12) or kind == "goes on" or (kind in ("hit", "faint + hit") and k in (4, 5)):
                cube[k, 150 - 8 * k, round(60 + 0.4 * k)] = 60.0 if "hit" in kind else level
        wt = np.zeros_like(cube) if blind else np.ones_like(cube)
        monkeypatch.setattr(F, "_clean_cube", lambda *a: (cube, wt))
        return SimpleNamespace(times=TIMES)
    return make


def test_comet_passes_and_false_ones_say_why(fake, cfg):
    assert F.verdict(F.measure(fake("comet"), POS, cfg)) == []
    assert "nothing there" in F.verdict(F.measure(fake("empty"), POS, cfg))[0]
    hit = F.measure(fake("hit"), POS, cfg)
    assert hit["specks"] == 2 and "cosmic rays" in F.verdict(hit)[0]
    assert "one or two frames" in F.verdict({"usable": 9, "sigma": 5.5, "rest": 1.0, "beside": 3.0})[0]
    assert "glare" in F.verdict(F.measure(fake("comet", blind=True), POS, cfg))[0]


def entry(**kw):
    return {"id": "C2-1", "instrument": "C2", "class": "candidate", "look": True, "why": [], **kw}


def test_failed_scan_takes_the_mark_away_and_is_remembered(fake, cfg, tmp_path):
    stack, calls, now = fake("empty"), [], T0 + timedelta(days=1)
    load = lambda *a: calls.append(a) or stack
    for _ in range(2):
        e = entry()
        F.follow_up(tmp_path, [e], {"C2-1": POS}, load, cfg, now)
        assert not e["look"] and e["why"][0].startswith("follow-up scan:") and e["followup"]["state"] == "failed"
    assert len(calls) == 1                                                  # settled: not fetched again
    assert json.loads((tmp_path / "followup.json").read_text())["checks"]["C2-1"]["settled"]


def test_fresh_detection_is_scanned_again_later(fake, cfg, tmp_path):
    stack, calls = fake("comet"), []
    for h in (3, 5):
        e = entry()
        F.follow_up(tmp_path, [e], {"C2-1": POS}, lambda *a: calls.append(a) or stack, cfg, T0 + timedelta(hours=h))
        assert e["look"] and e["followup"]["state"] == "passed"
    assert len(calls) == 2


def test_no_frames_is_not_evidence(cfg, tmp_path):
    e = entry()
    F.follow_up(tmp_path, [e], {"C2-1": POS}, lambda *a: None, cfg, T0 + timedelta(days=1))
    assert e["look"] and e["followup"]["state"] == "waiting"


def test_reported_and_unmarked_detections_are_left_alone(cfg, tmp_path):
    def load(*a):
        raise AssertionError("should not be fetched")
    es = [entry(**{"class": "reported"}), entry(look=False)]
    assert F.follow_up(tmp_path, es, {"C2-1": POS}, load, cfg)["checked"] == 0


def test_stacked_finds_get_more_margin():
    m = {"usable": 20, "sigma": 4.5, "rest": 3.5, "beside": 3.0}
    assert F.verdict(m) and not F.verdict(m, stacked=True)


def test_a_streak_is_left_out_as_a_whole():
    z = np.zeros((1, 20, 20), np.float32)
    z[0, 8, 8], z[0, 9, 9], z[0, 10, 10] = 60.0, 9.0, 4.0                   # the tail of the streak goes with it
    z[0, 2, 15] = 9.0                                                      # a comet's own dot does not
    m = F._specks(z, 15.0)[0]
    assert m[7:12, 7:12][np.eye(5, dtype=bool)].all() and not m[2, 15]
    assert not F._specks(z, 0.0).any()


def test_a_bright_comet_is_not_taken_for_cosmic_rays(fake, cfg):
    m = F.measure(fake("comet", level=40.0), POS, cfg)
    assert m["specks"] == 0 and m["usable"] == 12 and F.verdict(m) == []


def test_faint_finds_have_to_go_on_outside_their_stretch():
    m = {"usable": 12, "sigma": 5.0, "rest": 3.0, "beside": 2.5, "specks": 0, "outside": 1.3, "outside_frames": 8}
    assert "before and after" in F.verdict(m, stacked=True)[0]
    for ok in ({"outside": 3.0}, {"outside_frames": 4}, {"sigma": 9.3}):    # it goes on; too few frames to say; strong enough by itself
        assert F.verdict({**m, **ok}, stacked=True) == []


def test_outside_is_measured_only_for_paths_well_pinned_down(fake, cfg):
    m = F.measure(fake("goes on"), POS[4:], cfg)
    assert m["outside_frames"] == 6 and m["outside"] > 4                    # 42 minutes either way: half the length of the track
    assert "outside" not in F.measure(fake("goes on"), POS, cfg)            # nothing before the first frame
    assert "outside" not in F.measure(fake("goes on"), POS[4:9], cfg)       # too few positions to carry the path on


def test_a_faint_stacked_find_must_still_be_there_later():
    m = {"usable": 14, "sigma": 6.0, "rest": 4.5, "beside": 2.8, "specks": 1, "outside": 1.9, "outside_frames": 8, "later": -0.5, "later_frames": 8}
    assert "taken since" in F.verdict(m, stacked=True)[0]                    # like the false lead of 2026-12-31, which had passed
    for ok in ({"later": 4.0}, {"later_frames": 3}, {"sigma": 9.2}):        # it goes on; too few frames to say; strong enough by itself
        assert F.verdict({**m, **ok}, stacked=True) == []
    assert F.verdict(m) == []                                              # tracks of single detections are judged as before


def test_later_frames_are_measured_past_the_end(fake, cfg):
    on, gone = (F.measure(fake(k), POS[:9], cfg) for k in ("goes on", "comet"))
    assert on["later_frames"] == 7 and on["later"] > 6 and gone["later"] < on["later"] / 1.5
    assert F.measure(fake("goes on"), [{**p, "t": iso(TIMES[k + 4]), "y": p["y"] - 32.0, "x": p["x"] + 1.6} for k, p in enumerate(POS)], cfg)["later_frames"] == 0


@pytest.mark.parametrize("hours, state", [(0.5, "waiting"), (5, "passed")])
def test_faint_find_waits_for_later_frames_but_not_for_ever(monkeypatch, cfg, tmp_path, hours, state):
    m = {"frames": 12, "usable": 12, "specks": 0, "sigma": 6.5, "rest": 4.0, "beside": 2.5, "later_frames": 1}
    monkeypatch.setattr(F, "measure", lambda *a: dict(m))
    e = entry(method="stacked", r=[13.4, 11.2])
    n = F.follow_up(tmp_path, [e], {"C2-1": POS}, lambda *a: object(), cfg, TIMES[11] + timedelta(hours=hours))
    assert e["look"] and e["followup"]["state"] == state and e["followup"].get("for") == ("later" if state == "waiting" else None)
    assert n["waiting"] == (state == "waiting") and n["passed"] == (state == "passed")


@pytest.mark.parametrize("kw", [{"method": "stacked", "r": [7.4, 5.1]}, {"r": [13.4, 11.2]}])
def test_no_waiting_close_to_the_sun_where_comets_burn_up(monkeypatch, cfg, tmp_path, kw):
    m = {"frames": 11, "usable": 11, "specks": 0, "sigma": 7.7, "rest": 5.0, "beside": 2.5, "later": 1.1, "later_frames": 9}     # report_gh_20261230164729
    for later in (1, 9):
        monkeypatch.setattr(F, "measure", lambda *a: {**m, "later_frames": later})
        e = entry(id=f"C2-{later}", **kw)
        F.follow_up(tmp_path, [e], {e["id"]: POS}, lambda *a: object(), cfg, TIMES[11] + timedelta(hours=0.5))
        assert e["look"] and e["followup"]["state"] == "passed"
