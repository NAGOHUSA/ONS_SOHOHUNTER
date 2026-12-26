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
    """Noise cubes with a comet, a single bright frame, or nothing on the path."""
    def make(kind, blind=False):
        cube = np.random.default_rng(3).normal(0, 1, (16, 200, 200)).astype(np.float32)
        for k in range(12):
            if kind == "comet" or (kind == "hit" and k in (4, 5)):
                cube[k, 150 - 8 * k, round(60 + 0.4 * k)] = 3.0 if kind == "comet" else 12.0
        wt = np.zeros_like(cube) if blind else np.ones_like(cube)
        monkeypatch.setattr(F, "_clean_cube", lambda *a: (cube, wt))
        return SimpleNamespace(times=TIMES)
    return make


def test_comet_passes_and_false_ones_say_why(fake, cfg):
    assert F.verdict(F.measure(fake("comet"), POS, cfg)) == []
    assert "nothing there" in F.verdict(F.measure(fake("empty"), POS, cfg))[0]
    assert "one or two frames" in F.verdict(F.measure(fake("hit"), POS, cfg))[0]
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
