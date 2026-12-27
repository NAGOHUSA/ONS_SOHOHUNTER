"""The proof gate, on the live registry of 2026-12-27: 27 uncataloged leads, none new, and 42 real asteroids."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("astropy")

from pipeline.deep_sky import run_tile_scan as R  # noqa: E402
from pipeline.deep_sky import vetting as V  # noqa: E402
from pipeline.deep_sky.adapters import SurveyError  # noqa: E402
from pipeline.deep_sky.confirm import PENDING, hold_reason, merge_held, needs_recheck, places, split  # noqa: E402
from pipeline.deep_sky.config import load  # noqa: E402

LEADS = json.loads((Path(__file__).parent / "fixtures/deepsky_leads_20261227.json").read_text())
BY_ID = {c["id"]: c for c in LEADS}
QE91 = BY_ID["ds-ztf-0704dd1aac"]
QE91_JPL = {"name": "58957 (1998 QE91)", "ra": 193.440417, "dec": -7.631306, "v": 19.3, "ra_rate": -33.81, "dec_rate": 1.123}


def test_no_false_lead_gets_through():
    show, held = split([c for c in LEADS if c["class"] == "UNCATALOGED_CANDIDATE"])
    assert show == [] and len(held) == 27
    assert [c["id"] for c in held if c["held"] == PENDING] == [QE91["id"]]


def test_real_asteroids_would_still_be_found():
    """Pretend JPL did not know them: over half of all, and most of those seen four times, would still be shown."""
    real = [{**c, "class": "UNCATALOGED_CANDIDATE"} for c in LEADS if c["class"] == "KNOWN_SOLAR_SYSTEM_BODY"]
    four = [c for c in real if len(c["epochs"]) >= 4]
    assert len(real) == 42 and len(split(real)[0]) >= 22
    assert len(split(four)[0]) / len(four) >= 0.75


def test_a_pair_of_exposures_is_one_place():
    ep = [{"mjd": 0.0, "x": 0, "y": 0, "fwhm_px": 6}, {"mjd": 0.001, "x": 0.1, "y": 0, "fwhm_px": 6}, {"mjd": 0.1, "x": 10, "y": 0, "fwhm_px": 6}]
    assert places(ep) == 2 and places(ep[:1]) == 1 and places(QE91["epochs"]) == 5


def test_a_person_can_overrule_the_gate():
    c = {**LEADS[0], "class": "UNCATALOGED_CANDIDATE", "kind": "transient"}
    assert hold_reason(c) and hold_reason({**c, "review": {"status": "confirmed"}}) is None


def test_recheck_names_the_asteroid_jpl_had_skipped():
    c = {**copy.deepcopy(QE91), "held": PENDING}
    r = V.recheck(c, None, load(), [QE91_JPL])
    assert r["class"] == "KNOWN_SOLAR_SYSTEM_BODY" and r["match"]["designation"] == "58957 (1998 QE91)"
    assert "held" not in r and not any(f.startswith(V.JPL_NOT_RUN) for f in r["flags"]) and r["score"] > c["score"]


def test_recheck_shows_a_proven_mover_jpl_does_not_know():
    r = V.recheck({**copy.deepcopy(QE91), "held": PENDING}, None, load(), [])
    assert r["class"] == "UNCATALOGED_CANDIDATE" and hold_reason(r) is None


def test_near_miss_on_the_same_course_is_held():
    r = V.recheck({**copy.deepcopy(QE91), "held": PENDING}, None, load(), [{**QE91_JPL, "dec": QE91_JPL["dec"] + 40 / 3600}])
    assert r["class"] == "UNCATALOGED_CANDIDATE" and "58957" in hold_reason(r)


class _Http:
    def __init__(self, items):
        self.items = items

    def json(self, url, **kw):
        if self.items is None:
            raise SurveyError("down")
        return {"items": self.items}


def test_lone_spot_that_ztf_itself_reported_gets_its_name():
    c = BY_ID["ds-ztf-0c8e1cc455"]
    item = {"oid": "ZTF21aalwtie", "ndet": 1, "meanra": 180.8199357, "meandec": 2.7673816, "firstmjd": 59264.3753, "lastmjd": 59264.3753}
    held = {**c, "held": hold_reason(c)}
    assert needs_recheck(held)
    r = V.recheck(held, _Http([item]), load())
    assert r["class"] == "KNOWN_VARIABLE" and r["match"]["designation"] == "ZTF21aalwtie"
    other_night = V.recheck(held, _Http([{**item, "firstmjd": 59883.5, "lastmjd": 59883.5}]), load())
    assert other_night["class"] == "UNCATALOGED_CANDIDATE" and hold_reason(other_night)
    assert not needs_recheck({**other_night, "held": hold_reason(other_night)})
    assert needs_recheck({**V.recheck(held, _Http(None), load()), "held": held["held"]})       # service down: ask again


def test_scan_retries_held_leads_and_keeps_waiting_when_jpl_is_down(tmp_path, monkeypatch):
    (tmp_path / "held.json").write_text(json.dumps({"held": [{**QE91, "held": PENDING}]}))
    monkeypatch.setattr(V, "sbdb_info", lambda *a: {})
    monkeypatch.setattr(R, "sb_ident", lambda *a, **k: [QE91_JPL])
    assert [c["class"] for c in R.recheck_held(tmp_path, None, load())] == ["KNOWN_SOLAR_SYSTEM_BODY"]

    def down(*a, **k):
        raise SurveyError("timeout")
    monkeypatch.setattr(R, "sb_ident", down)
    assert R.recheck_held(tmp_path, None, load()) == []
    assert R.recheck_held(tmp_path / "nothing", None, load()) == []


def test_waiting_leads_are_never_cut():
    rows = [{"id": str(i), "held": "x", "registered_at": f"2026-12-{i + 1:02d}"} for i in range(9)] + [{"id": "w", "held": PENDING, "registered_at": "2026-01-01"}]
    assert {c["id"] for c in merge_held([], rows, {"8"}, cap=3)} == {"w", "7", "6"}


def test_publish_moves_old_unproven_leads_out(tmp_path):
    from scripts.withdraw_deepsky import hold
    (tmp_path / "registry.json").write_text(json.dumps({"count": len(LEADS), "candidates": LEADS}))
    (tmp_path / "status.json").write_text("{}")
    (tmp_path / "strips").mkdir()
    for c in LEADS:
        (tmp_path / "strips" / f"{c['id']}.webp").write_bytes(b"x")
    assert len(hold(tmp_path)) == 27 and hold(tmp_path) == {}
    reg = json.loads((tmp_path / "registry.json").read_text())["candidates"]
    assert len(reg) == 42 and not any(c["class"] == "UNCATALOGED_CANDIDATE" for c in reg)
    st = json.loads((tmp_path / "status.json").read_text())
    assert st["held"] == 27 and "UNCATALOGED_CANDIDATE" not in st["registry"]["by_class"]
    assert (tmp_path / "strips" / f"{QE91['id']}.webp").exists()                               # it may come back


def test_exposures_are_spread_over_the_night():
    from pipeline.deep_sky.adapters.base import ExposureMeta
    from pipeline.deep_sky.adapters.irsa_ztf import spread_exposures
    m = lambda minute, q: ExposureMeta("ZTF", "zr", 60000 + minute / 1440, "u", "I41", quality=q)
    night = [m(0, 20.0), m(1, 19.9), m(2, 19.9), m(3, 19.8), m(60, 19.5), m(120, 19.4), m(180, 15.0)]
    picked, times = spread_exposures(night, 4)
    assert times == 3 and [round((x.mjd - 60000) * 1440) for x in picked] == [0, 60, 120, 1]
