"""The public file must never tell where or when an unconfirmed lead is."""
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import public_summary as P  # noqa: E402


def world(d: Path):
    def put(p, o):
        (d / p).parent.mkdir(parents=True, exist_ok=True)
        (d / p).write_text(json.dumps(o))
    for p, size in (("strips/C3-20261228-0842-0685-0625.png", (96, 48)), ("frames/C3/a.webp", (1024, 1024)), ("deepsky/strips/ds-known.webp", (230, 114)), ("deepsky/strips/ds-lead.webp", (230, 114))):
        (d / p).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, (9, 9, 9)).save(d / p)
    cand = {"id": "C3-20261228-0842-0685-0625", "instrument": "C3", "class": "candidate", "tier": "strong", "score": 91.2, "n": 9, "opportunities": 9, "span_min": 96, "first": "2026-12-28T08:42:00Z", "last": "2026-12-28T10:18:00Z",
            "motion": {"speed_km_s_sky": 210.5, "sunward": True, "speed_vs_escape": .8, "r_rsun": [11.523, 9.871], "direction_deg": 77.123}, "fit": {"rms_px": .5, "cx": [685.123, 1, 0]}, "evidence": {"median_snr": 9}, "flags": [],
            "positions": [{"x": 685.44, "y": 625.33}], "sungrazer_lines": ["0842 685 625"], "strip": {"file": "C3-20261228-0842-0685-0625.png", "tile": 48, "n": 2, "detected": [True], "frames": [17]}}
    put("status.json", {"generated_at": "g", "instruments": {"C3": {"ok": True, "report": "reports/r.json", "frames": 30}, "C2": {"ok": False}}})
    put("reports/r.json", {"candidates": [cand, {**cand, "id": "bad", "score": 99}], "frames": [{"t": "2026-12-28T10:18:00Z", "url": "frames/C3/a.webp"}]})
    row = {"class": "candidate", "instrument": "C3", "n": 9, "tier": "strong", "last": "2026-12-28T10:18:00Z", "run": "reports/r.json"}
    put("detections.json", {"days": 7, "detections": [{**row, "id": cand["id"], "score": 91.2, "look": True, "why": []}, {**row, "id": "bad", "score": 99, "look": False, "why": ["streaks, like cosmic rays"]}]})
    ep = [{"mjd": 58785.25, "iso": "2019-10-29T06:02:59Z", "ra": 38.3284918, "dec": 14.4452394, "snr": 20, "mags": {"zr": 18}}, {"mjd": 58785.29, "iso": "2019-10-29T06:52:59Z", "ra": 38.32, "dec": 14.44, "snr": 21, "mags": {}}]
    strip = {"n": 2, "cell": 114, "gap": 2, "scale": 2, "grid": {"ra0": 38.339071}, "cells": [{"iso": "2019-10-29T06:02:59Z", "det": [50, 50]}, {"iso": "2019-10-29T06:52:59Z", "det": [60, 50]}]}
    deep = {"archive": "ZTF", "regime": "fast", "score": 80, "epochs": ep, "strip": strip, "motion": {"rate": 33, "pa": 258.9}, "flags": [], "vetting_log": ["JPL SB-Ident: no match"], "ecliptic_lat": -0.57123}
    put("deepsky/status.json", {"generated_at": "g", "cursor": {"tiles_done": 7}, "registry": {"by_class": {"UNCATALOGED_CANDIDATE": 1}}, "held": 26})
    put("deepsky/registry.json", {"candidates": [{**deep, "id": "ds-lead", "class": "UNCATALOGED_CANDIDATE"}, {**deep, "id": "ds-known", "class": "KNOWN_SOLAR_SYSTEM_BODY", "match": {"designation": "9098 Toshihiko", "sep_arcsec": .3}}]})


def test_leads_give_nothing_away(tmp_path):
    world(tmp_path)
    P.main(tmp_path)
    doc = json.loads((tmp_path / "public/stream.json").read_text())
    assert doc["comets"]["leads"] == [] and doc["comets"]["by_camera"]["C3"]["open"] == 1        # open leads are a count only
    assert doc["comets"]["ruled_out"] == 1 and doc["comets"]["reasons"] == [["streaks, like cosmic rays", 1]]
    hidden = json.dumps([doc["comets"]["leads"], doc["deepsky"]["leads"], [s for s in doc["next"]["steps"] if s["owner"] != "others"]])
    for secret in ("685", "625", "0842", "2026-12", "11.5", "77.1", "38.3", "14.4", "58785", "2019", "258.9", "0.571", "ds-lead", "C3-2026",
                   "210.5", "stacked", "score 91", "Possible comet"):
        assert secret not in hidden, secret
    assert "strip" not in json.dumps(doc["comets"]["leads"])
    assert doc["deepsky"]["leads"] == [] and "ra0" not in json.dumps(doc)
    pics = {p.name for p in (tmp_path / "public/img").glob("*.webp")}
    k = doc["deepsky"]["known"][0]
    assert k["match"]["designation"] == "9098 Toshihiko" and (tmp_path / "public/img" / k["strip"]["img"]).exists()
    assert all((tmp_path / "public/img" / f["img"]).exists() for f in doc["comets"]["frames"])
    allowed = {f["img"] for f in doc["comets"]["frames"]} | {k["strip"]["img"]}
    assert pics <= allowed                                                               # no open-lead strip in public/img


def test_old_pictures_go_after_a_while(tmp_path, monkeypatch):
    world(tmp_path)
    P.main(tmp_path)
    old = tmp_path / "public/img/0123456789abcdef.webp"
    old.write_bytes(b"x")
    mem = tmp_path / "public/img-used.json"
    mem.write_text(json.dumps({old.name: P.time.time() - 3600}))
    P.main(tmp_path)
    assert old.exists()
    mem.write_text(json.dumps({old.name: P.time.time() - 4 * 3600}))
    P.main(tmp_path)
    assert not old.exists()


def test_next_steps_sort_the_work(tmp_path):
    from datetime import datetime, timezone
    world(tmp_path)
    now = datetime(2026, 12, 28, 14, tzinfo=timezone.utc)
    det = json.loads((tmp_path / "detections.json").read_text())
    a, b = det["detections"]
    base = a
    det["detections"] = [{**base, "followup": {"state": "passed"}}, {**base, "id": "wait", "followup": {"state": "waiting"}}, b,
                         {**base, "id": "watch", "look": False, "early": 2}, {**base, "id": "old", "look": False, "early": 2, "last": "2026-12-27T09:45:14Z"},
                         {**base, "id": "filed", "class": "reported"}]
    (tmp_path / "detections.json").write_text(json.dumps(det))
    (tmp_path / "deepsky/held.json").write_text(json.dumps({"held": [{"held": "only 3 detections, 4 needed"}, {"held": "a lone spot on one night: no motion to prove it is real"}]}))
    (tmp_path / "planets").mkdir()
    (tmp_path / "planets/registry.json").write_text(json.dumps({"items": [{"id": "ph-1", "class": "held", "why": "The star's size is not known"}, {"id": "ph-2", "class": "planet"}]}))
    doc = P.next_steps.build(tmp_path, root=tmp_path, now=now)
    got = {s.get("id", s["title"]): s["owner"] for s in doc["steps"]}
    assert got == {a["id"]: "you", "ds-lead": "you", "wait": "auto", "watch": "auto", "2 unproven spots set aside": "auto", "1 star dip waiting for proof": "auto"}
    assert doc["faded"] == 1 and doc["totals"] == {"you": 2, "auto": 5, "others": 0}
    assert all(set(s) == set(P.next_steps.PUBLIC) for s in P.next_steps.public(doc)["steps"])
    pub = P.next_steps.public(doc)
    you = next(s for s in pub["steps"] if s["owner"] == "you" and s["program"] == "comets")
    assert you["title"] == "Open comet lead" and "C3" not in json.dumps(you) and "score" not in you["title"]
    assert "frames" not in you["why"] and "Sun" not in you["why"]


def test_sunward_wording_follows_the_lead(tmp_path):
    from datetime import datetime, timezone
    world(tmp_path)
    now = datetime(2026, 12, 28, 14, tzinfo=timezone.utc)
    det = json.loads((tmp_path / "detections.json").read_text())
    lead = {**det["detections"][0], "followup": {"state": "passed"}}
    for flag, phrase in ((True, "closing in on the Sun"), (False, "moving away from the Sun"), (None, None)):
        det["detections"] = [{**lead, **({} if flag is None else {"sunward": flag})}]
        if flag is None:
            det["detections"][0].pop("sunward", None)
        (tmp_path / "detections.json").write_text(json.dumps(det))
        why = P.next_steps.build(tmp_path, root=tmp_path, now=now)["steps"][0]["why"]
        if phrase:
            assert phrase in why
        else:
            assert "Sun" not in why
        if flag is False:
            assert "closing in on the Sun" not in why


def test_open_items_give_no_dates():
    import re
    items = json.loads((P.next_steps.ROOT / "config/open_items.json").read_text())["items"]
    for i in items:
        assert not re.search(r"\d{4}-\d\d|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", " ".join((i["title"], i["why"], i["action"])))
