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
    row = {"class": "candidate", "tier": "strong", "last": "2026-12-28T10:18:00Z", "run": "reports/r.json"}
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
    assert len(doc["comets"]["leads"]) == 1 and doc["comets"]["leads"][0]["score"] == 91        # the ruled-out 99 is only a count
    assert doc["comets"]["ruled_out"] == 1 and doc["comets"]["reasons"] == [["streaks, like cosmic rays", 1]]
    hidden = json.dumps([doc["comets"]["leads"], doc["deepsky"]["leads"]])
    for secret in ("685", "625", "0842", "2026-12", "11.5", "77.1", "38.3", "14.4", "58785", "2019", "258.9", "0.571", "ds-lead", "C3-2026"):
        assert secret not in hidden, secret
    assert "strip" not in doc["deepsky"]["leads"][0] and "ra0" not in json.dumps(doc)
    k = doc["deepsky"]["known"][0]
    assert k["match"]["designation"] == "9098 Toshihiko" and (tmp_path / "public/img" / k["strip"]["img"]).exists()
    assert all((tmp_path / "public/img" / f["img"]).exists() for f in doc["comets"]["frames"])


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
