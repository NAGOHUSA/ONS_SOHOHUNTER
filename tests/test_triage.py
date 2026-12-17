import json
from datetime import datetime, timezone

import numpy as np
from PIL import Image

from hunter.catalog.sungrazer import Report
from hunter.triage import build_detections, point_test, triage


def tile(kind):
    rng = np.random.default_rng(1)
    t = 60 + rng.normal(0, 8, (48, 48))
    yy, xx = np.mgrid[0:48, 0:48]
    if kind == "dot":
        t += 150 * np.exp(-((xx - 24) ** 2 + (yy - 24) ** 2) / 1.5)
    if kind == "line":
        t += 120 * np.exp(-((xx - 24) ** 2) / 3.0)
    return np.clip(t, 0, 255).astype(np.uint8)


def cand(cid="CCOR2-1", **kw):
    c = {"id": cid, "instrument": "CCOR2", "class": "candidate", "tier": "strong", "score": 80.0, "n": 8, "opportunities": 9, "span_min": 120,
         "first": "2026-12-15T09:30:14Z", "last": "2026-12-15T11:30:14Z", "flags": [], "group": None, "match": None,
         "motion": {"speed_px_h": 11.0, "r_rsun": [9.0, 7.5], "sunward": True}, "strip": {"file": f"{cid}.png"},
         "positions": [{"t": "2026-12-15T09:30:14Z", "x": 414.0, "y": 724.0}, {"t": "2026-12-15T10:00:14Z", "x": 414.0, "y": 717.5}]}
    return {**c, **kw}


def test_point_test_tells_a_dot_from_a_line():
    assert point_test(tile("dot"))[0] > 5 and point_test(tile("dot"))[1] < 0.35
    assert point_test(tile("line"))[1] > 0.35


def test_triage_gives_reasons(tmp_path):
    Image.fromarray(tile("dot")).save(tmp_path / "a.png")
    assert triage(cand(), tmp_path / "a.png") == {"look": True, "why": []}
    t = triage(cand(flags=["chance_alignment_likely"], n=4, motion={"speed_px_h": 1, "r_rsun": [7.0, 7.1], "sunward": False}), tmp_path / "a.png")
    assert not t["look"] and len(t["why"]) == 3
    assert not triage(cand(), None)["look"]


def test_list_covers_all_cameras_once_and_picks_up_late_reports(tmp_path):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "strips").mkdir()
    for inst, runs in {"CCOR2": [[cand(score=70.0)], [cand(), cand("CCOR2-weak", tier="weak")]], "C3": [[cand("C3-1", instrument="C3")]]}.items():
        (tmp_path / "reports" / inst).mkdir(parents=True)
        for i, cs in enumerate(runs):
            for c in cs:
                Image.fromarray(tile("dot")).save(tmp_path / "strips" / f"{c['id']}.png")
            (tmp_path / "reports" / inst / f"{i}.json").write_text(json.dumps({"window": {"end": now}, "candidates": cs}))
    rep = Report("report_nu_1", "/report/x", datetime(2026, 12, 15, tzinfo=timezone.utc), "CCOR2", "Potential Comet", "Kreutz",
                 [(9, 30, 828.0, 1384.0), (10, 0, 828.0, 1371.0)])
    d = {x["id"]: x for x in build_detections(tmp_path, reports=[rep])["detections"]}
    assert set(d) == {"CCOR2-1", "C3-1"}                                  # one entry each, weak ones left out
    assert d["CCOR2-1"]["score"] == 80.0 and d["CCOR2-1"]["runs"] == 2
    assert d["CCOR2-1"]["class"] == "reported" and d["CCOR2-1"]["match"]["note"] == "report_nu_1"
    assert d["C3-1"]["class"] == "candidate" and d["C3-1"]["look"]
    assert json.loads((tmp_path / "detections.json").read_text())["detections"]


def test_a_reported_comet_is_followed_for_hours_and_across_cameras():
    """2026-12-17: the comet of report_zy_20261217091925 (last position 12:45) came back as new at 17:15."""
    from hunter.triage import late_reports, link_cameras
    rep = Report("report_zy_1", "/report/y", datetime(2026, 12, 17, tzinfo=timezone.utc), "CCOR2", "Potential Comet", "Kreutz",
                 [(9, 30, 813.0, 1520.0), (12, 15, 812.0, 1468.0), (12, 45, 812.0, 1458.0)])
    lines = ["1715 811 1369", "1730 813 1364", "1800 812 1354", "1815 812 1348", "1845 812 1338", "1930 814 1324", "1945 814 1317"]
    p2 = [{"t": f"2026-12-17T{a[:2]}:{a[2:4]}:14Z", "x": int(a.split()[1]) / 2, "y": int(a.split()[2]) / 2 + 32} for a in lines]
    other = [{**p, "x": p["x"] + 60} for p in p2]
    cal = {"sun_center": [502.6, 524.7], "rsun_px": 20.0, "roll_used_deg": 0.0}
    es = [{"id": i, "instrument": cam, "class": "candidate", "look": True, "match": None}
          for i, cam in (("a", "CCOR2"), ("b", "CCOR2"), ("c", "CCOR1"), ("d", "CCOR1"))]
    pos = {"a": p2, "b": other, "c": [{**p, "x": p["x"] + 2} for p in p2], "d": other}
    assert late_reports(es, pos, [rep]) == 1
    assert es[0]["class"] == "reported" and es[1]["class"] == "candidate"
    link_cameras(es, pos, dict.fromkeys("abcd", cal))
    assert es[2]["class"] == "reported" and es[2]["same_as"]["instrument"] == "CCOR2"
    assert es[3]["class"] == "candidate" and es[3]["same_as"]["id"] == "b"        # unreported pair: linked, still worth a look


def test_one_cosmic_ray_on_an_empty_path_is_not_worth_a_look(tmp_path):
    Image.fromarray(tile("dot")).save(tmp_path / "a.png")
    pos = lambda snrs: [{"t": "2026-12-14T15:18:00Z", "x": 1.0, "y": 1.0, "snr": s} for s in snrs]
    bad = triage(cand(positions=pos([5.4, 5.2, 4.7, 4.6, 23.8, 4.9])), tmp_path / "a.png")       # C3, 2026-12-14
    assert not bad["look"] and "single frame" in bad["why"][0]
    assert triage(cand(positions=pos([6.4, 7.0, 5.9, 8.8, 11.5, 12.0])), tmp_path / "a.png")["look"]


def test_old_hourly_reports_are_thinned_but_finds_are_kept(tmp_path):
    from datetime import timedelta
    from hunter.store import thin_reports
    d = tmp_path / "reports" / "CCOR2"
    d.mkdir(parents=True)
    now = datetime.now(timezone.utc)
    for h in range(0, 120):
        end = now - timedelta(hours=h)
        cs = [{"class": "reported"}] if h == 100 else [{"class": "candidate"}]
        (d / f"CCOR2-{end:%Y%m%dT%H%MZ}.json").write_text(json.dumps({"window": {"end": f"{end:%Y-%m-%dT%H:%M:%SZ}"}, "candidates": cs}))
    thin_reports(tmp_path)
    left = sorted(d.glob("*.json"))
    assert (d / f"CCOR2-{now - timedelta(hours=100):%Y%m%dT%H%MZ}.json").exists()
    assert 72 + 12 <= len(left) <= 72 + 14                  # 3 days in full, then every 4th hour, plus the find
