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


def test_detections_keep_single_frame_snr_for_the_bright_alert(tmp_path):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "strips").mkdir()
    (tmp_path / "reports" / "C3").mkdir(parents=True)
    c = cand("C3-1", instrument="C3", evidence={"median_snr": 22.5, "compactness": 0.8})
    Image.fromarray(tile("dot")).save(tmp_path / "strips" / "C3-1.png")
    (tmp_path / "reports" / "C3" / "0.json").write_text(json.dumps({"window": {"end": now}, "candidates": [c]}))
    d = build_detections(tmp_path)["detections"][0]
    assert d["snr"] == 22.5 and d["compactness"] == 0.8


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


def test_a_report_with_swapped_rows_still_matches():
    """2026-12-30: C2-20261230-1824-0714-0333 stayed "new" although report_bb_20261230175550 has the same positions."""
    from hunter.triage import late_reports
    rep = Report("report_bb_1", "/report/b", datetime(2026, 12, 30, tzinfo=timezone.utc), "C2", "Potential Comet", "Kracht",
                 [(20, 12, 869.0, 320.0), (20, 0, 854.0, 321.0), (20, 24, 886.0, 319.0), (20, 36, 902.0, 318.0), (20, 48, 918.0, 316.0),
                  (21, 0, 934.0, 315.0), (21, 12, 949.0, 314.0), (21, 48, 995.0, 311.0)])
    track = [("18:24", 714.1, 332.5), ("19:12", 783.0, 326.1), ("20:00", 853.0, 320.9), ("20:12", 868.7, 320.3),
             ("20:36", 902.1, 318.0), ("21:00", 933.9, 315.1), ("21:12", 949.2, 314.1), ("21:48", 995.2, 310.7)]
    e = {"id": "a", "instrument": "C2", "class": "candidate", "look": False, "match": None, "group": "Kracht"}
    assert late_reports([e], {"a": [{"t": f"2026-12-30T{t}:00Z", "x": x, "y": y} for t, x, y in track]}, [rep]) == 1
    assert e["match"]["note"] == "report_bb_1"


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


def _c2_2026_12_18():
    """Track C2-20261218-0136-0156-0924: the comet Worachate Boonplod had filed the evening before with one position."""
    rows = [("01:36", 155.81, 923.51), ("02:00", 158.89, 904.43), ("02:24", 162.52, 884.92),
            ("02:48", 166.49, 864.85), ("03:12", 170.65, 844.89), ("03:24", 173.18, 834.68)]
    return [{"t": f"2026-12-18T{t}:00Z", "x": x, "y": y} for t, x, y in rows]


def test_a_report_with_one_position_is_matched():
    from hunter.triage import late_reports
    one = lambda frame, group="Kreutz", day=17: Report("report_wb_1", "/report/z", datetime(2026, 12, day, tzinfo=timezone.utc), "C2",
                                                       "Known Comet Now Entering", group, [frame])

    def cls(rep, group="Kreutz"):
        e = {"id": "a", "instrument": "C2", "class": "candidate", "look": True, "match": None, "group": group}
        late_reports([e], {"a": _c2_2026_12_18()}, [rep])
        return e["class"]
    assert cls(one((23, 36, 143.0, 1016.0))) == "reported"                  # 2 h before the first detection
    assert cls(one((23, 36, 143.0, 1016.0)), None) == "reported"            # candidate without a group
    assert cls(one((2, 24, 163.0, 885.0), day=18)) == "reported"            # inside the track
    assert cls(one((23, 36, 183.0, 1016.0))) == "candidate"                 # wrong place
    assert cls(one((22, 36, 143.0, 1016.0))) == "candidate"                 # right place, wrong time
    assert cls(one((23, 36, 143.0, 1016.0), "Meyer")) == "candidate"        # another comet group
    assert cls(one((23, 36, 143.0, 1016.0), day=15)) == "candidate"         # days away


def test_late_matches_reach_the_run_reports(tmp_path):
    from hunter.triage import write_back
    d = tmp_path / "reports" / "CCOR2"
    d.mkdir(parents=True)
    rep = {"run_id": "r1", "summary": {"candidates": 2, "strong": 2, "possible": 0, "known_or_reported": 0, "top_score": 80.0},
           "candidates": [cand(), cand("CCOR2-2")]}
    for p in (d / "r1.json", tmp_path / "latest_CCOR2.json"):
        p.write_text(json.dumps(rep))
    match = {"name": "Known Comet Now Entering (Kreutz)", "kind": "report", "ref": "https://x", "note": "report_wb_1"}
    fixed = write_back(tmp_path, [{"id": "CCOR2-1", "class": "reported", "match": match}, {"id": "CCOR2-2", "class": "candidate", "match": None}])
    assert fixed["r1"] == {"candidates": 2, "strong": 1, "possible": 0, "known_or_reported": 1, "top_score": 80.0}
    for p in (d / "r1.json", tmp_path / "latest_CCOR2.json"):
        got = json.loads(p.read_text())
        assert [c["class"] for c in got["candidates"]] == ["reported", "candidate"] and got["summary"]["strong"] == 1
    assert write_back(tmp_path, []) == {}


def test_a_faint_star_in_some_frames_is_not_a_lead():
    from hunter.triage import rides_with_stars
    cal = {"star_drift_px_h": {"measured": [3.194, 0.02]}}
    c = {"motion": {"vx_px_h": 3.28, "vy_px_h": 0.47}, "evidence": {"speed_vs_freefall": 0.17}}      # CCOR-2, 2026-12-28
    assert rides_with_stars(c, cal)
    assert not rides_with_stars({**c, "motion": {"vx_px_h": 3.28, "vy_px_h": 2.0}}, cal)
    assert not rides_with_stars({**c, "evidence": {"speed_vs_freefall": 0.6}}, cal)
    assert not rides_with_stars(c, None)


def _kracht_2026_12_29():
    """report_wm_20261229111031 (last position 15:30) and what CCOR-2 found again from 22:45 on, 4 px/h faster."""
    rep = Report("report_wm_1", "/report/z", datetime(2026, 12, 29, tzinfo=timezone.utc), "CCOR2", "Potential Comet", None,
                 [(13, 45, 229, 1079), (14, 0, 234, 1077), (14, 15, 239, 1076), (14, 30, 244, 1074), (14, 45, 249, 1072),
                  (15, 0, 254, 1071), (15, 15, 259, 1069), (15, 30, 264, 1067)])
    found = [("29T22:45", 222.18, 540.05), ("29T23:15", 228.86, 538.97), ("29T23:30", 232.9, 537.9), ("29T23:45", 235.94, 536.94),
             ("30T00:00", 240.06, 535.71), ("30T00:15", 243.19, 534.64), ("30T00:30", 247.03, 534.15)]
    return rep, [{"t": f"2026-12-{t}:14Z", "x": x, "y": y} for t, x, y in found]


CCOR2_CAL = {"sun_center": [502.88, 524.46], "rsun_px": 20.28, "roll_used_deg": -0.28}


def test_a_reported_comet_is_recognised_after_it_sped_up():
    from hunter.triage import fallen_reports, late_reports
    rep, pos = _kracht_2026_12_29()

    def cls(p, r=rep):
        e = {"id": "a", "instrument": "CCOR2", "class": "candidate", "look": True, "match": None}
        late_reports([e], {"a": p}, [r])
        fallen_reports([e], {"a": p}, {"a": CCOR2_CAL}, [r])
        return e["class"]
    assert cls(pos) == "reported"
    assert cls([{**p, "y": p["y"] + 14} for p in pos]) == "candidate"               # beside the path
    assert cls([{**p, "x": p["x"] - 14} for p in pos]) == "candidate"               # another member, an hour behind on the same path
    back = [{**p, "x": q["x"], "y": q["y"]} for p, q in zip(pos, reversed(pos))]
    assert cls(back) == "candidate"                                                  # going the other way


def test_an_object_keeps_the_positions_of_all_its_runs():
    from hunter.triage import merge_positions
    p = [{"t": f"2026-12-29T{h:02d}:00:00Z", "x": 10.0 * h, "y": 5.0} for h in range(10)]
    assert len(merge_positions([p[:6], p[3:9]])) == 9
    assert len(merge_positions([p[:6], [{**q, "x": q["x"] + 40} for q in p[3:9]]])) == 6      # same id, another track


def test_runs_every_20_minutes_are_thinned_to_hourly(tmp_path):
    from datetime import timedelta
    from hunter.store import thin_reports
    d = tmp_path / "reports" / "CCOR2"
    d.mkdir(parents=True)
    now = datetime.now(timezone.utc)
    names = {}
    for i in range(0, 72):
        end = now - timedelta(minutes=20 * i)
        cs = [{"id": "known", "class": "known"}] + ([{"id": "once", "class": "candidate", "tier": "strong"}] if i == 52 else [])
        names[i] = d / f"CCOR2-{end:%Y%m%dT%H%MZ}.json"
        names[i].write_text(json.dumps({"window": {"end": f"{end:%Y-%m-%dT%H:%M:%SZ}"}, "candidates": cs}))
    thin_reports(tmp_path)
    assert all(names[i].exists() for i in range(36)) and names[52].exists()
    assert 36 + 12 <= len(list(d.glob("*.json"))) <= 36 + 15


def test_a_cleared_alert_leaves_the_work_list(tmp_path):
    import hashlib
    import json
    from hunter.triage import clear_checked
    f = tmp_path / "cleared.json"
    f.write_text(json.dumps({"cleared": {hashlib.sha256(b"a").hexdigest(): "checked by hand"}}))
    es = [{"id": "a", "class": "candidate", "look": True, "early": 2, "why": []}, {"id": "b", "class": "candidate", "look": True, "why": []}]
    assert clear_checked(es, f) == 1
    assert es[0] == {"id": "a", "class": "candidate", "look": False, "why": ["checked by hand"], "cleared": True}
    assert es[1]["look"]
    assert clear_checked(es, tmp_path / "missing.json") == 0
