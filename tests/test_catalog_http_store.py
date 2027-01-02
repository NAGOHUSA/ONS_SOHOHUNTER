import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hunter import geometry as G
from hunter.catalog import FieldContext, KnownObject, match_known
from hunter.catalog import horizons as H
from hunter.catalog.manual import ManualProvider
from hunter.catalog.stars import BrightStarProvider
from hunter.catalog.sungrazer import Report, SungrazerReportsProvider, parse_detail, parse_listing, to_upper_left_1024
from hunter.config import for_instrument, load_config
from hunter.http import HttpClient, HttpError
from hunter.report import candidate_id, inherit_ids, write_json
from hunter.store import prune, rebuild_index

UTC = timezone.utc
FIX = Path(__file__).parent / "fixtures"


def _ctx(inst="C3"):
    scale, ctr = (56.0, (505.5, 530.2)) if inst == "C3" else (11.9, (512.5, 518.9))
    sun = G.SunState(256.5510658, -0.0225712, 0.97660764, 0.042021, "horizons-soho", "j2000")
    return FieldContext(inst, G.Camera(scale, ctr), sun, datetime(2026, 12, 9, 0, 6, tzinfo=UTC), datetime(2026, 12, 9, 7, 54, tzinfo=UTC))


# ---- known objects ---------------------------------------------------------
def test_known_object_interpolates_and_extrapolates_briefly():
    t0 = datetime(2026, 12, 9, 4, 30, tzinfo=UTC)
    o = KnownObject("x", "report", "t", [t0, t0 + timedelta(minutes=24)], [309, 313], [452, 454])
    assert o.position(t0 + timedelta(minutes=12)) == pytest.approx((311, 453))
    assert o.position(t0 + timedelta(minutes=48)) == pytest.approx((317, 456))
    assert o.position(t0 + timedelta(hours=5)) is None


def test_match_known_needs_two_epochs_and_skips_stars():
    t0 = datetime(2026, 12, 9, 4, 30, tzinfo=UTC)
    times = [t0 + timedelta(minutes=12 * k) for k in range(4)]
    xs, ys = [309 + 2 * k for k in range(4)], [452 + k for k in range(4)]
    rep = KnownObject("reported", "report", "t", [t0, times[-1]], [310, 316], [452, 455])
    star = KnownObject("star", "star", "t", [t0, times[-1]], [309, 315], [452, 455])
    far = KnownObject("far", "planet", "t", [t0, times[-1]], [600, 610], [100, 100])
    hit = match_known(times, xs, ys, [star, far, rep], 6.0)
    assert hit and hit[0].name == "reported" and hit[1] < 2.0
    assert match_known(times, xs, ys, [star, far], 6.0) is None
    assert match_known(times[:1], xs[:1], ys[:1], [KnownObject("one", "manual", "t", [t0], [309], [452])], 6.0) is None


def test_sungrazer_listing_fixture():
    reports = parse_listing((FIX / "sungrazer_listing.html").read_text())
    by_id = {r.rid: r for r in reports}
    r = by_id["report_wb_20261209003445"]
    assert r.camera == "C3" and r.sighting == "Known Comet Now Entering" and r.group == "Non-Group"
    assert r.frames == [(4, 30, 309.0, 452.0), (4, 42, 311.0, 453.0), (4, 54, 313.0, 454.0)]
    assert by_id["report_wb_20261209110241"].camera == "C2"
    assert any(r.sighting == "Retracting Report" and not r.frames for r in reports)
    assert len(reports) == len(by_id)                      # no duplicates


def test_sungrazer_detail_and_coordinate_normalisation():
    rep = parse_detail((FIX / "sungrazer_detail.html").read_text(), Report("r", "/report/x", None, "C3", None, None, []))
    assert rep.size == 1024 and rep.origin == "Upper Left"
    assert to_upper_left_1024(rep, 309, 452) == (309, 452)
    assert to_upper_left_1024(Report("r", "", None, "C3", None, None, [], 512, "Lower Left"), 100, 100) == (200.0, 822.0)


def test_sungrazer_provider_filters_by_camera_and_date(monkeypatch):
    class FakeHttp:
        def get_text(self, url, **kw):
            return (FIX / ("sungrazer_detail.html" if "/report/" in url else "sungrazer_listing.html")).read_text()
    objs = SungrazerReportsProvider(FakeHttp()).objects(_ctx("C3"))
    assert [o.note for o in objs] == ["report_wb_20261209003445"]
    assert objs[0].times[0] == datetime(2026, 12, 9, 4, 30, tzinfo=UTC) and objs[0].x[0] == 309
    assert objs[0].ref.endswith("/report/reportwb20261209003445")
    assert [o.note for o in SungrazerReportsProvider(FakeHttp()).objects(_ctx("C2"))] == ["report_wb_20261209110241"]


def test_report_rows_out_of_order_are_not_a_new_day():
    from hunter.catalog.sungrazer import frame_times
    day = datetime(2026, 12, 30, tzinfo=UTC)
    when = lambda *hhmm: [t.strftime("%d %H%M") for t, _, _ in
                          frame_times(Report("r", "", day, "C2", None, None, [(h // 100, h % 100, float(i), 0.0) for i, h in enumerate(hhmm)]))]
    # report_bb_20261230175550 as filed: one swapped row put the other seven on 12-31 and hid a reported comet
    assert when(2012, 2000, 2024, 2148) == ["30 2000", "30 2012", "30 2024", "30 2148"]
    assert when(1200, 1148, 1136) == ["30 1136", "30 1148", "30 1200"]                        # newest first
    assert when(2300, 2348, 12, 100) == ["30 2300", "30 2348", "31 0012", "31 0100"]          # a real midnight
    assert when(2350, 10, 2355, 20) == ["30 2350", "30 2355", "31 0010", "31 0020"]           # both


def test_horizons_parser_and_sun_state():
    class FakeHttp:
        def get_text(self, url, **kw):
            return (FIX / "horizons_sun.txt").read_text()
    s = H.sun_state(FakeHttp(), datetime(2026, 12, 9, 4, 0, tzinfo=UTC))
    assert s.lon_deg == pytest.approx(256.5300556) and s.frame == "j2000" and s.source == "horizons-soho"
    assert s.rate_deg_h == pytest.approx(0.04202, abs=1e-4)
    assert s.dist_au == pytest.approx(0.9766, abs=1e-3)


def test_horizons_error_is_raised_not_swallowed():
    class FakeHttp:
        def get_text(self, url, **kw):
            return "API VERSION: 1.2\nNo matches found.\n"
    with pytest.raises(HttpError):
        H._query(FakeHttp(), "DES=nope", datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 9, 1, tzinfo=UTC), "1h")


def test_bright_stars_in_field():
    names = {o.name for o in BrightStarProvider().objects(_ctx("C3"))}
    assert {"Antares", "tau Sco", "theta Oph", "Sabik"} <= names and "Regulus" not in names
    assert not names & {"Elnath", "Aldebaran", "zeta Tau"}, "stars 180 deg from the Sun must not be mirrored into the field"


def test_manual_provider(tmp_path):
    p = tmp_path / "known.json"
    p.write_text(json.dumps({"objects": [{"name": "C/2026 X1", "instrument": "C3", "positions": [
        {"t": "2026-12-09T04:30:00Z", "x": 309, "y": 452}, {"t": "2026-12-09T04:54:00Z", "x": 313, "y": 454}]},
        {"name": "other cam", "instrument": "C2", "positions": [{"t": "2026-12-09T04:30:00Z", "x": 1, "y": 1}]}]}))
    objs = ManualProvider(p).objects(_ctx("C3"))
    assert [o.name for o in objs] == ["C/2026 X1"]
    assert ManualProvider(tmp_path / "missing.json").objects(_ctx("C3")) == []


# ---- http ------------------------------------------------------------------
class _Resp(io.BytesIO):
    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_http_retries_then_succeeds(monkeypatch, tmp_path):
    calls = {"n": 0}

    def fake(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("boom")
        return _Resp(b"ok", {"ETag": '"abc"'})
    monkeypatch.setattr("urllib.request.urlopen", fake)
    c = HttpClient(cache_dir=tmp_path, backoff=0.0, min_interval=0.0)
    assert c.get("https://example.test/a") == b"ok" and calls["n"] == 3


def test_http_404_is_not_retried(monkeypatch, tmp_path):
    calls = {"n": 0}

    def fake(req, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
    monkeypatch.setattr("urllib.request.urlopen", fake)
    with pytest.raises(HttpError) as e:
        HttpClient(cache_dir=tmp_path, backoff=0.0, min_interval=0.0).get("https://example.test/missing")
    assert e.value.status == 404 and calls["n"] == 1


def test_http_serves_stale_cache_when_upstream_is_down(monkeypatch, tmp_path):
    state = {"up": True}

    def fake(req, timeout=None):
        if state["up"]:
            return _Resp(b"fresh")
        raise urllib.error.URLError("down")
    monkeypatch.setattr("urllib.request.urlopen", fake)
    c = HttpClient(cache_dir=tmp_path, backoff=0.0, min_interval=0.0, retries=1)
    assert c.get("https://example.test/x") == b"fresh"
    state["up"] = False
    assert c.get("https://example.test/x") == b"fresh"            # outage: stale copy, no exception
    with pytest.raises(HttpError):
        c.get("https://example.test/never-seen")


def test_http_max_age_none_never_hits_network_again(monkeypatch, tmp_path):
    calls = {"n": 0}

    def fake(req, timeout=None):
        calls["n"] += 1
        return _Resp(b"frame")
    monkeypatch.setattr("urllib.request.urlopen", fake)
    c = HttpClient(cache_dir=tmp_path, min_interval=0.0)
    c.get("https://example.test/f.jpg", max_age=None)
    c.get("https://example.test/f.jpg", max_age=None)
    assert calls["n"] == 1


def test_download_rejects_truncated_files(monkeypatch, tmp_path):
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: _Resp(b"tiny"))
    with pytest.raises(HttpError):
        HttpClient(min_interval=0.0).download("https://example.test/f.jpg", tmp_path / "f.jpg", min_bytes=1000)
    assert not (tmp_path / "f.jpg").exists()


# ---- ids, store, config -----------------------------------------------------
def test_ids_are_inherited_across_overlapping_runs():
    old = [{"id": "C3-20261209-0430-0309-0452", "positions": [{"t": "T1", "x": 309.0, "y": 452.0}, {"t": "T2", "x": 311.4, "y": 453.2}]}]
    new = [{"id": candidate_id("C3", datetime(2026, 12, 9, 4, 42, tzinfo=UTC), 311.5, 453.0),
            "positions": [{"t": "T1", "x": 309.3, "y": 452.4}, {"t": "T2", "x": 311.5, "y": 453.0}, {"t": "T3", "x": 314, "y": 455}]},
           {"id": "C3-other", "positions": [{"t": "T1", "x": 700.0, "y": 100.0}, {"t": "T2", "x": 702.0, "y": 101.0}]}]
    inherit_ids(new, old)
    assert new[0]["id"] == "C3-20261209-0430-0309-0452" and new[1]["id"] == "C3-other"


def _fake_report(run_id, end, ids):
    return {"run_id": run_id, "instrument": "C3", "window": {"start": end, "end": end, "frames": 30},
            "summary": {"candidates": len(ids), "strong": 0, "possible": 0, "known_or_reported": 0, "top_score": 0},
            "candidates": [{"id": i} for i in ids]}


def test_index_and_prune(tmp_path):
    now = datetime.now(UTC)
    fresh, stale = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"), (now - timedelta(days=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json(tmp_path / "reports/C3/new.json", _fake_report("new", fresh, ["keep"]))
    write_json(tmp_path / "reports/C3/old.json", _fake_report("old", stale, ["drop"]))
    (tmp_path / "strips").mkdir()
    for n in ("keep", "drop", "orphan"):
        (tmp_path / f"strips/{n}.png").write_bytes(b"x")
    (tmp_path / "frames/C3").mkdir(parents=True)
    for k in range(6):
        (tmp_path / f"frames/C3/2026120{k}_0000_c3_1024.webp").write_bytes(b"x")
    removed = prune(tmp_path, keep_days=30, keep_frames=4)
    assert removed == {"reports": 1, "strips": 2, "frames": 2, "sweeps": 0}
    idx = rebuild_index(tmp_path)
    assert idx["instruments"]["C3"]["latest"] == "reports/C3/new.json" and len(idx["instruments"]["C3"]["runs"]) == 1
    assert sorted(p.name for p in (tmp_path / "frames/C3").iterdir())[0].startswith("20261202")


def test_config_overrides(tmp_path):
    p = tmp_path / "h.toml"
    p.write_text("window_hours = 6.0\n[detect]\nk_detect = 5.0\n[C2.track]\nmin_points = 6\n")
    cfg = load_config(p)
    assert cfg.window_hours == 6.0 and cfg.detect.k_detect == 5.0 and cfg.track.min_points == 4
    assert for_instrument(cfg, "C2").track.min_points == 6 and for_instrument(cfg, "C3").track.min_points == 4
    p.write_text("[bright]\nmin_median_snr = 25.0\nmax_sends = 2\n")
    cfg = load_config(p)
    assert cfg.bright.min_median_snr == 25.0 and cfg.bright.max_sends == 2 and cfg.bright.min_frames == 6
    bad = tmp_path / "bad.toml"
    bad.write_text("[detect]\nno_such_key = 1\n")
    with pytest.raises(KeyError):
        load_config(bad)
