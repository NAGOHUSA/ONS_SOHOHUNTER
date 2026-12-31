import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import freshness as F

NOW = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)


def files(**late):
    iso = lambda k: (NOW - timedelta(hours=late.get(k, 1))).isoformat()
    return {F.RUNS.rsplit("/", 1)[1]: {"workflow_runs": [{"created_at": iso("endorsed")}]}, "stream.json": {"comets": {"at": iso("comets")}, "deepsky": {"at": iso("deepsky")}}, "planets.json": {"last_scan": iso("planets")}, "videos.json": {"updated": iso("videos")},
            "comets-now.json": {"updated": iso("now")}, "sats.json": {"updated": NOW.timestamp() * 1000}, "comets-notes.json": {"_about": "x", "2P": {"mags": [["2027-01-20", 8]]}}}


def test_only_late_things_are_named():
    get = lambda d: lambda u: d[u.rsplit("/", 1)[1]]
    assert F.stale(NOW, get(files())) == []
    assert [x[0] for x in F.stale(NOW, get(files(comets=6, planets=20)))] == ["Comet scans", "Planet scans"]


def test_one_alert_a_day_and_hiccups_are_ignored(monkeypatch, tmp_path):
    sent, mem = [], tmp_path / "m.json"
    monkeypatch.setattr(F.notify, "send", lambda *a, **k: sent.append(a) or {"phone": True})
    bad = [("Planet scans", "last updated 20 hours ago", "l")]
    monkeypatch.setattr(F, "stale", lambda now: bad)
    F.main(mem), F.main(mem)
    assert len(sent) == 1
    bad[:] = []
    F.main(mem)
    assert json.loads(mem.read_text()) == {}
    bad[:] = [("Planet scans", "its file could not be read (URLError)", "l")]
    F.main(mem)
    assert len(sent) == 1
    F.main(mem)
    assert len(sent) == 2
