from datetime import datetime, timedelta, timezone

from hunter.timeutil import cadence_report, iso, parse_frame_time, parse_iso, split_windows

UTC = timezone.utc


def test_parse_frame_names():
    assert parse_frame_time("20261209_0430_c3_1024.jpg") == datetime(2026, 12, 9, 4, 30, tzinfo=UTC)
    assert parse_frame_time("C2_20261128_1936_c2_1024.jpg") == datetime(2026, 11, 28, 19, 36, tzinfo=UTC)   # legacy name
    assert parse_frame_time("20261209_043015_x.png") == datetime(2026, 12, 9, 4, 30, 15, tzinfo=UTC)
    assert parse_frame_time("notaframe.jpg") is None
    assert parse_frame_time("20261340_9999_c3_1024.jpg") is None


def test_iso_roundtrip():
    t = datetime(2026, 12, 9, 4, 30, tzinfo=UTC)
    assert parse_iso(iso(t)) == t
    assert parse_iso("2026-12-09T04:30:00") == t


def test_cadence_gaps():
    t0 = datetime(2026, 12, 8, 0, 0, tzinfo=UTC)
    times = [t0 + timedelta(minutes=m) for m in (0, 12, 24, 36, 48, 96, 108)]
    rep = cadence_report(times, 12.0)
    assert rep["median_min"] == 12.0
    assert rep["gaps"] == [{"after": "2026-12-08T00:48:00Z", "minutes": 48.0}]
    assert cadence_report(times[:1], 12.0)["gaps"] == []


def test_split_windows_cover_and_overlap():
    a, b = datetime(2011, 12, 14, tzinfo=UTC), datetime(2011, 12, 15, 6, tzinfo=UTC)
    w = split_windows(a, b, 8.0, 2.0)
    assert w[0][0] == a and w[-1][1] == b
    for (s0, e0), (s1, e1) in zip(w, w[1:]):
        assert s1 < e0 and (e0 - s1) >= timedelta(hours=1.9)        # overlap
    assert split_windows(b, a, 8.0, 2.0) == []
