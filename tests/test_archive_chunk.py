"""The archive search: shares cover every hour, and nothing it prints or keeps gives a find away."""
import importlib.util
from datetime import date, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("archive_chunk", ROOT / "scripts/archive_chunk.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def test_shares_cover_the_whole_time_without_a_hole():
    t = [(datetime.fromisoformat(a), datetime.fromisoformat(b)) for c in A.plan("2012-01-01", "2012-12-31") for a, b in A.parts(c)]
    assert t[0][0] <= datetime.fromisoformat("2012-01-01T00:00:00Z") and t[-1][1] >= datetime.fromisoformat("2013-01-01T00:00:00Z")
    assert all((p[1] - q[0]).total_seconds() == 7200 for p, q in zip(t, t[1:]))
    assert max((b - a).days for a, b in t) < 7                      # the sweep refuses more than 7 days


def test_plan_limits():
    assert A.plan("2026-12-20", "2027-06-01", today=date(2026, 12, 31)) == ["2026-12-20"]
    for bad in (("1990-01-01", "2012-01-01"), ("2013-01-01", "2012-01-01"), ("1996-01-01", "2026-01-01")):
        with pytest.raises(SystemExit):
            A.plan(*bad)


def test_workflow_is_manual_quiet_and_locked():
    y = (ROOT / ".github/workflows/archive_search.yml").read_text()
    assert "schedule:" not in y and "max-parallel: 6" in y and "contents: read" in y and "write" not in y.split("jobs:")[0].split("permissions:")[1]
    assert "path: ${{ runner.temp }}/out/site-data.enc" in y and "secrets." not in y
