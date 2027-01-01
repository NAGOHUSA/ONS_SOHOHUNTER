import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_status as S


def page(rid, names=()):
    e = "<div>Endorsements</div>" + "".join(f"<div>{n}</div>" for n in names) if names else ""
    return f"<h1>{rid}</h1>{e}<div>Post date</div><div>x</div><a>Endorse this Report</a>"


def test_names_are_read_and_odd_pages_refused():
    assert S.endorsers(page("report_gh_1", ["A &amp; B", "C D"]), "report_gh_1") == ["A & B", "C D"]
    assert S.endorsers(page("report_gh_1"), "report_gh_1") == []
    with pytest.raises(ValueError):
        S.endorsers("<p>Down for maintenance</p>", "report_gh_1")


def test_only_the_changed_entry_of_the_real_file_is_touched(tmp_path):
    f = tmp_path / "reports.json"
    shutil.copy(ROOT / "web/submitted/reports.json", f)
    before = json.loads(f.read_text())["reports"]
    now = {r["url"]: page(r["id"], r.get("endorsed_by") or ()) for r in before}
    text = f.read_text()
    assert S.update(f, now.__getitem__, 0) == ([], 0) and f.read_text() == text
    for k in (0, len(before) - 1):
        now[before[k]["url"]] = page(before[k]["id"], ["New Person", "Zoë"])
    now[before[1]["url"]] = "error"
    news, failed = S.update(f, now.__getitem__, 0, 0)
    assert [r["id"] for r, _ in news] == [before[0]["id"], before[-1]["id"]] and failed == 1
    want = [dict(r) for r in before]
    for k in (0, -1):
        want[k] |= {"status": "endorsed", "endorsed_by": ["New Person", "Zoë"], "endorsed_at": "1970-01-01T00:00:00Z"}
    assert json.loads(f.read_text())["reports"] == want
    now = {r["url"]: page(r["id"], r.get("endorsed_by") or ()) for r in want}
    now[before[0]["url"]] = page(before[0]["id"], ["Zoë"])                                  # a name went: not news, the time stays
    news, _ = S.update(f, now.__getitem__, 0, 86400)
    first = json.loads(f.read_text())["reports"][0]
    assert news[0][1] == [] and first["endorsed_by"] == ["Zoë"] and first["endorsed_at"] == "1970-01-01T00:00:00Z"
    f.write_text(S.set_names(f.read_text(), before[1]["id"], ["X"]))
    assert json.loads(f.read_text())["reports"][1]["endorsed_by"] == ["X"]
