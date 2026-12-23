import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import alert_leads as A

NOW = datetime(2026, 12, 20, 20, tzinfo=timezone.utc)


def det(i, **k):
    return {"id": f"CCOR2-{i}", "instrument": "CCOR2", "class": "candidate", "look": True, "last": "2026-12-20T18:00:00Z", "run": "r.json", **k}


def test_each_lead_is_announced_once_per_level():
    early = det(1, look=False, early=2)
    assert [x[0] for x in A.new_leads([early], [], NOW)] == ["Early watch"]
    seen = ["Early watch: CCOR2-1"]
    assert not A.new_leads([early], seen, NOW)
    assert [x[0] for x in A.new_leads([det(1)], seen, NOW)] == ["LOOK NOW"]
    assert not A.new_leads([early, det(1)], seen + ["LOOK NOW: CCOR2-1"], NOW)


def test_reported_old_and_unlikely_ones_stay_quiet():
    ds = [det(1, **{"class": "reported"}), det(2, last="2026-12-20T02:00:00Z"), det(3, look=False), det(4, same_as={"id": "x"})]
    assert not A.new_leads(ds, [], NOW)


def test_a_flood_is_one_calm_message():
    msgs = A.compose(A.new_leads([det(i) for i in range(6)], [], NOW), "NAGOHUSA")
    assert len(msgs) == 1 and "camera" in msgs[0][0]
