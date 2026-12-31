import json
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


def test_the_second_camera_is_mentioned():
    say = lambda s: A.compose(A.new_leads([det(1, method="stacked", second=s)], [], NOW))[0][1]
    assert "both NOAA cameras" in say({"camera": "CCOR1", "state": "seen", "sigma": 4.5, "paths": 201}) and "201 paths" in say({"camera": "CCOR1", "state": "seen", "sigma": 4.5, "paths": 201})
    assert "does not rule it out" in say({"camera": "CCOR1", "state": "not_seen"})
    assert "CCOR-1" not in say({"camera": "CCOR1", "state": "no_view"})


def test_a_flood_is_one_calm_message():
    msgs = A.compose(A.new_leads([det(i) for i in range(6)], [], NOW))
    assert len(msgs) == 1 and "camera" in msgs[0][0]


def run_main(monkeypatch, tmp_path, delivered):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "detections.json").write_text(json.dumps({"detections": [det(1, last=now)]}))
    sent = []
    monkeypatch.setattr(A.notify, "send", lambda *a, **k: sent.append((a, k)) or delivered)
    monkeypatch.setattr(sys, "argv", ["alert_leads", "--data", str(tmp_path), "--memory", str(tmp_path / "m/announced.json")])
    A.main()
    return sent


def test_alert_goes_out_once_and_the_public_log_stays_silent(monkeypatch, tmp_path, capsys):
    sent = run_main(monkeypatch, tmp_path, {"phone": True, "email": False})
    (title, text, link), k = sent[0]
    assert title == "LOOK NOW: CCOR2-1" and k["urgent"] and link.endswith("id=CCOR2-1&run=r.json")
    assert "@" not in text and "**" not in text and link not in text
    assert not run_main(monkeypatch, tmp_path, {"phone": True})
    assert "CCOR2" not in capsys.readouterr().out


def test_undelivered_alert_is_tried_again(monkeypatch, tmp_path):
    for nothing in ({}, {"phone": False}):
        assert run_main(monkeypatch, tmp_path, nothing)
    assert run_main(monkeypatch, tmp_path, {"phone": True})


def test_channels_are_independent_and_leak_nothing(monkeypatch, capsys):
    for k, v in {"NTFY_TOPIC": "secret-topic", "ALERT_EMAIL": "me@example.com", "ALERT_EMAIL_APP_PASSWORD": "ab cd"}.items():
        monkeypatch.setenv(k, v)
    got = []

    class Mail:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def login(self, u, p): got.append((u, p))
        def send_message(self, m): got.append(m)

    def down(*a, **k): raise OSError("secret-topic unreachable")
    monkeypatch.setattr(A.notify.smtplib, "SMTP_SSL", Mail)
    monkeypatch.setattr(A.notify.urllib.request, "urlopen", down)
    assert A.notify.send("LOOK NOW: X", "hi", "https://x/", True) == {"phone": False, "email": True}
    assert got[0] == ("me@example.com", "abcd") and got[1]["Subject"] == "[COMET ALERT] LOOK NOW: X"
    assert "secret-topic" not in capsys.readouterr().out
    monkeypatch.delenv("NTFY_TOPIC"); monkeypatch.delenv("ALERT_EMAIL")
    assert A.notify.send("t", "x", "l") == {}
