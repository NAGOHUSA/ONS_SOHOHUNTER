import json
import sys
from datetime import datetime, timedelta, timezone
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


def bright(**k):
    return det(1, **{"n": 8, "score": 88.0, "snr": 24.0, "followup": {"state": "passed"}, **k})


def test_bright_candidate_is_an_urgent_alert():
    d = bright()
    assert A.is_bright(d)
    assert A.new_bright([d], {}, NOW) == [d]
    title, text = A.compose_bright(d, [d], 1, A.bright_params())
    assert title == "BRIGHT COMET" and "single frames" in text and "24.0 sigma" in text
    assert "id=CCOR2-1" in text and "without a telescope" in text


def test_faint_stacked_find_is_not_a_bright_alert():
    faint = det(1, method="stacked", stacked={"sigma": 8.1, "control": 5.0}, n=20, score=82.0, snr=2.4,
                followup={"state": "passed"})
    assert not A.is_bright(faint)
    assert not A.new_bright([faint], {}, NOW)
    assert [x[0] for x in A.new_leads([faint], [], NOW)] == ["LOOK NOW"]


def test_known_or_catalog_matched_bright_comet_stays_quiet():
    known = bright(**{"class": "known", "match": {"name": "C/2026 X1", "kind": "comet"}})
    reported = bright(**{"class": "reported", "match": {"name": "report", "kind": "report"}})
    assert not A.is_bright(known) and not A.is_bright(reported)
    assert not A.new_bright([known, reported], {}, NOW)


def test_bright_alert_needs_followup_and_single_frame_signal():
    assert not A.is_bright(bright(followup={"state": "waiting"}))
    assert not A.is_bright(bright(snr=12.0))
    assert not A.is_bright(det(1, n=8, score=88.0, followup={"state": "passed"}))  # no snr on the list
    assert not A.is_bright(bright(look=False))
    assert not A.is_bright(bright(early=2, look=False))
    assert not A.is_bright(bright(joint={"shares": [4.0, 5.0]}))


def test_bright_repeat_and_dedup(monkeypatch, tmp_path):
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "detections.json").write_text(json.dumps({"detections": [bright(last=stamp)]}))
    sent = []
    monkeypatch.setattr(A.notify, "send", lambda *a, **k: sent.append((a, k)) or {"phone": True})
    monkeypatch.setattr(sys, "argv", ["alert_leads", "--data", str(tmp_path), "--memory", str(tmp_path / "m/announced.json")])
    A.main()
    titles = [a[0] for a, _ in sent]
    assert "BRIGHT COMET" in titles and "LOOK NOW: CCOR2-1" in titles
    bright_kw = next(k for a, k in sent if a[0] == "BRIGHT COMET")
    assert bright_kw["urgent"] and bright_kw["bright"] and bright_kw["tags"] == ["rotating_light", "comet"]
    sent.clear()
    A.main()
    assert not any(a[0] == "BRIGHT COMET" for a, _ in sent)          # same hunt window: no second ping
    mem = json.loads((tmp_path / "m/announced.json").read_text())
    rec = next(x for x in mem if isinstance(x, dict) and x.get("bright") == "CCOR2-1")
    rec["at"] = (now - timedelta(minutes=31)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "m/announced.json").write_text(json.dumps(mem))
    A.main()
    assert any(a[0] == "BRIGHT COMET" for a, _ in sent)
    rec = next(x for x in json.loads((tmp_path / "m/announced.json").read_text()) if isinstance(x, dict))
    rec["n"], rec["at"] = 3, (now - timedelta(minutes=31)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (tmp_path / "m/announced.json").write_text(json.dumps(["LOOK NOW: CCOR2-1", rec]))
    sent.clear()
    A.main()
    assert not sent                                                 # three sends already: stop
    (tmp_path / "detections.json").write_text(json.dumps({"detections": [bright(last=stamp, **{"class": "reported"})]}))
    rec["n"] = 1
    (tmp_path / "m/announced.json").write_text(json.dumps([rec]))
    A.main()
    assert not sent                                                 # filed: stop even if under the cap


def test_bright_ntfy_is_priority_five_and_leaks_nothing(monkeypatch, capsys):
    monkeypatch.setenv("NTFY_TOPIC", "secret-topic")
    got = []

    class Resp:
        def close(self): pass

    def capture(req, timeout=20):
        got.append(json.loads(req.data.decode()))
        return Resp()

    monkeypatch.setattr(A.notify.urllib.request, "urlopen", capture)
    assert A.notify.send("BRIGHT COMET", "look", "https://comets.ournightsky.us/", urgent=True,
                         tags=["rotating_light", "comet"], bright=True) == {"phone": True}
    assert got[0]["priority"] == 5 and got[0]["title"] == "BRIGHT COMET"
    assert got[0]["tags"] == ["rotating_light", "comet"]
    assert "secret-topic" not in capsys.readouterr().out
    monkeypatch.delenv("NTFY_TOPIC")
