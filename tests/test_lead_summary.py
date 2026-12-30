import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lead_summary as LS

ID, SKY = "C3-20261230-0600-0388-0907", "ds-ztf-e4372674eb"


def tree(tmp_path, **cand):
    pos = [{"t": f"2026-12-30T0{h}:06:00Z", "x": 388.5 + h, "y": 907.25 - h, "flux": 10 + h} for h in range(1, 8)]
    c = {"id": ID, "class": "candidate", "tier": "strong", "score": 91.2, "n": 7, "span_min": 360, "flags": [], "fit": {"rms_px": 0.4}, "positions": pos,
         "evidence": {"expected_chance": 0.001, "median_snr": 9}, "motion": {"vx_px_h": 8.7654, "vy_px_h": -7.6543}, "sungrazer_lines": ["0606 388 907"], **cand}
    rep = {"known_checks": {"sungrazer_reports": "ok (3)"}, "calibration": {"star_drift_px_h": {"expected": [2.7, 0.1]}}, "candidates": [c]}
    files = {"status.json": {"generated_at": "2026-12-30T14:00:00Z", "instruments": {"C3": {"ok": True, "last_frame": "2026-12-30T13:42:00Z", "report": "reports/C3/r.json", "known_checks": rep["known_checks"]}}},
             "reports/C3/r.json": rep, "deepsky/status.json": {"cursor": {"last_run_at": "2026-12-30T10:00:00Z", "ra_deg": 123.456}, "held": 2},
             "detections.json": {"detections": [{"id": ID, "instrument": "C3", "class": "candidate", "tier": "strong", "score": 91.2, "n": 7, "look": True, "first": pos[0]["t"], "last": pos[-1]["t"],
                                                 "r": [19.1234, 17.5678], "speed": 11.7171, "why": [], "run": "reports/C3/r.json", "strip": f"{ID}.png", "new_field": "0388-0907"}]},
             "deepsky/registry.json": {"candidates": [{"id": SKY, "class": "UNCATALOGED_CANDIDATE", "score": 48.3, "archive": "ZTF", "ra": 133.7912, "dec": -7.2451, "epochs": [{"iso": "2019-10-29T06:43Z"}]}]}}
    for name, doc in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps(doc))
    return tmp_path


def test_nothing_that_locates_a_lead_gets_out(tmp_path):
    text = json.dumps(LS.build(tree(tmp_path)))
    for secret in (ID, SKY, "0388", "0907", "388.", "907.", "07:06", "T01:06", "19.1234", "17.5678", "11.7171", "8.7654", "7.6543", "133.79", "7.2451", "123.456", "2019-10-29", "reports/", ".png"):
        assert secret not in text, secret
    assert (tmp_path / "private/lead_key").read_text() not in text


def test_codes_stay_the_same_between_runs_and_differ_between_keys(tmp_path):
    a, b = LS.build(tree(tmp_path)), LS.build(tmp_path)
    assert a == b
    (tmp_path / "private/lead_key").write_text("f" * 64)
    c = LS.build(tmp_path)
    assert c["comets"][0]["code"] != a["comets"][0]["code"] and c["code_set"] != a["code_set"]


def test_ready_or_not(tmp_path):
    first = LS.build(tree(tmp_path))["comets"][0]
    assert first["not_ready"] == [] and first["look"] and first["score"] == 91.2
    bad = LS.build(tree(tmp_path, n=4, flags=["diffuse"], motion={"vx_px_h": 2.8, "vy_px_h": 0.0}, evidence={"expected_chance": 0.4, "median_snr": 5}))["comets"][0]
    assert bad["not_ready"] == ["few detections", "flags", "could be chance", "faint", "moves like the stars"]


def test_empty_data_is_fine(tmp_path):
    assert LS.build(tmp_path)["comets"] == []
