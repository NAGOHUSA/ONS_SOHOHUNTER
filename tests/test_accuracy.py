"""Weekly injection-recovery gate: thin windows, recall pass/fail, all-camera gaps."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from hunter.cli import main
from hunter.inject import (accuracy_min_frames, insufficient_result, judge_camera, judge_coverage,
                           judge_run)
from hunter.sources.base import FrameRef


def _recall(snr8: float, snr12: float = 1.0, frames: int = 31, instrument: str = "CCOR2") -> dict:
    return {"instrument": instrument, "status": "measured", "window": {"frames": frames},
            "recall_by_snr": [{"snr": 8.0, "possible_or_better": snr8, "injected": 20},
                              {"snr": 12.0, "possible_or_better": snr12, "injected": 20}]}


def test_min_frames_default_and_override():
    assert accuracy_min_frames("CCOR2", 8.0) == 24
    assert accuracy_min_frames("CCOR1", 8.0) == 24
    assert accuracy_min_frames("C3", 8.0) == 24
    assert accuracy_min_frames("C2", 4.0) == 12
    assert accuracy_min_frames("CCOR2", 8.0, override=18) == 18


def test_thin_data_camera_is_insufficient_not_fail():
    result = insufficient_result("CCOR2", frames=15, min_frames=24, hours=8.0)
    verdict = judge_camera(result)
    assert verdict["status"] == "insufficient"
    assert verdict["fail_job"] is False
    run = judge_run([result, _recall(1.0, instrument="CCOR1")])
    assert run["status"] == "pass"
    assert run["fail_job"] is False
    assert "CCOR2" in run["reason"]


def test_normal_data_low_recovery_still_fails():
    verdict = judge_camera(_recall(0.50, frames=31))
    assert verdict["status"] == "fail"
    assert verdict["fail_job"] is True
    run = judge_run([_recall(0.50), _recall(1.0, instrument="C3")])
    assert run["fail_job"] is True
    assert run["status"] == "fail"


def test_normal_data_good_recovery_passes():
    verdict = judge_camera(_recall(0.85, snr12=0.90, frames=32))
    assert verdict["status"] == "pass"
    assert verdict["fail_job"] is False
    run = judge_run([_recall(0.85), _recall(1.0, instrument="C2")])
    assert run["status"] == "pass"
    assert run["fail_job"] is False


def test_all_cameras_thin_does_not_pass_as_green():
    results = [insufficient_result(inst, frames=10, min_frames=24, hours=8.0)
               for inst in ("C2", "C3", "CCOR1", "CCOR2")]
    run = judge_run(results)
    assert run["all_insufficient"] is True
    assert run["fail_job"] is True
    assert "WARNING" in run["reason"]
    coverage = judge_coverage([{"instrument": r["instrument"], "frames": 10, "min_frames": 24} for r in results])
    assert coverage["fail_job"] is True
    mixed = judge_coverage([{"instrument": "CCOR2", "frames": 15, "min_frames": 24},
                            {"instrument": "CCOR1", "frames": 31, "min_frames": 24}])
    assert mixed["fail_job"] is False
    assert mixed["cameras"][0]["status"] == "insufficient"


def test_inject_cli_thin_window_exits_zero(monkeypatch, tmp_path, capsys):
    refs = [FrameRef("CCOR2", datetime(2026, 12, 28, 12, tzinfo=timezone.utc), f"f{i}", "local")
            for i in range(15)]
    monkeypatch.setattr("hunter.cli._gather", lambda *a, **k: (refs, [Path("missing")] * 15, "ccor_swpc", []))
    out = tmp_path / "result.json"
    rc = main(["inject", "--instrument", "CCOR2", "--hours", "8", "--check",
               "--json", str(out), "--cache", str(tmp_path / "cache")])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["status"] == "insufficient"
    assert data["frames"] == 15
    assert data["min_frames"] == 24
    printed = capsys.readouterr().out
    assert "INSUFFICIENT DATA" in printed


def test_inject_cli_without_check_still_errors_below_pipeline_floor(monkeypatch, tmp_path):
    refs = [FrameRef("C3", datetime(2026, 12, 28, 12, tzinfo=timezone.utc), f"f{i}", "local")
            for i in range(3)]
    monkeypatch.setattr("hunter.cli._gather", lambda *a, **k: (refs, [Path("missing")] * 3, "lasco_nascom", []))
    rc = main(["inject", "--instrument", "C3", "--hours", "8", "--cache", str(tmp_path / "cache")])
    assert rc == 1


def test_accuracy_gate_cli(tmp_path, capsys):
    thin = tmp_path / "thin.json"
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    thin.write_text(json.dumps(insufficient_result("CCOR2", 15, 24, 8.0)))
    good.write_text(json.dumps(_recall(0.9, instrument="C3")))
    bad.write_text(json.dumps(_recall(0.4, instrument="C2")))
    assert main(["accuracy-gate", str(thin), str(good)]) == 0
    assert main(["accuracy-gate", str(good), str(bad)]) == 1
    all_thin = []
    for inst in ("C2", "C3", "CCOR1", "CCOR2"):
        p = tmp_path / f"{inst}.json"
        p.write_text(json.dumps(insufficient_result(inst, 8, 24, 8.0)))
        all_thin.append(str(p))
    assert main(["accuracy-gate", *all_thin]) == 1
    err = capsys.readouterr()
    assert "WARNING" in err.out + err.err


def test_accuracy_coverage_cli_all_thin(monkeypatch, capsys):
    monkeypatch.setattr("hunter.cli._list_frame_count", lambda *a, **k: (10, []))
    rc = main(["accuracy-coverage", "--hours", "8", "--instruments", "C2,C3,CCOR1,CCOR2"])
    assert rc == 1
    printed = capsys.readouterr()
    assert "INSUFFICIENT DATA" in printed.out
    assert "WARNING" in printed.out + printed.err


def test_accuracy_coverage_cli_one_thin_camera_ok(monkeypatch):
    def counts(sources, instrument, start, end):
        return (15, []) if instrument == "CCOR2" else (32, [])
    monkeypatch.setattr("hunter.cli._list_frame_count", counts)
    rc = main(["accuracy-coverage", "--hours", "8", "--instruments", "C2,C3,CCOR1,CCOR2"])
    assert rc == 0
