import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/heal_from_bucket.sh"
FAKE = """#!/usr/bin/env bash
if [ "$2" = ls ]; then [ -d "$BUCKET_DIR" ] || exit 1; find "$BUCKET_DIR/reports" -name '*.json'; else cp -r "$BUCKET_DIR/." "$4"; fi
"""


def reports(d: Path, n: int, start=0):
    (d / "reports/C2").mkdir(parents=True, exist_ok=True)
    for i in range(start, start + n):
        (d / f"reports/C2/r{i}.json").write_text("{}")


def run(tmp_path, here, there):
    data, bucket, bin_ = tmp_path / "data", tmp_path / "bucket", tmp_path / "bin"
    reports(data, here, 1000)
    if there:
        reports(bucket, there)
    bin_.mkdir()
    (bin_ / "gcloud").write_text(FAKE)
    (bin_ / "gcloud").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "BUCKET_DIR": str(bucket)}
    r = subprocess.run(["bash", str(SCRIPT), "b", str(data)], env=env, capture_output=True, text=True)
    return r.returncode, len(list(data.rglob("*.json")))


def test_lost_archive_comes_back(tmp_path):
    assert run(tmp_path, 3, 100) == (0, 103)


def test_healthy_archive_is_left_alone(tmp_path):
    assert run(tmp_path, 90, 100) == (0, 90)


def test_unreadable_bucket_never_lets_an_empty_run_publish(tmp_path):
    assert run(tmp_path, 3, 0) == (1, 3)


def test_unreadable_bucket_does_not_stop_a_healthy_run(tmp_path):
    assert run(tmp_path, 60, 0) == (0, 60)
