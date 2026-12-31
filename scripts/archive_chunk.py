#!/usr/bin/env python3
"""One share of the C2 archive search (.github/workflows/archive_search.yml).

  archive_chunk.py plan START END      JSON list of first days, one per 15-day share
  archive_chunk.py run FIRST_DAY OUT   three sweeps of 5 days side by side; the reports and summaries go to OUT

Prints counts only: the logs of this repository are public, and a time or a position would give a find away.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAYS, PARTS = 15, 3
FIRST = date(1996, 1, 1)


def plan(start: str, end: str, today: date | None = None) -> list[str]:
    a, b = date.fromisoformat(start), min(date.fromisoformat(end), today or datetime.now(timezone.utc).date())
    if a < FIRST or b < a:
        raise SystemExit("the first day must be 1996-01-01 or later and not after the last day")
    n = (b - a).days // DAYS + 1
    if n > 250:
        raise SystemExit(f"{n} shares are too many for one run (250); ask for a shorter time")
    return [str(a + timedelta(days=DAYS * k)) for k in range(n)]


def parts(first: str) -> list[tuple[str, str]]:
    """The sweeps of one share. Each starts 2 hours early, so that no comet is cut in two between them."""
    a, step = datetime.fromisoformat(first), timedelta(days=DAYS // PARTS)
    return [(f"{a + k * step - timedelta(hours=2):%Y-%m-%dT%H:%M:%SZ}", f"{a + (k + 1) * step:%Y-%m-%dT%H:%M:%SZ}") for k in range(PARTS)]


def run(first: str, out: Path) -> int:
    date.fromisoformat(first)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp())
    jobs = []
    for k, (a, b) in enumerate(parts(first)):
        log = open(work / f"log{k}", "w")
        jobs.append(subprocess.Popen([sys.executable, "-m", "hunter", "sweep", "--instrument", "C2", "--start", a, "--end", b, "--id", f"a{first}-{k}",
                                      "--out", str(work / f"o{k}"), "--cache", str(work / f"c{k}")], cwd=ROOT, stdout=log, stderr=log,
                                     env={**os.environ, "HUNTER_THREADS": "2"}))
    codes = [j.wait() for j in jobs]
    windows = errors = 0
    for k in range(PARTS):
        src = work / f"o{k}" / "sweeps" / f"a{first}-{k}"
        if (src / "summary.json").exists():
            s = json.loads((src / "summary.json").read_text())
            windows += len(s["windows"])
            errors += len(s["errors"])
            shutil.copytree(src, out / src.name, ignore=shutil.ignore_patterns("*.png", "*.webp", "*.jpg"), dirs_exist_ok=True)
        else:
            errors += 1
    (out / "share.json").write_text(json.dumps({"first": first, "exit": codes, "windows": windows, "errors": errors}))
    print(f"exit codes {codes}, {windows} windows searched, {errors} errors")
    return 0 if windows and not any(codes) else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["plan"] and len(sys.argv) == 4:
        print(json.dumps(plan(*sys.argv[2:])))
    elif sys.argv[1:2] == ["run"] and len(sys.argv) == 4:
        sys.exit(run(sys.argv[2], Path(sys.argv[3])))
    else:
        sys.exit(__doc__)
