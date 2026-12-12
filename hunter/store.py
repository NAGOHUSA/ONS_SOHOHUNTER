"""The published data directory (``data/``): layout, index and pruning.

    data/
      status.json                 health of the last run (always written)
      index.json                  what exists: runs per instrument, sweeps
      latest_C2.json, latest_C3.json, latest_CCOR1.json, latest_CCOR2.json
      reports/<INST>/<run_id>.json
      strips/<candidate_id>.png
      frames/<INST>/<name>.webp   rolling mirror for the blink viewer
      sweeps/<sweep_id>/summary.json (+ reports/, strips/)
      reviews.json                human review state exported from Firestore

Nothing in here is committed to git. It is rebuilt/extended by the workflow,
carried between runs with actions/cache and published as a Pages artifact.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .report import SCHEMA, write_json
from .timeutil import iso, parse_iso


def run_summary(report: dict, rel_path: str) -> dict:
    return {"run_id": report["run_id"], "path": rel_path, "start": report["window"]["start"],
            "end": report["window"]["end"], "frames": report["window"]["frames"], **report["summary"]}


def rebuild_index(root: Path) -> dict:
    """Scan ``root`` and rewrite index.json. Scanning (rather than appending)
    means a partially failed run can never leave the index pointing at
    files that are not there."""
    root = Path(root)
    index = {"schema": SCHEMA, "generated_at": iso(datetime.now(timezone.utc)), "instruments": {}, "sweeps": []}
    for inst_dir in sorted((root / "reports").glob("*")):
        runs = []
        for p in sorted(inst_dir.glob("*.json")):
            try:
                runs.append(run_summary(json.loads(p.read_text()), p.relative_to(root).as_posix()))
            except (ValueError, KeyError):
                continue
        runs.sort(key=lambda r: r["end"], reverse=True)
        if runs:
            index["instruments"][inst_dir.name] = {"latest": runs[0]["path"], "runs": runs}
    for p in sorted((root / "sweeps").glob("*/summary.json")):
        try:
            s = json.loads(p.read_text())
            index["sweeps"].append({"id": s["id"], "path": p.relative_to(root).as_posix(), "instrument": s["instrument"],
                                    "start": s["start"], "end": s["end"], "status": s.get("status", "done"),
                                    "anomalies": len(s.get("anomalies", [])), "generated_at": s.get("generated_at")})
        except (ValueError, KeyError):
            continue
    index["sweeps"].sort(key=lambda s: s.get("generated_at") or "", reverse=True)
    write_json(root / "index.json", index)
    return index


def prune(root: Path, keep_days: float = 30.0, keep_frames: int = 48, keep_sweeps: int = 12) -> dict:
    """Bound the size of the published tree (GitHub Pages: 1 GB hard cap)."""
    root = Path(root)
    now = datetime.now(timezone.utc)
    removed = {"reports": 0, "strips": 0, "frames": 0, "sweeps": 0}
    keep_ids: set[str] = set()
    for p in list((root / "reports").glob("*/*.json")):
        try:
            rep = json.loads(p.read_text())
            if now - parse_iso(rep["window"]["end"]) > timedelta(days=keep_days):
                p.unlink()
                removed["reports"] += 1
            else:
                keep_ids.update(c["id"] for c in rep.get("candidates", []))
        except (ValueError, KeyError):
            p.unlink()
            removed["reports"] += 1
    for p in list((root / "strips").glob("*.png")):
        if p.stem not in keep_ids:
            p.unlink()
            removed["strips"] += 1
    for inst_dir in (root / "frames").glob("*"):
        frames = sorted(inst_dir.glob("*.webp"))
        for p in frames[:-keep_frames] if keep_frames else frames:
            p.unlink()
            removed["frames"] += 1
    sweeps = sorted((root / "sweeps").glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in sweeps[keep_sweeps:]:
        shutil.rmtree(p.parent, ignore_errors=True)
        removed["sweeps"] += 1
    return removed


def tree_size_mb(root: Path) -> float:
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file()) / 1e6
