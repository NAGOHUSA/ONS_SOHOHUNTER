"""Merge an earlier copy of the published data/ tree into the current one after the archive was lost.

    python scripts/restore_archive.py <old data dir> <current data dir>

Only adds: a file that exists in the current tree is never overwritten. The Deep-Sky registry and tile log are
merged entry by entry, the current entry winning. The hunt that follows prunes and rebuilds the index and the
detections list. Standard library only.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def _load(p: Path, empty):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return empty


def _merge(old: list[dict], new: list[dict], key) -> list[dict]:
    have = {key(e) for e in new}
    return new + [e for e in old if key(e) not in have]


def restore(old: Path, cur: Path) -> dict[str, int]:
    old, cur = Path(old), Path(cur)
    if not (old / "reports").is_dir():
        raise SystemExit(f"{old} does not look like a published data directory")
    counts = {"files": 0}
    for p in old.rglob("*"):
        to = cur / p.relative_to(old)
        if p.is_file() and not p.is_symlink() and not to.exists():
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, to)
            counts["files"] += 1
    a, b = old / "deepsky", cur / "deepsky"
    reg, was = _load(b / "registry.json", {"candidates": []}), _load(a / "registry.json", {"candidates": []})
    if was["candidates"]:
        rows = _merge(was["candidates"], reg["candidates"], lambda c: c["id"])
        rows.sort(key=lambda c: (c["class"] != "UNCATALOGED_CANDIDATE", -c["score"]))      # as pipeline/deep_sky/store.py
        reg.update(candidates=rows, count=len(rows))
        (b / "registry.json").write_text(json.dumps(reg, separators=(",", ":")))
        counts["deep_sky"] = len(rows)
        st = _load(b / "status.json", None)
        if st is not None:
            by: dict[str, int] = {}
            for c in rows:
                by[c["class"]] = by.get(c["class"], 0) + 1
            st["registry"] = {"total": len(rows), "by_class": by}
            (b / "status.json").write_text(json.dumps(st, separators=(",", ":")))
    log, before = _load(b / "tiles.json", {"tiles": []}), _load(a / "tiles.json", {"tiles": []})
    if before["tiles"]:
        log["tiles"] = _merge(before["tiles"], log["tiles"], lambda t: json.dumps(t, sort_keys=True))
        (b / "tiles.json").write_text(json.dumps(log, separators=(",", ":")))
        counts["tiles"] = len(log["tiles"])
    return counts


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print("restored:", restore(Path(sys.argv[1]), Path(sys.argv[2])))
