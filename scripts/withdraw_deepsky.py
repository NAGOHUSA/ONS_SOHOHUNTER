"""Remove Deep-Sky records listed in config/deepsky_withdrawn.json from the published registry.

Runs on every publish, so a lead a person has ruled out comes down without waiting for its patch of sky
to be scanned again. Standard library only; does nothing when there is no registry or nothing to remove.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def withdraw(data: Path, listed: set[str]) -> list[str]:
    reg_p = data / "registry.json"
    if not reg_p.exists():
        return []
    reg = json.loads(reg_p.read_text())
    gone = [c for c in reg.get("candidates", []) if c["id"] in listed]
    if not gone:
        return []
    reg["candidates"] = [c for c in reg["candidates"] if c["id"] not in listed]
    reg["count"] = len(reg["candidates"])
    reg_p.write_text(json.dumps(reg, separators=(",", ":")))
    for c in gone:
        (data / "strips" / f"{c['id']}.webp").unlink(missing_ok=True)
    st_p = data / "status.json"
    if st_p.exists():
        st = json.loads(st_p.read_text())
        counts: dict[str, int] = {}
        for c in reg["candidates"]:
            counts[c["class"]] = counts.get(c["class"], 0) + 1
        st["registry"] = {"total": reg["count"], "by_class": counts}
        st_p.write_text(json.dumps(st, separators=(",", ":")))
    return [c["id"] for c in gone]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ids = withdraw(Path(sys.argv[1]), set(json.loads((root / "config/deepsky_withdrawn.json").read_text())))
    print(f"deep-sky records withdrawn: {', '.join(ids) or 'none'}")
