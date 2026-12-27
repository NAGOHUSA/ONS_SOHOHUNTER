"""Remove Deep-Sky records listed in config/deepsky_withdrawn.json from the published registry, and move
uncataloged leads without proof (pipeline/deep_sky/confirm.py) to held.json.

Runs on every publish, so a lead a person has ruled out comes down without waiting for its patch of sky
to be scanned again, and a stricter gate applies to old leads too. Standard library only; does nothing when there is no registry or nothing to remove.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.deep_sky.confirm import merge_held, needs_recheck, split  # noqa: E402


def _status(data: Path, cands: list[dict], held: int | None = None) -> None:
    st_p = data / "status.json"
    if not st_p.exists():
        return
    st = json.loads(st_p.read_text())
    counts: dict[str, int] = {}
    for c in cands:
        counts[c["class"]] = counts.get(c["class"], 0) + 1
    st["registry"] = {"total": len(cands), "by_class": counts}
    if held is not None:
        st["held"] = held
    st_p.write_text(json.dumps(st, separators=(",", ":")))


def hold(data: Path) -> dict[str, str]:
    """Move every unproven uncataloged lead out of the registry. Returns {id: reason}."""
    reg_p, held_p = data / "registry.json", data / "held.json"
    if not reg_p.exists():
        return {}
    reg = json.loads(reg_p.read_text())
    show, new = split(reg.get("candidates", []))
    if not new:
        return {}
    old = json.loads(held_p.read_text())["held"] if held_p.exists() else []
    held = merge_held(old, new, {c["id"] for c in show})
    held_p.write_text(json.dumps({"generated_at": reg.get("generated_at"), "count": len(held), "held": held}, separators=(",", ":")))
    reg.update(candidates=show, count=len(show))
    reg_p.write_text(json.dumps(reg, separators=(",", ":")))
    for c in new:
        if not needs_recheck(c):                         # a lead still waiting may come back and needs its pictures
            (data / "strips" / f"{c['id']}.webp").unlink(missing_ok=True)
    _status(data, show, len(held))
    return {c["id"]: c["held"] for c in new}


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
    _status(data, reg["candidates"])
    return [c["id"] for c in gone]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ids = withdraw(Path(sys.argv[1]), set(json.loads((root / "config/deepsky_withdrawn.json").read_text())))
    print(f"deep-sky records withdrawn: {', '.join(ids) or 'none'}")
    for i, why in hold(Path(sys.argv[1])).items():
        print(f"held back {i}: {why}")
