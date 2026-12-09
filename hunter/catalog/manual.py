"""Objects a hunter has entered by hand (config/known_objects.json, or the
Firestore ``knownObjects`` collection exported to that file by the sync job).

Format: {"objects": [{"name": "C/2026 X1", "instrument": "C3", "ref": "...",
                      "positions": [{"t": "2026-12-09T04:30:00Z", "x": 309, "y": 452}, ...]}]}
"""
from __future__ import annotations

import json
from pathlib import Path

from ..timeutil import parse_iso
from .base import FieldContext, KnownObject


class ManualProvider:
    name = "manual"

    def __init__(self, path: Path):
        self.path = Path(path)

    def objects(self, ctx: FieldContext) -> list[KnownObject]:
        if not self.path.exists():
            return []
        out = []
        for o in json.loads(self.path.read_text()).get("objects", []):
            if o.get("instrument") not in (None, ctx.instrument) or not o.get("positions"):
                continue
            pos = sorted(o["positions"], key=lambda p: p["t"])
            out.append(KnownObject(o["name"], "manual", self.name, [parse_iso(p["t"]) for p in pos],
                                   [float(p["x"]) for p in pos], [float(p["y"]) for p in pos], None, o.get("ref"), o.get("note")))
        return out
