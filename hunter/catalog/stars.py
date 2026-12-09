"""Bright-star labels from a small embedded list (no network)."""
from __future__ import annotations

import json
from pathlib import Path

from ..geometry import star_pixel
from .base import FieldContext, KnownObject

_FILE = Path(__file__).resolve().parent.parent / "data" / "bright_stars.json"


class BrightStarProvider:
    name = "bright_stars"

    def __init__(self, path: Path | None = None):
        self.stars = json.loads((path or _FILE).read_text())["stars"]

    def objects(self, ctx: FieldContext) -> list[KnownObject]:
        out = []
        for s in self.stars:
            pts = [star_pixel(s["ra"], s["dec"], t, ctx.sun, ctx.cam) for t in (ctx.start, ctx.end)]
            # the Sun moves between start and end; shift by its motion
            hours = (ctx.end - ctx.start).total_seconds() / 3600.0
            from ..geometry import expected_star_drift
            vx, vy = expected_star_drift(ctx.sun, ctx.cam)
            if not (pts[0][0] == pts[0][0]):                  # NaN: on the far side of the sky
                continue
            mid_h = hours / 2.0
            x0, y0 = pts[0][0] - vx * mid_h, pts[0][1] - vy * mid_h      # ctx.sun is the mid-window Sun
            x1, y1 = x0 + vx * hours, y0 + vy * hours
            size = ctx.cam.size
            if (0 <= x0 <= size and 0 <= y0 <= size) or (0 <= x1 <= size and 0 <= y1 <= size):
                out.append(KnownObject(s["name"], "star", self.name, [ctx.start, ctx.end], [x0, x1], [y0, y1], s.get("mag")))
        return out
