"""Known-object cross-check layer.

Every provider answers one question: *what is already known to be in this
field during this window, and where?* The pipeline then compares each
candidate track with every known object. Providers are independent and
failure-tolerant: if one is down the run continues and the report says which
checks were skipped, so a "novel" label is never silently unchecked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, Sequence

import numpy as np

from ..geometry import Camera, SunState


@dataclass
class FieldContext:
    instrument: str
    cam: Camera
    sun: SunState
    start: datetime
    end: datetime


@dataclass
class KnownObject:
    name: str
    kind: str                      # "planet" | "star" | "comet" | "report" | "manual"
    source: str                    # provider name
    times: list[datetime]
    x: list[float]
    y: list[float]
    mag: float | None = None
    ref: str | None = None         # URL or report id for the human to follow
    note: str | None = None

    def position(self, t: datetime, max_extrap_h: float = 1.0) -> tuple[float, float] | None:
        """Linear interpolation; short extrapolation with the end velocity."""
        ts = np.array([(q - self.times[0]).total_seconds() / 3600.0 for q in self.times])
        tq = (t - self.times[0]).total_seconds() / 3600.0
        if len(ts) == 1:
            return (self.x[0], self.y[0]) if abs(tq) <= max_extrap_h else None
        if tq < ts[0] - max_extrap_h or tq > ts[-1] + max_extrap_h:
            return None
        if ts[0] <= tq <= ts[-1]:
            return float(np.interp(tq, ts, self.x)), float(np.interp(tq, ts, self.y))
        i0, i1 = (0, 1) if tq < ts[0] else (-2, -1)
        span = max(ts[i1] - ts[i0], 1e-6)
        vx, vy = (self.x[i1] - self.x[i0]) / span, (self.y[i1] - self.y[i0]) / span
        base = 0 if tq < ts[0] else -1
        return self.x[base] + vx * (tq - ts[base]), self.y[base] + vy * (tq - ts[base])

    def to_json(self, iso) -> dict:
        return {"name": self.name, "kind": self.kind, "source": self.source, "mag": self.mag, "ref": self.ref,
                "note": self.note,
                "positions": [{"t": iso(t), "x": round(x, 1), "y": round(y, 1)} for t, x, y in zip(self.times, self.x, self.y)]}


class KnownObjectProvider(Protocol):
    name: str

    def objects(self, ctx: FieldContext) -> list[KnownObject]:
        ...


def match_known(times: Sequence[datetime], xs: Sequence[float], ys: Sequence[float],
                known: Sequence[KnownObject], tol_px: float) -> tuple[KnownObject, float] | None:
    """Closest known object whose path agrees with the track at >= 2 of the
    track's epochs (median separation <= tol_px). Stars are skipped: they are
    handled kinematically."""
    best = None
    for obj in known:
        if obj.kind == "star":
            continue
        # A filed report covers the hour or two its author measured; the same comet is usually
        # still in the field hours later. Follow a report's own motion for up to 4 h past its last
        # position, with a tolerance that grows as the straight-line guess ages.
        reach = 4.0 if obj.kind == "report" and len(obj.times) >= 2 else 1.0
        seps, slack = [], []
        for t, x, y in zip(times, xs, ys):
            p = obj.position(t, reach)
            if p is not None:
                seps.append(float(np.hypot(p[0] - x, p[1] - y)))
                beyond = max((obj.times[0] - t).total_seconds(), (t - obj.times[-1]).total_seconds(), 0.0) / 3600.0
                slack.append(2.0 * max(beyond - 1.0, 0.0))
        if len(seps) >= 2:
            med = float(np.median(seps))
            if med <= tol_px + float(np.median(slack)) and (best is None or med < best[1]):
                best = (obj, med)
    return best
