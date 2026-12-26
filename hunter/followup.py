"""Follow-up scan: go back to the frames before calling a detection "worth a look".

The hunt judges a track from the one 8 h window that found it, and a track is
by construction a path through the brightest specks. This check starts over
from the original frames with a wider window around the track, measures the
light at the predicted place in *every* usable frame (also those where nothing
was detected), and asks four things:

* does it add up to a signal,
* is that signal stronger than on the same path laid over the sky next to it,
* is it still there without its two best frames (a cosmic ray is not),
* are there enough usable frames (not under the date, the glare or a drop-out).

A track that fails any of them goes to "probably not a comet" with the reason
in words. Verdicts are kept in ``data/followup.json``, so a detection is
fetched again only while newer frames can still change the answer.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import INSTRUMENTS, HunterConfig
from .preprocess import FrameStack, build_stack, header_geometry, steady_frames
from .report import write_json
from .stacksearch import _clean_cube
from .timeutil import iso, parse_iso

log = logging.getLogger("hunter")

VERSION = 1             # raise it to have every kept verdict worked out again
BEFORE_H, AFTER_H = 2.0, 3.0
MIN_USABLE = 5
MIN_SIGMA = 5.0
MIN_SIGMA_STACKED = 4.0     # faint finds had to pass the stacked search's own, stricter test (weakest real one: 5.4)
MIN_REST = 2.5          # what must be left without the two best frames
REACH = 2               # px the path may be off
SETTLED_H = 6.0         # frames older than this no longer change


def path_at(positions: list[dict[str, Any]], times: list[datetime]) -> tuple[np.ndarray, np.ndarray]:
    """The track's own smooth path at ``times``: a line for a short track, a parabola from 6 positions up."""
    t = np.array([parse_iso(p["t"]).timestamp() for p in positions]) / 3600.0
    t0 = t.mean()
    at = np.array([k.timestamp() for k in times]) / 3600.0 - t0
    deg = 2 if len(t) >= 6 else 1
    return tuple(np.polyval(np.polyfit(t - t0, [float(p[a]) for p in positions], deg), at) for a in ("x", "y"))


def _series(cube, wt, ks, x, y, dx, dy) -> np.ndarray:
    """Significance under the path shifted by (dx, dy); NaN where a frame has no usable sky there."""
    h, w = cube.shape[1:]
    xi, yi = np.rint(x + dx).astype(int), np.rint(y + dy).astype(int)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.full(len(ks), np.nan)
    out[ok] = np.where(wt[ks[ok], yi[ok], xi[ok]] > 0, cube[ks[ok], yi[ok], xi[ok]], np.nan)
    return out


def _best(cube, wt, ks, x, y, dx=0, dy=0) -> tuple[float, np.ndarray]:
    top = (-9.0, np.array([]))
    for a in range(-REACH, REACH + 1):
        for b in range(-REACH, REACH + 1):
            v = _series(cube, wt, ks, x, y, dx + a, dy + b)
            v = v[np.isfinite(v)]
            if len(v) >= MIN_USABLE and v.sum() / math.sqrt(len(v)) > top[0]:
                top = (float(v.sum() / math.sqrt(len(v))), v)
    return top


def measure(stack: FrameStack, positions: list[dict[str, Any]], cfg: HunterConfig) -> dict[str, Any]:
    cube, wt = _clean_cube(stack, None, None, cfg.stacked)
    t0, t1 = parse_iso(positions[0]["t"]), parse_iso(positions[-1]["t"])
    slack = timedelta(minutes=1)
    ks = np.array([k for k, t in enumerate(stack.times) if t0 - slack <= t <= t1 + slack], int)
    if len(ks) == 0:
        return {"frames": 0, "usable": 0}
    x, y = path_at(positions, [stack.times[k] for k in ks])
    s, v = _best(cube, wt, ks, x, y)
    usable = int(np.isfinite(_series(cube, wt, ks, x, y, 0, 0)).sum())
    res = {"frames": len(ks), "usable": max(usable, len(v))}
    if len(v) < MIN_USABLE:
        return res
    rest = np.sort(v)[:-2]
    beside = []
    for r in (9, 14, 20, 28, 38):
        for a in np.radians(np.arange(0, 360, 20)):
            c, u = _best(cube, wt, ks, x, y, round(r * math.cos(a)), round(r * math.sin(a)))
            if len(u) >= max(MIN_USABLE, 0.7 * len(v)):
                beside.append(c)
    return {**res, "sigma": round(s, 1), "rest": round(float(rest.sum() / math.sqrt(len(rest))), 1),
            "beside": round(float(np.percentile(beside, 98)), 1) if len(beside) >= 20 else None}


def verdict(m: dict[str, Any], stacked: bool = False) -> list[str]:
    """Reasons against, in plain words. Empty = passed."""
    if m["usable"] < MIN_USABLE:
        return ["mostly in the glare, under the date or at the edge of the picture"]
    why = []
    if m["sigma"] < (MIN_SIGMA_STACKED if stacked else MIN_SIGMA):
        why.append("nothing there when all frames along its path are added up")
    elif m["beside"] is not None and m["sigma"] <= m["beside"]:
        why.append("the empty sky next to it adds up just as brightly")
    if m["rest"] < MIN_REST and not why:
        why.append("only one or two frames carry it, like cosmic rays")
    return why


Load = Callable[[str, datetime, datetime], "FrameStack | None"]


def make_loader(gather, sun_for, cfg: HunterConfig) -> Load:
    """``gather(instrument, start, end) -> (refs, paths)``, ``sun_for(instrument, t) -> SunState | None``"""
    def load(instrument: str, start: datetime, end: datetime) -> FrameStack | None:
        inst = INSTRUMENTS[instrument]
        refs, paths = gather(instrument, start, end)
        if len(refs) < cfg.detect.min_frames:
            return None
        steady = steady_frames(paths, inst)                 # as in the hunt: leave out frames that point elsewhere
        refs, paths = [refs[i] for i in steady], [paths[i] for i in steady]
        if len(refs) < cfg.detect.min_frames:
            return None
        geom = header_geometry(paths, inst)
        sun = sun_for(instrument, refs[len(refs) // 2].time)
        rsun = sun.rsun_arcsec if sun else (geom or {}).get("rsun_arcsec") or 960.0
        return build_stack(paths, [r.time for r in refs], inst, rsun, cfg.detect, geom)
    return load


def follow_up(root: Path, entries: list[dict[str, Any]], positions: dict[str, list[dict]], load: Load, cfg: HunterConfig,
              now: datetime | None = None, limit: int = 12) -> dict[str, int]:
    """Check every entry marked ``look`` and change the entries in place:
    ``followup`` gets the numbers, a failed one loses ``look`` and gains the reasons."""
    now = now or datetime.now(timezone.utc)
    store = Path(root) / "followup.json"
    try:
        kept = json.loads(store.read_text())["checks"]
    except (OSError, ValueError, KeyError):
        kept = {}
    todo = [e for e in entries if e["look"] and e["class"] == "candidate" and len(positions.get(e["id"], ())) >= 2]
    count = {"checked": 0, "passed": 0, "removed": 0, "waiting": 0}
    out = {}
    for e in todo:
        pos, old = positions[e["id"]], kept.get(e["id"])
        last = parse_iso(pos[-1]["t"])
        same = old and old.get("version") == VERSION and old.get("path") == [pos[0]["t"], pos[-1]["t"], len(pos)]
        if same and (old.get("settled") or now - parse_iso(old["at"]) < timedelta(minutes=50)):
            rec = old
        elif count["checked"] >= limit:
            count["waiting"] += 1
            e["followup"] = {"state": "waiting"}
            continue
        else:
            count["checked"] += 1
            try:
                stack = load(e["instrument"], parse_iso(pos[0]["t"]) - timedelta(hours=BEFORE_H), min(last + timedelta(hours=AFTER_H), now))
                if stack is None:
                    raise ValueError("frames not available")
                m = measure(stack, pos, cfg)
            except Exception as err:            # no frames is not evidence either way: leave the label, say it is unchecked
                log.warning("follow-up of %s not possible: %s", e["id"], err)
                count["waiting"] += 1
                e["followup"] = {"state": "waiting"}
                continue
            rec = {"version": VERSION, "at": iso(now), "path": [pos[0]["t"], pos[-1]["t"], len(pos)],
                   "settled": now - last > timedelta(hours=SETTLED_H), "why": verdict(m, e.get("method") == "stacked"), **m}
        out[e["id"]] = rec
        e["followup"] = {"state": "failed" if rec["why"] else "passed", **{k: rec[k] for k in ("sigma", "usable", "frames") if k in rec}}
        if rec["why"]:
            e["look"], e["why"] = False, [f"follow-up scan: {w}" for w in rec["why"]]
            count["removed"] += 1
        else:
            count["passed"] += 1
    write_json(store, {"generated_at": iso(now), "checks": out})
    return count
