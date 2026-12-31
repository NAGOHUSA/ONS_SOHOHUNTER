"""Follow-up scan: go back to the frames before calling a detection "worth a look".

The hunt judges a track from the one 8 h window that found it, and a track is
by construction a path through the brightest specks. This check starts over
from the original frames with a wider window around the track, measures the
light at the predicted place in *every* usable frame (also those where nothing
was detected), and asks six things:

* does it add up to a signal,
* is that signal stronger than on the same path laid over the sky next to it,
* is it still there without its two best frames (a cosmic ray is not),
* if it is faint: does it go on just before or just after the stretch it was found in,
* if it came from the faint-comet search, is not clearly strong and is still far enough from the Sun
  not to burn up: is it still there in the frames
  taken since? Until about two hours of them are in, it waits (``"for": "later"``) and no alert goes out,
* are there enough usable frames (not under the date, the glare or a drop-out).

Frames in which the path crosses a cosmic ray are left out first: clipping alone
still leaves each of them a full ``clip`` sigma.

A track that fails any of them goes to "probably not a comet" with the reason
in words. Verdicts are kept in ``data/followup.json``, so a detection is
fetched again only while newer frames can still change the answer.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import ndimage as ndi

from .config import INSTRUMENTS, HunterConfig
from .preprocess import FrameStack, build_stack, header_geometry, steady_frames
from .report import write_json
from .stacksearch import _clean_cube
from .timeutil import iso, parse_iso

log = logging.getLogger("hunter")

VERSION = 3             # raise it to have every kept verdict worked out again
BEFORE_H, AFTER_H = 2.0, 3.0
MIN_USABLE = 5
MIN_SIGMA = 5.0
MIN_SIGMA_STACKED = 4.0     # faint finds had to pass the stacked search's own, stricter test (weakest real one: 5.4)
MIN_REST = 2.5          # what must be left without the two best frames
REACH = 2               # px the path may be off
FAINT = 6.0             # only finds weaker than this have to go on outside their own stretch (weakest reported comet in C2/C3/CCOR, 2026-04..12: 6.3)
OUTSIDE_H = 1.0         # how far before and after to look, at most half the track's own length
MIN_OUTSIDE = 1.5       # the better side must reach this (faintest reported comets with enough frames: 2.2 and 2.5; the false one of 2026-12-30: 1.2)
MIN_OUTSIDE_FRAMES = 5  # fewer usable frames than this, both sides together, say nothing
WAIT_BELOW = 8.0        # stacked finds weaker than this have to show up in the frames taken since as well
FADE_R = 8.0            # solar radii: a comet found closer in than this may really be gone two hours later (Greg's of 2025-10-14 was), so it is not asked
LATER_H = 2.0           # how far past the last frame of the find to look
MIN_LATER = 2.0         # what the path carried on must add up to there
MIN_LATER_FRAMES = 6    # usable frames needed there before anything is said
WAIT_H = 4.0            # after this long without them (data gap, glare, edge) the other tests decide alone
SETTLED_H = 6.0         # frames older than this no longer change


def path_at(positions: list[dict[str, Any]], times: list[datetime]) -> tuple[np.ndarray, np.ndarray]:
    """The track's own smooth path at ``times``: a line for a short track, a parabola from 6 positions up."""
    t = np.array([parse_iso(p["t"]).timestamp() for p in positions]) / 3600.0
    t0 = t.mean()
    at = np.array([k.timestamp() for k in times]) / 3600.0 - t0
    deg = 2 if len(t) >= 6 else 1
    return tuple(np.polyval(np.polyfit(t - t0, [float(p[a]) for p in positions], deg), at) for a in ("x", "y"))


def _specks(z: np.ndarray, sigma: float) -> np.ndarray:
    """Cosmic rays with their whole streak and a pixel around it: everything that hangs together
    above 3 sigma with a pixel brighter than ``sigma``. ``z`` is the significance before clipping."""
    out, near = np.zeros(z.shape, bool), np.ones((3, 3), bool)
    if sigma > 0:
        for k in range(len(z)):
            core = z[k] >= sigma
            if core.any():
                out[k] = ndi.binary_dilation(ndi.binary_propagation(core, structure=near, mask=z[k] >= 3.0), near)
    return out


@dataclass
class _Sky:
    """Clipped significance, where it counts, and where a cosmic ray hit."""
    cube: np.ndarray
    wt: np.ndarray
    specks: np.ndarray
    clip: float

    def on_path(self, ks, x, y, dx=0, dy=0) -> tuple[np.ndarray, int]:
        """Values of the usable frames under the path shifted by (dx, dy), and how many were left out
        for a cosmic ray. A comet that is itself bright keeps them all: there the other frames are bright too."""
        h, w = self.cube.shape[1:]
        xi, yi = np.rint(x + dx).astype(int), np.rint(y + dy).astype(int)
        o = np.nonzero((xi >= 0) & (xi < w) & (yi >= 0) & (yi < h))[0]
        o = o[self.wt[ks[o], yi[o], xi[o]] > 0]
        v, hit = self.cube[ks[o], yi[o], xi[o]], self.specks[ks[o], yi[o], xi[o]]
        if hit.any() and not hit.all() and np.median(v[~hit]) < 0.6 * self.clip:
            return v[~hit], int(hit.sum())
        return v, 0

    def best(self, ks, x, y, dx=0, dy=0, least=MIN_USABLE) -> tuple[float, np.ndarray, int, int, int]:
        """Strongest sum within ``REACH``: sigma, values, frames left out, and the shift it was found at."""
        top = (-9.0, np.array([]), 0, dx, dy)
        for a in range(dx - REACH, dx + REACH + 1):
            for b in range(dy - REACH, dy + REACH + 1):
                v, out = self.on_path(ks, x, y, a, b)
                if len(v) >= least and _sum(v) > top[0]:
                    top = (_sum(v), v, out, a, b)
        return top


def _sum(v: np.ndarray) -> float:
    return float(v.sum() / math.sqrt(len(v)))


def _outside(sky: _Sky, times: list[datetime], positions: list[dict[str, Any]], t0: datetime, t1: datetime, dx: int, dy: int) -> dict[str, Any]:
    """The same path carried on a little before and after the stretch it was found in: the stronger side counts,
    because a comet may well fade in or out on the other. Nothing is said until there are frames on both:
    a comet just coming into view has no "after" yet."""
    reach = min(timedelta(hours=OUTSIDE_H), (t1 - t0) / 2)
    slack, sides, n = timedelta(minutes=1), [], 0
    for a, b in ((t0 - reach, t0 - slack), (t1 + slack, t1 + reach)):
        ks = np.array([k for k, t in enumerate(times) if a <= t <= b], int)
        if len(ks) == 0:
            continue
        x, y = path_at(positions, [times[k] for k in ks])
        s, v, *_ = sky.best(ks, x, y, dx, dy, least=3)
        if len(v):
            sides.append(s)
            n += len(v)
    return {"outside": round(max(sides), 1), "outside_frames": n} if len(sides) == 2 else {}


def _later(sky: _Sky, times: list[datetime], positions: list[dict[str, Any]], t1: datetime, dx: int, dy: int) -> dict[str, Any]:
    """The path carried on into the frames taken after the find. The search picks the best of billions of paths, so a
    chance alignment looks fine on the frames it was picked from; frames it was not picked from tell the two apart."""
    ks = np.array([k for k, t in enumerate(times) if timedelta(minutes=1) < t - t1 <= timedelta(hours=LATER_H, minutes=1)], int)
    if len(ks) == 0:
        return {"later_frames": 0}
    x, y = path_at(positions, [times[k] for k in ks])
    s, v, *_ = sky.best(ks, x, y, dx, dy, least=3)
    return {"later": round(s, 1), "later_frames": len(v)} if len(v) else {"later_frames": 0}


def measure(stack: FrameStack, positions: list[dict[str, Any]], cfg: HunterConfig) -> dict[str, Any]:
    p = cfg.stacked
    cube, wt = _clean_cube(stack, None, None, replace(p, clip=1e6))
    sky = _Sky(np.clip(cube, -p.clip, p.clip), wt, _specks(np.where(wt > 0, cube, 0.0), p.speck_sigma), p.clip)
    t0, t1 = parse_iso(positions[0]["t"]), parse_iso(positions[-1]["t"])
    slack = timedelta(minutes=1)
    ks = np.array([k for k, t in enumerate(stack.times) if t0 - slack <= t <= t1 + slack], int)
    if len(ks) == 0:
        return {"frames": 0, "usable": 0}
    x, y = path_at(positions, [stack.times[k] for k in ks])
    s, v, out, dx, dy = sky.best(ks, x, y)
    here, hits = sky.on_path(ks, x, y)
    res = {"frames": len(ks), "usable": max(len(here), len(v)), "specks": max(hits, out)}
    if len(v) < MIN_USABLE:
        return res
    rest = np.sort(v)[:-2]
    beside = []
    for r in (9, 14, 20, 28, 38):
        for a in np.radians(np.arange(0, 360, 20)):
            c, u, *_ = sky.best(ks, x, y, round(r * math.cos(a)), round(r * math.sin(a)))
            if len(u) >= max(MIN_USABLE, 0.7 * len(v)):
                beside.append(c)
    # carrying a short track on is guesswork: only paths well pinned down are asked to go on
    more = _outside(sky, stack.times, positions, t0, t1, dx, dy) if len(positions) >= 6 else {}
    if len(positions) >= 6:
        more.update(_later(sky, stack.times, positions, t1, dx, dy))
    return {**res, "sigma": round(s, 1), "rest": round(_sum(rest), 1),
            "beside": round(float(np.percentile(beside, 98)), 1) if len(beside) >= 20 else None, **more}


def verdict(m: dict[str, Any], stacked: bool = False) -> list[str]:
    """Reasons against, in plain words. Empty = passed."""
    if m["usable"] < MIN_USABLE:
        if m.get("specks"):
            return ["cosmic rays: without the frames they hit too little is left"]
        return ["mostly in the glare, under the date or at the edge of the picture"]
    why = []
    if m["sigma"] < (MIN_SIGMA_STACKED if stacked else MIN_SIGMA):
        why.append("nothing is left without the cosmic rays that cross its path" if m.get("specks")
                   else "nothing there when all frames along its path are added up")
    elif m["beside"] is not None and m["sigma"] <= m["beside"]:
        why.append("the empty sky next to it adds up just as brightly")
    if m["rest"] < MIN_REST and not why:
        why.append("only one or two frames carry it, like cosmic rays")
    if not why and m["sigma"] < FAINT and m.get("outside_frames", 0) >= MIN_OUTSIDE_FRAMES and m["outside"] < MIN_OUTSIDE:
        why.append("faint, and gone just before and after the stretch it was found in")
    if not why and stacked and m["sigma"] < WAIT_BELOW and m.get("later_frames", 0) >= MIN_LATER_FRAMES and m["later"] < MIN_LATER:
        why.append("faint, and gone in the frames taken since")
    return why


def too_early(m: dict[str, Any], stacked: bool, age: timedelta) -> bool:
    """A faint find that passed so far, but whose next two hours of frames are not in yet."""
    return (stacked and "later_frames" in m and m["sigma"] < WAIT_BELOW and m["later_frames"] < MIN_LATER_FRAMES
            and age < timedelta(hours=WAIT_H))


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
                if e.get("method") != "stacked" or min(e.get("r") or [0.0]) < FADE_R:
                    m = {k: v for k, v in m.items() if not k.startswith("later")}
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
        elif too_early(rec, e.get("method") == "stacked", now - last):
            e["followup"].update(state="waiting", **{"for": "later"})
            count["waiting"] += 1
        else:
            count["passed"] += 1
    write_json(store, {"generated_at": iso(now), "checks": out})
    return count
