"""Sort every published detection into "worth a look" or "probably not a
comet, because ..." and publish them as one list (``data/detections.json``)
for the all-cameras page.

Nothing is thrown away: this only decides the order a person sees things in.
The rules were checked on the 811 detections with cut-outs published between
2026-12-12 and 12-17: they left 4, two of which were the one real comet of
that week that the detector had found (CCOR-1 and CCOR-2).
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .report import TILE, write_json
from .timeutil import iso, parse_iso

log = logging.getLogger("hunter")

# Pipeline flags that on their own make a comet unlikely, in plain words.
BAD_FLAGS = {
    "chance_alignment_likely": "random specks could line up like this",
    "no_signal_between_detections": "vanishes in the frames in between",
    "faster_than_escape_speed": "too fast for anything falling past the Sun",
    "slower_than_freefall": "far too slow for a comet this close to the Sun",
    "radial_outflow": "moves straight out, like solar wind material",
    "near_sidereal": "moves with the background stars",
    "detector_column": "sits on a noisy camera column",
    "streak_like": "streaks, like cosmic rays",
}
MIN_FRAMES = 6
MIN_APPROACH_RSUN = 0.3

_LINES = [[(round(r * math.cos(a)), round(r * math.sin(a))) for r in (3, 4, 5)] for a in np.radians(np.arange(0, 180, 15))]


def point_test(tile: np.ndarray) -> tuple[float, float]:
    """(contrast in sigma, streakiness 0..1) of whatever is in the middle of
    a co-added cut-out. Streakiness compares the light 3-5 px out along the
    brightest direction with the dot itself: a comet gives a dot, the edge
    of a streamer or of the stray-light ring gives a line."""
    t = np.asarray(tile, np.float32)
    m = ndi.gaussian_filter(t, 0.65) - ndi.gaussian_filter(t, 2.5)
    mid = t.shape[0] // 2
    win = m[mid - 2:mid + 3, mid - 2:mid + 3]
    j, i = np.unravel_index(int(win.argmax()), win.shape)
    y, x = mid - 2 + int(j), mid - 2 + int(i)
    sig = 1.4826 * float(np.median(np.abs(m - np.median(m)))) + 1e-3
    peak = float(m[y, x])
    if peak <= 0:
        return 0.0, 1.0
    worst = max(float(np.mean([m[y + s * dy, x + s * dx] for dx, dy in line])) for line in _LINES for s in (1, -1))
    return peak / sig, max(0.0, worst / peak)


def coadd_tile(strip: Path) -> np.ndarray | None:
    try:
        a = np.asarray(Image.open(strip).convert("L"))
    except OSError:
        return None
    return a[:, -TILE:] if a.shape[0] == TILE and a.shape[1] >= TILE else None


def triage(c: dict[str, Any], strip: Path | None) -> dict[str, Any]:
    """``{"look": bool, "why": [reasons against]}``"""
    if c.get("method") == "stacked":            # had to pass its own, stricter tests to be listed at all
        return {"look": True, "why": []}
    why = [text for f, text in BAD_FLAGS.items() if f in c.get("flags", ())]
    tile = coadd_tile(strip) if strip else None
    if tile is None:
        why.append("no cut-out to check")
    else:
        contrast, streak = point_test(tile)
        if contrast < 5.0:
            why.append("nothing left when the frames are added up")
        elif streak > 0.35:
            why.append("adds up to a streak, not a dot (glare or streamer edge)")
    if c["n"] < MIN_FRAMES:
        why.append(f"seen in only {c['n']} frames")
    r0, r1 = c["motion"]["r_rsun"]
    if r0 - r1 < MIN_APPROACH_RSUN:
        why.append("not closing in on the Sun")
    return {"look": not why, "why": why}


def late_reports(entries: list[dict[str, Any]], positions: dict[str, list[dict]], reports) -> int:
    """Reports are often filed hours after the run that saw the object, when
    that run's own check found nothing. Compare every listed detection with
    the current report listing again. Returns how many were newly matched."""
    from .catalog.sungrazer import SITE, to_pipeline_xy
    from .config import INSTRUMENTS
    by_cam: dict[str, dict[str, list]] = {}
    for rep in reports:
        if rep.date is None or rep.camera not in INSTRUMENTS or rep.sighting == "Retracting Report":
            continue
        if rep.camera.startswith("CCOR"):
            rep.size = 2048                      # the listing omits the size; CCOR reports are measured on the full frame
        prev = None
        for h, mi, x, y in rep.frames:
            t = rep.date + timedelta(hours=h, minutes=mi)
            while prev is not None and t < prev:     # positions that run past midnight keep the first day's date
                t += timedelta(days=1)
            prev = t
            by_cam.setdefault(rep.camera, {}).setdefault(t.strftime("%Y-%m-%dT%H:%M"), []).append((rep, *to_pipeline_xy(rep, x, y, rep.camera)))
    n = 0
    for e in entries:
        if e["class"] != "candidate":
            continue
        tol = 6.0 * INSTRUMENTS[e["instrument"]].known_tol
        votes: dict[str, int] = {}
        for p in positions.get(e["id"], ()):
            for rep, x, y in by_cam.get(e["instrument"], {}).get(p["t"][:16], ()):
                if math.hypot(p["x"] - x, p["y"] - y) <= tol:
                    votes[rep.rid] = votes.get(rep.rid, 0) + 1
                    if votes[rep.rid] >= 2:
                        e["class"] = "reported"
                        e["match"] = {"name": f"{rep.sighting or 'Report'} ({rep.group or 'group not stated'})", "kind": "report",
                                      "ref": SITE + rep.path, "note": rep.rid}
        n += e["class"] == "reported"
    return n


KEEP = ("id", "instrument", "class", "tier", "score", "n", "opportunities", "span_min", "first", "last", "method", "stacked")


def build_detections(root: Path, days: float = 30.0, reports=()) -> dict[str, Any]:
    """One entry per object id over all cameras and runs. An id seen in
    several runs is listed from its best-scoring run; if any run matched it
    to a filed report or a known body, so does the entry."""
    root = Path(root)
    now = datetime.now(timezone.utc)
    best: dict[str, dict[str, Any]] = {}
    matched: dict[str, tuple[str, dict]] = {}
    runs: dict[str, int] = {}
    for p in sorted((root / "reports").glob("*/*.json")):
        try:
            rep = json.loads(p.read_text())
            if now - parse_iso(rep["window"]["end"]) > timedelta(days=days):
                continue
            for c in rep["candidates"]:
                if c["class"] == "candidate" and c["tier"] == "weak":
                    continue
                runs[c["id"]] = runs.get(c["id"], 0) + 1
                if c["class"] != "candidate":
                    matched[c["id"]] = (c["class"], c["match"])
                if c["id"] not in best or c["score"] > best[c["id"]]["score"]:
                    best[c["id"]] = {**c, "_run": p.relative_to(root).as_posix()}
        except (ValueError, KeyError, TypeError) as e:
            log.warning("detections list: skipped %s (%s)", p.name, e)
    out = []
    for cid, c in best.items():
        if cid in matched:
            c["class"], c["match"] = matched[cid]
        strip = (c.get("strip") or {}).get("file")
        m = c["motion"]
        try:
            t = triage(c, root / "strips" / strip if strip else None)
        except (ValueError, KeyError, IndexError) as e:
            t = {"look": False, "why": [f"could not be checked ({type(e).__name__})"]}
        out.append({**{k: c[k] for k in KEEP if c.get(k) is not None},
                    "speed": m["speed_px_h"], "r": m["r_rsun"], "sunward": m["sunward"],
                    "group": (c.get("group") or {}).get("name"),
                    "match": {k: c["match"].get(k) for k in ("name", "kind", "ref", "note")} if c.get("match") else None,
                    "strip": strip if strip and (root / "strips" / strip).exists() else None,
                    "run": c["_run"], "runs": runs[cid], "look": t["look"], "why": t["why"]})
    if reports:
        late_reports(out, {cid: c["positions"] for cid, c in best.items()}, reports)
    out.sort(key=lambda d: d["last"], reverse=True)
    res = {"generated_at": iso(now), "days": days, "detections": out}
    write_json(root / "detections.json", res)
    return res
