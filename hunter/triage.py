"""Sort every published detection into "worth a look" or "probably not a
comet, because ..." and publish them as one list (``data/detections.json``)
for the all-cameras page.

Nothing is thrown away: this only decides the order a person sees things in.
The rules were checked on the 811 detections with cut-outs published between
2026-12-12 and 12-17: they left 4, two of which were the one real comet of
that week that the detector had found (CCOR-1 and CCOR-2).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .report import TILE, class_counts, write_json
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
# Brightest frame / typical frame. One cosmic-ray hit on an otherwise empty path makes a perfect dot in the
# co-add (2026-12-12 and 12-14: 8.4 and 4.7). The real comets of that week stayed at or below 1.9.
MAX_ONE_FRAME = 4.0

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
        if c.get("early"):
            return {"look": False, "why": [f"early watch: same faint path in {c['early']} runs, too weak to report yet"]}
        if c.get("joint") and "unconfirmed" in c.get("flags", ()):
            return {"look": False, "why": ["faint path in both NOAA cameras added together, waiting for a later scan to find it again"]}
        if "unconfirmed" in c.get("flags", ()):
            return {"look": False, "why": ["faint path, waiting for newer frames to confirm it"]}
        if c["tier"] != "strong":
            return {"look": False, "why": ["adds up to a dot, but only just stronger than luck can make"]}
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
    snr = [p["snr"] for p in c.get("positions", ()) if p.get("snr")]
    if len(snr) >= 3 and max(snr) >= MAX_ONE_FRAME * max(float(np.median(snr)), 0.1):
        why.insert(0, "one bright speck in a single frame, like a cosmic ray")
    if c["n"] < MIN_FRAMES:
        why.append(f"seen in only {c['n']} frames")
    r0, r1 = c["motion"]["r_rsun"]
    if r0 - r1 < MIN_APPROACH_RSUN:
        why.append("not closing in on the Sun")
    return {"look": not why, "why": why}


STAR_SEP_PX_H = 0.6      # closer than this to the run's star drift, and far too slow to be falling in: a star
STAR_FREEFALL = 0.25


def rides_with_stars(c: dict[str, Any], cal: dict | None) -> bool:
    """A faint star picked up in only some frames gives a clean, slow track. The detector's own star test divides
    by the speed error, so a long track a hair off the drift slips through (CCOR-2, 2026-12-28)."""
    drift = ((cal or {}).get("star_drift_px_h") or {}).get("measured")
    m, slow = c["motion"], (c.get("evidence") or {}).get("speed_vs_freefall")
    if not drift or slow is None or c.get("method") == "stacked":
        return False
    return slow < STAR_FREEFALL and math.hypot(m["vx_px_h"] - drift[0], m["vy_px_h"] - drift[1]) < STAR_SEP_PX_H


MAX_GAP_H = 10.0        # follow a reported comet this long before its first / past its last reported position


def _path(positions: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.array([parse_iso(p["t"]).timestamp() / 3600.0 for p in positions])
    return t, np.array([p["x"] for p in positions], float), np.array([p["y"] for p in positions], float)


def late_reports(entries: list[dict[str, Any]], positions: dict[str, list[dict]], reports) -> int:
    """Compare every listed detection with the current report listing again.

    Reports are often filed hours after the run that saw the object, and a
    comet stays in view long after the last position somebody filed. So the
    detection's own straight path is run back (or on) to the reported times,
    up to ``MAX_GAP_H`` away, with a tolerance that grows with the gap.

    A report with a single position ("Known Comet Now Entering" usually has
    just one) has no speed to compare. It counts when the track's path passes
    that spot at that time, unless the two name different comet groups.
    Returns how many were newly matched."""
    from .catalog.sungrazer import SITE
    from .config import INSTRUMENTS
    by_cam: dict[str, list] = {}
    for rep in reports:
        if rep.date is None or rep.camera not in INSTRUMENTS or rep.sighting == "Retracting Report" or not rep.frames:
            continue
        by_cam.setdefault(rep.camera, []).append((rep, _report_rows(rep)))
    n = 0
    for e in entries:
        pos = positions.get(e["id"], ())
        if e["class"] != "candidate" or len(pos) < 2:
            continue
        t, x, y = _path(pos)
        t0 = t.mean()
        fx, fy = np.polyfit(t - t0, x, 1), np.polyfit(t - t0, y, 1)
        tol0 = 6.0 * INSTRUMENTS[e["instrument"]].known_tol
        # A short track's speed is too uncertain to be run far: never further than 3 times its own length.
        reach = min(MAX_GAP_H, 3.0 * float(np.ptp(t)))
        best = None
        for rep, rows in by_cam.get(e["instrument"], ()):
            gap = np.maximum(np.maximum(t.min() - rows[:, 0], rows[:, 0] - t.max()), 0.0)
            near = gap <= reach
            single = len(rows) == 1
            if near.sum() < (1 if single else 2):
                continue
            if single and rep.group and e.get("group") and rep.group != e["group"]:
                continue
            r, g = rows[near], gap[near]
            # inside the track use its measured positions, outside run the straight line on
            px = np.where(g > 0, np.polyval(fx, r[:, 0] - t0), np.interp(r[:, 0], t, x))
            py = np.where(g > 0, np.polyval(fy, r[:, 0] - t0), np.interp(r[:, 0], t, y))
            if g.max() > 0 and not single:       # away from the overlap, going the same way at the same speed counts too
                v_rep = np.polyfit(rows[:, 0] - rows[0, 0], rows[:, 1:], 1)[0]
                if np.hypot(*(v_rep - (fx[0], fy[0]))) > max(1.5, 0.25 * np.hypot(*v_rep)):
                    continue
            off = float(np.median(np.hypot(px - r[:, 1], py - r[:, 2]) / (tol0 + 1.5 * g)))
            if off <= 1.0 and (best is None or off < best[0]):
                best = (off, rep)
        if best:
            rep = best[1]
            e["class"] = "reported"
            e["match"] = {"name": f"{rep.sighting or 'Report'} ({rep.group or 'group not stated'})", "kind": "report",
                          "ref": SITE + rep.path, "note": rep.rid}
            n += 1
    return n


G_RSUN_H2 = 5.104       # solar gravity at 1 solar radius, in solar radii per hour squared
JOIN_GAP_H = 16.0       # middle of the report to middle of the track
JOIN_MISS = (0.20, 0.55)   # solar radii: allowed miss with perfect speeds, and at most


def same_fall(rep: tuple, trk: tuple, noise: tuple[float, float]) -> float | None:
    """Can two short stretches of path, hours apart, be one falling body? ``rep`` and ``trk`` are (hours, u, v)
    with the Sun at the origin, in solar radii; ``noise`` is the position error of each.

    A sungrazer speeds up a lot in a few hours, so running a straight line on misses it (CCOR-2 Kracht comet of
    2026-12-29: reported at 10.5 px/h, found again 7 h later at 14.7). But gravity leaves little freedom: as seen
    on the sky the pull points exactly at the Sun and is never stronger than at the distance seen. So the way in
    between must match the mean of the two speeds, and the change of speed must be a pull towards the Sun.
    Returns the miss as a share of what is allowed (<= 1 is a match), or None."""
    mid, pos, vel, err = [], [], [], []
    for (t, u, v), sig in zip((rep, trk), noise):
        t = np.asarray(t, float)
        span = float(np.ptp(t))
        if len(t) < 3 or span < 0.45:
            return None
        m, xy = t.mean(), np.column_stack([u, v]).astype(float)
        (vx, vy), (x, y) = np.polyfit(t - m, xy, 1)
        mid.append(m); pos.append(np.array([x, y])); vel.append(np.array([vx, vy]))
        err.append(sig / math.sqrt(float(((t - m) ** 2).sum())))
    gap = mid[1] - mid[0]
    if not 1.0 <= abs(gap) <= JOIN_GAP_H:
        return None
    ev = math.hypot(*err)
    miss = float(np.hypot(*(pos[1] - pos[0] - gap * (vel[0] + vel[1]) / 2.0)))
    allowed = min(JOIN_MISS[0] + 0.5 * abs(gap) * ev, JOIN_MISS[1])
    here = (pos[0] + pos[1]) / 2.0
    r = float(np.hypot(*here))
    acc, g = (vel[1] - vel[0]) / gap, G_RSUN_H2 / r ** 2
    slack = 0.25 * g + 2.0 * ev / abs(gap)
    pull = -float(acc @ here) / r
    side = abs(float(acc[0] * here[1] - acc[1] * here[0])) / r
    if miss > allowed or not -slack <= pull <= 1.3 * g + slack or side > slack:
        return None
    return miss / allowed


def _report_rows(rep) -> np.ndarray:
    """(hours, x, y) of a filed report in the pipeline's pixels for its camera."""
    from .catalog.sungrazer import frame_times, to_pipeline_xy
    if rep.camera.startswith("CCOR"):
        rep.size = 2048                          # the listing omits the size; CCOR reports are measured on the full frame
    return np.array([(t.timestamp() / 3600.0, *to_pipeline_xy(rep, x, y, rep.camera)) for t, x, y in frame_times(rep)])


def _set_reported(e: dict[str, Any], rep) -> None:
    from .catalog.sungrazer import SITE
    e["class"] = "reported"
    e["match"] = {"name": f"{rep.sighting or 'Report'} ({rep.group or 'group not stated'})", "kind": "report",
                  "ref": SITE + rep.path, "note": rep.rid}


def fallen_reports(entries: list[dict[str, Any]], positions: dict[str, list[dict]], cals: dict[str, dict], reports) -> int:
    """Second look for reports ``late_reports`` could not reach: hours earlier or later, or filed from another
    camera. Everything is compared around the Sun, in solar radii (see ``same_fall``)."""
    by_cam: dict[str, dict] = {}
    for e in entries:                            # entries are newest runs last; any calibration of the camera will do
        if cals.get(e["id"]):
            by_cam[e["instrument"]] = cals[e["id"]]
    paths = []
    for rep in reports:
        cal = by_cam.get(rep.camera)
        if rep.date is None or cal is None or rep.sighting == "Retracting Report" or len(rep.frames) < 3:
            continue
        rows = _report_rows(rep)
        paths.append((rep, (rows[:, 0], *sky_rsun(cal, rows[:, 1], rows[:, 2])), 0.8 / cal["rsun_px"]))
    n = 0
    for e in entries:
        pos, cal = positions.get(e["id"], ()), cals.get(e["id"])
        if e["class"] != "candidate" or not cal or len(pos) < 5:
            continue
        t, x, y = _path(pos)
        trk = (t, *sky_rsun(cal, x, y))
        fits = [(m, rep) for rep, p, sig in paths if (m := same_fall(p, trk, (sig, 0.6 / cal["rsun_px"]))) is not None]
        if fits:
            _set_reported(e, min(fits, key=lambda q: q[0])[1])
            n += 1
    return n


def merge_positions(runs: list[list[dict]], tol_px: float = 5.0) -> list[dict]:
    """All positions of one object over the runs that saw it, best run first. The best-scoring run can be hours
    old, while the comet is still being followed: comparing only that run's stretch missed the CCOR-1 twin of
    2026-12-29. A run whose shared frames disagree (an id used twice) is left out."""
    out = {p["t"]: p for p in runs[0]} if runs else {}
    for r in runs[1:]:
        same = [math.hypot(p["x"] - out[p["t"]]["x"], p["y"] - out[p["t"]]["y"]) for p in r if p["t"] in out]
        if len(same) >= 2 and float(np.median(same)) <= tol_px:
            out.update({p["t"]: p for p in r if p["t"] not in out})
    return [out[t] for t in sorted(out)]


def write_back(root: Path, listed: list[dict[str, Any]]) -> dict[str, dict]:
    """Put matches found for the list into the run reports as well, so the run
    menu, the status page and the alert stop counting a reported comet as
    unexplained, and the match outlives the report scrolling off the Sungrazer
    log. Returns the corrected summary of each changed run, by run id."""
    hits = {e["id"]: e for e in listed if e["class"] != "candidate" and e.get("match")}
    root, changed = Path(root), {}
    for p in [*(root / "reports").glob("*/*.json"), *root.glob("latest_*.json")]:
        try:
            rep = json.loads(p.read_text())
            new = [c for c in rep["candidates"] if c["class"] == "candidate" and c["id"] in hits]
            if not new:
                continue
            for c in new:
                e = hits[c["id"]]
                c["class"], c["match"] = e["class"], {**e["match"], **({"same_as": e["same_as"]} if e.get("same_as") else {})}
            rep["summary"] = {**rep["summary"], **class_counts(rep["candidates"])}
            write_json(p, rep)
            changed[rep["run_id"]] = rep["summary"]
        except (ValueError, KeyError, TypeError) as e:
            log.warning("matches not written to %s (%s)", p.name, e)
    return changed


def sky_rsun(cal: dict[str, Any], x, y) -> tuple[np.ndarray, np.ndarray]:
    """Pixel -> offset from the Sun in solar radii with ecliptic north up, so cameras can be compared."""
    a = math.radians(cal.get("roll_used_deg") or 0.0)
    dx, dy = np.asarray(x, float) - cal["sun_center"][0], np.asarray(y, float) - cal["sun_center"][1]
    return (math.cos(a) * dx - math.sin(a) * dy) / cal["rsun_px"], (math.sin(a) * dx + math.cos(a) * dy) / cal["rsun_px"]


def link_cameras(entries: list[dict[str, Any]], positions: dict[str, list[dict]], cals: dict[str, dict], tol_rsun: float = 0.35) -> int:
    """The same comet seen by two cameras: say so (``same_as``), and if one of
    the two is already reported the other is no news either."""
    look = [e for e in entries if (e["look"] or e["class"] != "candidate") and cals.get(e["id"]) and len(positions.get(e["id"], ())) >= 2]
    tracks = {}
    for e in look:
        t, x, y = _path(positions[e["id"]])
        tracks[e["id"]] = (t, *sky_rsun(cals[e["id"]], x, y))
    n = 0
    for e in look:
        if e["class"] != "candidate":
            continue
        t, u, v = tracks[e["id"]]
        for o in sorted(look, key=lambda o: o["class"] == "candidate"):         # reported ones first
            if o["instrument"] == e["instrument"] or o["class"] == "known":
                continue
            t2, u2, v2 = tracks[o["id"]]
            lo, hi = max(t.min(), t2.min()), min(t.max(), t2.max())
            if hi - lo < 0.75:
                continue
            at = np.linspace(lo, hi, 8)
            d = np.hypot(np.interp(at, t, u) - np.interp(at, t2, u2), np.interp(at, t, v) - np.interp(at, t2, v2))
            if float(d.max()) <= tol_rsun:
                e["same_as"] = {"id": o["id"], "instrument": o["instrument"]}
                if o["class"] == "reported":
                    e["class"], e["match"] = "reported", o["match"]
                n += 1
                break
    return n


CLEARED = Path(__file__).resolve().parents[1] / "config" / "cleared_comets.json"


def clear_checked(entries: list[dict[str, Any]], path: Path = CLEARED) -> int:
    """Alerts a person has checked and closed: no longer a lead or on watch, with the reason."""
    try:
        cleared = json.loads(Path(path).read_text())["cleared"]
    except (OSError, ValueError, KeyError) as e:
        log.warning("cleared alerts not read (%s)", e)
        return 0
    n = 0
    for e in entries:
        why = cleared.get(hashlib.sha256(e["id"].encode()).hexdigest())
        if why and e["class"] == "candidate":
            e["look"], e["why"], e["cleared"] = False, [why], True
            e.pop("early", None)
            n += 1
    return n


KEEP = ("id", "instrument", "class", "tier", "score", "n", "opportunities", "span_min", "first", "last", "method", "stacked", "early", "joint")


def build_detections(root: Path, days: float = 30.0, reports=(), check=None) -> dict[str, Any]:
    """One entry per object id over all cameras and runs. An id seen in
    several runs is listed from its best-scoring run; if any run matched it
    to a filed report or a known body, so does the entry. ``check(entries,
    positions)`` is the follow-up scan (hunter/followup.py): it may take the
    "worth a look" mark away again."""
    root = Path(root)
    now = datetime.now(timezone.utc)
    best: dict[str, dict[str, Any]] = {}
    matched: dict[str, tuple[str, dict]] = {}
    runs: dict[str, int] = {}
    seen: dict[str, list[tuple[float, list[dict]]]] = {}
    for p in sorted((root / "reports").glob("*/*.json")):
        try:
            rep = json.loads(p.read_text())
            if now - parse_iso(rep["window"]["end"]) > timedelta(days=days):
                continue
            for c in rep["candidates"]:
                if c["class"] == "candidate" and c["tier"] == "weak":
                    continue
                runs[c["id"]] = runs.get(c["id"], 0) + 1
                seen.setdefault(c["id"], []).append((c["score"], c.get("positions", [])))
                if c["class"] != "candidate":
                    matched[c["id"]] = (c["class"], c["match"])
                if c["id"] not in best or c["score"] > best[c["id"]]["score"]:
                    best[c["id"]] = {**c, "_run": p.relative_to(root).as_posix(), "_cal": rep.get("calibration")}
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
            if rides_with_stars(c, c.get("_cal")) and BAD_FLAGS["near_sidereal"] not in t["why"]:
                t = {"look": False, "why": [BAD_FLAGS["near_sidereal"], *t["why"]]}
        except (ValueError, KeyError, IndexError) as e:
            t = {"look": False, "why": [f"could not be checked ({type(e).__name__})"]}
        ev = c.get("evidence") or {}
        extra = {k: ev[src] for k, src in (("snr", "median_snr"), ("compactness", "compactness")) if ev.get(src) is not None}
        out.append({**{k: c[k] for k in KEEP if c.get(k) is not None},
                    "speed": m["speed_px_h"], "r": m["r_rsun"], "sunward": m["sunward"],
                    "group": (c.get("group") or {}).get("name"),
                    "match": {k: c["match"].get(k) for k in ("name", "kind", "ref", "note")} if c.get("match") else None,
                    "strip": strip if strip and (root / "strips" / strip).exists() else None,
                    "run": c["_run"], "runs": runs[cid], "look": t["look"], "why": t["why"], **extra})
    pos = {cid: c.get("positions", []) for cid, c in best.items()}
    whole = {cid: merge_positions([q for _, q in sorted(v, key=lambda s: -s[0])]) for cid, v in seen.items()}
    cals = {cid: c["_cal"] for cid, c in best.items() if c.get("_cal")}
    if reports:
        late_reports(out, whole, reports)
        fallen_reports(out, whole, cals, reports)
    link_cameras(out, whole, cals)
    clear_checked(out)
    if check:
        try:
            log.info("follow-up scan: %s", check(out, pos))
        except Exception:                        # never lose the list over it
            log.exception("follow-up scan failed")
    out.sort(key=lambda d: d["last"], reverse=True)
    res = {"generated_at": iso(now), "days": days, "detections": out}
    write_json(root / "detections.json", res)
    return res
