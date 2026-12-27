"""The last gate before a lead is called uncataloged. Standard library only: the publish step runs it too.

A lead is shown (and can raise an alert) only when the pictures prove that something moved and every check has run:
at least four detections, at three or more separate places on one line, star-shaped, really measurable in the
images, of steady brightness, and a completed JPL check without a match. Anything less is *held*: it goes to
``held.json`` with the reason instead of the registry. Nothing is deleted without a trace.

Measured 2026-12-27 on the live registry: all 27 uncataloged leads fail (one was asteroid 58957 whose JPL check
had been skipped, the others show no proof of motion). See docs/DEEP_SKY_PIPELINE.md, section 4, for what it costs.
"""
from __future__ import annotations

import math

PENDING = "waiting for the JPL check"
MIN_POINTS = 4                # detections on the track
MIN_PLACES = 3                # ... at this many places at least PLACE_FWHM apart; two exposures a minute apart are one place
PLACE_FWHM = 0.5
MIN_PSF = 5.0                 # "psf_consistency" (0-15): star-shaped, steady brightness
MIN_PATH = 11.0               # "path_fit" (0-20)
MIN_MEASURED = 0.6            # share of points bright enough to measure in the single frame (not just an upper limit)
MAX_MAG_RANGE = 1.5           # same filter, along the track
KEEP_REVIEW = ("confirmed", "followup")


def places(epochs: list[dict]) -> int:
    """How many separate spots the fitted path visits: a pair of exposures taken together counts once."""
    n = len(epochs)
    if n < 2:
        return n
    t = [e["mjd"] - epochs[0]["mjd"] for e in epochs]
    tm = sum(t) / n
    var = sum((v - tm) ** 2 for v in t)
    if var <= 0:
        return 1
    speed = math.hypot(*(sum((v - tm) * e[a] for v, e in zip(t, epochs)) / var for a in ("x", "y")))
    step = PLACE_FWHM * sorted(e["fwhm_px"] for e in epochs)[n // 2]
    count, last = 1, t[0]
    for v in t[1:]:
        if speed * (v - last) >= step:
            count, last = count + 1, v
    return count


def _measured(e: dict) -> bool:
    return any(not k.endswith("_limit") for k in e.get("mags") or {})


def hold_reason(c: dict) -> str | None:
    """Why this lead must not be shown as uncataloged, or None when it has earned it."""
    if c.get("class") != "UNCATALOGED_CANDIDATE" or (c.get("review") or {}).get("status") in KEEP_REVIEW:
        return None
    if c["kind"] == "transient":
        return "a lone spot on one night: no motion to prove it is real"
    ep = c["epochs"]
    if len(ep) < MIN_POINTS:
        return f"only {len(ep)} detections, {MIN_POINTS} needed"
    if places(ep) < MIN_PLACES:
        return f"only {places(ep)} separate places on the path, {MIN_PLACES} needed"
    seen = sum(map(_measured, ep))
    if seen < MIN_MEASURED * len(ep):
        return f"too faint to measure in {len(ep) - seen} of {len(ep)} frames"
    if c["breakdown"]["psf_consistency"] < MIN_PSF:
        return "not star-shaped, or its brightness jumps"
    if c["breakdown"]["path_fit"] < MIN_PATH:
        return "the points do not lie on one line"
    for band in {k for e in ep for k in e["mags"] if not k.endswith("_limit")}:
        m = [e["mags"][band] for e in ep if band in e["mags"]]
        if max(m) - min(m) > MAX_MAG_RANGE:
            return f"brightness changes by {max(m) - min(m):.1f} mag along the path"
    near = [f for f in c.get("flags", []) if f.startswith("probably known body")]
    if near:
        return near[0]
    if c["kind"] == "intra" and any(f.startswith("JPL small-body check not run") for f in c.get("flags", [])):
        return PENDING
    return None


def needs_recheck(c: dict) -> bool:
    """A held lead with a check still to run: JPL for a proven mover, ZTF's own alerts for a lone ZTF spot."""
    if c.get("held") == PENDING:
        return True
    return (c.get("kind") == "transient" and c.get("archive") == "ZTF"
            and not any(x.startswith("ZTF alerts (ALeRCE):") for x in c.get("vetting_log", [])))


def split(cands: list[dict]) -> tuple[list[dict], list[dict]]:
    """(to show, to hold); each held record carries its reason under ``held``."""
    show, held = [], []
    for c in cands:
        why = hold_reason(c)
        if why:
            held.append({**c, "held": why})
        else:
            show.append(c)
    return show, held


def merge_held(old: list[dict], new: list[dict], settled: set[str], cap: int = 200) -> list[dict]:
    """Newest first, one record per id, without the ids that are settled now. Leads still waiting are never cut."""
    by_id = {c["id"]: c for c in [*old, *new] if c["id"] not in settled}
    rows = sorted(by_id.values(), key=lambda c: (c["held"] == PENDING, c.get("registered_at") or ""), reverse=True)
    return [c for i, c in enumerate(rows) if i < cap or c["held"] == PENDING]
