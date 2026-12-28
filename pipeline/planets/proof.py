"""A dated proof report for every lead, written once and never changed.

It answers "what did you know, and when?" if somebody else reports the same star later. One file per lead in
data/planets/proof/, plus index.json with the SHA-256 of each file. The fingerprint (never the star) is also printed
in the public log and put in the owner's alert, so two outside records carry the date.

A dip that passed everything except "seen again in another month" gets a report too (stage "held"): a partner with a
telescope can supply exactly that missing proof.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

REPO = "https://github.com/NAGOHUSA/ONS_SOHOHUNTER"


def stage(it: dict) -> str | None:
    """Same rule as stage() in web/js/teamup.js."""
    if it["class"] == "lead":
        return "lead"
    if it["class"] == "held" and it.get("rp") and not it.get("match") and it["checks"] and all(v[0] for k, v in it["checks"].items() if k != "again"):
        return "held"
    return None


def timing(it: dict) -> dict:
    """The newest month with the dip, with rough errors: good enough to plan a night, not a fit."""
    best = {"sector": it["sector"], "t0": it["t0"], "period": it["period"], "n": it["dips"], "snr": it["snr"]}
    for m in (it.get("months") or {}).get("tested", []):
        if m["ok"] and m.get("t0") and m["sector"] > best["sector"]:
            best = m
    n, dur = max(2, best["n"]), it["dur_h"] / 24
    one = math.hypot(dur * math.sqrt(n) / max(best["snr"], 1), 0.002)          # days, for a single dip
    return {"sector": best["sector"], "mid_dip_bjd_tdb": round(best["t0"] + 2457000, 4), "mid_dip_error_d": round(one * 2 / math.sqrt(n), 5),
            "period_d": best["period"], "period_error_d": round(one * math.sqrt(12 / (n ** 3 - n)), 6)}


def report(it: dict, kind: str, curves: dict, now: str) -> dict:
    env = os.environ.get
    run = f"{REPO}/actions/runs/{env('GITHUB_RUN_ID')}" if env("GITHUB_RUN_ID") else None
    return {"title": "Planet Hunter proof report", "status": "A possible planet, not a discovery: astronomers have to confirm it.", "stage": kind, "id": it["id"],
            "first_flagged_utc": it["found"], "written_utc": now, "found_by": "Our Night Sky Planet Hunter, https://comets.ournightsky.us",
            "software": {"code": REPO, "commit": env("GITHUB_SHA"), "run": run, "rules_version": it.get("gate")},
            "data": f"NASA TESS 2-minute light curve, sector {it['sector']}, from MAST at STScI",
            "star": {"tic": it["star"]["tic"], **{k: v for k, v in it["star"].items() if k != "tic"}},
            "dip": {"period_d": it["period"], "first_mid_dip_bjd_tdb": round(it["t0"] + 2457000, 4), "duration_h": it["dur_h"], "depth_ppm": it["depth_ppm"],
                    "depth_error_ppm": round(it["depth_ppm"] / max(it["snr"], 1)), "signal_to_noise": it["snr"], "dips_seen": it["dips"], "each_dip": it.get("each"),
                    "planet_radius_earths": it["rp"]},
            "best_timing": timing(it), "error_note": "Errors are rough estimates from the signal strength, not from a full fit.",
            "checks": {k: {"passed": bool(v[0]), "result": v[1]} for k, v in it["checks"].items()}, "other_months": it.get("months"), "verdict": it["why"],
            "flagged_by_nasa_search": it.get("nasa"),
            "lists_searched": ["NASA Exoplanet Archive confirmed planets", "TESS Objects of Interest", "ExoFOP community candidates", "TESS Eclipsing Binary Catalog", "AAVSO Variable Star Index"],
            "light": {"units": "days BTJD (BJD - 2457000) and parts per million", "month": curves.get("month"), "mid_dips": curves.get("mids"), "folded_hours": curves.get("fold")}}


def freeze(data: Path, items: list[dict], now: str | None = None) -> list[str]:
    """Write the missing reports. Returns the new fingerprints."""
    now = now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    box = Path(data) / "proof"
    idx = box / "index.json"
    known = json.loads(idx.read_text()) if idx.exists() else {}      # a damaged index must stop here, not be replaced
    new = []
    for it in items:
        kind = stage(it)
        src = Path(data) / "curves" / f"{it['id']}.json"
        name = f"{it['id']}.{kind}.json"
        if not kind or name in known or not src.exists():
            continue
        raw = json.dumps(report(it, kind, json.loads(src.read_text()), now), indent=1, allow_nan=False).encode()
        box.mkdir(parents=True, exist_ok=True)
        (box / name).write_bytes(raw)
        known[name] = {"id": it["id"], "stage": kind, "sha256": hashlib.sha256(raw).hexdigest(), "written": now}
        new.append(known[name]["sha256"])
    if new:
        tmp = idx.with_suffix(".tmp")
        tmp.write_text(json.dumps(known, indent=1))
        tmp.replace(idx)
    return new
