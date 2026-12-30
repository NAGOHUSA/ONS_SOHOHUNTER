"""A copy of the results that is safe to leave in a public repository: data/ -> lead_summary/summary.json.

The owner's scheduled comet check has no sign-in for the site, so it reads this file from the run's artifact. Anyone
with a GitHub account can download that too, so an open lead is only a code, a day and its quality numbers: no id, time,
position, speed, direction or picture. A code is made with a random key kept in data/private/ (the private bucket and the Actions
cache); without a key an id could be guessed back from its code, because ids are just a time and a pixel position.

Fields are picked one by one, so a new field in the data never gets out by itself. Usage: lead_summary.py [data] [out dir]
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import sys
from pathlib import Path

KNOWN_SKY = ("KNOWN", "ARTIFACT")


def load(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def key(data: Path) -> bytes:
    p = data / "private" / "lead_key"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(secrets.token_hex(32))
    return p.read_text().strip().encode()


def missed(c: dict, rep: dict) -> list[str]:
    """Which of the owner's tests for "ready to submit" a comet track does not pass. Words only, no positions."""
    ev, pos, out = c.get("evidence") or {}, c.get("positions") or [], []
    def need(ok: bool, text: str) -> None:
        if not ok:
            out.append(text)
    need(c.get("tier") == "strong" and c.get("score", 0) >= 80, "score")
    need((rep.get("known_checks") or {}).get("sungrazer_reports", "").startswith("ok"), "Sungrazer list not checked")
    need(c.get("n", 0) >= 6, "few detections")
    need((c.get("span_min") or 0) >= 60, "short time span")
    need(not c.get("flags"), "flags")
    need(((c.get("fit") or {}).get("rms_px") or 0) <= 1.0, "rough path")
    need((ev.get("expected_chance") if ev.get("expected_chance") is not None else 1) <= 0.05, "could be chance")
    need((ev.get("median_snr") or 0) >= 6, "faint")
    spots = [(p["x"], p["y"], p.get("flux")) for p in pos if p.get("flux")]
    need(len(set(spots)) == len(spots), "repeated frame")
    need(all(a["t"] < b["t"] for a, b in zip(pos, pos[1:])), "times out of order")
    drift = (((rep.get("calibration") or {}).get("star_drift_px_h") or {}).get("expected")) or None
    m = c.get("motion") or {}
    if drift and m.get("vx_px_h") is not None:
        need(math.hypot(m["vx_px_h"] - drift[0], m["vy_px_h"] - drift[1]) > 1.0, "moves like the stars")
    return out


def build(data: Path) -> dict:
    k = key(data)
    code = lambda i: hmac.new(k, i.encode(), hashlib.sha256).hexdigest()[:12]
    status, sky = load(data / "status.json", {}), load(data / "deepsky/status.json", {})
    comets, reports = [], {}
    for d in (load(data / "detections.json", {}) or {}).get("detections", []):
        rel = d.get("run") or ""
        if rel not in reports:
            reports[rel] = load(data / rel, {}) if rel else {}
        rep = reports[rel] or {}
        c = max((c for c in rep.get("candidates", []) if c["id"] == d["id"]), key=lambda c: c["score"], default=None)
        comets.append({"code": code(d["id"]), "camera": d["instrument"], "class": d["class"], "tier": d.get("tier"), "score": round(d["score"], 1), "day": d["last"][:10],
                       "n": d.get("n"), "look": bool(d.get("look")), "early_runs": d.get("early") or 0, "why": d.get("why") or [], "group": d.get("group"),
                       "stack_sigma": (d.get("stacked") or {}).get("sigma"), "flags": (c or {}).get("flags") or [], "not_ready": missed(c, rep) if c else ["no run report"]})
    deep = [{"code": code(c["id"]), "archive": c.get("archive"), "class": c["class"], "score": round(c["score"], 1), "review": (c.get("review") or {}).get("status")}
            for c in (load(data / "deepsky/registry.json", {}) or {}).get("candidates", [])]
    cams = {n: {"ok": bool(v.get("ok")), "last_frame": v.get("last_frame"), "strong": v.get("strong"), "possible": v.get("possible"),
                "sungrazer_reports": (v.get("known_checks") or {}).get("sungrazer_reports")} for n, v in (status.get("instruments") or {}).items()}
    return {"generated_at": status.get("generated_at"), "code_set": hashlib.sha256(k).hexdigest()[:8], "cameras": cams, "comets": comets,
            "deepsky": {"last_run_at": (sky.get("cursor") or {}).get("last_run_at"), "held": sky.get("held"), "candidates": deep}}


if __name__ == "__main__":
    data, out = Path(sys.argv[1] if len(sys.argv) > 1 else "data"), Path(sys.argv[2] if len(sys.argv) > 2 else "lead_summary")
    doc = build(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(doc, separators=(",", ":")))
    print(f"public lead summary: {len(doc['comets'])} comet tracks, {len(doc['deepsky']['candidates'])} deep-sky records")
