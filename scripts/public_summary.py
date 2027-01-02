"""Write data/public/stream.json: what the public live stream may say about the comet and deep-sky searches.

The rest of the data needs a sign-in. This file is built from an allow-list, field by field:
  * an open lead (not yet filed or passed on) appears only as a count and generic wording: no score, method, frames, speed, picture or star field;
  * detections the follow-up scans ruled out appear only as counts;
  * known asteroids and stars are public already and come with their pictures;
  * "next" is the shared work list without ids or links (scripts/next_steps.py); "reports" are reports already filed in public.
The full work list goes to data/next_steps.json, behind the sign-in.
Pictures are re-encoded and named by their content, so a name gives nothing away either.
Runs on every publish (.github/actions/publish). Readable without a sign-in: see OPEN in firebase/functions/lib/app.js.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import next_steps  # noqa: E402

FRAMES, SIDE, KEEP_S = 10, 620, 3 * 3600


def load(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


class Pictures:
    def __init__(self, folder: Path):
        self.dir, self.used = folder, set()
        folder.mkdir(parents=True, exist_ok=True)

    def add(self, src: Path, side: int | None = None, lossless: bool = False) -> str | None:
        try:
            im = Image.open(src).convert("RGB")
        except OSError:
            return None
        if side:
            im = im.resize((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "WEBP", lossless=lossless, quality=82)
        name = hashlib.sha256(buf.getvalue()).hexdigest()[:16] + ".webp"
        if not (self.dir / name).exists():
            (self.dir / name).write_bytes(buf.getvalue())
        self.used.add(name)
        return name

    def prune(self, memory: Path) -> None:
        """The stream may still hold the previous summary: a picture stays three hours after its last use."""
        now, seen = time.time(), load(memory, {})
        seen = {k: v for k, v in seen.items() if now - v < KEEP_S} | {k: round(now) for k in self.used}
        memory.write_text(json.dumps(seen))
        for p in self.dir.glob("*.webp"):
            if p.name not in seen:
                p.unlink()


def comets(data: Path, pics: Pictures) -> dict | None:
    st, det = load(data / "status.json"), load(data / "detections.json")
    if not st or not det:
        return None
    cams = {k: v for k, v in st["instruments"].items() if v.get("ok") and v.get("report")}
    L = det["detections"]
    # Open leads stay private: counts only. No pictures, scores, methods or motion.
    leads = []
    why = Counter(w.removeprefix("follow-up scan: ") for d in L if d["class"] == "candidate" and not d["look"] for w in d["why"] if not w.startswith("early watch"))
    by_camera = {k: {"ok": bool(v.get("ok")), "last_frame": v.get("last_frame"), "checked": sum(1 for d in L if d.get("instrument") == k),
                     "known": sum(1 for d in L if d.get("instrument") == k and d["class"] != "candidate"),
                     "open": sum(1 for d in L if d.get("instrument") == k and d["class"] == "candidate" and d["look"])} for k, v in st["instruments"].items()}
    # Newest pictures of one camera. They are public at NASA and NOAA, and nothing on them is marked.
    show = "C3" if "C3" in cams else next(iter(cams), None)
    frames = []
    if show:
        for f in [f for f in (load(data / cams[show]["report"]) or {}).get("frames", []) if f.get("url")][-FRAMES:]:
            img = pics.add(data / f["url"], SIDE)
            if img:
                frames.append({"img": img, "t": f["t"]})
    return {"at": st["generated_at"], "cameras": len(cams), "images": sum(v.get("frames") or 0 for v in cams.values()), "days": det.get("days"), "checked": len(L),
            "ruled_out": sum(1 for d in L if d["class"] == "candidate" and not d["look"]), "reported": sum(1 for d in L if d["class"] == "reported"),
            "known": sum(1 for d in L if d["class"] == "known"), "by_camera": by_camera,
            "reasons": [[w, n] for w, n in why.most_common(4)], "leads": leads, "show": show, "frames": frames}


def _epochs(c: dict, dates: bool) -> list[dict]:
    """Known objects keep their dates. For a lead only the gaps between sightings are given."""
    E, t0 = c["epochs"], c["epochs"][0]["mjd"]
    return [{"mjd": e["mjd"] if dates else round(e["mjd"] - t0, 4), "snr": e.get("snr"), "mags": e.get("mags") or {}, **({"iso": e["iso"]} if dates else {})} for e in E]


def _in_cell(s: dict) -> bool:
    return any(x.get("det") and 0 <= x["det"][0] <= s["cell"] and 0 <= x["det"][1] <= s["cell"] for x in s.get("cells") or [])


def deep_sky(data: Path, pics: Pictures, slot: int) -> dict | None:
    st, reg = load(data / "deepsky/status.json"), load(data / "deepsky/registry.json")
    if not st or not reg:
        return None
    good = sorted((c for c in reg["candidates"] if c["class"] != "ARTIFACT_SUSPECT" and (c.get("review") or {}).get("status") != "artifact" and c.get("epochs")),
                  key=lambda c: -c["score"])
    base = lambda c: {"archive": c["archive"], "regime": c.get("regime"), "score": round(c["score"])}
    leads = []                                  # open deep-sky leads: the uncataloged count only
    known, seen = [], set()
    for c in good:
        name = (c.get("match") or {}).get("designation")
        if c["class"].startswith("KNOWN") and name and name not in seen and c.get("strip") and _in_cell(c["strip"]):
            seen.add(name)
            known.append(c)
    out = []
    for i in range(len(known)):                              # three at a time, moving on through the day
        if len(out) == 3:
            break
        c = known[(slot * 3 + i) % len(known)]
        s, m, mt = c["strip"], c.get("motion") or {}, c["match"]
        img = pics.add(data / "deepsky/strips" / f"{c['id']}.webp", lossless=True)
        if img:
            out.append({**base(c), "class": c["class"], "match": {k: mt.get(k) for k in ("designation", "catalog", "sep_arcsec", "rate")}, "motion": {"rate": m.get("rate")}, "ecliptic_lat": c.get("ecliptic_lat"),
                        "epochs": _epochs(c, True), "strip": {"img": img, **{k: s.get(k) for k in ("n", "cell", "gap", "scale")}, "cells": [{"iso": x["iso"], "det": x.get("det")} for x in s["cells"]]}})
    cur, by = st.get("cursor") or {}, (st.get("registry") or {}).get("by_class") or {}
    return {"at": st["generated_at"], "tiles": cur.get("tiles_done") or 0, "sky_tiles": st.get("sky_total_tiles") or 0, "refound": by.get("KNOWN_SOLAR_SYSTEM_BODY", 0),
            "stars": by.get("KNOWN_VARIABLE", 0), "held": st.get("held") or 0, "uncataloged": by.get("UNCATALOGED_CANDIDATE", 0), "leads": leads, "known": out}


def write(p: Path, doc: dict) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    tmp.replace(p)


def main(data: Path) -> None:
    out = data / "public"
    pics = Pictures(out / "img")
    doc = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "comets": comets(data, pics), "deepsky": deep_sky(data, pics, int(time.time() // 7200))}
    todo = next_steps.build(data)
    write(data / "next_steps.json", todo)
    doc |= {"next": next_steps.public(todo), "reports": next_steps.reports()}
    write(out / "stream.json", doc)
    pics.prune(out / "img-used.json")
    open_comets = sum(v.get("open") or 0 for v in ((doc["comets"] or {}).get("by_camera") or {}).values())
    print(f"public summary: {open_comets} open comet leads (counts only), {(doc['deepsky'] or {}).get('uncataloged', 0)} uncataloged deep-sky, {len(pics.used)} pictures")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
