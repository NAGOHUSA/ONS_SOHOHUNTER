"""Write data/public/stream.json: what the public live stream may say about the comet and deep-sky searches.

The rest of the data needs a sign-in. This file is built from an allow-list, field by field:
  * an unconfirmed lead gets its score and evidence, never its time, position, direction, id or star field;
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
    leads = []
    picked = sorted((d for d in L if d["look"] and d["class"] == "candidate"), key=lambda d: (d["last"][:10], d["score"]), reverse=True)[:3]
    for d in picked:
        c = next((c for c in (load(data / d["run"]) or {}).get("candidates", []) if c["id"] == d["id"]), None)
        if not c:
            continue
        m, ev, s = c.get("motion") or {}, c.get("evidence") or {}, c.get("strip")
        img = pics.add(data / "strips" / s["file"], lossless=True) if s else None
        leads.append({"camera": c["instrument"], "tier": c["tier"], "score": round(c["score"]), "n": c["n"], "of": c.get("opportunities") or c["n"],
                      "span_min": c.get("span_min"), "speed": m.get("speed_km_s_sky"), "sunward": bool(m.get("sunward")), "vs_escape": m.get("speed_vs_escape"),
                      "rms": (c.get("fit") or {}).get("rms_px"), "snr": ev.get("median_snr"), "compact": ev.get("compactness"), "brightening": ev.get("brightening"),
                      "chance": ev.get("expected_chance"), "flags": list(c.get("flags") or []), "group": (c.get("group") or {}).get("name"),
                      "strip": {"img": img, "n": s["n"], "tile": s["tile"], "detected": s["detected"]} if img else None})
    why = Counter(w.removeprefix("follow-up scan: ") for d in L if d["class"] == "candidate" and not d["look"] for w in d["why"] if not w.startswith("early watch"))
    by_camera = {k: {"ok": bool(v.get("ok")), "last_frame": v.get("last_frame"), "checked": sum(1 for d in L if d.get("instrument") == k),
                     "known": sum(1 for d in L if d.get("instrument") == k and d["class"] != "candidate"),
                     "open": sum(1 for d in L if d.get("instrument") == k and d["class"] == "candidate" and d["look"])} for k, v in st["instruments"].items()}
    # Newest pictures of one camera. They are public at NASA and NOAA, and nothing on them is marked.
    show = next((x["camera"] for x in leads if x["camera"] in cams), None) or ("C3" if "C3" in cams else next(iter(cams), None))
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
    leads = []
    for c in [c for c in good if c["class"] == "UNCATALOGED_CANDIDATE"][:2]:
        m = c.get("motion") or {}
        leads.append({**base(c), "class": "UNCATALOGED_CANDIDATE", "review": (c.get("review") or {}).get("status"), "flags": list(c.get("flags") or []),
                      "motion": {k: m.get(k) for k in ("rate", "fit_rms_arcsec", "pa_from_ecliptic")}, "epochs": _epochs(c, False),
                      "jpl_clear": any("SB-Ident" in x and "no match" in x for x in c.get("vetting_log") or [])})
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
    print(f"public summary: {len((doc['comets'] or {}).get('leads', []))} comet leads, {len((doc['deepsky'] or {}).get('leads', []))} deep-sky leads, {len(pics.used)} pictures")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
