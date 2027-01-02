"""One work list for all three searches: what every open detection needs next, and who has to do it.

    you      a person has to look, decide or file
    auto     the software is still checking; nothing to do
    others   filed, waiting for the experts

``build`` returns the full list (data/next_steps.json, behind the sign-in: ids and links to the exact item).
``public`` strips it for data/public/stream.json: no id, link target, time, position, camera, score, frame count or picture of anything unconfirmed.
Called by scripts/public_summary.py on every publish.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
WATCH_H = 24             # a faint path that no later scan strengthened within a day is closed
CAMS = {"C2": "SOHO C2", "C3": "SOHO C3", "CCOR1": "CCOR-1", "CCOR2": "CCOR-2"}
PUBLIC = ("program", "owner", "count", "title", "why", "action")


def load(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _hours_old(iso: str, now: datetime) -> float:
    return (now - datetime.fromisoformat(iso.replace("Z", "+00:00"))) / timedelta(hours=1)


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def comets(det: dict, now: datetime) -> tuple[list[dict], int]:
    """(steps, faint paths that faded)"""
    out, faded = [], 0
    for d in det.get("detections", []):
        if d["class"] != "candidate":
            continue
        base = {"program": "comets", "count": 1, "id": d["id"], "score": round(d["score"]), "last": d["last"], "camera": d["instrument"],
                "link": f"./#inst={quote(d['instrument'])}&id={quote(d['id'])}&run={quote(d['run'], safe='')}"}
        cam = CAMS.get(d["instrument"], d["instrument"])
        if d["look"]:
            both = (d.get("second") or {}).get("state") == "seen"
            passed = both or bool(d.get("joint")) or (d.get("followup") or {}).get("state") == "passed"
            sun = d.get("sunward")
            heading = ", closing in on the Sun" if sun is True else ", moving away from the Sun" if sun is False else ""
            out.append({**base, "owner": "you" if passed else "auto", "title": f"Possible comet in {cam}, score {round(d['score'])}",
                        "why": f"Seen in {d['n']} frames{heading}. " + ("Both NOAA cameras show it." if both else "It passed the follow-up scan." if passed else "The follow-up scan has not finished."),
                        "action": "Blink the frames. If the dot is there in 5 or more in a row, report it to Sungrazer." if passed
                                  else "Nothing yet. The original frames are being fetched and checked again."})
        elif d.get("early"):
            if _hours_old(d["last"], now) > WATCH_H:
                faded += 1
            else:
                out.append({**base, "owner": "auto", "title": f"Faint path in {cam}, on watch",
                            "why": f"The same path turned up in {_plural(d['early'], 'scan')}, still too weak to report.",
                            "action": "Nothing yet. If later scans don't make it stronger within a day, it is closed."})
    return out, faded


def deep_sky(reg: dict, held: dict) -> list[dict]:
    out = []
    for c in reg.get("candidates", []):
        review = (c.get("review") or {}).get("status")
        if c["class"] != "UNCATALOGED_CANDIDATE" or review == "artifact":
            continue
        base = {"program": "deepsky", "count": 1, "id": c["id"], "score": round(c["score"]), "link": f"deepsky.html#{quote(c['id'])}"}
        if review == "submitted":
            out.append({**base, "owner": "others", "title": f"Moving object in {c['archive']}, reported", "why": "Filed and waiting for an answer.", "action": "Wait for the reply."})
        else:
            out.append({**base, "owner": "you", "title": f"Unlisted moving object in {c['archive']}, score {round(c['score'])}",
                        "why": "It passed the proof-of-motion test and matches no known asteroid or star.",
                        "action": "Blink the pictures. If the dot moves in a straight line, send it to the Minor Planet Center."})
    H = held.get("held", [])
    if H:
        why = Counter("only one night, so no motion to prove" if "lone spot" in str(c.get("held")) else "too few sightings to prove a path" for c in H)
        out.append({"program": "deepsky", "owner": "auto", "count": len(H), "link": "deepsky.html", "title": f"{_plural(len(H), 'unproven spot')} set aside",
                    "why": "; ".join(f"{n} with {w}" for w, n in why.most_common()).capitalize() + ".",
                    "action": "Nothing to do. One comes back only if a new scan finds the missing proof."})
    return out


def planets(reg: dict) -> list[dict]:
    items = reg.get("items", [])
    out = [{"program": "planets", "owner": "you", "count": 1, "id": i["id"], "link": f"planets.html#team:{quote(i['id'])}", "title": "Possible new planet",
            "why": "It passed all 14 checks, is on no list, and the dip is there again in another month.",
            "action": "Look at its light curve, then use Team up to ask an astronomer for help."} for i in items if i["class"] == "lead"]
    H = [i for i in items if i["class"] == "held"]
    if H:
        size = sum("size is not known" in (i.get("why") or "") for i in H)
        why = "The star's size is unknown, so the planet's is too." if size == len(H) else "Usually only one month of data so far."
        out.append({"program": "planets", "owner": "auto", "count": len(H), "link": f"planets.html#{quote(H[0]['id'])}", "title": f"{_plural(len(H), 'star dip')} waiting for proof",
                    "why": why, "action": "Nothing to do. Each one is checked again every week."})
    return out


def reports(root: Path = ROOT) -> list[dict]:
    return (load(root / "web/submitted/reports.json", {}) or {}).get("reports", [])


def build(data: Path, root: Path = ROOT, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    steps, faded = comets(load(data / "detections.json", {}) or {}, now)
    steps += deep_sky(load(data / "deepsky/registry.json", {}) or {}, load(data / "deepsky/held.json", {}) or {})
    steps += planets(load(data / "planets/registry.json", {}) or {})
    steps += [{**{k: i.get(k) for k in ("program", "count", "title", "why", "action", "added")}, "owner": "you"} for i in (load(root / "config/open_items.json", {}) or {}).get("items", [])]
    for r in reports(root):
        if r["status"] == "confirmed":
            continue
        n = len(r.get("endorsed_by") or [])
        steps.append({"program": "comets", "owner": "others", "count": 1, "link": f"report.html?id={quote(r['id'])}", "title": f"Possible {r['group'] + ' ' if r.get('group') else ''}comet of {datetime.fromisoformat(r['first'].replace('Z', '+00:00')):%b %-d}",
                      "why": "Filed with the Sungrazer Project" + (f", endorsed by {_plural(n, 'other hunter')}." if n else "."),
                      "action": "Nothing to do. Endorsements are checked every hour, confirmations every evening."})
    order = {"you": 0, "auto": 1, "others": 2}
    # Fresh single leads first (they go stale), then the rest by score.
    steps.sort(key=lambda s: (order[s["owner"]], "id" not in s, -(s.get("score") or 0)))
    return {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "steps": steps, "faded": faded, "by_hand": sum(s["count"] for s in steps if s.get("added")),
            "totals": {o: sum(s["count"] for s in steps if s["owner"] == o) for o in order}}


# Open leads on the public stream: counts and generic wording only. Filed reports (owner "others") stay as they are.
_GENERIC = {
    ("comets", "you"): ("Open comet lead", "A possible comet is waiting for review.", "The owner looks at open leads before anything is filed."),
    ("comets", "auto"): ("Comet check in progress", "The software is still checking a possible comet.", "Nothing to do yet."),
    ("deepsky", "you"): ("Open deep-sky lead", "A moving object is waiting for review.", "The owner looks at open leads before anything is sent on."),
    ("planets", "you"): ("Open planet lead", "A dip is waiting for review.", "The owner looks at open leads before asking for help."),
}


def public(doc: dict) -> dict:
    """Allow-list. Open leads keep only a count and generic wording. Filed reports keep their public titles."""
    steps = []
    for s in doc["steps"]:
        row = {k: s.get(k) for k in PUBLIC}
        generic = None if s.get("owner") == "others" or s.get("added") else _GENERIC.get((s.get("program"), s.get("owner")))
        if generic:
            row["title"], row["why"], row["action"] = generic
        steps.append(row)
    return {"totals": doc["totals"], "faded": doc["faded"], "by_hand": doc["by_hand"], "steps": steps}
