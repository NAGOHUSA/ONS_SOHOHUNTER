"""Is everything still being updated? Run every hour by timer.yml.

Reads only public files and tells Greg (scripts/notify.py) when something is older than it should be: once when it
goes stale, then once a day until it is fresh again. The memory is a small file in its own Actions cache.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import notify

HUNT = "https://comets.ournightsky.us/data/public/"
SITE = "https://raw.githubusercontent.com/NAGOHUSA/ONSLIVE/main/data/"
RUNS = "https://api.github.com/repos/NAGOHUSA/ONS_SOHOHUNTER/actions/workflows/report_status.yml/runs?status=success&per_page=1"
AGAIN_H = 24
PAGE = "https://github.com/NAGOHUSA/ONS_SOHOHUNTER/actions"
LIVE = "https://github.com/NAGOHUSA/ONSLIVE/actions"


def when(v) -> datetime | None:
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v / 1000, timezone.utc)
    return datetime.fromisoformat(v.replace("Z", "+00:00")) if v else None


def notes_end(notes: dict) -> datetime | None:
    """The day the hand-kept comet brightness list runs out: half of the comets have no later value."""
    ends = sorted(c["mags"][-1][0] for c in notes.values() if isinstance(c, dict) and c.get("mags"))
    return datetime.fromisoformat(ends[len(ends) // 2] + "T00:00:00+00:00") if ends else None


# name, file, how to read its time, oldest allowed in hours, where to look
CHECKS = [
    ("Comet scans", HUNT + "stream.json", lambda d: when((d.get("comets") or {}).get("at")), 5, PAGE),
    ("Deep-sky scans", HUNT + "stream.json", lambda d: when((d.get("deepsky") or {}).get("at")), 12, PAGE),
    ("Planet scans", HUNT + "planets.json", lambda d: when(d.get("last_scan")), 15, PAGE),
    ("Endorsements of your comet reports", RUNS, lambda d: when(d["workflow_runs"][0]["created_at"]), 8, PAGE),
    ("Video list on live.ournightsky.us", SITE + "videos.json", lambda d: when(d.get("updated")), 9, LIVE),
    ("Comets you can see tonight", SITE + "comets-now.json", lambda d: when(d.get("updated")), 40, LIVE),
    ("Satellite tracker", SITE + "sats.json", lambda d: when(d.get("updated")), 40, LIVE),
    ("Comet brightness list", SITE + "comets-notes.json", notes_end, 14 * 24, LIVE),
]


def fetch(url: str):
    head = {"User-Agent": "ons-freshness"}
    if url.startswith("https://api.github.com/") and os.environ.get("GH_TOKEN"):
        head["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=30) as r:
        return json.loads(r.read())


def stale(now: datetime, get=fetch) -> list[tuple[str, str, str]]:
    out, seen = [], {}
    for name, url, read, limit, link in CHECKS:
        try:
            if url not in seen:
                seen[url] = get(url)
            t = read(seen[url])
        except Exception as e:
            out.append((name, f"its file could not be read ({type(e).__name__})", link))
            continue
        age = (now - t) / timedelta(hours=1) if t else None
        if age is None or age > limit:
            out.append((name, "has no date" if age is None else f"last updated {age:.0f} hours ago" if age < 72 else f"last updated {age / 24:.0f} days ago", link))
    return out


def main(memory: Path) -> None:
    old = json.loads(memory.read_text()) if memory.exists() else {}
    bad, t = stale(datetime.now(timezone.utc)), time.time()
    # An unreadable file is often a hiccup: it counts only when the last run could not read it either.
    first = {n: 0 for n, why, _ in bad if "could not be read" in why and n not in old}
    due = [b for b in bad if b[0] not in first and t - old.get(b[0], 0) > AGAIN_H * 3600]
    new = {n: old.get(n, 0) for n, _, _ in bad} | first
    if due:
        ok = notify.send("Something stopped updating: " + ", ".join(n for n, _, _ in due), "\n".join(f"{n}: {why}." for n, why, _ in due) + "\n\nAsk Claude to look into it.", due[0][2])
        if any(ok.values()):
            new |= {n: t for n, _, _ in due}
    for n, why, _ in bad:
        print(f"STALE {n}: {why}")
    print(f"{len(CHECKS) - len(bad)} of {len(CHECKS)} fresh")
    memory.parent.mkdir(parents=True, exist_ok=True)
    memory.write_text(json.dumps(new))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".alerts/stale.json"))
