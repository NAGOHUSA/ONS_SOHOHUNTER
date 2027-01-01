"""Tell Greg about a new lead the moment a run publishes it.

Sends it to his phone and/or inbox (scripts/notify.py). Two levels, once each per object:

* LOOK NOW: unreported and past every test. In a replay of 2026-11-26..12-25 the
  faint-comet search raised one doubtful lead per camera (C2, CCOR-2) at this
  level in the whole month; the others were real comets.
* Early watch: too faint to report, but worth being ready for.

What was already announced is kept in a small file in the private Actions cache (--memory). Nothing goes to
GitHub issues or the log: both are public, and an id holds the time and place of the object. An alert that
no channel delivered is tried again on the next run. Nothing is ever submitted from here: a person checks and files.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import notify

SITE = "https://comets.ournightsky.us/"
FRESH_H = 8.0           # older than this the race is over
KEEP = 500              # titles remembered
FLOOD = 5               # this many at once is a camera problem, not comets

STEPS = """1. Open the link and blink the frames. A comet is a small dot that moves smoothly toward the Sun.
2. Check that nobody has filed it: https://sungrazer.nrl.navy.mil/plain-text-reports
3. If it is a dot, it moves and it is not on the list, press **Report to Sungrazer** on the page and send it. The first report gets the credit.

Leave it if it is a streak, sits still, or jumps around."""


def level(d: dict) -> str | None:
    if d["class"] != "candidate" or d.get("same_as"):
        return None
    return "LOOK NOW" if d["look"] else "Early watch" if d.get("early") else None


def new_leads(detections: list[dict], titles: list[str], now: datetime) -> list[tuple[str, dict]]:
    out = []
    for d in detections:
        lv = level(d)
        if lv is None or now - datetime.fromisoformat(d["last"].replace("Z", "+00:00")) > timedelta(hours=FRESH_H):
            continue
        done = [t for t in titles if d["id"] in t]
        if any(lv in t or "LOOK NOW" in t or "camera" in t for t in done):
            continue
        out.append((lv, d))
    return out


def compose(leads: list[tuple[str, dict]]) -> list[tuple[str, str]]:
    if len(leads) >= FLOOD:
        return [(f"Probably a camera problem: {len(leads)} leads at once ({' '.join(d['id'] for _, d in leads)})",
                 f"{len(leads)} new leads in one run is almost never comets. No rush.\n\n{SITE}detections.html")]
    out = []
    for lv, d in leads:
        link = f"{SITE}#inst={d['instrument']}&id={d['id']}&run={d['run']}"
        if lv == "LOOK NOW":
            sure = d.get("method") == "stacked" and d["instrument"] in ("C2", "CCOR2")
            odds = ("This is the kind worth submitting: in a replay of a whole month, all but one of the leads this strong from this camera were real comets."
                    if sure else "This one was found by the ordinary search, which is fooled more often (glare, stars). Only submit it if it is a clean moving dot.")
            two = d.get("second") or {}
            cam = {"CCOR1": "CCOR-1", "CCOR2": "CCOR-2"}.get(two.get("camera"), "")
            if two.get("state") == "seen":
                odds = (f"It is in both NOAA cameras: {cam} shows it too, {two['sigma']} sigma along the matching path, more than any of "
                        f"{two['paths']} paths beside it. That makes noise or a camera fault very unlikely.")
            elif d.get("joint"):
                a, b = d["joint"]["shares"]
                odds = (f"Too faint for one camera: it was found by adding up both NOAA cameras ({a} sigma in CCOR-1, {b} in CCOR-2), and a later scan found it again. "
                        "This search is new, so look carefully before you submit it.")
            elif two.get("state") == "not_seen":
                odds += f" {cam} does not show it. That is common for faint comets and does not rule it out."
            text = (f"**Unreported comet lead in {d['instrument']}. Please look now, other hunters see the same pictures.** {odds}\n\n"
                    f"{link}\n\n{STEPS}\n\nThis is an unconfirmed lead until Sungrazer confirms it.")
        else:
            text = (f"The same faint path has come back in {d['early']} runs of {d['instrument']}. It is too weak to report yet "
                    f"(about 1 in 7 of these turns out to be a comet), but have a look and be ready: a second alert follows if it gets stronger.\n\n{link}")
        out.append((f"{lv}: {d['id']}", text))
    return out


def direct(title: str, text: str) -> bool:
    """Send one composed alert. True if at least one channel delivered it."""
    link = re.search(re.escape(SITE) + r"\S*", text).group(0)
    plain = text.replace("**", "").replace(link, "").replace("\n\n\n\n", "\n\n").strip()
    return any(notify.send(title.split(" (")[0], plain, link, urgent=title.startswith("LOOK NOW")).values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--memory", type=Path, default=Path(".alerts/announced.json"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dets = json.loads((a.data / "detections.json").read_text())["detections"]
    titles = json.loads(a.memory.read_text()) if a.memory.exists() else []
    msgs = compose(new_leads(dets, titles, datetime.now(timezone.utc)))
    if a.dry_run:                       # by hand, on your own computer
        print("\n".join(t for t, _ in msgs))
        return
    sent = [t for t, text in msgs if direct(t, text)]
    a.memory.parent.mkdir(parents=True, exist_ok=True)
    a.memory.write_text(json.dumps((titles + sent)[-KEEP:]))
    print(f"{len(msgs)} new alert(s), {len(sent)} delivered")
    if len(sent) < len(msgs):
        print("::warning::an alert reached no channel; it is tried again on the next run")


if __name__ == "__main__":
    main()
