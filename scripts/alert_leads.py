"""Tell Greg about a new lead the moment a run publishes it.

Sends it to his phone and/or inbox (scripts/notify.py). Three levels:

* BRIGHT COMET: unreported, ordinary-detector, strong in single frames, and past the
  follow-up scan. Highest ntfy priority so it can break through Do Not Disturb.
  Repeated at most every ~30 minutes, up to 3 times, until the lead is filed or passed on.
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
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import notify

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hunter.config import BrightAlertParams, load_config  # noqa: E402

SITE = "https://comets.ournightsky.us/"
FRESH_H = 8.0           # older than this the race is over
KEEP = 500              # titles remembered
FLOOD = 5               # this many at once is a camera problem, not comets
BRIGHT = "BRIGHT COMET"
BRIGHT_TAGS = ["rotating_light", "comet"]

STEPS = """1. Open the link and blink the frames. A comet is a small dot that moves smoothly toward the Sun.
2. Check that nobody has filed it: https://sungrazer.nrl.navy.mil/plain-text-reports
3. If it is a dot, it moves and it is not on the list, press **Report to Sungrazer** on the page and send it. The first report gets the credit.

Leave it if it is a streak, sits still, or jumps around."""


def bright_params(cfg=None) -> BrightAlertParams:
    if cfg is None:
        cfg = load_config(ROOT / "config" / "hunter.toml")
    return cfg.bright


def level(d: dict) -> str | None:
    if d["class"] != "candidate" or d.get("same_as"):
        return None
    return "LOOK NOW" if d["look"] else "Early watch" if d.get("early") else None


def partner_camera(d: dict, detections: list[dict]) -> str | None:
    """The other camera that saw the same unreported object, if the lists were linked."""
    for o in detections:
        if o.get("id") == d.get("id"):
            continue
        same = o.get("same_as") or {}
        if same.get("id") == d.get("id"):
            return o.get("instrument")
        mine = d.get("same_as") or {}
        if mine.get("id") == o.get("id"):
            return o.get("instrument")
    two = d.get("second") or {}
    if two.get("state") == "seen":
        return two.get("camera")
    return None


def is_bright(d: dict, params: BrightAlertParams | None = None) -> bool:
    """True only for a genuinely bright, unreported, follow-up-checked ordinary track."""
    p = params or bright_params()
    if not p.enabled:
        return False
    if d.get("class") != "candidate" or d.get("match") or d.get("cleared") or d.get("same_as"):
        return False
    if not d.get("look") or d.get("early") or d.get("joint"):
        return False
    if d.get("method") == "stacked":
        return False
    follow = d.get("followup") or {}
    if p.require_followup and follow.get("state") != "passed":
        return False
    snr, n, score = d.get("snr"), d.get("n"), d.get("score")
    if snr is None or n is None or score is None:
        return False
    return float(snr) >= p.min_median_snr and int(n) >= p.min_frames and float(score) >= p.min_score


def _parse_memory(raw) -> tuple[list[str], dict[str, dict]]:
    titles, bright = [], {}
    if not isinstance(raw, list):
        return titles, bright
    for item in raw:
        if isinstance(item, str):
            titles.append(item)
        elif isinstance(item, dict) and item.get("bright"):
            bright[str(item["bright"])] = item
    return titles, bright


def _bright_record(memory_bright: dict[str, dict], lead_id: str) -> dict:
    return memory_bright.get(lead_id) or {"bright": lead_id, "n": 0, "at": None}


def bright_due(d: dict, memory_bright: dict[str, dict], now: datetime, params: BrightAlertParams) -> bool:
    rec = _bright_record(memory_bright, d["id"])
    if rec["n"] >= params.max_sends:
        return False
    if rec["at"]:
        last = datetime.fromisoformat(str(rec["at"]).replace("Z", "+00:00"))
        if now - last < timedelta(minutes=params.repeat_minutes):
            return False
    return True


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


def new_bright(detections: list[dict], memory_bright: dict[str, dict], now: datetime,
               params: BrightAlertParams | None = None) -> list[dict]:
    p = params or bright_params()
    out = []
    for d in detections:
        if not is_bright(d, p):
            continue
        if now - datetime.fromisoformat(d["last"].replace("Z", "+00:00")) > timedelta(hours=FRESH_H):
            continue
        if bright_due(d, memory_bright, now, p):
            out.append(d)
    return out


def _camera_name(key: str | None) -> str:
    return {"CCOR1": "CCOR-1", "CCOR2": "CCOR-2"}.get(key or "", key or "")


def compose_bright(d: dict, detections: list[dict], n: int, params: BrightAlertParams) -> tuple[str, str]:
    link = f"{SITE}#inst={d['instrument']}&id={d['id']}&run={d['run']}"
    cam = _camera_name(d["instrument"])
    other = partner_camera(d, detections)
    seen = (f" It is also in {_camera_name(other)}." if other else "")
    reminder = "" if n <= 1 else f" This is reminder {n} of {params.max_sends}: the lead is still open."
    text = (f"A very bright unreported object is moving in {cam}. It is strong in single frames "
            f"(typical signal {d['snr']} sigma), not only when the pictures are added up.{seen} "
            f"That is the rare kind that could become bright enough to see without a telescope. Please look now."
            f"{reminder}\n\n{link}\n\n{STEPS}\n\nThis is an unconfirmed lead until Sungrazer confirms it.")
    return BRIGHT, text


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
    bright = title == BRIGHT or title.startswith(BRIGHT)
    sent_title = BRIGHT if bright else title.split(" (")[0]
    return any(notify.send(sent_title, plain, link, urgent=title.startswith("LOOK NOW") or bright,
                           tags=BRIGHT_TAGS if bright else None, bright=bright).values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--memory", type=Path, default=Path(".alerts/announced.json"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dets = json.loads((a.data / "detections.json").read_text())["detections"]
    raw = json.loads(a.memory.read_text()) if a.memory.exists() else []
    titles, bright_mem = _parse_memory(raw)
    params = bright_params()
    now = datetime.now(timezone.utc)
    bright = new_bright(dets, bright_mem, now, params)
    leads = new_leads(dets, titles, now)
    msgs = compose(leads)
    bright_msgs = []
    if len(bright) >= FLOOD:
        bright_msgs = [(f"Probably a camera problem: {len(bright)} bright leads at once",
                        f"{len(bright)} bright leads in one run is almost never comets. No rush.\n\n{SITE}detections.html")]
        bright = []
    else:
        for d in bright:
            n = _bright_record(bright_mem, d["id"])["n"] + 1
            bright_msgs.append(compose_bright(d, dets, n, params))
    if a.dry_run:                       # by hand, on your own computer
        print("\n".join(t for t, _ in bright_msgs + msgs))
        return
    sent_titles = [t for t, text in msgs if direct(t, text)]
    sent_bright = []
    for d, (t, text) in zip(bright, bright_msgs):
        if direct(t, text):
            rec = dict(_bright_record(bright_mem, d["id"]))
            rec["n"] = int(rec["n"]) + 1
            rec["at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            rec["bright"] = d["id"]
            bright_mem[d["id"]] = rec
            sent_bright.append(d["id"])
    if bright_msgs and not bright:
        # flood of bright leads: one calm message, remembered like the ordinary flood
        sent_titles += [t for t, text in bright_msgs if direct(t, text)]
    a.memory.parent.mkdir(parents=True, exist_ok=True)
    a.memory.write_text(json.dumps((titles + sent_titles)[-KEEP:] + list(bright_mem.values())))
    n_out, n_ok = len(msgs) + len(bright_msgs), len(sent_titles) + len(sent_bright)
    print(f"{n_out} new alert(s), {n_ok} delivered")
    if n_ok < n_out:
        print("::warning::an alert reached no channel; it is tried again on the next run")


if __name__ == "__main__":
    main()
