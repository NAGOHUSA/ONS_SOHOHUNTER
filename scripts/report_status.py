"""Keep the endorsements of Greg's filed reports current. Run every hour by report_status.yml.

Reads each report's page on the Sungrazer site and writes new endorser names into web/submitted/reports.json.
It only ever adds or corrects names it can read: a page that looks odd changes nothing, a confirmed report is left
alone, and an endorsement that has gone is left to the daily check. Confirmations and new reports are not handled here.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import notify

FILE = Path(__file__).resolve().parents[1] / "web/submitted/reports.json"


def fetch(url: str) -> str:
    for last in (False, True):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ons-report-status"}), timeout=40) as r:
                return r.read().decode("utf-8", "replace")
        except OSError:
            if last:
                raise
            time.sleep(5)


def endorsers(page: str, rid: str) -> list[str]:
    """Names under "Endorsements" on a report page. ValueError if this is not that report's page."""
    t = re.sub(r"(?s)<(script|style).*?</\1>", "", page)
    L = [x.strip() for x in html.unescape(re.sub(r"<[^>]+>", "\n", t)).split("\n") if x.strip()]
    if rid not in L or "Post date" not in L or "Endorse this Report" not in L:
        raise ValueError("not a report page")
    if "Endorsements" not in L:
        return []
    names = L[L.index("Endorsements") + 1:L.index("Post date")]
    if not names or len(names) > 30 or any(len(n) > 60 for n in names):
        raise ValueError("endorsements could not be read")
    return names


def set_names(text: str, rid: str, names: list[str], at: str | None = None) -> str:
    """Change one entry and keep the rest of the hand-kept file as it is. at: when a new name was first seen; the site and the
    live stream show the report as breaking news for the rest of that day (Eastern time)."""
    a = text.index(f'"id": "{rid}"')
    b = text.find('"id": "report_', a + 10)
    b = len(text) if b < 0 else b
    e = re.sub(r'\s*"endorsed_by": \[[^\]]*\],', "", text[a:b], count=1)
    if at:
        e = re.sub(r'\s*"endorsed_at": "[^"]*",', "", e, count=1)
    block = '"status": "endorsed",\n   "endorsed_by": [\n' + ",\n".join("    " + json.dumps(n, ensure_ascii=False) for n in names) + "\n   ]," + (f'\n   "endorsed_at": "{at}",' if at else "")
    e, n = re.subn(r'"status": "(?:submitted|endorsed)",', lambda _: block, e, count=1)
    if n != 1:
        raise ValueError(f"no status line for {rid}")
    return text[:a] + e + text[b:]


def update(path: Path = FILE, get=fetch, pause: float = 1.0, now: float | None = None) -> tuple[list[tuple[dict, list[str]]], int]:
    """([(report, new names)], pages that could not be read)"""
    text, news, failed = path.read_text(), [], 0
    for r in json.loads(text)["reports"]:
        if r["status"] == "confirmed":
            continue
        try:
            names = endorsers(get(r["url"]), r["id"])
        except (OSError, ValueError) as e:
            print(f"{r['id']}: {e}")
            failed += 1
            continue
        have = r.get("endorsed_by") or []
        if names and names != have:
            new = [n for n in names if n not in have]
            text = set_names(text, r["id"], names, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)) if new else None)
            news.append((r, new))
        time.sleep(pause)
    if news:
        json.loads(text)
        path.write_text(text)
    return news, failed


def main() -> int:
    news, failed = update()
    new = [(r, names) for r, names in news if names]
    for r, names in news:
        print(f"{r['id']}: endorsed by {', '.join(names) or 'the same people'}")
    if new and "--tell" in sys.argv:
        what = [f"{r.get('group') or 'Possible'} comet of {r['first'][:10]}: {', '.join(names)}" for r, names in new]
        notify.send(f"{len(new)} of your comet reports {'has a new endorsement' if len(new) == 1 else 'have new endorsements'}", "\n".join(what), new[0][0]["url"])
    print(f"{len(news)} changed, {failed} could not be read")
    return 1 if failed and not news else 0


if __name__ == "__main__":
    raise SystemExit(main())
