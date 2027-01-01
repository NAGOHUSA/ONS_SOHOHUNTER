#!/usr/bin/env python3
"""Is a C2 find already known? Every find must pass this before Greg hears of it or a report is filled in.

  check_find.py 2012-01-04 "0636 1005 886;0648 993 880;..."      1024 pictures, (0,0) upper left

It looks at ALL of NRL's confirmation lists by the date of the IMAGES (the last column), whatever year the comet was
confirmed in: old finds are often confirmed many years later, by e-mail, with no report on the public list. (On
2026-12-31 a find of January 4, 2012 was filed although it was SOHO-3785, confirmed in 2019: only the 2011-2012 list had
been searched.) It compares the path with NRL's measured positions and with every report filed for those days.

Answers: KNOWN (do not file), LOOK (something near that day could not be compared: look by hand), CLEAR.
CLEAR still leaves: the messages of the SOHO group, and finds e-mailed to NRL after the lists end (the last date is printed).
"""
from __future__ import annotations

import re
import sys
import urllib.parse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
NRL = "https://sungrazer.nrl.navy.mil"
LIST = NRL + "/sites/sungrazer/files/confs/all_confirmations.txt"
MONTH = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
MATCH_PX, CARRY_H = 15, 3.0
Track = list[tuple[datetime, float, float]]


def image_dates(line: str) -> tuple[date, date] | None:
    """First and last day of the images: the LAST date of the line. Jan04,12 | Jan1-2,12 | Feb29-Mar01,12 | Jan 19, 2012 | 97/10/21-22"""
    old = re.search(r"\b(\d\d)/(\d\d)/(\d\d)(?:-(\d\d))?\b", line)
    if old:
        y, mo, d = (int(v) for v in old.groups()[:3])
        try:
            s = date(y + (1900 if y > 90 else 2000), mo, d)
        except ValueError:
            return None
        return s, s + timedelta(days=1 if old[4] else 0)
    m = re.findall(r"([A-Z][a-z]{2}) *(\d{1,2})(?: *- *([A-Z][a-z]{2})? *(\d{1,2}))? *, *(?:19|20)?(\d{2})(?!\d)", line)
    if not m or m[-1][0] not in MONTH:
        return None
    a, d1, b, d2, y = m[-1]
    year = int(y) + (1900 if int(y) > 90 else 2000)
    try:
        s = date(year, MONTH[a], int(d1))
    except ValueError:
        return None
    try:
        e = date(year, MONTH.get(b, MONTH[a]), int(d2)) if d2 else s
    except ValueError:                                      # "Sep30-31"
        e = s + timedelta(days=1)
    return s, (e if e >= s else date(e.year + 1, e.month, e.day))


def all_image_dates(line: str) -> list[tuple[date, date]]:
    """Both readings where the lists of 2000 to 2003 leave it open: 12/01/03 is December 1, 2003 (or year/month/day)."""
    r = image_dates(line)
    out = [r] if r else []
    for m in re.finditer(r"\b(\d\d)/(\d\d)/(0[0-6])\b", line):
        try:
            d = date(2000 + int(m[3]), int(m[1]), int(m[2]))
            out.append((d, d + timedelta(days=1)))
        except ValueError:
            pass
    return out


def confirmed_near(text: str, day: date, last: date) -> list[str]:
    near = lambda r: r[0] - timedelta(days=1) <= last and day <= r[1] + timedelta(days=1)
    return [" ".join(x.split()) for x in text.splitlines() if any(map(near, all_image_dates(x)))]


def undated(text: str) -> int:
    return sum(1 for x in text.splitlines() if re.match(r"\s*\d{4}\b", x) and image_dates(x) is None)


def parse_positions(text: str) -> Track:
    """NRL's measured C2 positions; its rows count from the bottom of the picture."""
    out = []
    for m in re.finditer(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)\s+C2\s+([\d.]+)\s+([\d.]+)", text):
        out.append((datetime.fromisoformat(f"{m[1]}T{m[2]}").replace(tzinfo=timezone.utc), float(m[3]), 1024 - float(m[4])))
    return out


def parse_track(day: str, lines: str) -> Track:
    out: Track = []
    d = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    for a in lines.split(";"):
        h, x, y = a.split()
        t = d.replace(hour=int(h[:2]), minute=int(h[2:]))
        if out and t < out[-1][0]:
            t += timedelta(days=1)
            d = t
        out.append((t, float(x), float(y)))
    return out


def separation(a: Track, b: Track) -> float | None:
    """Pixels between two paths at the same time; None when they are more than CARRY_H apart in time or b has one point."""
    if len(b) < 2 or len(a) < 2:
        return None
    if a[0][0] - b[-1][0] > timedelta(hours=CARRY_H) or b[0][0] - a[-1][0] > timedelta(hours=CARRY_H):
        return None
    t0 = a[0][0]
    h = lambda q: np.array([(p[0] - t0).total_seconds() / 3600 for p in q])
    lo, hi = max(h(a)[0], h(b)[0]), min(h(a)[-1], h(b)[-1])
    at = np.linspace(lo, hi, 9) if hi > lo else np.array([(lo + hi) / 2])
    def path(q):
        n = h(q)
        deg = 2 if len(q) >= 5 else 1
        return [np.polyval(np.polyfit(n, [p[i] for p in q], deg), at) for i in (1, 2)]
    (ax, ay), (bx, by) = path(a), path(b)
    return float(np.median(np.hypot(ax - bx, ay - by)))


def verdict(track: Track, near: list[str], positions: dict[str, Track | None], reports: list[tuple[str, str, Track]]) -> tuple[str, list[str]]:
    say, known, look = [], False, False
    for line in near:
        n = re.match(r"(\d{4})", line)
        pos = positions.get(n[1]) if n else None
        sep = separation(track, pos) if pos else None
        if sep is not None and sep < MATCH_PX:
            known = True
            say.append(f"KNOWN   SOHO-{n[1]}, {sep:.0f} px apart: {line}")
        elif pos and sep is not None:
            say.append(f"other   {sep:.0f} px apart: {line}")
        elif pos:
            say.append(f"other   at another time that day: {line}")
        else:
            look = True
            say.append(f"LOOK    no C2 positions to compare: {line}")
    for rid, kind, pos in reports:
        sep = separation(track, pos)
        gap = min(abs((p[0] - q[0]).total_seconds()) for p in track for q in pos) / 3600 if pos else 99
        if sep is not None and sep < MATCH_PX * 2:
            known = True
            say.append(f"KNOWN   report {rid} ({kind}), {sep:.0f} px apart")
        elif not pos or (sep is None and gap < 12) or sep is not None and sep < 80:
            look = True
            say.append(f"LOOK    report {rid} ({kind}): {'no positions' if not pos else f'{gap:.1f} h away, compare by hand'}")
    return ("KNOWN" if known else "LOOK" if look else "CLEAR"), say


def main(day: str, lines: str) -> int:
    from hunter.catalog.sungrazer import SITE, parse_listing, to_upper_left_1024
    from hunter.http import HttpClient
    http = HttpClient("ONS_SOHOHUNTER/2.0 (+https://github.com/NAGOHUSA/ONS_SOHOHUNTER)")
    track = parse_track(day, lines)
    first, last = track[0][0].date(), track[-1][0].date()
    text = http.get_text(LIST, max_age=0)
    dated = [r[1] for r in map(image_dates, text.splitlines()) if r]
    end = next(r[1] for r in map(image_dates, reversed(text.splitlines())) if r)
    if len(dated) < 4500:
        raise SystemExit("the confirmation list did not load whole; do not go on without it")
    near = confirmed_near(text, first, last)
    positions: dict[str, Track | None] = {}
    for n in {m[1] for m in (re.match(r"(\d{4})", x) for x in near) if m}:
        try:
            positions[n] = parse_positions(http.get_text(f"{NRL}/sites/sungrazer/files/comet_txts/soho{n}_xy.txt", max_age=0))
        except Exception:
            positions[n] = None
    rows = {}
    for page in range(6):
        q = {"field_sighting_type_value": "All", "field_camera_value": "C2", "field_comet_group_value": "All", "field_contributor_value": "",
             "field_report_date_value[min]": str(first - timedelta(days=1)), "field_report_date_value[max]": str(last + timedelta(days=1)),
             "items_per_page": "100", "page": page}
        got = parse_listing(http.get_text(SITE + "/plain-text-reports?" + urllib.parse.urlencode(q), max_age=0))
        new = [r for r in got if r.rid not in rows]
        rows.update({r.rid: r for r in new})
        if len(got) < 100 or not new:
            break
    reports = []
    for r in rows.values():
        if r.camera != "C2":
            continue
        pos, d = [], r.date
        for h, m, x, y in r.frames:
            try:
                t = d.replace(hour=h, minute=m, tzinfo=timezone.utc)
            except ValueError:
                continue
            if pos and t < pos[-1][0]:
                continue
            pos.append((t, *to_upper_left_1024(r, x, y)))
        reports.append((r.rid, f"{r.sighting}, {r.group}", pos))
    v, say = verdict(track, near, positions, reports)
    print(f"{v}   {len(dated)} confirmed comets (the list ends with images of {end}), {len(near)} near this day; {len(reports)} C2 reports; lines without a readable date: {undated(text)}")
    print("\n".join("  " + s for s in say))
    return 0 if v == "CLEAR" else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
