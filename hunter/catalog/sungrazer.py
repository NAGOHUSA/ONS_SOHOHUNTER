"""Reports already filed with the NASA/NRL Sungrazer Project.

The single most useful "is this already known?" check for live hunting:
https://sungrazer.nrl.navy.mil/plain-text-reports lists every recent report
with camera, date and ``HHMM x y`` positions. A candidate that follows a
reported object is labelled ``reported`` with a link to that report.

The page is HTML meant for people, so parsing is deliberately tolerant and
this provider fails soft. Be polite: one listing request per run, detail
pages only for reports on the right day and camera, everything cached.
"""
from __future__ import annotations

import html as htmllib
import re
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from ..config import INSTRUMENTS
from ..http import HttpClient, HttpError
from .base import FieldContext, KnownObject

SITE = "https://sungrazer.nrl.navy.mil"
# 100 per page: since CCOR-2 came online most reports are for that camera, and the
# newest 60 no longer reach back a full day for C2/C3.
LISTING = SITE + "/plain-text-reports?items_per_page=100"
_ID = re.compile(r"report_?([a-z]+)_?(\d{14})", re.I)
_FRAME = re.compile(r"(?<!\d)([0-2]\d):?([0-5]\d)\s+(\d{1,4}(?:\.\d+)?)\s+(\d{1,4}(?:\.\d+)?)(?!\d)")
_TYPES = ("Potential Comet", "Known Comet Now Entering", "Possible Fragment/Companion", "Correction",
          "Additional Observations", "Retracting Report")
_GROUPS = ("Kreutz", "Meyer", "Kracht II", "Kracht", "Marsden", "Non-Group")


@dataclass
class Report:
    rid: str
    path: str
    date: datetime | None
    camera: str | None
    sighting: str | None
    group: str | None
    frames: list[tuple[int, int, float, float]]      # hour, minute, x, y
    size: int = 1024
    origin: str = "Upper Left"


MIDNIGHT_H = 6.0     # a step back in time longer than this is a new day, a shorter one is rows out of order


def frame_times(rep: Report) -> list[tuple[datetime, float, float]]:
    """(time, x, y) of each reported position, in time order.

    A report has one date, so positions that run past midnight jump back to 00:xx and belong to the next day.
    People also type rows out of order (2012, 2000, 2024 in report_bb_20261230175550): a small step back is
    that, not midnight, and must not move the rest of the report a day on."""
    out, day, prev = [], 0, None
    for h, mi, x, y in rep.frames:
        clock = h + mi / 60.0
        if prev is not None and clock < prev - MIDNIGHT_H:
            day += 1
        elif prev is not None and day and clock > prev + 24.0 - MIDNIGHT_H:      # 2350, 0010, 2355: back before midnight
            day -= 1
        prev = clock
        out.append((rep.date + timedelta(days=day, hours=h, minutes=mi), x, y))
    return sorted(out, key=lambda q: q[0])


def _text(html: str) -> str:
    m = re.search(r"<main.*?</main>", html, re.S)
    t = m.group(0) if m else html
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    t = re.sub(r'<a [^>]*href="([^"]*)"[^>]*>', r" [\1] ", t)
    t = re.sub(r"<(br|/p|/tr|/li|/h\d|/div|/td)[^>]*>", "\n", t)
    return htmllib.unescape(re.sub(r"<[^>]+>", " ", t))


def parse_listing(html: str) -> list[Report]:
    """Split the listing into one block per report link and pull fields out
    of each block by pattern, not by position."""
    text = _text(html)
    parts = re.split(r"\[((?:/index\.php)?/report/report[a-z0-9]+)\]", text)
    out: list[Report] = []
    seen: set[str] = set()
    for i in range(1, len(parts) - 1, 2):
        path, block = parts[i], parts[i + 1]
        m = _ID.search(block) or _ID.search(path)
        if not m:
            continue
        rid = f"report_{m.group(1).lower()}_{m.group(2)}"
        if rid in seen:
            continue
        seen.add(rid)
        body = block[m.end():] if _ID.search(block) else block
        dm = re.search(r"(\d{4})-(\d{2})-(\d{2})", body)
        date = datetime(int(dm[1]), int(dm[2]), int(dm[3]), tzinfo=timezone.utc) if dm else None
        cm = re.search(r"\b(C2|C3|CCOR1|CCOR2)\b", body)
        frames = [(int(h), int(mi), float(x), float(y)) for h, mi, x, y in _FRAME.findall(body[dm.end():] if dm else body)]
        out.append(Report(rid, path.replace("/index.php", ""), date, cm.group(1) if cm else None,
                          next((s for s in _TYPES if s in body), None), next((g for g in _GROUPS if g in body), None), frames))
    return out


def parse_detail(html: str, rep: Report) -> Report:
    text = _text(html)
    m = re.search(r"Image Size\s+(\d{3,4})\s*x\s*\d{3,4}", text)
    if m:
        rep.size = int(m.group(1))
    m = re.search(r"\b(Upper Left|Lower Left|Upper Right|Lower Right)\b", text)
    if m:
        rep.origin = m.group(1)
    return rep


def to_upper_left_1024(rep: Report, x: float, y: float) -> tuple[float, float]:
    """Normalise a reported position to 1024-px, upper-left-origin pixels."""
    n = rep.size or 1024
    if "Right" in rep.origin:
        x = (n - 1) - x
    if "Lower" in rep.origin:
        y = (n - 1) - y
    k = 1024.0 / n
    return x * k, y * k


def to_pipeline_xy(rep: Report, x: float, y: float, instrument: str) -> tuple[float, float]:
    """A reported position in the pixel frame the pipeline works in for that
    camera. LASCO: 1024-px upper-left. CCOR: reports are measured on the
    2048x1920 image; the pipeline frame is that image halved and padded."""
    inst = INSTRUMENTS.get(instrument)
    if inst is None or (inst.native == (1024, 1024) and not inst.pad_top):
        return to_upper_left_1024(rep, x, y)
    w = float(rep.size or round(inst.native[0] * inst.report_scale))
    h = w * inst.native[1] / inst.native[0]
    if "Right" in rep.origin:
        x = (w - 1) - x
    if "Lower" in rep.origin:
        y = (h - 1) - y
    return inst.from_report_xy(x, y, w)


class SungrazerReportsProvider:
    name = "sungrazer_reports"

    def __init__(self, http: HttpClient, max_details: int = 15):
        self.http, self.max_details = http, max_details

    def listing_url(self, ctx: FieldContext) -> tuple[str, float]:
        """Live windows use the default listing (newest 60 reports). Archival
        windows use the site's own camera + date-range filter, which returns
        the reports filed for those dates (checked for 2025; how far back the
        report database reaches is not documented)."""
        if datetime.now(timezone.utc) - ctx.end < timedelta(days=2):
            return LISTING, 900.0
        q = {"field_sighting_type_value": "All", "field_camera_value": ctx.instrument, "field_comet_group_value": "All",
             "field_contributor_value": "", "field_report_date_value[min]": f"{ctx.start - timedelta(days=2):%Y-%m-%d}",
             "field_report_date_value[max]": f"{ctx.end + timedelta(days=1):%Y-%m-%d}", "items_per_page": "100"}
        return SITE + "/plain-text-reports?" + urllib.parse.urlencode(q), 7 * 86400.0

    def objects(self, ctx: FieldContext) -> list[KnownObject]:
        url, max_age = self.listing_url(ctx)
        reports = parse_listing(self.http.get_text(url, max_age=max_age))
        day0 = (ctx.start - timedelta(days=2)).date()
        day1 = ctx.end.date()
        out: list[KnownObject] = []
        fetched = 0
        for rep in reports:
            if rep.camera != ctx.instrument or rep.date is None or not rep.frames:
                continue
            if not (day0 <= rep.date.date() <= day1) or rep.sighting == "Retracting Report":
                continue
            if fetched < self.max_details:
                try:
                    parse_detail(self.http.get_text(SITE + rep.path, max_age=None), rep)
                    fetched += 1
                except HttpError:
                    pass
            ts, xs, ys = [], [], []
            for t, x, y in frame_times(rep):
                ux, uy = to_pipeline_xy(rep, x, y, ctx.instrument)
                ts.append(t); xs.append(ux); ys.append(uy)
            if ts[-1] < ctx.start - timedelta(hours=12) or ts[0] > ctx.end + timedelta(hours=12):
                continue
            label = f"{rep.sighting or 'Report'} ({rep.group or 'group n/a'})"
            out.append(KnownObject(label, "report", self.name, ts, xs, ys, None, SITE + rep.path, rep.rid))
        return out
