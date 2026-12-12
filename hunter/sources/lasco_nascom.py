"""SOHO/LASCO JPEGs from the NASA SOHO archive.

``https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/YYYY/c3/YYYYMMDD/``
holds one directory per day back to 1996, and receives the realtime frames
within minutes, so the same adapter serves live hunting and archival sweeps.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..http import HttpClient, HttpError
from ..timeutil import parse_frame_time
from .base import FrameRef

BASE = "https://soho.nascom.nasa.gov/data/REPROCESSING/Completed"


class LascoNascom:
    name = "lasco_nascom"
    instruments = ("C2", "C3")

    def __init__(self, http: HttpClient, size: int = 1024):
        self.http, self.size = http, size

    def day_url(self, instrument: str, day: datetime) -> str:
        return f"{BASE}/{day:%Y}/{instrument.lower()}/{day:%Y%m%d}/"

    def list_day(self, instrument: str, day: datetime) -> list[FrameRef]:
        url = self.day_url(instrument, day)
        today = datetime.now(timezone.utc).date()
        # past days never change; today's listing grows every few minutes
        max_age = 300.0 if (today - day.date()).days <= 1 else 7 * 86400.0
        try:
            html = self.http.get_text(url, max_age=max_age)
        except HttpError as e:
            if e.status == 404:          # no data that day (e.g. spacecraft safe mode)
                return []
            raise
        pat = re.compile(rf"(\d{{8}}_\d{{4}}_{instrument.lower()}_{self.size}\.jpg)")
        out = []
        for name in sorted(set(pat.findall(html))):
            t = parse_frame_time(name)
            if t:
                out.append(FrameRef(instrument, t, name, url + name))
        return out

    def list_frames(self, instrument: str, start: datetime, end: datetime) -> list[FrameRef]:
        day = start.replace(hour=0, minute=0, second=0, microsecond=0)
        out: list[FrameRef] = []
        while day <= end:
            out.extend(r for r in self.list_day(instrument, day) if start <= r.time <= end)
            day += timedelta(days=1)
        return sorted(out, key=lambda r: r.time)

    def fetch(self, ref: FrameRef, dest_dir: Path) -> Path:
        dest = Path(dest_dir) / ref.instrument / ref.name
        self.http.download(ref.url, dest, min_bytes=20_000)
        return dest
