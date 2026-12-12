"""Helioviewer fallback (api.helioviewer.org, API v2).

Used when the NASA archive is unreachable. ``getClosestImage`` is stepped
through the window and ``getJP2Image`` returns the original 8-bit JPEG2000,
which is decoded and written out as a PNG named like the NASA product.

EXPERIMENTAL, opt-in (``--source lasco_nascom,helioviewer``). Listing,
download and JPEG2000 decoding were verified against the live API. What is
NOT verified is geometric equivalence with the NASA product: Helioviewer
serves the image in detector orientation with its own reference pixel, and
there is no Sun-marker ring to calibrate from. Frames are rotated by the
nearest multiple of 180 deg and the star-drift measurement absorbs the
remaining roll, so detection and tracking work, but Sun-centre-dependent
outputs (distance, group corridors, ephemeris matches) should not be
trusted from this source until refPixelX/Y + rotation are applied and
checked against a NASA frame of the same time.
"""
from __future__ import annotations

import io
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image

from ..http import HttpClient
from .base import FrameRef

API = "https://api.helioviewer.org/v2"
SOURCE_ID = {"C2": 4, "C3": 5}


class Helioviewer:
    name = "helioviewer"
    instruments = ("C2", "C3")

    def __init__(self, http: HttpClient, step_min: float = 12.0):
        self.http, self.step_min = http, step_min
        self._meta: dict[str, dict] = {}

    def list_frames(self, instrument: str, start: datetime, end: datetime) -> list[FrameRef]:
        sid = SOURCE_ID[instrument]
        seen: dict[str, FrameRef] = {}
        t = start
        while t <= end:
            meta = self.http.get_json(f"{API}/getClosestImage/?date={t:%Y-%m-%dT%H:%M:%SZ}&sourceId={sid}", max_age=600.0)
            when = datetime.strptime(meta["date"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=start.tzinfo)
            if start <= when <= end and meta["id"] not in seen:
                name = f"{when:%Y%m%d_%H%M}_{instrument.lower()}_{meta['width']}.png"
                seen[meta["id"]] = FrameRef(instrument, when, name, f"{API}/getJP2Image/?id={meta['id']}")
                self._meta[name] = meta
            t += timedelta(minutes=self.step_min)
        return sorted(seen.values(), key=lambda r: r.time)

    def fetch(self, ref: FrameRef, dest_dir: Path) -> Path:
        dest = Path(dest_dir) / ref.instrument / ref.name
        if dest.exists():
            return dest
        im = Image.open(io.BytesIO(self.http.get(ref.url, max_age=None, timeout=90.0))).convert("L")
        rot = float(self._meta.get(ref.name, {}).get("rotation", 0.0)) % 360.0
        if 90.0 < rot < 270.0:
            im = im.rotate(180)
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.save(dest)
        return dest
