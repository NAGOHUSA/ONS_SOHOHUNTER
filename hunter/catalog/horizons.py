"""JPL Horizons provider: the Sun, planets and any listed small bodies as
seen from the spacecraft itself (Horizons observer codes: SOHO ``500@-21``,
GOES-19 ``500@-160133``, SOLAR-1/SWFO-L1 ``500@-231``; see
``Instrument.horizons_center``).

Using the spacecraft as the observer matters: SOHO's halo orbit shifts the
apparent Sun by up to ~0.26 deg relative to a geocentric ephemeris, which is
15 px in C3 and ~80 px in C2. From GOES-19 it is what puts the Moon, 6 deg of
parallax away from where the Earth's centre sees it, in the right place.
"""
from __future__ import annotations

import urllib.parse
from datetime import datetime, timedelta, timezone

from ..config import INSTRUMENTS
from ..geometry import SunState, ecliptic_to_offsets
from ..http import HttpClient, HttpError
from .base import FieldContext, KnownObject

API = "https://ssd.jpl.nasa.gov/api/horizons.api"
PLANETS = {"199": "Mercury", "299": "Venus", "499": "Mars", "599": "Jupiter", "699": "Saturn",
           "799": "Uranus", "899": "Neptune", "399": "Earth", "301": "Moon"}
SOHO = "500@-21"


def _query(http: HttpClient, command: str, start: datetime, stop: datetime, step: str,
           center: str = SOHO) -> list[tuple[datetime, float, float, float, float | None]]:
    params = {
        "format": "text", "COMMAND": f"'{command}'", "OBJ_DATA": "'NO'", "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'OBSERVER'", "CENTER": f"'{center}'",
        "START_TIME": f"'{start:%Y-%m-%d %H:%M}'", "STOP_TIME": f"'{stop:%Y-%m-%d %H:%M}'", "STEP_SIZE": f"'{step}'",
        "QUANTITIES": "'31,20,9'", "CSV_FORMAT": "'YES'", "ANG_FORMAT": "'DEG'", "EXTRA_PREC": "'YES'",
    }
    text = http.get_text(API + "?" + urllib.parse.urlencode(params), max_age=6 * 3600.0, timeout=45.0)
    if "$$SOE" not in text:
        raise HttpError(API, None, "Horizons returned no ephemeris: " + text.strip().splitlines()[-1][:160])
    rows = []
    for line in text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        c = [s.strip() for s in line.split(",")]
        t = datetime.strptime(c[0], "%Y-%b-%d %H:%M").replace(tzinfo=timezone.utc)
        try:
            mag = float(c[7])
        except (ValueError, IndexError):
            mag = None
        rows.append((t, float(c[3]), float(c[4]), float(c[5]), mag))
    return rows


def sun_state(http: HttpClient, t: datetime, center: str = SOHO) -> SunState:
    """Apparent Sun from the spacecraft at ``t`` (J2000-ecliptic longitudes)."""
    t0 = t.replace(second=0, microsecond=0)
    rows = _query(http, "10", t0, t0 + timedelta(hours=1), "1h", center)
    (_, lon0, lat0, d0, _), (_, lon1, *_rest) = rows[0], rows[1]
    rate = ((lon1 - lon0 + 540.0) % 360.0) - 180.0
    return SunState(lon0, lat0, d0, rate, "horizons-soho", "j2000")


class HorizonsProvider:
    """Planets (always) plus ``extra_bodies`` (Horizons designations such as
    ``DES=96P;CAP`` for periodic comets expected in the field)."""
    name = "horizons"

    def __init__(self, http: HttpClient, extra_bodies: dict[str, str] | None = None, margin_px: float = 60.0):
        self.http, self.extra, self.margin = http, dict(extra_bodies or {}), margin_px

    def objects(self, ctx: FieldContext) -> list[KnownObject]:
        start = ctx.start.replace(minute=0, second=0, microsecond=0)
        stop = ctx.end.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        inst = INSTRUMENTS.get(ctx.instrument)
        center = inst.horizons_center if inst else SOHO
        try:
            sun_rows = {r[0]: r for r in _query(self.http, "10", start, stop, "1h", center)}
        except HttpError:
            # A spacecraft's Horizons ephemeris can end before "now" (GOES-19 is propagated from
            # tracking data). The fallback observer is close enough for planets, not for the Moon.
            if not (inst and inst.horizons_fallback):
                raise
            center = inst.horizons_fallback
            sun_rows = {r[0]: r for r in _query(self.http, "10", start, stop, "1h", center)}
        out: list[KnownObject] = []
        skip = {"399"} if (inst and inst.moon and center == inst.horizons_center) else {"399", "301"}
        bodies = {**{k: v for k, v in PLANETS.items() if k not in skip}, **self.extra}
        for cmd, label in bodies.items():
            try:
                rows = _query(self.http, cmd, start, stop, "1h", center)
            except HttpError:
                continue                     # unknown designation or transient failure: skip this body
            ts, xs, ys, mag = [], [], [], None
            for t, lon, lat, _dist, m in rows:
                s = sun_rows.get(t)
                if s is None:
                    continue
                sun = SunState(s[1], s[2], s[3], ctx.sun.rate_deg_h, "horizons-soho", "j2000")
                xi, eta = ecliptic_to_offsets(lon, lat, sun)
                x, y = ctx.cam.offsets_to_pixel(xi, eta)
                ts.append(t); xs.append(float(x)); ys.append(float(y)); mag = m if m is not None else mag
            if not ts:
                continue
            size = ctx.cam.size
            if any(-self.margin <= x <= size + self.margin and -self.margin <= y <= size + self.margin for x, y in zip(xs, ys)):
                kind = "planet" if cmd in PLANETS else "comet"
                out.append(KnownObject(label, kind, self.name, ts, xs, ys, mag, "https://ssd.jpl.nasa.gov/horizons/"))
        return out
