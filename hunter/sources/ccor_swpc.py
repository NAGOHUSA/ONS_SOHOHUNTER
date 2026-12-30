"""NOAA Compact Coronagraphs (CCOR-1 on GOES-19, CCOR-2 on SOLAR-1/SWFO-L1).

``https://services.swpc.noaa.gov/products/ccor1/fits/`` (and ``ccor2``) hold a
rolling ~3.5 weeks of calibrated frames (level 1B for CCOR-1, 1A for CCOR-2):
2048x1920 float32, one every 15 minutes, published 10-15 minutes after the
exposure, 8.6 MB each. These are the images Sungrazer reports for the CCOR
cameras are measured on ("2048x1920", origin upper left).

NOAA also publishes 8-bit JPEG2000 quick-looks of the same frames. They are
30x smaller but background-subtracted and clipped at zero, and on the same
window the detector finds about a quarter as many stars in them as in the
FITS (measured 2026-12-11: 331 vs 1401 per frame), so they are not used.

Each FITS is reduced once, on download, to what the pipeline needs and the
8.6 MB original is deleted:

* ``<name>.npz``: the image binned 2x2 to 1024x960, flipped to the usual
  row-0-at-the-top order and scaled to "counts" (``SCALE``), float32.
  A pipeline pixel is therefore exactly half a report pixel. CCOR-2 frames also carry
  ``full``, the same image unbinned (int16 counts), for the faint-comet search.
* ``<name>.json``: the pointing from the FITS header (Sun centre, plate
  scale, roll, lens polynomial, spacecraft position, eclipse flags). There
  is no Sun marker drawn on these images; this is what calibrates them.
"""
from __future__ import annotations

import json
import math
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..http import HttpClient
from .base import FrameRef

BASE = "https://services.swpc.noaa.gov/products"
FEEDS = {"CCOR1": "ccor1", "CCOR2": "ccor2"}
_FILE = re.compile(r"CCOR(\d)_1[AB]_(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)_V\d+_[A-Z]+\.fits")
# Mean solar brightness units -> counts. Chosen so the noise in the dark outer field is a few
# counts (2e-13 MSB -> 2), which is the range every threshold in the pipeline was tuned in.
SCALE = 1.0e13
BIN = 2
FULL_RES = ("CCOR1", "CCOR2")           # cameras whose frames also keep a full-resolution copy (~4 MB each)
OBLIQUITY_DEG = 23.4392911


class SkippedFrame(OSError):
    """The frame exists but must not be used (taken during an eclipse)."""


def _f(h, key: str, default: float | None = None) -> float | None:
    try:
        return float(h[key])
    except (KeyError, ValueError, TypeError):
        return default


def ecliptic_pole_angle(ra_deg: float, dec_deg: float) -> float:
    """Position angle (deg, from celestial north through east) of ecliptic
    north at a point on the sky. Zero at the solstices, up to +-23.4 deg at
    the equinoxes: the roll between a celestial-north-up image and the
    ecliptic-north-up frame the rest of the pipeline works in."""
    ra, dec, eps = math.radians(ra_deg), math.radians(dec_deg), math.radians(OBLIQUITY_DEG)
    east = (-math.sin(ra), math.cos(ra), 0.0)
    north = (-math.sin(dec) * math.cos(ra), -math.sin(dec) * math.sin(ra), math.cos(dec))
    pole = (0.0, -math.sin(eps), math.cos(eps))
    dot = lambda u, v: sum(p * q for p, q in zip(u, v))
    return math.degrees(math.atan2(dot(pole, east), dot(pole, north)))


def geometry_from_header(h, binning: int = BIN) -> dict | None:
    """Pointing of one frame in the pipeline's terms (0-based pixels of the
    ``binning``-times binned image, origin upper left, y down). ``h`` is the
    FITS header of the full-resolution frame (any mapping). Returns ``None``
    if the header has no usable WCS.

    * ``sun_center``: where helioprojective (0, 0) falls.
    * ``roll_deg``: rotation of ecliptic north from image-up, as used by
      :class:`hunter.geometry.Camera`.
    * ``radial``: ZPN polynomial of the lens (R = sum c_m * theta**m).
    """
    need = ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "PC1_1", "PC1_2", "PC2_1", "PC2_2",
            "CDELT1A", "CDELT2A", "PC1_1A", "PC1_2A", "PC2_1A", "PC2_2A", "CRVAL1A", "CRVAL2A", "NAXIS2")
    v = {k: _f(h, k) for k in need}
    if any(x is None for x in v.values()) or not v["CDELT1"]:
        return None
    # the same WCS for the binned image: binned pixel q covers full pixels 2q-1 and 2q (1-based)
    b = float(binning)
    height = v["NAXIS2"] / b
    for k in ("CRPIX1", "CRPIX2"):
        v[k] = (v[k] + (b - 1.0) / 2.0) / b
    for k in ("CDELT1", "CDELT1A", "CDELT2A"):
        v[k] *= b
    # Sun: helioprojective (0,0). The reference pixel is ~0.25 deg from it, so the
    # zenithal projection is linear there to better than 0.01 px.
    ix, iy = -v["CRVAL1"] / v["CDELT1"], -v["CRVAL2"] / v["CDELT1"]
    fx = v["CRPIX1"] + v["PC1_1"] * ix + v["PC2_1"] * iy          # PC is a rotation: inverse = transpose
    fy = v["CRPIX2"] + v["PC1_2"] * ix + v["PC2_2"] * iy
    # celestial north / east as directions in FITS pixel space (x right, y up)
    sn, se = math.copysign(1.0, v["CDELT2A"]), math.copysign(1.0, v["CDELT1A"])
    north = (sn * v["PC2_1A"], sn * v["PC2_2A"])
    east = (se * v["PC1_1A"], se * v["PC1_2A"])
    q = math.radians(ecliptic_pole_angle(v["CRVAL1A"], v["CRVAL2A"]))
    ex = math.cos(q) * north[0] + math.sin(q) * east[0]
    ey = math.cos(q) * north[1] + math.sin(q) * east[1]            # FITS y (up)
    # image y runs down, so "up" in FITS is -y in the image: Camera maps north to (-sin roll, -cos roll)
    roll = math.degrees(math.atan2(-ex, ey))
    parity = north[0] * east[1] - north[1] * east[0]               # > 0: east is left of north (a normal sky view)
    obs = [_f(h, k) for k in ("HAEX_OBS", "HAEY_OBS", "HAEZ_OBS")]
    obs_au = None
    if all(o is not None for o in obs):
        norm = math.sqrt(sum(o * o for o in obs))
        unit = 149_597_870_700.0 if norm > 1e10 else 149_597_870.7    # CCOR-1 writes metres, CCOR-2 kilometres
        obs_au = [o / unit for o in obs]
    radial = [_f(h, f"PV2_{m}", 0.0) for m in range(4)] if str(h.get("CTYPE1", "")).endswith("ZPN") else None
    return {
        "time": str(h.get("DATE-OBS")),
        "level": str(h.get("LEVEL", "")).strip(),
        "sun_center": [round(fx - 1.0, 3), round(height - fy, 3)],
        "optical_center": [round(v["CRPIX1"] - 1.0, 3), round(height - v["CRPIX2"], 3)],
        "plate_scale": round(abs(v["CDELT1"]) * 3600.0, 4),
        "roll_deg": round(roll, 4),
        "parity_ok": parity > 0,
        "radial": radial,
        "rsun_arcsec": _f(h, "RSUN_ARC"),
        "observer_hae_au": obs_au,
        "sun_moon_deg": None if _f(h, "SM_ANGLE") is None else round(math.degrees(_f(h, "SM_ANGLE")), 3),
        "moon_radius_deg": None if _f(h, "M_RADIUS") is None else round(math.degrees(_f(h, "M_RADIUS")), 4),
        "earth_eclipse": int(_f(h, "E_ECLPSE", 0.0) or 0),
        "moon_eclipse": int(_f(h, "M_ECLPSE", 0.0) or 0),
        "yaw_flip": int(_f(h, "YAWFLIP", 0.0) or 0),
    }


def sidecar_path(frame: str | Path) -> Path:
    return Path(frame).with_suffix(".json")


def load_sidecar(frame: str | Path) -> dict | None:
    try:
        return json.loads(sidecar_path(frame).read_text())
    except (OSError, ValueError):
        return None


def reduce_fits(fits_path: Path, dest: Path, full_res: bool = False) -> dict:
    """FITS -> ``dest`` (.npz, key ``img``, plus ``full`` if asked) + header sidecar. Returns the geometry."""
    from astropy.io import fits                      # only this adapter needs astropy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # NOAA writes BLANK on float data; astropy mentions it every time
        with fits.open(fits_path, memmap=False) as hdul:
            hdu = next(h for h in hdul if getattr(h, "data", None) is not None and h.data.ndim == 2)
            full = np.asarray(hdu.data, dtype=np.float32)
            header = dict(hdu.header)
    header.setdefault("NAXIS2", full.shape[0])
    hh, ww = (full.shape[0] // BIN) * BIN, (full.shape[1] // BIN) * BIN
    blocks = full[:hh, :ww].reshape(hh // BIN, BIN, ww // BIN, BIN)
    # A binned pixel is sky only if all four of its pixels are: masked pixels (NaN, or exactly 0
    # behind the occulter) stay exactly 0, which is how the pipeline recognises "not sky".
    good = np.isfinite(blocks) & (blocks != 0.0)
    img = np.where(good.all(axis=(1, 3)), np.nan_to_num(blocks).mean(axis=(1, 3)) * SCALE, 0.0)
    img = np.ascontiguousarray(img[::-1], dtype=np.float32)          # FITS row 0 is the bottom row
    geom = geometry_from_header(header) or {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    # The faint-comet search works at full resolution (hunter/fieldsearch.py). Whole counts are fine enough:
    # the pixel noise is about 4.
    extra = {}
    if full_res:
        whole = np.nan_to_num(full[:hh, :ww])[::-1] * SCALE
        extra["full"] = np.round(np.clip(whole, -32768, 32767)).astype(np.int16)
    np.savez_compressed(tmp, img=img, **extra)
    tmp.replace(dest)
    sidecar_path(dest).write_text(json.dumps(geom, separators=(",", ":")))
    return geom


def has_full(frame: Path) -> bool:
    try:
        with np.load(frame) as z:
            return "full" in z.files
    except (OSError, ValueError):
        return False


class CcorSwpc:
    name = "ccor_swpc"
    instruments = tuple(FEEDS)

    def __init__(self, http: HttpClient):
        self.http = http

    def dir_url(self, instrument: str) -> str:
        return f"{BASE}/{FEEDS[instrument]}/fits/"

    def list_frames(self, instrument: str, start: datetime, end: datetime) -> list[FrameRef]:
        url = self.dir_url(instrument)
        html = self.http.get_text(url, max_age=300.0, timeout=60.0)
        out: dict[str, FrameRef] = {}
        for m in _FILE.finditer(html):
            if f"CCOR{m.group(1)}" != instrument:
                continue
            y, mo, d, hh, mi, ss = (int(g) for g in m.groups()[1:])
            try:
                t = datetime(y, mo, d, hh, mi, ss, tzinfo=timezone.utc)
            except ValueError:
                continue
            if start <= t <= end:
                # canonical name, like the LASCO products; the 15-min cadence makes HHMM unique
                name = f"{t:%Y%m%d_%H%M}_{instrument.lower()}_1024.npz"
                out[name] = FrameRef(instrument, t, name, url + m.group(0))
        return sorted(out.values(), key=lambda r: r.time)

    def fetch(self, ref: FrameRef, dest_dir: Path) -> Path:
        dest = Path(dest_dir) / ref.instrument / ref.name
        geom = load_sidecar(dest) if dest.exists() else None
        full_res = ref.instrument in FULL_RES
        if geom is not None and full_res and not has_full(dest):
            geom = None                                     # cached before full-resolution copies were kept
        if geom is None:
            raw = dest.with_suffix(".fits")
            try:
                self.http.download(ref.url, raw, min_bytes=500_000)
                geom = reduce_fits(raw, dest, full_res)
            except (ValueError, StopIteration, KeyError) as e:       # truncated or unreadable file
                raise OSError(f"{ref.name}: cannot read FITS ({type(e).__name__}: {e})") from None
            finally:
                raw.unlink(missing_ok=True)
        if geom.get("earth_eclipse") or geom.get("moon_eclipse"):
            # GOES-19 passes through Earth's shadow around the equinoxes (and the Moon's now and
            # then). Those frames have no corona in them and would wreck the background model.
            raise SkippedFrame(f"{ref.name}: taken during an eclipse of the Sun by the "
                               f"{'Earth' if geom.get('earth_eclipse') else 'Moon'}")
        return dest
