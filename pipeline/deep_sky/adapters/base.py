"""Shared plumbing for the survey adapters.

* ``SurveyHttp``: urllib client with per-host politeness intervals, honouring of
  ``Retry-After`` on 429/503, exponential back-off with jitter, an identifying
  User-Agent, a request budget per run, and a small on-disk cache (archive
  cutouts are immutable, so they are cached by URL).
* ``ExposureMeta`` / ``Exposure``: what every adapter returns.
* ``pick_spread``: chooses visits / exposures evenly over the available baseline.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np

# Archives ask automated clients to identify themselves. A contact can be added
# through the DEEPSKY_CONTACT environment variable (set it as a repository variable).
_CONTACT = os.environ.get("DEEPSKY_CONTACT", "").strip()
USER_AGENT = ("ONS-DeepSkyBlink/1.0 (+https://comets.ournightsky.us/deepsky.html; citizen-science archive blink"
              + (f"; {_CONTACT}" if _CONTACT else "") + ")")


class SurveyError(RuntimeError):
    def __init__(self, url: str, status: int | None, message: str):
        super().__init__(f"{url}: {message}")
        self.url, self.status = url, status


class BudgetExceeded(SurveyError):
    pass


@dataclass
class SurveyHttp:
    """Thread-safe. One instance is shared by all adapters in a run so the
    per-host intervals apply across archives that live on the same host (IRSA
    serves NEOWISE, ZTF and the TAP catalogues)."""
    cache_dir: Path | None = None
    timeout: float = 90.0
    retries: int = 4
    backoff: float = 2.0
    max_requests: int = 2000                  # hard cap per process (runaway guard)
    host_interval: dict = field(default_factory=lambda: {
        "irsa.ipac.caltech.edu": 0.35,
        "ps1images.stsci.edu": 0.35,
        "www.legacysurvey.org": 0.5,
        "ssd-api.jpl.nasa.gov": 1.0,
        "ssd.jpl.nasa.gov": 1.0,
    })
    default_interval: float = 0.5

    def __post_init__(self):
        self._lock = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}
        self._last: dict[str, float] = {}
        self._penalty: dict[str, float] = {}       # extra delay after a 429, decays on success
        self.requests = 0
        self.bytes = 0
        self.errors: list[str] = []
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

    def _cpath(self, url: str) -> Path | None:
        if not self.cache_dir:
            return None
        return Path(self.cache_dir) / (hashlib.sha256(url.encode()).hexdigest()[:40] + ".bin")

    def _host_lock(self, host: str) -> threading.Lock:
        with self._lock:
            return self._host_locks.setdefault(host, threading.Lock())

    def _wait(self, host: str) -> None:
        iv = self.host_interval.get(host, self.default_interval) + self._penalty.get(host, 0.0)
        with self._host_lock(host):
            dt = time.monotonic() - self._last.get(host, 0.0)
            if dt < iv:
                time.sleep(iv - dt)
            self._last[host] = time.monotonic()

    @staticmethod
    def _retry_after(headers) -> float | None:
        v = headers.get("Retry-After") if headers else None
        if not v:
            return None
        try:
            return max(0.0, float(v))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(v).timestamp() - time.time())
            except (TypeError, ValueError):
                return None

    def get(self, url: str, *, cache: bool = True, max_age: float | None = None,
            timeout: float | None = None, min_bytes: int = 1, retries: int | None = None) -> bytes:
        """``max_age`` None = cache forever (immutable archive products)."""
        retries = self.retries if retries is None else retries
        cp = self._cpath(url) if cache else None
        if cp and cp.exists() and (max_age is None or time.time() - cp.stat().st_mtime < max_age):
            return cp.read_bytes()
        host = urllib.parse.urlsplit(url).netloc
        last: Exception | None = None
        for attempt in range(retries + 1):
            with self._lock:
                if self.requests >= self.max_requests:
                    raise BudgetExceeded(url, None, f"request budget of {self.max_requests} reached")
                self.requests += 1
            self._wait(host)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                    body = r.read()
                if len(body) < min_bytes:
                    raise SurveyError(url, None, f"short response ({len(body)} bytes)")
                with self._lock:
                    self.bytes += len(body)
                    self._penalty[host] = self._penalty.get(host, 0.0) * 0.5
                if cp:
                    tmp = cp.with_suffix(f".{threading.get_ident()}.tmp")
                    tmp.write_bytes(body)
                    tmp.replace(cp)
                return body
            except urllib.error.HTTPError as e:
                if e.code in (429, 503):
                    ra = self._retry_after(e.headers)
                    with self._lock:
                        self._penalty[host] = min(30.0, max(self._penalty.get(host, 0.0) * 2, 2.0))
                    if ra is not None and attempt < retries:
                        time.sleep(min(ra, 120.0))
                        last = e
                        continue
                elif e.code in (400, 401, 403, 404, 410, 413, 414):
                    raise SurveyError(url, e.code, f"HTTP {e.code}") from None
                last = e
            except SurveyError as e:
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
            if attempt < retries:
                time.sleep(self.backoff * (2 ** attempt) * random.uniform(0.7, 1.3))
        if cp and cp.exists():
            return cp.read_bytes()
        with self._lock:
            self.errors.append(f"{host}: {str(last)[:160]}")
        raise SurveyError(url, getattr(last, "code", None), f"failed after {retries + 1} attempts: {last}")

    def text(self, url: str, **kw) -> str:
        return self.get(url, **kw).decode("utf-8", errors="replace")

    def json(self, url: str, **kw) -> Any:
        return json.loads(self.text(url, **kw))

    def stats(self) -> dict:
        return {"requests": self.requests, "mb": round(self.bytes / 1e6, 2), "errors": self.errors[-10:]}


# ---------------------------------------------------------------------------
@dataclass
class ExposureMeta:
    archive: str               # NEOWISE | ZTF | PS1 | LEGACY
    band: str                  # W1, W2, zg, zr, zi, g, r, i, z, y
    mjd: float
    url: str                   # cutout URL (centre/size already applied)
    obs_code: str              # MPC observatory code (C51 WISE, I41 ZTF, F51 PS1)
    visit: int = -1            # filled by group_visits
    quality: float = 1.0       # higher is better (used to choose within a visit)
    zp: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return hashlib.sha1(self.url.encode()).hexdigest()[:12]


@dataclass
class Exposure:
    meta: ExposureMeta
    data: np.ndarray            # float32, NaN where unusable
    wcs: Any                    # astropy.wcs.WCS (celestial, 2 axes)
    header: dict                # small JSON-safe subset for provenance
    zp: float | None            # magnitude zero point for ``data`` as delivered
    saturate: float | None
    fwhm_arcsec: float
    exptime: float | None = None


def read_fits(body: bytes, hdu: int = 0):
    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        warnings.simplefilter("ignore", UserWarning)
        hl = fits.open(io.BytesIO(body), memmap=False)
        h = hl[hdu].header
        data = np.asarray(hl[hdu].data, dtype=np.float32)
        wcs = WCS(h, naxis=2)
    return data, h, wcs


HEADER_KEYS = ("DATE-OBS", "MJD-OBS", "MJD_OBS", "OBSMJD", "EXPTIME", "MAGZP", "FPA.ZP", "SEEING",
               "FILTER", "BAND", "SATURATE", "CTYPE1", "CTYPE2", "TELESCOP", "INSTRUME", "SCAN_ID",
               "FRAMENUM", "FIELDID", "CCDID", "QID", "PSFFWHM", "BANDS", "SURVEY")


def header_subset(h) -> dict:
    out = {}
    for k in HEADER_KEYS:
        if k in h:
            v = h[k]
            out[k] = v if isinstance(v, (int, float, str, bool)) else str(v)
    return out


def group_visits(metas: list[ExposureMeta], gap_days: float = 1.5) -> list[list[ExposureMeta]]:
    """Consecutive exposures closer than ``gap_days`` form one visit."""
    ms = sorted(metas, key=lambda m: m.mjd)
    visits: list[list[ExposureMeta]] = []
    for m in ms:
        if visits and m.mjd - visits[-1][-1].mjd <= gap_days:
            visits[-1].append(m)
        else:
            visits.append([m])
    for i, v in enumerate(visits):
        for m in v:
            m.visit = i
    return visits


def pick_spread(items: list, k: int, key=lambda x: x) -> list:
    """``k`` items spread evenly over the sorted sequence, always keeping the
    first and the last (maximum baseline)."""
    items = sorted(items, key=key)
    if len(items) <= k:
        return items
    if k <= 1:
        return items[:1]
    idx = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)})
    return [items[i] for i in idx]


def parse_csv(text: str) -> list[dict]:
    import csv
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith(("\\", "|", "#"))]
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


class Adapter:
    """Interface every survey connector implements."""
    name = "BASE"
    obs_code = "500"
    pixscale = 1.0                 # arcsec / px of the common grid for this archive
    fwhm_arcsec = 2.0
    modes = ("inter", "intra")     # linking modes that make sense for this archive

    def __init__(self, http: SurveyHttp, **opts):
        self.http = http
        self.opts = opts

    def plan(self, ra: float, dec: float, size_arcsec: float) -> list[ExposureMeta]:   # pragma: no cover
        raise NotImplementedError

    def fetch(self, meta: ExposureMeta) -> Exposure:                                  # pragma: no cover
        raise NotImplementedError

    def in_footprint(self, ra: float, dec: float) -> bool:
        return True
