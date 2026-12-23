"""Static-source and proper-motion catalogues, all through the IRSA TAP service (one host, one rate limit).

* Gaia DR3 (``gaia_dr3_source``): optical positions at epoch J2016.0 with proper motions (mas/yr).
  Used for bright-star masks, photometric calibration of optical frames, known high-proper-motion
  stars and known variables.
* AllWISE (``allwise_p3as_psd``): W1/W2 Vega magnitudes, epoch ~J2010.5. Calibration of WISE frames and
  the infrared static-source list (catches sources too red or faint for Gaia).
* CatWISE2020 (``catwise_2020``): unWISE-based positions and proper motions (arcsec/yr) at MJD 57170
  (J2015.4). The reference list of known infrared movers (brown dwarfs, nearby stars).

Positions are propagated linearly to each frame epoch (``at_epoch``). Parallax is ignored (< 1" for
anything but the nearest few stars), so match radii include a 1" floor.
"""
from __future__ import annotations

import urllib.parse
from dataclasses import dataclass

import numpy as np

from .adapters.base import SurveyHttp, parse_csv

TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
MJD_J2016 = 57388.5
MJD_CATWISE = 57170.0
MJD_ALLWISE = 55400.0


@dataclass
class Catalog:
    name: str
    ra: np.ndarray
    dec: np.ndarray
    mag: dict                   # band -> array
    pmra: np.ndarray            # arcsec/yr, includes cos(dec); 0 where unknown
    pmdec: np.ndarray
    epoch_mjd: float
    ids: list

    def __len__(self):
        return len(self.ra)

    def at_epoch(self, mjd: float) -> tuple[np.ndarray, np.ndarray]:
        dt = (mjd - self.epoch_mjd) / 365.25
        dec = self.dec + self.pmdec * dt / 3600.0
        ra = self.ra + self.pmra * dt / 3600.0 / np.cos(np.radians(self.dec))
        return ra % 360.0, dec

    @staticmethod
    def empty(name: str) -> "Catalog":
        z = np.zeros(0)
        return Catalog(name, z, z, {}, z, z, MJD_J2016, [])


def _tap(http: SurveyHttp, adql: str) -> list[dict]:
    url = f"{TAP}?QUERY={urllib.parse.quote(adql)}&FORMAT=csv"
    return parse_csv(http.text(url, max_age=180 * 86400, timeout=180))


def _f(rows, key, default=np.nan):
    out = np.full(len(rows), default, dtype=float)
    for i, r in enumerate(rows):
        try:
            v = r.get(key, "")
            if v not in ("", None):
                out[i] = float(v)
        except ValueError:
            pass
    return out


def _cone(ra, dec, radius_deg):
    return f"CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{radius_deg:.5f}))=1"


def gaia(http: SurveyHttp, ra: float, dec: float, radius_deg: float, limit: int = 6000) -> Catalog:
    rows = _tap(http, f"SELECT TOP {limit} source_id,ra,dec,pmra,pmdec,phot_g_mean_mag,phot_variable_flag "
                      f"FROM gaia_dr3_source WHERE {_cone(ra, dec, radius_deg)} ORDER BY phot_g_mean_mag")
    pmra, pmdec = _f(rows, "pmra", 0.0) / 1000.0, _f(rows, "pmdec", 0.0) / 1000.0
    pmra[~np.isfinite(pmra)] = 0.0
    pmdec[~np.isfinite(pmdec)] = 0.0
    return Catalog("Gaia DR3", _f(rows, "ra"), _f(rows, "dec"), {"G": _f(rows, "phot_g_mean_mag")},
                   pmra, pmdec, MJD_J2016,
                   [f"Gaia DR3 {r.get('source_id')}" + (" (VARIABLE)" if r.get("phot_variable_flag") == "VARIABLE" else "")
                    for r in rows])


def ps1_stars(http: SurveyHttp, ra: float, dec: float, radius_arcsec: float, min_detections: int = 10) -> list[dict]:
    """Objects Pan-STARRS saw again and again at one spot, so they do not move. Reaches about two magnitudes
    fainter than Gaia and includes galaxies. Nothing south of -30 deg."""
    url = ("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv?"
           f"ra={ra:.6f}&dec={dec:.6f}&radius={radius_arcsec / 3600.0:.6f}&nDetections.gte={min_detections}"
           "&columns=[objID,raMean,decMean,nDetections,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,rMeanKronMag]")
    out = []
    body = http.text(url, max_age=180 * 86400, timeout=60, min_bytes=0, retries=2)       # empty = nothing there
    for r in parse_csv(body) if body.strip() else []:
        mags = [float(r[k]) for k in ("gMeanPSFMag", "rMeanPSFMag", "iMeanPSFMag", "rMeanKronMag") if r.get(k) and float(r[k]) > 0]
        if mags:
            s = float(sep_arcsec(float(r["raMean"]), float(r["decMean"]), ra, dec))
            out.append({"id": r["objID"], "mag": min(mags), "n": int(float(r["nDetections"])), "sep": s})
    return sorted(out, key=lambda o: o["sep"])


def allwise(http: SurveyHttp, ra: float, dec: float, radius_deg: float, limit: int = 6000) -> Catalog:
    rows = _tap(http, f"SELECT TOP {limit} designation,ra,dec,w1mpro,w2mpro FROM allwise_p3as_psd "
                      f"WHERE {_cone(ra, dec, radius_deg)} ORDER BY w1mpro")
    z = np.zeros(len(rows))
    return Catalog("AllWISE", _f(rows, "ra"), _f(rows, "dec"), {"W1": _f(rows, "w1mpro"), "W2": _f(rows, "w2mpro")},
                   z, z.copy(), MJD_ALLWISE, [f"AllWISE {r.get('designation')}" for r in rows])


def catwise(http: SurveyHttp, ra: float, dec: float, radius_deg: float, limit: int = 6000) -> Catalog:
    rows = _tap(http, f"SELECT TOP {limit} source_name,ra,dec,pmra,pmdec,w1mpro,w2mpro FROM catwise_2020 "
                      f"WHERE {_cone(ra, dec, radius_deg)} ORDER BY w2mpro")
    pmra, pmdec = _f(rows, "pmra", 0.0), _f(rows, "pmdec", 0.0)
    pmra[~np.isfinite(pmra)] = 0.0
    pmdec[~np.isfinite(pmdec)] = 0.0
    return Catalog("CatWISE2020", _f(rows, "ra"), _f(rows, "dec"), {"W1": _f(rows, "w1mpro"), "W2": _f(rows, "w2mpro")},
                   pmra, pmdec, MJD_CATWISE, [f"CatWISE {r.get('source_name')}" for r in rows])


def sep_arcsec(ra1, dec1, ra2, dec2):
    """Great-circle separation (haversine), arcsec. Broadcasts."""
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    a = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))) * 3600.0
