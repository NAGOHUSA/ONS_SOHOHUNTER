"""NASA TESS light curve files: which stars were watched, where a file lives, what is in it."""
from __future__ import annotations

import io
import re

import numpy as np
from astropy.io import fits

S3 = "https://stpubdata.s3.amazonaws.com/"
SCRIPTS = "https://archive.stsci.edu/missions/tess/download_scripts/sector/"
NAME = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits")
BAD = 0b0101_0010_1011_1111      # attitude, safe mode, coarse point, Earth point, argabrightening, desaturation, manual, impulsive, scattered light
DESAT = 32


def sectors(http) -> list[int]:
    page = http.get_text(SCRIPTS, max_age=6 * 3600)
    return sorted({int(x) for x in re.findall(r"tesscurl_sector_(\d{1,3})_lc\.sh", page)})


def sector_files(http, sector: int) -> list[str]:
    txt = http.get_text(f"{SCRIPTS}tesscurl_sector_{sector}_lc.sh", max_age=30 * 86400, timeout=90)
    return sorted({m.group(0) for m in NAME.finditer(txt)}, key=lambda n: NAME.match(n).group(2))


def tic_of(name: str) -> int:
    return int(NAME.match(name).group(2))


def sector_of(name: str) -> int:
    return int(NAME.match(name).group(1))


def url_of(name: str) -> str:
    s, t = NAME.match(name).groups()
    return f"{S3}tess/public/tid/s{s}/{t[:4]}/{t[4:8]}/{t[8:12]}/{t[12:]}/{name}"


def find_in_sector(http, tic: int, sector: int) -> str | None:
    """Name of this star's file in another sector, or None."""
    t = f"{tic:016d}"
    pre = f"tess/public/tid/s{sector:04d}/{t[:4]}/{t[4:8]}/{t[8:12]}/{t[12:]}/"
    m = NAME.search(http.get_text(f"{S3}?list-type=2&prefix={pre}&max-keys=20", max_age=0))
    return m.group(0) if m else None


def read(blob: bytes) -> dict:
    """Two-minute light curve, flagged points removed, flux relative to the star's own median."""
    with fits.open(io.BytesIO(blob), memmap=False) as h:
        d, h0, h1 = h[1].data, h[0].header, h[1].header
        q = np.asarray(d["QUALITY"], np.int64)
        t = np.asarray(d["TIME"], float)
        col = lambda c: np.asarray(d[c], float)
        ok = np.isfinite(t) & (q & BAD == 0) & np.isfinite(col("PDCSAP_FLUX"))
        dumps = t[np.isfinite(t) & (q & DESAT > 0)]
        out = {"t": t[ok], "f": col("PDCSAP_FLUX")[ok], "sap": col("SAP_FLUX")[ok],
               "x": (col("MOM_CENTR1") - col("POS_CORR1"))[ok], "y": (col("MOM_CENTR2") - col("POS_CORR2"))[ok]}
        num = lambda v: float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None
        out["star"] = {"tic": int(h0["TICID"]), "ra": num(h0.get("RA_OBJ")), "dec": num(h0.get("DEC_OBJ")), "tmag": num(h0.get("TESSMAG")),
                       "teff": num(h0.get("TEFF")), "logg": num(h0.get("LOGG")), "rad": num(h0.get("RADIUS")),
                       "crowd": num(h1.get("CROWDSAP"))}
    out["sector"] = int(h0["SECTOR"])
    out["camccd"] = f"{h0.get('CAMERA')}-{h0.get('CCD')}"
    # one time per dump
    out["dumps"] = dumps[np.r_[True, np.diff(dumps) > 0.1]] if len(dumps) else dumps
    for k in ("f", "sap"):
        out[k] = out[k] / np.nanmedian(out[k]) if len(out[k]) else out[k]
    return out
