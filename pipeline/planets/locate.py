"""Which star dips? Subtracts the pictures taken during the dips from those just before and after. What is left sits on the star that dimmed.

The light-centre check in vet.py cannot see this when NASA used very few pixels for a star (TIC 154545006, 2026-12-28: one pixel, and the
dip belonged to a neighbour 14 arcseconds away). Needs the pixel file (up to about 50 MB), so it only runs on dips that would be kept.
"""
from __future__ import annotations

import io
import math
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import search as S
from . import tess

PIXEL = 21.0                 # arcseconds
MIN_OFF = 0.4                # pixels; smaller shifts can come from the uneven shape of TESS star images
BRIGHT = 7.0                 # brighter stars spill over many pixels and have no clean centre


def _erf(x):
    # Abramowitz and Stegun 7.1.26, good to 1.5e-7
    s, x = np.sign(x), np.abs(x)
    k = 1 / (1 + 0.3275911 * x)
    return s * (1 - (((((1.061405429 * k - 1.453152027) * k) + 1.421413741) * k - 0.284496736) * k + 0.254829592) * k * np.exp(-x * x))


def star_image(shape, c, r, sig):
    def side(n, x):
        u = np.arange(n)
        return 0.5 * (_erf((u + 0.5 - x) / sig / math.sqrt(2)) - _erf((u - 0.5 - x) / sig / math.sqrt(2)))
    return np.outer(side(shape[0], r), side(shape[1], c))


def fit(img, w, c0, r0, reach: float = 2.0):
    """Best place for one star-shaped spot plus a flat background, near (c0, r0). Returns column, row, brightness, misfit."""
    best = None
    step = 0.5
    c, r, sig = c0, r0, 0.7
    grid = [(c0 + i * 0.5, r0 + j * 0.5, s) for i in range(-4, 5) for j in range(-4, 5) for s in (0.6, 0.8)]
    while True:
        for a, b, s in grid:
            if abs(a - c0) > reach or abs(b - r0) > reach or not 0.45 <= s <= 1.1:
                continue
            p = star_image(img.shape, a, b, s)
            A = np.stack([(p * w).ravel(), w.ravel()], 1)
            q, *_ = np.linalg.lstsq(A, (img * w).ravel(), rcond=None)
            if q[0] <= 0:
                continue
            chi = float((((q[0] * p + q[1] - img) * w) ** 2).sum())
            if best is None or chi < best[3]:
                best = (a, b, float(q[0]), chi, s)
        if best is None:
            return None
        step /= 2
        if step < 0.02:
            return best[:4]
        c, r, sig = best[0], best[1], best[4]
        grid = [(c + i * step, r + j * step, sig + k * step / 4) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]


def dip_images(t, cube, period, t0, dur):
    """One picture of the missing light per dip, and the mean picture."""
    ph, ep = S.phase(t, period, t0), np.round((t - t0) / period).astype(int)
    need = 0.35 * dur / max(float(np.median(np.diff(t))), 1e-6)
    lost, mean = [], []
    for e in np.unique(ep):
        m = ep == e
        inside = m & (np.abs(ph) < 0.35 * dur)
        a, b = m & (ph > 0.75 * dur) & (ph < 1.8 * dur), m & (ph < -0.75 * dur) & (ph > -1.8 * dur)
        if min(inside.sum(), a.sum(), b.sum()) < need:
            continue
        side = (np.nanmean(cube[a], 0) + np.nanmean(cube[b], 0)) / 2          # both sides, so a steady drift cancels out
        lost.append(side - np.nanmean(cube[inside], 0))
        mean.append(side)
    return np.array(lost), (np.mean(mean, 0) if mean else None)


def offset(t, cube, period, t0, dur, col, row, tries: int = 40) -> dict | None:
    """How far the missing light is from the star at (col, row), in pixels, with its error. None if the pictures cannot tell."""
    lost, _ = dip_images(t, cube, period, t0, dur)
    if len(lost) < 3:
        return None
    r0, c0 = max(0, int(round(row)) - 3), max(0, int(round(col)) - 3)
    cut = lost[:, r0:int(round(row)) + 4, c0:int(round(col)) + 4]
    if cut.shape[1] < 5 or cut.shape[2] < 5 or not np.isfinite(cut).all():
        return None
    col, row = col - c0, row - r0
    err = cut.std(0, ddof=1) / math.sqrt(len(cut))
    w = 1 / np.maximum(err, np.median(err))
    best = fit(cut.mean(0), w, col, row)
    if best is None:
        return None
    flat = float((((cut.mean(0) - np.average(cut.mean(0), weights=w ** 2)) * w) ** 2).sum())
    if flat - best[3] < 36:                                  # the missing light itself must show at 6 sigma
        return None
    rng = np.random.default_rng(3)
    trial = [fit(cut[rng.integers(0, len(cut), len(cut))].mean(0), w, best[0], best[1], 1.0) for _ in range(tries)]
    trial = np.array([x[:2] for x in trial if x])
    if len(trial) < tries / 2:
        return None
    dc, dr = best[0] - col, best[1] - row
    d = math.hypot(dc, dr)
    e = max(0.03, float(np.sqrt((trial.std(0) ** 2).mean())))
    return {"px": round(d, 2), "err": round(e, 2), "arcsec": round(d * PIXEL), "dips": len(lost), "off": bool(d > MIN_OFF and d / e > 5)}


def check(http, name: str, star: dict, period: float, t0: float, dur: float) -> dict | None:
    """The whole check for one light curve file name. None: this star cannot be tested this way."""
    if (star.get("tmag") or 0) < BRIGHT:
        return None
    with fits.open(io.BytesIO(http.get(tess.url_of(name).replace("_lc.fits", "_tp.fits"), timeout=180)), memmap=False) as h, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d, w = h[1].data, WCS(h[2].header)
        t, q = np.asarray(d["TIME"], float), np.asarray(d["QUALITY"], np.int64)
        ok = np.isfinite(t) & (q & tess.BAD == 0)
        cube = np.asarray(d["FLUX"], float)[ok]
        col, row = w.all_world2pix(float(h[0].header["RA_OBJ"]), float(h[0].header["DEC_OBJ"]), 0)
    good = np.isfinite(cube).all((1, 2))
    return offset(t[ok][good], cube[good], period, t0, dur, float(col), float(row))
