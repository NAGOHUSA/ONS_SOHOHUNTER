"""Draw the blink pictures of a held lead again from the exposures it was found in.

Until 2026-12-28 the pictures of held leads were deleted. Scanning the tile again does not bring them back: it may pick
other nights and so find other spots. But the record says which exposures each cell came from (their time), so the same
ones are fetched again and drawn with the same cut-out. The record itself is not changed. ZTF only: every such lead is ZTF.
Unlike the scan, the brightness scale comes from the image headers and the sharpness of the nights is not matched.
"""
from __future__ import annotations

import json
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import ndimage

from .adapters import SurveyHttp
from .adapters.irsa_ztf import ZtfAdapter
from .store import paint
from .vetting import ZP0, Grid, combine, reproject, robust_stats


def lost(data: Path) -> list[dict]:
    """Held leads whose picture file is missing, best score first."""
    try:
        held = json.loads((data / "held.json").read_text())["held"]
    except (OSError, ValueError, KeyError):
        return []
    return sorted((c for c in held if c.get("strip") and c["archive"] == "ZTF" and not (data / c["strip"]["file"]).exists()), key=lambda c: -c["score"])


def exposures_of(cell: dict, metas: list, single: bool) -> list:
    """The exposures behind one cell. A cell of several shows their mean time, which tells which ones they were."""
    near = sorted((m for m in metas if abs(m.mjd - cell["mjd"]) < (1e-4 if single else 0.5)), key=lambda m: -m.quality)
    if single:
        return sorted(near, key=lambda m: abs(m.mjd - cell["mjd"]))[:1]
    for n in range(1, 6):
        fit = [s for s in combinations(near[:16], n) if abs(sum(m.mjd for m in s) / n - cell["mjd"]) < 2e-6]
        if fit:
            return list(max(fit, key=lambda s: sum(m.quality for m in s)))
    return []


def draw(c: dict, http: SurveyHttp) -> bytes:
    s, g = c["strip"], c["strip"]["grid"]
    grid = Grid(g["ra0"], g["dec0"], g["pixscale"], g["n"])
    x0, y0, size = s["crop"]
    ra, dec = grid.to_world(x0 + size / 2, y0 + size / 2)
    ad = ZtfAdapter(http)
    metas = ad.search(float(np.ravel(ra)[0]), float(np.ravel(dec)[0]), size * g["pixscale"] + 90)
    sets = [exposures_of(cell, metas, c["kind"] == "intra") for cell in s["cells"]]
    gone = [cell["iso"] for cell, e in zip(s["cells"], sets) if not e]
    if gone:
        raise LookupError(f"exposures not found for {', '.join(gone)}")
    with ThreadPoolExecutor(6) as pool:
        exps = dict(zip([m.url for e in sets for m in e], pool.map(ad.fetch, [m for e in sets for m in e])))

    def crop(m):
        e = exps[m.url]
        img = reproject(e, grid)[0]
        ok = np.isfinite(img)                              # light smoothing, so faint spots stand out from the grain
        img = np.where(ok, ndimage.gaussian_filter(np.where(ok, img, 0), 1.0) / np.maximum(ndimage.gaussian_filter(ok.astype(np.float32), 1.0), 1e-3), np.nan)
        img = (img - robust_stats(img)[0]) * 10 ** (-0.4 * ((e.zp or ZP0) - ZP0))
        out = np.full((size, size), np.nan, np.float32)
        a, b, r, t = max(0, x0), max(0, y0), min(grid.n, x0 + size), min(grid.n, y0 + size)
        out[b - y0:t - y0, a - x0:r - x0] = img[b:t, a:r]
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        imgs = [combine([crop(m) for m in e]) if len(e) > 1 else crop(e[0]) for e in sets]
        diffs = []
        for i, img in enumerate(imgs):
            rest = [o for j, o in enumerate(imgs) if j != i]
            same = [o for j, o in enumerate(imgs) if j != i and s["cells"][j]["band"] == s["cells"][i]["band"]]
            diffs.append(img - np.nanmedian(np.stack(same if len(same) >= 2 else rest), axis=0))
    if np.mean([np.isfinite(i).mean() for i in imgs]) < 0.5 or not all(math.isfinite(np.nanmax(i)) for i in imgs):
        raise LookupError("the archive returned empty pictures")
    return paint(imgs, diffs, s["scale"])
