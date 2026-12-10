"""NOIRLab / LBNL Legacy Surveys viewer cutouts (DECaLS / MzLS / BASS, and unWISE coadds).

FITS   https://www.legacysurvey.org/viewer/fits-cutout?ra=..&dec=..&layer=<layer>&pixscale=<"/px>&size=<px>&bands=grz
JPEG   https://www.legacysurvey.org/viewer/jpeg-cutout?ra=..&dec=..&layer=<layer>&pixscale=..&size=..

These are deep multi-year *coadds*, not single epochs, so this adapter does not feed the blink. It
supplies the static reference for every other archive: a deep image on the same grid, from which
stationary stars and galaxies (including ones too faint for Gaia) are masked, and a JPEG context
thumbnail for the workbench. Layers: ``ls-dr10`` (south, Dec < +32 mostly) with ``ls-dr9`` as the
northern fallback for optical grids; ``unwise-neo7`` (W1/W2) for the WISE grid. Size is capped at 3000 px.
"""
from __future__ import annotations

import numpy as np

from .base import Adapter, ExposureMeta, SurveyError, read_fits

VIEWER = "https://www.legacysurvey.org/viewer"


class LegacyAdapter(Adapter):
    name = "LEGACY"
    obs_code = ""
    modes = ()

    def reference(self, ra: float, dec: float, size_arcsec: float, pixscale: float, kind: str = "optical"):
        """Deep static image on a TAN grid centred on (ra, dec). Returns (image, wcs, layer) or None."""
        n = int(min(3000, round(size_arcsec / pixscale)))
        layers = ["unwise-neo7"] if kind == "wise" else ["ls-dr10", "ls-dr9"]
        bands = "12" if kind == "wise" else "grz"
        for layer in layers:
            url = (f"{VIEWER}/fits-cutout?ra={ra:.6f}&dec={dec:.6f}&layer={layer}"
                   f"&pixscale={pixscale:.4f}&size={n}&bands={bands}")
            try:
                data, h, wcs = read_fits(self.http.get(url, min_bytes=2880))
            except SurveyError:
                continue
            img = np.nansum(data, axis=0) if data.ndim == 3 else data
            if np.isfinite(img).sum() == 0 or np.nanstd(img) == 0:
                continue                                     # outside this layer's footprint
            return img.astype(np.float32), wcs, layer
        return None

    def jpeg_url(self, ra: float, dec: float, size_arcsec: float, pixscale: float = 1.0, kind: str = "optical") -> str:
        n = int(min(512, round(size_arcsec / pixscale)))
        layer = "unwise-neo7" if kind == "wise" else "ls-dr10"
        return f"{VIEWER}/jpeg-cutout?ra={ra:.6f}&dec={dec:.6f}&layer={layer}&pixscale={pixscale:.3f}&size={n}"

    def plan(self, ra, dec, size_arcsec) -> list[ExposureMeta]:
        return []
