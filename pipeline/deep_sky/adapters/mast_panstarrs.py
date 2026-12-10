"""STScI MAST: Pan-STARRS1 3pi single-epoch "warp" images (g, r, i, z, y).

Listing  https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra=..&dec=..&filters=grizy&type=warp
Cutout   https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?red=<filename>&format=fits&x=ra&y=dec&wcs=1
             &size=<native px>&output_size=<px>      (wcs=1: x/y are RA/Dec, otherwise skycell pixels)
(The human-facing page https://ps1images.stsci.edu/cgi-bin/ps1cutouts is built on these two services.)

PS1 (Haleakala, MPC code F51) observed each field in 2009-2014, typically as 2-4 exposures ("quads")
in one filter within ~1 hour: ideal for same-night motion, and a 5-year baseline for proper motion.
Native 0.25"/px is resampled to ``pixscale`` by fitscut (``output_size``) to keep cutouts small.
Warps on the server are linear (fitscut returns flux); the zero point of a rebinned cutout is not
trustworthy, so magnitudes are calibrated per epoch against Gaia stars in vetting (flagged "approx").
"""
from __future__ import annotations

from .base import Adapter, Exposure, ExposureMeta, group_visits, header_subset, pick_spread, read_fits

PS1 = "https://ps1images.stsci.edu/cgi-bin"


class PanstarrsAdapter(Adapter):
    name = "PS1"
    obs_code = "F51"
    pixscale = 1.0
    fwhm_arcsec = 1.3
    native = 0.25
    modes = ("inter", "intra")

    def __init__(self, http, *, max_nights: int = 5, per_night: int = 2, quad_night: int = 4,
                 filters: str = "grizy", pixscale: float = 1.0, **opts):
        super().__init__(http, **opts)
        self.max_nights, self.per_night, self.quad_night, self.filters = max_nights, per_night, quad_night, filters
        self.pixscale = pixscale

    def in_footprint(self, ra, dec):
        return dec > -30.5

    def plan(self, ra: float, dec: float, size_arcsec: float) -> list[ExposureMeta]:
        url = f"{PS1}/ps1filenames.py?ra={ra:.6f}&dec={dec:.6f}&filters={self.filters}&type=warp"
        text = self.http.text(url, max_age=30 * 86400)
        lines = [ln.split() for ln in text.splitlines() if ln.strip()]
        if len(lines) < 2:
            return []
        hdr = lines[0]
        native_px = int(round(size_arcsec / self.native))
        out_px = int(round(size_arcsec / self.pixscale))
        metas = []
        for parts in lines[1:]:
            if len(parts) != len(hdr):
                continue
            r = dict(zip(hdr, parts))
            if r.get("badflag", "0") not in ("0", ""):
                continue
            metas.append(ExposureMeta(
                self.name, r["filter"], float(r["mjd"]),
                f"{PS1}/fitscut.cgi?red={r['filename']}&format=fits&x={ra:.6f}&y={dec:.6f}&wcs=1"
                f"&size={native_px}&output_size={out_px}",
                self.obs_code, extra={"filename": r["shortname"]}))
        if not metas:
            return []
        nights = group_visits(metas, gap_days=0.5)
        # the night with the most exposures in a single filter gives the best same-night tracklet
        def quad_score(n):
            by = {}
            for m in n:
                by[m.band] = by.get(m.band, 0) + 1
            return max(by.values())
        chosen = []
        quad = max(nights, key=quad_score)
        if quad_score(quad) >= 3:
            chosen.append(("quad", quad))
        rest = [n for n in nights if not chosen or n is not quad]
        for n in pick_spread(rest, max(1, self.max_nights - len(chosen)), key=lambda n: n[0].mjd):
            chosen.append(("epoch", n))
        out = []
        for kind, n in chosen:
            if kind == "quad":
                by = {}
                for m in n:
                    by.setdefault(m.band, []).append(m)
                best = max(by.values(), key=len)
                out += pick_spread(best, self.quad_night, key=lambda m: m.mjd)
            else:
                out += pick_spread(n, self.per_night, key=lambda m: m.mjd)
        return sorted(out, key=lambda m: m.mjd)

    def fetch(self, meta: ExposureMeta) -> Exposure:
        data, h, wcs = read_fits(self.http.get(meta.url, min_bytes=2880))
        # Compressed-asinh warps (older products) carry BSOFTEN/BOFFSET; fitscut normally linearises.
        if "BSOFTEN" in h and "BOFFSET" in h:
            import numpy as np
            a = 2.5 / np.log(10)
            data = (h["BOFFSET"] + h["BSOFTEN"] * 2 * np.sinh(data / a)).astype("float32")
        data[data == 0] = float("nan")              # unexposed parts of the skycell
        return Exposure(meta, data, wcs, header_subset(h), zp=None, saturate=None,
                        fwhm_arcsec=1.3, exptime=float(h.get("EXPTIME", 0)) or None)
