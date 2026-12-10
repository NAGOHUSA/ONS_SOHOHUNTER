"""NASA/IPAC IRSA Image Server (IBE): WISE / NEOWISE single exposures, W1 (3.4 um) and W2 (4.6 um).

Search   https://irsa.ipac.caltech.edu/ibe/search/wise/neowiser/p1bm_frm?POS=ra,dec&ct=csv
         https://irsa.ipac.caltech.edu/ibe/search/wise/allsky/4band_p1bm_frm?POS=ra,dec&ct=csv   (2010 cryogenic)
Cutout   https://irsa.ipac.caltech.edu/ibe/data/wise/<dataset>/<scangrp>/<scan_id>/<frame:03d>/
             <scan_id><frame:03d>-w<band>-int-1b.fits?center=ra,dec&size=<N>arcsec&gzip=false

WISE scans each sky position for ~1-2 days every ~6 months (NEOWISE 2013-12 -> 2024-08), plus the
2010 cryogenic mission: a 14-year baseline for proper motion, and 10-30 exposures per visit spread
over ~1 day for intra-visit motion of distant solar-system bodies (parallax ~ 0.1-5 "/h).
Pixel scale 2.75"; PSF FWHM 6.1" (W1), 6.4" (W2). Magnitudes are Vega (MAGZP per frame).
"""
from __future__ import annotations

from .base import Adapter, Exposure, ExposureMeta, group_visits, header_subset, parse_csv, pick_spread, read_fits

IBE = "https://irsa.ipac.caltech.edu/ibe"
DATASETS = {
    "neowiser": "wise/neowiser/p1bm_frm",
    "allsky": "wise/allsky/4band_p1bm_frm",
}


class NeowiseAdapter(Adapter):
    name = "NEOWISE"
    obs_code = "C51"
    pixscale = 2.75
    fwhm_arcsec = 6.3
    modes = ("inter", "intra")

    def __init__(self, http, *, max_visits: int = 6, per_visit: int = 8, bands=("W1", "W2"),
                 include_2010: bool = True, **opts):
        super().__init__(http, **opts)
        self.max_visits, self.per_visit, self.bands, self.include_2010 = max_visits, per_visit, bands, include_2010

    def _search(self, ds: str, ra: float, dec: float) -> list[dict]:
        url = f"{IBE}/search/{DATASETS[ds]}?POS={ra:.6f},{dec:.6f}&ct=csv"
        rows = parse_csv(self.http.text(url, max_age=30 * 86400))
        for r in rows:
            r["_ds"] = ds
        return rows

    def plan(self, ra: float, dec: float, size_arcsec: float) -> list[ExposureMeta]:
        rows = self._search("neowiser", ra, dec)
        if self.include_2010:
            try:
                rows += self._search("allsky", ra, dec)
            except Exception:                     # the 2010 epoch is a bonus, never a blocker
                pass
        frames: dict[tuple, dict] = {}
        for r in rows:
            try:
                qf = int(r.get("qual_frame") or 0)
                moon = float(r.get("moon_sep") or 180)
                saa = float(r.get("saa_sep") or 180)
            except ValueError:
                continue
            if qf < 5 or moon < 12 or saa < 5:
                continue
            k = (r["_ds"], r["scan_id"], int(r["frame_num"]))
            f = frames.setdefault(k, {"mjd": float(r["mjd_obs"]), "q": qf, "bands": {}, "row": r})
            f["bands"][f"W{r['band']}"] = r
        # a frame is useful only if it has every requested band (colour) at the same instant
        usable = [dict(key=k, **v) for k, v in frames.items() if all(b in v["bands"] for b in self.bands)]
        metas_by_frame = []
        for f in usable:
            ds, scan, fn = f["key"]
            grp = f["row"]["scangrp"]
            group = []
            for b in self.bands:
                r = f["bands"][b]
                path = f"{IBE}/data/{DATASETS[ds]}/{grp}/{scan}/{fn:03d}/{scan}{fn:03d}-w{b[1]}-int-1b.fits"
                url = f"{path}?center={ra:.6f},{dec:.6f}&size={int(size_arcsec)}arcsec&gzip=false"
                group.append(ExposureMeta(self.name, b, f["mjd"], url, self.obs_code, quality=f["q"],
                                          zp=float(r["magzp"]) if r.get("magzp") else None,
                                          extra={"scan_id": scan, "frame": fn, "dataset": ds}))
            metas_by_frame.append(group)
        if not metas_by_frame:
            return []
        firsts = [g[0] for g in metas_by_frame]
        visits = group_visits(firsts, gap_days=3.0)
        chosen_visits = pick_spread(visits, self.max_visits, key=lambda v: v[0].mjd)
        keep = set()
        for v in chosen_visits:
            best = sorted(v, key=lambda m: -m.quality)[: max(self.per_visit * 2, self.per_visit)]
            for m in pick_spread(best, self.per_visit, key=lambda m: m.mjd):
                keep.add(id(m))
        out = []
        for g in metas_by_frame:
            if id(g[0]) in keep:
                for m in g:
                    m.visit = g[0].visit
                out.extend(g)
        return sorted(out, key=lambda m: (m.mjd, m.band))

    def fetch(self, meta: ExposureMeta) -> Exposure:
        data, h, wcs = read_fits(self.http.get(meta.url, min_bytes=2880))
        return Exposure(meta, data, wcs, header_subset(h), zp=float(h.get("MAGZP", meta.zp or 0)) or meta.zp,
                        saturate=None, fwhm_arcsec=6.1 if meta.band == "W1" else 6.4,
                        exptime=float(h.get("EXPTIME", 7.7)))
