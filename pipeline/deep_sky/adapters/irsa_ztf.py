"""NASA/IPAC IRSA Image Server (IBE): Zwicky Transient Facility public science images (zg, zr, zi).

Search   https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?POS=ra,dec&ct=csv&COLUMNS=...
Cutout   https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/<yyyy>/<mmdd>/<fracday>/
             ztf_<filefracday>_<field:06d>_<filter>_c<ccd:02d>_<imgtype>_q<qid>_sciimg.fits
             ?center=ra,dec&size=<N>arcsec&gzip=false

ZTF (Palomar 48-inch, MPC code I41) revisits the northern sky every 2-3 nights since 2018, usually
twice a night per filter ~30-60 min apart: days-to-years baselines and same-night pairs/triplets for
fast movers. 1.01"/px, seeing ~2". Cutouts are slow to generate (~5-10 s each), so the number per tile
is kept small and fetched in parallel. MAGZP is the AB zero point for the image counts.
"""
from __future__ import annotations

from .base import Adapter, Exposure, ExposureMeta, group_visits, header_subset, parse_csv, pick_spread, read_fits

IBE = "https://irsa.ipac.caltech.edu/ibe"
COLS = "field,ccdid,qid,filtercode,filefracday,imgtypecode,obsjd,maglimit,seeing,infobits"


class ZtfAdapter(Adapter):
    name = "ZTF"
    obs_code = "I41"
    pixscale = 1.0
    fwhm_arcsec = 2.0
    modes = ("inter", "intra")

    def __init__(self, http, *, max_nights: int = 5, per_night: int = 3, max_exposures: int = 12,
                 filters=("zg", "zr", "zi"), max_seeing: float = 3.2, **opts):
        super().__init__(http, **opts)
        self.max_nights, self.per_night, self.max_exposures = max_nights, per_night, max_exposures
        self.filters, self.max_seeing = filters, max_seeing

    def in_footprint(self, ra, dec):
        return dec > -31.0

    def plan(self, ra: float, dec: float, size_arcsec: float) -> list[ExposureMeta]:
        url = f"{IBE}/search/ztf/products/sci?POS={ra:.6f},{dec:.6f}&ct=csv&COLUMNS={COLS}"
        rows = parse_csv(self.http.text(url, max_age=7 * 86400))
        metas = []
        for r in rows:
            try:
                if int(r["infobits"] or 0) != 0 or r["filtercode"] not in self.filters:
                    continue
                seeing = float(r["seeing"] or 9)
                if seeing > self.max_seeing:
                    continue
                ffd = r["filefracday"]
                path = (f"{IBE}/data/ztf/products/sci/{ffd[:4]}/{ffd[4:8]}/{ffd[8:]}/"
                        f"ztf_{ffd}_{int(r['field']):06d}_{r['filtercode']}_c{int(r['ccdid']):02d}_"
                        f"{r['imgtypecode']}_q{r['qid']}_sciimg.fits")
                metas.append(ExposureMeta(
                    self.name, r["filtercode"], float(r["obsjd"]) - 2400000.5,
                    f"{path}?center={ra:.6f},{dec:.6f}&size={int(size_arcsec)}arcsec&gzip=false",
                    self.obs_code, quality=float(r["maglimit"] or 0) - 0.5 * seeing,
                    extra={"field": int(r["field"]), "ccd": int(r["ccdid"]), "qid": int(r["qid"]), "seeing": seeing}))
            except (KeyError, ValueError):
                continue
        if not metas:
            return []
        nights = group_visits(metas, gap_days=0.5)
        # one night with >= 3 exposures (any filter) gives same-night motion; prefer the deepest one
        rich = [n for n in nights if len(n) >= 3]
        chosen: list[list[ExposureMeta]] = []
        if rich:
            chosen.append(max(rich, key=lambda n: (min(len(n), 5), sum(m.quality for m in n))))
        rest = [n for n in nights if not chosen or n is not chosen[0]]
        chosen += pick_spread(rest, max(1, self.max_nights - len(chosen)), key=lambda n: n[0].mjd)
        quad = chosen[0] if rich else None
        out = []
        for n in chosen:                               # the same-night set first, so the cap never drops it
            k = self.per_night + 2 if n is quad else self.per_night
            best = sorted(n, key=lambda m: -m.quality)[:k]
            out += sorted(best, key=lambda m: m.mjd)
        return sorted(out[: self.max_exposures], key=lambda m: m.mjd)

    def fetch(self, meta: ExposureMeta) -> Exposure:
        data, h, wcs = read_fits(self.http.get(meta.url, min_bytes=2880, timeout=120))
        sat = h.get("SATURATE")
        return Exposure(meta, data, wcs, header_subset(h), zp=float(h["MAGZP"]) if "MAGZP" in h else None,
                        saturate=float(sat) if sat else None,
                        fwhm_arcsec=float(h.get("SEEING", meta.extra.get("seeing", 2.0)) or 2.0),
                        exptime=float(h.get("EXPTIME", 30)))
