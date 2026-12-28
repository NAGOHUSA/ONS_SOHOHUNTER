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


MIN_GAP_D = 10 / 1440          # a main-belt asteroid needs about this long to move half a star's width
MAX_LOSS = 1.0                 # mag: do not take an exposure this much shallower than the night's best for its timing


def spread_exposures(night: list[ExposureMeta], k: int) -> tuple[list[ExposureMeta], int]:
    """(up to ``k`` exposures of a night, how many of them are at separate times): the best ones at least MIN_GAP_D
    apart first, then the best of the rest. Two exposures a minute apart show the same place, not motion."""
    by_quality = sorted(night, key=lambda m: -m.quality)
    apart: list[ExposureMeta] = []
    for m in by_quality:
        if len(apart) < k and m.quality >= by_quality[0].quality - MAX_LOSS and all(abs(m.mjd - o.mjd) >= MIN_GAP_D for o in apart):
            apart.append(m)
    rest = [m for m in by_quality if not any(m is o for o in apart)]
    return apart + rest[: k - len(apart)], len(apart)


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

    def search(self, ra: float, dec: float, size_arcsec: float) -> list[ExposureMeta]:
        """Every usable exposure of this place."""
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
        return metas

    def plan(self, ra: float, dec: float, size_arcsec: float) -> list[ExposureMeta]:
        metas = self.search(ra, dec, size_arcsec)
        if not metas:
            return []
        nights = group_visits(metas, gap_days=0.5)
        # One night with >= 3 exposures (any filter) gives same-night motion. Prefer the one with most separate
        # times: a lead needs four detections at three places to be shown (confirm.py).
        rich = [n for n in nights if len(n) >= 3]
        chosen: list[list[ExposureMeta]] = []
        if rich:
            deep = self.per_night + 2

            def worth(n):
                picked, times = spread_exposures(n, deep)
                return times, len(picked), sum(m.quality for m in picked)
            chosen.append(max(rich, key=worth))
        rest = [n for n in nights if not chosen or n is not chosen[0]]
        chosen += pick_spread(rest, max(1, self.max_nights - len(chosen)), key=lambda n: n[0].mjd)
        quad = chosen[0] if rich else None
        out = []
        for n in chosen:                               # the same-night set first, so the cap never drops it
            best = spread_exposures(n, deep)[0] if n is quad else sorted(n, key=lambda m: -m.quality)[: self.per_night]
            out += sorted(best, key=lambda m: m.mjd)
        return sorted(out[: self.max_exposures], key=lambda m: m.mjd)

    def fetch(self, meta: ExposureMeta) -> Exposure:
        data, h, wcs = read_fits(self.http.get(meta.url, min_bytes=2880, timeout=120))
        sat = h.get("SATURATE")
        return Exposure(meta, data, wcs, header_subset(h), zp=float(h["MAGZP"]) if "MAGZP" in h else None,
                        saturate=float(sat) if sat else None,
                        fwhm_arcsec=float(h.get("SEEING", meta.extra.get("seeing", 2.0)) or 2.0),
                        exptime=float(h.get("EXPTIME", 30)))
