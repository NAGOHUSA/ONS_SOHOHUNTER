"""Alignment, differencing, tracklet linking and known-object vetting for one sky tile and one archive.

Pipeline for an archive's exposures on a tile (see docs/DEEP_SKY_PIPELINE.md for the maths):

1. ``Grid``: a TAN (gnomonic) projection centred on the tile, at the archive's pixel scale. Every
   cutout is resampled onto it through its own full WCS (SIP / TPV distortions included), so a given
   (RA, Dec) is the same pixel in every epoch.
2. Photometric normalisation: background (sigma-clipped median) removed, then each frame scaled to a
   common zero point ZP0 = 25 using catalogue stars (AllWISE for W1/W2, Gaia G for optical), falling
   back to the header zero point corrected for the pixel-area change.
3. Frames taken at the same instant in several bands (WISE W1+W2) are summed for detection and kept
   apart for photometry (colour).
4. Masks: missing coverage and edges, saturated cores and bleed columns (built in each input frame's
   own pixel axes, then resampled), bright-star halos and diffraction spikes from the catalogues.
5. Two searches:
   * inter-visit: per-visit coadds (median, or the minimum of two), leave-one-out median template,
     detections in each difference, linear linking with rates in arcsec/yr (proper motion);
   * intra-visit: single frames of one visit minus a template built from the other visits, linking
     with rates in arcsec/h (solar-system motion).
   Plus stationary transients: a source present in one visit's coadd (and in most of that visit's
   frames) and absent from the template.
6. Vetting: PSF-width and flux consistency, catalogue matches (Gaia DR3 / CatWISE2020 proper motions,
   Gaia/AllWISE static sources), JPL SB-Ident cone search at the observation time and observatory,
   planet positions (astropy, refined with JPL Horizons), SBDB enrichment. Score 0-100.
"""
from __future__ import annotations

import math
import urllib.parse
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .adapters.base import Exposure, SurveyError, SurveyHttp
from .catalogs import Catalog, sep_arcsec

ZP0 = 25.0
MJD0 = datetime(1858, 11, 17, tzinfo=timezone.utc)


def mjd_to_iso(mjd: float) -> str:
    return (MJD0 + timedelta(days=float(mjd))).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ---------------------------------------------------------------------------- grid
@dataclass
class Grid:
    ra0: float
    dec0: float
    pixscale: float            # arcsec / px
    n: int

    def __post_init__(self):
        from astropy.wcs import WCS
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [self.ra0, self.dec0]
        w.wcs.crpix = [(self.n + 1) / 2.0, (self.n + 1) / 2.0]
        s = self.pixscale / 3600.0
        w.wcs.cd = [[-s, 0.0], [0.0, s]]          # east left, north up
        self.wcs = w
        self._world = None

    @property
    def world(self):
        if self._world is None:
            yy, xx = np.mgrid[0:self.n, 0:self.n]
            ra, dec = self.wcs.wcs_pix2world(xx.ravel(), yy.ravel(), 0)
            self._world = (ra, dec)
        return self._world

    def to_pix(self, ra, dec):
        x, y = self.wcs.wcs_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 0)
        return x, y

    def to_world(self, x, y):
        ra, dec = self.wcs.wcs_pix2world(np.atleast_1d(x), np.atleast_1d(y), 0)
        return ra % 360.0, dec

    def describe(self) -> dict:
        return {"ra0": self.ra0, "dec0": self.dec0, "pixscale": self.pixscale, "n": self.n,
                "projection": "TAN", "cd": "[-s,0;0,s] (north up, east left)"}


def input_pixscale(wcs) -> float:
    from astropy.wcs.utils import proj_plane_pixel_scales
    return float(np.mean(proj_plane_pixel_scales(wcs.celestial)) * 3600.0)


def reproject(exp: Exposure, grid: Grid, order: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Resample onto ``grid`` (bilinear). Returns (image, input-pixel coordinates (x, y) per grid pixel)."""
    ra, dec = grid.world
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, y = exp.wcs.all_world2pix(ra, dec, 0, quiet=True)
    x = x.reshape(grid.n, grid.n)
    y = y.reshape(grid.n, grid.n)
    d = exp.data
    good = np.isfinite(d)
    filled = np.where(good, d, 0.0).astype(np.float32)
    out = ndimage.map_coordinates(filled, [y, x], order=order, mode="constant", cval=np.nan, prefilter=False)
    cover = ndimage.map_coordinates(good.astype(np.float32), [y, x], order=1, mode="constant", cval=0.0)
    out[cover < 0.999] = np.nan
    return out.astype(np.float32), np.stack([x, y])


def saturation_mask(exp: Exposure, coords: np.ndarray, fwhm_px_in: float) -> np.ndarray:
    """Saturated cores dilated by ~3 FWHM, plus bleed trails along the *input* detector columns,
    resampled to the grid (nearest)."""
    d = exp.data
    if exp.saturate:
        sat = np.isfinite(d) & (d >= 0.8 * exp.saturate)
    else:
        finite = d[np.isfinite(d)]
        if finite.size < 100:
            return np.zeros(coords.shape[1:], bool)
        hi = np.percentile(finite, 99.99)
        # a flat-topped plateau at the very top of the histogram = saturation in products without a keyword
        sat = np.isfinite(d) & (d >= 0.98 * hi) & (hi > 50 * np.nanmedian(np.abs(finite - np.median(finite))) + np.median(finite))
    if not sat.any():
        return np.zeros(coords.shape[1:], bool)
    r = max(2, int(round(3 * fwhm_px_in)))
    core = ndimage.binary_dilation(sat, structure=np.ones((2 * r + 1, 2 * r + 1), bool))
    bleed = ndimage.binary_dilation(sat, structure=np.ones((2 * 12 * r + 1, max(3, r // 2 * 2 + 1)), bool))
    m = core | bleed
    xi = np.clip(np.round(coords[0]).astype(int), 0, d.shape[1] - 1)
    yi = np.clip(np.round(coords[1]).astype(int), 0, d.shape[0] - 1)
    return m[yi, xi]


def robust_stats(a: np.ndarray) -> tuple[float, float]:
    v = a[np.isfinite(a)]
    if v.size < 50:
        return 0.0, float("nan")
    med = np.median(v)
    for _ in range(3):
        mad = 1.4826 * np.median(np.abs(v - med))
        if mad <= 0:
            break
        v = v[np.abs(v - med) < 3 * mad]
        med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    return float(med), float(mad)


def aperture_flux(img: np.ndarray, x: np.ndarray, y: np.ndarray, r: float) -> np.ndarray:
    """Sum inside radius r (background already removed). NaN if any pixel is missing."""
    out = np.full(len(x), np.nan)
    ri = int(math.ceil(r)) + 1
    yy, xx = np.mgrid[-ri:ri + 1, -ri:ri + 1]
    for i, (cx, cy) in enumerate(zip(x, y)):
        ix, iy = int(round(cx)), int(round(cy))
        if ix - ri < 0 or iy - ri < 0 or ix + ri >= img.shape[1] or iy + ri >= img.shape[0]:
            continue
        cut = img[iy - ri:iy + ri + 1, ix - ri:ix + ri + 1]
        w = ((xx - (cx - ix)) ** 2 + (yy - (cy - iy)) ** 2) <= r * r
        vals = cut[w]
        if np.isfinite(vals).all():
            out[i] = vals.sum()
    return out


# ---------------------------------------------------------------------------- frames
@dataclass
class Frame:
    mjd: float
    visit: int
    bands: dict                 # band -> normalised image (ZP0 units, background 0)
    det: np.ndarray             # detection image (sum of bands)
    sigma: float                # robust noise of det
    mask: np.ndarray            # True = do not use
    fwhm_px: float
    headers: dict               # band -> header subset
    zp_source: dict             # band -> "catalog:Gaia G (n=..)" | "header" | "none"
    obs_code: str
    archive: str
    raw: np.ndarray | None = None       # detection image before PSF matching (sharp; for cosmic-ray tests)
    raw_fwhm: float | None = None       # its own FWHM, px
    exposures: list = field(default_factory=list)   # the untouched input exposures


def calibrate(img: np.ndarray, grid: Grid, cat: Catalog | None, mag_key: str | None, mjd: float,
              fwhm_px: float, mag_range: tuple[float, float]) -> tuple[float | None, int]:
    """Zero point of ``img`` from catalogue stars: median(m_cat + 2.5 log10 f_aper)."""
    if cat is None or not len(cat) or mag_key not in cat.mag:
        return None, 0
    m = cat.mag[mag_key]
    sel = np.isfinite(m) & (m > mag_range[0]) & (m < mag_range[1])
    if sel.sum() < 5:
        return None, int(sel.sum())
    ra, dec = cat.at_epoch(mjd)
    x, y = grid.to_pix(ra[sel], dec[sel])
    f = aperture_flux(img, x, y, 1.5 * fwhm_px)
    ok = np.isfinite(f) & (f > 0)
    if ok.sum() < 5:
        return None, int(ok.sum())
    zps = m[sel][ok] + 2.5 * np.log10(f[ok])
    med = np.median(zps)
    zps = zps[np.abs(zps - med) < 0.5]
    return (float(np.median(zps)) if zps.size >= 4 else None), int(zps.size)


def build_frames(exposures: list[Exposure], grid: Grid, cats: dict, cfg: dict) -> tuple[list[Frame], dict]:
    """Resample, normalise and mask every exposure; group simultaneous bands into frames."""
    log = {"exposures": len(exposures), "dropped": [], "zp": []}
    wise = exposures and exposures[0].meta.archive == "NEOWISE"
    groups: dict[tuple, list] = {}
    for e in exposures:
        groups.setdefault((round(e.meta.mjd, 4), e.meta.visit), []).append(e)
    frames = []
    for (mjd, visit), exps in sorted(groups.items()):
        bands, headers, zsrc = {}, {}, {}
        mask = np.zeros((grid.n, grid.n), bool)
        fwhm_px = max(e.fwhm_arcsec for e in exps) / grid.pixscale
        for e in exps:
            img, coords = reproject(e, grid)
            if np.isfinite(img).mean() < 0.5:
                log["dropped"].append(f"{e.meta.band} {mjd_to_iso(e.meta.mjd)}: <50% coverage")
                continue
            bkg, sig = robust_stats(img)
            if not np.isfinite(sig) or sig <= 0:
                log["dropped"].append(f"{e.meta.band} {mjd_to_iso(e.meta.mjd)}: flat image")
                continue
            img = img - bkg
            scale_in = input_pixscale(e.wcs)
            mask |= saturation_mask(e, coords, e.fwhm_arcsec / scale_in)
            if wise:
                cat, key, rng = cats.get("allwise"), e.meta.band, (8.5, 14.5)
            else:
                cat, key, rng = cats.get("gaia"), "G", (14.0, 19.0)
            zp, nstar = calibrate(img, grid, cat, key, e.meta.mjd, e.fwhm_arcsec / grid.pixscale, rng)
            if zp is not None:
                zsrc[e.meta.band] = f"catalog {cat.name} {key} (n={nstar})"
            elif e.zp:
                zp = e.zp + 2.5 * math.log10((grid.pixscale / scale_in) ** 2)
                zsrc[e.meta.band] = "header"
            else:
                zp = ZP0
                zsrc[e.meta.band] = "none (relative only)"
            log["zp"].append(round(zp, 3))
            bands[e.meta.band] = (img * 10 ** (-0.4 * (zp - ZP0))).astype(np.float32)
            headers[e.meta.band] = e.header
        if not bands:
            continue
        det = np.sum([b for b in bands.values()], axis=0)
        mask |= ~np.isfinite(det)
        _, sig = robust_stats(det)
        frames.append(Frame(float(np.mean([e.meta.mjd for e in exps])), visit, bands, det, sig, mask, fwhm_px,
                            headers, zsrc, exps[0].meta.obs_code, exps[0].meta.archive, exposures=exps))
    log["frames"] = len(frames)
    return frames, log


def star_mask(grid: Grid, cats: dict, mjd: float, fwhm_px: float, archive: str) -> np.ndarray:
    """Halos and diffraction spikes of bright catalogue stars."""
    m = np.zeros((grid.n, grid.n), bool)
    yy, xx = np.mgrid[0:grid.n, 0:grid.n]
    srcs = []
    if archive == "NEOWISE":
        c = cats.get("allwise")
        if c is not None and len(c):
            w1 = c.mag["W1"]
            sel = np.isfinite(w1) & (w1 < 9.5)
            ra, dec = c.at_epoch(mjd)
            for r_, d_, mag in zip(ra[sel], dec[sel], w1[sel]):
                srcs.append((r_, d_, min(150.0, 25.0 * 10 ** (-0.2 * (mag - 9.5))), False))
    else:
        c = cats.get("gaia")
        if c is not None and len(c):
            g = c.mag["G"]
            sel = np.isfinite(g) & (g < 14.0)
            ra, dec = c.at_epoch(mjd)
            for r_, d_, mag in zip(ra[sel], dec[sel], g[sel]):
                srcs.append((r_, d_, min(120.0, 8.0 * 10 ** (-0.2 * (mag - 14.0))), True))
    for r_, d_, rad_as, spikes in srcs:
        x, y = grid.to_pix(r_, d_)
        x, y = float(x[0]), float(y[0])
        rad = max(rad_as / grid.pixscale, 1.5 * fwhm_px)
        if x < -rad * 3 or y < -rad * 3 or x > grid.n + rad * 3 or y > grid.n + rad * 3:
            continue
        m |= (xx - x) ** 2 + (yy - y) ** 2 <= rad * rad
        if spikes:
            L, W = 3.0 * rad, max(1.0, 0.6 * fwhm_px)
            m |= (np.abs(xx - x) <= W) & (np.abs(yy - y) <= L)
            m |= (np.abs(yy - y) <= W) & (np.abs(xx - x) <= L)
    return m


def measure_fwhm(img: np.ndarray, x: np.ndarray, y: np.ndarray, guess_px: float) -> float | None:
    """Median FWHM (px) of isolated catalogue stars from background-free second moments."""
    r = int(math.ceil(2.5 * guess_px)) + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    out = []
    for cx, cy in zip(x, y):
        ix, iy = int(round(cx)), int(round(cy))
        if ix - r < 0 or iy - r < 0 or ix + r >= img.shape[1] or iy + r >= img.shape[0]:
            continue
        cut = img[iy - r:iy + r + 1, ix - r:ix + r + 1]
        if not np.isfinite(cut).all():
            continue
        edge = np.concatenate([cut[0], cut[-1], cut[:, 0], cut[:, -1]])
        w = np.clip(cut - np.median(edge), 0, None)                 # local sky from the window border
        t = w.sum()
        if t <= 0 or w.max() < 0.05 * t:
            continue
        mx, my = (w * xx).sum() / t, (w * yy).sum() / t
        var = ((w * ((xx - mx) ** 2 + (yy - my) ** 2)).sum() / t) / 2
        if var > 0:
            out.append(2.3548 * math.sqrt(var))
    if len(out) < 5:
        return None
    # the finite window truncates the wings: scale by the ratio for an ideal Gaussian of the guessed width
    return float(np.median(out)) * (guess_px / _moment_fwhm(guess_px, r))


def _moment_fwhm(fwhm_px: float, r: int) -> float:
    """What measure_fwhm returns for an ideal Gaussian of this FWHM in a (2r+1)^2 window."""
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    s = fwhm_px / 2.3548
    w = np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
    return 2.3548 * math.sqrt(((w * (xx ** 2 + yy ** 2)).sum() / w.sum()) / 2)


def _gauss_nan(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return img
    good = np.isfinite(img)
    a = ndimage.gaussian_filter(np.where(good, img, 0.0), sigma)
    w = ndimage.gaussian_filter(good.astype(np.float32), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = a / w
    out[~good | (w < 0.5)] = np.nan
    return out.astype(np.float32)


def psf_homogenize(frames: list[Frame], grid: Grid, cats: dict, cfg: dict) -> tuple[list[Frame], list[str]]:
    """Gaussian PSF matching: every frame is blurred to a common FWHM (the worst frame, capped at
    ``psf_cap`` x the median; frames worse than the cap are dropped). Without it, a bad-seeing epoch
    minus a good-seeing template leaves a ring around every star."""
    log = []
    if not frames:
        return frames, log
    wise = frames[0].archive == "NEOWISE"
    cat = cats.get("allwise" if wise else "gaia")
    key, rng = ("W1", (9.5, 13.0)) if wise else ("G", (14.5, 17.0))
    for f in frames:
        meas = None
        if cat is not None and len(cat) and key in cat.mag:
            m = cat.mag[key]
            sel = np.isfinite(m) & (m > rng[0]) & (m < rng[1])
            if sel.sum() >= 5:
                ra, dec = cat.at_epoch(f.mjd)
                x, y = grid.to_pix(ra[sel], dec[sel])
                meas = measure_fwhm(f.det, x, y, f.fwhm_px)
        if meas and 0.5 * f.fwhm_px < meas < 3 * f.fwhm_px:
            f.fwhm_px = meas
    fw = np.array([f.fwhm_px for f in frames])
    target = float(min(fw.max(), cfg["psf_cap"] * np.median(fw)))
    keep = [f for f in frames if f.fwhm_px <= target * 1.001]
    if len(keep) < len(frames):
        log.append(f"PSF matching: {len(frames) - len(keep)} frame(s) worse than {target * grid.pixscale:.1f}\" dropped")
    for f in keep:
        f.raw, f.raw_fwhm = f.det, f.fwhm_px
        sg = math.sqrt(max(0.0, target ** 2 - f.fwhm_px ** 2)) / 2.3548
        if sg > 0.05:
            f.det = _gauss_nan(f.det, sg)
            f.bands = {b: _gauss_nan(im, sg) for b, im in f.bands.items()}
            f.mask = f.mask | ~np.isfinite(f.det)
            _, f.sigma = robust_stats(f.det)
        f.fwhm_px = target
    log.append(f"PSF matched to FWHM {target * grid.pixscale:.2f}\" (frames {fw.min() * grid.pixscale:.2f}-{fw.max() * grid.pixscale:.2f}\")")
    return keep, log


# ---------------------------------------------------------------------------- detection
@dataclass
class Det:
    frame: int
    t: float                    # mjd
    x: float
    y: float
    snr: float
    flux: float
    fwhm: float                 # px
    elong: float
    mags: dict = field(default_factory=dict)


def highpass(img: np.ndarray, mask: np.ndarray, fwhm_px: float) -> np.ndarray:
    """Remove structure larger than ~10 FWHM (moonlight gradients, thin cloud, scattered light) with a
    block-median background, so it cannot pose as a point source in a difference image."""
    box = int(max(16, round(10 * fwhm_px)))
    ny, nx = img.shape
    gy, gx = max(1, ny // box), max(1, nx // box)
    a = np.where(mask | ~np.isfinite(img), np.nan, img)
    bg = np.zeros((gy, gx), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(gy):
            for i in range(gx):
                blk = a[j * ny // gy:(j + 1) * ny // gy, i * nx // gx:(i + 1) * nx // gx]
                v = blk[np.isfinite(blk)]
                bg[j, i] = np.median(v) if v.size > 20 else np.nan
    if np.isnan(bg).all():
        return img
    bg = np.where(np.isfinite(bg), bg, np.nanmedian(bg))
    bg = ndimage.median_filter(bg, size=3, mode="nearest")
    full = ndimage.zoom(bg, (ny / gy, nx / gx), order=1, mode="nearest", grid_mode=True)[:ny, :nx]
    return (img - full).astype(np.float32)


def seam_mask(depth: np.ndarray, radius_px: float) -> np.ndarray:
    """Pixels within ``radius_px`` of a place where the number of stacked exposures changes.

    The edge of an old exposure leaves a step (often a bright or dead column) in the template. Every frame
    minus that template then shows the same line of false sources, and points on it link into "movers"."""
    r = max(1, int(round(radius_px)))
    size = 2 * r + 1
    return ndimage.maximum_filter(depth, size=size, mode="nearest") != ndimage.minimum_filter(depth, size=size, mode="nearest")


def drop_lines(dets: list[Det], fwhm_px: float, min_places: int) -> tuple[list[Det], int]:
    """Remove detections that share one image column or row at ``min_places`` or more separate places:
    a bad detector column, a bleed trail or a frame edge, never a set of sky objects."""
    bad: set[int] = set()
    tol, gap = max(1.5, 0.3 * fwhm_px), 2.0 * fwhm_px
    for a, b in (("x", "y"), ("y", "x")):
        order = sorted(dets, key=lambda d: getattr(d, a))
        pos = np.array([getattr(d, a) for d in order])
        for i in range(len(order)):
            j = int(np.searchsorted(pos, pos[i] + 2 * tol, side="right"))
            group = order[i:j]
            if len(group) < min_places:
                continue
            along = np.sort([getattr(d, b) for d in group])
            if 1 + int((np.diff(along) > gap).sum()) >= min_places:
                bad.update(id(d) for d in group)
    return [d for d in dets if id(d) not in bad], len(bad)


def detect(diff: np.ndarray, sigma_map_mask: np.ndarray, fwhm_px: float, thresh: float, frame: int, t: float,
           max_n: int = 80, depth: np.ndarray | None = None) -> list[Det]:
    s = max(0.6, fwhm_px / 2.3548)
    diff = highpass(diff, sigma_map_mask, fwhm_px)
    d = np.where(np.isfinite(diff) & ~sigma_map_mask, diff, 0.0)
    filt = ndimage.gaussian_filter(d, s)
    _, noise = robust_stats(np.where(sigma_map_mask, np.nan, filt))
    if not np.isfinite(noise) or noise <= 0:
        return []
    # Where fewer exposures went into the template the difference is noisier: judge each depth by its own noise.
    noise_map = np.full(filt.shape, noise, np.float32)
    if depth is not None:
        for level in np.unique(depth):
            zone = depth == level
            _, nz = robust_stats(np.where(sigma_map_mask | ~zone, np.nan, filt))
            if np.isfinite(nz) and nz > 0:
                noise_map[zone] = max(noise, nz)
    snr = filt / noise_map
    size = max(3, int(round(fwhm_px)) | 1)
    peaks = (snr == ndimage.maximum_filter(snr, size=size)) & (snr >= thresh) & ~sigma_map_mask
    edge = int(math.ceil(1.5 * fwhm_px)) + 1
    peaks[:edge, :] = peaks[-edge:, :] = peaks[:, :edge] = peaks[:, -edge:] = False
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-snr[ys, xs])[:max_n]
    _, pix_noise = robust_stats(np.where(sigma_map_mask, np.nan, diff))
    out = []
    r = max(2, int(round(1.2 * fwhm_px)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    for i in order:
        y0, x0 = ys[i], xs[i]
        cut = diff[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1]
        if cut.shape != yy.shape or not np.isfinite(cut).all():
            continue
        w = np.clip(cut, 0, None)
        tot = w.sum()
        if tot <= 0:
            continue
        cx, cy = (w * xx).sum() / tot, (w * yy).sum() / tot
        mxx = (w * (xx - cx) ** 2).sum() / tot
        myy = (w * (yy - cy) ** 2).sum() / tot
        mxy = (w * (xx - cx) * (yy - cy)).sum() / tot
        tr, det_ = mxx + myy, mxx * myy - mxy ** 2
        disc = math.sqrt(max(0.0, tr * tr / 4 - det_))
        l1, l2 = tr / 2 + disc, max(1e-6, tr / 2 - disc)
        # second moments of a background-truncated window underestimate a Gaussian's sigma; this is
        # used only relative to the same measurement on the PSF (see consistency checks)
        fw = 2.3548 * math.sqrt(max(1e-6, (l1 + l2) / 2))
        flux = float(aperture_flux(diff, [x0 + cx], [y0 + cy], 1.0 * fwhm_px)[0])
        out.append(Det(frame, t, float(x0 + cx), float(y0 + cy), float(snr[y0, x0]), flux, fw,
                       math.sqrt(l1 / l2), {}))
    return out


def psf_width_reference(fwhm_px: float) -> float:
    """What ``detect`` measures for an ideal Gaussian PSF of this FWHM (calibrated numerically)."""
    r = max(2, int(round(1.2 * fwhm_px)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    s = fwhm_px / 2.3548
    w = np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
    tot = w.sum()
    m = ((w * xx ** 2).sum() + (w * yy ** 2).sum()) / (2 * tot)
    return 2.3548 * math.sqrt(m)


def forced_snr(img: np.ndarray, x: float, y: float, fwhm_px: float, sigma_pix: float) -> float:
    f = aperture_flux(img, [x], [y], fwhm_px)[0]
    npx = math.pi * fwhm_px ** 2
    return float(f / (sigma_pix * math.sqrt(npx))) if np.isfinite(f) and sigma_pix > 0 else float("nan")


def drop_residuals(dets: list[Det], tpl: np.ndarray, fwhm_px: float, ratio: float) -> tuple[list[Det], int]:
    """Remove difference detections that are a small fraction of a static source underneath them
    (imperfect subtraction of stars/galaxies: PSF, interpolation and colour differences between epochs)."""
    if not dets:
        return dets, 0
    tf = aperture_flux(np.where(np.isfinite(tpl), tpl, 0.0), [d.x for d in dets], [d.y for d in dets], 1.0 * fwhm_px)
    keep = [d for d, t in zip(dets, tf) if not (np.isfinite(t) and t > 0 and d.flux < ratio * t)]
    return keep, len(dets) - len(keep)


def glow_ratio(img: np.ndarray, x: float, y: float, fwhm_px: float) -> float:
    """Light in the ring 1.5 to 2.5 FWHM out, relative to the middle, both above the local sky.

    A point source has faded to nearly nothing there. The glow of a bright star, a ghost or a satellite
    smear is about as bright in the ring as in the middle. NaN when there is too little image to tell."""
    r = int(math.ceil(5.0 * fwhm_px))
    x0, y0 = int(round(x)), int(round(y))
    h, w = img.shape
    ya, yb, xa, xb = max(0, y0 - r), min(h, y0 + r + 1), max(0, x0 - r), min(w, x0 + r + 1)
    if ya >= yb or xa >= xb:
        return float("nan")
    cut = img[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    d = np.hypot(xx - x, yy - y) / fwhm_px
    ok = np.isfinite(cut)
    mid, ring, sky = ok & (d <= 0.5), ok & (d >= 1.5) & (d <= 2.5), ok & (d >= 4.0) & (d <= 5.0)
    if mid.sum() < 3 or ring.sum() < 20 or sky.sum() < 20:
        return float("nan")
    base = float(np.percentile(cut[sky], 25))         # low side: the glow may reach out to here too
    peak = float(np.mean(cut[mid])) - base
    return (float(np.median(cut[ring])) - base) / peak if peak > 0 else float("inf")


def ps1_source(http: SurveyHttp, ra: float, dec: float, radius_arcsec: float, min_det: int) -> dict | None:
    """Nearest Pan-STARRS DR2 mean-catalogue source within the radius that was detected at least ``min_det``
    times (MAST). None when there is none."""
    url = ("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.json?"
           + urllib.parse.urlencode({"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius_arcsec / 3600:.6f}",
                                     "nDetections.gte": str(min_det), "pagesize": "20"})
           + "&columns=[objName,raMean,decMean,nDetections,rMeanPSFMag]")
    data = http.json(url, max_age=180 * 86400, timeout=60).get("data") or []
    best = None
    for name, r, d, n, mag in data:
        if r is None or d is None:
            continue
        s = float(sep_arcsec(r, d, ra, dec))
        if s <= radius_arcsec and (best is None or s < best["sep_arcsec"]):
            best = {"designation": f"PSO {str(name).replace('PSO ', '')}", "catalog": "Pan-STARRS1 DR2",
                    "sep_arcsec": round(s, 2), "n_detections": int(n),
                    "r_mag": None if mag is None or mag < -900 else round(float(mag), 2)}
    return best


def sharp_fraction(raw_diff: np.ndarray, x: float, y: float, raw_fwhm: float) -> float:
    """Share of the light within 1 FWHM that falls within 1.2 px of the centre, on an image that was not
    blurred. A star (FWHM >= 2 px) puts at most about half its light there; a cosmic ray nearly all of it.
    PSF matching blurs a cosmic ray into a star shape, so this has to be measured before it (ds-ztf-3a175e190d)."""
    tot = float(aperture_flux(raw_diff, [x], [y], max(2.0, raw_fwhm))[0])
    core = float(aperture_flux(raw_diff, [x], [y], 1.2)[0])
    if not (np.isfinite(tot) and np.isfinite(core) and tot > 0 and 0 < core <= 1.05 * tot):
        return float("nan")                            # a hole or a neighbour in the ring: no reading
    return core / tot


def sharp_limit(raw_fwhm: float) -> float:
    """sharp_fraction above which a spot is narrower than the frame's own stars can be (NaN: can't tell)."""
    s = raw_fwhm / 2.3548
    star = (1 - math.exp(-1.44 / (2 * s * s))) / (1 - math.exp(-max(2.0, raw_fwhm) ** 2 / (2 * s * s)))
    lim = max(0.80, 1.6 * star)                       # real asteroid points measured up to 0.70 (2026-12-23)
    return lim if lim < 0.97 else float("nan")


def streak_ratio(img: np.ndarray, x: float, y: float, fwhm_px: float) -> float:
    """How bright the brightest straight line leaving this spot stays, relative to the spot, from 1.5 to
    5 FWHM out. A point source fades to nothing along every direction; the knot or tip of a satellite
    trail, a bleed or a glare flare keeps most of its light along one (ds-ztf-67b180e99c and two more)."""
    h, w = img.shape
    best = 0.0
    peak = float(aperture_flux(np.where(np.isfinite(img), img, 0.0), [x], [y], 0.5 * fwhm_px)[0])
    if not np.isfinite(peak) or peak <= 0:
        return float("nan")
    npx = sum(1 for dy in range(-int(fwhm_px), int(fwhm_px) + 1) for dx in range(-int(fwhm_px), int(fwhm_px) + 1)
              if dx * dx + dy * dy <= (0.5 * fwhm_px) ** 2) or 1
    level = peak / npx
    rr = np.linspace(1.5 * fwhm_px, 5.0 * fwhm_px, 15)
    for ang in np.radians(np.arange(0, 360, 7.5)):
        xs, ys = np.round(x + rr * math.cos(ang)).astype(int), np.round(y + rr * math.sin(ang)).astype(int)
        ok = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
        if ok.sum() < 10:
            continue
        v = img[ys[ok], xs[ok]]
        v = v[np.isfinite(v)]
        if v.size < 10:
            continue
        # the line must stay bright along most of its length: a neighbouring star covers only a short piece
        best = max(best, float(np.percentile(v, 30)) / level)
    return best


def static_hits(dets: list[Det], tpl: np.ndarray | None, tpl_sigma: float, fwhm_px: float, grid: Grid,
                cats: dict, cfg: dict) -> int:
    """How many of a same-night track's detections sit on a star that does not move.

    A star that subtracts badly leaves a difference detection exactly where it stands. Residuals of two
    different stars, seen hours apart, line up into a perfect "mover" (ds-ztf-654d025a3c and friends).
    A detection counts as static when a source is there on the *other* nights (``tpl``; None when the
    template was made from the same night and may hold the mover itself) or in Gaia, and that source is
    at least ``1 / static_max_ratio`` as bright as the detection. A bright mover crossing a faint star passes.
    """
    return sum(static_flags(dets, tpl, tpl_sigma, fwhm_px, grid, cats, cfg))


def static_flags(dets: list[Det], tpl: np.ndarray | None, tpl_sigma: float, fwhm_px: float, grid: Grid,
                 cats: dict, cfg: dict) -> list[bool]:
    """static_hits, one answer per detection."""
    flags = []
    r = 1.0 * fwhm_px
    noise = tpl_sigma * math.sqrt(math.pi * r * r)
    gaia = cats.get("gaia")
    for d in dets:
        under = 0.0
        if tpl is not None:
            f = float(aperture_flux(np.where(np.isfinite(tpl), tpl, 0.0), [d.x], [d.y], r)[0])
            if np.isfinite(f) and np.isfinite(noise) and f >= cfg["static_snr"] * noise:
                under = f
        if gaia is not None and len(gaia):
            ra, dec = grid.to_world(d.x, d.y)
            ra_c, dec_c = gaia.at_epoch(d.t)
            near = sep_arcsec(ra_c, dec_c, float(ra[0]), float(dec[0])) <= max(1.5, 0.5 * fwhm_px * grid.pixscale)
            g = gaia.mag["G"][near]
            g = g[np.isfinite(g)]
            if g.size:
                under = max(under, float(np.sum(10 ** (0.4 * (ZP0 - g)))))
        flags.append(bool(under > 0 and d.flux <= cfg["static_max_ratio"] * under))
    return flags


def same_night_fixed(t: "Tracklet", d: Det, frames: list, idx: list[int], diffs: dict, sig: dict, fwhm_px: float,
                     cfg: dict) -> bool:
    """True when a source of about this point's brightness stands at this point's spot in the other frames of
    the night, at times when the track says the mover is elsewhere: a fixed star, galaxy or variable, however
    the template from other nights shows it (ds-ztf-3a175e190d: a galaxy almost missing from that template)."""
    here = present = 0
    for j in idx:
        if j == d.frame:
            continue
        dt = (frames[j].mjd - t.t_ref) * 24.0
        if math.hypot(t.x0 + t.vx * dt - d.x, t.y0 + t.vy * dt - d.y) < 2.0 * fwhm_px:
            continue                                   # the mover itself would be here
        f = float(aperture_flux(diffs[j], [d.x], [d.y], fwhm_px)[0])
        if not np.isfinite(f):
            continue
        here += 1
        snr = f / (sig[j] * math.sqrt(math.pi * fwhm_px ** 2)) if sig[j] > 0 else 0.0
        present += int(snr >= cfg["fixed_snr"] and f >= cfg["fixed_flux_ratio"] * d.flux)
    return here >= 2 and present >= math.ceil(0.5 * here)


def raw_sharpness(d: Det, frames: list, idx: list[int]) -> tuple[float, float]:
    """(sharp_fraction, its limit) of a detection on its own frame before PSF matching, after removing the
    median of the night's other unblurred frames around it. NaN when there is nothing to measure on."""
    fr = frames[d.frame]
    if fr.raw is None or not fr.raw_fwhm:
        return float("nan"), float("nan")
    r = int(math.ceil(3 * max(2.0, fr.raw_fwhm))) + 2
    x0, y0 = int(round(d.x)), int(round(d.y))
    h, w = fr.raw.shape
    if x0 - r < 0 or y0 - r < 0 or x0 + r >= w or y0 + r >= h:
        return float("nan"), float("nan")
    sl = (slice(y0 - r, y0 + r + 1), slice(x0 - r, x0 + r + 1))
    others = [frames[j].raw[sl] for j in idx if j != d.frame and frames[j].raw is not None]
    if len(others) < 2:
        return float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cut = fr.raw[sl] - np.nanmedian(np.stack(others), axis=0)
    return sharp_fraction(cut, d.x - (x0 - r), d.y - (y0 - r), fr.raw_fwhm), sharp_limit(fr.raw_fwhm)


def narrow_width(e: Exposure, ra: float, dec: float) -> tuple[float, float] | None:
    """(narrow-axis width / seeing, chi-square gained over a star-shaped fit) of the source nearest to
    ``ra, dec`` in the untouched exposure. None when it cannot be measured."""
    from scipy import optimize
    d, r = e.data, 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, y = (float(v) for v in e.wcs.all_world2pix(ra, dec, 0, quiet=True))
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    ix, iy = int(round(x)), int(round(y))
    if ix < r or iy < r or ix + r >= d.shape[1] or iy + r >= d.shape[0]:
        return None
    cut = d[iy - r:iy + r + 1, ix - r:ix + r + 1]
    _, noise = robust_stats(d)
    if not np.isfinite(cut).all() or not np.isfinite(noise) or noise <= 0:
        return None
    cut = cut - np.nanmedian(d[max(0, iy - 15):iy + 16, max(0, ix - 15):ix + 16])
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    s0 = max(0.5, e.fwhm_arcsec / input_pixscale(e.wcs) / 2.3548)
    # the narrow streak pulls the blurred centroid by a pixel or two: start from the brightest smoothed spot
    near = np.where(np.hypot(xx, yy) <= 3.5, ndimage.gaussian_filter(cut, s0), -np.inf)
    j = np.unravel_index(int(np.argmax(near)), near.shape)
    x0, y0, top = float(xx[j]), float(yy[j]), max(float(cut.max()), noise)

    def ellipse(p):
        amp, dx, dy, sa, sb, th = p
        u = (xx - dx) * math.cos(th) + (yy - dy) * math.sin(th)
        v = -(xx - dx) * math.sin(th) + (yy - dy) * math.cos(th)
        return ((amp * np.exp(-u * u / (2 * sa * sa) - v * v / (2 * sb * sb)) - cut) / noise).ravel()

    # a star, or a mover trailed by up to about 2.5" in the exposure: never narrower than the seeing
    wide = (0.8 * s0, max(5.0, 2 * s0))
    fits = []
    for lo, hi, a, b in ((wide[0], wide[1], 1.2 * s0, s0), (0.2, wide[1], 1.2 * s0, 0.5 * s0)):
        best = None
        for th in (0.0, 0.8, 1.57, 2.36):
            q = optimize.least_squares(ellipse, [top, x0, y0, a, b, th],
                                       bounds=([0, -r, -r, lo, lo, -4], [np.inf, r, r, hi, hi, 7]))
            if best is None or q.cost < best.cost:
                best = q
        fits.append(best)
    star, free = fits
    return min(free.x[3], free.x[4]) / s0, 2.0 * (star.cost - free.cost)


def too_sharp(frame: "Frame", grid: Grid, x: float, y: float, cfg: dict) -> bool:
    """True when the raw image shows a cosmic-ray hit here instead of a star.

    PSF matching blurs a one-pixel-wide hit into a perfect star (first point of ds-ztf-3a175e190d), so the
    width has to be judged on the untouched exposure."""
    ra, dec = grid.to_world(x, y)
    got = [w for w in (narrow_width(e, float(ra[0]), float(dec[0])) for e in frame.exposures) if w is not None]
    return bool(got) and all(w < cfg["sharp_width"] and gain > cfg["sharp_gain"] for w, gain in got)


# ---------------------------------------------------------------------------- linking
@dataclass
class Tracklet:
    dets: list
    vx: float                   # px / unit time
    vy: float
    x0: float                   # at t_ref
    y0: float
    t_ref: float
    rms: float
    unit: str                   # "yr" | "h"

    @property
    def n(self):
        return len({d.frame for d in self.dets})


def _fit(dets, t_ref, scale):
    t = np.array([(d.t - t_ref) * scale for d in dets])
    X = np.array([d.x for d in dets])
    Y = np.array([d.y for d in dets])
    A = np.vstack([np.ones_like(t), t]).T
    (x0, vx), *_ = np.linalg.lstsq(A, X, rcond=None)
    (y0, vy), *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = np.hypot(X - (x0 + vx * t), Y - (y0 + vy * t))
    return x0, vx, y0, vy, float(np.sqrt(np.mean(res ** 2))), res


def link(dets: list[Det], *, unit: str, vmin_px: float, vmax_px: float, tol_px: float, min_points: int,
         min_motion_px: float) -> list[Tracklet]:
    """Linear tracklets through >= ``min_points`` distinct frames. Velocities in px per ``unit``."""
    scale = 1 / 365.25 if unit == "yr" else 24.0          # mjd days -> unit
    frames = sorted({d.frame for d in dets})
    if len(frames) < min_points:
        return []
    by = {f: [d for d in dets if d.frame == f] for f in frames}
    tf = {f: by[f][0].t for f in frames}
    trees = {f: cKDTree(np.array([[d.x, d.y] for d in by[f]])) for f in frames}
    found: list[Tracklet] = []
    seen: set = set()
    for ia, fa in enumerate(frames):
        for fb in frames[ia + 1:]:
            dt = (tf[fb] - tf[fa]) * scale
            if dt <= 0:
                continue
            A = np.array([[d.x, d.y] for d in by[fa]])
            B = np.array([[d.x, d.y] for d in by[fb]])
            dv = (B[None, :, :] - A[:, None, :]) / dt
            sp = np.hypot(dv[..., 0], dv[..., 1])
            ii, jj = np.nonzero((sp >= vmin_px) & (sp <= vmax_px))
            for i, j in zip(ii, jj):
                da, db = by[fa][i], by[fb][j]
                key = (id(da), id(db))
                if key in seen:
                    continue
                v = dv[i, j]
                members = [da, db]
                for fc in frames:
                    if fc in (fa, fb):
                        continue
                    p = np.array([da.x, da.y]) + v * (tf[fc] - tf[fa]) * scale
                    dist, k = trees[fc].query(p)
                    if dist <= tol_px:
                        members.append(by[fc][k])
                if len({m.frame for m in members}) < min_points:
                    continue
                members.sort(key=lambda d: d.t)
                t_ref = members[0].t
                x0, vx, y0, vy, rms, res = _fit(members, t_ref, scale)
                if (res > tol_px).any():                      # one refit without outliers
                    members = [m for m, r in zip(members, res) if r <= tol_px]
                    if len({m.frame for m in members}) < min_points:
                        continue
                    x0, vx, y0, vy, rms, res = _fit(members, t_ref, scale)
                # brightness gate: a real object keeps its flux (within noise) along the track
                fl = np.array([m.flux for m in members])
                if (fl > 0).all():
                    mg = -2.5 * np.log10(fl)
                    err = np.array([1.0857 / max(m.snr, 1.0) for m in members])
                    keep = np.abs(mg - np.median(mg)) <= np.maximum(0.8, 3 * err + 0.3)
                    if not keep.all():
                        members = [m for m, k_ in zip(members, keep) if k_]
                        if len({m.frame for m in members}) < min_points:
                            continue
                        x0, vx, y0, vy, rms, res = _fit(members, t_ref, scale)
                else:
                    continue
                span = (members[-1].t - members[0].t) * scale
                if math.hypot(vx, vy) * span < min_motion_px or rms > tol_px:
                    continue
                for a in members:
                    for b in members:
                        seen.add((id(a), id(b)))
                found.append(Tracklet(members, vx, vy, x0, y0, t_ref, rms, unit))
    # greedy de-duplication: most points first, then tightest fit
    found.sort(key=lambda t: (-t.n, t.rms))
    out, used = [], set()
    for t in found:
        ids = {id(d) for d in t.dets}
        if len(ids & used) >= 2:
            continue
        used |= ids
        out.append(t)
    return out


# ---------------------------------------------------------------------------- per-archive analysis
def combine(imgs: list[np.ndarray]) -> np.ndarray:
    if len(imgs) == 1:
        return imgs[0]
    st = np.stack(imgs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmin(st, axis=0) if len(imgs) == 2 else np.nanmedian(st, axis=0)


def _measure_bands(frames: list[Frame], fidx: int, x: float, y: float, tpl: dict | None = None) -> dict:
    fr = frames[fidx]
    out = {}
    r = 1.5 * fr.fwhm_px
    for b, img in fr.bands.items():
        d = img - tpl[b] if tpl and b in tpl else img
        f = aperture_flux(d, [x], [y], r)[0]
        _, sg = robust_stats(d)
        ns = sg * math.sqrt(math.pi * r * r) if np.isfinite(sg) else float("nan")
        if np.isfinite(f) and np.isfinite(ns) and ns > 0:
            if f >= 3 * ns:
                out[b] = round(ZP0 - 2.5 * math.log10(f), 2)
            else:
                out[b + "_limit"] = round(ZP0 - 2.5 * math.log10(3 * ns), 2)
    return out


def analyze(frames: list[Frame], grid: Grid, cats: dict, cfg: dict) -> dict:
    """Run the inter-visit, intra-visit and stationary-transient searches on one archive's frames."""
    res = {"tracklets": [], "static_tracks": [], "transients": [], "epochs": [], "log": []}
    if len(frames) < 2:
        res["log"].append(f"only {len(frames)} usable frame(s): nothing to blink")
        return res
    archive = frames[0].archive
    frames[:], plog = psf_homogenize(frames, grid, cats, cfg)
    res["log"] += plog
    if len(frames) < 2:
        res["log"].append("fewer than 2 frames after PSF matching")
        return res
    fwhm = float(np.median([f.fwhm_px for f in frames]))
    width_ref = psf_width_reference(fwhm)
    smask = star_mask(grid, cats, float(np.median([f.mjd for f in frames])), fwhm, archive)
    visits: dict[int, list[int]] = {}
    for i, f in enumerate(frames):
        visits.setdefault(f.visit, []).append(i)
    vkeys = sorted(visits, key=lambda v: frames[visits[v][0]].mjd)

    # ---- visit coadds ----------------------------------------------------
    epochs = []
    for v in vkeys:
        idx = visits[v]
        co = combine([frames[i].det for i in idx])
        # coverage: a pixel needs data in at least half of the visit's frames (cutouts at the edge of a
        # survey frame are partial); saturation/bleed in any frame masks it
        cover = np.sum([np.isfinite(frames[i].det) for i in idx], axis=0)
        sat = np.logical_or.reduce([frames[i].mask & np.isfinite(frames[i].det) for i in idx])
        m = (cover < max(1, math.ceil(len(idx) / 2))) | sat | ~np.isfinite(co) | smask
        _, sig = robust_stats(np.where(m, np.nan, co))
        epochs.append({"visit": v, "idx": idx, "img": co, "mask": m, "sigma": sig,
                       "mjd": float(np.mean([frames[i].mjd for i in idx])), "n": len(idx)})
    res["epochs"] = [{"mjd": e["mjd"], "iso": mjd_to_iso(e["mjd"]), "frames": e["n"]} for e in epochs]
    res["mask_fraction"] = round(float(smask.mean()), 3)
    thr = cfg["snr"]

    for e in epochs:
        e["bandkey"] = "+".join(sorted({b for i in e["idx"] for b in frames[i].bands}))

    def template_without(k):
        # same filter(s) first: stars of different colours do not cancel between g and r epochs
        same = [e["img"] for j, e in enumerate(epochs) if j != k and e["bandkey"] == epochs[k]["bandkey"]]
        others = same if len(same) >= 2 else [e["img"] for j, e in enumerate(epochs) if j != k]
        if not others:
            return None
        if len(others) == 1:
            return others[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.stack(others), axis=0)

    def depth_without(k):
        """How many exposures' worth of coverage the template for epoch ``k`` has at each pixel."""
        same = [e for j, e in enumerate(epochs) if j != k and e["bandkey"] == epochs[k]["bandkey"]]
        others = same if len(same) >= 2 else [e for j, e in enumerate(epochs) if j != k]
        return np.sum([np.isfinite(frames[i].det) for e in others for i in e["idx"]], axis=0).astype(np.int16)

    def bandkey(i):
        return "+".join(sorted(frames[i].bands))

    def band_reference(k, band):
        """Reference from the other visits' exposures in one filter, when those visits mix filters.

        The coadd of a night with g and r frames is the fainter of the two, so in it every red star or galaxy is
        too faint, and each r frame of another night then "finds" new light there (ds-ztf-3a175e190d,
        -c4df08ff0e, -6c9e02793f). None when the visits hold a single filter or too few frames in this one."""
        rest = [i for j, e in enumerate(epochs) if j != k for i in e["idx"]]
        same = [i for i in rest if bandkey(i) == band]
        if len(same) < 2 or len(same) == len(rest):
            return None
        imgs = [frames[i].det for i in same]
        return combine(imgs), np.sum([np.isfinite(im) for im in imgs], axis=0).astype(np.int16)

    seam_px = cfg["seam_fwhm"] * fwhm

    # ---- inter-visit (proper motion) ------------------------------------
    inter_dets, diffs = [], []
    n_resid = 0
    for k, e in enumerate(epochs):
        tpl = template_without(k)
        if tpl is None:
            diffs.append(None)
            continue
        diff = e["img"] - tpl
        depth = depth_without(k)
        own = np.sum([np.isfinite(frames[i].det) for i in e["idx"]], axis=0).astype(np.int16)
        m = e["mask"] | ~np.isfinite(diff) | seam_mask(depth, seam_px) | seam_mask(own, seam_px)
        diffs.append((diff, m))
        kept, nres = drop_residuals(detect(diff, m, fwhm, thr, k, e["mjd"], depth=depth), tpl, fwhm, cfg["residual_ratio"])
        n_resid += nres
        kept, _ = drop_lines(kept, fwhm, cfg["line_min_places"])
        inter_dets += kept
    pos_sig = cfg["pos_floor_arcsec"] / grid.pixscale
    if len(epochs) >= cfg["min_epochs"]:
        baseline_yr = (epochs[-1]["mjd"] - epochs[0]["mjd"]) / 365.25
        need = cfg["min_epochs"] + (1 if len(epochs) >= cfg["more_points_from"] else 0)
        res["inter_min_points"] = need
        tr = link(inter_dets, unit="yr", vmin_px=0.0, vmax_px=cfg["pm_max_arcsec_yr"] / grid.pixscale,
                  tol_px=max(1.5, 0.45 * fwhm + pos_sig), min_points=need,
                  min_motion_px=max(1.5, 0.6 * fwhm))
        res["log"].append(f"inter-visit: {len(epochs)} epochs over {baseline_yr:.1f} yr, "
                          f"{len(inter_dets)} difference detections >= {thr} sigma "
                          f"({n_resid} static-source residuals dropped), {len(tr)} tracklet(s) of >= {need} points")
        for t in tr:
            res["tracklets"].append(("inter", t))
    else:
        res["log"].append(f"inter-visit: {len(epochs)} epoch(s) < {cfg['min_epochs']} needed for proper motion")

    # ---- intra-visit (solar-system motion) ------------------------------
    for k, e in enumerate(epochs):
        idx = e["idx"]
        span_h = (frames[idx[-1]].mjd - frames[idx[0]].mjd) * 24 if len(idx) > 1 else 0
        if len(idx) < cfg["intra_min_frames"] or span_h < cfg["intra_min_span_h"]:
            continue
        tpl = template_without(k)
        tpl_kind = "other visits"
        if tpl is None or len(epochs) < 3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                tpl = np.nanmedian(np.stack([frames[i].det for i in idx]), axis=0)
            tpl_kind = "this visit (median)"
            depth = np.sum([np.isfinite(frames[i].det) for i in idx], axis=0).astype(np.int16)
        else:
            depth = depth_without(k)
        own_night = tpl_kind.startswith("this visit")
        refs = {b: None if own_night else band_reference(k, b) for b in {bandkey(i) for i in idx}}
        refs = {b: r or (tpl, depth) for b, r in refs.items()}
        seams_of = {b: seam_mask(dp, seam_px) for b, (_, dp) in refs.items()}
        dets, nres = [], 0
        for i in idx:
            fr = frames[i]
            (tpl, depth), seams = refs[bandkey(i)], seams_of[bandkey(i)]
            diff = fr.det - tpl
            m = fr.mask | smask | ~np.isfinite(diff) | seams | seam_mask(np.isfinite(fr.det).astype(np.int16), seam_px)
            kept, nr = drop_residuals(detect(diff, m, fr.fwhm_px, thr, i, fr.mjd, depth=depth), tpl, fr.fwhm_px, cfg["residual_ratio"])
            dets += kept
            nres += nr
        dets, n_line = drop_lines(dets, fwhm, cfg["line_min_places"])
        tr = link(dets, unit="h", vmin_px=0.0, vmax_px=cfg["fast_max_arcsec_h"] / grid.pixscale,
                  tol_px=max(1.5, 0.45 * fwhm + pos_sig), min_points=cfg["intra_min_points"],
                  min_motion_px=max(1.5, 0.75 * fwhm))
        res["log"].append(f"intra-visit {e['visit']} ({mjd_to_iso(e['mjd'])[:10]}): {len(idx)} frames over "
                          f"{span_h:.1f} h, template = {tpl_kind}, {len(dets)} detections ({nres} residuals, {n_line} on "
                          f"detector lines dropped), {len(tr)} tracklet(s)")
        ref_sig = {b: robust_stats(np.where(smask, np.nan, r[0]))[1] for b, r in refs.items()}
        night_diff, night_sig = {}, {}
        for i in idx:
            night_diff[i] = frames[i].det - refs[bandkey(i)][0]
            _, night_sig[i] = robust_stats(np.where(frames[i].mask | smask, np.nan, night_diff[i]))
        n_static, moving, why = 0, [], {}
        for t in tr:
            bad = [static_flags([d], None if own_night else refs[bandkey(d.frame)][0], ref_sig[bandkey(d.frame)],
                                fwhm, grid, cats, cfg)[0] for d in t.dets]
            for k, d in enumerate(t.dets):
                if bad[k]:
                    why["fixed star"] = why.get("fixed star", 0) + 1
                elif same_night_fixed(t, d, frames, idx, night_diff, night_sig, fwhm, cfg):
                    bad[k] = True
                    why["there all night"] = why.get("there all night", 0) + 1
                else:
                    sf, lim = raw_sharpness(d, frames, idx)
                    if (np.isfinite(sf) and np.isfinite(lim) and sf > lim) or too_sharp(frames[d.frame], grid, d.x, d.y, cfg):
                        bad[k] = True
                        why["cosmic ray"] = why.get("cosmic ray", 0) + 1
                    elif streak_ratio(night_diff[d.frame], d.x, d.y, fwhm) > cfg["streak_max_ratio"]:
                        bad[k] = True
                        why["on a streak"] = why.get("on a streak", 0) + 1
            if sum(bad) > cfg["static_max_fraction"] * len(t.dets):
                n_static += 1
                res["static_tracks"].append(t)
            else:
                moving.append(t)
        # Two tracks through the same spot: at most one of them can be real, and a spot that two "movers"
        # pass through is far more often a fixed source both were built on (ds-ztf-3a175e190d / -c4df08ff0e).
        moving.sort(key=lambda t: (-t.n, t.rms))
        tol_s = max(1.5, 0.45 * fwhm)
        kept_tr: list = []
        for t in moving:
            if any(math.hypot(a.x - b.x, a.y - b.y) <= tol_s for u in kept_tr for a in t.dets for b in u.dets):
                res["static_tracks"].append(t)
                why["shares a spot with another track"] = why.get("shares a spot with another track", 0) + 1
            else:
                kept_tr.append(t)
        moving = kept_tr
        if why:
            res["log"].append(f"intra-visit {e['visit']}: points ruled out: " + ", ".join(f"{v} {k}" for k, v in why.items()))
        if n_static > cfg["noisy_visit_tracks"]:
            # a night that made this many false tracks: only believe a mover seen in every frame
            weak = [t for t in moving if t.n < len(idx)]
            res["static_tracks"] += weak
            moving = [t for t in moving if t.n >= len(idx)]
            if weak:
                res["log"].append(f"intra-visit {e['visit']}: noisy night, {len(weak)} tracklet(s) not seen in every frame dropped")
        if len(moving) > cfg["max_tracks_per_visit"]:
            # one 9' tile does not hold a swarm: this many "movers" in one night is a bad subtraction
            res["static_tracks"] += moving
            res["log"].append(f"intra-visit {e['visit']}: {len(moving)} tracklets in one tile, treated as a bad "
                              "subtraction and dropped")
            moving = []
        res["tracklets"] += [("intra", t) for t in moving]
        if n_static:
            res["log"].append(f"intra-visit {e['visit']}: {n_static} tracklet(s) rejected, their points are fixed stars")

    def unchanged(d):
        """The same light is there on other nights in the same filter: only the mix of filters differs.
        Judged in the filter with most frames that night; one poor frame in another must not overrule it."""
        tonight = [bandkey(i) for i in epochs[d.frame]["idx"]]
        for b in sorted(set(tonight), key=lambda b: (-tonight.count(b), b)):
            ref = band_reference(d.frame, b)
            if ref is None:
                continue
            now = [i for i in epochs[d.frame]["idx"] if bandkey(i) == b]
            f = float(np.median(aperture_flux(combine([frames[i].det for i in now]), [d.x], [d.y], fwhm)))
            rest = [i for j, e in enumerate(epochs) if j != d.frame for i in e["idx"] if bandkey(i) == b]
            each = [float(aperture_flux(frames[i].det, [d.x], [d.y], fwhm)[0]) for i in rest]
            f0 = float(np.median([v for v in each if np.isfinite(v)] or [np.nan]))
            if np.isfinite(f) and np.isfinite(f0):
                noise = frames[now[0]].sigma * math.sqrt(math.pi) * fwhm
                return f - f0 < max(3.0 * noise, cfg["residual_ratio"] * f0)
        return False

    # ---- stationary transients -----------------------------------------
    linked = {id(d) for t in [t for _, t in res["tracklets"]] + res["static_tracks"] for d in t.dets}
    n_glow = n_same = 0
    for d in inter_dets:
        if id(d) in linked or d.snr < cfg["transient_snr"]:
            continue
        e = epochs[d.frame]
        if e["n"] >= 2:
            hits = 0
            for i in e["idx"]:
                fr = frames[i]
                tpl = template_without(d.frame)
                s = forced_snr(fr.det - tpl, d.x, d.y, fwhm, fr.sigma)
                hits += int(np.isfinite(s) and s >= 3)
            if hits < max(2, math.ceil(0.5 * e["n"])):
                continue
            d.mags["frames_detected"] = f"{hits}/{e['n']}"
        if unchanged(d):
            n_same += 1
            continue
        g = glow_ratio(diffs[d.frame][0], d.x, d.y, fwhm)
        if g > cfg["glow_max_ratio"] or (g > cfg["glow_wide_ratio"] and d.fwhm > 1.4 * fwhm):
            n_glow += 1
            continue
        if streak_ratio(diffs[d.frame][0], d.x, d.y, fwhm) > cfg["streak_max_ratio"]:
            n_glow += 1                                # a knot on a satellite trail, bleed or glare flare
            continue
        if e["n"] < 2 and cfg["transient_require_multi"]:
            continue
        res["transients"].append(d)
    if n_same:
        res["log"].append(f"stationary: {n_same} source(s) dropped, equally bright on other nights in the same filter")
    if n_glow:
        res["log"].append(f"stationary: {n_glow} patch(es) of diffuse light or streak dropped, not point sources")

    # ---- per-detection photometry + shape consistency -------------------
    _btpl: dict = {}

    def band_template(k):
        if k not in _btpl:
            out = {}
            for b in frames[epochs[k]["idx"][0]].bands:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    others = [combine([frames[i].bands[b] for i in ep["idx"] if b in frames[i].bands])
                              for j, ep in enumerate(epochs) if j != k
                              and any(b in frames[i].bands for i in ep["idx"])]
                    if len(others) >= 2:
                        out[b] = np.nanmedian(np.stack(others), axis=0)
                    else:
                        out[b] = np.nanmedian(np.stack([frames[i].bands[b] for i in epochs[k]["idx"]
                                                        if b in frames[i].bands]), axis=0)
            _btpl[k] = out
        return _btpl[k]

    def enrich(dets, epoch_mode):
        for d in dets:
            if epoch_mode:
                e = epochs[d.frame]
                mags = {}
                for b in frames[e["idx"][0]].bands:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        co = combine([frames[i].bands[b] for i in e["idx"] if b in frames[i].bands])
                        tpl_b = [combine([frames[i].bands[b] for i in ep["idx"] if b in frames[i].bands])
                                 for j, ep in enumerate(epochs) if j != d.frame
                                 and any(b in frames[i].bands for i in ep["idx"])]
                    if not tpl_b:
                        continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        base = np.nanmedian(np.stack(tpl_b), axis=0) if len(tpl_b) > 1 else (tpl_b[0] if tpl_b else 0)
                    dimg = co - base
                    f = aperture_flux(dimg, [d.x], [d.y], 1.5 * fwhm)[0]
                    _, sg = robust_stats(dimg)
                    ns = sg * math.sqrt(math.pi * (1.5 * fwhm) ** 2) if np.isfinite(sg) else float("nan")
                    if np.isfinite(f) and np.isfinite(ns) and ns > 0:
                        if f >= 3 * ns:
                            mags[b] = round(ZP0 - 2.5 * math.log10(f), 2)
                        else:
                            mags[b + "_limit"] = round(ZP0 - 2.5 * math.log10(3 * ns), 2)
                d.mags.update(mags)
            else:
                v = frames[d.frame].visit
                k = next(j for j, e in enumerate(epochs) if e["visit"] == v)
                d.mags.update(_measure_bands(frames, d.frame, d.x, d.y, band_template(k)))
    for kind, t in res["tracklets"]:
        enrich(t.dets, kind == "inter")
    enrich(res["transients"], True)
    # a transient must carry real flux in at least one band, and real transients are rare: an epoch that
    # yields many in one tile is a bad subtraction (seeing, clouds, moonlight), not a burst of discoveries
    res["transients"] = [d for d in res["transients"] if any(not k.endswith("_limit") and k != "frames_detected" for k in d.mags)]
    per_epoch: dict[int, int] = {}
    for d in res["transients"]:
        per_epoch[d.frame] = per_epoch.get(d.frame, 0) + 1
    bad = {k for k, n in per_epoch.items() if n > cfg["max_transients_per_epoch"]}
    if bad:
        res["transients"] = [d for d in res["transients"] if d.frame not in bad]
        for k in sorted(bad):
            res["log"].append(f"epoch {mjd_to_iso(epochs[k]['mjd'])[:10]}: {per_epoch[k]} transients in one tile, "
                              "treated as a bad subtraction and dropped")
    res["width_ref"] = width_ref
    res["fwhm_px"] = fwhm
    res["epochs_raw"] = epochs
    res["star_mask"] = smask
    return res


# ---------------------------------------------------------------------------- JPL
SB_IDENT = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
SBDB = "https://ssd-api.jpl.nasa.gov/sbdb.api"
JPL_NOT_RUN = "JPL small-body check not run"
NEAR_MISS = "probably known body"
ALERT_LOG = "ZTF alerts (ALeRCE):"
PLANETS = {"mercury": "199", "venus": "299", "mars": "499", "jupiter": "599", "saturn": "699",
           "uranus": "799", "neptune": "899", "moon": "301"}


def _hms(ra_deg: float) -> str:
    h = (ra_deg % 360) / 15.0
    hh = int(h); mm = int((h - hh) * 60); ss = ((h - hh) * 60 - mm) * 60
    return f"{hh:02d}-{mm:02d}-{ss:05.2f}"


def _dms(dec_deg: float) -> str:
    s = "M" if dec_deg < 0 else ""
    a = abs(dec_deg); dd = int(a); mm = int((a - dd) * 60); ss = ((a - dd) * 60 - mm) * 60
    return f"{s}{dd:02d}-{mm:02d}-{ss:04.1f}"


def _parse_sex(s: str, hours: bool) -> float:
    s = s.replace("'", " ").replace('"', " ").replace(":", " ").strip()
    neg = s.startswith("-")
    p = [float(x) for x in s.lstrip("+-").split()]
    v = p[0] + (p[1] if len(p) > 1 else 0) / 60 + (p[2] if len(p) > 2 else 0) / 3600
    v = -v if neg else v
    return v * 15 if hours else v


def sb_ident(http: SurveyHttp, *, mjd: float, ra: float, dec: float, hwidth_deg: float, obs_code: str) -> list[dict]:
    """Known small bodies in a field at a time (JPL SB-Ident, two-pass). Geocentric for space telescopes."""
    code = obs_code if obs_code in ("I41", "F51", "500") else "500"
    q = {"mpc-code": code, "obs-time": f"{mjd + 2400000.5:.5f}", "fov-ra-center": _hms(ra),
         "fov-dec-center": _dms(dec), "fov-ra-hwidth": f"{hwidth_deg:.4f}", "fov-dec-hwidth": f"{hwidth_deg:.4f}",
         "two-pass": "true", "suppress-first-pass": "true", "req-elem": "false"}
    j = http.json(f"{SB_IDENT}?{urllib.parse.urlencode(q)}", max_age=None, timeout=300, retries=1)
    out = []
    for row in j.get("data_second_pass") or []:
        try:
            out.append({"name": row[0].strip(), "ra": _parse_sex(row[1], True), "dec": _parse_sex(row[2], False),
                        "v": float(row[6]) if row[6] not in ("", None) else None,
                        "ra_rate": float(row[7]), "dec_rate": float(row[8])})
        except (ValueError, IndexError):
            continue
    return out


def horizons_radec(http: SurveyHttp, target: str, mjd: float, obs_code: str) -> tuple[float, float] | None:
    center = "500@399" if obs_code in ("C51", "500") else f"{obs_code}@399"
    q = {"format": "json", "COMMAND": f"'{target}'", "EPHEM_TYPE": "OBSERVER", "CENTER": f"'{center}'",
         "TLIST": f"'{mjd + 2400000.5:.6f}'", "QUANTITIES": "'1'", "ANG_FORMAT": "'DEG'", "MAKE_EPHEM": "YES",
         "OBJ_DATA": "NO"}
    txt = http.json(f"{HORIZONS}?{urllib.parse.urlencode(q)}", max_age=None).get("result", "")
    if "$$SOE" not in txt:
        return None
    line = txt.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()[0]
    nums = [p for p in line.split() if _isnum(p)]
    return (float(nums[-2]), float(nums[-1])) if len(nums) >= 2 else None


def horizons_spacecraft_km(http: SurveyHttp, mjds: list[float], target: str = "-163") -> list[list[float]] | None:
    """Geocentric equatorial J2000 position (km) of WISE (-163) at each time, for MPC/ADES satellite lines."""
    tl = " ".join(f"{m + 2400000.5:.6f}" for m in mjds[:50])
    q = {"format": "json", "COMMAND": f"'{target}'", "EPHEM_TYPE": "VECTORS", "CENTER": "'500@399'",
         "TLIST": f"'{tl}'", "REF_PLANE": "FRAME", "OUT_UNITS": "KM-S", "VEC_TABLE": "1", "CSV_FORMAT": "YES",
         "MAKE_EPHEM": "YES", "OBJ_DATA": "NO"}
    try:
        txt = http.json(f"{HORIZONS}?{urllib.parse.urlencode(q)}", max_age=None).get("result", "")
    except SurveyError:
        return None
    if "$$SOE" not in txt:
        return None
    out = []
    for line in txt.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            out.append([round(float(p[2]), 3), round(float(p[3]), 3), round(float(p[4]), 3)])
        except (ValueError, IndexError):
            continue
    return out or None


def sbdb_info(http: SurveyHttp, name: str) -> dict:
    try:
        j = http.json(f"{SBDB}?{urllib.parse.urlencode({'sstr': name, 'phys-par': 'true'})}", max_age=30 * 86400)
    except SurveyError:
        return {}
    o = j.get("object") or {}
    phys = {p.get("name"): p.get("value") for p in (j.get("phys_par") or [])}
    return {"fullname": o.get("fullname"), "orbit_class": (o.get("orbit_class") or {}).get("name"),
            "neo": o.get("neo"), "pha": o.get("pha"), "H": phys.get("H"),
            "condition_code": (j.get("orbit") or {}).get("condition_code")}


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def nearest_planets(mjd: float, ra: float, dec: float) -> list[tuple[str, float]]:
    """Approximate geocentric planet separations (astropy built-in ephemeris, ~arcmin accuracy)."""
    from astropy.coordinates import SkyCoord, get_body, solar_system_ephemeris
    from astropy.time import Time
    import astropy.units as u
    t = Time(mjd, format="mjd")
    c = SkyCoord(ra * u.deg, dec * u.deg)
    out = []
    with solar_system_ephemeris.set("builtin"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in PLANETS:
            b = get_body(name, t)
            out.append((name, float(SkyCoord(b.ra, b.dec).separation(c).deg)))
    return sorted(out, key=lambda p: p[1])


def jpl_match(bodies: list[dict], kind: str, motion: dict, mid: dict, hw: float, cfg: dict, http, log: list[str],
              flags: list[str], span_h: float = 0.0) -> dict | None:
    """The known body this lead is, or None. Says what it found in ``log``; flags a near miss on the same course."""
    code = mid["obs_code"]
    geo = code not in ("I41", "F51")
    tol = cfg["sbident_tol_geo"] if geo else cfg["sbident_tol"]
    seen = [v for k, v in mid["mags"].items() if not k.endswith("_limit") and isinstance(v, (int, float))]
    off = lambda b: math.hypot(b["ra_rate"] - motion["mu_ra"], b["dec_rate"] - motion["mu_dec"])
    near = sorted(((float(sep_arcsec(b["ra"], b["dec"], mid["ra"], mid["dec"])), i) for i, b in enumerate(bodies)))
    match = None
    for s, i in near:
        b = bodies[i]
        if s > tol + 0.6 * span_h * math.hypot(b["ra_rate"], b["dec_rate"]):
            continue
        if kind == "intra" and off(b) > max(cfg["sbident_rate_tol"], 0.5 * math.hypot(b["ra_rate"], b["dec_rate"])):
            if not (s <= 3.0 and seen and b["v"] is not None and abs(float(b["v"]) - seen[0]) <= 1.5):
                continue
            # a known asteroid joined to the residue of a star (182118, 2019-10-08)
            log.append("the track's speed does not fit this body: another point in it is probably a star")
        match = {"designation": b["name"], "catalog": "JPL SB-Ident", "sep_arcsec": round(s, 1),
                 "V": b["v"], "rate": [b["ra_rate"], b["dec_rate"]]}
        info = sbdb_info(http, b["name"].strip("()")) if http is not None else {}
        if info:
            match["sbdb"] = info
        break
    if match is None and kind == "intra":
        for s, i in near:
            b = bodies[i]
            if s <= cfg["near_miss_arcsec"] and off(b) <= cfg["near_miss_rate"] and (
                    not seen or b["v"] is None or abs(float(b["v"]) - seen[0]) <= 1.5):
                flags.append(f"{NEAR_MISS} {b['name']}, {s:.0f}\" away on the same course")
                break
    log.append(f"JPL SB-Ident ({'geocentric' if geo else code}, {mid['iso'][:16]} UT, +/-{hw * 60:.0f}' field): "
               f"{len(bodies)} known bodies; " + (f"match {match['designation']} at {match['sep_arcsec']}\"" if match else
                                                 f"nearest {near[0][0]:.0f}\", no match" if near else "none in field"))
    return match


def ztf_alert(http: SurveyHttp, ra: float, dec: float, mjd: float, radius_arcsec: float = 2.5) -> dict | None:
    """The alert ZTF's own difference pipeline raised here that night (ALeRCE broker), if any."""
    q = urllib.parse.urlencode({"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": radius_arcsec, "page_size": 20})
    j = http.json(f"https://api.alerce.online/ztf/v1/objects/?{q}", max_age=30 * 86400, timeout=60, retries=1)
    if not isinstance(j.get("items"), list):
        raise SurveyError("ALeRCE: unexpected answer")
    for o in j["items"]:
        if o["firstmjd"] - 0.6 <= mjd <= o["lastmjd"] + 0.6:
            return {"designation": o["oid"], "catalog": "ZTF alerts (ALeRCE)", "n_detections": o["ndet"],
                    "sep_arcsec": round(float(sep_arcsec(o["meanra"], o["meandec"], ra, dec)), 2)}
    return None


def alert_check(http: SurveyHttp, mid: dict, log: list[str]) -> dict | None:
    """ztf_alert with its line for the exclusion log. Silence proves nothing: many real asteroids raised no alert."""
    try:
        m = ztf_alert(http, mid["ra"], mid["dec"], mid["mjd"])
    except (SurveyError, KeyError, TypeError, ValueError) as e:
        log.append(f"alerts not checked ({str(e)[:80]})")
        return None
    log.append(f"{ALERT_LOG} " + (f"{m['designation']} at {m['sep_arcsec']}\" the same night, so real and already recorded"
                                  if m else "nothing here that night"))
    return m


def recheck(c: dict, http: SurveyHttp, cfg: dict, bodies: list[dict] | None = None) -> dict:
    """Run the check a held lead still lacks. Raises SurveyError when the service fails: the lead then keeps waiting."""
    c = {k: v for k, v in c.items() if k != "held"}
    c["flags"], c["vetting_log"] = list(c["flags"]), list(c["vetting_log"])
    mid = c["epochs"][len(c["epochs"]) // 2]
    if c["kind"] == "transient":
        m = alert_check(http, mid, c["vetting_log"])
        cls = "KNOWN_VARIABLE"
    else:
        hw = cfg["tile_deg"] / 2 + 0.02
        if bodies is None:
            bodies = sb_ident(http, mjd=mid["mjd"], ra=c["tile"]["ra"], dec=c["tile"]["dec"], hwidth_deg=hw, obs_code=mid["obs_code"])
        n = sum(f.startswith(JPL_NOT_RUN) for f in c["flags"])
        c["flags"] = [f for f in c["flags"] if not f.startswith(JPL_NOT_RUN)]
        c["vetting_log"] = [x for x in c["vetting_log"] if not x.startswith("JPL SB-Ident")]
        m = jpl_match(bodies, c["kind"], c["motion"], mid, hw, cfg, http, c["vetting_log"], c["flags"])
        c["score"] = round(min(100.0, c["score"] / 0.85 ** n), 1)      # the missing check had cost it 15 %
        cls = "KNOWN_SOLAR_SYSTEM_BODY"
    if m:
        c["match"], c["class"] = m, cls
    return c


# ---------------------------------------------------------------------------- classification
def ecliptic_pa(ra: float, dec: float) -> float:
    """Position angle (deg E of N) of the ecliptic's eastward direction at (ra, dec)."""
    eps = math.radians(23.4393)
    r, d = math.radians(ra), math.radians(dec)
    # sin(beta) = sin(d) cos(eps) - cos(d) sin(eps) sin(a); its gradient points to +beta,
    # and the ecliptic runs perpendicular to it
    gx = -math.sin(eps) * math.cos(r)                                       # east component
    gy = math.cos(d) * math.cos(eps) + math.sin(d) * math.sin(eps) * math.sin(r)   # north component
    pa_grad = math.degrees(math.atan2(gx, gy))
    return (pa_grad - 90) % 360


def ecliptic_latitude(ra: float, dec: float) -> float:
    eps = math.radians(23.4393)
    r, d = math.radians(ra), math.radians(dec)
    return math.degrees(math.asin(math.sin(d) * math.cos(eps) - math.cos(d) * math.sin(eps) * math.sin(r)))


def pa_diff(a: float, b: float) -> float:
    d = abs((a - b + 180) % 360 - 180)
    return min(d, 180 - d)                 # direction of motion along the ecliptic either way


CLASSES = ("UNCATALOGED_CANDIDATE", "KNOWN_SOLAR_SYSTEM_BODY", "KNOWN_HIGH_PM_STAR", "KNOWN_VARIABLE",
           "ARTIFACT_SUSPECT")


class JplBudget:
    """SB-Ident takes 1-3 minutes per call: cap the calls per run and reuse one call per visit."""
    def __init__(self, n: int):
        self.left = n
        self.cache: dict = {}


def _cat_pm_match(cat: Catalog | None, rows: list[dict], r_match: float, mu: tuple[float, float]):
    """A catalogue source whose epoch-propagated position follows the tracklet."""
    if cat is None or not len(cat):
        return None
    best = None
    for p in rows:
        ra, dec = cat.at_epoch(p["mjd"])
        s = sep_arcsec(ra, dec, p["ra"], p["dec"])
        p["_near"] = s <= r_match
    hits = np.sum([p["_near"] for p in rows], axis=0)
    for k in np.nonzero(hits >= max(2, math.ceil(0.6 * len(rows))))[0]:
        dpm = math.hypot(cat.pmra[k] - mu[0], cat.pmdec[k] - mu[1])
        tot = math.hypot(*mu)
        if dpm <= max(0.35, 0.35 * tot):
            if best is None or dpm < best[1]:
                best = (k, dpm)
    for p in rows:
        p.pop("_near", None)
    if best is None:
        return None
    k = best[0]
    return {"designation": cat.ids[k], "catalog": cat.name,
            "catalog_pm": [round(float(cat.pmra[k]), 4), round(float(cat.pmdec[k]), 4)], "pm_diff": round(best[1], 3)}


def build_candidates(res: dict, frames: list[Frame], grid: Grid, cats: dict, cfg: dict, http: SurveyHttp | None,
                     jpl: JplBudget, tile: dict) -> list[dict]:
    """Turn tracklets / transients into scored, vetted registry records (strip rendering is in store)."""
    out = []
    if not res.get("epochs_raw"):
        return out
    archive = frames[0].archive
    fwhm, wref = res["fwhm_px"], res["width_ref"]
    pixscale = grid.pixscale
    r_match = max(1.5, 0.5 * fwhm * pixscale)
    items = [(k, t) for k, t in res["tracklets"]] + [("transient", d) for d in res["transients"]]
    for kind, obj in items:
        dets = obj.dets if kind != "transient" else [obj]
        rows = []
        for d in dets:
            ra, dec = grid.to_world(d.x, d.y)
            fr = frames[res["epochs_raw"][d.frame]["idx"][0]] if kind in ("inter", "transient") else frames[d.frame]
            rows.append({"mjd": round(d.t, 6), "iso": mjd_to_iso(d.t), "ra": round(float(ra[0]), 7),
                         "dec": round(float(dec[0]), 7), "x": round(d.x, 2), "y": round(d.y, 2),
                         "snr": round(d.snr, 1), "fwhm_px": round(d.fwhm, 2), "elong": round(d.elong, 2),
                         "mags": {k: v for k, v in d.mags.items() if not k.startswith("frames")},
                         "band": "+".join(sorted(fr.bands)), "obs_code": fr.obs_code,
                         "sigma_arcsec": round(max(cfg["pos_floor_arcsec"], fwhm * pixscale / (2.3548 * max(d.snr, 1))), 3),
                         **({"frames_detected": d.mags["frames_detected"]} if "frames_detected" in d.mags else {})})
        log: list[str] = []
        flags: list[str] = []
        cls = "UNCATALOGED_CANDIDATE"
        match = None
        if kind == "transient":
            regime, motion = "stationary", {"unit": "none", "mu_ra": 0.0, "mu_dec": 0.0, "rate": 0.0, "pa": None}
        else:
            unit = obj.unit
            mu_ra, mu_dec = -obj.vx * pixscale, obj.vy * pixscale
            rate = math.hypot(mu_ra, mu_dec)
            pa = (math.degrees(math.atan2(mu_ra, mu_dec)) + 360) % 360
            motion = {"unit": f"arcsec/{unit}", "mu_ra": round(mu_ra, 4), "mu_dec": round(mu_dec, 4),
                      "rate": round(rate, 4), "pa": round(pa, 1), "fit_rms_arcsec": round(obj.rms * pixscale, 3)}
            regime = "slow" if (unit == "yr" or rate < cfg["fast_min_arcsec_h"]) else "fast"

        # ---- consistency -------------------------------------------------
        snrs = np.array([d.snr for d in dets])
        widths = np.array([d.fwhm / wref for d in dets])
        elong = np.array([d.elong for d in dets])
        band_mags = {}
        for r in rows:
            for b, m in r["mags"].items():
                if not b.endswith("_limit"):
                    band_mags.setdefault(b, []).append(m)
        fl = np.array([d.flux for d in dets])
        if len(dets) >= 2 and (fl > 0).all():
            mg = -2.5 * np.log10(fl)
            noise = float(np.median([1.0857 / max(d.snr, 1) for d in dets]))
            mag_std = max(0.0, float(np.std(mg)) - noise)          # scatter beyond what noise explains
        else:
            mag_std = 0.0
        if np.median(widths) < cfg["min_width_ratio"]:
            flags.append("narrower than the PSF (cosmic ray / hot pixel)")
        if np.median(widths) > cfg["max_width_ratio"]:
            flags.append("broader than the PSF (galaxy residual, blend or ghost)")
        if np.median(elong) > cfg["max_elong"]:
            flags.append("elongated (trail, bleed or spike)")
        if kind != "transient" and mag_std > cfg["max_mag_std"]:
            flags.append(f"brightness varies {mag_std:.2f} mag along the track")
        colour = None
        if band_mags.get("W1") and band_mags.get("W2"):
            colour = {"W1-W2": round(float(np.median(band_mags["W1"]) - np.median(band_mags["W2"])), 2)}
        elif len(band_mags) >= 2:
            ks = sorted(band_mags)
            colour = {f"{ks[0]}-{ks[1]}": round(float(np.median(band_mags[ks[0]]) - np.median(band_mags[ks[1]])), 2)}

        mid = rows[len(rows) // 2]
        # ---- known objects -----------------------------------------------
        if kind == "inter":
            log.append("JPL not queried: a solar-system body cannot stay inside a "
                       f"{tile['size_arcmin']:.0f}' tile across visits months apart; proper-motion catalogues checked instead")
            for cname in ("catwise", "gaia"):
                c = cats.get(cname)
                m = _cat_pm_match(c, rows, max(r_match, 2.0), (motion["mu_ra"], motion["mu_dec"]))
                log.append(f"{c.name if c is not None else cname}: " + (f"match {m['designation']} (pm diff {m['pm_diff']}\"/yr)"
                                                                         if m else f"no co-moving source within {max(r_match, 2.0):.1f}\""))
                if m and not match:
                    match, cls = m, "KNOWN_HIGH_PM_STAR"
        if kind == "transient":
            for cname in (("allwise", "gaia") if archive == "NEOWISE" else ("gaia",)):
                c = cats.get(cname)
                if c is None or not len(c):
                    continue
                ra_c, dec_c = c.at_epoch(mid["mjd"])
                s = sep_arcsec(ra_c, dec_c, mid["ra"], mid["dec"])
                k = int(np.argmin(s)) if s.size else -1
                if k >= 0 and s[k] <= r_match:
                    # compare in the same band where possible (W1/W2 vs AllWISE; optical vs Gaia G)
                    common = [b for b in mid["mags"] if b in c.mag and np.isfinite(c.mag[b][k])]
                    if common:
                        b = common[0]
                        ratio = 10 ** (-0.4 * (mid["mags"][b] - c.mag[b][k]))
                    elif archive != "NEOWISE" and mid["mags"] and np.isfinite(c.mag["G"][k]):
                        ratio = 10 ** (-0.4 * (min(mid["mags"].values()) - c.mag["G"][k]))
                    else:
                        ratio = 1.0
                    if ratio < cfg["residual_ratio"]:
                        flags.append("subtraction residual of a static source")
                        log.append(f"{c.name}: {c.ids[k]} at {s[k]:.1f}\", change only {ratio:.0%} of its flux")
                    else:
                        match, cls = {"designation": c.ids[k], "catalog": c.name, "sep_arcsec": round(float(s[k]), 2)}, "KNOWN_VARIABLE"
                        log.append(f"{c.name}: varying source {c.ids[k]} at {s[k]:.1f}\" ({ratio:.0%} of its flux)")
                    break
                log.append(f"{c.name}: no source within {r_match:.1f}\"")
            if cls == "UNCATALOGED_CANDIDATE" and archive != "NEOWISE" and http is not None:
                # Gaia leaves out faint stars and galaxies. A lone spot on a source Pan-STARRS has seen many
                # times is that source changing (or a bad subtraction of it), not something new (ds-ztf-6c9e02793f).
                try:
                    hit = ps1_source(http, mid["ra"], mid["dec"], max(r_match, 2.5), cfg["ps1_min_detections"])
                except SurveyError as e:
                    hit = None
                    log.append(f"Pan-STARRS DR2: not checked ({str(e)[:80]})")
                if hit:
                    match, cls = hit, "KNOWN_VARIABLE"
                    log.append(f"Pan-STARRS DR2: {hit['designation']} at {hit['sep_arcsec']}\" "
                               f"(seen {hit['n_detections']} times), so a known source that changed")
                elif hit is None and not any(l.startswith("Pan-STARRS") for l in log):
                    log.append(f"Pan-STARRS DR2: no source seen >= {cfg['ps1_min_detections']} times within {max(r_match, 2.5):.1f}\"")
        if kind in ("intra", "transient") and cls == "UNCATALOGED_CANDIDATE" and "subtraction residual of a static source" not in flags:
            beta = ecliptic_latitude(mid["ra"], mid["dec"])
            if kind == "intra" or abs(beta) <= cfg["transient_jpl_max_beta"]:
                code = mid["obs_code"]
                key = (archive, round(mid["mjd"], 2), tile["id"])
                hw = tile["size_deg"] / 2 + 0.02
                bodies = jpl.cache.get(key)
                if bodies is None and http is not None and jpl.left > 0:
                    jpl.left -= 1
                    try:
                        bodies = sb_ident(http, mjd=mid["mjd"], ra=tile["ra"], dec=tile["dec"], hwidth_deg=hw, obs_code=code)
                        jpl.cache[key] = bodies
                    except SurveyError as e:
                        log.append(f"JPL SB-Ident failed: {str(e)[:120]}")
                if bodies is None:
                    flags.append(f"{JPL_NOT_RUN} (budget/service)")
                    log.append("JPL SB-Ident: not run this time; held until it has been")
                else:
                    # A slow asteroid smears over the visit's stack and can look like a source that stands still:
                    # allow for how far each body moves during the visit (5466 Makibi, 2019-11-18).
                    span_h = 0.0
                    if kind == "transient":
                        ts = [frames[i].mjd for i in res["epochs_raw"][dets[0].frame]["idx"]]
                        span_h = (max(ts) - min(ts)) * 24.0
                    m = jpl_match(bodies, kind, motion, mid, hw, cfg, http, log, flags, span_h)
                    if m:
                        match, cls = m, "KNOWN_SOLAR_SYSTEM_BODY"
            try:
                pl = nearest_planets(mid["mjd"], mid["ra"], mid["dec"])[0]
                if pl[1] < 1.0 and http is not None:
                    pos = horizons_radec(http, PLANETS[pl[0]], mid["mjd"], mid["obs_code"])
                    if pos:
                        s = float(sep_arcsec(pos[0], pos[1], mid["ra"], mid["dec"]))
                        if s < 60:
                            cls, match = "KNOWN_SOLAR_SYSTEM_BODY", {"designation": pl[0].title(), "catalog": "JPL Horizons", "sep_arcsec": round(s, 1)}
                        else:
                            flags.append(f"{pl[0].title()} {s / 60:.0f}' away (scattered light / satellites)")
                log.append(f"Planets: nearest {pl[0].title()} {pl[1]:.1f} deg")
            except Exception as e:                       # astropy ephemeris trouble never blocks a tile
                log.append(f"Planets: not checked ({type(e).__name__})")

        if (kind == "transient" and archive == "ZTF" and cls == "UNCATALOGED_CANDIDATE" and http is not None
                and "subtraction residual of a static source" not in flags):
            m = alert_check(http, mid, log)
            if m:
                match, cls = m, "KNOWN_VARIABLE"

        # ---- score -------------------------------------------------------
        n_pts = len({d.frame for d in dets})
        need = cfg["min_epochs"] if kind == "inter" else (cfg["intra_min_points"] if kind == "intra" else 1)
        br = {
            "signal": round(25 * float(np.clip((np.median(snrs) - cfg["snr"]) / 10.0, 0, 1)), 1),
            "points": round(8 + 12 * float(np.clip((n_pts - need) / 3.0, 0, 1)), 1) if kind != "transient" else
                      round(20 * float(np.clip((np.median(snrs) - cfg["transient_snr"]) / 8.0, 0, 1)), 1),
            "path_fit": round(20 * float(np.clip(1 - obj.rms / max(1.5, 0.45 * fwhm), 0, 1)), 1) if kind != "transient" else 10.0,
            "psf_consistency": round(15 * float(np.clip(1 - abs(np.median(widths) - 1) / 0.6, 0, 1))
                                     * float(np.clip(1 - mag_std / 1.0, 0, 1)), 1),
            "environment": round(10 * (1 - res.get("mask_fraction", 0)), 1),
            "physics": 0.0,
        }
        if kind == "inter":
            br["physics"] = 10.0 if motion["rate"] <= 6.0 else 6.0
            if colour and colour.get("W1-W2", 0) >= 0.8:
                br["physics"] = 10.0
                flags.append("red W1-W2: cold brown-dwarf colour")
        elif kind == "intra":
            dpa = pa_diff(motion["pa"], ecliptic_pa(mid["ra"], mid["dec"]))
            br["physics"] = round(10 * float(np.clip(1 - dpa / 60.0, 0.2, 1)), 1)
            motion["pa_from_ecliptic"] = round(dpa, 1)
        else:
            br["physics"] = 5.0
        score = sum(br.values())
        if flags:
            score *= 0.85 ** sum(1 for f in flags if not f.startswith("red "))
        score = round(float(np.clip(score, 0, 100)), 1)
        if any(f.startswith(("narrower", "subtraction")) for f in flags) or score < cfg["artifact_score"]:
            if cls == "UNCATALOGED_CANDIDATE":
                cls = "ARTIFACT_SUSPECT"
        if "subtraction residual of a static source" in flags:
            continue                                     # not worth a registry entry at all

        out.append({
            "kind": kind, "regime": regime, "class": cls, "score": score, "breakdown": br, "flags": flags,
            "archive": archive, "bands": sorted({b for r in rows for b in r["band"].split("+")}),
            "motion": motion, "colour": colour, "match": match, "epochs": rows, "vetting_log": log,
            "obs_code": mid["obs_code"], "ecliptic_lat": round(ecliptic_latitude(mid["ra"], mid["dec"]), 2),
            "_render": {"kind": kind, "dets": [(d.frame, d.x, d.y) for d in dets]},
        })
    return out
