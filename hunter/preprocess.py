"""Turn a time-ordered set of frames into a calibrated stack:
background model, data-validity masks, matched-filter SNR maps."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import ndimage as ndi

from .config import DetectParams, Instrument
from .imaging import find_sun_marker, load_rgb, pad_square, to_intensity


@dataclass
class FrameStack:
    instrument: Instrument
    times: list[datetime]
    names: list[str]
    hours: np.ndarray                 # hours since first frame, shape (n,)
    data: np.ndarray                  # (n, H, W) float32 intensity
    median: np.ndarray                # (H, W) temporal median background
    fov: np.ndarray                   # (H, W) bool: pixel carries sky data
    missing: np.ndarray               # (n, H, W) bool: telemetry drop-outs
    sun_center: tuple[float, float]
    sun_center_source: str            # "marker" or "default"
    rsun_px: float
    snr: np.ndarray | None = None     # (n, H, W) float16 matched-filter SNR
    highpass: np.ndarray | None = None  # (n, H, W) float32 background-subtracted, spatially high-passed
    quality: np.ndarray | None = None   # (n,) 0..1
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.times)

    def valid(self, k: int) -> np.ndarray:
        return self.fov & ~self.missing[k]

    def valid_at(self, k: int, x: float, y: float) -> bool:
        xi, yi = int(round(x)), int(round(y))
        h, w = self.fov.shape
        return 0 <= xi < w and 0 <= yi < h and bool(self.fov[yi, xi]) and not bool(self.missing[k, yi, xi])


def build_fov_mask(data: np.ndarray, median: np.ndarray, inst: Instrument, sun_center, rsun_px: float,
                   p: DetectParams) -> np.ndarray:
    """Pixels that actually vary frame to frame are sky. The occulter, the
    corners outside the field stop and other painted areas are constant in
    time (temporal std exactly 0 on real frames; the faintest real sky in C2
    has std ~0.5). Burned-in timestamps are handled by ``find_text``."""
    step = max(1, data.shape[0] // 24)
    fov = data[::step].std(axis=0) >= p.static_std
    fov = ndi.binary_closing(fov, structure=np.ones((5, 5), bool))      # isolated quiet pixels are still sky
    h, w = fov.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - sun_center[0], yy - sun_center[1]) / rsun_px
    fov &= (r >= inst.inner_rsun) & (r <= inst.outer_rsun)
    if inst.pylon:
        ang = np.radians(inst.pylon[0])
        ux, uy = np.sin(ang), -np.cos(ang)                       # unit vector along the pylon (image y is down)
        along = (xx - sun_center[0]) * ux + (yy - sun_center[1]) * uy
        across = (xx - sun_center[0]) * -uy + (yy - sun_center[1]) * ux
        fov &= ~((along > 0) & (np.abs(across) <= inst.pylon[1]))
    fov = ndi.binary_opening(fov, structure=np.ones((3, 3), bool))
    if p.edge_erode > 0:
        fov = ndi.binary_erosion(fov, iterations=p.edge_erode)
    return fov


def find_text(data: np.ndarray, boxes, white: float = 235.0, grow: int = 2) -> np.ndarray | None:
    """Pixels under the burned-in timestamp, frame by frame: the strokes and a
    ``grow`` px rim, not the box around them, because the sky between and
    beside the digits is where comets enter C2 in winter. A stroke is white in
    most frames, or part of a white shape as tall as a digit (the minutes
    change), so a saturated star or comet nucleus is not taken for text."""
    if not boxes or float(data.max()) > 255.0:
        return None
    out = np.zeros(data.shape, dtype=bool)
    near = np.ones((3, 3), bool)
    for x0, y0, x1, y1 in boxes:
        lit = data[:, y0:y1, x0:x1] >= white
        always = lit.mean(axis=0) > 0.5
        for k in range(data.shape[0]):
            lab, n = ndi.label(lit[k], structure=near)
            tall = [i for i, sl in enumerate(ndi.find_objects(lab), start=1) if sl[0].stop - sl[0].start >= 12]
            out[k, y0:y1, x0:x1] = ndi.binary_dilation(np.isin(lab, tall) | always if tall else always, structure=near, iterations=grow)
    return out


def find_missing(data: np.ndarray, median: np.ndarray, fov: np.ndarray, p: DetectParams) -> np.ndarray:
    """LASCO frames regularly arrive with blank telemetry blocks. Flag them
    so that (a) they produce no detections and (b) the tracker knows a
    non-detection there is not evidence against a track."""
    out = np.zeros(data.shape, dtype=bool)
    for k in range(data.shape[0]):
        m = (data[k] < p.missing_ratio * median) & (median - data[k] > 12.0) & fov
        if m.any():
            m = ndi.binary_opening(m, structure=np.ones((5, 5), bool))
            if m.any():
                m = ndi.binary_dilation(m, iterations=4)
        out[k] = m
    return out


def find_bright_bodies(data: np.ndarray, median: np.ndarray, fov: np.ndarray, grow: int = 14) -> np.ndarray:
    """The Moon, seen from GOES-19, is a ~45 px disc that crosses the CCOR-1
    field in a few hours around every new moon. Its limb and surface detail
    would seed detections, so it is blanked (plus a margin) exactly like a
    telemetry drop-out: no detections there, and no penalty for a track that
    passes behind it.

    This is the image-only fallback for runs without an ephemeris (see
    ``mask_discs``, which uses the Moon's computed position). So close to the
    Sun the Moon is lit only by earthshine and is just 1.3-2.7x the coronal
    background (measured 2026-12-09), so it is found by shape: a compact,
    roughly round patch 20 % or more above the background of its window."""
    out = np.zeros(data.shape, dtype=bool)
    box = np.ones((3, 3), bool)
    for k in range(data.shape[0]):
        m = (data[k] > 1.2 * median) & (median > 0.0) & fov
        if int(m.sum()) < 500:
            continue
        m = ndi.binary_opening(m, structure=box, iterations=2)
        lab, n = ndi.label(m)
        if n == 0:
            continue
        hit = np.zeros(m.shape, bool)
        for i, sl in enumerate(ndi.find_objects(lab), start=1):
            blob = lab[sl] == i
            area = int(blob.sum())
            hh, ww = blob.shape
            # a disc fills pi/4 of its bounding box; CME fronts and streamers are thin or ragged
            if 500 <= area <= 4000 and area >= 0.6 * hh * ww and 0.7 <= hh / ww <= 1.4:
                hit[sl] |= blob
        if hit.any():
            out[k] = ndi.binary_dilation(hit, iterations=grow) & fov
    return out


def mask_discs(stack: "FrameStack", centres: Sequence[tuple[float, float] | None], radius_px: float) -> list[int]:
    """Blank a disc in each frame where ``centres[k]`` is not ``None`` (the
    Moon's computed position). Returns the frames that were touched."""
    h, w = stack.fov.shape
    yy, xx = np.mgrid[0:h, 0:w]
    hit = []
    for k, c in enumerate(centres):
        if c is None or not (-radius_px <= c[0] < w + radius_px and -radius_px <= c[1] < h + radius_px):
            continue
        disc = np.hypot(xx - c[0], yy - c[1]) <= radius_px
        stack.missing[k] |= disc & stack.fov
        if stack.snr is not None:
            stack.snr[k][disc] = 0
        hit.append(k)
    return hit


def steady_frames(paths: Sequence[str | Path], inst: Instrument, tol_px: float = 3.0, enough: int = 12) -> list[int]:
    """Indices of the frames that share one pointing: the newest group with ``enough`` frames, else the largest.

    CCOR is re-pointed now and then (2026-12-22, 21:45 to 02:00 UT: Sun centre 110 px away). One background
    model over both pointings leaves residue everywhere, so a window must not mix them. All frames are
    returned when the headers are missing or agree."""
    everything = list(range(len(paths)))
    if inst.marker or not everything:
        return everything
    from .sources.ccor_swpc import load_sidecar
    centers = [(g or {}).get("sun_center") for g in (load_sidecar(p) for p in paths)]
    groups: list[list[int]] = []
    for i, c in enumerate(centers):
        if not c:
            continue
        for g in groups:
            ref = np.median([centers[k] for k in g], axis=0)
            if np.hypot(c[0] - ref[0], c[1] - ref[1]) <= tol_px:
                g.append(i)
                break
        else:
            groups.append([i])
    if len(groups) < 2:
        return everything
    full = [g for g in groups if len(g) >= enough]
    return max(full, key=lambda g: g[-1]) if full else max(groups, key=len)


def header_geometry(paths: Sequence[str | Path], inst: Instrument) -> dict | None:
    """Pointing for a window from the per-frame header sidecars written by
    the CCOR source (``<frame>.json``): median Sun centre, roll and lens
    polynomial, plus the observer position at both ends of the window.
    ``None`` when the frames carry no header (LASCO, local fixtures)."""
    if inst.marker:
        return None
    from .sources.ccor_swpc import load_sidecar
    geoms = [g for g in (load_sidecar(p) for p in paths) if g and g.get("sun_center")]
    if len(geoms) < max(2, len(paths) // 2):
        return None
    cx = float(np.median([g["sun_center"][0] for g in geoms]))
    cy = float(np.median([g["sun_center"][1] for g in geoms])) + inst.pad_top
    rolls = np.array([g["roll_deg"] for g in geoms])
    with_obs = [g for g in geoms if g.get("observer_hae_au") and g.get("time")]
    rs = [g["rsun_arcsec"] for g in geoms if g.get("rsun_arcsec")]
    return {
        "sun_center": (cx, cy),
        "roll_deg": float(np.median(rolls)), "roll_spread_deg": float(rolls.max() - rolls.min()),
        "plate_scale": float(np.median([g["plate_scale"] for g in geoms])),
        "radial": tuple(geoms[0]["radial"]) if geoms[0].get("radial") else None,
        "rsun_arcsec": float(np.median(rs)) if rs else None,
        "parity_ok": all(g.get("parity_ok", True) for g in geoms),
        "observer": [(g["time"], g["observer_hae_au"]) for g in (with_obs[0], with_obs[-1])] if len(with_obs) >= 2 else None,
        "sun_moon_deg": [g.get("sun_moon_deg") for g in geoms],
        "frames_with_header": len(geoms),
    }


def noise_map(m: np.ndarray, valid: np.ndarray, tile: int, tail: float = 0.0) -> np.ndarray:
    """Robust local sigma (1.4826 * MAD) on a tile grid, bilinearly upsampled.
    Local, because photon noise in a bright streamer is several times that of
    the dark outer field, and a global threshold would either flood the
    streamers with false peaks or go blind everywhere else.

    ``tail`` (a percentile, e.g. 97.7 = +2 sigma) adds a second estimate from
    the upper tail of each tile and keeps the larger. On clean Gaussian noise
    the two agree. Where the product has been clipped at zero (CCOR level 3)
    most pixels are identical, the MAD is 0, and only the tail still measures
    the speckle a real point source has to beat."""
    h, w = m.shape
    th, tw = h // tile, w // tile
    a = np.where(valid, m, np.nan)[: th * tile, : tw * tile].reshape(th, tile, tw, tile).swapaxes(1, 2).reshape(th, tw, -1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(a, axis=2)
            sig = 1.4826 * np.nanmedian(np.abs(a - med[..., None]), axis=2)
            if tail > 0.0:
                from statistics import NormalDist
                z = NormalDist().inv_cdf(tail / 100.0)
                sig = np.fmax(sig, (np.nanpercentile(a, tail, axis=2) - med) / z)
    enough = np.isfinite(a).sum(axis=2) >= 0.25 * tile * tile
    good = enough & np.isfinite(sig) & (sig > 0)
    glob = float(np.median(sig[good])) if good.any() else 1.0
    sig = np.where(good, sig, glob)
    sig = ndi.median_filter(sig, size=3, mode="nearest")
    full = ndi.zoom(sig, (h / th, w / tw), order=1, mode="nearest")
    return np.maximum(full[:h, :w], 0.5 * glob).astype(np.float32)


def temporal_noise(ms: np.ndarray, valid: np.ndarray, smooth: float = 3.0) -> np.ndarray:
    """Noise of the filtered frames at every pixel, from its scatter over the
    window (1.4826 * median |m|, smoothed over a few pixels).

    :func:`noise_map` works on 32 px tiles. Where the noise changes faster
    than that (the bright rings in the C2 corners, the pylon edge, streamer
    rays) it is too low on one side, the spot fills with false peaks and the
    clutter mask then removes it, comets included. A comet is on a given pixel
    in one or two frames, so it does not raise this median."""
    a = np.where(valid, np.abs(ms), np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = 1.4826 * np.nanmedian(a, axis=0)
    ok = np.isfinite(t)
    w = ndi.gaussian_filter(ok.astype(np.float32), smooth)
    return np.where(w > 0.05, ndi.gaussian_filter(np.where(ok, t, 0.0).astype(np.float32), smooth) / np.maximum(w, 0.05), 0.0).astype(np.float32)


def build_stack(paths: Sequence[str | Path], times: Sequence[datetime], inst: Instrument, rsun_arcsec: float,
                p: DetectParams, geom: dict | None = None) -> FrameStack:
    """Load frames (already sorted by time) and build the calibrated stack.
    ``geom`` (from :func:`header_geometry`) supplies the Sun centre for
    cameras whose frames have no limb marker."""
    if len(paths) != len(times):
        raise ValueError("paths and times differ in length")
    if len(paths) < p.min_frames:
        raise ValueError(f"need at least {p.min_frames} frames, got {len(paths)}")
    rgbs_for_marker = []
    frames = []
    pick = set(np.linspace(0, len(paths) - 1, min(5, len(paths))).round().astype(int).tolist())
    for i, path in enumerate(paths):
        rgb = load_rgb(path)
        try:
            rgb = pad_square(rgb, inst.size, inst.pad_top)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
        if i in pick and inst.marker:
            rgbs_for_marker.append(rgb)
        frames.append(to_intensity(rgb))
    center, src = None, None
    if inst.marker:
        marker = find_sun_marker(np.median(np.stack(rgbs_for_marker), axis=0), rsun_arcsec / inst.plate_scale)
        center = (marker[0], marker[1]) if marker else None
    elif geom:
        center, src = tuple(geom["sun_center"]), "header"
    return stack_from_arrays(np.stack(frames).astype(np.float32), times, [Path(x).name for x in paths], inst,
                             rsun_arcsec, p, center, center_source=src)


def stack_from_arrays(data: np.ndarray, times: Sequence[datetime], names: Sequence[str], inst: Instrument,
                      rsun_arcsec: float, p: DetectParams, sun_center: tuple[float, float] | None = None,
                      center_source: str | None = None) -> FrameStack:
    """Background model, masks and SNR maps for an (n, H, W) intensity cube.
    Separate from file loading so tests and the injection harness can feed
    synthetic or modified frames."""
    median = np.median(data, axis=0)
    expected_r = rsun_arcsec / inst.plate_scale
    src = (center_source or "marker") if sun_center is not None else "default"
    sun_center = sun_center or inst.sun_center

    text = find_text(data, inst.overlay_boxes)
    if text is not None:                    # sky level where only some frames have a digit: from the other frames
        for x0, y0, x1, y1 in inst.overlay_boxes:
            sl = (slice(None), slice(y0, y1), slice(x0, x1))
            some = text[sl].any(axis=0) & ~text[sl].all(axis=0)
            if some.any():
                median[y0:y1, x0:x1][some] = np.nanmedian(np.where(text[sl], np.nan, data[sl])[:, some], axis=0)
    fov = build_fov_mask(data, median, inst, sun_center, expected_r, p)
    missing = find_missing(data, median, fov, p)
    if text is not None:
        fov &= ~text.all(axis=0)
        missing |= text & fov
    bodies = None
    if inst.moon:
        bodies = find_bright_bodies(data, median, fov)
        missing |= bodies

    n = data.shape[0]
    snr = np.zeros(data.shape, dtype=np.float16)
    hp = np.zeros(data.shape, dtype=np.float32)
    ms = np.zeros(data.shape, dtype=np.float32)
    noise = np.zeros((n,) + noise_grid_shape(data.shape[1:], p.noise_tile), dtype=np.float32)
    quality = np.ones(n, dtype=np.float32)
    fov_area = max(int(fov.sum()), 1)
    for k in range(n):
        valid = fov & ~missing[k]
        res = np.where(valid, data[k] - median, 0.0).astype(np.float32)
        wide = ndi.gaussian_filter(res, p.bg_sigma)
        hp[k] = res - wide
        ms[k] = ndi.gaussian_filter(res, p.psf_sigma) - wide
        quality[k] = 1.0 - min(1.0, 2.0 * float(missing[k].sum()) / fov_area)

    floor = temporal_noise(ms, fov & ~missing) if p.noise_temporal and n >= 12 else None
    for k in range(n):
        valid = fov & ~missing[k]
        sig = noise_map(ms[k], valid, p.noise_tile, p.noise_tail)
        if floor is not None:
            sig = np.maximum(sig, floor)
        noise[k] = sig[:: p.noise_tile, :: p.noise_tile]
        snr[k] = np.clip(np.where(valid, ms[k] / sig, 0.0), -300, 300).astype(np.float16)
    del ms

    hours = np.array([(t - times[0]).total_seconds() / 3600.0 for t in times])
    extra = {"noise_grid": noise}
    if bodies is not None:
        extra["bright_body_frames"] = [int(k) for k in np.nonzero(bodies.any(axis=(1, 2)))[0]]
    return FrameStack(inst, list(times), list(names), hours, data, median, fov, missing,
                      sun_center, src, expected_r, snr, hp, quality, extra)


def noise_grid_shape(shape: tuple[int, int], tile: int) -> tuple[int, int]:
    return (len(range(0, shape[0], tile)), len(range(0, shape[1], tile)))
