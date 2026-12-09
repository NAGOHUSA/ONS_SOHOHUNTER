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
from .imaging import find_sun_marker, load_rgb, to_intensity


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
    has std ~0.5). Burned-in timestamps are boxed out."""
    step = max(1, data.shape[0] // 24)
    fov = data[::step].std(axis=0) >= p.static_std
    fov = ndi.binary_closing(fov, structure=np.ones((5, 5), bool))      # isolated quiet pixels are still sky
    h, w = fov.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - sun_center[0], yy - sun_center[1]) / rsun_px
    fov &= (r >= inst.inner_rsun) & (r <= inst.outer_rsun)
    for x0, y0, x1, y1 in inst.overlay_boxes:
        fov[y0:y1, x0:x1] = False
    fov = ndi.binary_opening(fov, structure=np.ones((3, 3), bool))
    if p.edge_erode > 0:
        fov = ndi.binary_erosion(fov, iterations=p.edge_erode)
    return fov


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


def noise_map(m: np.ndarray, valid: np.ndarray, tile: int) -> np.ndarray:
    """Robust local sigma (1.4826 * MAD) on a tile grid, bilinearly upsampled.
    Local, because photon noise in a bright streamer is several times that of
    the dark outer field, and a global threshold would either flood the
    streamers with false peaks or go blind everywhere else."""
    h, w = m.shape
    th, tw = h // tile, w // tile
    a = np.where(valid, m, np.nan)[: th * tile, : tw * tile].reshape(th, tile, tw, tile).swapaxes(1, 2).reshape(th, tw, -1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(a, axis=2)
            sig = 1.4826 * np.nanmedian(np.abs(a - med[..., None]), axis=2)
    enough = np.isfinite(a).sum(axis=2) >= 0.25 * tile * tile
    good = enough & np.isfinite(sig) & (sig > 0)
    glob = float(np.median(sig[good])) if good.any() else 1.0
    sig = np.where(good, sig, glob)
    sig = ndi.median_filter(sig, size=3, mode="nearest")
    full = ndi.zoom(sig, (h / th, w / tw), order=1, mode="nearest")
    return np.maximum(full[:h, :w], 0.5 * glob).astype(np.float32)


def build_stack(paths: Sequence[str | Path], times: Sequence[datetime], inst: Instrument, rsun_arcsec: float,
                p: DetectParams) -> FrameStack:
    """Load frames (already sorted by time) and build the calibrated stack."""
    if len(paths) != len(times):
        raise ValueError("paths and times differ in length")
    if len(paths) < p.min_frames:
        raise ValueError(f"need at least {p.min_frames} frames, got {len(paths)}")
    rgbs_for_marker = []
    frames = []
    pick = set(np.linspace(0, len(paths) - 1, min(5, len(paths))).round().astype(int).tolist())
    for i, path in enumerate(paths):
        rgb = load_rgb(path)
        if rgb.shape[0] != inst.size or rgb.shape[1] != inst.size:
            raise ValueError(f"{path}: expected {inst.size}px frame, got {rgb.shape[:2]}")
        if i in pick:
            rgbs_for_marker.append(rgb)
        frames.append(to_intensity(rgb))
    marker = find_sun_marker(np.median(np.stack(rgbs_for_marker), axis=0), rsun_arcsec / inst.plate_scale)
    return stack_from_arrays(np.stack(frames).astype(np.float32), times, [Path(x).name for x in paths], inst,
                             rsun_arcsec, p, (marker[0], marker[1]) if marker else None)


def stack_from_arrays(data: np.ndarray, times: Sequence[datetime], names: Sequence[str], inst: Instrument,
                      rsun_arcsec: float, p: DetectParams, sun_center: tuple[float, float] | None = None) -> FrameStack:
    """Background model, masks and SNR maps for an (n, H, W) intensity cube.
    Separate from file loading so tests and the injection harness can feed
    synthetic or modified frames."""
    median = np.median(data, axis=0)
    expected_r = rsun_arcsec / inst.plate_scale
    src = "marker" if sun_center is not None else "default"
    sun_center = sun_center or inst.sun_center

    fov = build_fov_mask(data, median, inst, sun_center, expected_r, p)
    missing = find_missing(data, median, fov, p)

    n = data.shape[0]
    snr = np.zeros(data.shape, dtype=np.float16)
    hp = np.zeros(data.shape, dtype=np.float32)
    noise = np.zeros((n,) + noise_grid_shape(data.shape[1:], p.noise_tile), dtype=np.float32)
    quality = np.ones(n, dtype=np.float32)
    fov_area = max(int(fov.sum()), 1)
    for k in range(n):
        valid = fov & ~missing[k]
        res = np.where(valid, data[k] - median, 0.0).astype(np.float32)
        wide = ndi.gaussian_filter(res, p.bg_sigma)
        hp[k] = res - wide
        m = ndi.gaussian_filter(res, p.psf_sigma) - wide
        sig = noise_map(m, valid, p.noise_tile)
        noise[k] = sig[:: p.noise_tile, :: p.noise_tile]
        snr[k] = np.clip(np.where(valid, m / sig, 0.0), -300, 300).astype(np.float16)
        quality[k] = 1.0 - min(1.0, 2.0 * float(missing[k].sum()) / fov_area)

    hours = np.array([(t - times[0]).total_seconds() / 3600.0 for t in times])
    return FrameStack(inst, list(times), list(names), hours, data, median, fov, missing,
                      sun_center, src, expected_r, snr, hp, quality, {"noise_grid": noise})


def noise_grid_shape(shape: tuple[int, int], tile: int) -> tuple[int, int]:
    return (len(range(0, shape[0], tile)), len(range(0, shape[1], tile)))
