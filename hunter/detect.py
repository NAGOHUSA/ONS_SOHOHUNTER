"""Per-frame point-source extraction on the matched-filter SNR maps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .config import DetectParams
from .preprocess import FrameStack


@dataclass
class Detections:
    """Detections of one frame (parallel arrays)."""
    x: np.ndarray
    y: np.ndarray
    snr: np.ndarray
    flux: np.ndarray
    elong: np.ndarray
    conc: np.ndarray                     # flux in the central 3x3 / flux in 5x5 (1 = perfectly compact)
    sidereal: np.ndarray | None = None   # filled by drift.tag_sidereal

    def __len__(self) -> int:
        return int(self.x.size)

    @property
    def xy(self) -> np.ndarray:
        return np.column_stack([self.x, self.y]) if self.x.size else np.zeros((0, 2))

    def subset(self, mask: np.ndarray) -> "Detections":
        return Detections(self.x[mask], self.y[mask], self.snr[mask], self.flux[mask], self.elong[mask],
                          self.conc[mask], None if self.sidereal is None else self.sidereal[mask])


_OFF = np.arange(-2, 3)
_DX, _DY = np.meshgrid(_OFF, _OFF)


def measure_peaks(hp: np.ndarray, ys: np.ndarray, xs: np.ndarray):
    """Sub-pixel centroid, flux, elongation and concentration from the 5x5 neighbourhood.

    The centroid is the intensity-weighted mean of the positive residual.
    Elongation is the axis ratio from second moments: a star/comet nucleus
    is ~round at LASCO sampling, a cosmic-ray streak is not."""
    if ys.size == 0:
        z = np.zeros(0)
        return z, z, z, z, z
    patch = hp[ys[:, None, None] + _DY[None], xs[:, None, None] + _DX[None]]
    w = np.clip(patch, 0.0, None)
    flux = w.sum(axis=(1, 2))
    flux_safe = np.maximum(flux, 1e-6)
    cx = (w * _DX).sum(axis=(1, 2)) / flux_safe
    cy = (w * _DY).sum(axis=(1, 2)) / flux_safe
    mxx = (w * (_DX - cx[:, None, None]) ** 2).sum(axis=(1, 2)) / flux_safe
    myy = (w * (_DY - cy[:, None, None]) ** 2).sum(axis=(1, 2)) / flux_safe
    mxy = (w * (_DX - cx[:, None, None]) * (_DY - cy[:, None, None])).sum(axis=(1, 2)) / flux_safe
    tr, det = mxx + myy, mxx * myy - mxy ** 2
    disc = np.sqrt(np.maximum(tr * tr / 4.0 - det, 0.0))
    l1, l2 = tr / 2.0 + disc, np.maximum(tr / 2.0 - disc, 0.05)
    conc = w[:, 1:4, 1:4].sum(axis=(1, 2)) / flux_safe
    return xs + cx, ys + cy, flux, np.sqrt(l1 / l2), conc


def detect_frame(stack: FrameStack, k: int, p: DetectParams) -> Detections:
    S = stack.snr[k].astype(np.float32)
    valid = stack.valid(k)
    peaks = (S >= p.k_detect) & valid & (S == ndi.maximum_filter(S, size=5, mode="constant"))
    ys, xs = np.nonzero(peaks)
    h, w = S.shape
    inb = (ys >= 2) & (ys < h - 2) & (xs >= 2) & (xs < w - 2)
    ys, xs = ys[inb], xs[inb]
    if ys.size > p.max_per_frame:
        keep = np.argsort(-S[ys, xs])[: p.max_per_frame]
        ys, xs = ys[keep], xs[keep]
    x, y, flux, elong, conc = measure_peaks(stack.highpass[k], ys, xs)
    return Detections(x.astype(np.float64), y.astype(np.float64), S[ys, xs].astype(np.float64),
                      flux.astype(np.float64), elong.astype(np.float64), conc.astype(np.float64))


def detect_all(stack: FrameStack, p: DetectParams) -> list[Detections]:
    dets = [detect_frame(stack, k, p) for k in range(stack.n)]
    # A frame with far more peaks than its neighbours is a particle storm or
    # a badly compressed frame: trust it less.
    counts = np.array([len(d) for d in dets], dtype=float)
    med = max(float(np.median(counts)), 1.0)
    for k, c in enumerate(counts):
        if c > 1.6 * med:
            stack.quality[k] *= med / c * 1.6
    stack.extra["det_counts"] = counts.astype(int).tolist()
    return dets
