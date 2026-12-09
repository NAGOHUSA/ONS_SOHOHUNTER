"""Persistent clutter: places that keep producing detections for the whole
window (the C3 pylon edge, narrow streamer rays in C2, occulter diffraction).

A real moving object raises the detection count of a small sky cell for a
short time only. Clutter raises it in *every* part of the window. So a cell
is masked only if it is over-dense in each third of the window on its own;
a comet, however slow, cannot do that.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .detect import Detections


def busy_mask(pool: list[Detections], shape: tuple[int, int], cell: int = 8, parts: int = 3,
              min_frame_frac: float = 0.30) -> np.ndarray:
    """Boolean (H, W) mask of persistently over-dense sky.

    Occupancy is counted per frame on ``cell``-pixel bins, box-summed to
    2*cell windows at ``cell`` stride so structures on a bin edge are caught.
    """
    h, w = shape
    gh, gw = h // cell, w // cell
    n = len(pool)
    if n < 3 * parts:
        return np.zeros(shape, dtype=bool)
    occ = np.zeros((n, gh, gw), dtype=bool)
    for k, d in enumerate(pool):
        if len(d):
            gy = np.clip((d.y // cell).astype(int), 0, gh - 1)
            gx = np.clip((d.x // cell).astype(int), 0, gw - 1)
            occ[k, gy, gx] = True
    # 2x2 box: any detection in the 2*cell window
    win = occ | np.roll(occ, -1, axis=1) | np.roll(occ, -1, axis=2) | np.roll(np.roll(occ, -1, axis=1), -1, axis=2)
    busy = np.ones((gh, gw), dtype=bool)
    for idx in np.array_split(np.arange(n), parts):
        frac = win[idx].mean(axis=0)
        base = float(np.median(frac[frac > 0])) if (frac > 0).any() else 0.0
        busy &= frac >= max(min_frame_frac, 3.0 * base)
    # a window covers bins (i, j)..(i+1, j+1)
    grid = busy | np.roll(busy, 1, axis=0) | np.roll(busy, 1, axis=1) | np.roll(np.roll(busy, 1, axis=0), 1, axis=1)
    return np.kron(grid, np.ones((cell, cell), dtype=bool))[:h, :w] if grid.any() else np.zeros(shape, dtype=bool)


def apply_mask(pool: list[Detections], mask: np.ndarray) -> list[Detections]:
    out = []
    h, w = mask.shape
    for d in pool:
        if len(d) == 0:
            out.append(d)
            continue
        yi = np.clip(np.round(d.y).astype(int), 0, h - 1)
        xi = np.clip(np.round(d.x).astype(int), 0, w - 1)
        out.append(d.subset(~mask[yi, xi]))
    return out
