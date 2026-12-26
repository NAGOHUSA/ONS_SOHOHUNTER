"""Frame decoding and Sun-centre calibration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: str | Path) -> np.ndarray:
    """An image file as float32 RGB, or a reduced CCOR frame (``.npz``, see
    sources/ccor_swpc.py) as a float32 2-D intensity array."""
    if str(path).endswith(".npz"):
        with np.load(path) as z:
            return z["img"].astype(np.float32)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def load_full(path: str | Path) -> np.ndarray | None:
    """The full-resolution copy stored in a reduced CCOR frame, if there is one."""
    if not str(path).endswith(".npz"):
        return None
    with np.load(path) as z:
        return z["full"].astype(np.float32) if "full" in z.files else None


def to_intensity(rgb: np.ndarray) -> np.ndarray:
    """The public LASCO JPEGs are colour-mapped (C2 orange, C3 blue). Both
    colour tables are monotonic in R+G+B, so the channel mean recovers a
    usable brightness scale. Grayscale inputs pass through unchanged."""
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    return rgb.sum(axis=2, dtype=np.float32) / 3.0


def load_intensity(path: str | Path) -> np.ndarray:
    return to_intensity(load_rgb(path))


def pad_square(img: np.ndarray, size: int, pad_top: int) -> np.ndarray:
    """Put a product that is shorter than ``size`` rows (CCOR: 1024x960) on a
    ``size`` x ``size`` canvas, ``pad_top`` blank rows above it. Square frames
    pass through. Everything downstream (viewer, cut-outs, corridors) can then
    assume one frame shape; only Sungrazer report coordinates need the offset
    taken back out (``Instrument.to_report_xy``)."""
    h, w = img.shape[:2]
    if h == size and w == size:
        return img
    if w != size or h + pad_top > size:
        raise ValueError(f"expected a {size}px-wide frame at most {size - pad_top}px tall, got {w}x{h}")
    out = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    out[pad_top:pad_top + h] = img
    return out


def find_sun_marker(rgb: np.ndarray, expected_r_px: float, search_px: int = 60,
                    white_min: float = 170.0) -> tuple[float, float, float] | None:
    """Locate the white circle drawn on LASCO JPEGs at the solar limb.

    Returns ``(cx, cy, r)`` or ``None``. A coarse vote over candidate centres
    (pixels at the expected radius) is followed by an algebraic circle fit on
    the inliers, so stray white stars or text cannot drag the answer.
    """
    h, w = rgb.shape[:2]
    cx0, cy0 = (w - 1) / 2.0, (h - 1) / 2.0
    white = rgb.min(axis=2) > white_min if rgb.ndim == 3 else rgb > white_min
    ys, xs = np.nonzero(white)
    near = np.hypot(xs - cx0, ys - cy0) < search_px + expected_r_px * 1.5
    xs, ys = xs[near].astype(np.float64), ys[near].astype(np.float64)
    if xs.size < 40:
        return None
    best, best_c = -1, (cx0, cy0)
    for step, span in ((3.0, float(search_px)), (1.0, 4.0)):
        gx = np.arange(best_c[0] - span, best_c[0] + span + 0.1, step)
        gy = np.arange(best_c[1] - span, best_c[1] + span + 0.1, step)
        for cy in gy:
            r = np.hypot(xs[None, :] - gx[:, None], ys[None, :] - cy)
            votes = (np.abs(r - expected_r_px) < max(2.0, 0.12 * expected_r_px)).sum(axis=1)
            k = int(votes.argmax())
            if votes[k] > best:
                best, best_c = int(votes[k]), (float(gx[k]), float(cy))
    cx, cy = best_c
    r_fit = expected_r_px
    for _ in range(5):
        r = np.hypot(xs - cx, ys - cy)
        inl = np.abs(r - r_fit) < max(2.5, 0.12 * expected_r_px)
        if inl.sum() < 30:
            return None
        A = np.c_[2 * xs[inl], 2 * ys[inl], np.ones(int(inl.sum()))]
        sol, *_ = np.linalg.lstsq(A, xs[inl] ** 2 + ys[inl] ** 2, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        r_fit = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-6)))
    # a full ring covers ~2*pi*r pixels per pixel of line width
    if inl.sum() < 0.5 * 2 * np.pi * r_fit or abs(r_fit - expected_r_px) > 0.25 * expected_r_px:
        return None
    return cx, cy, r_fit
