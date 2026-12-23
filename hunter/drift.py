"""Background-star handling.

Stars are by far the most numerous *real* moving point sources in a
coronagraph frame. They all share one velocity vector (the Sun's motion
along the ecliptic, mirrored), so they can be measured and removed
kinematically, with no star catalogue and no assumption about image roll.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .config import DriftParams
from .detect import Detections


@dataclass
class DriftResult:
    vx: float
    vy: float
    n_pairs: int
    significance: float      # peak / background of the velocity histogram
    measured: bool           # False => fell back to the model value
    expected: tuple[float, float]

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    @property
    def roll_deg(self) -> float:
        """Image roll implied by the drift direction (0 = ecliptic north up)."""
        return float(np.degrees(np.arctan2(-self.vy, self.vx)))


def estimate_drift(dets: list[Detections], hours: np.ndarray, expected: tuple[float, float],
                   p: DriftParams, oriented: bool = False) -> DriftResult:
    """Mode of the pairwise velocity distribution of bright detections.

    ``oriented``: the frame header gives the roll, so the direction of ``expected`` can be trusted too and
    only motion near that vector counts. Otherwise lines of bad pixels can win: on 2026-12-22 a CCOR-1
    re-pointing gave a "drift" at right angles to the real one, and the stars were listed as comets."""
    v_exp = float(np.hypot(*expected))
    fallback = DriftResult(expected[0], expected[1], 0, 0.0, False, expected)
    if v_exp <= 0 or len(dets) < 3:
        return fallback
    lag_h = p.target_shift_px / v_exp
    samples = []
    dts = []
    bright = [d.subset(d.snr >= p.min_snr) for d in dets]
    for i in range(len(dets)):
        if len(bright[i]) == 0:
            continue
        dt_all = hours - hours[i]
        cand = np.nonzero((dt_all > 0.5 * lag_h) & (dt_all < 2.0 * lag_h))[0]
        if cand.size == 0:
            continue
        j = int(cand[np.argmin(np.abs(dt_all[cand] - lag_h))])
        if len(bright[j]) == 0:
            continue
        dt = float(dt_all[j])
        tree = cKDTree(bright[j].xy)
        radius = 1.8 * v_exp * dt + 2.0
        for a, nb in enumerate(tree.query_ball_point(bright[i].xy, r=radius)):
            if nb:
                d = bright[j].xy[nb] - bright[i].xy[a]
                samples.append(d / dt)
                dts.append(dt)
    if not samples:
        return fallback
    v = np.vstack(samples)
    binw = max(0.2, 0.8 / float(np.median(dts)))
    lim = 2.0 * v_exp + 2.0
    edges = np.arange(-lim, lim + binw, binw)
    H, _, _ = np.histogram2d(v[:, 0], v[:, 1], bins=[edges, edges])
    H = H + np.roll(H, 1, 0) + np.roll(H, 1, 1) + np.roll(np.roll(H, 1, 0), 1, 1)   # 2x2 box: no bin-edge splitting
    # Look for the mode only at speeds stars can have. Slowly evolving coronal structure (a bright
    # streamer) yields many near-zero-velocity pairs that would otherwise win and void the measurement.
    gx, gy = np.meshgrid(edges[:-1], edges[:-1], indexing="ij")
    speed = np.hypot(gx, gy)
    band = (speed >= 0.5 * v_exp) & (speed <= 1.6 * v_exp)
    if oriented:
        band &= np.hypot(gx - expected[0], gy - expected[1]) <= 0.25 * v_exp + binw
    ix, iy = np.unravel_index(int(np.where(band, H, -1.0).argmax()), H.shape)
    peak = float(H[ix, iy])
    bg = float(np.median(H[H > 0])) if (H > 0).any() else 0.0
    c = np.array([edges[ix], edges[iy]])           # centre of the 2x2 box
    sel = np.hypot(v[:, 0] - c[0], v[:, 1] - c[1]) <= 1.5 * binw
    if sel.sum() < 12 or peak < 5.0 * max(bg, 1.0):
        return fallback
    vx, vy = np.median(v[sel], axis=0)
    if oriented and np.hypot(vx - expected[0], vy - expected[1]) > 0.35 * v_exp:
        return fallback
    # reject a mode that is nowhere near any plausible sidereal rate
    if not (0.5 * v_exp <= np.hypot(vx, vy) <= 1.6 * v_exp):
        return fallback
    return DriftResult(float(vx), float(vy), int(sel.sum()), peak / max(bg, 1.0), True, expected)


def tag_sidereal(dets: list[Detections], hours: np.ndarray, drift: DriftResult, p: DriftParams,
                 shape: tuple[int, int]) -> None:
    """Mark detections that reappear along the star-drift vector in other
    frames. Sets ``Detections.sidereal`` in place."""
    n = len(dets)
    trees = [cKDTree(d.xy) if len(d) else None for d in dets]
    h, w = shape
    v = np.array([drift.vx, drift.vy])
    for i in range(n):
        d = dets[i]
        if len(d) == 0:
            d.sidereal = np.zeros(0, dtype=bool)
            continue
        support = np.zeros(len(d), dtype=int)
        checked = np.zeros(len(d), dtype=int)
        for j in range(max(0, i - p.reach_frames), min(n, i + p.reach_frames + 1)):
            if j == i or trees[j] is None:
                continue
            dt = hours[j] - hours[i]
            pred = d.xy + v * dt
            inside = (pred[:, 0] >= 0) & (pred[:, 0] < w) & (pred[:, 1] >= 0) & (pred[:, 1] < h)
            tol = p.tol_px + 0.03 * abs(dt) * drift.speed
            dist, _ = trees[j].query(pred, distance_upper_bound=tol)
            support += np.isfinite(dist) & inside
            checked += inside
        need = np.where(checked >= 2 * p.min_support, p.min_support, np.maximum(2, p.min_support - 1))
        d.sidereal = support >= need
