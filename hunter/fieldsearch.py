"""Stacked search along a comet group's *velocity field* (C2, and CCOR-2 at full resolution).

``stacksearch`` follows a handful of catalogued orbits and reaches a few px
to either side of each. This search starts from the picture instead: the
field near a group's orbits is cut into tiles, the nearest orbit says how a
member at that spot moves (speed *and* curvature), and that motion, varied a
little, is tried from every pixel of the tile. Measured on the reports of
2026-11-26..12-25, real group comets move within +-5 px/h (C2) and +-1 px/h
(CCOR-2) of the nearest orbit's motion even 135 px away from it, so a comet
no longer has to lie on a catalogued path to be found.

Two more things make it reach fainter comets than ``stacksearch``:

* CCOR-2 is searched at the full 2048x1920 resolution. Faint comets there are
  smaller than one binned pixel: the comet of 2026-12-11 goes from 5.5 sigma
  (lost in the noise) binned to 9.6 sigma.
* The noise is measured pixel by pixel (``preprocess.temporal_noise``).

The safeguards are the same: the identical search with the motion reversed
shows what luck reaches in this window, the sum has to be a dot and not a
streak, and both halves of the time span have to carry signal.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numba
import numpy as np
from scipy import ndimage as ndi

from . import geometry as G
from .config import StackSearchParams
from .imaging import load_full
from .preprocess import FrameStack, noise_map, temporal_noise
from .stacksearch import StackHit, _clean_cube, _distinct, _streakiness, mark_specks, without_specks


class _Orbit:
    """One catalogued orbit, inbound part, in the pixels being searched."""

    def __init__(self, c: G.Corridor, k: float, x0: float, y0: float, off: float, step_h: float):
        o = np.argsort(c.tau_days)
        self.des, self.group = c.des, c.group
        self.tau = c.tau_days[o] * 24.0
        self.xy = (c.xy[o] - [x0, y0]) * k + off
        self.t = np.arange(self.tau[0], min(self.tau[-1], 0.0), step_h)
        self.x, self.y = np.interp(self.t, self.tau, self.xy[:, 0]), np.interp(self.t, self.tau, self.xy[:, 1])

    def nearest(self, x: float, y: float) -> tuple[float, float]:
        d = np.hypot(self.x - x, self.y - y)
        i = int(d.argmin())
        return float(d[i]), float(self.t[i])

    def shift(self, t0: float, dt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where a member that is at the orbit's ``t0`` point goes in ``dt`` hours, relative to that point."""
        t = t0 + dt
        out = []
        for i in (0, 1):
            v = np.interp(t, self.tau, self.xy[:, i])
            for end, nxt, beyond in ((0, 1, t < self.tau[0]), (-1, -2, t > self.tau[-1])):
                if beyond.any():
                    rate = (self.xy[nxt, i] - self.xy[end, i]) / (self.tau[nxt] - self.tau[end])
                    v = np.where(beyond, self.xy[end, i] + rate * (t - self.tau[end]), v)
            out.append(v - np.interp(t0, self.tau, self.xy[:, i]))
        return out[0], out[1]


def _tiles(orbits: Sequence[_Orbit], fov: np.ndarray, size: int, reach: float) -> list[tuple[int, int, _Orbit, float]]:
    out = []
    h, w = fov.shape
    for y0 in range(0, h, size):
        for x0 in range(0, w, size):
            if not fov[y0:y0 + size, x0:x0 + size].any():
                continue
            near = [(*o.nearest(x0 + size / 2, y0 + size / 2), o) for o in orbits]
            if near:
                d, t, o = min(near, key=lambda q: q[0])
                if d <= reach:
                    out.append((x0, y0, o, t))
    return out


@numba.njit(nogil=True, fastmath=True, cache=True)
def _tile(cube, wt, ks, xs, ys, late, size, min_frames):
    """For every start pixel of one tile: the best sum over all trial velocities, which one it was, and a sample
    of all sums (their scatter sizes the noise). ``xs``/``ys`` [velocity, frame] is the tile's corner in each frame."""
    n, h, w = cube.shape
    best = np.zeros((size, size), np.float32)
    which = np.zeros((size, size), np.int32)
    sample = np.empty((xs.shape[0] // 7 + 1) * (size * size // 5 + 1), np.float32)
    ns = 0
    acc, cnt = np.zeros((2, size, size), np.float32), np.zeros((2, size, size), np.float32)
    for m in range(xs.shape[0]):
        acc[:] = 0.0
        cnt[:] = 0.0
        for j in range(len(ks)):
            k, x, y, q = ks[j], xs[m, j], ys[m, j], late[j]
            c0, c1 = max(0, -x), min(size, w - x)
            if c1 <= c0:
                continue
            for r in range(max(0, -y), min(size, h - y)):       # row views, so that the compiler can vectorise
                a, b = acc[q, r, c0:c1], cnt[q, r, c0:c1]
                u, v = cube[k, y + r, x + c0:x + c1], wt[k, y + r, x + c0:x + c1]
                for c in range(c1 - c0):
                    a[c] += u[c]
                for c in range(c1 - c0):
                    b[c] += v[c]
        i = 0
        for r in range(size):
            a0, a1, n0, n1, top = acc[0, r], acc[1, r], cnt[0, r], cnt[1, r], best[r]
            for c in range(size):
                total = n0[c] + n1[c]
                s = a0[c] + a1[c]
                if total < min_frames:
                    continue
                i += 1
                if m % 7 == 0 and i % 5 == 0:
                    sample[ns] = s / math.sqrt(total)
                    ns += 1
                if s > 0.0 and s * s > top[c] * top[c] * total and a0[c] >= 1.2 * math.sqrt(n0[c]) and a1[c] >= 1.2 * math.sqrt(n1[c]):
                    top[c] = s / math.sqrt(total)
                    which[r, c] = m
    return best, which, sample[:ns]


def _scan(cube: np.ndarray, wt: np.ndarray, hours: np.ndarray, tiles, size: int, span: float, dv_max: float, dv_step: float,
          min_frames: int, keep: float, reverse: bool) -> list[tuple]:
    """Best sums per tile: (sigma, x, y, orbit, t0, dvx, dvy, t_centre, span)."""
    n, h, w = cube.shape
    dv = np.arange(-dv_max, dv_max + 1e-9, dv_step)
    first, last = hours[0] + span / 2, max(hours[-1] - span / 2, hours[0] + span / 2)
    # the newest stretch always gets its own turn: that is where a comet nobody has seen yet is
    centres = np.unique(np.append(np.arange(first, last, span / 3), last))
    vel = np.array([(a, b) for a in dv for b in dv])
    jobs, out = [], []
    for tc in centres:
        ks = np.nonzero(np.abs(hours - tc) <= span / 2 + 1e-6)[0]
        if len(ks) < min_frames:
            continue
        dt = hours[ks] - tc
        late = (dt > 0).astype(np.int64)
        for tx, ty, orb, t0 in tiles:
            dx, dy = orb.shift(t0, -dt if reverse else dt)
            jobs.append((tx, ty, orb, t0, ks, late, np.rint(dx[None, :] + vel[:, :1] * dt[None, :]).astype(np.int64) + tx,
                         np.rint(dy[None, :] + vel[:, 1:] * dt[None, :]).astype(np.int64) + ty, float(tc)))

    def run(job):
        return job, _tile(cube, wt, job[4], job[6], job[7], job[5], size, min_frames)

    with ThreadPoolExecutor(int(os.environ.get("HUNTER_THREADS", os.cpu_count() or 1))) as pool:
        for (tx, ty, orb, t0, _, _, _, _, tc), (best, which, v) in pool.map(run, jobs):
            if v.size < 200:
                continue
            # correlated residue (streamers, stray light) makes sums scatter by more than 1: use the scatter seen here
            mid = float(np.median(v))
            best = (best - max(mid, 0.0)) / max(1.0, 1.4826 * float(np.median(np.abs(v - mid))))
            for _ in range(3):
                y, x = divmod(int(best.argmax()), size)
                if best[y, x] < keep:
                    break
                vx, vy = vel[int(which[y, x])]
                out.append((float(best[y, x]), tx + x, ty + y, orb, t0, float(vx), float(vy), tc, span))
                best[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5] = 0.0
    return out


def full_cube(stack: FrameStack, paths: Sequence[Path], usable: np.ndarray, box: tuple[int, int, int, int],
              p: StackSearchParams) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Significance cube, weights and specks at the camera's own resolution for ``box`` (x0, y0,
    x1, y1 in pipeline pixels), or ``None`` if a frame has no full-size copy
    (cached by an older version, local fixtures)."""
    x0, y0, x1, y1 = box
    pad = stack.instrument.pad_top
    a = np.zeros((stack.n, 2 * (y1 - y0), 2 * (x1 - x0)), np.float32)
    for k, path in enumerate(paths):
        f = load_full(path)
        if f is None:
            return None
        a[k] = f[2 * (y0 - pad):2 * (y1 - pad), 2 * x0:2 * x1]
    med = np.median(a, axis=0)
    wt = np.repeat(np.repeat(usable[:, y0:y1, x0:x1], 2, axis=1), 2, axis=2)
    sky = np.repeat(np.repeat((stack.fov & ~stack.missing)[:, y0:y1, x0:x1], 2, axis=1), 2, axis=2)
    for k in range(stack.n):
        r = np.where(sky[k], a[k] - med, 0.0).astype(np.float32)
        a[k] = ndi.gaussian_filter(r, p.psf_sigma) - ndi.gaussian_filter(r, p.bg_sigma)
    floor = temporal_noise(a, sky, 4.0)
    specks = np.zeros(a.shape, bool)
    for k in range(stack.n):
        a[k] /= np.maximum(noise_map(a[k], sky[k], 64), floor)
        specks[k] = mark_specks(a[k], p)
        np.clip(a[k], -p.clip, p.clip, out=a[k])
    a[wt == 0] = 0.0
    return a, wt, specks


def field_search(stack: FrameStack, corridors: Sequence[G.Corridor], cam: G.Camera, sun: G.SunState, p: StackSearchParams,
                 dets=None, clutter: np.ndarray | None = None, paths: Sequence[Path] | None = None,
                 sky: tuple | None = None) -> dict[str, Any] | None:
    """Same result as :func:`stacksearch.stacked_search`. ``None`` if the
    full-resolution frames it needs are not there. ``sky`` (from
    ``freefall.star_free_sky``) replaces the frames read here."""
    if sky is None:
<<<<<<< HEAD
        cube, wt = _clean_cube(stack, dets, clutter, p)
=======
        specks = np.zeros(stack.data.shape, bool)
        cube, wt = _clean_cube(stack, dets, clutter, p, specks=specks)
>>>>>>> claude/any-path-ccor1
        h, w = stack.fov.shape
        yy, xx = np.mgrid[0:h, 0:w]
        inner = cam.radius_rsun(xx, yy, sun.rsun_arcsec) < stack.instrument.inner_rsun + p.inner_margin_rsun
        cube[:, inner] = 0.0
        wt[:, inner] = 0.0
    raw: dict[bool, list] = {False: [], True: []}
    k, off, ox, oy = 1.0, 0.0, 0, 0
    if sky is not None:
<<<<<<< HEAD
        cube, wt, (ox, oy) = sky
=======
        cube, wt, specks, (ox, oy) = sky
>>>>>>> claude/any-path-ccor1
        k, off = 2.0, 0.5
    elif p.full_res:
        if not paths:
            return None
        near = np.zeros((h, w), bool)
        for c in corridors:
            if c.group in p.groups:
                for x, y in c.xy[c.tau_days < 0]:
                    near[max(int(y - p.reach_px), 0):int(max(y + p.reach_px, 0)), max(int(x - p.reach_px), 0):int(max(x + p.reach_px, 0))] = True
        near &= stack.fov
        if not near.any():
            return {"hits": [], "control": [], "threshold": p.min_sigma, "orbits": 0}
        ys, xs = np.nonzero(near)
        top, bottom = stack.instrument.pad_top, stack.instrument.pad_top + stack.instrument.native[1]
        margin = 40
        ox, oy = max(int(xs.min()) - margin, 0), max(int(ys.min()) - margin, top)
        box = (ox, oy, min(int(xs.max()) + margin, w), min(int(ys.max()) + margin, bottom))
        full = full_cube(stack, paths, wt, box, p)
        if full is None:
            return None
        cube, wt, specks = full
        k, off = 2.0, 0.5                       # centre of binned pixel q lies at 2q + 0.5
    fov = wt.any(axis=0)
    size = int(p.tile_px * k)
    n_orbits = 0
    for group in p.groups:
        orbits = [_Orbit(c, k, ox, oy, off, 0.05 if stack.instrument.plate_scale < 20 else 0.25)
                  for c in corridors if c.group == group and (c.tau_days < 0).sum() >= 3]
        n_orbits += len(orbits)
        tiles = _tiles(orbits, fov, size, p.reach_px * k)
        for reverse in (False, True):
            for span, dv_max in zip(p.spans_h, p.span_dv):
                raw[reverse] += _scan(cube, wt, stack.hours, tiles, size, span, dv_max * k, 2.0 * p.smear_px / span * k,
                                      p.min_frames, p.keep_sigma, reverse)
    res = {}
    for reverse, rows in raw.items():
        hits = []
        for s, x, y, orb, t0, dvx, dvy, tc, span in sorted(rows, key=lambda r: -r[0])[:300]:
            dt = stack.hours - tc
            sx, sy = orb.shift(t0, -dt if reverse else dt)
            px, py = x + sx + dvx * dt, y + sy + dvy * dt
            xi, yi = np.rint(px).astype(int), np.rint(py).astype(int)
            on = (np.abs(dt) <= span / 2 + 1e-6) & (xi >= 0) & (yi >= 0) & (xi < cube.shape[2]) & (yi < cube.shape[1])
            f = np.array([i for i in np.nonzero(on)[0] if wt[i, yi[i], xi[i]] > 0])
            if len(f) < p.min_frames:
                continue
            s, keep = without_specks(s, cube[f, yi[f], xi[f]], specks[f, yi[f], xi[f]], p)
            if s < p.keep_sigma:
                continue
            f = f[keep]
            vals = cube[f, yi[f], xi[f]]
            pos = float((vals > 0).mean())
            streak = _streakiness(cube, wt, px, py, f)
            if pos < p.min_positive or streak > p.max_streak:
                continue
            X, Y = (px - off) / k + ox, (py - off) / k + oy
            vx, vy = (float(np.polyfit(stack.hours[f], a[f], 1)[0]) for a in (X, Y))
            half = dt[f] > 0
            parts = tuple(float(vals[q].sum() / math.sqrt(max(q.sum(), 1))) for q in (~half, half))
            hit = StackHit(s, s, X, Y, f, vx, vy, orb.des, -(t0 + float(stack.hours[f[-1]] - tc)) / 24.0, parts, pos, streak,
                           group=orb.group, offset=(0.0, 0.0, dvx / k, dvy / k))
            hits.append(hit)
        res[reverse] = _distinct(hits)
    control = [round(c.s, 2) for c in res[True][:5]]
    threshold = max(p.min_sigma, min((control[0] if control else 0.0) + p.control_margin, p.max_threshold))
    return {"hits": res[False], "control": control, "threshold": round(threshold, 2), "orbits": n_orbits}
