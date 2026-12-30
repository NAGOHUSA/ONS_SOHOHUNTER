"""Stacked search along *any* path the Sun's gravity allows (CCOR-2, full resolution).

``fieldsearch`` follows the known comet families. This search knows none: from every pixel it tries every sky
speed up to the speed of a body falling from far away (``escape_speed`` at that distance from the Sun), in every
direction that leads inwards, with the curvature gravity gives such a body. Seen on the sky, a comet ``rho`` solar
radii from the Sun and behind or in front of it is further away than ``rho``: its pull is then weaker, and so is its
top speed. A path at a share ``q`` of the top speed can only have between ``q**6`` and 1 of the full pull, so one
middle value will do over a few hours.

Billions of paths are tried instead of millions, so luck reaches higher sums and the bar is higher than for a known
family. The same search with every path flown outwards shows how high in this very window. Only the newest hours are
searched: the runs before had the older ones.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .config import StackSearchParams
from .fieldsearch import _tile, full_cube
from .preprocess import FrameStack
<<<<<<< HEAD
from .stacksearch import StackHit, _clean_cube, _distinct, _streakiness
=======
from .stacksearch import StackHit, _clean_cube, _distinct, _streakiness, without_specks
>>>>>>> claude/any-path-ccor1

GM = 5.104                      # solar radii cubed per hour squared


<<<<<<< HEAD
def remove_stars(cube: np.ndarray, wt: np.ndarray, hours: np.ndarray, drift: tuple[float, float], mask_at: float = 1.5) -> None:
    """Take the star field out of ``cube``, in place. Stars all drift alike (``drift``, cube pixels per hour), so the
    frames lined up on the stars show even those far too faint for one frame. Each frame loses the average of the
    *others* at its own place; where a star is bright (``mask_at`` sigma on average) the pixel no longer counts."""
    n = len(hours)
    t = hours - hours.mean()
    total, count = np.zeros(cube.shape[1:], np.float32), np.zeros(cube.shape[1:], np.float32)

    def to_stars(a, k, sign):
        return ndi.shift(a, (sign * -drift[1] * t[k], sign * -drift[0] * t[k]), order=1, mode="constant", cval=0.0)
=======
def star_path(paths, cam) -> np.ndarray | None:
    """Where the star field stands in each frame, (n, 2) pipeline pixels from its mean place, from the satellite
    positions in the frame headers. CCOR-1 circles the Earth once a day: seen from there the Sun sways 60 arcsec
    against the stars, and their drift changes between about 3.4 and 4.4 px/h. ``None`` without the headers."""
    from .sources.ccor_swpc import load_sidecar
    obs = [(load_sidecar(q) or {}).get("observer_hae_au") for q in paths]
    if not all(obs):
        return None
    to_sun = -np.array(obs, float)
    lon, lat = np.unwrap(np.arctan2(to_sun[:, 1], to_sun[:, 0])), np.arcsin(to_sun[:, 2] / np.linalg.norm(to_sun, axis=1))
    x, y = cam.offsets_to_pixel(-(lon - lon.mean()), -(lat - lat.mean()))
    return np.column_stack([x - np.mean(x), y - np.mean(y)])


def remove_stars(cube: np.ndarray, wt: np.ndarray, hours: np.ndarray, drift: tuple[float, float], mask_at: float = 1.5,
                 path: np.ndarray | None = None) -> None:
    """Take the star field out of ``cube``, in place. Stars all drift alike (``drift``, cube pixels per hour, or ``path``,
    cube pixels for every frame), so the
    frames lined up on the stars show even those far too faint for one frame. Each frame loses the average of the
    *others* at its own place; where a star is bright (``mask_at`` sigma on average) the pixel no longer counts."""
    n = len(hours)
    if path is None:
        path = (hours - hours.mean())[:, None] * np.array(drift, float)[None, :]
    total, count = np.zeros(cube.shape[1:], np.float32), np.zeros(cube.shape[1:], np.float32)

    def to_stars(a, k, sign):
        return ndi.shift(a, (sign * -path[k, 1], sign * -path[k, 0]), order=1, mode="constant", cval=0.0)
>>>>>>> claude/any-path-ccor1

    lined = []
    for k in range(n):
        c, u = to_stars(np.clip(cube[k], -3, 6), k, 1), to_stars(wt[k], k, 1)
        total += c
        count += u
        lined.append((c.astype(np.float16), u.astype(np.float16)))
    for k in range(n):
        c, u = lined[k]
        rest = count - u
        star = np.where(rest >= 0.3 * n, (total - c) / np.maximum(rest, 1.0), 0.0).astype(np.float32)
        star = to_stars(star, k, -1)
        hit = star > mask_at
        cube[k] -= star
        cube[k][(wt[k] == 0) | hit] = 0.0
        wt[k][hit] = 0.0


def star_free_sky(stack: FrameStack, paths, cam, sun, drift: tuple[float, float], p: StackSearchParams, dets=None, clutter=None):
<<<<<<< HEAD
    """``(cube, wt, origin)`` of the whole picture at full resolution without its stars, or ``None``."""
=======
    """``(cube, wt, specks, origin)`` of the whole picture at full resolution without its stars, or ``None``."""
>>>>>>> claude/any-path-ccor1
    if not paths:
        return None
    _, wt = _clean_cube(stack, dets, clutter, p)
    h, w = stack.fov.shape
    yy, xx = np.mgrid[0:h, 0:w]
    wt[:, cam.radius_rsun(xx, yy, sun.rsun_arcsec) < stack.instrument.inner_rsun + p.inner_margin_rsun] = 0.0
    top = stack.instrument.pad_top
    full = full_cube(stack, paths, wt, (0, top, w, top + stack.instrument.native[1]), p)
    if full is None:
        return None
<<<<<<< HEAD
    remove_stars(*full, stack.hours, (2.0 * drift[0], 2.0 * drift[1]))
=======
    sway = star_path(paths, cam) if p.star_sway else None
    remove_stars(full[0], full[1], stack.hours, (2.0 * drift[0], 2.0 * drift[1]), path=None if sway is None else 2.0 * sway)
>>>>>>> claude/any-path-ccor1
    return (*full, (0, top))


def velocities(rel: np.ndarray, scale: float, step: float, v_min: float, drift: tuple[float, float], cone_deg: float):
    """Trial velocities (px/h) and accelerations (px/h2) at ``rel`` (px from the Sun, ``scale`` px per solar radius)."""
    d = max(float(np.hypot(*rel)), 1.0)
    rho, inward = d / scale, -rel / d
    top = math.sqrt(2 * GM / rho) * scale
    a = np.arange(-math.ceil(top / step), math.ceil(top / step) + 1) * step
    v = np.array([(x, y) for x in a for y in a])
    s = np.hypot(v[:, 0], v[:, 1])
    ok = (s <= top * 1.03) & (s >= v_min) & (v @ inward >= math.cos(math.radians(cone_deg)) * s)
    ok &= np.hypot(v[:, 0] - drift[0], v[:, 1] - drift[1]) > 0.35 * v_min          # leftovers of stars
    v, s = v[ok], s[ok]
    pull = GM / rho ** 2 * scale * (1 + np.minimum(s / top, 1.0) ** 6) / 2
    return v, pull[:, None] * inward[None, :]


def freefall_search(cube: np.ndarray, wt: np.ndarray, stack: FrameStack, origin: tuple[float, float], sun: tuple[float, float],
<<<<<<< HEAD
                    rsun_px: float, drift: tuple[float, float], p: StackSearchParams) -> dict[str, Any]:
=======
                    rsun_px: float, drift: tuple[float, float], p: StackSearchParams,
                    specks: np.ndarray | None = None) -> dict[str, Any]:
>>>>>>> claude/any-path-ccor1
    """``cube``/``wt`` from ``star_free_sky`` for a box starting at ``origin`` (pipeline pixels). ``p.any_mask`` is blanked in them."""
    k, off = 2.0, 0.5
    n, h, w = cube.shape
    size, span = int(p.any_tile_px), p.any_span_h
    c = np.array([(sun[0] - origin[0]) * k + off, (sun[1] - origin[1]) * k + off])
    tc = float(stack.hours[-1]) - span / 2
    ks = np.nonzero(stack.hours >= stack.hours[-1] - span - 0.02)[0]
    res: dict[bool, list[StackHit]] = {False: [], True: []}
    info = {"hits": [], "control": [], "threshold": p.any_min_sigma, "paths": 0}
    if len(ks) < p.min_frames:
        return info
    dt = stack.hours[ks] - tc
    late = (dt > 0).astype(np.int64)
    for x0, y0, x1, y1 in p.any_mask:
        box = np.s_[ks[0]:, max(int((y0 - origin[1]) * k), 0):max(int((y1 - origin[1]) * k), 0), max(int((x0 - origin[0]) * k), 0):max(int((x1 - origin[0]) * k), 0)]
        cube[box] = 0.0
        wt[box] = 0.0
    fov = wt[ks].sum(axis=0) >= p.min_frames
    jobs = []
    for y0 in range(0, h, size):
        for x0 in range(0, w, size):
            if fov[y0:y0 + size, x0:x0 + size].any():
                v, a = velocities(np.array([x0 + size / 2, y0 + size / 2]) - c, rsun_px * k, p.any_step * k, p.any_min_speed * k,
                                  (drift[0] * k, drift[1] * k), p.any_cone_deg)
                if len(v):
                    jobs += [(x0, y0, v, a, False), (x0, y0, v, a, True)]
                    info["paths"] += len(v) * size * size

    def run(job):
        x0, y0, v, a, out = job
        sg = -1.0 if out else 1.0                       # outwards: same places and curves, flown the other way
        xs = np.rint(sg * v[:, :1] * dt + 0.5 * a[:, :1] * dt ** 2).astype(np.int64) + x0
        ys = np.rint(sg * v[:, 1:] * dt + 0.5 * a[:, 1:] * dt ** 2).astype(np.int64) + y0
        best, which, sample = _tile(cube, wt, ks, xs, ys, late, size, p.min_frames)
        found = []
        if sample.size < 200:
            return found
        mid = float(np.median(sample))
        best = (best - max(mid, 0.0)) / max(1.0, 1.4826 * float(np.median(np.abs(sample - mid))))
        for _ in range(4):
            y, x = divmod(int(best.argmax()), size)
            if best[y, x] < p.any_keep_sigma:
                break
            m = int(which[y, x])
            found.append((float(best[y, x]), x0 + x, y0 + y, sg * v[m], a[m], out))
            best[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5] = 0.0
        return found

    with ThreadPoolExecutor(int(os.environ.get("HUNTER_THREADS", os.cpu_count() or 1))) as pool:
        rows = [r for found in pool.map(run, jobs) for r in found]
    allt = stack.hours - tc
    for s, x, y, v, a, out in sorted(rows, key=lambda r: -r[0])[:400]:
        px, py = x + v[0] * allt + 0.5 * a[0] * allt ** 2, y + v[1] * allt + 0.5 * a[1] * allt ** 2
        xi, yi = np.rint(px).astype(int), np.rint(py).astype(int)
        f = np.array([i for i in ks if 0 <= xi[i] < w and 0 <= yi[i] < h and wt[i, yi[i], xi[i]] > 0])
        if len(f) < p.min_frames:
            continue
<<<<<<< HEAD
=======
        if specks is not None:
            s, keep = without_specks(s, cube[f, yi[f], xi[f]], specks[f, yi[f], xi[f]], p)
            if s < p.any_keep_sigma:
                continue
            f = f[keep]
>>>>>>> claude/any-path-ccor1
        vals = cube[f, yi[f], xi[f]]
        pos = float((vals > 0).mean())
        if pos < p.min_positive:
            continue
        streak = _streakiness(cube, wt, px, py, f)
        if streak > p.any_max_streak:
            continue
        X, Y = (px - off) / k + origin[0], (py - off) / k + origin[1]
        half = allt[f] > 0
        parts = tuple(float(vals[q].sum() / math.sqrt(max(q.sum(), 1))) for q in (~half, half))
        res[out].append(StackHit(s, s, X, Y, f, float(v[0]) / k, float(v[1]) / k, "", float("nan"), parts, pos, streak, group="", free=True))
    info["hits"] = _distinct(res[False])
    info["control"] = [round(q.s, 2) for q in _distinct(res[True])[:5]]
    info["threshold"] = round(max(p.any_min_sigma, (info["control"][0] if info["control"] else 0.0) + p.control_margin), 2)
    return info


def same(a: StackHit, b: StackHit, tol_px: float = 8.0) -> bool:
    f = np.intersect1d(a.frames, b.frames)
    return len(f) >= 3 and float(np.median(np.hypot(a.x[f] - b.x[f], a.y[f] - b.y[f]))) <= tol_px


def add_leads(found: list[StackHit], free: dict[str, Any], p: StackSearchParams) -> list[StackHit]:
    """Leads of this search that the family search does not already have."""
    good = [h for h in free["hits"] if h.s >= free["threshold"]]
    return [h for h in good if not any(same(h, f) for f in found)][: p.max_leads]
