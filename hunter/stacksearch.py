"""Stacked (shift-and-add) search for Kreutz comets too faint for single frames.

The normal detector needs a comet to stand out at ~5 sigma in individual
frames. Most comets people report from CCOR-2 are nearer 1 sigma per frame.
They can still be found by adding many frames *along the path the comet would
take*: signal grows with the number of frames, noise with its square root.

That path is not known in advance, so every plausible one is tried: the
projected orbits of catalogued Kreutz comets (``geometry.group_corridors``),
slid along in time-of-perihelion, shifted sideways by up to ``half`` px and
with the velocity varied by up to ``dv_max`` px/h. Millions of paths are
tried, so a high sum is expected by luck alone. Two things keep it honest:

* **Reversed-motion control.** The identical search is run with every path
  flown backwards (same places, same frames, same number of trials, motion
  away from the Sun). No incoming comet can do that, so its best result shows
  what noise and drifting corona reach *in this very window*. A lead has to
  beat it.
* **Point, not streak.** The frames added along the path must give a dot.
  Streamer edges and detector columns also add up along a near-vertical
  path, but to a line (every unreported lead above 6 sigma in the week of
  2026-12-10..17 was one).
* **Persistence.** The signal has to be there in every part of the stretch
  of frames used, not in one lucky frame (values are clipped first).
* **No cosmic rays.** Clipping still leaves a cosmic ray a full ``clip``
  sigma. A frame far brighter than the rest of the path is left out and the
  sum is judged again without it (``without_specks``).

A result is a lead to check by eye. Its positions are read off the fitted
path, not measured frame by frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import ndimage as ndi

from . import geometry as G
from .detect import Detections
from .config import StackSearchParams
from .preprocess import FrameStack, noise_map, temporal_noise

# Runs of quarters of the window that are summed: a comet may enter, fade or
# reach the occulter part-way through.
RUNS = ((0, 4), (0, 3), (1, 4), (0, 2), (1, 3), (2, 4))


@dataclass
class StackHit:
    s: float                    # summed significance, sigma, after the distance-from-orbit penalty
    s_sum: float                # ...before it
    x: np.ndarray               # path at every frame of the window
    y: np.ndarray
    frames: np.ndarray          # frame numbers that were summed
    vx: float
    vy: float
    des: str
    days_to_perihelion: float
    parts: tuple[float, ...]    # significance of each quarter used
    frac_positive: float
    streak: float               # brightness along the worst line through the dot / the dot itself (0 = point, 1 = line)
    group: str = "Kreutz"
    offset: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # px, px, px/h, px/h from the catalogued orbit
    confirmed: bool = False     # set by update_watch: an earlier run had this path, and it goes on in newer frames
    free: bool = False          # from freefall.py: no family's path assumed


def _clean_cube(stack: FrameStack, dets: Sequence[Detections] | None, clutter: np.ndarray | None,
                p: StackSearchParams, star_radius: int = 2, specks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame significance with stars, drop-outs and the area outside the
    field zeroed (second return: 1 where a pixel counts). The filter is
    sharper than the detector's: on six faint reported CCOR-2 comets
    (2026-12-11..17) 0.65 / 2.5 px collected more signal than 0.8 / 3.5.
    ``specks`` (bool, same shape) is filled in with ``mark_specks``."""
    ok = np.broadcast_to(stack.fov, stack.data.shape) & ~stack.missing
    ok = ok.copy()
    if clutter is not None:
        ok &= ~clutter
    h, w = stack.fov.shape
    for k, d in enumerate(dets or ()):
        if not len(d):
            continue
        for x, y in zip(d.x[d.sidereal], d.y[d.sidereal]):
            xi, yi = int(round(float(x))), int(round(float(y)))
            ok[k, max(0, yi - star_radius):min(h, yi + star_radius + 1), max(0, xi - star_radius):min(w, xi + star_radius + 1)] = False
    cube = np.empty(stack.data.shape, np.float32)
    for k in range(stack.n):
        res = np.where(stack.valid(k), stack.data[k] - stack.median, 0.0).astype(np.float32)
        cube[k] = ndi.gaussian_filter(res, p.psf_sigma) - ndi.gaussian_filter(res, p.bg_sigma)
    floor = temporal_noise(cube, stack.fov & ~stack.missing) if stack.n >= 12 else 0.0
    for k in range(stack.n):
        cube[k] /= np.maximum(noise_map(cube[k], stack.valid(k), 32), floor)
        if specks is not None:
            specks[k] = mark_specks(cube[k], p)
        np.clip(cube[k], -p.clip, p.clip, out=cube[k])
    cube[~ok] = 0.0
    return cube, ok.astype(np.float32)


def mark_specks(z: np.ndarray, p: StackSearchParams) -> np.ndarray:
    """Pixels in or next to something brighter than ``speck_sigma`` in one frame (``z``: significance before clipping)."""
    return ndi.maximum_filter(z, 3) >= p.speck_sigma if p.speck_sigma > 0 else np.zeros(z.shape, bool)


def without_specks(s: float, vals: np.ndarray, speck: np.ndarray, p: StackSearchParams) -> tuple[float, np.ndarray]:
    """Judge a path again without the frames in which it crosses a speck.

    ``vals`` are the clipped values on the path, ``speck`` says where it meets
    one. Returns the new significance and which frames stay. A comet that is
    itself bright keeps all of them: there the other frames are bright too."""
    keep = ~speck
    if keep.all() or (keep.sum() and np.median(vals[keep]) >= 0.6 * p.clip) or vals.sum() <= 0:
        return s, np.ones(len(vals), bool)
    if keep.sum() < p.min_frames:
        return 0.0, keep
    return s * float(vals[keep].sum() / math.sqrt(keep.sum()) / (vals.sum() / math.sqrt(len(vals)))), keep


def _scan(cube, wt, hours, corridor: G.Corridor, p, reverse: bool) -> list[tuple]:
    n, h, w = cube.shape
    half = int(p.half_px)
    size = 2 * half + 1
    pad = half + 2
    tref = 0.5 * (hours[0] + hours[-1])
    quarter = np.minimum((np.arange(n) * 4) // n, 3)
    tau_h = corridor.tau_days * 24.0
    order = np.argsort(tau_h)
    tau_h, cx, cy = tau_h[order], corridor.xy[order, 0], corridor.xy[order, 1]
    dvs = np.arange(-p.dv_max, p.dv_max + 1e-9, p.dv_step)
    out = []
    # slide along the orbit so that neighbouring patches overlap
    incoming = tau_h < 0
    if incoming.sum() < 3:
        return out
    s_len = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(cx[incoming]), np.diff(cy[incoming])))])
    taus = np.interp(np.arange(0.0, s_len[-1], half * 1.2), s_len, tau_h[incoming])
    for tau in taus:
        dt = hours - tref
        when = tau + (-dt if reverse else dt)
        bx, by = np.interp(when, tau_h, cx, left=np.nan, right=np.nan), np.interp(when, tau_h, cy, left=np.nan, right=np.nan)
        live = np.isfinite(bx) & (when < 0)
        x0, y0 = float(np.interp(tau, tau_h, cx)), float(np.interp(tau, tau_h, cy))
        if live.sum() < p.min_frames or not (0 <= x0 < w and 0 <= y0 < h):
            continue
        ks = np.nonzero(live)[0]
        maps = np.zeros((len(RUNS), dvs.size * dvs.size, size, size), np.float32)
        used = np.zeros_like(maps, dtype=bool)
        carried = np.zeros_like(used)
        for m, (dvx, dvy) in enumerate((a, b) for a in dvs for b in dvs):
            acc = np.zeros((4, size, size), np.float32)
            cnt = np.zeros((4, size, size), np.float32)
            xs = np.rint(bx[ks] + dvx * dt[ks]).astype(int)
            ys = np.rint(by[ks] + dvy * dt[ks]).astype(int)
            for k, xi, yi in zip(ks, xs, ys):
                a0, b0 = max(yi - half, 0), max(xi - half, 0)
                a1, b1 = min(yi + half + 1, h), min(xi + half + 1, w)
                if a1 <= a0 or b1 <= b0:
                    continue
                sa, sb = a0 - (yi - half), b0 - (xi - half)
                q = quarter[k]
                acc[q, sa:sa + a1 - a0, sb:sb + b1 - b0] += cube[k, a0:a1, b0:b1]
                cnt[q, sa:sa + a1 - a0, sb:sb + b1 - b0] += wt[k, a0:a1, b0:b1]
            share = acc / np.sqrt(np.maximum(cnt, 1.0))
            for r, (lo, hi) in enumerate(RUNS):
                c = cnt[lo:hi].sum(0)
                used[r, m] = c >= p.min_frames
                maps[r, m] = acc[lo:hi].sum(0) / np.sqrt(np.maximum(c, 1.0))
                carried[r, m] = share[lo:hi].min(0) >= p.min_part_sigma       # every quarter carries its share
        for r, (lo, hi) in enumerate(RUNS):
            vals = maps[r][used[r]]
            if vals.size < 5000:
                continue
            # Streamers and stray light leave correlated residuals, so sums scatter by more than 1
            # there. Scale by the scatter actually seen among all paths through this patch.
            mid = float(np.median(vals))
            scale = max(1.0, 1.4826 * float(np.median(np.abs(vals - mid))))
            z = np.where(used[r] & carried[r], (maps[r] - max(mid, 0.0)) / scale, 0.0)
            for m in np.nonzero(z.reshape(z.shape[0], -1).max(1) >= p.keep_sigma)[0]:
                j = int(np.argmax(z[m]))
                oy, ox = divmod(j, size)
                out.append((float(z[m].flat[j]), corridor, float(tau), ox - half, oy - half,
                            float(dvs[m // dvs.size]), float(dvs[m % dvs.size]), lo, hi))
    return out


def _penalised(s: float, ox, oy, dvx, dvy, p: StackSearchParams) -> float:
    """Catalogued orbits are where Kreutz comets are: straying from them costs
    significance, as a Gaussian prior on offset and speed would."""
    e = s * s - (ox * ox + oy * oy) / p.prior_px ** 2 - (dvx * dvx + dvy * dvy) / p.prior_dv ** 2
    return math.sqrt(e) if e > 0 else 0.0


_LINES = [(round(r * math.cos(a)), round(r * math.sin(a))) for a in np.radians(np.arange(0, 180, 15)) for r in (3, 4, 5)]


def _streakiness(cube, wt, x, y, frames) -> float:
    """Add the frames up in a small box around the path and compare the dot
    with the sky 3-5 px either side of it, along the brightest direction."""
    r = 6
    h, w = cube.shape[1:]
    acc, cnt = np.zeros((2 * r + 1,) * 2), np.zeros((2 * r + 1,) * 2)
    for k in frames:
        xi, yi = int(round(x[k])), int(round(y[k]))
        if r <= xi < w - r and r <= yi < h - r:
            sl = (k, slice(yi - r, yi + r + 1), slice(xi - r, xi + r + 1))
            acc += cube[sl]
            cnt += wt[sl]
    m = acc / np.sqrt(np.maximum(cnt, 1.0))
    peak = float(m[r, r])
    if peak <= 0:
        return 1.0
    worst = 0.0
    for i in range(0, len(_LINES), 3):
        for sign in (1, -1):                     # one-sided: a streak may end at the dot
            worst = max(worst, float(np.mean([m[r + sign * dy, r + sign * dx] for dx, dy in _LINES[i:i + 3]])))
    return worst / peak


def _to_hit(raw, cube, wt, hours, p: StackSearchParams, reverse: bool, specks: np.ndarray) -> StackHit | None:
    s, cor, tau, ox, oy, dvx, dvy, lo, hi = raw
    n = len(hours)
    tref = 0.5 * (hours[0] + hours[-1])
    tau_h = cor.tau_days * 24.0
    o = np.argsort(tau_h)
    dt = hours - tref
    when = tau + (-dt if reverse else dt)
    x = np.interp(when, tau_h[o], cor.xy[o, 0]) + ox + dvx * dt
    y = np.interp(when, tau_h[o], cor.xy[o, 1]) + oy + dvy * dt
    quarter = np.minimum((np.arange(n) * 4) // n, 3)
    h, w = cube.shape[1:]
    vals, frames, qs = [], [], []
    for k in range(n):
        xi, yi = int(round(x[k])), int(round(y[k]))
        if lo <= quarter[k] < hi and when[k] < 0 and 0 <= xi < w and 0 <= yi < h and wt[k, yi, xi] > 0:
            vals.append(float(cube[k, yi, xi])); frames.append(k); qs.append(int(quarter[k]))
    if len(frames) < 3:
        return None
    vals, qs, f = np.array(vals), np.array(qs), np.array(frames)
    s, keep = without_specks(s, vals, specks[f, np.rint(y[f]).astype(int), np.rint(x[f]).astype(int)], p)
    if s <= 0:
        return None
    vals, qs, f = vals[keep], qs[keep], f[keep]
    parts = tuple(float(vals[qs == q].sum() / math.sqrt(max((qs == q).sum(), 1))) for q in range(lo, hi))
    vx, vy = (float(np.polyfit(hours[f], a[f], 1)[0]) for a in (x, y))
    return StackHit(_penalised(s, ox, oy, dvx, dvy, p), s, x, y, f, vx, vy, cor.des, -tau / 24.0, parts, float((vals > 0).mean()),
                    _streakiness(cube, wt, x, y, f),
                    offset=(float(ox), float(oy), dvx, dvy))


def _distinct(hits: list[StackHit], sep: float = 8.0) -> list[StackHit]:
    keep: list[StackHit] = []
    for h in sorted(hits, key=lambda h: -h.s):
        m = h.frames
        if all(np.median(np.hypot(h.x[m] - k.x[m], h.y[m] - k.y[m])) > sep for k in keep):
            keep.append(h)
    return keep


def pick_orbits(corridors: Sequence[G.Corridor], center, group: str, half: float) -> list[G.Corridor]:
    """Few enough orbits that their ``half``-wide bands together cover the
    group: an orbit is skipped only if almost all of it lies well inside the
    bands already chosen. (Judging by the typical distance instead left
    early-December comets 24-38 px from the nearest searched orbit.)"""
    paths = [(c, c.xy[c.tau_days < 0]) for c in corridors if c.group == group and (c.tau_days < 0).sum() >= 3]
    keep: list[tuple[G.Corridor, np.ndarray]] = []
    # start from the middle of the family and work outwards
    mid = np.median([p[len(p) // 2] for _, p in paths], axis=0) if paths else np.zeros(2)
    for c, a in sorted(paths, key=lambda cp: float(np.min(np.hypot(*(cp[1] - mid).T)))):
        if keep:
            d = np.min([np.min(np.hypot(a[:, None, 0] - k[None, :, 0], a[:, None, 1] - k[None, :, 1]), axis=1) for _, k in keep], axis=0)
            if np.percentile(d, 85) <= 0.5 * half:
                continue
        keep.append((c, a))
    return [c for c, _ in keep]


def stacked_search(stack: FrameStack, corridors: Sequence[G.Corridor], cam: G.Camera, sun: G.SunState,
                   p: StackSearchParams,
                   dets: Sequence[Detections] | None = None, clutter: np.ndarray | None = None) -> dict[str, Any]:
    """Returns ``hits`` (best first), ``control`` (best reversed-motion
    results, same treatment) and the ``threshold`` a hit had to beat."""
    specks = np.zeros(stack.data.shape, bool)
    cube, wt = _clean_cube(stack, dets, clutter, p, specks=specks)
    h, w = stack.fov.shape
    yy, xx = np.mgrid[0:h, 0:w]
    inner = cam.radius_rsun(xx, yy, sun.rsun_arcsec) < stack.instrument.inner_rsun + p.inner_margin_rsun
    cube[:, inner] = 0.0
    wt[:, inner] = 0.0
    orbits = pick_orbits(corridors, cam.center, "Kreutz", p.half_px)
    res = {}
    for reverse in (False, True):
        raw = [r for c in orbits for r in _scan(cube, wt, stack.hours, c, p, reverse)]
        raw.sort(key=lambda r: -_penalised(r[0], *r[3:7], p))
        hits: list[StackHit] = []
        for r in raw[:p.max_checked]:
            hit = _to_hit(r, cube, wt, stack.hours, p, reverse, specks)
            if hit and hit.s > 0 and hit.frac_positive >= p.min_positive and hit.streak <= p.max_streak:
                hits.append(hit)
        res[reverse] = _distinct(hits)
    control = [round(c.s, 2) for c in res[True][:5]]
    threshold = max(p.min_sigma, (control[0] if control else 0.0) + p.control_margin)
    return {"hits": res[False], "control": control, "threshold": round(threshold, 2), "orbits": len(orbits)}


def leads(result: dict[str, Any], p: StackSearchParams) -> list[StackHit]:
    """The hits worth showing a person."""
    return [h for h in result["hits"] if h.s >= result["threshold"]][: p.max_leads]


def same_path(hit: StackHit, stack: FrameStack, positions: Sequence[dict], tol_px: float = 5.0) -> bool:
    """Does a normal candidate follow this lead?"""
    d = [math.hypot(hit.x[p["frame"]] - p["x"], hit.y[p["frame"]] - p["y"]) for p in positions]
    return bool(d) and float(np.median(d)) <= tol_px


def update_watch(previous: Sequence[dict], hits: Sequence[StackHit], stack: FrameStack, p: StackSearchParams,
                 tol_px: float = 6.0) -> tuple[list[dict[str, Any]], list[tuple[StackHit, int]]]:
    """Follow faint paths from one run to the next. ``previous`` is the list
    this function returned last time (it travels in the run report).

    Noise makes a different path come out on top every hour; a comet keeps
    the same one. Returns the new list and the hits seen in at least two runs
    whose newest frames differ, strongest first, with the number of runs."""
    if p.watch_sigma <= 0:
        return [], []
    end = stack.times[-1].timestamp()
    old = [w for w in previous if -60.0 <= end - w["end"] <= p.watch_hours * 3600.0]
    out, early, used = [], [], set()
    for h in hits:
        if h.s < p.watch_sigma:
            continue
        f = h.frames[::4] if len(h.frames) >= 8 else h.frames
        t = [stack.times[int(k)].timestamp() for k in f]
        e = {"t": t, "x": [round(float(h.x[k]), 1) for k in f], "y": [round(float(h.y[k]), 1) for k in f],
             "best": round(float(h.s), 2), "runs": 1, "end": end,
             "since": stack.times[int(h.frames[-1])].timestamp()}       # newest frame on the path when it was first seen
        for i, w in enumerate(old):
            lo, hi = max(t[0], w["t"][0]), min(t[-1], w["t"][-1])
            if i in used or hi - lo < 3600.0:
                continue
            at = np.linspace(lo, hi, 5)
            d = np.hypot(np.interp(at, t, e["x"]) - np.interp(at, w["t"], w["x"]), np.interp(at, t, e["y"]) - np.interp(at, w["t"], w["y"]))
            if float(np.median(d)) < tol_px:
                used.add(i)
                e["best"] = max(e["best"], w["best"])
                e["since"] = min(e["since"], w.get("since", e["since"]))
                e["runs"] = w["runs"] + (1 if end - w["end"] >= 1800.0 else 0)      # the same frames again are no new sighting
                break
        out.append(e)
        # Noise is found again in the same old frames; a comet is also there in the new ones.
        h.confirmed = stack.times[int(h.frames[-1])].timestamp() - e["since"] >= (p.any_confirm_min if h.free else p.confirm_min) * 60.0
        if e["runs"] >= 2 and e["best"] >= p.watch_best_sigma and not h.free:
            early.append((h, e["runs"]))
    out += [w for i, w in enumerate(old) if i not in used]
    return out[:30], early
