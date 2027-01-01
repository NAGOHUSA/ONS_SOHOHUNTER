"""Both NOAA coronagraphs added up in one search.

``fieldsearch`` and ``freefall`` look at one camera at a time, and ``twocam`` only asks the other camera about paths
that were already found. A comet too faint for either camera alone is lost that way. Here CCOR-1's star-free pictures
are turned into CCOR-2's pixels (``twocam.carry_over``, with the pointing difference measured on the stars) and added to
the CCOR-2 picture of the same minute, before any path is tried. Noise, detector faults and cosmic rays are different in
the two cameras and a comet is not, so something equally bright in both gains up to 41 %.

A spot that is a cosmic ray in one camera only is left out there, so the other camera's view still counts.

It runs beside the single searches, never instead of them: a comet in one camera only gets weaker. Measured on 89
windows of 8 h, 2026-12-11 to 2027-01-01: three reported comets were above the bar only when both were added
(7.1 to 7.4 sigma; 5.9 to 6.5 alone), and one thing that was no comet (7.6, gone three hours later). So a find waits
until a later run has it again in frames at least ``CONFIRM_MIN`` newer. ``twocam`` and ``followup`` must not judge
these finds: the other camera's light is already in the sum, and one camera alone is too weak by design.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Sequence

import numpy as np
from scipy import ndimage as ndi

from .config import StackSearchParams
from .fieldsearch import field_search
from .freefall import freefall_search, same
from .imaging import load_full
from .twocam import FAR, camera, carry_over
from .sources.ccor_swpc import load_sidecar
from .stacksearch import update_watch
from .timeutil import parse_iso

MIN_SIGMA = 7.0          # chosen after seeing that test, so it is not proven on fresh data
MIN_SHARE = 3.0          # sigma each camera has to bring
WATCH_SIGMA = 6.7        # remembered from here on
CONFIRM_MIN = 60.0
EVERY_MIN = 35.0         # the runs come every 20 minutes; this adds minutes to a run, so every second one is enough
MAX_LEADS = 3
GRID = 16                # points each way that the turn from one camera to the other is fitted on


def minute(t: datetime) -> datetime:
    return t.replace(second=0, microsecond=0)


def _star_places(img: np.ndarray, sigma: float = 8.0, most: int = 900) -> np.ndarray:
    """(n, 2) places x, y of the brightest compact spots in one full-size picture."""
    ok = ndi.binary_erosion(img != 0, iterations=8)
    hp = np.where(ok, ndi.gaussian_filter(img, 0.8) - ndi.gaussian_filter(img, 4.0), 0.0)
    noise = ndi.uniform_filter(np.abs(hp), 96) / np.maximum(ndi.uniform_filter(ok.astype(np.float32), 96), 0.05) * 1.25
    z = hp / np.maximum(noise, 1e-6)
    y, x = np.nonzero((z == ndi.maximum_filter(z, 7)) & (z > sigma) & ok)
    keep = np.argsort(-z[y, x])[:most]
    r, out = np.arange(-2, 3), []
    for j, i in zip(y[keep], x[keep]):
        b = np.clip(hp[j - 2:j + 3, i - 2:i + 3], 0, None)
        s = float(b.sum())
        out.append((i + float((b.sum(0) * r).sum()) / s, j + float((b.sum(1) * r).sum()) / s))
    return np.array(out).reshape(-1, 2)


@dataclass
class Pointing:
    """How far camera B shows things from where the headers of A and B put them, in full-size pixels of B: smooth over
    the picture (the lens formulas are about a pixel off at the edges) and in time (the pointing wanders)."""
    coef: np.ndarray
    size: tuple[int, int]           # width, height
    t0: float
    half: float                     # hours around t0 that were measured
    stars: int
    rms: float
    bend: bool = True               # enough different times to see the drift curve

    def _basis(self, x, y, t):
        u = np.clip((np.asarray(t, float) - self.t0) / self.half, -1.0, 1.0) * np.ones(np.shape(x))
        return np.column_stack(_powers(np.asarray(x) / self.size[0] - 0.5, np.asarray(y) / self.size[1] - 0.5) + [u, u * u * self.bend])

    def __call__(self, x, y, t) -> tuple[np.ndarray, np.ndarray]:
        d = self._basis(x, y, t) @ self.coef
        return d[:, 0], d[:, 1]


def pointing(pairs: Sequence[tuple[float, np.ndarray, dict, np.ndarray, dict]], pad: int = 32, reach: float = 24.0) -> Pointing | None:
    """From ``pairs`` (hours, full-size picture and header of A, the same of B) of the same minute. ``None`` if the
    stars do not single out one place."""
    rows = []
    for t, img_a, ga, img_b, gb in pairs:
        a, b = _star_places(img_a), _star_places(img_b)
        if len(a) < 30 or len(b) < 30:
            continue
        x, y = carry_over((a[:, 0] - 0.5) / 2, (a[:, 1] - 0.5) / 2 + pad, camera(ga, pad), ga["observer_hae_au"], camera(gb, pad), gb["observer_hae_au"], FAR)
        dx, dy = b[None, :, 0] - (x[:, None] * 2 + 0.5), b[None, :, 1] - ((y[:, None] - pad) * 2 + 0.5)
        m = np.hypot(dx, dy) < reach
        j, dx, dy = np.nonzero(m)[1], dx[m], dy[m]
        near = (np.hypot(dx[None] - dx[:, None], dy[None] - dy[:, None]) < 2.0).sum(1)
        k = int(near.argmax()) if len(near) else 0
        got = np.hypot(dx - dx[k], dy - dy[k]) < 3.0 if len(near) else near
        if np.sum(got) < max(40, 4.0 * len(dx) * (3.0 / reach) ** 2):           # true pairs pile up, wrong ones spread out
            continue
        rows.append(np.column_stack([b[j[got]], np.full(int(got.sum()), t), dx[got], dy[got]]))
    if len(rows) < 2:
        return None
    r = np.vstack(rows)
    ts = r[:, 2]
    out = Pointing(np.zeros((12, 2)), (img_b.shape[1], img_b.shape[0]), float(ts.min() + ts.max()) / 2, max(float(np.ptp(ts)) / 2, 0.1), 0, 0.0, len(rows) >= 4)
    M, good = out._basis(r[:, 0], r[:, 1], ts), np.ones(len(r), bool)
    for _ in range(4):
        out.coef, *_ = np.linalg.lstsq(M[good], r[good, 3:], rcond=None)
        res = np.hypot(*(r[:, 3:] - M @ out.coef).T)
        good = res < max(3.0 * float(np.median(res[good])), 0.6)
    if good.sum() < 200:
        return None
    out.stars, out.rms = int(good.sum()), round(float(np.sqrt(np.mean(res[good] ** 2))), 2)
    return out


def pointing_between(times_a, paths_a, times_b, paths_b, hours_b, pairs: int = 9) -> Pointing | None:
    a, b = ({minute(t): k for k, t in enumerate(ts)} for ts in (times_a, times_b))
    both = sorted(set(a) & set(b))
    rows = []
    for i in sorted({round(f * (len(both) - 1)) for f in np.linspace(0, 1, pairs)}) if both else []:
        ja, jb = a[both[i]], b[both[i]]
        row = (float(hours_b[jb]), load_full(paths_a[ja]), load_sidecar(paths_a[ja]), load_full(paths_b[jb]), load_sidecar(paths_b[jb]))
        if all(q is not None for q in row) and all(g.get("observer_hae_au") and g.get("sun_center") for g in (row[2], row[4])):
            rows.append(row)
    return pointing(rows) if rows else None


def _powers(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    return [x ** i * y ** j for i in range(4) for j in range(4 - i)]


def turn(geom_a: dict, geom_b: dict, point: Pointing, t: float, origin_a, origin_b, shape_b, pad: int = 32) -> tuple[np.ndarray, float]:
    """For every full-size (row, column) of camera B's cube the place in camera A's, and the worst error in pixels.
    The lenses bend the picture differently, so it takes a cubic: a plain turn and stretch is 2 px off at the edge."""
    h, w = shape_b
    X, Y = (q.ravel() for q in np.meshgrid(np.linspace(0, w - 1, GRID), np.linspace(0, h - 1, GRID)))
    dx, dy = point(X + 2 * origin_b[0], Y + 2 * (origin_b[1] - pad), t)
    bx, by = (X - dx - 0.5) / 2 + origin_b[0], (Y - dy - 0.5) / 2 + origin_b[1]
    ax, ay = carry_over(bx, by, camera(geom_b, pad), geom_b["observer_hae_au"], camera(geom_a, pad), geom_a["observer_hae_au"])
    want = np.column_stack([(ay - origin_a[1]) * 2 + 0.5, (ax - origin_a[0]) * 2 + 0.5])
    M = np.column_stack(_powers(X / w, Y / h))
    sol, *_ = np.linalg.lstsq(M, want, rcond=None)
    err = float(np.abs(M @ sol - want).max())
    x, y = (np.arange(w) / w).astype(np.float32), (np.arange(h) / h).astype(np.float32)
    out = np.zeros((2, h, w), np.float32)
    for c, (i, j) in zip(sol, [(i, j) for i in range(4) for j in range(4 - i)]):
        term = np.outer(y ** j, x ** i)
        out[0] += np.float32(c[0]) * term
        out[1] += np.float32(c[1]) * term
    return out, err


def merge(a: np.ndarray, wa: np.ndarray, b: np.ndarray, wb: np.ndarray, clip: float) -> tuple[np.ndarray, np.ndarray]:
    """Significance of both together: the sum over root two where both count, one alone where only one does."""
    n = wa + wb
    return np.clip((a * wa + b * wb) / np.sqrt(np.maximum(n, 1.0)), -clip, clip).astype(np.float32), (n > 0).astype(np.float32)


def joint_sky(sky_a, times_a: Sequence[datetime], geoms_a, sky_b, times_b: Sequence[datetime], geoms_b, hours_b, point: Pointing, clip: float):
    """``sky_*`` from ``freefall.star_free_sky``; A is turned into B. Returns B's ``sky`` with A added (B's arrays are
    reused), each camera alone in B's pixels (``parts``, for ``shares``) and how many frames have both."""
    (ca, wa, sa, oa), (cb, wb, sb, ob) = sky_a, sky_b
    index = {minute(t): k for k, t in enumerate(times_a)}
    own, mw = cb.astype(np.float16), wb > 0
    other, ow = np.zeros(cb.shape, np.float16), np.zeros(cb.shape, bool)
    n = 0
    for k, t in enumerate(times_b):
        j = index.get(minute(t))
        if j is None or not geoms_a[j] or not geoms_b[k]:
            continue
        at, err = turn(geoms_a[j], geoms_b[k], point, float(hours_b[k]), oa, ob, cb.shape[1:])
        if err > 1.0:
            continue
        w = ndi.map_coordinates(wa[j].astype(np.float32), at, order=1, mode="constant", cval=0.0)
        w = (w > 0.98).astype(np.float32)
        z = ndi.map_coordinates(ca[j].astype(np.float32), at, order=1, mode="constant", cval=0.0) * w
        before, after = (1.4826 * float(np.median(np.abs(q))) for q in (ca[j][wa[j] > 0].astype(np.float32), z[w > 0])) if w.any() else (1.0, 1.0)
        z *= before / max(after, 1e-3)                                   # blending neighbouring pixels makes the noise look smaller
        s = ndi.map_coordinates(sa[j].astype(np.float32), at, order=0, mode="constant", cval=0.0) > 0
        mine = sb[k].copy()
        va, vb = w * ~(s & ~ndi.binary_dilation(mine, iterations=2)), wb[k] * ~(mine & ~ndi.binary_dilation(s, iterations=2))
        va, vb = np.where(w > 0, va, 0.0), np.where(w > 0, vb, wb[k])    # without a second view nothing changes
        cb[k], wb[k] = merge(z, va, cb[k], vb, clip)
        sb[k] = (s & (va > 0)) | (mine & (vb > 0))
        other[k], ow[k] = z, w
        n += 1
    return (cb, wb, sb, ob), ((other, ow), (own, mw)), n


def shares(hit, parts, origin, reach: int = 1) -> list[float | None]:
    """What each camera alone has on the path of ``hit``: [CCOR-1, CCOR-2] in sigma, None without enough frames."""
    out: list[Any] = []
    for cube, wt in parts:
        _, h, w = cube.shape
        x, y = np.rint((hit.x - origin[0]) * 2 + 0.5).astype(int), np.rint((hit.y - origin[1]) * 2 + 0.5).astype(int)
        acc, cnt = np.zeros((2 * reach + 1,) * 2), np.zeros((2 * reach + 1,) * 2)
        for f in hit.frames:
            if reach <= x[f] < w - reach and reach <= y[f] < h - reach:
                sl = (f, slice(y[f] - reach, y[f] + reach + 1), slice(x[f] - reach, x[f] + reach + 1))
                acc += cube[sl] * wt[sl]
                cnt += wt[sl]
        ok = cnt >= max(5, 0.4 * len(hit.frames))
        out.append(round(float((acc / np.sqrt(np.maximum(cnt, 1)))[ok].max()), 2) if ok.any() else None)
    return out


def agree(s: Sequence[float | None], least: float = MIN_SHARE) -> bool:
    """Both cameras carry a part of the sum."""
    return all(q is not None and q >= least for q in s)


@dataclass
class Held:
    """CCOR-1's star-free pictures, packed small, until CCOR-2's turn comes."""
    cube: np.ndarray
    wt: np.ndarray
    specks: np.ndarray
    origin: tuple[float, float]
    times: list[datetime]
    paths: list


def hold(sky, times: Sequence[datetime], paths: Sequence) -> Held:
    return Held(sky[0].astype(np.float16), sky[1] > 0, sky[2].copy(), sky[3], list(times), list(paths))


def due(last: dict[str, Any] | None, now: datetime) -> bool:
    try:
        return now.timestamp() - parse_iso(last["at"]).timestamp() >= EVERY_MIN * 60.0
    except (KeyError, TypeError, ValueError):
        return True


def search(held: Held, sky, stack, paths, corridors, cam, sun, drift, p: StackSearchParams, watched: Sequence[dict] = ()) -> dict[str, Any] | None:
    """Family and any-path search on both cameras together, in CCOR-2's pixels. ``sky`` is used up. Returns the finds
    (``StackHit``, each camera's share), the list of paths to remember and the numbers for the run report."""
    point = pointing_between(held.times, held.paths, stack.times, paths, stack.hours)
    if point is None:
        return None
    sky, parts, both = joint_sky((held.cube, held.wt, held.specks, held.origin), held.times, [load_sidecar(q) for q in held.paths],
                                 sky, stack.times, [load_sidecar(q) for q in paths], stack.hours, point, p.clip)
    if both < p.min_frames:
        return None
    family = field_search(stack, corridors, cam, sun, p, sky=sky)
    free = freefall_search(sky[0], sky[1], stack, sky[3], stack.sun_center, stack.rsun_px, drift, p, sky[2])
    hits = list(family["hits"]) if family else []
    hits += [h for h in free["hits"] if not any(same(h, f) for f in hits)]
    good = []
    for h in sorted(hits, key=lambda h: -h.s):
        if h.s >= WATCH_SIGMA and agree(s := shares(h, parts, sky[3])):
            good.append((h, s))
    rule = replace(p, watch_sigma=WATCH_SIGMA, watch_best_sigma=MIN_SIGMA, confirm_min=CONFIRM_MIN, any_confirm_min=CONFIRM_MIN)
    watch, _ = update_watch(watched, [h for h, _ in good], stack, rule)
    control = [(family or {}).get("control") or [0.0], free["control"] or [0.0]]
    return {"finds": [(h, s) for h, s in good if h.s >= MIN_SIGMA][:MAX_LEADS], "watch": watch,
            "info": {"threshold": MIN_SIGMA, "control": [round(c[0], 2) for c in control], "best": round(max((h.s for h in hits), default=0.0), 2),
                     "frames_with_both": both, "stars": point.stars, "stars_rms_px": point.rms}}
