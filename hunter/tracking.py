"""Multi-frame track linking.

Detections that survive star removal are linked into tracks that are
consistent with one smoothly moving object:

1. *Seeds*: pairs of detections in nearby frames whose implied speed is
   physically plausible (see ``geometry.escape_speed_px_h``).
2. *Confirmation*: a third detection where the pair predicts it. This is
   vectorised and prunes >95 % of seeds.
3. *Extension*: walk forwards and backwards in time, re-fitting the motion
   model and gating each new detection. Frames in which the predicted
   position has no data (drop-out block, occulter, off-frame) do not count
   as misses.
4. *Fit + de-duplication*.

All times are in hours, positions in pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from .config import TrackParams
from .detect import Detections


@dataclass
class Track:
    frames: np.ndarray            # frame index of each point
    det: np.ndarray               # index into that frame's pool detections
    t: np.ndarray                 # hours
    x: np.ndarray
    y: np.ndarray
    snr: np.ndarray
    flux: np.ndarray
    elong: np.ndarray
    conc: np.ndarray
    model: str = "linear"         # "linear" | "quadratic"
    cx: np.ndarray = field(default_factory=lambda: np.zeros(3))   # x(t) = cx0 + cx1*dt + cx2*dt^2
    cy: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t_ref: float = 0.0
    rms: float = 0.0
    rms_linear: float = 0.0
    mean_gate: float = 0.0

    def __len__(self) -> int:
        return int(self.t.size)

    def predict(self, t) -> tuple[np.ndarray, np.ndarray]:
        dt = np.asarray(t, float) - self.t_ref
        return self.cx[0] + self.cx[1] * dt + self.cx[2] * dt * dt, self.cy[0] + self.cy[1] * dt + self.cy[2] * dt * dt

    def velocity(self, t) -> tuple[np.ndarray, np.ndarray]:
        dt = np.asarray(t, float) - self.t_ref
        return self.cx[1] + 2 * self.cx[2] * dt, self.cy[1] + 2 * self.cy[2] * dt

    @property
    def displacement(self) -> float:
        return float(np.hypot(self.x[-1] - self.x[0], self.y[-1] - self.y[0]))

    @property
    def mean_speed(self) -> float:
        span = float(self.t[-1] - self.t[0])
        return self.displacement / span if span > 0 else 0.0


def fit_motion(t: np.ndarray, x: np.ndarray, y: np.ndarray, allow_quadratic: bool = True):
    """Least-squares constant-velocity fit, upgraded to constant acceleration
    when there are enough points (>= 6) and it clearly fits better.
    Returns (model, cx, cy, t_ref, rms, rms_linear)."""
    t_ref = float(t.mean())
    dt = t - t_ref

    def solve(deg):
        A = np.vander(dt, deg + 1, increasing=True)
        cx, *_ = np.linalg.lstsq(A, x, rcond=None)
        cy, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = np.hypot(A @ cx - x, A @ cy - y)
        dof = max(len(t) - (deg + 1), 1)
        return cx, cy, float(np.sqrt((res ** 2).sum() / dof))

    cx1, cy1, rms1 = solve(1)
    model, cx, cy, rms = "linear", np.r_[cx1, 0.0], np.r_[cy1, 0.0], rms1
    if allow_quadratic and len(t) >= 6:
        cx2, cy2, rms2 = solve(2)
        if rms2 < 0.7 * rms1:
            model, cx, cy, rms = "quadratic", cx2, cy2, rms2
    return model, cx, cy, t_ref, rms, rms1


def same_path(a: Track, b: Track, tol_px: float) -> bool:
    """True if two tracks describe the same object: over their common time
    span (or the gap between them) the fitted paths stay within ``tol_px``."""
    lo, hi = max(a.t[0], b.t[0]), min(a.t[-1], b.t[-1])
    if hi < lo:                                   # disjoint in time: compare across the gap
        if lo - hi > 1.5:
            return False
        lo, hi = hi, lo
    ts = np.linspace(lo, hi, 5)
    ax, ay = a.predict(ts)
    bx, by = b.predict(ts)
    return bool(np.max(np.hypot(ax - bx, ay - by)) <= tol_px)


def link_tracks(dets: list[Detections], hours: np.ndarray, p: TrackParams, min_speed_px_h: float,
                vmax_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
                valid_at: Callable[[int, float, float], bool],
                acc_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> tuple[list[Track], dict]:
    """Link ``dets`` (one pool per frame, already filtered) into tracks.

    ``vmax_fn(x, y)`` -> maximum plausible speed (px/h) at each position.
    ``acc_fn(x, y)``  -> maximum plausible acceleration (px/h^2); the
    association gate is ``gate_px + gate_accel * acc * dt^2`` (capped), i.e.
    centroid noise plus the curvature gravity could produce since the last
    point. It does *not* grow with speed: a fast object is no harder to
    predict than a slow one.
    ``valid_at(frame, x, y)`` -> whether that frame has data there.
    Returns (tracks, stats); stats feed the chance-alignment estimate.
    """
    n = len(dets)
    xy = [d.xy for d in dets]
    trees = [cKDTree(a) if len(a) else None for a in xy]
    max_gap_h = p.max_seed_gap_min / 60.0
    stats = {"n_seed_pairs": 0, "n_triplets": 0}
    if acc_fn is None:
        acc_fn = lambda x, y: np.zeros(np.shape(x))          # noqa: E731

    def gate_at(x, y, dt):
        return np.minimum(p.gate_px + p.gate_accel * np.asarray(acc_fn(x, y), float) * dt * dt, p.gate_max_px)

    # ---- 1 + 2: seeds and vectorised confirmation -------------------------
    triplets: list[tuple[int, int, int, int, int, int]] = []
    for i in range(n - 2):
        if trees[i] is None:
            continue
        vmax = p.speed_cap_factor * np.asarray(vmax_fn(xy[i][:, 0], xy[i][:, 1]), float)
        for j in range(i + 1, n - 1):
            dt = hours[j] - hours[i]
            if dt > max_gap_h:
                break
            if dt <= 0 or trees[j] is None:
                continue
            nb = trees[j].query_ball_point(xy[i], r=vmax * dt + p.gate_px)
            a_idx = np.repeat(np.arange(len(nb)), [len(v) for v in nb])
            if a_idx.size == 0:
                continue
            b_idx = np.concatenate([np.asarray(v, dtype=int) for v in nb if v])
            d = xy[j][b_idx] - xy[i][a_idx]
            dist = np.hypot(d[:, 0], d[:, 1])
            ok = dist >= max(min_speed_px_h * dt, 0.5)
            a_idx, b_idx, d, dist = a_idx[ok], b_idx[ok], d[ok], dist[ok]
            stats["n_seed_pairs"] += int(a_idx.size)
            if a_idx.size == 0:
                continue
            vel = d / dt
            confirmed = np.zeros(a_idx.size, dtype=bool)
            for k in range(j + 1, n):
                dt2 = hours[k] - hours[j]
                if dt2 > max_gap_h:
                    break
                if trees[k] is None:
                    continue
                todo = ~confirmed
                if not todo.any():
                    break
                pred = xy[j][b_idx[todo]] + vel[todo] * dt2
                gate = gate_at(pred[:, 0], pred[:, 1], dt2)
                dd, c_idx = trees[k].query(pred, distance_upper_bound=float(gate.max()))
                hit = np.isfinite(dd) & (dd <= gate)
                if hit.any():
                    rows = np.nonzero(todo)[0][hit]
                    confirmed[rows] = True
                    for r, c in zip(rows, c_idx[hit]):
                        triplets.append((i, int(a_idx[r]), j, int(b_idx[r]), k, int(c)))
    stats["n_triplets"] = len(triplets)

    # ---- 3: extension -----------------------------------------------------
    claimed: dict[tuple[int, int], int] = {}
    raw: list[list[tuple[int, int]]] = []
    raw_gates: list[float] = []
    gates_used: list[float] = []

    def predict(pts, f):
        t = hours[[q[0] for q in pts]]
        x = np.array([xy[q[0]][q[1], 0] for q in pts])
        y = np.array([xy[q[0]][q[1], 1] for q in pts])
        deg = 2 if len(pts) >= 6 else 1
        t0 = t.mean()
        A = np.vander(t - t0, deg + 1, increasing=True)
        cx, *_ = np.linalg.lstsq(A, x, rcond=None)
        cy, *_ = np.linalg.lstsq(A, y, rcond=None)
        row = np.vander(np.array([hours[f] - t0]), deg + 1, increasing=True)[0]
        return float(row @ cx), float(row @ cy)

    def extend(pts, direction):
        misses, skipped = 0, 0
        f = pts[-1][0] + 1 if direction > 0 else pts[0][0] - 1
        while 0 <= f < n:
            anchor = pts[-1] if direction > 0 else pts[0]
            px, py = predict(pts, f)
            gate = float(gate_at(px, py, abs(hours[f] - hours[anchor[0]])))
            hit = None
            if trees[f] is not None:
                dd, c = trees[f].query([px, py], distance_upper_bound=gate)
                if np.isfinite(dd):
                    hit = int(c)
            if hit is not None:
                pts.append((f, hit)) if direction > 0 else pts.insert(0, (f, hit))
                gates_used.append(gate)
                misses = 0
            elif valid_at(f, px, py):
                misses += 1
                if misses > p.max_misses:
                    break
            else:
                skipped += 1
                if skipped > 8:
                    break
            f += direction
        return pts

    for (i, a, j, b, k, c) in triplets:
        if (i, a) in claimed and (j, b) in claimed and (k, c) in claimed:
            continue                                  # every point already belongs to a track
        gates_used.clear()
        pts = extend(extend([(i, a), (j, b), (k, c)], +1), -1)
        if len(pts) >= p.min_points:
            tid = len(raw)
            raw.append(pts)
            raw_gates.append(float(np.mean(gates_used)) if gates_used else p.gate_px)
            for q in pts:
                claimed.setdefault(q, tid)

    # ---- 4: fit, filter, de-duplicate --------------------------------------
    tracks: list[Track] = []
    for pts, mean_gate in zip(raw, raw_gates):
        fr = np.array([q[0] for q in pts])
        di = np.array([q[1] for q in pts])
        t = hours[fr]
        x = np.array([xy[f][d, 0] for f, d in pts])
        y = np.array([xy[f][d, 1] for f, d in pts])
        model, cx, cy, t_ref, rms, rms1 = fit_motion(t, x, y)
        tr = Track(fr, di, t, x, y,
                   np.array([dets[f].snr[d] for f, d in pts]), np.array([dets[f].flux[d] for f, d in pts]),
                   np.array([dets[f].elong[d] for f, d in pts]), np.array([dets[f].conc[d] for f, d in pts]),
                   model, cx, cy, t_ref, rms, rms1, mean_gate)
        if tr.displacement < p.min_disp_px or tr.mean_speed < min_speed_px_h:
            continue
        tracks.append(tr)
    tracks.sort(key=lambda tr: (-len(tr), tr.rms))
    used: set[tuple[int, int]] = set()
    out: list[Track] = []
    for tr in tracks:
        keys = list(zip(tr.frames.tolist(), tr.det.tolist()))
        if sum(q in used for q in keys) > 0.34 * len(keys):
            continue
        if any(same_path(tr, other, p.merge_px) for other in out):
            continue
        used.update(keys)
        out.append(tr)
        if len(out) >= p.max_tracks:
            break
    stats["n_tracks_raw"] = len(raw)
    stats["mean_gate_px"] = float(np.mean(raw_gates)) if raw_gates else p.gate_px
    return out, stats
