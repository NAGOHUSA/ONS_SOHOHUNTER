"""Light curve cleaning and the box search. No network, no files: arrays in, numbers out."""
from __future__ import annotations

import math

import numpy as np
from numba import njit

BIN_MIN = 10.0
PMIN, DUR_H = 0.6, (1.2, 1.8, 2.6, 3.8, 5.5, 8.0)


@njit(cache=True)
def _biweight(t, f, ok, half):
    """Time-windowed Tukey biweight: follows a star's slow changes, ignores short dips. ok=False points are not used."""
    n = len(t)
    out = np.full(n, np.nan)
    lo = hi = 0
    for i in range(n):
        while t[lo] < t[i] - half:
            lo += 1
        while hi < n and t[hi] <= t[i] + half:
            hi += 1
        w = np.empty(hi - lo)
        k = 0
        for j in range(lo, hi):
            if ok[j]:
                w[k] = f[j]
                k += 1
        if k < 8:
            continue
        w = w[:k]
        m = np.median(w)
        mad = np.median(np.abs(w - m)) + 1e-12
        for _ in range(4):
            a = b = 0.0
            for v in w:
                u = (v - m) / (5.0 * mad)
                if abs(u) < 1:
                    q = (1 - u * u) ** 2
                    a += q * (v - m)
                    b += q
            if b <= 0:
                break
            m += a / b
        out[i] = m
    return out


def segments(t: np.ndarray, gap: float = 0.4) -> list[slice]:
    cut = np.flatnonzero(np.diff(t) > gap) + 1
    edges = [0, *cut.tolist(), len(t)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def flatten(t, f, window: float = 0.9, mask=None) -> np.ndarray:
    """Divide out the slow trend, segment by segment. mask=True marks points (transits) the trend must not see."""
    out = np.full(len(t), np.nan)
    ok = np.isfinite(f) if mask is None else np.isfinite(f) & ~mask
    for s in segments(t):
        out[s] = f[s] / _biweight(t[s], f[s], ok[s], window / 2)
    return out


def rebin(t, f, minutes: float = BIN_MIN):
    """Mean in fixed time bins; bins less than half full are dropped."""
    k = np.floor((t - t[0]) / (minutes / 1440)).astype(np.int64)
    good = np.isfinite(f)
    n = np.bincount(k[good])
    need = max(1, 0.5 * np.percentile(n[n > 0], 90)) if (n > 0).any() else 1
    with np.errstate(invalid="ignore", divide="ignore"):
        tb = np.bincount(k[good], t[good]) / n
        fb = np.bincount(k[good], f[good]) / n
    keep = n >= need
    return tb[keep], fb[keep]


def robust_sigma(x) -> float:
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else math.nan


@njit(cache=True)
def _bls(t, y, periods, durs, step):
    """Box least squares on 1 - flux (equal weights). For each period: best S/N in units of the point scatter."""
    npt = len(t)
    ns = len(periods)
    best = np.zeros(ns)
    b_t0 = np.zeros(ns)
    b_d = np.zeros(ns)
    for ip in range(ns):
        p = periods[ip]
        nb = max(20, int(p / step))
        s = np.zeros(nb)
        c = np.zeros(nb)
        for i in range(npt):
            ph = (t[i] / p) % 1.0
            j = min(nb - 1, int(ph * nb))
            s[j] += y[i]
            c[j] += 1
        for d in durs:
            if d > 0.2 * p:
                continue
            w = max(1, int(round(d / p * nb)))
            ss = 0.0
            cc = 0.0
            for j in range(w):
                ss += s[j]
                cc += c[j]
            for j in range(nb):
                if cc > 2 and cc < npt - 2 and ss > 0:
                    dep = ss / cc * npt / (npt - cc)          # the mean of y is zero
                    sn = dep * math.sqrt(cc * (npt - cc) / npt)
                    if sn > best[ip]:
                        best[ip] = sn
                        b_t0[ip] = (j + w / 2) / nb * p
                        b_d[ip] = d
                k = j + w if j + w < nb else j + w - nb
                ss += s[k] - s[j]
                cc += c[k] - c[j]
    return best, b_t0, b_d


def period_grid(span: float, pmax: float) -> np.ndarray:
    f0, f1 = 1 / pmax, 1 / PMIN
    df = 0.05 / span / 3
    return 1 / np.arange(f0, f1, df)


def search(t, f, pmax: float | None = None) -> dict | None:
    """Strongest repeating box-shaped dip in a flattened, binned light curve."""
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    if len(t) < 500:
        return None
    sig = robust_sigma(f)
    f = np.minimum(f, 1 + 3 * sig)                       # flares never help a dip
    y = np.mean(f) - f
    span = t[-1] - t[0]
    periods = period_grid(span, pmax or min(13.0, span / 2.05))
    t0r = t[0]
    pw, t0, dur = _bls(t - t0r, y / sig, periods, np.array(DUR_H) / 24, 5 / 1440)
    # The noise floor of the spectrum rises towards long periods: compare each peak with its neighbourhood.
    k = 301
    pad = np.pad(pw, k // 2, mode="edge")
    base = np.array([np.median(pad[i:i + k]) for i in range(0, len(pw), 25)])
    base = np.interp(np.arange(len(pw)), np.arange(0, len(pw), 25), base)
    res = pw - base
    s = robust_sigma(res)
    i = int(np.argmax(res))
    if s <= 0:
        return None
    # refine around the peak
    p0 = periods[i]
    dp = p0 * p0 * 0.05 / span / 3
    fine = np.linspace(p0 - 2 * dp, p0 + 2 * dp, 81)
    pf, tf, df = _bls(t - t0r, y / sig, fine, np.array([1.0, 1.4, 1.8, 2.2, 2.6, 3.2, 3.8, 4.6, 5.5, 6.5, 8.0]) / 24, 3 / 1440)
    j = int(np.argmax(pf))
    return {"period": float(fine[j]), "t0": float(tf[j] + t0r), "dur": float(df[j]), "sde": float(res[i] / s), "bls": float(pf[j])}


def phase(t, period, t0):
    """Time from the nearest mid-transit, in days."""
    return (t - t0 + period / 2) % period - period / 2


def in_transit(t, period, t0, dur, k: float = 1.0):
    return np.abs(phase(t, period, t0)) < k * dur / 2
