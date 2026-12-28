"""The proof gate: every check a dip must pass before anyone is told about it. Each result says why, in plain words."""
from __future__ import annotations

import math

import numpy as np

from . import search as S

R_EARTH = 0.009168           # solar radii
MIN_SNR, MIN_SDE = 9.0, 6.5
MAX_RE = 20.0                # bigger than this is a star, not a planet
MAX_GLOW = 800e-6           # light lost when a planet goes behind its star; the hottest known ones stay below this. More means a second star
MAX_WAVE = 0.35             # share of the dip that the star's own waves may explain. Real planets: 0.01 at most; pulsing stars 0.5 to 0.9
MAX_DEPTH = 0.25             # share of the light. Used when the star's size is unknown: giant planets of the smallest stars stay below this

CHECKS = {
    "strong": "Clear signal", "repeats": "At least three dips", "even": "Every dip matches", "odd_even": "Odd and even dips match",
    "no_second": "No second eclipse", "size": "Planet-sized", "length": "Right length", "shape": "Flat bottom, not a V",
    "on_star": "Comes from this star", "raw": "Also in the raw data", "calm": "Not the star's own pulse", "not_jolt": "Not a spacecraft jolt",
    "lonely": "No other star does it", "again": "Seen again in another month",
}


def pink_sigma(t, f, period, t0, dur) -> float:
    """Scatter of transit-long averages outside the transits. Unlike plain noise it includes slow wobbles."""
    out = ~S.in_transit(t, period, t0, dur, 2.0)
    k = np.floor(t[out] / dur).astype(np.int64)
    k -= k.min()
    n = np.bincount(k)
    m = np.bincount(k, f[out])[n > 0] / n[n > 0]
    m = m[n[n > 0] >= 0.6 * np.median(n[n > 0])]
    return max(S.robust_sigma(m), S.robust_sigma(f[out]) / math.sqrt(max(1.0, np.median(n[n > 0]))))


def fit_depth(t, f, period, t0, dur):
    """Depth of each transit against its own shoulders. Returns depths, errors, epochs."""
    ph = S.phase(t, period, t0)
    ep = np.round((t - t0) / period).astype(int)
    sig = pink_sigma(t, f, period, t0, dur)
    full = 0.8 * dur / max(np.median(np.diff(t)), 1e-6)
    out = []
    for e in np.unique(ep):
        m = ep == e
        a = m & (np.abs(ph) < 0.4 * dur)
        b = m & (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 2.0 * dur)
        if a.sum() < 0.5 * full or b.sum() < 0.6 * full:
            continue
        out.append((np.median(f[b]) - np.mean(f[a]), sig * math.sqrt(1 + a.sum() / b.sum()), int(e)))
    if not out:
        return np.array([]), np.array([]), np.array([], int)
    d, s, e = zip(*out)
    return np.array(d), np.array(s), np.array(e)


def _wmean(d, s):
    w = 1 / s ** 2
    return float((d * w).sum() / w.sum()), float(1 / math.sqrt(w.sum()))


def max_duration(period: float, rad: float | None, logg: float | None, k: float) -> float:
    """Longest a transit can last (days): a planet crossing the middle of a star of this size and gravity."""
    r = rad or 1.0
    m = (10 ** (logg - 4.438)) * r * r if logg else r
    a = 4.2083 * max(m, 0.08) ** (1 / 3) * period ** (2 / 3)          # in solar radii
    return period / math.pi * math.asin(min(1.0, r * (1 + k) / a))


def vet(lc: dict, hit: dict) -> dict:
    """lc: tess.read(); hit: search.search(). Returns measurements and checks {name: [passed, words]}."""
    P, t0, dur = hit["period"], hit["t0"], hit["dur"]
    t, star = lc["t"], lc["star"]
    mask = S.in_transit(t, P, t0, dur, 1.6)
    flat = S.flatten(t, lc["f"], mask=mask)
    tb, fb = S.rebin(t, flat)
    # better centre and length on the clean curve
    best = None
    for d in np.array([0.7, 0.85, 1.0, 1.15, 1.35, 1.6]) * dur:
        for c in np.linspace(-0.35, 0.35, 15) * dur:
            m = S.in_transit(tb, P, t0 + c, d)
            if 3 <= m.sum() < 0.4 * len(tb):
                q = (np.mean(fb[~m]) - np.mean(fb[m])) * math.sqrt(m.sum())
                if best is None or q > best[0]:
                    best = (q, t0 + c, d)
    if best:
        _, t0, dur = best
    d, s, ep = fit_depth(tb, fb, P, t0, dur)
    ck: dict[str, list] = {}
    res = {"period": P, "t0": t0, "dur_h": dur * 24, "sde": round(hit["sde"], 1), "checks": ck, "n": len(d)}
    if len(d) < 2:
        ck["repeats"] = [False, "Fewer than two complete dips"]
        return res | {"depth": 0.0, "snr": 0.0, "flat": (tb, fb)}
    depth, err = _wmean(d, s)
    snr = depth / err
    crowd = star.get("crowd") or 1.0
    k = math.sqrt(max(depth, 0.0))
    rp = k * star["rad"] / R_EARTH if star.get("rad") else None
    res |= {"depth": depth, "snr": snr, "rp": rp, "flat": (tb, fb), "crowd": crowd}
    ck["strong"] = [snr >= MIN_SNR and hit["sde"] >= MIN_SDE, f"{snr:.0f} times stronger than the noise"]
    ck["repeats"] = [len(d) >= 3, f"{len(d)} complete dips in this month of data"]

    s5 = np.hypot(s, 0.05 * depth)                       # very clear dips still differ by a few percent (trend removal)
    chi = float((((d - np.average(d, weights=1 / s5 ** 2)) / s5) ** 2).sum() / max(1, len(d) - 1))
    share = float(np.max(d / s ** 2) / max(1e-30, (np.abs(d) / s ** 2).sum()))
    weak = int((d / s < 1.0).sum())
    same = chi < 3.5 and share < max(0.62, 1.9 / len(d)) and weak <= 0.2 * len(d)
    ck["even"] = [same, "The dips are all about the same depth" if same else "The dips do not match each other"]

    od, ev = ep % 2 != 0, ep % 2 == 0
    if od.any() and ev.any():
        a, ea = _wmean(d[od], s[od])
        b, eb = _wmean(d[ev], s[ev])
        z = abs(a - b) / math.hypot(ea, eb, 0.03 * depth)
        ck["odd_even"] = [not (z > 3 and abs(a - b) > 0.1 * depth), f"Every other dip: {a * 1e6:,.0f} against {b * 1e6:,.0f} parts per million"]

    # Second eclipse: the deepest other dip at this rhythm, anywhere else in the orbit.
    ph = S.phase(tb, P, t0)
    sec, sec_z = 0.0, 0.0
    base = pink_sigma(tb, fb, P, t0, dur)
    far = np.abs(ph) > 1.5 * dur
    med = float(np.median(fb[far])) if far.any() else 1.0
    steps = np.arange(1.5 * dur + dur / 2, P - 1.5 * dur - dur / 2, dur / 3)
    for c in steps:
        m = np.abs(S.phase(tb, P, t0 + c)) < dur / 2
        if m.sum() < 5:
            continue
        nt = len(np.unique(np.round((tb[m] - t0 - c) / P)))
        v = med - float(np.mean(fb[m]))
        z = v / (base / math.sqrt(nt))
        if z > sec_z:
            sec, sec_z = v, z
    trial = 3.0 + 0.25 * math.log10(max(1, len(steps)))
    ck["no_second"] = [not (sec_z > trial + 0.8 and sec > 0.12 * depth), "Nothing dips in between" if not (sec_z > trial + 0.8 and sec > 0.12 * depth)
                       else "A second, smaller dip in between: two stars eclipsing each other"]
    ck["size"] = [rp is not None and 0.3 < rp < MAX_RE, f"About {rp:.1f} times as wide as Earth" if rp else "The star's size is not known, so neither is the planet's"]

    lim = max_duration(P, star.get("rad"), star.get("logg"), k)
    ck["length"] = [0.12 * lim < dur < 1.6 * lim, f"{dur * 24:.1f} hours; a planet there takes up to {lim * 24:.1f}"]

    # V shape: depth near the edges of the dip compared with its middle, on the unbinned folded curve.
    phu = np.abs(S.phase(t, P, t0))
    fin = np.isfinite(flat)
    mid = fin & (phu < 0.12 * dur)
    edge = fin & (phu > 0.26 * dur) & (phu < 0.36 * dur)
    shape = float((med - np.mean(flat[edge])) / max(1e-9, med - np.mean(flat[mid]))) if mid.sum() > 5 and edge.sum() > 5 else 1.0
    res["shape"] = round(shape, 2)
    ck["shape"] = [not (shape < 0.62 and depth > 0.004 and snr > 15), "The dip has a floor, as a planet's does" if shape >= 0.62 else "Pointed: often two stars grazing each other"]

    # Does the light centre move during the dip? It does when the dip belongs to a neighbour.
    off = z = 0.0
    if np.isfinite(lc["x"]).sum() > 1000:
        for c in (lc["x"], lc["y"]):
            g = np.isfinite(c)
            tr = np.full(len(c), np.nan)
            tr[g] = c[g] - _trend(t[g], c[g], mask[g])
            xb = S.rebin(t, tr)
            i = S.in_transit(xb[0], P, t0, dur, 0.9)
            o = ~S.in_transit(xb[0], P, t0, dur, 2.0)
            if i.sum() < 5:
                continue
            sg = pink_sigma(xb[0], xb[1], P, t0, dur)
            dv = float(np.mean(xb[1][i]) - np.median(xb[1][o]))
            off += (dv / max(depth, 1e-9)) ** 2
            z += (dv / (sg / math.sqrt(len(d)))) ** 2
    off, z = math.sqrt(off), math.sqrt(z)
    res["offset_px"] = round(off, 2)
    ck["on_star"] = [not (z > 4.0 and off > 0.6), "The light centre stays put during the dips" if not (z > 4.0 and off > 0.6)
                     else f"The light shifts about {off * 21:.0f} arcseconds: the dip is on a neighbour"]

    sap = S.rebin(t, S.flatten(t, lc["sap"], mask=mask))
    ds, ss, _ = fit_depth(sap[0], sap[1], P, t0, dur)
    r = _wmean(ds, ss)[0] / depth if len(ds) else 0.0
    ck["raw"] = [0.4 * crowd < r < 1.7, "The same dip is in NASA's unprocessed brightness" if 0.4 * crowd < r < 1.7 else "The dip is not the same in NASA's unprocessed brightness"]

    # A star that pulses or carries spots dips in smooth waves: a wave must not explain the fold as well as a box.
    m = np.isfinite(lc["f"])
    raw_t, raw_f = S.rebin(t[m], lc["f"][m])
    amp = _wave(raw_t, raw_f, P)
    box = _wave_vs_box(tb, fb, P, t0, dur, med)
    calm = amp < 4 * depth and box < 0.75
    own = own_waves(tb, fb, P, t0, dur) if calm else 0.0
    res["waves"] = round(own / max(depth, 1e-9), 2)
    ck["calm"] = [calm and own < MAX_WAVE * depth, "The star itself brightens and fades at this rhythm" if not calm else "The rest of the time the star is steady at this rhythm"
                  if own < MAX_WAVE * depth else "The star brightens and fades by itself, and that makes the dips"]

    mids = t0 + ep * P
    hits = sum(bool(len(lc["dumps"])) and float(np.min(np.abs(lc["dumps"] - x))) < dur / 2 + 0.05 for x in mids)
    expect = min(1.0, len(lc["dumps"]) * (dur + 0.1) / max(1.0, t[-1] - t[0]))
    ck["not_jolt"] = [not (hits >= 0.6 * len(mids) and hits > 2 * expect * len(mids)), "The dips do not line up with the spacecraft's thruster firings"
                      if hits < 0.6 * len(mids) else "The dips line up with the spacecraft's thruster firings"]
    res["mids"] = [round(float(x), 4) for x in mids]
    res["each"] = [[int(e), round(float(x) * 1e6), round(float(y) * 1e6)] for e, x, y in zip(ep, d, s)]
    return res


def _trend(t, c, mask):
    out = np.full(len(t), np.nan)
    for s in S.segments(t):
        out[s] = S._biweight(t[s], c[s], ~mask[s], 0.45)
    return out


def _wave(t, f, P) -> float:
    """Half-height of a smooth wave at this period in the star's unflattened light."""
    X = [np.ones(len(t)), t - t.mean(), (t - t.mean()) ** 2]
    for q in (1, 2):
        X += [np.sin(2 * np.pi * q * t / P), np.cos(2 * np.pi * q * t / P)]
    b = np.linalg.lstsq(np.array(X).T, f, rcond=None)[0]
    return float(max(np.hypot(b[3], b[4]), np.hypot(b[5], b[6])))


def _wave_vs_box(t, f, P, t0, dur, med) -> float:
    """Improvement from a two-harmonic wave as a share of the improvement from the box."""
    m = S.in_transit(t, P, t0, dur)
    box = np.where(m, np.mean(f[m]), np.mean(f[~m]))
    X = [np.ones(len(t))]
    for q in (1, 2):
        X += [np.sin(2 * np.pi * q * t / P), np.cos(2 * np.pi * q * t / P)]
    A = np.array(X).T
    w = A @ np.linalg.lstsq(A, f, rcond=None)[0]
    tot = float(((f - f.mean()) ** 2).sum())
    return (tot - float(((f - w) ** 2).sum())) / max(1e-30, tot - float(((f - box) ** 2).sum()))


def own_waves(t, f, period, t0, dur, waves: int = 3) -> float:
    """Depth of the dip that the star's own waves would make. The waves are fitted only to the light between the dips, so a planet
    (steady light, then a dip) gives about zero, and a pulsing star gives its own dip back. TIC 151267250 and TIC 415224879 were
    kept under Waiting because the search, which starts at 0.6 days, had caught every third pulse."""
    out = ~S.in_transit(t, period, t0, dur, 1.3) & np.isfinite(f)
    if out.sum() < 300:
        return 0.0
    x, y = t[out] - t[0], f[out] - np.mean(f[out])
    fr = np.arange(1.2, 24.0, 0.2 / max(1.0, t[-1] - t[0]))
    picked: list[float] = []
    left = y
    for _ in range(waves):
        pw = np.empty(len(fr))
        for a in range(0, len(fr), 256):                     # in blocks: the whole table would need too much memory
            z = np.exp(-2j * np.pi * fr[a:a + 256, None] * x[None, :]) @ left
            pw[a:a + 256] = np.abs(z)
        if pw.max() < 4.5 * np.median(pw):                   # nothing stands out: the star is quiet
            break
        picked.append(float(fr[int(np.argmax(pw))]))
        A = _waves(x, picked)
        left = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    if not picked:
        return 0.0
    c = np.linalg.lstsq(_waves(x, picked), y, rcond=None)[0]
    model = _waves(t - t[0], picked) @ c
    m = S.in_transit(t, period, t0, dur, 0.8)
    return float(np.mean(model[out]) - np.mean(model[m])) if m.sum() > 5 else 0.0


def _waves(x, freqs):
    return np.array([np.ones(len(x))] + [g(2 * np.pi * q * x) for q in freqs for g in (np.sin, np.cos)]).T


def second_dips(lc: dict, period: float, t0: float, dur: float) -> np.ndarray:
    """Depth and error of whatever happens at every other point of the orbit (steps of a third of a dip), for stacking."""
    t = lc["t"]
    tb, fb = S.rebin(t, S.flatten(t, lc["f"], mask=S.in_transit(t, period, t0, dur, 1.6) | S.in_transit(t, period, t0 + period / 2, dur, 1.6)))
    n = max(6, int(round(3 * period / dur)))
    med = float(np.median(fb[~S.in_transit(tb, period, t0, dur, 2.0)]))
    base = pink_sigma(tb, fb, period, t0, dur)
    out = np.zeros((n, 2))
    for i in range(n):
        m = S.in_transit(tb, period, t0 + period * i / n, dur)
        k = len(np.unique(np.round((tb[m] - t0 - period * i / n) / period)))
        out[i] = (med - float(np.mean(fb[m])), base / math.sqrt(k)) if k >= 2 and m.sum() > 5 else (0.0, 1e9)
    return out


def hidden_second(profiles: list[np.ndarray], dur: float, period: float) -> tuple[float, float, float]:
    """All months together: depth, S/N and place (0 to 1) of the strongest second dip. One noisy month hides what five show."""
    n = min(len(p) for p in profiles)
    a = np.array([p for p in profiles if len(p) == n])
    w = 1 / a[:, :, 1] ** 2
    d = (a[:, :, 0] * w).sum(0) / w.sum(0)
    z = d * np.sqrt(w.sum(0))
    x = np.arange(n) / n
    z[np.minimum(x, 1 - x) * period < 1.5 * dur] = 0
    i = int(np.argmax(z))
    return float(d[i]), float(z[i]), float(x[i])


def repeat_in(lc: dict, sig: dict) -> dict | None:
    """Look for the same dip in another month. Searches every phase at the found period (small period error adds up over years)."""
    P, dur = sig["period"], sig["dur_h"] / 24
    t = lc["t"]
    if len(t) < 5000:
        return None
    # First pass finds where the dips are, second pass measures them with the trend kept away from them.
    tb, fb = S.rebin(t, S.flatten(t, lc["f"]))
    err = 0.02 * dur * P / max(P, 27) + 0.15 * dur * P / 27
    ps = np.linspace(P - err, P + err, 41)
    ok = np.isfinite(fb)
    sg = S.robust_sigma(fb[ok])
    y = (np.mean(fb[ok]) - np.minimum(fb[ok], 1 + 3 * sg)) / sg
    pw, t0, _ = S._bls(tb[ok] - tb[0], y, ps, np.array([dur]), 3 / 1440)
    i = int(np.argmax(pw))
    p, c = float(ps[i]), float(t0[i] + tb[0])
    flat = S.flatten(t, lc["f"], mask=S.in_transit(t, p, c, dur, 1.6))
    tb, fb = S.rebin(t, flat)
    d, s, ep = fit_depth(tb, fb, p, c, dur)
    if len(d) < 2:
        return None
    depth, e = _wmean(d, s)
    return {"sector": lc["sector"], "n": len(d), "depth": depth, "err": e, "snr": depth / e, "t0": c, "period": p,
            "ok": bool(depth / e >= 5.5 and abs(depth / sig["depth"] - 1) < max(0.35, 3 * math.hypot(e, sig["depth"] / sig["snr"]) / sig["depth"]))}
