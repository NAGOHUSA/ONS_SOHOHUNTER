"""Second look: is a faint CCOR find also there in the other NOAA camera?

CCOR-1 (geostationary orbit) and CCOR-2 (about 1.5 million km closer to the Sun) take a picture every 15
minutes each. A comet near the Sun is in both, at places that follow from where the two spacecraft are. Noise,
detector faults, cosmic rays and debris near one spacecraft are not. So the path found in one camera is carried
over to the other and the light along it added up there, on pictures the search never used to pick that path.

This only ever speaks *for* a find. Not being seen proves little: the other camera may be noisier there, the
comet may be too faint for it, or behind its occulter. A comet that fades (2026-12-31) keeps its confirmation.

The pointing in the NOAA headers is off by a few pixels, differently in each camera. Both cameras see the same
stars, so the difference is measured on them in frames taken at the same time (``star_shift``) and taken out.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import ndimage as ndi

from . import geometry as G
from .config import INSTRUMENTS, HunterConfig, for_instrument
from .followup import AFTER_H, BEFORE_H, _specks, path_at
from .preprocess import FrameStack
from .report import write_json
from .sources.ccor_swpc import load_sidecar
from .stacksearch import _clean_cube
from .timeutil import iso, parse_iso

log = logging.getLogger("hunter")

OTHER = {"CCOR1": "CCOR2", "CCOR2": "CCOR1"}
RSUN_AU = G.RSUN_AU
VERSION = 1              # raise it to have every kept result worked out again
MIN_FRAMES = 6
MIN_SIGMA = 4.0
KEEP_H = 24.0             # older finds are no news any more
MIN_PATHS = 80            # fewer comparison paths than this (edge of the picture) prove nothing
REACH = 2                 # px the carried-over path may be off (the stars agree to 0.3 px, the path itself is known to 1 to 2)
SIDE = 45                 # px around the path that serve as comparison
FAR = 1.0e6              # "depth" of a star in solar radii


def camera(geom: dict[str, Any], pad_top: int = 32) -> G.Camera:
    """Camera of one frame from its header sidecar."""
    cx, cy = geom["sun_center"]
    return G.Camera(geom["plate_scale"], (cx, cy + pad_top), geom["roll_deg"], 1024,
                    tuple(geom["radial"]) if geom.get("radial") else None)


def carry_over(x, y, cam_a: G.Camera, obs_a, cam_b: G.Camera, obs_b, depth_rsun: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Pixels of camera A -> pixels of camera B for something ``depth_rsun`` behind (+) or in front of (-) the Sun.

    The two spacecraft are nearly on one line with the Sun (2026-12-31: 0.0090 AU along it, 0.0010 AU across), so
    24 solar radii of depth move the result by 0.2 px only: a comet's unknown depth does not matter."""
    xi, eta = cam_a.pixel_to_offsets(x, y)
    a = np.asarray(obs_a, float)
    dist = float(np.linalg.norm(a))
    s = -a / dist
    east = np.cross([0.0, 0.0, 1.0], s)
    east /= np.linalg.norm(east)
    north = np.cross(s, east)
    body = a + (dist + depth_rsun * RSUN_AU) * (s + np.multiply.outer(np.atleast_1d(xi), east) + np.multiply.outer(np.atleast_1d(eta), north))
    return cam_b.offsets_to_pixel(*G.helio_to_offsets(body, np.asarray(obs_b, float)))


def _stars(img: np.ndarray, pad_top: int, sigma: float = 7.0, most: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Brightest compact spots of one (unpadded) picture, in padded pixels."""
    ok = ndi.binary_erosion(img != 0, iterations=8)
    hp = np.where(ok, ndi.gaussian_filter(img, 0.8) - ndi.gaussian_filter(img, 3.0), 0.0)
    med = ndi.uniform_filter(np.abs(hp), 48) / np.maximum(ndi.uniform_filter(ok.astype(np.float32), 48), 0.05) * 1.25     # mean |x| -> sigma
    z = hp / np.maximum(med, 1e-6)
    y, x = np.nonzero((z == ndi.maximum_filter(z, 5)) & (z > sigma) & ok)
    keep = np.argsort(-z[y, x])[:most]
    y, x = y[keep], x[keep]
    fx, fy = [], []
    for j, i in zip(y, x):
        b = np.clip(hp[j - 1:j + 2, i - 1:i + 2], 0, None)
        t = float(b.sum())
        fx.append(i + float((b.sum(0) * (-1, 0, 1)).sum()) / t)
        fy.append(j + float((b.sum(1) * (-1, 0, 1)).sum()) / t)
    return np.array(fx), np.array(fy) + pad_top


def star_shift(pairs: Sequence[tuple[np.ndarray, dict, np.ndarray, dict]], pad_top: int = 32, reach: float = 14.0) -> tuple[tuple[float, float] | None, int]:
    """What has to be added to a position carried over from A to B so that the stars agree: median (dx, dy) and
    the number of star pairs behind it. ``pairs`` are (image A, header A, image B, header B) taken at about the
    same time. ``None`` when the stars do not single out one shift."""
    dx, dy = [], []
    for img_a, ga, img_b, gb in pairs:
        (xa, ya), (xb, yb) = _stars(img_a, pad_top), _stars(img_b, pad_top)
        if len(xa) < 10 or len(xb) < 10:
            continue
        x, y = carry_over(xa, ya, camera(ga, pad_top), ga["observer_hae_au"], camera(gb, pad_top), gb["observer_hae_au"], FAR)
        ex, ey = xb[None] - x[:, None], yb[None] - y[:, None]
        m = np.hypot(ex, ey) < reach
        dx.append(ex[m])
        dy.append(ey[m])
    if not dx:
        return None, 0
    dx, dy = np.concatenate(dx), np.concatenate(dy)
    if len(dx) < 20:
        return None, 0
    near = (np.hypot(dx[None] - dx[:, None], dy[None] - dy[:, None]) < 1.0).sum(1)       # true pairs pile up at one shift
    k = int(near.argmax())
    got = np.hypot(dx - dx[k], dy - dy[k]) < 1.2
    chance = len(dx) * (1.2 / reach) ** 2                                               # wrong pairs spread over the whole circle
    if got.sum() < max(15, 4.0 * chance):
        return None, int(got.sum())
    return (float(np.median(dx[got])), float(np.median(dy[got]))), int(got.sum())



def _cuts(stack: FrameStack, ks: Sequence[int], x, y, cfg: HunterConfig, size: int = SIDE + 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Little pictures that move along with the path: clipped significance, where it counts, cosmic rays."""
    p = cfg.stacked
    cube, wt = _clean_cube(stack, None, None, replace(p, clip=1e6))
    ks = list(ks)
    specks = _specks(np.where(wt[ks] > 0, cube[ks], 0.0), p.speck_sigma)
    n, w = len(ks), 2 * size + 1
    v, ok, hit = np.zeros((n, w, w), np.float32), np.zeros((n, w, w), bool), np.zeros((n, w, w), bool)
    for i, k in enumerate(ks):
        jj, ii = np.rint(y[i]) + np.arange(-size, size + 1), np.rint(x[i]) + np.arange(-size, size + 1)
        a, b = (jj >= 0) & (jj < cube.shape[1]), (ii >= 0) & (ii < cube.shape[2])
        src, dst = np.ix_(jj[a].astype(int), ii[b].astype(int)), np.ix_(a, b)
        v[i][dst], ok[i][dst], hit[i][dst] = np.clip(cube[k][src], -p.clip, p.clip), wt[k][src] > 0, specks[i][src]
    return v, ok, hit


def judge(v: np.ndarray, ok: np.ndarray, hit: np.ndarray) -> dict[str, Any]:
    """Strongest sum in the middle of the cuts, over the whole stretch or half of it (a faint comet is often bright
    enough for a part of it only), against the same choice made at every other place in the cuts."""
    n = len(v)
    half = max(MIN_FRAMES, math.ceil(n / 2))
    parts = [(0, n)] + ([(a, a + half) for a in sorted({*range(0, n - half, max(1, half // 3)), n - half})] if half < n else [])
    best = np.full(v.shape[1:], -9.0)
    for a, b in parts:
        o, c = ok[a:b], ok[a:b] & ~hit[a:b]
        use = np.where(c.sum(0) >= 0.5 * o.sum(0), c, o)              # hits are left out, unless the thing itself is that bright
        m = use.sum(0)
        best = np.maximum(best, np.where(m >= max(MIN_FRAMES, 0.6 * (b - a)), (v[a:b] * use).sum(0) / np.sqrt(np.maximum(m, 1)), -9.0))
    top = ndi.maximum_filter(best, 2 * REACH + 1)
    mid = v.shape[1] // 2
    if top[mid, mid] <= -9.0:
        return {"frames": n, "usable": False}
    beside = []
    for r in range(9, SIDE + 1, 6):
        for a in np.arange(0, 2 * math.pi, 6.0 / r):
            t = top[mid + round(r * math.sin(a)), mid + round(r * math.cos(a))]
            if t > -9.0:
                beside.append(float(t))
    s = float(top[mid, mid])
    return {"frames": n, "usable": True, "sigma": round(s, 1), "paths": len(beside),
            "beside": round(max(beside), 1) if beside else None, "better": int(np.sum(np.array(beside) >= s))}


def seen(m: dict[str, Any]) -> bool:
    """Beats every path beside it, and by itself is more than a wobble."""
    return bool(m.get("usable")) and m["sigma"] >= MIN_SIGMA and m["paths"] >= MIN_PATHS and m["better"] == 0


def look(positions: list[dict[str, Any]], inst: str, gather, load, cfg: HunterConfig, now: datetime) -> dict[str, Any] | None:
    """The path ``positions`` of camera ``inst`` in the other camera. ``None``: frames or stars are missing.
    ``gather`` and ``load`` are the ones the follow-up scan uses (hunter/followup.py)."""
    other = OTHER[inst]
    t0, t1 = parse_iso(positions[0]["t"]), parse_iso(positions[-1]["t"])
    mid = t0 + (t1 - t0) / 2
    pics = {}
    for c in (inst, other):
        refs, paths = gather(c, t0 - timedelta(hours=1), min(t1 + timedelta(hours=1), now))
        pics[c] = {r.time.replace(second=0, microsecond=0): p for r, p in zip(refs, paths)}
    both = sorted(set(pics[inst]) & set(pics[other]), key=lambda t: abs(t - mid))[:3]
    if not both:
        return None
    pad = INSTRUMENTS[inst].pad_top
    pairs = []
    for t in both:
        pair = [q for c in (inst, other) for q in (load_pixels(pics[c][t]), load_sidecar(pics[c][t]))]
        if all(q is not None for q in pair) and all(g.get("observer_hae_au") and g.get("sun_center") for g in (pair[1], pair[3])):
            pairs.append(tuple(pair))
    shift, n = star_shift(pairs, pad) if pairs else (None, 0)
    if shift is None:
        return None
    stack = load(other, t0 - timedelta(hours=BEFORE_H), min(t1 + timedelta(hours=AFTER_H), now))
    if stack is None:
        return None
    slack = timedelta(minutes=1)
    ks = [k for k, t in enumerate(stack.times) if t0 - slack <= t <= t1 + slack]
    if len(ks) < MIN_FRAMES:
        return None
    ga, gb = pairs[0][1], pairs[0][3]
    x, y = path_at(positions, [stack.times[k] for k in ks])
    x, y = carry_over(x, y, camera(ga, pad), ga["observer_hae_au"], camera(gb, pad), gb["observer_hae_au"])
    return {**judge(*_cuts(stack, ks, x + shift[0], y + shift[1], for_instrument(cfg, other))), "stars": n}


def load_pixels(path) -> np.ndarray | None:
    try:
        with np.load(path) as z:
            return z["img"]
    except (OSError, ValueError, KeyError):
        return None


def second_look(root: Path, entries: list[dict[str, Any]], positions: dict[str, list[dict]], gather, load, cfg: HunterConfig,
                now: datetime | None = None, limit: int = 8) -> dict[str, int]:
    """Check the faint-comet search's CCOR finds of the last day and note the result as ``second``. One the other
    camera shows is worth a look at once, also when it was still on watch or had failed the follow-up scan (a comet
    that fades fails that). Nothing is ever taken away here: a find it does not show stays exactly what it was."""
    now = now or datetime.now(timezone.utc)
    store = Path(root) / "second_camera.json"
    try:
        kept = json.loads(store.read_text())["checks"]
    except (OSError, ValueError, KeyError):
        kept = {}
    out, count = {}, {"checked": 0, "seen": 0, "not_seen": 0, "no_view": 0}
    for e in entries:
        pos = positions.get(e["id"], ())
        if e["class"] != "candidate" or e.get("cleared") or e["instrument"] not in OTHER or e.get("method") != "stacked" or e.get("joint") or len(pos) < MIN_FRAMES:
            continue
        if now - parse_iso(pos[-1]["t"]) > timedelta(hours=KEEP_H):
            continue
        old, last = kept.get(e["id"]), parse_iso(pos[-1]["t"])
        same = old and old.get("version") == VERSION and old.get("path") == [pos[0]["t"], pos[-1]["t"], len(pos)]
        if same and (old["state"] != "no_view" or now - parse_iso(old["at"]) < timedelta(minutes=50)):
            rec = old
        elif count["checked"] >= limit:
            continue
        else:
            count["checked"] += 1
            try:
                m = look(list(pos), e["instrument"], gather, load, cfg, now)
            except Exception as err:
                log.warning("second camera for %s not possible: %s", e["id"], type(err).__name__)
                m = None
            state = "no_view" if not m or not m["usable"] else "seen" if seen(m) else "not_seen"
            rec = {"version": VERSION, "at": iso(now), "path": [pos[0]["t"], pos[-1]["t"], len(pos)], **(m or {}), "state": state}
        out[e["id"]] = rec
        count[rec["state"]] += 1
        e["second"] = {"camera": OTHER[e["instrument"]], "state": rec["state"], **{k: rec[k] for k in ("sigma", "beside", "paths") if k in rec}}
        if rec["state"] == "seen" and not e["look"]:
            e["look"], e["why"] = True, []
    write_json(store, {"generated_at": iso(now), "checks": out})
    return count
