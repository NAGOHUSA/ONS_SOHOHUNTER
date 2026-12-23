"""Track features and the confidence score.

The score is a plain sum of capped components so the UI can show *why* a
track scored what it did. Nothing here is a probability of "being a comet";
it ranks tracks by how much independent evidence supports a real, compact,
smoothly moving object. Thresholds are calibrated by injection-recovery
(``python -m hunter inject``), see docs/TUNING.md.

Components (max points)
    persistence 22   number of detections and how completely they cover the span
    fit         18   scatter about a constant-velocity / constant-acceleration path
    forced      15   signal at the predicted position in frames with NO detection
    compact     15   point-like (comet nucleus / star-like), not a diffuse blob or a streak
    snr         10   typical single-frame significance
    chance      10   expected number of noise alignments this long, here, tonight
    physics     10   speed within the solar escape-speed bound for that distance
Multipliers: frame quality; radial outflow (CME fronts, streamer blobs); far
slower than free fall (drifting coronal structure); dense clutter;
near-sidereal motion. Bonus: comet-group corridor match.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .config import HunterConfig
from .detect import Detections
from .drift import DriftResult
from .geometry import Camera, SunState, escape_speed_px_h
from .preprocess import FrameStack
from .tracking import Track

WEIGHTS = {"persistence": 22.0, "fit": 18.0, "forced": 15.0, "compact": 15.0, "snr": 10.0, "chance": 10.0, "physics": 10.0}


def forced_photometry(track: Track, stack: FrameStack, pad_frames: int = 2) -> dict[str, Any]:
    """Matched-filter SNR at the fitted position in every frame around the
    track, split into frames that contributed a detection and frames that did
    not. A real object keeps showing positive signal in the gaps of its own
    track; a chance alignment of noise peaks does not. Frames just outside
    the track ("pads") are reported separately: an object may genuinely not
    be there yet (field edge, occulter, still too faint).""" 
    lo = max(0, int(track.frames[0]) - pad_frames)
    hi = min(stack.n - 1, int(track.frames[-1]) + pad_frames)
    idx = np.arange(lo, hi + 1)
    px, py = track.predict(stack.hours[idx])
    have = set(track.frames.tolist())
    vals, used, valid = [], [], []
    h, w = stack.fov.shape
    for f, x, y in zip(idx, px, py):
        ok = 1 <= x < w - 2 and 1 <= y < h - 2 and stack.valid_at(int(f), x, y)
        valid.append(bool(ok))
        used.append(int(f) in have)
        if ok:
            vals.append(float(ndi.map_coordinates(stack.snr[int(f)].astype(np.float32), [[y], [x]], order=1)[0]))
        else:
            vals.append(float("nan"))
    vals_a, used_a, valid_a = np.array(vals), np.array(used), np.array(valid)
    span = (idx >= track.frames[0]) & (idx <= track.frames[-1])
    gaps = valid_a & ~used_a & span          # inside the track, no detection
    pads = valid_a & ~span                   # just before / after the track

    def z(mask):
        k = int(mask.sum())
        return (float(np.nansum(vals_a[mask]) / math.sqrt(k)) if k else 0.0), k

    z_gap, n_gap = z(gaps)
    z_pad, n_pad = z(pads)
    return {"frames": idx, "x": px, "y": py, "snr": vals_a, "detected": used_a, "valid": valid_a,
            "n_gap": n_gap, "z_gap": z_gap, "n_pad": n_pad, "z_pad": z_pad,
            "opportunities": int((valid_a & span).sum())}


def local_density(track: Track, pool: list[Detections], radius: float = 48.0) -> float:
    """Pool detections per px^2 per frame near the track (clutter is patchy)."""
    cx, cy = float(np.mean(track.x)), float(np.mean(track.y))
    r = radius + 0.5 * track.displacement
    cnt = sum(int((np.hypot(d.x - cx, d.y - cy) <= r).sum()) for d in pool if len(d))
    return cnt / (math.pi * r * r * max(len(pool), 1))


def spot_reuse(track: Track, stack: FrameStack, pool: list[Detections], radius_px: float = 1.5,
               min_frames: int = 2) -> float:
    """Share of a track's points whose pixel also holds a detection in at least ``min_frames`` other frames,
    at times when the track puts the object somewhere else. A comet passes over a pixel once. A hot pixel, a
    pylon-edge band or a patch of coronal structure lights the same pixels again and again, and noise tracks
    built on them reuse those pixels, often in both directions (CCOR-2 x~640 at 7 Rsun, CCOR-1 inner glare)."""
    from scipy.spatial import cKDTree
    trees = stack.extra.get("_pool_trees")
    if trees is None or len(trees) != len(pool):
        trees = [cKDTree(d.xy) if len(d) else None for d in pool]
        stack.extra["_pool_trees"] = trees
    away = max(4.0, 2.0 * track.mean_gate)
    px, py = track.predict(stack.hours)
    reused = 0
    for f0, x, y in zip(track.frames, track.x, track.y):
        hits = 0
        for f, tree in enumerate(trees):
            if f == int(f0) or tree is None or math.hypot(px[f] - x, py[f] - y) < away:
                continue
            if tree.query_ball_point([x, y], radius_px, return_length=True) > 0:
                hits += 1
                if hits >= min_frames:
                    break
        reused += int(hits >= min_frames)
    return reused / max(len(track), 1)


def edge_fraction(track: Track, stack: FrameStack, within_px: float = 3.0) -> float:
    """Share of a track's points within ``within_px`` of the edge of usable sky (occulter, pylon, field edge).
    The bright or dark band along an edge throws up noise that tracks slide along."""
    dist = stack.extra.get("_fov_dist")
    if dist is None:
        dist = ndi.distance_transform_edt(stack.fov)
        stack.extra["_fov_dist"] = dist
    h, w = dist.shape
    xi = np.clip(np.round(track.x).astype(int), 0, w - 1)
    yi = np.clip(np.round(track.y).astype(int), 0, h - 1)
    return float(np.mean(dist[yi, xi] <= within_px))


def compute_features(track: Track, stack: FrameStack, pool: list[Detections], cam: Camera, sun: SunState,
                     drift: DriftResult, link_stats: dict, cfg: HunterConfig, valid_area_px: float) -> dict[str, Any]:
    fp = forced_photometry(track, stack)
    n = len(track)
    vx, vy = (float(v) for v in track.velocity(track.t_ref))
    speed = math.hypot(vx, vy)
    r = cam.radius_rsun(track.x, track.y, sun.rsun_arcsec)
    gate = float(escape_speed_px_h(float(np.mean(r)), cam, sun))
    mx, my = (float(v) for v in track.predict(track.t_ref))
    rad = np.array([mx - cam.center[0], my - cam.center[1]])
    rad /= max(np.linalg.norm(rad), 1e-9)
    radial_cos = float((vx * rad[0] + vy * rad[1]) / max(speed, 1e-9))
    span_h = float(track.t[-1] - track.t[0])
    sigma_v = cfg.score.sigma_pos_px * math.sqrt(2.0) / max(span_h, 1e-3)
    rho_global = sum(len(d) for d in pool) / max(valid_area_px * len(pool), 1.0)
    rho = max(rho_global, local_density(track, pool))
    p_step = min(1.0, rho * math.pi * track.mean_gate ** 2 * (1 + cfg.track.max_misses))
    expected_chance = float(link_stats.get("n_seed_pairs", 0)) * p_step ** max(n - 2, 0)
    steps = np.hypot(np.diff(track.x), np.diff(track.y)) / np.maximum(np.diff(track.t), 1e-6)
    return {
        "n": n, "span_h": span_h, "opportunities": max(fp["opportunities"], n),
        "coverage": n / max(fp["opportunities"], n),
        "rms": track.rms, "rms_linear": track.rms_linear, "model": track.model,
        "median_snr": float(np.median(track.snr)), "max_snr": float(np.max(track.snr)),
        "streak_frac": float(np.mean(track.elong > cfg.detect.streak_elong)),
        "conc": float(np.median(track.conc)),
        "kepler_ratio": speed * cam.km_per_pixel(sun.dist_au) / 3600.0 / (617.6 / math.sqrt(max(float(np.mean(r)), 1.0))),
        "forced_n": fp["n_gap"], "forced_z": fp["z_gap"], "pad_n": fp["n_pad"], "pad_z": fp["z_pad"],
        "vx": vx, "vy": vy, "speed": speed, "speed_gate": gate, "speed_ratio": speed / max(gate, 1e-9),
        "speed_jitter": float(np.std(steps) / max(np.mean(steps), 1e-9)) if steps.size > 1 else 0.0,
        "r_first": float(r[0]), "r_last": float(r[-1]), "sunward": bool(r[-1] < r[0]),
        "radial_cos": radial_cos,
        "sidereal_sep_sigma": math.hypot(vx - drift.vx, vy - drift.vy) / sigma_v,
        "expected_chance": expected_chance,
        "quality": float(np.mean(stack.quality[track.frames])),
        "flux_ratio": float(np.median(track.flux[-2:]) / max(np.median(track.flux[:2]), 1e-9)),
        "reuse_frac": spot_reuse(track, stack, pool),
        "edge_frac": edge_fraction(track, stack),
        "_forced": fp,
    }


def score_features(f: dict[str, Any], cfg: HunterConfig) -> tuple[float, dict[str, float], list[str]]:
    """Map features to (score 0-100, per-component points, flags)."""
    s = cfg.score
    flags: list[str] = []
    b: dict[str, float] = {}

    length = min(1.0, max(f["n"] - 3, 0) / 4.0) ** 0.8
    b["persistence"] = WEIGHTS["persistence"] * length * (0.5 + 0.5 * f["coverage"])

    b["fit"] = WEIGHTS["fit"] * math.exp(-0.5 * (f["rms"] / (1.6 * s.sigma_pos_px)) ** 2)

    if f["forced_n"] >= 2:      # the track has gaps: is there sub-threshold signal in them?
        b["forced"] = WEIGHTS["forced"] * float(np.clip(f["forced_z"] / 4.0, 0.0, 1.0))
        if f["forced_z"] < 1.0:
            flags.append("no_signal_between_detections")
    else:                       # detected in (nearly) every frame: continuity is the evidence;
        #                         signal just beyond either end is a bonus
        b["forced"] = WEIGHTS["forced"] * (0.6 + 0.4 * float(np.clip(f["pad_z"] / 4.0, 0.0, 1.0)))

    b["snr"] = WEIGHTS["snr"] * float(np.clip((f["median_snr"] - 4.5) / 6.0, 0.0, 1.0))
    b["chance"] = WEIGHTS["chance"] / (1.0 + 3.0 * f["expected_chance"])
    if f["expected_chance"] > 1.0:
        flags.append("chance_alignment_likely")

    if f["speed_ratio"] <= 1.0:
        phys = 1.0
    else:
        phys = math.exp(-3.0 * (f["speed_ratio"] - 1.0))
        flags.append("faster_than_escape_speed")
    phys *= float(np.clip(1.4 - f["speed_jitter"], 0.3, 1.0))
    b["physics"] = WEIGHTS["physics"] * phys

    # Measured on real frames: confirmed comets 0.74-0.80, coronal blobs 0.46-0.65.
    b["compact"] = WEIGHTS["compact"] * float(np.clip((f["conc"] - 0.50) / 0.22, 0.0, 1.0)) * (1.0 - f["streak_frac"])
    if f["streak_frac"] > 0.4:
        flags.append("streak_like")
    diffuse = f["conc"] < 0.62
    if diffuse:
        flags.append("diffuse")

    total = sum(b.values())
    mult = 0.6 + 0.4 * f["quality"]
    if f["quality"] < 0.8:
        flags.append("degraded_frames")
    # Blobs and CME fronts stream outward almost exactly along the radius.
    if f["radial_cos"] > 0.96 and not f["sunward"]:
        mult *= 0.75
        flags.append("radial_outflow")
    # A body near the Sun falls at a good fraction of escape speed; structure
    # drifting with the corona is an order of magnitude slower.
    if diffuse:
        mult *= 0.85
    if f["kepler_ratio"] < 0.12:
        mult *= 0.6
        flags.append("slower_than_freefall")
    if f["expected_chance"] > 10.0:
        mult *= 0.85
        flags.append("dense_clutter")
    if f["sidereal_sep_sigma"] < 3.0:
        mult *= 0.6
        flags.append("near_sidereal")
    # A comet crosses each pixel once. Tracks whose pixels light up again at other times, or that run along
    # the edge of usable sky, are built on fixed structure (hot pixels, pylon bands, coronal patches, inner
    # glare). Replay of 24 CCOR windows (2026-12-15..23): 58 of 64 false strong tracks, 0 of the real comets.
    if f.get("reuse_frac", 0.0) >= s.reuse_max:
        mult *= s.reuse_mult
        flags.append("reused_spots")
    if f.get("edge_frac", 0.0) >= s.edge_max:
        mult *= s.reuse_mult
        flags.append("hugs_mask_edge")
    if f["model"] == "quadratic":
        flags.append("accelerating")
    if f["coverage"] < 0.6:
        flags.append("intermittent")
    return float(np.clip(total * mult, 0.0, 100.0)), {k: round(v, 1) for k, v in b.items()}, flags


def tier(score: float, cfg: HunterConfig) -> str:
    if score >= cfg.score.strong:
        return "strong"
    if score >= cfg.score.possible:
        return "possible"
    return "weak"
