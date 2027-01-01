"""Injection-recovery: measure what the pipeline actually finds.

Synthetic comets (Gaussian PSF, physically plausible speeds, mostly
sun-ward) are added to *real* frames at a chosen single-frame SNR, the full
pipeline is run, and recovered tracks are matched to the truth. The output
is a recall table by SNR plus the number of candidates that match nothing
injected (the false-candidate load on that real background).

This is the only honest basis for a statement like "finds X % of SNR-6
comets": it is measured on the same data, noise, clutter and gaps the
hunter faces, and it must be re-run whenever a threshold changes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from . import geometry as G
from .config import INSTRUMENTS, HunterConfig, for_instrument
from .pipeline import run_window
from .preprocess import build_stack, stack_from_arrays
from .sources.base import FrameRef

MF_GAIN_CACHE: dict[tuple[float, float, float], float] = {}


def matched_filter_gain(psf_sigma_true: float, psf_sigma: float, bg_sigma: float) -> float:
    """Peak response of the pipeline's filter to a unit-amplitude Gaussian."""
    key = (psf_sigma_true, psf_sigma, bg_sigma)
    if key not in MF_GAIN_CACHE:
        s0 = psf_sigma_true ** 2
        MF_GAIN_CACHE[key] = s0 / (s0 + psf_sigma ** 2) - s0 / (s0 + bg_sigma ** 2)
    return MF_GAIN_CACHE[key]


@dataclass
class Injected:
    snr: float
    t0: float            # hours, first frame it exists in
    t1: float
    x0: float
    y0: float
    vx: float
    vy: float
    ax: float = 0.0
    ay: float = 0.0

    def pos(self, t):
        dt = np.asarray(t, float) - self.t0
        return self.x0 + self.vx * dt + 0.5 * self.ax * dt * dt, self.y0 + self.vy * dt + 0.5 * self.ay * dt * dt


def draw_population(rng: np.random.Generator, n: int, snrs: Sequence[float], stack, cam: G.Camera, sun: G.SunState,
                    min_frames: int = 8) -> list[Injected]:
    """Random comets: start anywhere in the field, move at 0.3-0.9 of the
    local escape speed, heading within +-70 deg of the Sun-ward direction
    (80 %) or anywhere (20 %)."""
    out: list[Injected] = []
    ys, xs = np.nonzero(stack.fov)
    span = stack.hours[-1]
    tries = 0
    while len(out) < n and tries < n * 200:
        tries += 1
        i = rng.integers(xs.size)
        x0, y0 = float(xs[i]), float(ys[i])
        r = float(cam.radius_rsun(x0, y0, sun.rsun_arcsec))
        v_esc = G.V_ESC_SURFACE_KMS / math.sqrt(max(r, 1.0)) * 3600.0 / cam.km_per_pixel(sun.dist_au)
        speed = v_esc * rng.uniform(0.3, 0.9)
        to_sun = math.atan2(cam.center[1] - y0, cam.center[0] - x0)
        ang = to_sun + math.radians(rng.uniform(-70, 70)) if rng.random() < 0.8 else rng.uniform(0, 2 * math.pi)
        t0 = float(rng.uniform(0, span * 0.5))
        dur = float(rng.uniform(1.6, span - t0)) if span - t0 > 1.6 else span - t0
        c = Injected(float(snrs[len(out) % len(snrs)]), t0, t0 + dur, x0, y0, speed * math.cos(ang), speed * math.sin(ang))
        fr = np.nonzero((stack.hours >= c.t0) & (stack.hours <= c.t1))[0]
        px, py = c.pos(stack.hours[fr])
        ok = [stack.valid_at(int(f), float(x), float(y)) for f, x, y in zip(fr, px, py)]
        if sum(ok) >= min_frames and all(math.hypot(px[0] - o.x0, py[0] - o.y0) > 40 for o in out):
            out.append(c)
    return out


def inject(stack, comets: Sequence[Injected], cfg: HunterConfig, psf_sigma: float = 0.8) -> np.ndarray:
    """Return a copy of ``stack.data`` with the comets added."""
    data = stack.data.copy()
    gain = matched_filter_gain(psf_sigma, cfg.detect.psf_sigma, cfg.detect.bg_sigma)
    tile = cfg.detect.noise_tile
    grid = stack.extra["noise_grid"]
    h, w = stack.fov.shape
    yy, xx = np.mgrid[-4:5, -4:5]
    for c in comets:
        for k in np.nonzero((stack.hours >= c.t0) & (stack.hours <= c.t1))[0]:
            x, y = (float(v) for v in c.pos(stack.hours[k]))
            xi, yi = int(round(x)), int(round(y))
            if not (5 <= xi < w - 5 and 5 <= yi < h - 5) or not stack.valid_at(int(k), x, y):
                continue
            sig = float(grid[k, min(yi // tile, grid.shape[1] - 1), min(xi // tile, grid.shape[2] - 1)])
            amp = c.snr * sig / gain
            psf = amp * np.exp(-((xx - (x - xi)) ** 2 + (yy - (y - yi)) ** 2) / (2 * psf_sigma ** 2))
            data[k, yi - 4:yi + 5, xi - 4:xi + 5] += psf.astype(np.float32)
    # 8-bit products saturate; calibrated float frames (CCOR) do not
    return np.clip(data, 0, 255) if float(stack.data.max()) <= 255.0 else data


def match_truth(cands: Sequence[dict], comets: Sequence[Injected], t0_iso_hours, tol_px: float = 2.5):
    """For each injected comet: best-scoring candidate that follows it at
    >= 3 epochs. Returns (per-comet best candidate or None, set of matched candidate ids)."""
    found: list[dict | None] = []
    used: set[str] = set()
    for c in comets:
        best = None
        for cand in cands:
            hits = 0
            for p in cand["positions"]:
                t = t0_iso_hours(p["t"])
                if c.t0 - 1e-6 <= t <= c.t1 + 1e-6:
                    x, y = c.pos(t)
                    hits += math.hypot(p["x"] - x, p["y"] - y) <= tol_px
            if hits >= 3 and (best is None or cand["score"] > best["score"]):
                best = cand
        found.append(best)
        if best:
            used.add(best["id"])
    return found, used


def run_injection(instrument: str, refs: Sequence[FrameRef], paths: Sequence[Path], cfg: HunterConfig, *,
                  snrs: Sequence[float] = (4.0, 5.0, 6.0, 8.0, 12.0), per_trial: int = 10, trials: int = 3,
                  seed: int = 1, sun: G.SunState | None = None) -> dict:
    icfg = for_instrument(cfg, instrument)
    inst = INSTRUMENTS[instrument]
    times = [r.time for r in refs]
    from .pipeline import sun_from_header
    from .preprocess import header_geometry
    geom = header_geometry(paths, inst)
    sun = sun or sun_from_header(geom) or G.sun_state_meeus(times[len(times) // 2], inst.observer_fraction)
    base = build_stack(paths, times, inst, sun.rsun_arcsec, icfg.detect, geom)
    base.extra["geom"] = geom
    cam = G.Camera(inst.plate_scale, base.sun_center, geom["roll_deg"] if geom else 0.0, inst.size)
    center = base.sun_center if base.sun_center_source in ("marker", "header") else None

    from .timeutil import parse_iso

    def hours_of(s: str) -> float:
        return (parse_iso(s) - times[0]).total_seconds() / 3600.0

    baseline = run_window(instrument, refs, paths, cfg, sun=sun, stack=base, stacked=False).report
    base_ids = {c["id"]: c for c in baseline["candidates"]}

    rng = np.random.default_rng(seed)
    rows = []
    false_counts = {"strong": [], "possible": []}
    for _ in range(trials):
        comets = draw_population(rng, per_trial, snrs, base, cam, sun)
        data = inject(base, comets, icfg)
        st = stack_from_arrays(data, times, base.names, inst, sun.rsun_arcsec, icfg.detect, center,
                               center_source=base.sun_center_source if center else None)
        rep = run_window(instrument, refs, paths, cfg, sun=sun, stack=st, stacked=False).report
        found, used = match_truth(rep["candidates"], comets, hours_of)
        for c, hit in zip(comets, found):
            rows.append({"snr": c.snr, "speed_px_h": round(math.hypot(c.vx, c.vy), 1), "frames": int(((base.hours >= c.t0) & (base.hours <= c.t1)).sum()),
                         "found": hit is not None, "score": hit["score"] if hit else None, "tier": hit["tier"] if hit else None})
        others = [c for c in rep["candidates"] if c["id"] not in used]
        for tname in false_counts:
            false_counts[tname].append(sum(c["tier"] == tname for c in others))

    table = []
    for s in snrs:
        sel = [r for r in rows if r["snr"] == s]
        if sel:
            table.append({"snr": s, "injected": len(sel),
                          "linked": round(sum(r["found"] for r in sel) / len(sel), 2),
                          "possible_or_better": round(sum(r["tier"] in ("possible", "strong") for r in sel) / len(sel), 2),
                          "strong": round(sum(r["tier"] == "strong" for r in sel) / len(sel), 2)})
    return {"instrument": instrument, "window": baseline["window"], "trials": trials, "per_trial": per_trial,
            "recall_by_snr": table,
            "background": {"strong": sum(c["tier"] == "strong" for c in base_ids.values()),
                           "possible": sum(c["tier"] == "possible" for c in base_ids.values()),
                           "note": "candidates on the un-injected window (includes any real objects)"},
            "unmatched_with_injection": {k: round(float(np.mean(v)), 1) for k, v in false_counts.items()},
            "rows": rows}


# Weekly accuracy check: a thin window is not a detection regression, and a
# handful of injections lets one miss flip the 60 % bright-comet gate.
ACCURACY_HOURS = 8.0
ACCURACY_MIN_FRAMES_8H = 24         # default floor for the usual 8-hour window
ACCURACY_FRAME_FILL = 0.75          # share of the camera's nominal frames, capped by the default
ACCURACY_MIN_RECALL = 0.6
ACCURACY_BRIGHT_SNR = (8.0, 12.0)
ACCURACY_TRIALS = 10                # 10 trials x 10 comets / 5 SNR bins = 20 per bin
ACCURACY_PER_TRIAL = 10


def accuracy_min_frames(instrument: str, hours: float = ACCURACY_HOURS, override: int | None = None) -> int:
    """Frames needed before the injection-recovery check is trusted.

    Default is 24 frames in the usual 8-hour window, scaled with ``hours``
    and with the camera cadence (75 % of the nominal count), whichever is
    smaller. CCOR and LASCO both land on 24 for 8 hours; a slower camera
    gets a lower floor. ``override`` replaces that number.
    """
    if override is not None:
        return max(1, int(override))
    scaled = max(6, int(round(ACCURACY_MIN_FRAMES_8H * float(hours) / ACCURACY_HOURS)))
    cadence = INSTRUMENTS[instrument].cadence_min
    expected = float(hours) * 60.0 / cadence
    cadence_floor = max(6, int(round(expected * ACCURACY_FRAME_FILL)))
    return min(scaled, cadence_floor)


def insufficient_result(instrument: str, frames: int, min_frames: int, hours: float,
                        errors: Sequence[str] | None = None) -> dict:
    """JSON written when the window is too thin to judge recall."""
    return {"instrument": instrument, "status": "insufficient",
            "reason": f"only {frames} frames in the {hours:g}-hour window (need {min_frames})",
            "frames": frames, "min_frames": min_frames, "hours": hours,
            "errors": list(errors or [])[:8], "recall_by_snr": []}


def judge_camera(result: dict, *, min_recall: float = ACCURACY_MIN_RECALL) -> dict:
    """Pass / fail / insufficient for one camera's injection-recovery JSON.

    ``fail_job`` is true only for a real recall miss. Thin data is reported
    and does not fail that camera.
    """
    if result.get("status") == "insufficient":
        return {"instrument": result.get("instrument"), "status": "insufficient",
                "fail_job": False, "reason": result.get("reason", "insufficient data"),
                "frames": result.get("frames"), "min_frames": result.get("min_frames")}
    rows = {r["snr"]: r for r in result.get("recall_by_snr") or []}
    bright = [rows[s]["possible_or_better"] for s in ACCURACY_BRIGHT_SNR if s in rows]
    frames = (result.get("window") or {}).get("frames", result.get("frames"))
    if bright and min(bright) < min_recall:
        recall = min(bright)
        return {"instrument": result.get("instrument"), "status": "fail", "fail_job": True,
                "recall": recall, "frames": frames,
                "reason": f"recall for SNR>=8 fell to {recall:.2f}: check thresholds / upstream format"}
    return {"instrument": result.get("instrument"), "status": "pass", "fail_job": False,
            "frames": frames, "reason": "bright-comet recall holds"}


def judge_run(results: Sequence[dict], *, min_recall: float = ACCURACY_MIN_RECALL) -> dict:
    """Combine per-camera verdicts.

    One thin camera does not fail the run. If every camera is thin, the run
    must not pass as green: ``fail_job`` is true and ``all_insufficient`` is set.
    """
    cameras = [judge_camera(r, min_recall=min_recall) for r in results]
    statuses = [c["status"] for c in cameras]
    all_insufficient = bool(statuses) and all(s == "insufficient" for s in statuses)
    any_fail = any(c["fail_job"] for c in cameras)
    if all_insufficient:
        return {"status": "insufficient", "fail_job": True, "all_insufficient": True,
                "reason": "WARNING: all cameras have insufficient data for the accuracy check",
                "cameras": cameras}
    if any_fail:
        failed = [c["instrument"] for c in cameras if c["fail_job"]]
        return {"status": "fail", "fail_job": True, "all_insufficient": False,
                "reason": "bright-comet recall failed for " + ", ".join(str(x) for x in failed),
                "cameras": cameras}
    thin = [c["instrument"] for c in cameras if c["status"] == "insufficient"]
    reason = "accuracy check passed"
    if thin:
        reason += "; insufficient data for " + ", ".join(str(x) for x in thin)
    return {"status": "pass", "fail_job": False, "all_insufficient": False,
            "reason": reason, "cameras": cameras}


def judge_coverage(rows: Sequence[dict]) -> dict:
    """Frame-count gate for the weekly run.

    ``rows`` are ``{instrument, frames, min_frames}``. One thin camera is
    reported and ignored. If every camera is thin, ``fail_job`` is true so
    the workflow cannot finish green.
    """
    cameras = []
    for row in rows:
        thin = int(row["frames"]) < int(row["min_frames"])
        cameras.append({"instrument": row["instrument"], "frames": row["frames"],
                        "min_frames": row["min_frames"],
                        "status": "insufficient" if thin else "ok"})
    all_insufficient = bool(cameras) and all(c["status"] == "insufficient" for c in cameras)
    if all_insufficient:
        return {"status": "insufficient", "fail_job": True, "all_insufficient": True,
                "reason": "WARNING: all cameras have insufficient data for the accuracy check",
                "cameras": cameras}
    thin = [c["instrument"] for c in cameras if c["status"] == "insufficient"]
    reason = "every camera has enough frames for the accuracy check"
    if thin:
        reason = "insufficient data (not a failure): " + ", ".join(str(x) for x in thin)
    return {"status": "pass", "fail_job": False, "all_insufficient": False,
            "reason": reason, "cameras": cameras}
