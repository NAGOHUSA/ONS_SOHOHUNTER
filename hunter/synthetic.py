"""Deterministic synthetic LASCO-like frames for tests and offline work.

The scene has every nuisance the real data has, at known positions:
smooth corona, an occulter and field stop, drifting stars, single-frame
cosmic rays, a static hot pixel, a stationary clutter line, one telemetry
drop-out block, an irregular cadence with a gap, and N moving "comets".
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from . import geometry as G
from .config import INSTRUMENTS, HunterConfig
from .preprocess import stack_from_arrays


@dataclass
class Scene:
    data: np.ndarray
    times: list[datetime]
    names: list[str]
    comets: list[dict]          # {"x0","y0","vx","vy","amp"}; position at hours h is x0+vx*h
    star_drift: tuple[float, float]
    sun: G.SunState
    center: tuple[float, float]


def make_scene(instrument: str = "C3", n_frames: int = 24, seed: int = 7, comets: list[dict] | None = None,
               n_stars: int = 120, cr_per_frame: int = 60, noise: float = 2.0, size: int = 1024) -> Scene:
    rng = np.random.default_rng(seed)
    inst = INSTRUMENTS[instrument]
    t0 = datetime(2026, 12, 9, 0, 6, tzinfo=timezone.utc)
    # 12-minute cadence with one 48-minute gap, like the real feed
    mins = np.arange(n_frames) * 12.0
    mins[n_frames // 2:] += 36.0
    times = [t0 + timedelta(minutes=float(m)) for m in mins]
    hours = mins / 60.0
    names = [f"{t:%Y%m%d_%H%M}_{instrument.lower()}_{size}.jpg" for t in times]
    sun = G.sun_state_meeus(times[len(times) // 2])
    cx, cy = inst.sun_center
    cam = G.Camera(inst.plate_scale, (cx, cy), 0.0, size)
    vsx, vsy = G.expected_star_drift(sun, cam)
    rs = sun.rsun_arcsec / inst.plate_scale

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.hypot(xx - cx, yy - cy)
    corona = 40.0 + 120.0 * np.exp(-r / (8.0 * rs)) + 15.0 * np.cos(3 * np.arctan2(yy - cy, xx - cx)) * np.exp(-r / (12 * rs))
    inside = (r > (inst.inner_rsun - 0.3) * rs) & (r < min((inst.outer_rsun + 0.3) * rs, size * 0.52))
    painted = np.where(r <= (inst.inner_rsun - 0.3) * rs, 70.0, 75.0).astype(np.float32)

    sx, sy = rng.uniform(-200, size, n_stars), rng.uniform(0, size, n_stars)
    samp = rng.uniform(15, 120, n_stars)
    if comets is None:
        comets = [{"x0": 300.0, "y0": 450.0, "vx": 7.5, "vy": 5.0, "amp": 28.0},
                  {"x0": 760.0, "y0": 820.0, "vx": -9.0, "vy": -11.0, "amp": 40.0}]
    gy, gx = np.mgrid[-4:5, -4:5]

    def stamp(img, x, y, amp, sig=0.8):
        xi, yi = int(round(x)), int(round(y))
        if 5 <= xi < size - 5 and 5 <= yi < size - 5:
            img[yi - 4:yi + 5, xi - 4:xi + 5] += amp * np.exp(-((gx - (x - xi)) ** 2 + (gy - (y - yi)) ** 2) / (2 * sig * sig))

    frames = []
    for k, h in enumerate(hours):
        img = corona + rng.normal(0.0, noise, corona.shape).astype(np.float32)
        for x, y, a in zip(sx, sy, samp):
            stamp(img, x + vsx * h, y + vsy * h, a)
        for c in comets:
            stamp(img, c["x0"] + c["vx"] * h, c["y0"] + c["vy"] * h, c["amp"])
        for _ in range(cr_per_frame):                       # cosmic rays: one frame only, sharp
            x, y = rng.integers(8, size - 8, 2)
            img[y, x] += rng.uniform(40, 200)
            if rng.random() < 0.3:                          # some are short streaks
                img[y, x + 1:x + 4] += rng.uniform(30, 120)
        img[600, 200] += 60.0                               # hot pixel, every frame
        for x in range(640, 700, 2):                        # stationary clutter line (pylon edge)
            if rng.random() < 0.7:
                img[int(380 - (x - 640) * 0.9) + rng.integers(-1, 2), x] += rng.uniform(15, 40)
        img = np.where(inside, img, painted)
        if k == 5:
            img[700:764, 300:428] = 0.0                     # telemetry drop-out block
        frames.append(np.clip(img, 0, 255).astype(np.float32))
    return Scene(np.stack(frames), times, names, comets, (vsx, vsy), sun, (cx, cy))


def scene_stack(scene: Scene, instrument: str, cfg: HunterConfig):
    return stack_from_arrays(scene.data, scene.times, scene.names, INSTRUMENTS[instrument], scene.sun.rsun_arcsec,
                             cfg.detect, scene.center)


def selftest() -> tuple[bool, str]:
    """Run the full pipeline on a synthetic scene and check both planted
    comets come out on top."""
    from .config import load_config
    from .pipeline import run_window
    from .sources.base import FrameRef
    cfg = load_config()
    sc = make_scene("C3")
    refs = [FrameRef("C3", t, n, "synthetic://" + n) for t, n in zip(sc.times, sc.names)]
    rep = run_window("C3", refs, [], cfg, sun=sc.sun, stack=scene_stack(sc, "C3", cfg)).report
    found = 0
    for c in sc.comets:
        for cand in rep["candidates"][:5]:
            p = cand["positions"][0]
            h = (datetime.fromisoformat(p["t"].replace("Z", "+00:00")) - sc.times[0]).total_seconds() / 3600.0
            if abs(p["x"] - (c["x0"] + c["vx"] * h)) < 2 and abs(p["y"] - (c["y0"] + c["vy"] * h)) < 2 and cand["tier"] != "weak":
                found += 1
                break
    drift = rep["calibration"]["star_drift_px_h"]
    ok = found == len(sc.comets) and drift["measured"] is not None
    return ok, (f"selftest {'PASSED' if ok else 'FAILED'}: {found}/{len(sc.comets)} planted comets recovered; "
                f"{rep['summary']['candidates']} candidates, {rep['summary']['strong']} strong; "
                f"star drift measured {drift['measured']} vs expected {drift['expected']}")
