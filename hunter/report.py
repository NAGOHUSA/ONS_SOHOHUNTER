"""Report assembly: candidate records, cut-out strips, stable ids."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .preprocess import FrameStack
from .timeutil import iso
from .tracking import Track

SCHEMA = 2
TILE = 48           # native pixels per cut-out
MAX_TILES = 24


def candidate_id(instrument: str, t: datetime, x: float, y: float) -> str:
    return f"{instrument}-{t:%Y%m%d-%H%M}-{int(round(x)):04d}-{int(round(y)):04d}"


def make_strip(stack: FrameStack, forced: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Row of background-subtracted cut-outs that *follow the fitted track*,
    one per frame, plus a final co-added tile. In a real detection the object
    sits at the centre of every tile while stars slide past; in the co-add it
    reinforces and everything else averages away."""
    idx = np.asarray(forced["frames"])
    xs, ys = np.asarray(forced["x"]), np.asarray(forced["y"])
    if idx.size > MAX_TILES:
        sel = np.unique(np.round(np.linspace(0, idx.size - 1, MAX_TILES)).astype(int))
        idx, xs, ys = idx[sel], xs[sel], ys[sel]
        det = np.asarray(forced["detected"])[sel]
    else:
        det = np.asarray(forced["detected"])
    half = TILE // 2
    h, w = stack.fov.shape
    tiles = []
    for f, x, y in zip(idx, xs, ys):
        res = stack.data[int(f)] - stack.median
        xi, yi = int(round(float(x))), int(round(float(y)))
        tile = np.zeros((TILE, TILE), dtype=np.float32)
        x0, y0 = xi - half, yi - half
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + TILE, w), min(y0 + TILE, h)
        if sx1 > sx0 and sy1 > sy0:
            tile[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = res[sy0:sy1, sx0:sx1]
        tiles.append(tile)
    cube = np.stack(tiles)
    coadd = cube.mean(axis=0)
    med = float(np.median(cube))
    sig = float(1.4826 * np.median(np.abs(cube - med))) or 1.0

    def stretch(a, s):
        return np.clip((a - med + 2.5 * s) / (10.5 * s) * 255.0, 0, 255).astype(np.uint8)

    row = [stretch(t, sig) for t in cube] + [stretch(coadd, sig / math.sqrt(len(tiles)) * 1.5)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.hstack(row)).save(out_path, optimize=True)
    return {"tile": TILE, "n": len(row), "coadd": True,
            "frames": [int(f) for f in idx], "detected": [bool(d) for d in det]}


def build_candidate(track: Track, feats: dict[str, Any], score: float, breakdown: dict[str, float], flags: list[str],
                    tier: str, stack: FrameStack, plate_scale: float, km_per_px: float) -> dict[str, Any]:
    t_first = stack.times[int(track.frames[0])]
    speed = feats["speed"]
    pos = [{"t": iso(stack.times[int(f)]), "frame": int(f), "x": round(float(x), 2), "y": round(float(y), 2),
            "snr": round(float(s), 1), "flux": round(float(fl), 1)}
           for f, x, y, s, fl in zip(track.frames, track.x, track.y, track.snr, track.flux)]
    return {
        "id": candidate_id(stack.instrument.key, t_first, track.x[0], track.y[0]),
        "instrument": stack.instrument.key,
        "class": "candidate", "tier": tier, "score": round(score, 1), "breakdown": breakdown, "flags": flags,
        "n": len(track), "opportunities": int(feats["opportunities"]), "span_min": round(feats["span_h"] * 60.0, 1),
        "first": pos[0]["t"], "last": pos[-1]["t"],
        "motion": {
            "vx_px_h": round(feats["vx"], 2), "vy_px_h": round(feats["vy"], 2), "speed_px_h": round(speed, 2),
            "speed_arcsec_h": round(speed * plate_scale, 1), "speed_km_s_sky": round(speed * km_per_px / 3600.0, 1),
            "direction_deg": round(math.degrees(math.atan2(-feats["vy"], feats["vx"])) % 360.0, 1),
            "r_rsun": [round(feats["r_first"], 2), round(feats["r_last"], 2)], "sunward": feats["sunward"],
            "speed_vs_escape": round(feats["speed_ratio"], 2),
        },
        "fit": {"model": track.model, "rms_px": round(track.rms, 2), "t_ref": iso(stack.times[0]),
                "t_ref_h": round(track.t_ref, 5), "cx": [round(float(c), 5) for c in track.cx],
                "cy": [round(float(c), 5) for c in track.cy]},
        "evidence": {"median_snr": round(feats["median_snr"], 1), "forced_frames": feats["forced_n"],
                     "forced_z": round(feats["forced_z"], 1), "expected_chance": float(f"{feats['expected_chance']:.3g}"),
                     "coverage": round(feats["coverage"], 2), "brightening": round(feats["flux_ratio"], 2),
                     "compactness": round(feats["conc"], 2), "speed_vs_freefall": round(feats["kepler_ratio"], 2)},
        "group": None, "match": None,
        "positions": pos,
        # In the pixel frame Sungrazer reports for this camera use (CCOR: the 2048x1920 image).
        "sungrazer_lines": [_report_line(stack, int(f), float(x), float(y))
                            for f, x, y in zip(track.frames, track.x, track.y)],
    }


def _report_line(stack: FrameStack, f: int, x: float, y: float) -> str:
    rx, ry = stack.instrument.to_report_xy(x, y)
    return f"{stack.times[f]:%H%M} {int(round(rx))} {int(round(ry))}"


def inherit_ids(cands: list[dict], previous: Sequence[dict], tol_px: float = 1.5) -> None:
    """Give a re-detected object the id it had in an earlier report, so
    review state stored against that id (Firestore / local) carries over.
    Two candidates are the same object if they share >= 2 detections
    (same frame time, position within ``tol_px``)."""
    index: dict[str, list[tuple[float, float, str]]] = {}
    for old in previous:
        for p in old.get("positions", []):
            index.setdefault(p["t"], []).append((p["x"], p["y"], old["id"]))
    taken: set[str] = set()
    for c in cands:
        votes: dict[str, int] = {}
        for p in c["positions"]:
            for x, y, oid in index.get(p["t"], []):
                if abs(x - p["x"]) <= tol_px and abs(y - p["y"]) <= tol_px:
                    votes[oid] = votes.get(oid, 0) + 1
        if votes:
            oid, v = max(votes.items(), key=lambda kv: kv[1])
            if v >= 2 and oid not in taken:
                c["id"] = oid
        taken.add(c["id"])


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)
