"""Configuration: instrument constants and every tunable threshold.

Defaults live here; ``config/hunter.toml`` overrides them so sensitivity can
be tuned without touching code (see docs/TUNING.md).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Instrument:
    key: str                       # "C2" / "C3"
    plate_scale: float             # arcsec / px in the 1024 product
    sun_center: tuple[float, float]  # fallback if the marker ring is not found
    inner_rsun: float              # ignore detections inside this radius
    outer_rsun: float              # ...and outside this one
    cadence_min: float             # nominal cadence
    overlay_boxes: tuple[tuple[int, int, int, int], ...] = ()  # x0, y0, x1, y1 burned-in text
    size: int = 1024


INSTRUMENTS: dict[str, Instrument] = {
    # plate scales from the LASCO instrument papers / Helioviewer metadata
    "C2": Instrument("C2", 11.9, (512.5, 518.9), 2.1, 6.6, 12.0, ((0, 975, 440, 1024),)),
    "C3": Instrument("C3", 56.0, (505.5, 530.2), 3.9, 29.5, 12.0, ((0, 975, 440, 1024),)),
}


@dataclass(frozen=True)
class DetectParams:
    psf_sigma: float = 0.8          # px, matched-filter core
    bg_sigma: float = 3.5           # px, spatial high-pass scale (kills CME fronts / streamers)
    noise_tile: int = 32            # px, tile for the local robust noise map
    k_detect: float = 4.5           # detection threshold in local sigmas
    max_per_frame: int = 2500       # keep the brightest N (bounds combinatorics)
    edge_erode: int = 4             # px shaved off every mask edge
    static_std: float = 0.25        # temporal std below this = painted, not sky (occulter, corners)
    missing_ratio: float = 0.30     # frame < ratio * median => telemetry drop-out block
    streak_elong: float = 2.2       # elongation above this = cosmic-ray streak
    min_frames: int = 6             # below this there is no usable background model


@dataclass(frozen=True)
class DriftParams:
    min_snr: float = 7.0            # only well-measured stars vote for the drift
    target_shift_px: float = 6.0    # frame lag is chosen so stars move about this far
    tol_px: float = 1.3             # a detection is sidereal if neighbours line up this well
    min_support: int = 3            # ...in at least this many other frames
    reach_frames: int = 8           # frames each side searched for support


@dataclass(frozen=True)
class TrackParams:
    k_link: float = 4.5             # min SNR of detections used for linking
    max_seed_gap_min: float = 50.0  # two seed detections may be this far apart in time
    gate_px: float = 1.6            # base association radius
    gate_accel: float = 1.0         # + this x (solar gravity at that distance) x dt^2: room for real curvature
    gate_max_px: float = 6.0        # hard ceiling on the association radius
    max_misses: int = 2             # consecutive frames without a detection before a track ends
    min_points: int = 4             # shortest track kept
    min_disp_px: float = 4.0        # net displacement required
    min_speed_arcsec_h: float = 45.0  # slower than this is indistinguishable from residual background
    merge_px: float = 3.0           # tracks whose fitted paths stay this close are one object
    speed_cap_factor: float = 1.3   # x escape-speed gate when searching for seeds
    max_tracks: int = 400


@dataclass(frozen=True)
class ScoreParams:
    sigma_pos_px: float = 0.6       # expected centroid scatter
    strong: float = 70.0
    possible: float = 50.0
    keep_min: float = 35.0          # candidates below this are not written to the report
    max_candidates: int = 60
    group_sigma_rsun: float = 0.9   # corridor half-width used for group matching
    known_match_px: float = 6.0     # ephemeris / report match radius (C3); C2 uses x2.5


@dataclass(frozen=True)
class HunterConfig:
    detect: DetectParams = field(default_factory=DetectParams)
    drift: DriftParams = field(default_factory=DriftParams)
    track: TrackParams = field(default_factory=TrackParams)
    score: ScoreParams = field(default_factory=ScoreParams)
    window_hours: float = 8.0       # frames per detection window
    user_agent: str = "ONS_SOHOHUNTER/2.0 (+https://github.com/NAGOHUSA/ONS_SOHOHUNTER; comets.ournightsky.us)"


def _merge(obj: Any, patch: dict[str, Any]) -> Any:
    names = {f.name: f for f in fields(obj)}
    changes = {}
    for k, v in patch.items():
        if k not in names:
            raise KeyError(f"unknown config key: {k}")
        cur = getattr(obj, k)
        changes[k] = _merge(cur, v) if isinstance(v, dict) and hasattr(cur, "__dataclass_fields__") else type(cur)(v)
    return replace(obj, **changes)


def load_config(path: str | Path | None = None) -> HunterConfig:
    """Defaults merged with a TOML file. ``[C2.detect]``-style tables are
    per-instrument overrides and are applied by :func:`for_instrument`."""
    cfg = HunterConfig()
    if path is None:
        default = Path("config/hunter.toml")
        path = default if default.exists() else None
    if path is None:
        return cfg
    raw = tomllib.loads(Path(path).read_text())
    per_inst = {k: raw.pop(k) for k in list(raw) if k in INSTRUMENTS}
    cfg = _merge(cfg, raw)
    object.__setattr__(cfg, "_per_instrument", per_inst)
    return cfg


def for_instrument(cfg: HunterConfig, key: str) -> HunterConfig:
    patch = getattr(cfg, "_per_instrument", {}).get(key)
    if not patch:
        return cfg
    out = _merge(cfg, patch)
    object.__setattr__(out, "_per_instrument", getattr(cfg, "_per_instrument", {}))
    return out
