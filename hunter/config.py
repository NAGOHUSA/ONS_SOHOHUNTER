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
    key: str                       # "C2" / "C3" / "CCOR1" / "CCOR2" (the Sungrazer camera names)
    plate_scale: float             # arcsec / px in the 1024 product
    sun_center: tuple[float, float]  # fallback if neither a marker ring nor a header gives it
    inner_rsun: float              # ignore detections inside this radius
    outer_rsun: float              # ...and outside this one
    cadence_min: float             # nominal cadence
    overlay_boxes: tuple[tuple[int, int, int, int], ...] = ()  # x0, y0, x1, y1: burned-in text is looked for here (only the glyphs are masked)
    size: int = 1024               # the pipeline always works on a square frame of this size
    label: str = ""                # name shown to people
    source: str = "lasco_nascom"   # default source adapter
    # --- geometry -----------------------------------------------------------
    marker: bool = True            # Sun-limb ring drawn on the image (LASCO). False: pointing comes from the frame header
    pad_top: int = 0               # rows of padding added above a non-square product to make it size x size
    native: tuple[int, int] = (1024, 1024)   # width, height of the product as published
    observer_fraction: float = 0.99          # observer's distance from the Sun / Earth's (L1 = 0.99, Earth orbit = 1)
    horizons_center: str = "500@-21"         # JPL Horizons observer code (SOHO)
    horizons_fallback: str | None = None     # used if the spacecraft has no ephemeris for the date
    moon: bool = False             # the Moon can cross the field (Earth-orbiting observer)
    # Occulter pylon that is not blanked in the product: (direction from the Sun in degrees
    # clockwise from image-up, half-width in px). The calibration divides by a vignetting
    # function that is nearly zero there, so the strip is amplified noise.
    pylon: tuple[float, float] | None = None
    known_tol: float = 1.0         # x ScoreParams.known_match_px
    # --- how Sungrazer reports for this camera are measured ------------------
    report_size: str = "1024x1024"           # the form's "Image Size" option
    report_scale: float = 1.0                # reported pixel = (pipeline pixel - offset) * scale
    report_min: int = 3                      # positions needed for a report

    @property
    def report_offset(self) -> tuple[float, float]:
        return (0.0, float(self.pad_top))

    def to_report_xy(self, x: float, y: float) -> tuple[float, float]:
        """Pipeline pixel -> the pixel a Sungrazer report states (upper-left origin)."""
        return x * self.report_scale, (y - self.pad_top) * self.report_scale

    def from_report_xy(self, x: float, y: float, report_width: float | None = None) -> tuple[float, float]:
        """A reported pixel (measured on an image ``report_width`` wide) -> pipeline pixel."""
        k = (self.native[0] / report_width) if report_width else 1.0 / self.report_scale
        return x * k, y * k + self.pad_top

    @property
    def report_frame(self) -> dict:
        return {"camera": self.key, "size": self.report_size, "scale": self.report_scale,
                "dx": 0.0, "dy": -float(self.pad_top), "min_positions": self.report_min,
                "width": int(round(self.native[0] * self.report_scale)),
                "height": int(round(self.native[1] * self.report_scale))}


INSTRUMENTS: dict[str, Instrument] = {
    # plate scales from the LASCO instrument papers / Helioviewer metadata
    # C2 shows sky to ~8.4 Rsun towards the corners, and incoming winter Kreutz comets enter through the
    # lower left one, past the timestamp. Cutting the field at 6.6 Rsun and boxing the whole timestamp out
    # hid part or all of 18 of the 36 reported C2 tracks of 2026-11-25..12-25.
    "C2": Instrument("C2", 11.9, (512.5, 518.9), 2.1, 8.6, 12.0, ((0, 975, 440, 1024),), label="LASCO C2",
                     known_tol=2.5, report_min=2),
    "C3": Instrument("C3", 56.0, (505.5, 530.2), 3.9, 29.5, 12.0, ((0, 975, 440, 1024),), label="LASCO C3"),
    # NOAA Compact Coronagraphs: the 2048x1920 FITS binned 2x2 to 1024x960, padded to 1024x1024
    # with 32 blank rows above and below. Scales, Sun centres and roll are read from every frame's
    # header; the numbers here are the fallback (headers of 2026-12-11/12).
    "CCOR1": Instrument("CCOR1", 38.6641, (501.1, 506.3), 5.0, 30.0, 15.0, label="GOES-19 CCOR-1", pylon=(180.0, 58.0),
                        source="ccor_swpc", marker=False, pad_top=32, native=(1024, 960), observer_fraction=1.0,
                        horizons_center="500@-160133", horizons_fallback="500@399", moon=True,
                        report_size="2048x1920 (CCOR1)", report_scale=2.0),
    "CCOR2": Instrument("CCOR2", 48.5468, (502.6, 524.7), 6.4, 33.0, 15.0, label="SOLAR-1 CCOR-2", pylon=(0.0, 30.0),
                        source="ccor_swpc", marker=False, pad_top=32, native=(1024, 960), observer_fraction=0.99,
                        horizons_center="500@-231", horizons_fallback="500@-21",
                        report_size="2048x1920 (CCOR1)", report_scale=2.0),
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
    noise_temporal: bool = True     # also measure the noise pixel by pixel over the window (preprocess.temporal_noise)
    noise_tail: float = 0.0         # > 0: also size the noise by this upper percentile; for products clipped at zero (preprocess.noise_map)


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
    reuse_max: float = 0.30         # share of a track's pixels lit again at other times -> fixed structure
    edge_max: float = 0.50          # share of a track's points within 3 px of the edge of usable sky
    reuse_mult: float = 0.60        # score multiplier for either
    max_candidates: int = 60
    group_sigma_rsun: float = 0.9   # corridor half-width used for group matching
    known_match_px: float = 6.0     # ephemeris / report match radius (x Instrument.known_tol: C2 uses 2.5)


@dataclass(frozen=True)
class StackSearchParams:
    """Stacked search for faint Kreutz comets (hunter/stacksearch.py). Off unless a camera enables it."""
    enabled: bool = False
    psf_sigma: float = 0.65         # px, filter core (sharper than detect.psf_sigma, see _clean_cube)
    bg_sigma: float = 2.5
    clip: float = 4.0               # one frame can add at most this many sigma: no single bright pixel makes a lead
    speck_sigma: float = 15.0       # a frame this bright on an otherwise faint path is a cosmic ray: it is left out of the sum. Off at 0.
    half_px: int = 24               # sideways reach around each catalogued orbit
    dv_max: float = 1.5             # px/h either way from the orbit's own speed
    dv_step: float = 0.25
    inner_margin_rsun: float = 0.9  # skip the stray-light ring just outside the occulter
    min_frames: int = 12
    min_part_sigma: float = 0.7     # every quarter of the window used must show at least this much
    min_positive: float = 0.6       # share of frames with any signal
    keep_sigma: float = 4.2         # bookkeeping floor
    max_streak: float = 0.28        # co-added image: light along a line through the dot / the dot (real comets <= 0.21, streaks >= 0.33)
    max_checked: int = 6000         # best paths looked at in detail
    prior_px: float = 10.0          # comets cluster around the catalogued orbits: far-off paths need more signal
    prior_dv: float = 0.7
    min_sigma: float = 6.0          # a lead needs at least this...
    control_margin: float = 0.3     # ...and this much more than the best reversed-motion path
    max_leads: int = 4
    # Early watch: a path below ``min_sigma`` that keeps coming back in later (hourly) runs. Off at 0.
    # On 141 hourly CCOR-2 windows of 2026-12-03..21, 5.0 twice with 5.5 once flagged the comet of
    # 2026-12-20 6.5 h before it was reported, at about one false alarm a day.
    watch_sigma: float = 0.0        # every sighting needs this much...
    watch_best_sigma: float = 5.5   # ...and one of them this much
    watch_hours: float = 3.2        # forget a path not seen again for this long
    max_early: int = 2
    # A lead weaker than this waits until a later run finds the same path in newer frames. Off at 0. On 136 CCOR-2
    # windows of 2026-12-06..28 all four leads that were no comet had 6.8-7.4 sigma and were gone an hour later.
    sure_sigma: float = 0.0
    confirm_min: float = 25.0       # how much newer the newest frame on the path must be
    # Search by velocity field (hunter/fieldsearch.py) instead of along single orbits. Used where ``field`` is on.
    field: bool = False
    full_res: bool = False          # use the camera's own resolution (CCOR frames that carry a full-size copy)
    groups: tuple[str, ...] = ("Kreutz",)
    reach_px: float = 50.0          # how far from the nearest catalogued orbit to look
    tile_px: int = 48
    spans_h: tuple[float, ...] = (8.0, 4.0)     # lengths of time added up
    span_dv: tuple[float, ...] = (1.25, 1.25)   # px/h either way from the orbit's motion, for each span
    smear_px: float = 0.5           # largest drift off the true path at the ends of a span
    # Search along any path gravity allows, no family needed (hunter/freefall.py). Speeds in px/h.
    any_path: bool = False
    any_span_h: float = 4.0
    any_step: float = 0.375
    any_min_speed: float = 5.0      # slower things are leftovers of stars and corona
    any_cone_deg: float = 60.0      # largest angle between the motion and the way to the Sun
    any_tile_px: int = 128          # full-resolution pixels
    any_keep_sigma: float = 5.3
    any_min_sigma: float = 7.0
    any_sure_sigma: float = 8.0     # like sure_sigma
    any_confirm_min: float = 40.0   # like confirm_min
    any_max_streak: float = 0.25
    any_mask: tuple[tuple[int, int, int, int], ...] = ()    # x0, y0, x1, y1 in pipeline pixels: left out of this search
    star_sway: bool = False         # the stars' drift changes over the day (CCOR-1 circles the Earth): follow the headers
    clean_stars: bool = False       # let the family search use the star-free frames too
    max_threshold: float = 99.0     # a lucky reversed path can raise the bar no further than this
    strong_sigma: float = 7.5       # a lead this good scores ``ScoreParams.strong`` (70): worth an alert


@dataclass(frozen=True)
class BrightAlertParams:
    """Urgent BRIGHT COMET phone alert (scripts/alert_leads.py). Conservative on purpose.

    The ordinary detector's SNR score already saturates at median 10.5 sigma, and LOOK NOW
    fires for much fainter stacked finds. This bar is for objects that are strong in
    single frames, not only after stacking. The pipeline has no visual-magnitude estimate.
    """
    enabled: bool = True
    min_median_snr: float = 20.0    # typical single-frame matched-filter SNR; demo point sources sit near 17-21
    min_frames: int = 6             # same floor as a "worth a look" ordinary track
    min_score: float = 70.0         # ScoreParams.strong
    require_followup: bool = True   # follow-up scan must have passed; waiting is not enough
    repeat_minutes: float = 30.0    # at most this often while the lead is still open
    max_sends: int = 3              # first alert plus reminders, then stop


@dataclass(frozen=True)
class HunterConfig:
    detect: DetectParams = field(default_factory=DetectParams)
    drift: DriftParams = field(default_factory=DriftParams)
    track: TrackParams = field(default_factory=TrackParams)
    score: ScoreParams = field(default_factory=ScoreParams)
    stacked: StackSearchParams = field(default_factory=StackSearchParams)
    bright: BrightAlertParams = field(default_factory=BrightAlertParams)
    window_hours: float = 8.0       # frames per detection window
    user_agent: str = "ONS_SOHOHUNTER/2.0 (+https://github.com/NAGOHUSA/ONS_SOHOHUNTER; comets.ournightsky.us)"


# Built-in per-camera overrides, applied before the ``[<camera>.*]`` tables of the TOML file.
# The CCOR values were set on real frames of 2026-12-08..12 (docs/CCOR.md has the measurements).
INSTRUMENT_DEFAULTS: dict[str, dict[str, dict[str, Any]]] = {
    "C2": {"stacked": {"enabled": True, "field": True, "groups": ("Kreutz", "Meyer"), "reach_px": 140.0, "tile_px": 64,
                       "spans_h": (2.4, 4.0), "span_dv": (4.8, 3.2), "smear_px": 0.95, "psf_sigma": 0.7, "clip": 5.0,
                       "inner_margin_rsun": 0.4, "min_frames": 6, "min_sigma": 7.6, "max_threshold": 8.0, "strong_sigma": 8.0,
                       "keep_sigma": 5.0}},
    # CCOR-1's noisy detector columns used to reach 8.6 sigma. With the noise measured pixel by pixel the
    # reversed-motion control stays at or below 5.4 (16 windows, 2026-12-14..21), so 9 sigma came down to 7.
    "CCOR1": {"detect": {"edge_erode": 12, "k_detect": 5.0}, "track": {"min_points": 6},
              # as CCOR-2, with speeds scaled to its finer pixels (38.7 instead of 48.5 arcsec)
              "stacked": {"enabled": True, "watch_sigma": 5.8, "watch_best_sigma": 6.2, "sure_sigma": 7.6, "field": True, "full_res": True, "groups": ("Kreutz", "Kracht", "Marsden"), "psf_sigma": 0.8, "bg_sigma": 3.5,
                          "min_frames": 10, "min_sigma": 6.7, "strong_sigma": 6.7, "max_threshold": 7.2, "any_path": True, "clean_stars": True, "star_sway": True, "span_dv": (2.5, 2.5),
                          "any_step": 0.47, "any_min_speed": 6.3, "keep_sigma": 4.7,
                          # hourly replay of 2026-12-06..29: the two false alerts were 0.5 above that window's noise and
                          # 8.3 for less than an hour; every filed comet was 0.8 or more above it
                          "control_margin": 0.6, "any_sure_sigma": 8.8}},
    "CCOR2": {"detect": {"edge_erode": 4, "k_detect": 5.0}, "track": {"min_points": 6},
              "stacked": {"enabled": True, "watch_sigma": 5.8, "watch_best_sigma": 6.2, "sure_sigma": 7.6, "field": True, "full_res": True, "groups": ("Kreutz", "Kracht", "Marsden"), "psf_sigma": 0.8, "bg_sigma": 3.5,
                          "min_frames": 10, "min_sigma": 6.7, "strong_sigma": 6.7, "max_threshold": 7.2, "any_path": True, "clean_stars": True, "span_dv": (2.0, 2.0),
                          # both edges of the occulter's arm: 8 of the 12 false leads of 2026-12-06..29 ran along them
                          "any_mask": ((430, 0, 460, 400), (562, 0, 592, 400)), "keep_sigma": 4.7}},
}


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
    if getattr(cfg, "_resolved_for", None) == key:      # already specialised (run_window is re-entered by the harness)
        return cfg
    out = cfg
    for patch in (INSTRUMENT_DEFAULTS.get(key), getattr(cfg, "_per_instrument", {}).get(key)):
        if patch:
            out = _merge(out, patch)
    if out is cfg:
        return cfg
    object.__setattr__(out, "_per_instrument", getattr(cfg, "_per_instrument", {}))
    object.__setattr__(out, "_resolved_for", key)
    return out
