"""Every threshold of the deep-sky pipeline, in one place. Override per run with --set key=value."""
from __future__ import annotations

import copy

DEFAULTS: dict = {
    # tiling / scheduling
    "tile_deg": 0.15,                 # side of a sky tile (9'); 1 tile = 0.0225 sq deg
    "margin_arcsec": 45.0,            # extra cutout border so movers near an edge keep their neighbours
    "tiles_per_run": 4,
    "max_minutes": 28.0,              # stop claiming work after this; unfinished tiles are re-queued
    "archives": ["NEOWISE", "ZTF", "PS1"],
    # detection
    "snr": 5.0,                       # per-frame / per-epoch difference threshold
    "transient_snr": 7.0,
    "transient_require_multi": True,
    "max_transients_per_epoch": 5,    # more than this in one tile and epoch = bad subtraction, all dropped  # a one-visit transient must show in >= half of that visit's frames
    "pos_floor_arcsec": 0.15,
    "psf_cap": 1.6,                   # PSF-match to the worst frame, but drop frames > 1.6 x median FWHM
    # linking
    "min_epochs": 3,                  # inter-visit (proper motion) tracklet length
    "more_points_from": 5,            # with this many epochs or more, require min_epochs + 1 points
    "pm_max_arcsec_yr": 15.0,         # fastest known star ~10"/yr
    "intra_min_frames": 3,
    "intra_min_points": 3,
    "intra_min_span_h": 0.25,
    "fast_max_arcsec_h": 300.0,       # fast NEAs; anything faster trails within an exposure
    "fast_min_arcsec_h": 1.0,         # below this an intra-visit mover is "slow / outer system"
    # image seams and detector lines
    # diffuse light: brightness 1.5-2.5 FWHM out / in the middle. Real point sources measured 2026-12-23
    # on seven ZTF tiles: at most 0.23. Star glow and satellite smears: 0.24 to 0.79, and 1.4+ times too wide.
    "glow_max_ratio": 0.30,
    "glow_wide_ratio": 0.22,          # ...enough when the source is also too wide
    "seam_fwhm": 1.5,                 # ignore detections this close (in FWHM) to where the exposure count changes
    "line_min_places": 5,             # this many separate detections on one column/row = detector defect
    "fixed_snr": 3.0,                 # a track point is a fixed source if the night's other frames show this much there...
    "fixed_flux_ratio": 0.5,          # ...at half its brightness or more, while the track puts the mover elsewhere
    "streak_max_ratio": 0.50,         # a point whose light runs on along a line this bright is on a trail or flare
    # cosmic rays and bad pixels, judged on the untouched exposure (0 of 1199 star and 880 planted-source checks failed)
    "sharp_width": 0.5,               # narrow axis below this share of the seeing ...
    "sharp_gain": 40.0,               # ... and a narrow shape fits this much better (chi-square) than a star
    "ps1_min_detections": 10,        # a Pan-STARRS source seen this often under a lone new spot = a known, changing source
    "noisy_visit_tracks": 10,         # after this many star-residual tracks in a night, a mover must show in every frame
    "max_tracks_per_visit": 5,        # more same-night tracks than this in one tile = bad subtraction, all dropped
    # vetting
    "min_width_ratio": 0.6,           # measured width / PSF width; below = cosmic ray / hot pixel
    "max_width_ratio": 1.8,
    "max_elong": 2.2,
    "max_mag_std": 0.6,
    "residual_ratio": 0.25,           # a change < 25 % of a catalogue star's flux is a subtraction residual
    "static_snr": 5.0,                # a same-night track point is on a star if the other nights show one this strong
    "static_max_ratio": 1.0,          # ... and the point is no brighter than that star
    "static_max_fraction": 0.5,       # reject the track when more than half of its points are on stars
    "transient_jpl_max_beta": 25.0,   # check stationary transients against JPL only near the ecliptic
    "sbident_tol": 20.0,              # arcsec, ground observatory
    "sbident_tol_geo": 60.0,          # arcsec, geocentric approximation for WISE (LEO parallax)
    "sbident_rate_tol": 5.0,          # arcsec/h
    # a mover this close to a known body, on its course and about as bright, is that body with a poor orbit
    "near_miss_arcsec": 60.0,
    "near_miss_rate": 2.0,            # arcsec/h
    "recheck_max": 12,                # held leads whose missing check is retried at the start of a run ...
    "recheck_minutes": 8.0,           # ... for at most this long, so that the tiles still get scanned
    "redraw_minutes": 8.0,            # missing pictures of held leads are drawn again at the end of a run for at most this long
    "jpl_budget": 4,                  # SB-Ident calls per run (each takes 1-3 min)
    "artifact_score": 30.0,
    # registry retention (static JSON on Pages)
    "keep_uncataloged": 600,
    "keep_known": 300,
    "keep_artifacts": 100,
    "keep_held": 200,
    "keep_tiles_log": 400,
}

ARCHIVE_OVERRIDES: dict = {
    "NEOWISE": {"pos_floor_arcsec": 0.5, "intra_min_points": 4},
    "ZTF": {"pos_floor_arcsec": 0.15},
    "PS1": {"pos_floor_arcsec": 0.1},
}

ADAPTER_OPTS: dict = {
    "NEOWISE": {"max_visits": 6, "per_visit": 8},
    "ZTF": {"max_nights": 5, "per_night": 3, "max_exposures": 12},
    "PS1": {"max_nights": 5, "per_night": 2, "quad_night": 4},
}


def load(overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in (overrides or {}).items():
        if k not in cfg:
            raise SystemExit(f"unknown setting {k!r}")
        cur = cfg[k]
        if isinstance(cur, bool):
            v = str(v).lower() in ("1", "true", "yes")
        elif isinstance(cur, (int, float)):
            v = type(cur)(float(v))
        elif isinstance(cur, list) and isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        cfg[k] = v
    return cfg


def for_archive(cfg: dict, archive: str) -> dict:
    c = dict(cfg)
    c.update(ARCHIVE_OVERRIDES.get(archive, {}))
    return c
