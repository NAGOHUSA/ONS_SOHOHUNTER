"""End-to-end detection for one instrument and one time window."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from . import geometry as G
from . import fieldsearch as FS
from . import freefall as FF
from . import joint as J
from . import stacksearch as SS
from .catalog import FieldContext, KnownObject, KnownObjectProvider, match_known
from .clutter import apply_mask, busy_mask
from .config import INSTRUMENTS, HunterConfig, for_instrument
from .detect import detect_all
from .drift import estimate_drift, tag_sidereal
from .imaging import load_rgb, pad_square, to_intensity
from .preprocess import build_stack, header_geometry, mask_discs, steady_frames
from .report import SCHEMA, build_candidate, build_stacked_candidate, class_counts, inherit_ids, make_strip
from .scoring import compute_features, score_features, tier
from .sources.base import FrameRef
from .timeutil import cadence_report, iso, parse_iso
from .tracking import link_tracks

log = logging.getLogger("hunter")


@dataclass
class WindowResult:
    report: dict[str, Any]
    n_tracks: int


def _corridor_json(corridors: Sequence[G.Corridor], size: int) -> dict[str, list]:
    out: dict[str, list] = {}
    for c in corridors:
        pts = [[round(float(x), 1), round(float(y), 1)] for (x, y) in c.xy[:: max(1, len(c.xy) // 60)]
               if -50 <= x <= size + 50 and -50 <= y <= size + 50]
        if len(pts) >= 2:
            out.setdefault(c.group, []).append({"des": c.des, "path": pts})
    return out


def sun_from_header(geom: dict | None) -> G.SunState | None:
    """Apparent Sun from the spacecraft position in the frame headers, with
    its rate of motion taken from the two ends of the window."""
    if not geom or not geom.get("observer"):
        return None
    (t0, p0), (t1, p1) = geom["observer"]
    a, b = G.sun_state_from_observer(p0, 0.0), G.sun_state_from_observer(p1, 0.0)
    dt_h = (parse_iso(t1) - parse_iso(t0)).total_seconds() / 3600.0
    if dt_h <= 0.25:
        return None
    rate = (((b.lon_deg - a.lon_deg + 540.0) % 360.0) - 180.0) / dt_h
    mid = [(u + v) / 2.0 for u, v in zip(p0, p1)]
    return G.sun_state_from_observer(mid, rate, "frame-header", HEADER_ECLIPTIC_FRAME)


# NOAA's HAE (heliocentric Aries ecliptic) spacecraft position: which equinox the longitudes refer
# to was settled against star positions on real CCOR-1 and CCOR-2 frames (see docs/CCOR.md).
HEADER_ECLIPTIC_FRAME = "j2000"


def run_window(instrument: str, refs: Sequence[FrameRef], paths: Sequence[Path], cfg: HunterConfig, *,
               strips_dir: Path | None = None, providers: Sequence[KnownObjectProvider] = (),
               sun: G.SunState | None = None, previous: Sequence[dict] = (), watched: Sequence[dict] = (), source_name: str = "",
               frame_url_prefix: str | None = None, stack=None, stacked: bool = True, pair: dict | None = None) -> WindowResult:
    """Detect, track, score and cross-check one window of frames.

    ``refs``/``paths`` must be time-sorted and the same length. ``sun`` may
    be supplied (e.g. from Horizons); otherwise the built-in ephemeris is used.
    ``stack`` lets callers supply an already-built FrameStack. ``stacked``
    = False leaves out the stacked search (the injection harness measures the
    single-frame detector, and it would add ~10 s to every trial). ``pair``
    is shared by the CCOR-1 and the CCOR-2 window of one run: the first leaves
    its star-free pictures there, the second adds them to its own (joint.py).
    """
    cfg = for_instrument(cfg, instrument)
    inst = INSTRUMENTS[instrument]
    n_moved = 0
    if stack is None:
        steady = steady_frames(paths, inst)
        n_moved = len(paths) - len(steady)
        if n_moved:
            log.warning("%s: %d of %d frames left out, the camera pointed elsewhere", instrument, n_moved, len(paths))
            refs, paths = [refs[i] for i in steady], [paths[i] for i in steady]
    times = [r.time for r in refs]
    t_mid = times[len(times) // 2]
    # Cameras without a limb marker (CCOR) are calibrated from the header NOAA puts in every frame.
    geom = header_geometry(paths, inst) if len(paths) else None
    if stack is not None and geom is None:
        geom = stack.extra.get("geom")
    sun = sun or sun_from_header(geom) or G.sun_state_meeus(t_mid, inst.observer_fraction)

    if stack is None:                       # tests / injection pass a prepared stack
        stack = build_stack(paths, times, inst, sun.rsun_arcsec, cfg.detect, geom)
    stack.extra["geom"] = geom
    roll0 = geom["roll_deg"] if geom else 0.0
    radial = geom.get("radial") if geom else None
    cam0 = G.Camera(inst.plate_scale, stack.sun_center, roll0, inst.size, radial)

    known: list[KnownObject] = []
    checks: dict[str, str] = {}

    def ask_providers(camera: G.Camera) -> None:
        ctx = FieldContext(instrument, camera, sun, times[0], times[-1])
        for prov in providers:
            try:
                objs = prov.objects(ctx)
                known.extend(objs)
                checks[prov.name] = f"ok ({len(objs)})"
            except Exception as e:                      # a failed catalogue must not kill the run
                checks[prov.name] = f"failed: {type(e).__name__}: {str(e)[:120]}"
                log.warning("known-object provider %s failed: %s", prov.name, e)

    if geom:
        # Header-calibrated cameras know their orientation up front, so the catalogues can be asked
        # before detection. That matters for CCOR-1: the Moon has to be blanked first.
        ask_providers(cam0)
        if inst.moon:
            moon = next((k for k in known if k.name == "Moon"), None)
            if moon is not None:
                # 0.27 deg is the largest the Moon gets from geostationary orbit; +16 px for its glow
                # and for the hourly ephemeris being interpolated along a curved (parallax) path.
                radius = 0.27 * 3600.0 / inst.plate_scale + 16.0
                hit = mask_discs(stack, [moon.position(t) for t in times], radius)
                stack.extra["bright_body_frames"] = sorted(set(stack.extra.get("bright_body_frames", [])) | set(hit))
            # The Horizons provider only lists bodies near the field, so "no Moon" with a working
            # Horizons means it is elsewhere; without Horizons only the image-based check ran.
            if moon is not None:
                checks["moon_mask"] = "ok (ephemeris)"
            elif checks.get("horizons", "").startswith("ok"):
                checks["moon_mask"] = "ok (Moon not near the field)"
            else:
                checks["moon_mask"] = "image only (no ephemeris)"

    dets = detect_all(stack, cfg.detect)
    expected = G.expected_star_drift(sun, cam0)
    drift = estimate_drift(dets, stack.hours, expected, cfg.drift, oriented=geom is not None)
    tag_sidereal(dets, stack.hours, drift, cfg.drift, stack.fov.shape)
    if geom:                                # the header knows the roll better than ~30 stars do
        roll = roll0
    else:
        roll = drift.roll_deg if drift.measured and abs(drift.roll_deg) > 1.0 else 0.0
    cam = G.Camera(inst.plate_scale, stack.sun_center, roll, inst.size, radial)

    pool = [d.subset(~d.sidereal & (d.snr >= cfg.track.k_link)) for d in dets]
    clutter = busy_mask(pool, stack.fov.shape)
    pool = apply_mask(pool, clutter)

    def vmax(x, y):
        return G.escape_speed_px_h(cam.radius_rsun(x, y, sun.rsun_arcsec), cam, sun)

    def acc(x, y):
        return G.gravity_px_h2(cam.radius_rsun(x, y, sun.rsun_arcsec), cam, sun)

    min_speed = cfg.track.min_speed_arcsec_h / inst.plate_scale
    tracks, link_stats = link_tracks(pool, stack.hours, cfg.track, min_speed, vmax, stack.valid_at, acc)

    if not geom:                                # LASCO: orientation comes from the star drift measured above
        ask_providers(cam)

    corridors = G.group_corridors(t_mid, cam, observer_fraction=inst.observer_fraction)
    sigma_grp = cfg.score.group_sigma_rsun * stack.rsun_px
    tol_known = cfg.score.known_match_px * inst.known_tol
    km_px = cam.km_per_pixel(sun.dist_au)
    valid_area = float((stack.fov & ~clutter).sum())

    cands: list[dict[str, Any]] = []
    forced_by_id: dict[int, dict] = {}
    for tr in tracks:
        feats = compute_features(tr, stack, pool, cam, sun, drift, link_stats, cfg, valid_area)
        score, breakdown, flags = score_features(feats, cfg)
        mx, my = (float(v) for v in tr.predict(tr.t_ref))
        grp = G.match_corridors(mx, my, feats["vx"], feats["vy"], corridors, sigma_grp)
        if grp and grp[2] >= 0.25:
            score = min(100.0, score + 8.0 * grp[2])
        if score < cfg.score.keep_min:
            continue
        c = build_candidate(tr, feats, score, breakdown, flags, tier(score, cfg), stack, inst.plate_scale, km_px)
        if grp and grp[2] >= 0.25:
            c["group"] = {"name": grp[0], "like": grp[1], "match": round(grp[2], 2),
                          "days_to_perihelion": round(grp[3], 2)}
        hit = match_known([stack.times[int(f)] for f in tr.frames], tr.x, tr.y, known, tol_known)
        if hit:
            obj, sep = hit
            c["class"] = "reported" if obj.kind == "report" else "known"
            c["match"] = {"name": obj.name, "kind": obj.kind, "source": obj.source, "ref": obj.ref,
                          "note": obj.note, "sep_px": round(sep, 1)}
        forced_by_id[id(c)] = feats["_forced"]
        cands.append(c)

    flag_detector_columns(cands, cfg)

    stacked_info = None
    if stacked and cfg.stacked.enabled and stack.n >= cfg.stacked.min_frames:
        try:
            sky = None
            if cfg.stacked.any_path:
                sky = FF.star_free_sky(stack, paths, cam, sun, (drift.vx, drift.vy) if drift.measured else expected, cfg.stacked, dets, clutter)
            result = FS.field_search(stack, corridors, cam, sun, cfg.stacked, dets, clutter, paths,
                                     sky if cfg.stacked.clean_stars else None) if cfg.stacked.field else None
            if result is None:
                result = SS.stacked_search(stack, corridors, cam, sun, cfg.stacked, dets, clutter)
            found = SS.leads(result, cfg.stacked)
            free = None
            if sky is not None:
                free = FF.freefall_search(sky[0], sky[1], stack, sky[3], stack.sun_center, stack.rsun_px,
                                          (drift.vx, drift.vy) if drift.measured else expected, cfg.stacked, sky[2])
                new = FF.add_leads(found, free, cfg.stacked)
                result["hits"] = [h for h in result["hits"] if not any(FF.same(h, f) for f in new)] + new
                found = found + new
                if pair is not None and instrument == "CCOR1":
                    pair["held"] = J.hold(sky, stack.times, paths)
            stacked_info = {"threshold": result["threshold"], "control": result["control"], "orbits": result["orbits"],
                            "best": round(result["hits"][0].s, 2) if result["hits"] else None, "leads": len(found)}
            if free:
                stacked_info["any_path"] = {"threshold": free["threshold"], "control": free["control"], "paths": free["paths"],
                                            "best": round(free["hits"][0].s, 2) if free["hits"] else None, "leads": len(new)}
            stacked_info["watch"], early = SS.update_watch(watched, result["hits"], stack, cfg.stacked)
            strong_enough = {id(h) for h in found}
            early = {id(h): runs for h, runs in early if id(h) not in strong_enough}
            both: dict[int, list] = {}
            if instrument == "CCOR2" and sky is not None and (pair or {}).get("held") is not None:
                try:
                    two = J.search(pair.pop("held"), sky, stack, paths, corridors, cam, sun, (drift.vx, drift.vy) if drift.measured else expected,
                                   cfg.stacked, pair.get("watch", ()))
                except Exception as e:          # an extra search must not cost the run its normal results
                    two = None
                    log.exception("two-camera search failed")
                    pair["error"] = type(e).__name__
                if two:
                    fresh = [(h, s) for h, s in two["finds"] if not any(FF.same(h, f) for f in found)]
                    both = {id(h): s for h, s in fresh}
                    found = found + [h for h, _ in fresh]
                    pair["result"] = {"at": pair.get("now") or iso(stack.times[-1]), **two["info"], "leads": len(fresh), "watch": two["watch"]}
            sky = None
            for h in found + [h for h in result["hits"] if id(h) in early][: cfg.stacked.max_early]:
                twin = next((c for c in cands if SS.same_path(h, stack, c["positions"])), None)
                if twin is not None:            # the normal detector has it too: say so, do not list it twice
                    twin["stacked"] = {"sigma": round(h.s_sum, 1), "control": (result["control"] or [0.0])[0]}
                    continue
                c, forced = build_stacked_candidate(h, stack, cam, sun, km_px, cfg, (result["control"] or [0.0])[0])
                if id(h) in both:
                    c["joint"] = {"shares": both[id(h)], "confirmed": bool(h.confirmed)}
                    c["flags"].append("two_cameras")
                if id(h) in early:
                    c["early"] = early[id(h)]
                    c["tier"] = "possible"
                    c["flags"].append("early_watch")
                elif not h.confirmed and (id(h) in both or h.s < (cfg.stacked.any_sure_sigma if h.free else cfg.stacked.sure_sigma)):
                    c["tier"], c["score"] = "possible", min(c["score"], cfg.score.strong - 1.0)     # below any confirmed run
                    c["flags"].append("unconfirmed")
                hit = match_known([stack.times[int(f)] for f in h.frames], h.x[h.frames], h.y[h.frames], known, tol_known)
                if hit:
                    obj, sep = hit
                    c["class"] = "reported" if obj.kind == "report" else "known"
                    c["match"] = {"name": obj.name, "kind": obj.kind, "source": obj.source, "ref": obj.ref,
                                  "note": obj.note, "sep_px": round(sep, 1)}
                forced_by_id[id(c)] = forced
                cands.append(c)
        except Exception as e:                  # an extra search must not cost the run its normal results
            stacked_info = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            log.exception("stacked search failed")
    if pair is not None and instrument == "CCOR2" and isinstance(stacked_info, dict):
        last = pair.get("last") or {}
        stacked_info["joint"] = pair.get("result") or ({**last, "error": pair["error"]} if pair.get("error") else last) or None
    cands.sort(key=lambda c: -c["score"])
    cands = cands[: cfg.score.max_candidates]
    inherit_ids(cands, previous)
    if strips_dir is not None:
        for c in cands:
            # Cut-outs only for what a person will look at. Weak tracks keep their numbers
            # in the report but no image: that is ~85 % of the strip bytes saved.
            if c["tier"] == "weak" and c["class"] == "candidate":
                continue
            meta = make_strip(stack, forced_by_id[id(c)], Path(strips_dir) / f"{c['id']}.png",
                              filtered=c.get("method") == "stacked")
            c["strip"] = {"file": f"{c['id']}.png", **meta}

    run_id = f"{instrument}-{times[-1]:%Y%m%dT%H%MZ}"
    n_sid = int(sum(int(d.sidereal.sum()) for d in dets))
    report = {
        "schema": SCHEMA, "run_id": run_id, "instrument": instrument, "source": source_name,
        "generated_at": iso(datetime.now(timezone.utc)),
        "window": {"start": iso(times[0]), "end": iso(times[-1]), "frames": stack.n,
                   **cadence_report(times, inst.cadence_min)},
        "calibration": {
            "sun_center": [round(stack.sun_center[0], 2), round(stack.sun_center[1], 2)],
            "sun_center_source": stack.sun_center_source, "rsun_px": round(stack.rsun_px, 2),
            "plate_scale": inst.plate_scale, "sun_ephemeris": sun.source,
            "star_drift_px_h": {"measured": [round(drift.vx, 3), round(drift.vy, 3)] if drift.measured else None,
                                "expected": [round(expected[0], 3), round(expected[1], 3)],
                                "pairs": drift.n_pairs},
            "frames_other_pointing": n_moved,
            "roll_deg": round(drift.roll_deg, 2) if drift.measured else None,
            "roll_header_deg": round(roll0, 2) if geom else None,
            "roll_used_deg": round(roll, 2),
            "pad_top": inst.pad_top,
        },
        "report_frame": inst.report_frame,
        "bright_body_frames": stack.extra.get("bright_body_frames", []),
        "noise": {"detections_per_frame": int(np.median([len(d) for d in dets])),
                  "sidereal_fraction": round(n_sid / max(sum(len(d) for d in dets), 1), 3),
                  "pool_per_frame": int(np.median([len(d) for d in pool])),
                  "clutter_masked_fraction": round(float(clutter.sum()) / max(float(stack.fov.sum()), 1.0), 4),
                  "seed_pairs": link_stats["n_seed_pairs"], "tracks_linked": len(tracks)},
        "stacked_search": stacked_info,
        "known_checks": checks,
        "known": [k.to_json(iso) for k in known],
        "corridors": _corridor_json(corridors, inst.size),
        "frames": [{"t": iso(r.time), "name": r.name, "src": r.url,
                    "url": (frame_url_prefix + _mirror_name(r.name)) if frame_url_prefix else None,
                    "quality": round(float(stack.quality[k]), 2),
                    "missing": round(float(stack.missing[k].sum()) / max(float(stack.fov.sum()), 1.0), 3)}
                   for k, r in enumerate(refs)],
        "summary": {"candidates": len(cands),
                    **class_counts(cands),
                    "top_score": cands[0]["score"] if cands else 0.0},
        "candidates": cands,
    }
    return WindowResult(report, len(tracks))


def flag_detector_columns(cands: list[dict[str, Any]], cfg: HunterConfig, width_px: float = 2.5, min_tracks: int = 3) -> int:
    """A real object makes one track. A misbehaving detector column makes
    several: noise peaks that all sit on the same x and link up at assorted
    speeds (seen in CCOR-1 while the Moon is in the field, and in CCOR-2).
    Three or more candidates confined to one column are flagged and marked
    down together. A lone vertical track is left alone: Kreutz comets in
    CCOR-2 climb almost straight up the image."""
    cols = []
    for c in cands:
        xs = [p["x"] for p in c["positions"]]
        cols.append((float(np.median(xs)), max(xs) - min(xs)))
    hit = 0
    for i, c in enumerate(cands):
        if cols[i][1] > width_px or c["class"] != "candidate":
            continue
        mates = sum(1 for j in range(len(cands)) if cols[j][1] <= width_px and abs(cols[j][0] - cols[i][0]) <= width_px)
        if mates >= min_tracks:
            c["flags"].append("detector_column")
            c["score"] = round(c["score"] * 0.55, 1)
            c["tier"] = tier(c["score"], cfg)
            hit += 1
    return hit


def _mirror_name(name: str) -> str:
    return Path(name).with_suffix(".webp").name


def flatten_for_display(img: np.ndarray, scale_px: int = 25, span: float = 0.10) -> np.ndarray:
    """8-bit view of a calibrated coronagraph frame for the blink viewer.

    The corona spans five decades while a faint comet is a ~1 % bump on its
    local background, so no global stretch can show both in 8 bits. Each
    pixel is divided by the mean of its ``scale_px`` neighbourhood instead:
    the corona flattens to mid-grey and anything compact (stars, planets,
    comets) or sharp-edged (CME fronts) stands out by its *relative*
    brightness, +-``span`` mapped to black..white. Pixel values are therefore
    contrast, not brightness; positions are untouched."""
    from scipy import ndimage as ndi
    sky = img > 0
    num = ndi.uniform_filter(np.where(sky, img, 0.0).astype(np.float32), scale_px, mode="nearest")
    den = ndi.uniform_filter(sky.astype(np.float32), scale_px, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(sky & (den > 0.2) & (num > 0), img * den / num - 1.0, -span)
    return np.clip(127.5 + 127.5 * ratio / span, 0, 255).astype(np.uint8)


def mirror_frame(src: Path, dest_dir: Path, quality: int = 0, inst=None) -> Path:
    """Write a grayscale WebP copy for the web viewer. Same-origin (or CORS
    enabled), so the browser may read pixels for difference and centroid work.

    ``quality=0`` is lossless: no compression noise is added on top of the
    source JPEG, and the file is still ~30 % smaller than the colour original
    (C3 ~565 KB, C2 ~360 KB). ``quality=96`` halves that again at ~1 DN rms
    error if bandwidth ever matters more than fidelity."""
    dest = Path(dest_dir) / _mirror_name(src.name)
    if dest.exists():
        return dest
    img = to_intensity(load_rgb(src))
    if str(src).endswith(".npz"):           # calibrated float frame (CCOR): needs a display stretch
        gray = flatten_for_display(img)
    else:
        gray = np.clip(img, 0, 255).astype(np.uint8)
    if inst is not None:                    # CCOR frames are 1024x960: same square canvas as the pipeline
        gray = pad_square(gray, inst.size, inst.pad_top)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if quality <= 0:
        Image.fromarray(gray).save(dest, "WEBP", lossless=True, method=4)
    else:
        Image.fromarray(gray).save(dest, "WEBP", quality=quality, method=4)
    return dest
