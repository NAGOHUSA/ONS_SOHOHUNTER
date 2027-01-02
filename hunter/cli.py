"""Command line entry point: ``python -m hunter <command>``.

    hunt        live window for one or more instruments -> data/
    sweep       archival date range in overlapping windows -> data/sweeps/<id>/
    sweep-queue run sweep requests queued in Firestore (needs credentials)
    inject      injection-recovery accuracy measurement on real frames
    accuracy-gate / accuracy-coverage   weekly check helpers (thin windows, all-camera gap)
    sync        push run + candidate summaries to Firestore, pull review state
    selftest    synthetic end-to-end check, no network
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import geometry as G
from .config import INSTRUMENTS, load_config
from .followup import follow_up, make_loader
from .joint import due
from .twocam import second_look
from .http import HttpClient, HttpError
from .pipeline import mirror_frame, run_window
from .report import write_json
from .sources import FrameRef, get_source
from .store import prune, rebuild_index, tree_size_mb
from .timeutil import iso, parse_iso, split_windows
from .triage import build_detections, write_back

log = logging.getLogger("hunter")


def _providers(http: HttpClient, args, manual: Path):
    from .catalog.manual import ManualProvider
    from .catalog.stars import BrightStarProvider
    provs = [BrightStarProvider(), ManualProvider(manual)]
    if not args.offline:
        from .catalog.horizons import HorizonsProvider
        provs.append(HorizonsProvider(http, _extra_bodies(manual)))
        if getattr(args, "reports", True):
            from .catalog.sungrazer import SungrazerReportsProvider
            provs.append(SungrazerReportsProvider(http))
    return provs


def _filed_reports(http: HttpClient, args) -> list:
    """The newest Sungrazer reports (same cached page the known-object check reads), or nothing."""
    if args.offline or not getattr(args, "reports", True):
        return []
    try:
        from .catalog.sungrazer import LISTING, parse_listing
        return parse_listing(http.get_text(LISTING, max_age=900.0))
    except Exception as e:
        log.warning("report listing unavailable for the detections list: %s", e)
        return []


def _extra_bodies(manual: Path) -> dict[str, str]:
    """Optional Horizons designations to track, from config/known_objects.json
    ("horizons": {"DES=96P;CAP": "96P/Machholz"})."""
    try:
        return dict(json.loads(manual.read_text()).get("horizons", {}))
    except (OSError, ValueError):
        return {}


def _sun(http: HttpClient, t: datetime, offline: bool, instrument: str = "C3") -> G.SunState | None:
    """Apparent Sun for the camera's own vantage point. ``None`` for the CCOR
    cameras: their frames carry the spacecraft position, and the pipeline
    works the Sun out from that (falling back to the built-in ephemeris)."""
    inst = INSTRUMENTS[instrument]
    if not inst.marker:
        return None
    if not offline:
        try:
            from .catalog.horizons import sun_state
            return sun_state(http, t, inst.horizons_center)
        except Exception as e:                      # Horizons down: degrade, do not stop
            log.warning("Horizons unavailable (%s); using built-in solar ephemeris", e)
    return G.sun_state_meeus(t, inst.observer_fraction)


def _gather(sources, instrument: str, start: datetime, end: datetime, cache: Path):
    """List + fetch with source fallback. Returns (refs, paths, source_name, errors)."""
    errors = []
    for src in sources:
        if instrument not in getattr(src, "instruments", (instrument,)):
            continue                                # e.g. the NASA LASCO archive has no CCOR frames
        try:
            refs = src.list_frames(instrument, start, end)
            if not refs:
                errors.append(f"{src.name}: no frames listed")
                continue
            got_refs, paths = [], []
            for r in refs:
                try:
                    paths.append(src.fetch(r, cache / "frames"))
                    got_refs.append(r)
                except (HttpError, OSError) as e:
                    errors.append(f"{src.name}: {r.name}: {e}")
            if got_refs:
                return got_refs, paths, src.name, errors
        except Exception as e:
            errors.append(f"{src.name}: {type(e).__name__}: {e}")
    if not errors:
        errors.append(f"no source configured for {instrument} (try --source {INSTRUMENTS[instrument].source})")
    return [], [], "", errors


def _prune_frame_cache(folder: Path, oldest: datetime) -> int:
    """Reduced CCOR frames are kept between runs (they ride in the Actions
    cache, so a run downloads only what is new). Drop the ones that have
    left the window, or the cache would grow by ~300 MB a day."""
    from .timeutil import parse_frame_time
    n = 0
    for p in folder.glob("*.np[yz]"):
        t = parse_frame_time(p.name)
        if t is not None and t < oldest - timedelta(hours=1):
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)
            n += 1
    return n


def _make_sources(args, http: HttpClient):
    names = [s for s in args.source.split(",") if s]
    return [get_source(n, http, root=args.local_root) for n in names]


# ---------------------------------------------------------------------------
def cmd_hunt(args) -> int:
    cfg = load_config(args.config)
    out, cache = Path(args.out), Path(args.cache)
    http = HttpClient(cfg.user_agent, cache_dir=cache / "http", give_up_after=240.0)     # one stalled server must not keep the other cameras waiting
    dropped = http.prune()
    if dropped:
        log.info("dropped %d old or oversized cached downloads", dropped)
    sources = _make_sources(args, http)
    end = parse_iso(args.end) if args.end else datetime.now(timezone.utc)
    start = end - timedelta(hours=args.hours or cfg.window_hours)
    status = {"generated_at": iso(datetime.now(timezone.utc)), "window": {"start": iso(start), "end": iso(end)},
              "instruments": {}, "ok": True}
    pair = None                     # both NOAA cameras added up (hunter/joint.py), every second run
    if args.instruments.find("CCOR1") >= 0 and args.instruments.find("CCOR2") > args.instruments.find("CCOR1"):
        try:
            last = (json.loads((out / "latest_CCOR2.json").read_text()).get("stacked_search") or {}).get("joint") or {}
        except (OSError, ValueError):
            last = {}
        pair = {"last": last, "watch": last.get("watch", []), "due": due(last, end), "now": iso(end)}
    for inst in args.instruments.split(","):
        entry: dict = {"ok": False}
        try:
            refs, paths, src_name, errs = _gather(sources, inst, start, end, cache)
            entry["source_errors"] = errs[:8]
            entry["frames"] = len(refs)
            if len(refs) < cfg.detect.min_frames:
                entry["error"] = f"only {len(refs)} frames in window (need {cfg.detect.min_frames}); upstream gap or outage"
                status["instruments"][inst] = entry
                continue
            entry["last_frame"] = iso(refs[-1].time)
            entry["lag_min"] = round((datetime.now(timezone.utc) - refs[-1].time).total_seconds() / 60.0, 1)
            latest = out / f"latest_{inst}.json"
            last = json.loads(latest.read_text()) if latest.exists() else {}
            previous = last.get("candidates", [])
            res = run_window(inst, refs, paths, cfg, strips_dir=out / "strips",
                             providers=_providers(http, args, Path(args.known)),
                             sun=_sun(http, refs[len(refs) // 2].time, args.offline, inst), previous=previous,
                             watched=(last.get("stacked_search") or {}).get("watch", []),
                             source_name=src_name, frame_url_prefix=f"frames/{inst}/" if args.mirror != "none" else None,
                             pair=pair if pair and (pair["due"] or inst == "CCOR2") else None)
            rep = res.report
            rel = f"reports/{inst}/{rep['run_id']}.json"
            write_json(out / rel, rep)
            write_json(latest, rep)
            if not INSTRUMENTS[inst].marker:
                _prune_frame_cache(cache / "frames" / inst, refs[0].time)
            if args.mirror != "none":
                for p in paths:
                    mirror_frame(p, out / "frames" / inst, args.mirror_quality, INSTRUMENTS[inst])
            entry.update(ok=True, run_id=rep["run_id"], report=rel, **rep["summary"],
                         known_checks=rep["known_checks"], gaps=len(rep["window"]["gaps"]))
            log.info("%s: %d frames, %d candidates (%d strong, %d possible)", inst, len(refs),
                     rep["summary"]["candidates"], rep["summary"]["strong"], rep["summary"]["possible"])
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            log.error("%s failed:\n%s", inst, traceback.format_exc())
        status["instruments"][inst] = entry
    status["ok"] = all(v.get("ok") for v in status["instruments"].values())
    status["pruned"] = prune(out, args.keep_days, args.keep_frames)
    if not (out / "reviews.json").exists():          # the site expects the file; `sync` fills it when Firebase is on
        write_json(out / "reviews.json", {"generated_at": status["generated_at"], "reviews": {}})
    try:
        load = make_loader(lambda i, a, b: _gather(sources, i, a, b, cache)[:2], lambda i, t: _sun(http, t, args.offline, i), cfg)

        def check(entries, pos):
            done = follow_up(out, entries, pos, load, cfg)
            log.info("second camera: %s", second_look(out, entries, pos, lambda i, a, b: _gather(sources, i, a, b, cache)[:2], load, cfg))
            return done
        listed = build_detections(out, args.keep_days, _filed_reports(http, args), check=check)["detections"]
        fixed = write_back(out, listed)
        for v in status["instruments"].values():     # the alert and the status page read these counts
            v.update(fixed.get(v.get("run_id"), {}))
        status["detections"] = {"total": len(listed), "look": sum(d["look"] and d["class"] == "candidate" for d in listed)}
    except Exception as e:                           # the list is a convenience; never block the publish over it
        log.error("detections list failed:\n%s", traceback.format_exc())
        status["detections"] = {"error": f"{type(e).__name__}: {e}"}
    rebuild_index(out)                               # after the late matches, so the run menu shows corrected counts
    status["data_mb"] = round(tree_size_mb(out), 1)
    write_json(out / "status.json", status)
    print(json.dumps(status, indent=1))
    # A feed outage is a *reported* condition, not a crash: exit 0 so the
    # site still deploys with an honest status. --strict flips that for CI.
    return 0 if (status["ok"] or not args.strict) else 1


# ---------------------------------------------------------------------------
def run_sweep(args, cfg, http, sweep_id: str, instrument: str, start: datetime, end: datetime, out_root: Path,
              progress=None) -> dict:
    sources = _make_sources(args, http)
    sdir = out_root / "sweeps" / sweep_id
    windows = split_windows(start, end, args.window or cfg.window_hours, args.overlap)
    summary = {"id": sweep_id, "instrument": instrument, "start": iso(start), "end": iso(end), "status": "running",
               "generated_at": iso(datetime.now(timezone.utc)), "windows": [], "anomalies": [], "known": [], "errors": []}
    best: dict[str, dict] = {}
    all_prev: list[dict] = []
    for wi, (a, b) in enumerate(windows):
        refs, paths, src_name, errs = _gather(sources, instrument, a, b, Path(args.cache))
        if len(refs) < cfg.detect.min_frames:
            summary["windows"].append({"start": iso(a), "end": iso(b), "frames": len(refs), "skipped": "too few frames"})
            summary["errors"].extend(errs[:3])
            continue
        try:
            rep = run_window(instrument, refs, paths, cfg, strips_dir=sdir / "strips",
                             providers=_providers(http, args, Path(args.known)),
                             sun=_sun(http, refs[len(refs) // 2].time, args.offline, instrument), previous=all_prev,
                             source_name=src_name).report
        except Exception as e:
            summary["errors"].append(f"{iso(a)}: {type(e).__name__}: {e}")
            continue
        rel = f"reports/{rep['run_id']}.json"
        write_json(sdir / rel, rep)
        summary["windows"].append({"start": rep["window"]["start"], "end": rep["window"]["end"], "frames": len(refs),
                                   "report": rel, **rep["summary"], "gaps": rep["window"]["gaps"]})
        for c in rep["candidates"]:
            all_prev.append(c)
            cur = best.get(c["id"])
            if cur is None or c["score"] > cur["score"]:
                best[c["id"]] = {**{k: c[k] for k in ("id", "instrument", "class", "tier", "score", "flags", "n", "first",
                                                      "last", "motion", "group", "match", "evidence", "sungrazer_lines")},
                                 "strip": c.get("strip"), "report": rel,
                                 "_start": (c["positions"][0]["x"], c["positions"][0]["y"]),
                                 "_end": (c["positions"][-1]["x"], c["positions"][-1]["y"])}
        if progress:
            progress(wi + 1, len(windows))
        if not args.keep_frames_cache:                     # archival frames are large and re-downloadable
            for p in paths:
                if str(p).startswith(str(Path(args.cache))):
                    Path(p).unlink(missing_ok=True)
                    Path(p).with_suffix(".json").unlink(missing_ok=True)      # CCOR header sidecar
    ranked = link_segments(sorted(best.values(), key=lambda c: -c["score"]))
    summary["anomalies"] = [c for c in ranked if c["class"] == "candidate" and c["tier"] != "weak"]
    summary["known"] = [c for c in ranked if c["class"] != "candidate"]
    summary["weak"] = sum(c["class"] == "candidate" and c["tier"] == "weak" for c in ranked)
    summary["status"] = "done"
    summary["checklist"] = FOLLOW_UP
    write_json(sdir / "summary.json", summary)
    return summary


def link_segments(ranked: list[dict], max_gap_h: float = 14.0) -> list[dict]:
    """A comet that stays in the field for a day shows up in several windows.
    Collapse those into one entry: a lower-ranked candidate is a segment of a
    higher-ranked one if the higher one's motion, extrapolated in time, lands
    on it with a similar velocity. The survivor lists its ``segments``."""
    keep: list[dict] = []
    for c in ranked:
        t_c = parse_iso(c["first"])
        vc = (c["motion"]["vx_px_h"], c["motion"]["vy_px_h"])
        merged = False
        for k in keep:
            if k["instrument"] != c["instrument"]:
                continue
            for seg in [k] + k.get("_segs", []):
                t_end, t_start = parse_iso(seg["last"]), parse_iso(seg["first"])
                anchor_t, anchor = (t_end, seg["_end"]) if t_c >= t_end else (t_start, seg["_start"])
                dt = (t_c - anchor_t).total_seconds() / 3600.0
                if abs(dt) > max_gap_h:
                    continue
                vk = (seg["motion"]["vx_px_h"], seg["motion"]["vy_px_h"])
                speed = max((vk[0] ** 2 + vk[1] ** 2) ** 0.5, 1e-6)
                px, py = anchor[0] + vk[0] * dt, anchor[1] + vk[1] * dt
                miss = ((px - c["_start"][0]) ** 2 + (py - c["_start"][1]) ** 2) ** 0.5
                dv = ((vk[0] - vc[0]) ** 2 + (vk[1] - vc[1]) ** 2) ** 0.5
                if miss <= 8.0 + 0.25 * speed * abs(dt) and dv <= 0.4 * speed + 1.0:
                    k.setdefault("_segs", []).append(c)
                    k.setdefault("segments", []).append({"id": c["id"], "first": c["first"], "last": c["last"],
                                                         "score": c["score"], "report": c["report"]})
                    if c["class"] != "candidate" and k["class"] == "candidate":      # one identified segment identifies the object
                        k["class"], k["match"] = c["class"], c["match"]
                    merged = True
                    break
            if merged:
                break
        if not merged:
            keep.append(c)
    for k in keep:
        k.pop("_segs", None)
    for c in ranked:
        c.pop("_start", None)
        c.pop("_end", None)
    return keep


FOLLOW_UP = [
    "Blink the frames: does the object stay centred in the strip while stars slide by?",
    "Is it in the Sungrazer confirmation lists / yearly tables for that date? (sungrazer.nrl.navy.mil)",
    "Does a planet, bright star or known comet transit there? (Horizons observer @SOHO, Sungrazer 'transits' pages)",
    "Is the motion consistent with a group corridor for that date, or clearly non-group?",
    "Check the level-0.5/1 FITS frames (VSO / LASCO archive): JPEG artefacts and cosmic rays do not survive there.",
    "Is it also in another coronagraph at the same time? (C2/C3 overlap 3.7-6 Rsun; CCOR-1 and CCOR-2 cover 4-20 Rsun, inside C3)",
    "Only then file a report: at least 2 positions in C2 or 3 in C3/CCOR, upper-left pixel coordinates "
    "(1024x1024 for LASCO, 2048x1920 for CCOR: the report lines here are already in that frame).",
]


def cmd_sweep(args) -> int:
    cfg = load_config(args.config)
    http = HttpClient(cfg.user_agent, cache_dir=Path(args.cache) / "http")
    start, end = parse_iso(args.start), parse_iso(args.end)
    if (end - start) > timedelta(days=args.max_days):
        print(f"refusing sweep longer than {args.max_days} days (raise --max-days deliberately)", file=sys.stderr)
        return 2
    sid = args.id or f"{args.instrument}-{start:%Y%m%d%H}-{end:%Y%m%d%H}"
    summary = run_sweep(args, cfg, http, sid, args.instrument, start, end, Path(args.out),
                        progress=lambda i, n: log.info("window %d/%d", i, n))
    rebuild_index(Path(args.out))
    print(json.dumps({k: summary[k] for k in ("id", "status", "errors")} | {"windows": len(summary["windows"]),
                     "anomalies": len(summary["anomalies"]), "known": len(summary["known"])}, indent=1))
    return 0


def cmd_sweep_queue(args) -> int:
    from .firebase_sync import FirestoreSync
    cfg = load_config(args.config)
    fs = FirestoreSync(args.project)
    http = HttpClient(cfg.user_agent, cache_dir=Path(args.cache) / "http")
    done = 0
    for req in fs.claim_sweep_requests(limit=args.limit):
        try:
            start, end = parse_iso(req["start"]), parse_iso(req["end"])
            if req["instrument"] not in INSTRUMENTS or end <= start or (end - start) > timedelta(days=args.max_days):
                raise ValueError("invalid instrument or range")
            args.window, args.overlap = None, 2.0
            s = run_sweep(args, cfg, http, req["id"], req["instrument"], start, end, Path(args.out))
            fs.finish_sweep_request(req["id"], "done", {"anomalies": len(s["anomalies"]), "path": f"sweeps/{req['id']}/summary.json"})
            done += 1
        except Exception as e:
            fs.finish_sweep_request(req["id"], "failed", {"error": f"{type(e).__name__}: {e}"[:300]})
    rebuild_index(Path(args.out))
    print(json.dumps({"processed": done}))
    return 0


def _print_injection(res: dict) -> None:
    print(f"{res['instrument']} {res['window']['start']} .. {res['window']['end']}  ({res['window']['frames']} frames)")
    print(" SNR  injected  linked  >=possible  strong")
    for r in res["recall_by_snr"]:
        print(f"{r['snr']:4.0f}  {r['injected']:8d}  {r['linked']:6.2f}  {r['possible_or_better']:10.2f}  {r['strong']:6.2f}")
    print("candidates on the untouched window:", res["background"])
    print("mean candidates matching no injection:", res["unmatched_with_injection"])


def cmd_inject(args) -> int:
    from .inject import (accuracy_min_frames, insufficient_result, judge_camera, run_injection)
    cfg = load_config(args.config)
    http = HttpClient(cfg.user_agent, cache_dir=Path(args.cache) / "http")
    hours = args.hours or cfg.window_hours
    end = parse_iso(args.end) if args.end else datetime.now(timezone.utc)
    start = end - timedelta(hours=hours)
    refs, paths, _, errs = _gather(_make_sources(args, http), args.instrument, start, end, Path(args.cache))
    min_frames = args.min_frames
    if min_frames is None and args.check:
        min_frames = accuracy_min_frames(args.instrument, hours)
    if min_frames is None:
        min_frames = cfg.detect.min_frames
    thin_ok = bool(args.check or args.min_frames is not None)
    if len(refs) < min_frames:
        if thin_ok:
            res = insufficient_result(args.instrument, len(refs), min_frames, hours, errs)
            print(f"{args.instrument}: INSUFFICIENT DATA — {res['reason']}")
            if errs:
                print("source errors:", "; ".join(errs[:8]))
            if args.json:
                write_json(Path(args.json), res)
            return 0
        print("not enough frames:", errs, file=sys.stderr)
        return 1
    res = run_injection(args.instrument, refs, paths, cfg, snrs=[float(s) for s in args.snr.split(",")],
                        per_trial=args.per_trial, trials=args.trials, seed=args.seed)
    res["status"] = "measured"
    _print_injection(res)
    if args.json:
        write_json(Path(args.json), res)
    if args.check:
        verdict = judge_camera(res, min_recall=args.min_recall)
        print(f"{args.instrument}: {verdict['status'].upper()} — {verdict['reason']}")
        return 1 if verdict["fail_job"] else 0
    return 0


def _list_frame_count(sources, instrument: str, start: datetime, end: datetime) -> tuple[int, list[str]]:
    """Count listed frames without downloading them. Used by the coverage gate."""
    errors = []
    for src in sources:
        if instrument not in getattr(src, "instruments", (instrument,)):
            continue
        try:
            refs = src.list_frames(instrument, start, end)
            if refs:
                return len(refs), errors
            errors.append(f"{src.name}: no frames listed")
        except Exception as e:
            errors.append(f"{src.name}: {type(e).__name__}: {e}")
    if not errors:
        errors.append(f"no source configured for {instrument}")
    return 0, errors


def cmd_accuracy_gate(args) -> int:
    """Read per-camera result JSON files and decide the weekly run."""
    from .inject import judge_run
    results = []
    missing = []
    for path in args.results:
        p = Path(path)
        if not p.exists():
            missing.append(str(p))
            continue
        results.append(json.loads(p.read_text()))
    if missing:
        print("missing accuracy results:", ", ".join(missing), file=sys.stderr)
        return 1
    verdict = judge_run(results, min_recall=args.min_recall)
    print(verdict["reason"])
    for cam in verdict["cameras"]:
        print(f"  {cam.get('instrument')}: {cam['status']} — {cam['reason']}")
    if verdict["all_insufficient"]:
        print("WARNING: accuracy check did not measure any camera; not a pass", file=sys.stderr)
    return 1 if verdict["fail_job"] else 0


def cmd_accuracy_coverage(args) -> int:
    """Fail the weekly run when every camera is below the frame floor.

    A single thin camera is reported and ignored here; that camera's inject
    job records insufficient data and does not fail. This gate exists so a
    day with no usable frames cannot look like a green accuracy check.
    """
    from .inject import accuracy_min_frames, judge_coverage
    cfg = load_config(args.config)
    http = HttpClient(cfg.user_agent, cache_dir=Path(args.cache) / "http")
    hours = args.hours or cfg.window_hours
    end = parse_iso(args.end) if args.end else datetime.now(timezone.utc)
    start = end - timedelta(hours=hours)
    sources = _make_sources(args, http)
    instruments = [s for s in args.instruments.split(",") if s]
    rows = []
    print(f"accuracy coverage {iso(start)} .. {iso(end)}")
    for inst in instruments:
        need = args.min_frames if args.min_frames is not None else accuracy_min_frames(inst, hours)
        n, errs = _list_frame_count(sources, inst, start, end)
        rows.append({"instrument": inst, "frames": n, "min_frames": need, "errors": errs[:8]})
        if n < need:
            print(f"  {inst}: INSUFFICIENT DATA — only {n} frames in the {hours:g}-hour window (need {need})")
        else:
            print(f"  {inst}: {n} frames (need {need})")
    verdict = judge_coverage(rows)
    print(verdict["reason"])
    if verdict["all_insufficient"]:
        print("WARNING: accuracy check did not measure any camera; not a pass", file=sys.stderr)
        return 1
    return 0


def cmd_sync(args) -> int:
    from .firebase_sync import FirestoreSync
    fs = FirestoreSync(args.project)
    out = Path(args.out)
    n = 0
    for inst in INSTRUMENTS:
        latest = out / f"latest_{inst}.json"
        if latest.exists():
            n += fs.push_report(json.loads(latest.read_text()), min_tier=args.min_tier)
    reviews = fs.export_reviews(days=args.days)
    write_json(out / "reviews.json", reviews)
    known = fs.export_known_objects()
    if known is not None:
        write_json(Path(args.known), known)
    print(json.dumps({"candidate_writes": n, "reviews_exported": len(reviews["reviews"])}))
    return 0


def cmd_selftest(args) -> int:
    from .synthetic import selftest
    ok, msg = selftest()
    print(msg)
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hunter", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", default=None, help="TOML overrides (default: config/hunter.toml)")
        p.add_argument("--out", default="data")
        p.add_argument("--cache", default=".cache")
        p.add_argument("--source", default="lasco_nascom,ccor_swpc",
                       help="comma-separated, tried in order; each serves its own cameras "
                            "(lasco_nascom: C2/C3, ccor_swpc: CCOR1/CCOR2, helioviewer: C2/C3, local: any)")
        p.add_argument("--local-root", default="fixtures/frames", help="root for --source local")
        p.add_argument("--known", default="config/known_objects.json")
        p.add_argument("--offline", action="store_true", help="no Horizons / Sungrazer lookups")

    p = sub.add_parser("hunt"); common(p)
    p.add_argument("--instruments", default=",".join(INSTRUMENTS))
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--end", default=None, help="ISO time (default: now)")
    p.add_argument("--mirror", choices=["webp", "none"], default="webp")
    p.add_argument("--mirror-quality", type=int, default=0, help="0 = lossless WebP (default); 90-100 = lossy")
    p.add_argument("--keep-days", type=float, default=30.0)
    p.add_argument("--keep-frames", type=int, default=48)
    p.add_argument("--strict", action="store_true")
    p.set_defaults(fn=cmd_hunt, reports=True)

    p = sub.add_parser("sweep"); common(p)
    p.add_argument("--instrument", required=True, choices=sorted(INSTRUMENTS))
    p.add_argument("--start", required=True); p.add_argument("--end", required=True)
    p.add_argument("--window", type=float, default=None); p.add_argument("--overlap", type=float, default=2.0)
    p.add_argument("--id", default=None); p.add_argument("--max-days", type=float, default=7.0)
    p.add_argument("--keep-frames-cache", action="store_true")
    p.set_defaults(fn=cmd_sweep, reports=True)

    p = sub.add_parser("sweep-queue"); common(p)
    p.add_argument("--project", default=None); p.add_argument("--limit", type=int, default=2)
    p.add_argument("--max-days", type=float, default=7.0); p.add_argument("--keep-frames-cache", action="store_true")
    p.set_defaults(fn=cmd_sweep_queue, reports=True)

    p = sub.add_parser("inject"); common(p)
    p.add_argument("--instrument", required=True, choices=sorted(INSTRUMENTS))
    p.add_argument("--hours", type=float, default=None); p.add_argument("--end", default=None)
    p.add_argument("--snr", default="4,5,6,8,12"); p.add_argument("--per-trial", type=int, default=10)
    p.add_argument("--trials", type=int, default=3); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--json", default=None)
    p.add_argument("--min-frames", type=int, default=None,
                   help="below this many frames, record insufficient data and exit 0 "
                        "(weekly check default: 24 frames in an 8-hour window)")
    p.add_argument("--check", action="store_true",
                   help="weekly accuracy gate: thin windows are insufficient; bright-comet recall below --min-recall fails")
    p.add_argument("--min-recall", type=float, default=0.6)
    p.set_defaults(fn=cmd_inject)

    p = sub.add_parser("accuracy-gate", help="combine per-camera injection JSON; fail if recall dropped or every camera is thin")
    p.add_argument("results", nargs="+")
    p.add_argument("--min-recall", type=float, default=0.6)
    p.set_defaults(fn=cmd_accuracy_gate)

    p = sub.add_parser("accuracy-coverage", help="list frames; fail if every camera is below the accuracy frame floor")
    common(p)
    p.add_argument("--instruments", default=",".join(INSTRUMENTS))
    p.add_argument("--hours", type=float, default=None); p.add_argument("--end", default=None)
    p.add_argument("--min-frames", type=int, default=None,
                   help="same floor for every camera (default: 24 frames in an 8-hour window)")
    p.set_defaults(fn=cmd_accuracy_coverage, reports=False)

    p = sub.add_parser("sync"); common(p)
    p.add_argument("--project", default=None); p.add_argument("--min-tier", default="possible")
    p.add_argument("--days", type=int, default=45)
    p.set_defaults(fn=cmd_sync)

    p = sub.add_parser("selftest"); p.set_defaults(fn=cmd_selftest)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
