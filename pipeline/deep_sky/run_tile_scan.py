"""Scheduled batch worker for the Deep-Sky Blink & Outer-System Anomaly Scanner.

    python -m pipeline.deep_sky.run_tile_scan scan  --run-dir _deepsky_run --data data/deepsky [--tiles 4]
    python -m pipeline.deep_sky.run_tile_scan merge --run-dir _deepsky_run --data data/deepsky
    python -m pipeline.deep_sky.run_tile_scan all   --data data/deepsky            # scan + merge, local use
    python -m pipeline.deep_sky.run_tile_scan scan  --at 133.79,-7.245 ...         # one tile by position

``scan`` claims the next N tiles from the cursor (Firestore transaction when --firestore is given,
otherwise the JSON cursor in --data), processes them inside a wall-clock budget, and writes a
self-contained run directory (run.json + strips). ``merge`` folds a run directory into the published
tree (registry, status, tiles log), prunes it, and mirrors to Firestore / Cloud Storage when configured.
Splitting the two lets the long scan run without holding the site-wide publish lock.

Exit code is 0 whenever the run completed its bookkeeping, even if archives were down: failures are
recorded in run.json/status.json and the affected tiles are re-queued.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from . import catalogs as catmod
from . import redraw
from .adapters import ADAPTERS, LegacyAdapter, SurveyError, SurveyHttp
from .confirm import PENDING, needs_recheck, split
from .config import ADAPTER_OPTS, for_archive, load
from .store import REVIEW_DEFAULT, CloudMirror, candidate_id, merge_run, now_iso, render_strip
from .tiles import FirestoreCursor, LocalCursor, TileGrid
from .vetting import Grid, JplBudget, analyze, build_candidates, build_frames, horizons_spacecraft_km, recheck, sb_ident

CRON = os.environ.get("DEEPSKY_CRON", "43 */3 * * *")


class LockedBudget(JplBudget):
    def __init__(self, n):
        super().__init__(n)
        self.lock = threading.Lock()


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


def next_cron_utc(expr: str, now: datetime | None = None) -> str | None:
    """Next fire time of a simple 'M H/step * * *' style cron (what the workflow uses)."""
    try:
        mi, hr = expr.split()[:2]
        now = now or datetime.now(timezone.utc)
        minute = int(mi)
        if hr.startswith("*/"):
            step = int(hr[2:])
            hours = list(range(0, 24, step))
        elif hr == "*":
            hours = list(range(24))
        else:
            hours = sorted(int(h) for h in hr.split(","))
        for add_day in (0, 1):
            for h in hours:
                cand = now.replace(hour=h, minute=minute, second=0, microsecond=0)
                if add_day:
                    cand = cand.fromtimestamp(cand.timestamp() + 86400, timezone.utc)
                if cand > now:
                    return cand.strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, IndexError):
        return None
    return None


# ---------------------------------------------------------------------------- one tile
def scan_tile(tile: dict, http: SurveyHttp, cfg: dict, jpl: LockedBudget, run_dir: Path, deadline: float) -> dict:
    size = tile["size_deg"] * 3600 + 2 * cfg["margin_arcsec"]
    radius = size / 3600 / 2 * 1.45
    t0 = time.time()
    summary = {"id": tile["id"], "ra": tile["ra"], "dec": tile["dec"], "area_sq_deg": tile["area_sq_deg"],
               "tier": tile.get("tier"), "scanned_at": now_iso(), "archives": {}, "candidates": 0, "errors": []}
    cats = {}
    for name, fn in (("gaia", catmod.gaia), ("allwise", catmod.allwise), ("catwise", catmod.catwise)):
        if name == "allwise" and "NEOWISE" not in cfg["archives"]:
            continue
        try:
            cats[name] = fn(http, tile["ra"], tile["dec"], radius)
        except SurveyError as e:
            cats[name] = catmod.Catalog.empty(name)
            summary["errors"].append(f"{name}: {str(e)[:140]}")
    summary["catalog_sources"] = {k: len(v) for k, v in cats.items()}
    legacy = LegacyAdapter(http)
    candidates: list[dict] = []
    rejected: list[str] = []
    epochs_checked = 0

    def run_archive(name: str):
        acfg = for_archive(cfg, name)
        ad = ADAPTERS[name](http, **ADAPTER_OPTS.get(name, {}))
        info = {"planned": 0, "fetched": 0, "frames": 0, "epochs": [], "log": [], "errors": []}
        if not ad.in_footprint(tile["ra"], tile["dec"]):
            info["log"].append("outside survey footprint")
            return name, info, [], 0
        if time.time() > deadline:
            info["errors"].append("skipped: run time budget exhausted")
            return name, info, [], 0
        try:
            metas = ad.plan(tile["ra"], tile["dec"], size)
        except SurveyError as e:
            info["errors"].append(f"search failed: {str(e)[:160]}")
            return name, info, [], 0
        info["planned"] = len(metas)
        exps = []
        with ThreadPoolExecutor(4) as pool:
            futs = {pool.submit(ad.fetch, m): m for m in metas}
            for f in as_completed(futs):
                try:
                    exps.append(f.result())
                except Exception as e:                     # one bad cutout never sinks the tile
                    info["errors"].append(f"cutout {futs[f].band} {futs[f].mjd:.4f}: {str(e)[:100]}")
        info["fetched"] = len(exps)
        if len(exps) < 2:
            info["log"].append("fewer than 2 cutouts: nothing to blink")
            return name, info, [], 0
        n = int(round(size / ad.pixscale))
        grid = Grid(tile["ra"], tile["dec"], ad.pixscale, n)
        frames, flog = build_frames(sorted(exps, key=lambda e: e.meta.mjd), grid, cats, acfg)
        info["frames"] = len(frames)
        info["zero_points"] = flog["zp"][:40]
        info["dropped"] = flog["dropped"][:20]
        res = analyze(frames, grid, cats, acfg)
        info["epochs"] = res.get("epochs", [])
        info["log"] += res["log"]
        info["mask_fraction"] = res.get("mask_fraction")
        for t in res["static_tracks"]:
            ra, dec = grid.to_world(t.dets[0].x, t.dets[0].y)
            rejected.append(candidate_id({"archive": name, "kind": "intra", "epochs": [
                {"ra": round(float(ra[0]), 7), "dec": round(float(dec[0]), 7), "mjd": round(t.dets[0].t, 6)}]}))
        cands = build_candidates(res, frames, grid, cats, acfg, http, jpl, tile)
        out = []
        for c in cands:
            c["id"] = candidate_id(c)
            c["tile"] = {"id": tile["id"], "ra": tile["ra"], "dec": tile["dec"]}
            try:
                webp, meta = render_strip(c, res, frames, grid)
                (run_dir / "strips").mkdir(parents=True, exist_ok=True)
                (run_dir / "strips" / f"{c['id']}.webp").write_bytes(webp)
                meta["file"] = f"strips/{c['id']}.webp"
                c["strip"] = meta
            except Exception as e:
                c["strip"] = None
                info["errors"].append(f"strip {c['id']}: {type(e).__name__}: {e}")
            c["fits_headers"] = [frames[res["epochs_raw"][k]["idx"][0]].headers for k in
                                 sorted({f for f, *_ in c["_render"]["dets"]})][:8] if c["kind"] != "intra" else \
                                [frames[f].headers for f in sorted({f for f, *_ in c["_render"]["dets"]})][:8]
            c.pop("_render", None)
            if c["obs_code"] == "C51" and c["class"] == "UNCATALOGED_CANDIDATE" and c["kind"] != "inter":
                pos = horizons_spacecraft_km(http, [e["mjd"] for e in c["epochs"]])
                if pos and len(pos) == len(c["epochs"]):
                    for e, p in zip(c["epochs"], pos):
                        e["sc_pos_km"] = p
            c["context_jpeg"] = legacy.jpeg_url(c["epochs"][0]["ra"], c["epochs"][0]["dec"], 120,
                                                0.5 if name != "NEOWISE" else 2.0,
                                                "wise" if name == "NEOWISE" else "optical")
            c["registered_at"] = now_iso()
            c["first_registered"] = c["registered_at"]
            c["review"] = {"status": REVIEW_DEFAULT}
            c["pipeline_version"] = __version__
            out.append(c)
        return name, info, out, len(res.get("epochs", []))

    with ThreadPoolExecutor(len(cfg["archives"]) or 1) as pool:
        for fut in as_completed([pool.submit(run_archive, a) for a in cfg["archives"]]):
            try:
                name, info, cands, ne = fut.result()
            except Exception as e:
                summary["errors"].append(f"archive crashed: {type(e).__name__}: {e}")
                traceback.print_exc()
                continue
            summary["archives"][name] = info
            candidates += cands
            epochs_checked += ne
    # Without the star catalogues nothing can be called uncataloged: publish none of it and re-queue the tile.
    cats_failed = any(e.split(":")[0] in cats for e in summary["errors"])
    if cats_failed:
        candidates = [c for c in candidates if c["class"] != "UNCATALOGED_CANDIDATE"]
    shown, held = split(candidates)
    summary["uncataloged"] = sum(c["class"] == "UNCATALOGED_CANDIDATE" for c in shown)
    summary["held"] = {c["id"]: c["held"] for c in held}
    summary["candidates"] = len(shown)
    summary["duration_s"] = round(time.time() - t0, 1)
    summary["epochs_checked"] = epochs_checked
    ok_archives = [a for a, i in summary["archives"].items() if i.get("frames", 0) >= 2 or "outside" in " ".join(i.get("log", []))]
    summary["ok"] = not cats_failed and bool(ok_archives) and not any("budget" in e for i in summary["archives"].values() for e in i["errors"])
    return {"summary": summary, "candidates": candidates, "rejected_ids": sorted(set(rejected))}


def recheck_held(data: Path, http: SurveyHttp, cfg: dict) -> list[dict]:
    """Run the checks that held leads still lack (JPL was down or out of budget), movers first, oldest first."""
    try:
        held = json.loads((data / "held.json").read_text())["held"]
    except (OSError, ValueError, KeyError):
        return []
    todo = sorted(filter(needs_recheck, held), key=lambda c: (c["held"] != PENDING, c.get("registered_at") or ""))
    stop = time.time() + cfg["recheck_minutes"] * 60
    out, fields = [], {}
    for c in todo[: cfg["recheck_max"]]:
        if time.time() > stop:
            log("re-checks: out of time, the rest waits for the next run")
            break
        try:
            bodies = None
            if c["kind"] != "transient":
                mid = c["epochs"][len(c["epochs"]) // 2]
                key = (c["tile"]["id"], round(mid["mjd"], 3))
                if key not in fields:
                    fields[key] = sb_ident(http, mjd=mid["mjd"], ra=c["tile"]["ra"], dec=c["tile"]["dec"],
                                           hwidth_deg=cfg["tile_deg"] / 2 + 0.02, obs_code=mid["obs_code"])
                bodies = fields[key]
            r = recheck(c, http, cfg, bodies)
        except SurveyError as e:
            log(f"re-check {c['id']}: still no answer ({str(e)[:100]})")
            continue
        except Exception as e:                             # one odd old record never stops the scan
            log(f"re-check {c['id']}: {type(e).__name__}: {e}")
            continue
        log(f"re-check {c['id']}: {r['class']} {(r.get('match') or {}).get('designation', '')}")
        out.append(r)
    return out


def redraw_held(data: Path, run_dir: Path, http: SurveyHttp, deadline: float) -> None:
    """Pictures only: the records stay as they are, merge copies the files."""
    todo, down = redraw.lost(data), 0
    if todo:
        log(f"{len(todo)} held lead(s) without pictures")
    (run_dir / "strips").mkdir(parents=True, exist_ok=True)
    for c in todo:
        if time.time() > deadline:
            log("out of time, run again for the rest")
            break
        try:
            (run_dir / c["strip"]["file"]).write_bytes(redraw.draw(c, http))
            log(f"  {c['id']}: drawn")
            down = 0
        except SurveyError as e:
            log(f"  {c['id']}: no answer from the archive ({str(e)[-120:]})")
            down += 1
            if down == 2:
                log("the archive is down, the next run tries again")
                break
        except Exception as e:                             # one that can't be drawn never stops the others
            log(f"  {c['id']}: {type(e).__name__}: {str(e)[:160]}")


# ---------------------------------------------------------------------------- commands
def cmd_scan(a, cfg) -> int:
    run_dir = Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    tg = TileGrid(cfg["tile_deg"])
    owner = f"{socket.gethostname()}-{os.getpid()}-{os.environ.get('GITHUB_RUN_ID', 'local')}"
    started = time.time()
    deadline = started + cfg["max_minutes"] * 60
    if a.firestore:
        cursor = FirestoreCursor(a.firestore, cfg["tile_deg"], mirror=run_dir / "cursor.json")
    else:
        cursor = LocalCursor(data / "cursor.json", cfg["tile_deg"])
        if (data / "cursor.json").exists():
            (run_dir / "cursor.json").write_text((data / "cursor.json").read_text())
        cursor = LocalCursor(run_dir / "cursor.json", cfg["tile_deg"])
    if a.redraw:
        tiles, positions = [], []
    elif a.at:
        ra, dec = (float(v) for v in a.at.split(","))
        tiles = [tg.tile_at(ra, dec)]
        positions = []
        log(f"manual tile {tiles[0]['id']} at RA {tiles[0]['ra']:.4f} Dec {tiles[0]['dec']:.4f}")
    else:
        positions = cursor.claim(cfg["tiles_per_run"], owner)
        if not positions:
            log("cursor is leased by another worker; nothing to do")
            return 0
        order = tg.order()
        tiles = []
        for p in positions:
            t = tg.tile(int(order[p % tg.total]))
            t["position"] = p
            t["tier"] = tg.tier(t["flat"])
            tiles.append(t)
        log(f"claimed {len(tiles)} tile(s) from the {cursor.backend} cursor: " + ", ".join(t["id"] for t in tiles))
    http = SurveyHttp(cache_dir=Path(a.cache) if a.cache else None, max_requests=a.max_requests)
    jpl = LockedBudget(cfg["jpl_budget"])
    done, failed, summaries, cands, rejected, epochs_checked = [], [], [], [], [], 0
    if not a.redraw:
        cands += recheck_held(data, http, cfg)
    for t in tiles:
        if time.time() > deadline:
            log(f"time budget reached; re-queueing {t['id']}")
            if "position" in t:
                failed.append(t["position"])
            continue
        log(f"tile {t['id']} RA {t['ra']:.4f} Dec {t['dec']:+.4f} (tier {t.get('tier', '-')})")
        try:
            r = scan_tile(t, http, cfg, jpl, run_dir, deadline)
        except Exception as e:
            traceback.print_exc()
            r = {"summary": {"id": t["id"], "ra": t["ra"], "dec": t["dec"], "ok": False, "scanned_at": now_iso(),
                             "errors": [f"{type(e).__name__}: {e}"], "archives": {}}, "candidates": []}
        s = r["summary"]
        summaries.append(s)
        cands += r["candidates"]
        rejected += r.get("rejected_ids", [])
        epochs_checked += s.get("epochs_checked", 0)
        for name, info in s.get("archives", {}).items():
            log(f"  {name}: planned {info['planned']} fetched {info['fetched']} frames {info['frames']} "
                f"epochs {len(info['epochs'])} | " + " | ".join(info["log"][-3:]) + (f" | errors {len(info['errors'])}" if info["errors"] else ""))
        log(f"  -> {s.get('candidates', 0)} candidate(s), {s.get('uncataloged', 0)} uncataloged, {len(s.get('held', {}))} held back, {s.get('duration_s', '?')} s")
        if s.get("ok"):
            done.append(t)
        elif "position" in t:
            failed.append(t["position"])
    redraw_held(data, run_dir, http, deadline if a.redraw else min(deadline, time.time() + cfg["redraw_minutes"] * 60))
    cands, held = split(cands)
    cur = cursor.finish(done, failed, owner, epochs_checked) if not (a.at or a.redraw) else cursor.read()
    run = {"pipeline_version": __version__, "started_at": datetime.fromtimestamp(started, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "finished_at": now_iso(), "duration_s": round(time.time() - started, 1), "tiles_scanned": len(done),
           "tiles_failed": len(failed), "tiles": summaries, "candidates": cands, "held": held, "rejected_ids": rejected, "cursor": cur,
           "cursor_backend": cursor.backend, "http": http.stats(), "archives": cfg["archives"],
           "sky_total_tiles": tg.total, "jpl_calls": cfg["jpl_budget"] - jpl.left}
    (run_dir / "run.json").write_text(json.dumps(run, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
    log(f"run complete: {len(done)} tile(s) done, {len(failed)} re-queued, {len(cands)} candidates, {len(held)} held back, "
        f"{http.requests} requests / {http.bytes / 1e6:.1f} MB")
    return 0


def cmd_merge(a, cfg) -> int:
    schedule = {"cron": CRON, "next_run": next_cron_utc(CRON), "workflow": "deep_sky_tile_scan.yml"}
    status = merge_run(Path(a.data), Path(a.run_dir), cfg, schedule)
    if a.firestore or a.bucket:
        mirror = CloudMirror(a.firestore, a.bucket)
        run = json.loads((Path(a.run_dir) / "run.json").read_text())
        for c in run.get("candidates", []):
            if c.get("strip") and mirror.bucket:
                p = Path(a.run_dir) / c["strip"]["file"]
                if p.exists():
                    url = mirror.upload_strip(c["id"], p.read_bytes(), {"id": c["id"], "fits_headers": c.get("fits_headers")})
                    if url:
                        c["strip"]["url"] = url
        n = mirror.write_candidates(run.get("candidates", []))
        log(f"firestore: {n} candidate doc(s) written; " + "; ".join(mirror.notes))
        reg_p = Path(a.data) / "registry.json"
        reg = json.loads(reg_p.read_text())
        reviews = mirror.export_reviews([c["id"] for c in reg["candidates"]][:600])
        if reviews:
            for c in reg["candidates"]:
                if c["id"] in reviews:
                    c["review"] = reviews[c["id"]]
            reg_p.write_text(json.dumps(reg, separators=(",", ":")))
    log(f"published: registry {status['registry']['total']} ({status['registry']['by_class']}), "
        f"cursor at {status['cursor'].get('current_tile_id')}, {status['data_mb']} MB")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="run_tile_scan", description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["scan", "merge", "all"])
    p.add_argument("--data", default="data/deepsky", help="published deep-sky tree")
    p.add_argument("--run-dir", default="_deepsky_run")
    p.add_argument("--cache", default=".cache/deepsky")
    p.add_argument("--tiles", type=int, help="tiles to claim this run")
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--archives", help="comma list, e.g. NEOWISE,ZTF,PS1")
    p.add_argument("--redraw", action="store_true", help="only draw missing pictures of held leads (every scan does that for a few minutes too); no tile is scanned")
    p.add_argument("--at", help="scan the tile containing RA,Dec (deg) instead of the cursor")
    p.add_argument("--firestore", default=os.environ.get("FIREBASE_PROJECT_ID") or None, help="Firebase project id")
    p.add_argument("--bucket", default=os.environ.get("DEEPSKY_BUCKET") or None, help="Cloud Storage bucket (optional)")
    p.add_argument("--max-requests", type=int, default=2500)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config.py setting")
    a = p.parse_args(argv)
    ov = dict(s.split("=", 1) for s in a.set)
    if a.tiles is not None:
        ov["tiles_per_run"] = a.tiles
    if a.max_minutes is not None:
        ov["max_minutes"] = a.max_minutes
    if a.archives:
        ov["archives"] = a.archives
    cfg = load(ov)
    bad = [x for x in cfg["archives"] if x not in ADAPTERS]
    if bad:
        p.error(f"unknown archive(s) {bad}; choose from {sorted(ADAPTERS)}")
    if a.command in ("scan", "all"):
        rc = cmd_scan(a, cfg)
        if rc:
            return rc
    if a.command in ("merge", "all"):
        return cmd_merge(a, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
