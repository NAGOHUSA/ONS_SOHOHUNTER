"""Test bench for hunter/joint.py: one camera at a time against both together, on windows of the last three weeks.
python scripts/joint_bench.py CHUNK OF OUTDIR     prints scores only; positions go to OUTDIR (locked before upload)."""
import gc
import json
import sys
import tempfile
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from hunter import fieldsearch as FS, freefall as FF, geometry as G, joint as J  # noqa: E402
from hunter.clutter import busy_mask  # noqa: E402
from hunter.config import INSTRUMENTS, HunterConfig, for_instrument  # noqa: E402
from hunter.detect import detect_all  # noqa: E402
from hunter.drift import estimate_drift, tag_sidereal  # noqa: E402
from hunter.http import HttpClient  # noqa: E402
from hunter.pipeline import sun_from_header  # noqa: E402
from hunter.preprocess import build_stack, header_geometry, steady_frames  # noqa: E402
from hunter.sources.base import get_source  # noqa: E402
from hunter.sources.ccor_swpc import load_sidecar  # noqa: E402
from hunter.twocam import camera, carry_over  # noqa: E402

U, H = timezone.utc, timedelta(hours=1)
CFG = HunterConfig()
TMP = Path(tempfile.mkdtemp())
src = get_source("ccor_swpc", HttpClient(CFG.user_agent))


def prep(inst, a, b):
    refs, paths = [], []
    for r in src.list_frames(inst, a, b):
        try:
            paths.append(src.fetch(r, TMP / "frames"))
            refs.append(r)
        except OSError:
            pass
    i = INSTRUMENTS[inst]
    ok = steady_frames(paths, i)
    refs, paths = [refs[k] for k in ok], [paths[k] for k in ok]
    if len(refs) < 12:
        return None
    cfg, geom = for_instrument(CFG, inst), header_geometry(paths, i)
    times = [r.time for r in refs]
    sun = sun_from_header(geom) or G.sun_state_meeus(times[len(times) // 2])
    st = build_stack(paths, times, i, sun.rsun_arcsec, cfg.detect, geom)
    cam = G.Camera(i.plate_scale, st.sun_center, geom["roll_deg"], i.size, geom.get("radial"))
    dets, exp = detect_all(st, cfg.detect), G.expected_star_drift(sun, cam)
    dr = estimate_drift(dets, st.hours, exp, cfg.drift, oriented=True)
    tag_sidereal(dets, st.hours, dr, cfg.drift, st.fov.shape)
    cl = busy_mask([d.subset(~d.sidereal & (d.snr >= cfg.track.k_link)) for d in dets], st.fov.shape)
    v = (dr.vx, dr.vy) if dr.measured else exp
    sky = FF.star_free_sky(st, paths, cam, sun, v, cfg.stacked, dets, cl)
    cor = G.group_corridors(times[len(times) // 2], cam, observer_fraction=i.observer_fraction)
    st.data = st.missing = None
    return {"st": st, "paths": paths, "cam": cam, "sun": sun, "drift": v, "sky": sky, "cor": cor, "cfg": cfg, "geoms": [load_sidecar(p) for p in paths]}


def search(w, sky):
    p = w["cfg"].stacked
    r = FS.field_search(w["st"], w["cor"], w["cam"], w["sun"], p, sky=sky)
    keep = [[(s, sky[i][s].copy()) for s in [np.s_[:, max((y0 - sky[3][1]) * 2, 0):(y1 - sky[3][1]) * 2, x0 * 2:x1 * 2]]] for i in (0, 1) for x0, y0, x1, y1 in p.any_mask]
    f = FF.freefall_search(sky[0], sky[1], w["st"], sky[3], w["st"].sun_center, w["st"].rsun_px, w["drift"], p, sky[2])
    for n, rows in enumerate(keep):
        for s, old in rows:
            sky[n // max(len(p.any_mask), 1)][s] = old
    return r, f


def track(rep):
    day, rows = datetime.fromisoformat(rep["day"]).replace(tzinfo=U), []
    for h, x, y in rep["pos"]:
        t = day + timedelta(hours=int(h[:2]), minutes=int(h[2:]))
        while rows and t < rows[-1][0] - 6 * H:
            t += 24 * H
        rows.append((t, *INSTRUMENTS[rep["cam"]].from_report_xy(x, y)))
    return sorted(rows)


def place(rep, rows, inst, ga, gb):
    """Where the report's path is in camera ``inst`` at time t (binned pixels), a straight line through its positions."""
    x, y = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    if rep["cam"] != inst:
        g0, g1 = (ga, gb) if inst == "CCOR2" else (gb, ga)
        x, y = carry_over(x, y, camera(g0), g0["observer_hae_au"], camera(g1), g1["observer_hae_au"])
        s = 1.8 if inst == "CCOR2" else -1.8
        x, y = x + s, y - s
    h = np.array([(r[0] - rows[0][0]) / H for r in rows])
    fx, fy = np.polyfit(h, x, 1), np.polyfit(h, y, 1)
    return lambda t: (np.polyval(fx, (t - rows[0][0]) / H), np.polyval(fy, (t - rows[0][0]) / H))


def on_path(h, times, at, first, last, before, tol, grow):
    d = [np.hypot(h.x[k] - at(times[k])[0], h.y[k] - at(times[k])[1]) - grow * max((first - times[k]) / H, (times[k] - last) / H, 0) for k in h.frames if first - before * H <= times[k] <= last + H]
    return len(d) >= 3 and float(np.median(d)) <= tol


def main():
    k, of, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    reps = json.loads((ROOT / "scripts/joint_bench_reports.json").read_text())
    tracks = [track(r) for r in reps]
    ends = {t[-1][0] for t in tracks}
    ends |= {datetime(2026, 12, 12, 3, tzinfo=U) + 8 * H * i for i in range(62)}
    for n, end in enumerate(sorted(ends)):
        if n % of != k:
            continue
        t0, row, full = time.time(), {"end": end.strftime("%m-%d %H:%M")}, []
        try:
            a, b = (prep(c, end - 8 * H, end + timedelta(minutes=1)) for c in ("CCOR1", "CCOR2"))
            if not a or not b or a["sky"] is None or b["sky"] is None:
                print(json.dumps(row | {"skip": "frames"}), flush=True)
                continue
            found = {"CCOR1": search(a, a["sky"]), "CCOR2": search(b, b["sky"])}
            pt = J.pointing_between(a["st"].times, a["paths"], b["st"].times, b["paths"], b["st"].hours)
            if pt is None:
                print(json.dumps(row | {"skip": "stars"}), flush=True)
                continue
            sky, parts, m = J.joint_sky(a["sky"], a["st"].times, a["geoms"], b["sky"], b["st"].times, b["geoms"], b["st"].hours, pt, b["cfg"].stacked.clip)
            a["sky"] = None
            found["JOINT"] = search(b, sky)
            row |= {"both": m, "rms": pt.rms}
            ga, gb = a["geoms"][0], b["geoms"][0]
            for name, pair in found.items():
                w, inst = (a, "CCOR1") if name == "CCOR1" else (b, "CCOR2")
                ts = w["st"].times
                for kind, res in zip(("field", "free"), pair):
                    e = {"thr": res["threshold"], "ctl": (res["control"] or [0])[0], "known": {}, "other": []}
                    for h in res["hits"]:
                        sh = J.shares(h, parts, sky[3]) if name == "JOINT" else None
                        hit = [r["id"][7:] for r, t in zip(reps, tracks) if on_path(h, ts, place(r, t, inst, ga, gb), t[0][0], t[-1][0], 3, 6, 3)]
                        close = hit or any(on_path(h, ts, place(r, t, inst, ga, gb), t[0][0], t[-1][0], 8, 25, 3) for r, t in zip(reps, tracks))
                        for i in hit:
                            if i not in e["known"] or h.s > e["known"][i][0]:
                                e["known"][i] = [round(h.s, 2), sh]
                        if not close and len(e["other"]) < 3:
                            e["other"].append([round(h.s, 2), sh])
                        if h.s > 5.5:
                            full.append({"search": name, "kind": kind, "s": round(h.s, 2), "shares": sh, "on": hit, "close": bool(close), "path": [[ts[i].isoformat(), round(float(h.x[i]), 1), round(float(h.y[i]), 1)] for i in h.frames]})
                    row[f"{name}.{kind}"] = e
        except Exception as e:                            # one window must not cost the others
            row["error"] = f"{type(e).__name__}: {e}"
        row["s"] = round(time.time() - t0)
        print(json.dumps(row), flush=True)
        (out / f"{end:%m%d%H%M}.json").write_text(json.dumps({"row": row, "hits": full}))
        found = sky = parts = a = b = None
        gc.collect()


main()
