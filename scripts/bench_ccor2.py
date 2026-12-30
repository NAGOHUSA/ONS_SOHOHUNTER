"""Replay one day of CCOR-2 windows with the live settings (throwaway benchmark)."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from hunter import fieldsearch as FS
from hunter import followup as FU
from hunter.catalog.stars import BrightStarProvider
from hunter.config import INSTRUMENTS, for_instrument, load_config
from hunter.http import HttpClient
from hunter.pipeline import run_window
from hunter.preprocess import build_stack, header_geometry
from hunter.sources import get_source
from hunter.sources.base import FrameRef
from hunter.timeutil import iso, parse_iso
from hunter.triage import triage

day, step = parse_iso(sys.argv[1] + "T00:00:00Z"), float(sys.argv[2])
src = get_source("ccor_swpc", HttpClient("ONS_SOHOHUNTER/2.0"), root=None)
refs = src.list_frames("CCOR2", day - timedelta(hours=8.1), day + timedelta(hours=24.1))
def get(r):
    try: return r.time, src.fetch(r, Path("fr"))
    except Exception as e: print("skip", r.name, e); return None
with ThreadPoolExecutor(6) as ex: F = sorted((q for q in ex.map(get, refs) if q), key=lambda q: q[0])
F = [(t, Path(getattr(p, "path", p))) for t, p in F]
print(len(F), "frames", flush=True)
orig, side = FS.field_search, {}
def both(stack, cors, cam, sun, p, dets=None, clutter=None, paths=None, sky=None, _sky=None):
    out = orig(stack, cors, cam, sun, p, dets, clutter, paths, None)
    if side.get("sky") is not None:
        r = orig(stack, cors, cam, sun, p, dets, clutter, paths, side.pop("sky"))
        side["clean"] = {"threshold": r["threshold"], "control": r["control"], "hits": [row(h, stack) for h in r["hits"][:8]]}
    side["family"] = {"threshold": out["threshold"], "control": out["control"], "hits": [row(h, stack) for h in out["hits"][:8]]}
    return out
def row(h, stack):
    return {"s": round(h.s, 2), "group": h.group, "streak": round(h.streak, 2), "r": 0, "positions": [{"t": iso(stack.times[int(k)]), "x": round(float(h.x[k]), 1), "y": round(float(h.y[k]), 1)} for k in h.frames]}
FS.field_search = both
import hunter.freefall as FF
osky, ofree = FF.star_free_sky, FF.freefall_search
def sky2(*a, **k):
    s = osky(*a, **k); side["sky"] = s; return s
def free2(cube, wt, stack, *a, **k):
    r = ofree(cube, wt, stack, *a, **k)
    side["free"] = {"threshold": r["threshold"], "control": r["control"], "hits": [row(h, stack) for h in r["hits"][:10]]}
    return r
FF.star_free_sky, FF.freefall_search = sky2, free2
cfg, out, t = load_config(), [], day
while t < day + timedelta(hours=24):
    S = [(q, p) for q, p in F if t - timedelta(hours=8) <= q <= t + timedelta(seconds=30)]
    if len(S) >= 12:
        t0 = time.time(); side.clear(); st = Path("strips"); st.mkdir(exist_ok=True)
        try:
            rep = run_window("CCOR2", [FrameRef("CCOR2", q, p.name, "") for q, p in S], [p for _, p in S], cfg, strips_dir=st, providers=[BrightStarProvider()]).report
        except Exception as e:
            print(iso(t), "failed", repr(e), flush=True); t += timedelta(hours=step); continue
        cs = []
        for c in rep["candidates"]:
            if c["tier"] == "weak": continue
            c = {**{k: c.get(k) for k in ("id", "tier", "score", "flags", "n", "method", "group", "positions", "motion", "evidence", "stacked")}, **triage(c, st / f"{c['id']}.png")}
            if c["look"] or "unconfirmed" in c["flags"]:
                a, b = parse_iso(c["positions"][0]["t"]) - timedelta(hours=2), t
                Q = [(q, p) for q, p in F if a <= q <= b]
                ps = [p for _, p in Q]; g = header_geometry(ps, INSTRUMENTS["CCOR2"])
                m = FU.measure(build_stack(ps, [q for q, _ in Q], INSTRUMENTS["CCOR2"], g["rsun_arcsec"], for_instrument(cfg, "CCOR2").detect, g), c["positions"], for_instrument(cfg, "CCOR2"))
                c["followup"] = {**m, "why": FU.verdict(m, c.get("method") == "stacked")}
            cs.append(c)
        out.append({"end": iso(t), "last": rep["window"]["end"], "sec": round(time.time() - t0), "stk": rep["stacked_search"], "side": {k: v for k, v in side.items() if k != "sky"}, "c": cs})
        print(iso(t), out[-1]["sec"], "s", (rep["stacked_search"] or {}).get("any_path"), flush=True)
        Path("bench.json").write_text(json.dumps(out))
    t += timedelta(hours=step)
