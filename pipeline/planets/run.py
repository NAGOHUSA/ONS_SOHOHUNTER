"""Planet Hunter runner.

    python -m pipeline.planets.run scan  --data data/planets --run-dir _planets_run --stars 600 --max-minutes 40
    python -m pipeline.planets.run merge --data data/planets --run-dir _planets_run --public data/public/planets.json

scan only reads data/ and writes a self-contained run directory; merge is the one writer (it runs under the site lock).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from hunter.http import HttpClient, HttpError

from . import catalogs, locate, proof, search, tess, vet

UA = "ONS-PlanetHunter/1.0 (+https://comets.ournightsky.us)"
CLASSES = ("lead", "planet", "candidate", "double", "spill", "impostor", "held")
KEEP = {"lead": 10_000, "planet": 250, "candidate": 250, "held": 300, "double": 40, "spill": 20, "impostor": 60}
KEEP_SIGNALS = 60_000
OTHER_SECTORS = 6
GATE = 7                     # raise when the checks get stricter: leads and held dips from an older gate are judged again at once
ET = ZoneInfo("America/New_York")


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load(p: Path, default):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def dump(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
    tmp.replace(p)


def client(cache: str | None = None) -> HttpClient:
    return HttpClient(user_agent=UA, timeout=60, retries=3, min_interval=0.0, cache_dir=Path(cache) if cache else None)


# ---------------------------------------------------------------- one star
def curves(tb, fb, sig) -> dict:
    """What the page draws: the folded dip and the month of light, thinned, in parts per million."""
    P, t0, dur = sig["period"], sig["t0"], sig["dur_h"] / 24
    ph = search.phase(tb, P, t0) * 24
    lim = min(P * 12, max(3 * dur * 24, 3.0))
    m = np.abs(ph) < lim
    edges = np.linspace(-lim, lim, 62)
    k = np.digitize(ph[m], edges) - 1
    med = float(np.median(fb))
    fold = [[round(float((edges[i] + edges[i + 1]) / 2), 3), round(float((np.mean(fb[m][k == i]) - med) * 1e6))] for i in range(61) if (k == i).sum() > 0]
    t2, f2 = search.rebin(tb, fb, 30.0)
    return {"fold": fold, "points": [[round(float(a), 2), round(float((b - med) * 1e6))] for a, b in zip(ph[m], fb[m])][:1500],
            "month": [[round(float(a), 3), round(float((b - med) * 1e6))] for a, b in zip(t2, f2)], "mids": sig["mids"]}


def look(name: str) -> dict:
    """One star. Whatever goes wrong with it stays with it: a scan must never die on a single file."""
    try:
        return _look(name)
    except Exception as e:                                  # noqa: BLE001
        return {"name": name, "tic": tess.tic_of(name), "signals": [], "error": f"{type(e).__name__}: {e}"[:160]}


def _look(name: str) -> dict:
    """Everything that happens to one star, up to (not including) the catalogues and the second month."""
    out = {"name": name, "tic": tess.tic_of(name), "signals": []}
    lc = tess.read(client().get(tess.url_of(name)))
    if len(lc["t"]) < 5000:
        return out | {"error": "too little data"}
    out |= {"star": lc["star"], "sector": lc["sector"], "camccd": lc["camccd"]}
    tb, fb = search.rebin(lc["t"], search.flatten(lc["t"], lc["f"]))
    keep = np.ones(len(tb), bool)
    for _ in range(3):
        hit = search.search(tb[keep], fb[keep])
        if not hit or hit["sde"] < vet.MIN_SDE:
            break
        v = vet.vet(lc, hit)
        if not v["checks"].get("strong", [False])[0] or any(catalogs.Known.same_period(v["period"], o["period"]) for o in out["signals"]):
            break                                           # too weak, or the leftovers of the dip already taken out
        flat = v.pop("flat")
        v["curves"] = curves(*flat, v) if "mids" in v else None
        out["signals"].append(v)
        if any(not v["checks"].get(k, [True])[0] for k in ("calm", "no_second", "odd_even")):
            break                                           # a double or pulsing star: whatever is left is its echo
        keep &= ~search.in_transit(tb, v["period"], v["t0"], v["dur_h"] / 24, 1.8)
        if keep.sum() < 0.6 * len(tb):
            break
    return out


def _warm(_=None):
    t = np.arange(0, 20, 1 / 144)
    search.search(t, 1 - 0.001 * (t % 3 < 0.1) + 1e-4 * np.sin(97 * t))


# ---------------------------------------------------------------- the second month
def other_months(http, tic: int, sector: int, all_sectors: list[int], sig: dict) -> dict:
    """The strictest check: the same dip must be there again in data from another month."""
    with ThreadPoolExecutor(8) as ex:
        names = {s: n for s, n in zip(all_sectors, ex.map(lambda s: tess.find_in_sector(http, tic, s), all_sectors)) if n}
    found = [(s, n) for s, n in names.items() if s != sector]
    done, errors, stack, against = [], 0, [], []
    dur = sig["dur_h"] / 24
    for s, n in ([(sector, names[sector])] if sector in names else []) + sorted(found, reverse=True)[:OTHER_SECTORS]:
        try:
            lc = tess.read(http.get(tess.url_of(n)))
            if s == sector:
                stack.append(vet.second_dips(lc, sig["period"], sig["t0"], dur))
                continue
            r = vet.repeat_in(lc, sig)
            if not r:
                continue
            done.append(r)
            if r["ok"]:
                stack.append(vet.second_dips(lc, sig["period"], r["t0"], dur))
                v = vet.vet(lc, {"period": r["period"], "t0": r["t0"], "dur": dur, "sde": 99.0})
                against += [(k, s) for k in ("no_second", "odd_even", "on_star", "calm", "raw") if not v["checks"].get(k, [True])[0]]
        except (HttpError, OSError, ValueError) as e:
            errors += 1
            print("repeat check failed", type(e).__name__)
    ok = [r for r in done if r["ok"]]
    # a month in which this dip should have stood out clearly, and did not
    clear = [r for r in done if not r["ok"] and sig["depth"] / max(r["err"], 1e-9) > 8]
    # one noisy month can fail a real planet (TOI-431 d did); a real impostor fails in at least half of them
    against = [(k, s) for k, s in against if sum(1 for q, _ in against if q == k) >= max(1, 0.5 * len(ok))]
    second = None
    if stack:
        d, z, x = vet.hidden_second(stack, dur, sig["period"])
        half = abs(x - 0.5) < 0.03
        if z > (3.8 if half else 5.0) and (d > 0.1 * sig["depth"] or (half and d > vet.MAX_GLOW)):     # small next to the main dip, but too bright for a planet
            second = [round(d * 1e6), round(z, 1), round(x, 2)]
    return {"months": len(found), "tested": done, "ok": len(ok), "missed": len(clear), "errors": errors, "second": second, "against": against, "at": now_iso()}


def closer_look(http, star: dict, sector: int, sig: dict, name: str | None = None) -> dict:
    """The two slow checks, only for a dip that would otherwise be kept: which star dips, and is that star a known variable."""
    out: dict = {"pixels": None, "variable": None, "companion": None, "errors": []}
    try:
        name = name or tess.find_in_sector(http, star["tic"], sector)
        if name:
            out["pixels"] = locate.check(http, name, star, sig["period"], sig["t0"], sig["dur_h"] / 24)
    except Exception as e:                                  # noqa: BLE001  one odd file must never stop a scan
        out["errors"].append("pixels")
        print("pixel check failed", type(e).__name__)
    try:
        if star.get("ra") is not None:
            out["variable"] = catalogs.variable(http, star["ra"], star["dec"], sig["period"])
    except Exception as e:                                  # noqa: BLE001
        out["errors"].append("variables")
        print("variable star list failed", type(e).__name__)
    try:
        if star.get("ra") is not None:
            out["companion"] = catalogs.companion(http, star["ra"], star["dec"], sig["period"])
    except Exception as e:                                  # noqa: BLE001
        out["errors"].append("gaia")
        print("Gaia lookup failed", type(e).__name__)
    return out


def judge_close(cls: str, why: str, sig: dict, look: dict) -> tuple[str, str, dict | None]:
    """The verdict after closer_look. A lead needs all three checks to have been readable."""
    ck, px, v = sig["checks"], look["pixels"], look["variable"]
    if v and v["arcsec"] <= 10:
        ck["calm" if v["kind"] == "variable" else "no_second"] = [False, f"Already listed as a variable star with this rhythm ({v['name']})"]
        return ("double", "A known pair of stars eclipsing each other", v) if v["kind"] == "eb" else ("impostor", "Already known as a star that changes by itself", v)
    if v:
        ck["on_star"] = [False, f"{v['name']}, {v['arcsec']} arcseconds away, changes with this rhythm"]
        return "spill", f"The light of {v['name']}, {v['arcsec']} arcseconds away, is leaking in", v
    g = look.get("companion")
    if g and (g["two"] or g["same"]):
        ck["no_second"] = [False, "Gaia sees two stars here" + (f", circling each other every {g['period']} days" if g["period"] else "")]
        return "double", ck["no_second"][1], None
    if g:
        return "held", f"Gaia sees this star swing by {g['speed']} km/s, so it has another star beside it. That has to be understood first", None
    if px and px["off"]:
        ck["on_star"] = [False, f"The missing light is about {px['arcsec']} arcseconds from this star: a neighbor dips, not this one"]
        return "impostor", ck["on_star"][1], None
    if px and ck.get("on_star", [True])[0]:
        ck["on_star"] = [True, "The missing light sits right on this star"]
    if cls == "lead" and look["errors"]:
        return "held", "One of the last checks could not be read today; will be tried again", None
    return cls, why, None


def judge(star: dict, sig: dict, known: catalogs.Known, twins: list[dict], months: dict | None) -> tuple[str, str, dict | None]:
    """class, reason in plain words, catalogue match"""
    m = known.match(star["tic"], sig["period"])
    if m:
        return {"planet": "planet", "candidate": "candidate", "community": "candidate", "eb": "double", "rejected": "impostor"}[m["kind"]], \
            {"planet": "Already a confirmed planet", "candidate": "Already on NASA's candidate list", "community": "Already reported by another planet hunter",
             "eb": "A known pair of stars eclipsing each other", "rejected": "Already checked by astronomers and ruled out"}[m["kind"]], m
    ck = sig["checks"]
    bad = [k for k, (ok, _) in ck.items() if not ok]
    if star.get("ra") is not None:
        n = known.neighbour(star["tic"], star["ra"], star["dec"], sig["period"])
        if n:
            return "spill", f"The light of {n['name']}, {n['arcmin']} arcminutes away, is leaking in", n
    if twins:
        ck["lonely"] = [False, f"{len(twins)} other star(s) show the same dips at the same moments"]
        return "impostor", ck["lonely"][1], None
    ck["lonely"] = [True, "No other star we checked dips at the same moments"]
    if bad:
        if bad == ["size"] and not sig.get("rp"):
            if sig["depth"] > vet.MAX_DEPTH:                  # no star size needed: a planet can't hide this much of any normal star
                ck["size"] = [False, "The dip is deeper than all of this star's light, so another star must be causing it" if sig["depth"] > 1
                              else f"It hides {sig['depth'] * 100:.0f}% of the star's light, far more than a planet can"]
                return "double", ck["size"][1], None
            return _months_verdict(star, sig, months, ck) or ("held", ck["size"][1], None)     # no size, but the other months may still settle it
        two = {"no_second", "odd_even", "size", "shape"} & set(bad)
        return ("double" if two and "calm" not in bad else "impostor"), ck[main_reason(ck) or bad[0]][1], None
    if known.errors:
        return "held", "The lists of known planets could not all be read; will be checked again", None
    if months is None or (not months["tested"] and months["errors"]):
        return "held", "Waiting for the check against another month of data", None
    if not months["tested"]:
        ck["again"] = [False, "TESS has watched this star for only one month so far"]
        return "held", ck["again"][1], None
    out = _months_verdict(star, sig, months, ck)
    if out:
        return out
    ck["again"] = [True, f"The same dip is there in {months['ok']} of {len(months['tested'])} other months"]
    return "lead", "Passed every check", None


def _months_verdict(star: dict, sig: dict, months: dict | None, ck: dict) -> tuple[str, str, None] | None:
    """What the other months say against a dip. None: nothing."""
    if not months or not months["tested"]:
        return None
    against = months.get("against") or []
    wave = next((s for k, s in against if k == "calm"), None)          # a pulsing star also shows "second dips": name the real cause
    if months.get("second") and wave is None:
        ck["no_second"] = [False, f"All months together show a second, smaller dip ({months['second'][0]:,} parts per million): two stars eclipsing each other"]
        return "double", ck["no_second"][1], None
    if against:
        k, s = ("calm", wave) if wave is not None else against[0]
        ck[k] = [False, f"This check fails in another month (sector {s})"]
        return ("double" if k in ("no_second", "odd_even") else "impostor"), ("The star brightens and fades by itself, and that makes the dips" if k == "calm" else f"{vet.CHECKS[k]}: fails in another month of data"), None
    if (star.get("crowd") or 1.0) < 0.5:
        ck["on_star"] = [False, "Most of the light in this spot comes from other stars, so we can't tell which one dips"]
        return "held", ck["on_star"][1], None
    if months["ok"] == 0 or months["missed"] > months["ok"]:
        ck["again"] = [False, f"Not there in {len(months['tested']) - months['ok']} of {len(months['tested'])} other months"]
        return "impostor", ck["again"][1], None
    return None


REASONS = ("calm", "no_second", "odd_even", "on_star", "lonely", "not_jolt", "size", "shape", "length", "raw", "even", "repeats", "again")


def main_reason(checks: dict) -> str | None:
    """The failed check that says most about what the dip really is."""
    return next((k for k in REASONS if k in checks and not checks[k][0]), None)


def twins_of(rec: dict, sig: dict, signals: list[dict]) -> list[dict]:
    """Other stars of the same month that dip with the same rhythm at the same moments."""
    out = []
    for o in signals:
        if o["tic"] == rec["tic"] or o["s"] != rec["sector"] or abs(o["p"] / sig["period"] - 1) > 0.004:
            continue
        d = abs(float(search.phase(np.float64(o["t0"]), sig["period"], sig["t0"])))
        if d < 0.5 * sig["dur_h"] / 24:
            out.append(o)
    return out


# ---------------------------------------------------------------- cursor
def order(files: list[str]) -> list[str]:
    """Fixed shuffle, so each day's stars come from all over the month's field of view."""
    return sorted(files, key=lambda n: hashlib.sha1(n.encode()).digest())


def claim(cursor: dict, http, want: int) -> tuple[list[str], dict]:
    secs = tess.sectors(http)
    done = set(cursor.get("done", []))
    cur = cursor.get("sector")
    if cur is None or cur in done:
        left = [s for s in secs if s not in done]
        if not left:
            raise SystemExit("every published sector has been searched")
        cur, cursor = left[-1], {**cursor, "index": 0}
    files = order(tess.sector_files(http, cur))
    i = int(cursor.get("index", 0))
    take = files[i:i + want]
    return take, {"sector": cur, "index": i, "sector_stars": len(files), "done": sorted(done), "sectors": secs}


def scan(a) -> None:
    t0 = time.time()
    data, run = Path(a.data), Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    http = client(a.cache)
    if a.sector:
        files = order(tess.sector_files(http, a.sector))
        cur = {"sector": a.sector, "index": a.start, "sector_stars": len(files), "done": [], "sectors": tess.sectors(http), "fixed": True}
        names = files[a.start:a.start + a.stars]
    else:
        names, cur = claim(load(data / "cursor.json", {}), http, a.stars)
    print(f"sector {cur['sector']}: stars {cur['index']}..{cur['index'] + len(names)} of {cur['sector_stars']}")
    known = catalogs.load(http)
    print("known objects:", len(known.rows), known.errors or "")
    recs, finished = {}, 0
    limit = t0 + 60 * a.max_minutes
    jobs = a.jobs or os.cpu_count() or 2
    with ProcessPoolExecutor(jobs, initializer=_warm) as ex:
        it = iter(enumerate(names))
        live = {}
        for i, n in it:
            live[ex.submit(look, n)] = i
            if len(live) >= 3 * jobs:
                break
        while live:
            ready, _ = wait(live, return_when=FIRST_COMPLETED)
            for f in ready:
                recs[live.pop(f)] = f.result()
                if time.time() < limit:
                    nx = next(it, None)
                    if nx:
                        live[ex.submit(look, nx[1])] = nx[0]
    # the cursor only moves over an unbroken run of finished stars
    while finished in recs:
        finished += 1
    recs = [recs[i] for i in sorted(recs) if i < finished]
    fails = [r for r in recs if r.get("error") and "too little" not in r["error"]]
    if len(fails) > 0.3 * max(1, len(recs)):
        raise SystemExit(f"{len(fails)} of {len(recs)} downloads failed; nothing published, the same stars are tried again. First: {fails[0]['error']}")

    old_sig = load(data / "signals.json", [])
    sigs = [{"tic": r["tic"], "s": r["sector"], "p": round(s["period"], 5), "t0": round(s["t0"], 4), "cc": r["camccd"]} for r in recs for s in r["signals"]]
    try:
        nasa = catalogs.nasa_signals(http, cur["sector"])
    except (HttpError, ValueError) as e:
        print("NASA signal list unavailable:", e)
        nasa = {}
    items = []

    def finish(rec, sig):
        cls, why, m = judge(rec["star"], sig, known, twins_of(rec, sig, old_sig + sigs), None)
        months = None
        if cls == "held" and not known.errors:
            months = other_months(http, rec["tic"], rec["sector"], cur["sectors"], sig)
            cls, why, m = judge(rec["star"], sig, known, [], months)
            if cls in ("lead", "held"):
                cls, why, m = judge_close(cls, why, sig, closer_look(http, rec["star"], rec["sector"], sig, rec["name"]))
        items.append(item(rec, sig, cls, why, m, months, nasa))

    for r in recs:
        for s in r["signals"]:
            finish(r, s)

    # Dips that were waiting for another month: look again once a week.
    rechecked = []
    week = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for it_ in load(data / "registry.json", {}).get("items", []):
        if (it_["class"] in ("held", "lead") and (it_.get("checked", "") < week or it_.get("gate", 1) < GATE)) and len(rechecked) < 20 and time.time() < limit + 300:
            sig = {"period": it_["period"], "t0": it_["t0"], "dur_h": it_["dur_h"], "depth": it_["depth_ppm"] / 1e6, "snr": it_["snr"], "rp": it_["rp"],
                   "checks": {k: v for k, v in it_["checks"].items()  if k != "again"}}
            months = other_months(http, it_["star"]["tic"], it_["sector"], cur["sectors"], sig)
            cls, why, m = judge(it_["star"], sig, known, [], months)
            if cls in ("lead", "held"):
                cls, why, m = judge_close(cls, why, sig, closer_look(http, it_["star"], it_["sector"], sig))
            rechecked.append({**it_, "class": cls, "why": why, "match": slim(m), "checks": sig["checks"], "months": trim(months), "checked": now_iso(), "gate": GATE})

    out = {"id": f"{datetime.now(timezone.utc):%Y%m%d%H%M%S}", "at": now_iso(), "sector": cur["sector"], "index": cur["index"], "next": cur["index"] + finished,
           "sector_stars": cur["sector_stars"], "sectors": len(cur["sectors"]), "fixed": bool(cur.get("fixed")), "stars": sum(1 for r in recs if not r.get("error")),
           "unreadable": sum(1 for r in recs if r.get("error")), "items": items, "rechecked": rechecked, "signals": sigs,
           "known_errors": known.errors, "seconds": round(time.time() - t0)}
    dump(run / "run.json", out)
    n = {c: sum(1 for i in items if i["class"] == c) for c in CLASSES}
    print(f"{out['stars']} stars in {out['seconds']} s:", n, "| rechecked", len(rechecked))


def slim(m):
    return {k: m.get(k) for k in ("kind", "name", "period", "rade", "arcmin", "arcsec") if m.get(k) is not None} if m else None


def trim(months):
    return months and {"months": months["months"], "ok": months["ok"], "second": months.get("second"),
                       "tested": [{"sector": r["sector"], "n": r["n"], "depth_ppm": round(r["depth"] * 1e6), "snr": round(r["snr"], 1), "ok": r["ok"],
                                   "t0": round(r["t0"], 4), "period": round(r["period"], 5)} for r in months["tested"]]}


def item(rec, sig, cls, why, m, months, nasa) -> dict:
    s = rec["star"]
    flagged = any(catalogs.Known.same_period(sig["period"], p) for p in nasa.get(rec["tic"], []))
    key = f"{rec['tic']}|{sig['period']:.2f}"
    return {"id": f"ph-{rec['tic']}-{hashlib.sha1(key.encode()).hexdigest()[:4]}", "class": cls, "why": why, "match": slim(m), "sector": rec["sector"],
            "star": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()}, "period": round(sig["period"], 5), "t0": round(sig["t0"], 4),
            "dur_h": round(sig["dur_h"], 2), "depth_ppm": round(sig["depth"] * 1e6), "snr": round(sig["snr"], 1), "sde": sig["sde"],
            "rp": round(sig["rp"], 1) if sig.get("rp") else None, "dips": sig["n"], "each": sig.get("each"), "checks": {k: [bool(a), b] for k, (a, b) in sig["checks"].items()},
            "months": trim(months), "nasa": flagged if nasa else None, "found": now_iso(), "checked": now_iso(), "gate": GATE, "curves": sig.get("curves")}


# ---------------------------------------------------------------- merge
def et_day(iso: str) -> str:
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(ET).strftime("%Y-%m-%d")


def blank_day() -> dict:
    return {"stars": 0, **{c: 0 for c in CLASSES}}


def merge(a) -> None:
    data, r = Path(a.data), json.loads((Path(a.run_dir) / "run.json").read_text())
    st = load(data / "status.json", {"runs": [], "days": {}, "totals": blank_day(), "since": r["at"], "impostors": {}})
    if r["id"] in st["runs"]:
        print("already merged")
        return
    reg = {i["id"]: i for i in load(data / "registry.json", {}).get("items", [])}
    day = et_day(r["at"])
    today = st["days"].setdefault(day, blank_day())
    for box in (today, st["totals"]):
        box["stars"] += r["stars"]
    for it in r["items"]:
        cur = it.pop("curves", None)
        if cur:
            dump(data / "curves" / f"{it['id']}.json", cur)
        prev = reg.get(it["id"])
        if prev:                                             # seen before in another month: keep the first date, count it once
            it["found"] = prev["found"]
            if prev["class"] == "lead" and it["class"] == "held" and prev.get("gate", 1) >= GATE:
                it = prev
        else:
            for box in (today, st["totals"]):
                box[it["class"]] += 1
            if it["class"] in ("impostor", "double") and not it["match"]:
                first = main_reason(it["checks"]) or "other"
                st["impostors"][first] = st["impostors"].get(first, 0) + 1
        reg[it["id"]] = it
    for it in r["rechecked"]:
        was = reg.get(it["id"], {}).get("class")
        if was and it["class"] != was:                       # the count moves with the verdict, so a withdrawn lead is not counted as one
            for box in (today, st["totals"]):
                box[it["class"]] += 1
            for box in (st["days"].get(et_day(it["found"]), {}), st["totals"]):
                box[was] = max(0, box.get(was, 0) - 1)
        reg[it["id"]] = it
    items = []
    for c in CLASSES:
        items += sorted((i for i in reg.values() if i["class"] == c), key=lambda i: i["found"], reverse=True)[:KEEP[c]]
    keep = {i["id"] for i in items}
    for p in (data / "curves").glob("*.json"):
        if p.stem not in keep:
            p.unlink()

    cur = load(data / "cursor.json", {"done": []})
    if not r["fixed"]:
        done = set(cur.get("done", []))
        if r["next"] >= r["sector_stars"]:
            done.add(r["sector"])
        cur = {"sector": r["sector"], "index": r["next"], "sector_stars": r["sector_stars"], "done": sorted(done)}
        dump(data / "cursor.json", cur)
    dump(data / "signals.json", (load(data / "signals.json", []) + r["signals"])[-KEEP_SIGNALS:])
    st |= {"generated_at": now_iso(), "last_scan": r["at"], "runs": (st["runs"] + [r["id"]])[-200:], "days": dict(sorted(st["days"].items())[-90:]),
           "sector": {"n": r["sector"], "done": r["next"], "stars": r["sector_stars"], "searched": len(cur.get("done", [])), "of": r["sectors"]},
           "known_errors": r["known_errors"], "now": {c: sum(1 for i in items if i["class"] == c) for c in CLASSES}}
    dump(data / "registry.json", {"generated_at": now_iso(), "items": items})
    dump(data / "status.json", st)
    try:
        for digest in proof.freeze(data, items):
            print("proof report written, sha256", digest)      # public log: an outside date for the report, never the star
    except (OSError, ValueError, KeyError) as e:
        print("::warning::proof reports not written:", type(e).__name__)
    dump(Path(a.public), public_feed(st, items, data))
    print("merged", r["id"], st["now"])


def public_feed(st: dict, items: list[dict], data: Path) -> dict:
    """The one file anyone may read (live stream). Counts, and dips that are already public knowledge.
    A lead is announced without its star's name or position until astronomers have confirmed it."""
    show = []
    clean = [i for i in items if i["class"] in ("planet", "candidate") and i["match"] and all(v[0] for v in i["checks"].values())]
    for it in sorted(clean, key=lambda i: (i["class"] == "planet", i["found"]), reverse=True)[:60]:
        c = load(data / "curves" / f"{it['id']}.json", None)
        if c and it["snr"] >= 12:
            show.append({"class": it["class"], "name": it["match"]["name"], "period": it["period"], "dur_h": it["dur_h"], "depth_ppm": it["depth_ppm"],
                         "rp": it["match"].get("rade") or it["rp"], "star_rad": it["star"].get("rad"), "teff": it["star"].get("teff"), "dips": it["dips"], "found": it["found"], "fold": c["fold"]})
        if len(show) == 12:
            break
    leads = [{"period": i["period"], "rp": i["rp"], "dur_h": i["dur_h"], "depth_ppm": i["depth_ppm"], "found": i["found"], "months": i["months"]["ok"] + 1}
             for i in items if i["class"] == "lead"][:5]
    return {"generated_at": st["generated_at"], "last_scan": st["last_scan"], "since": st["since"], "sector": st["sector"], "totals": st["totals"], "now": st["now"],
            "days": dict(list(st["days"].items())[-14:]), "impostors": st["impostors"], "refound": show, "leads": leads}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Planet Hunter: search NASA TESS light curves for planet-like dips")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--data", default="data/planets")
    s.add_argument("--run-dir", default="_planets_run")
    s.add_argument("--cache", default="/tmp/planets-cache")
    s.add_argument("--stars", type=int, default=600)
    s.add_argument("--max-minutes", type=float, default=40)
    s.add_argument("--jobs", type=int, default=0)
    s.add_argument("--sector", type=int, default=0, help="test a fixed sector; the cursor is left alone")
    s.add_argument("--start", type=int, default=0)
    s.set_defaults(fn=scan)
    m = sub.add_parser("merge")
    m.add_argument("--data", default="data/planets")
    m.add_argument("--run-dir", default="_planets_run")
    m.add_argument("--public", default="data/public/planets.json")
    m.set_defaults(fn=merge)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
