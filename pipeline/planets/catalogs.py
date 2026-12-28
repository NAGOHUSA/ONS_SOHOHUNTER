"""What is already known: confirmed planets, TESS candidates (official and community), and stars that eclipse each other."""
from __future__ import annotations

import csv
import io
import json
import math
import urllib.parse

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=json&query="
CTOI = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
EB = "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"
TCE_DIR = "https://archive.stsci.edu/missions/tess/catalogs/tce/"
BTJD = 2457000.0
RATIOS = (1.0, 2.0, 0.5, 3.0, 1 / 3)
RANK = {"planet": 0, "candidate": 1, "community": 2, "eb": 3, "rejected": 4}


def _f(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


class Known:
    def __init__(self, rows: list[dict], errors: list[str] | None = None):
        self.errors = errors or []
        self.rows = rows
        self.by_tic: dict[int, list[dict]] = {}
        self.cells: dict[tuple[int, int], list[dict]] = {}
        for r in rows:
            if r["tic"]:
                self.by_tic.setdefault(r["tic"], []).append(r)
            if r["ra"] is not None and r["dec"] is not None:
                self.cells.setdefault((int(r["ra"] * 2), int(r["dec"] * 2)), []).append(r)

    @staticmethod
    def same_period(p: float, q: float | None, tol: float = 0.006) -> bool:
        return bool(q) and any(abs(p / (q * k) - 1) < tol for k in RATIOS)

    def match(self, tic: int, period: float) -> dict | None:
        """The same star with the same rhythm (or a simple multiple of it)."""
        hits = [r for r in self.by_tic.get(tic, []) if self.same_period(period, r["period"])]
        return min(hits, key=lambda r: RANK[r["kind"]]) if hits else None

    def neighbour(self, tic: int, ra: float, dec: float, period: float, arcmin: float = 4.0) -> dict | None:
        """A known signal with this rhythm on a star close enough to spill light into this one."""
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for r in self.cells.get((int(ra * 2) + i, int(dec * 2) + j), []):
                    if r["tic"] == tic or not r["period"]:
                        continue
                    d = 60 * math.hypot((r["ra"] - ra) * math.cos(math.radians(dec)), r["dec"] - dec)
                    if d < arcmin and self.same_period(period, r["period"], 0.004):
                        return {**r, "arcmin": round(d, 2)}
        return None


def load(http) -> Known:
    rows, errors = [], []
    day = 20 * 3600

    def tap(q):
        return json.loads(http.get_text(TAP + urllib.parse.quote_plus(q), max_age=day, timeout=120))

    def planets():
        for r in tap("select pl_name,tic_id,pl_orbper,pl_rade,ra,dec from pscomppars where pl_orbper is not null"):
            t = str(r.get("tic_id") or "").replace("TIC", "").strip()
            rows.append({"kind": "planet", "name": r["pl_name"], "tic": int(t) if t.isdigit() else 0, "period": _f(r["pl_orbper"]),
                         "ra": _f(r["ra"]), "dec": _f(r["dec"]), "rade": _f(r["pl_rade"])})

    def tois():
        for r in tap("select tid,toidisplay,tfopwg_disp,pl_orbper,pl_rade,ra,dec from toi"):
            rows.append({"kind": "rejected" if r["tfopwg_disp"] in ("FP", "FA") else "candidate", "name": r["toidisplay"], "tic": int(r["tid"]),
                         "period": _f(r["pl_orbper"]), "ra": _f(r["ra"]), "dec": _f(r["dec"]), "rade": _f(r["pl_rade"])})

    def ctois():
        for r in csv.DictReader(io.StringIO(http.get_text(CTOI, max_age=day, timeout=120))):
            rows.append({"kind": "community", "name": f"CTOI-{r['CTOI']}", "tic": int(r["TIC ID"]), "period": _f(r["Period (days)"]),
                         "ra": _f(r["RA"]), "dec": _f(r["Dec"]), "rade": _f(r["Planet Radius (R_Earth)"])})

    def ebs():
        for r in csv.DictReader(io.StringIO(http.get_text(EB, max_age=30 * 86400, timeout=120))):
            rows.append({"kind": "eb", "name": f"Eclipsing binary TIC {r['tess_id']}", "tic": int(r["tess_id"]), "period": _f(r["period"]),
                         "ra": _f(r["ra"]), "dec": _f(r["dec"]), "rade": None})

    for name, fn in (("planets", planets), ("TOI", tois), ("CTOI", ctois), ("EB", ebs)):
        n = len(rows)
        try:
            fn()
            if len(rows) - n < 500:
                raise ValueError(f"only {len(rows) - n} rows")
        except Exception as e:                      # noqa: BLE001  a missing list must be visible, never silent
            errors.append(f"{name}: {e}")
    return Known(rows, errors)


def nasa_signals(http, sector: int) -> dict[int, list[float]]:
    """Periods NASA's own search flagged in this sector (threshold crossing events): star -> periods."""
    import re
    page = http.get_text(TCE_DIR, max_age=day_s(1))
    m = re.search(rf'href="(tess\d+-s0*{sector}-s0*{sector}_dvr-tcestats\.csv)"', page)
    if not m:
        return {}
    txt = "\n".join(x for x in http.get_text(TCE_DIR + m.group(1), max_age=day_s(30), timeout=120).splitlines() if not x.startswith("#"))
    out: dict[int, list[float]] = {}
    for r in csv.DictReader(io.StringIO(txt)):
        p = _f(r.get("tce_period"))
        if p:
            out.setdefault(int(r["ticid"]), []).append(p)
    return out


def day_s(n: float) -> float:
    return n * 86400.0
