"""Deterministic sky tiling, scan priority and the stateful scan cursor.

Tiles are equal-area-ish RA/Dec bricks: declination bands of height ``tile_deg``; band j is split into
ceil(360 cos(dec_j) / tile_deg) bricks in RA. A tile id encodes the size, so changing ``tile_deg`` starts
a new sequence instead of silently mixing grids: ``t150-0712-1234`` = 0.150 deg, band 712, brick 1234.

Scan order (``order``): priority tier first, then a golden-ratio (Weyl) sequence inside each tier so
consecutive runs spread over the sky instead of crawling along one band.
  tier 0  |ecliptic lat| <= 5 deg and |galactic lat| >= 20 deg   (movers, low confusion)
  tier 1  |b| >= 50 deg                                       (deepest, cleanest fields)
  tier 2  |beta| <= 15 deg and |b| >= 15 deg
  tier 3  |b| >= 25 deg
  tier 4  |b| >= 10 deg
  tier 5  galactic plane (confusion-limited; last)

The cursor is a single document: Firestore ``scan_cursors/deep_sky_blink`` when a project is configured
(claims are atomic transactions, so two workers never take the same tile), otherwise a JSON file that
travels with the published data. Claimed tiles that do not finish are retried first next time.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PHI = (math.sqrt(5) - 1) / 2
ORDER_VERSION = 1
CURSOR_DOC = ("scan_cursors", "deep_sky_blink")


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class TileGrid:
    tile_deg: float = 0.15

    def __post_init__(self):
        t = self.tile_deg
        nb = int(math.ceil(180.0 / t))
        self.band_dec = -90.0 + (np.arange(nb) + 0.5) * (180.0 / nb)
        self.band_h = 180.0 / nb
        self.band_n = np.maximum(1, np.ceil(360.0 * np.cos(np.radians(self.band_dec)) / t)).astype(np.int64)
        self.band_start = np.concatenate([[0], np.cumsum(self.band_n)[:-1]])
        self.total = int(self.band_n.sum())
        self._order = None

    @property
    def tag(self) -> str:
        return f"t{int(round(self.tile_deg * 1000)):03d}"

    def tile(self, flat: int) -> dict:
        j = int(np.searchsorted(self.band_start, flat, side="right") - 1)
        i = int(flat - self.band_start[j])
        n = int(self.band_n[j])
        ra = (i + 0.5) * 360.0 / n
        dec = float(self.band_dec[j])
        return {"id": f"{self.tag}-{j:04d}-{i:04d}", "flat": int(flat), "ra": round(ra, 6), "dec": round(dec, 6),
                "size_deg": self.tile_deg, "size_arcmin": self.tile_deg * 60,
                "area_sq_deg": round((360.0 / n) * self.band_h * math.cos(math.radians(dec)), 6)}

    def tile_at(self, ra: float, dec: float) -> dict:
        j = int(np.clip(np.floor((dec + 90.0) / self.band_h), 0, len(self.band_dec) - 1))
        n = int(self.band_n[j])
        i = int(np.floor((ra % 360.0) / (360.0 / n))) % n
        return self.tile(int(self.band_start[j] + i))

    def _centres(self):
        j = np.repeat(np.arange(len(self.band_n)), self.band_n)
        i = np.arange(self.total) - self.band_start[j]
        ra = (i + 0.5) * 360.0 / self.band_n[j]
        return ra, self.band_dec[j]

    def order(self) -> np.ndarray:
        """Flat tile indices in scan order (computed once, ~1 s for 1.8 M tiles)."""
        if self._order is None:
            ra, dec = self._centres()
            b = galactic_latitude(ra, dec)
            beta = ecliptic_latitude(ra, dec)
            ab, abeta = np.abs(b), np.abs(beta)
            tier = np.full(self.total, 5, np.int8)
            tier[ab >= 10] = 4
            tier[ab >= 25] = 3
            tier[(abeta <= 15) & (ab >= 15)] = 2
            tier[ab >= 50] = 1
            tier[(abeta <= 5) & (ab >= 20)] = 0
            weyl = (np.arange(self.total) * PHI) % 1.0
            self._order = np.lexsort((weyl, tier)).astype(np.int64)
            self._tiers = tier
        return self._order

    def tier(self, flat: int) -> int:
        self.order()
        return int(self._tiers[flat])


def galactic_latitude(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    ra_gp, dec_gp = np.radians(192.85948), np.radians(27.12825)
    return np.degrees(np.arcsin(np.sin(dec) * np.sin(dec_gp) + np.cos(dec) * np.cos(dec_gp) * np.cos(ra - ra_gp)))


def ecliptic_latitude(ra, dec):
    eps = np.radians(23.4393)
    ra, dec = np.radians(ra), np.radians(dec)
    return np.degrees(np.arcsin(np.sin(dec) * np.cos(eps) - np.cos(dec) * np.sin(eps) * np.sin(ra)))


# ---------------------------------------------------------------------------- cursor
def _fresh(tile_deg: float) -> dict:
    return {"current_tile_id": None, "ra_deg": None, "dec_deg": None, "next_index": 0, "tiles_done": 0,
            "area_sq_deg": 0.0, "epoch_windows_checked": 0, "last_run_at": None, "status": "idle",
            "tile_deg": tile_deg, "order_version": ORDER_VERSION, "retry": [], "lease": None}


class LocalCursor:
    """JSON-file cursor. Safe because the workflow serialises deep-sky runs (concurrency group)."""
    backend = "file"

    def __init__(self, path: Path, tile_deg: float):
        self.path = Path(path)
        self.tile_deg = tile_deg

    def read(self) -> dict:
        if self.path.exists():
            try:
                c = json.loads(self.path.read_text())
                if c.get("tile_deg") == self.tile_deg and c.get("order_version") == ORDER_VERSION:
                    return c
            except ValueError:
                pass
        return _fresh(self.tile_deg)

    def _write(self, c: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(c, indent=1))
        tmp.replace(self.path)

    def claim(self, n: int, owner: str, lease_s: int = 3600) -> list[int]:
        c = self.read()
        lease = c.get("lease")
        if lease and lease.get("until", 0) > time.time() and lease.get("owner") != owner:
            return []                               # someone else is mid-run
        retry = [int(x) for x in c.get("retry", [])][:n]
        fresh = list(range(c["next_index"], c["next_index"] + (n - len(retry))))
        c["retry"] = c.get("retry", [])[len(retry):]
        c["next_index"] += len(fresh)
        c["status"] = "running"
        c["lease"] = {"owner": owner, "until": time.time() + lease_s, "positions": retry + fresh}
        self._write(c)
        return retry + fresh

    def finish(self, done: list[dict], failed: list[int], owner: str, epochs_checked: int) -> dict:
        c = self.read()
        c["tiles_done"] += len(done)
        c["area_sq_deg"] = round(c["area_sq_deg"] + sum(t["area_sq_deg"] for t in done), 5)
        c["epoch_windows_checked"] += epochs_checked
        if done:
            last = done[-1]
            c.update(current_tile_id=last["id"], ra_deg=last["ra"], dec_deg=last["dec"])
        c["retry"] = sorted(set(c.get("retry", [])) | set(failed))[:200]
        c["last_run_at"] = _now()
        c["status"] = "idle"
        c["lease"] = None
        self._write(c)
        return c


class FirestoreCursor(LocalCursor):
    """Same contract, stored in Firestore; claim/finish are transactions."""
    backend = "firestore"

    def __init__(self, project: str, tile_deg: float, mirror: Path | None = None):
        from google.cloud import firestore  # type: ignore
        self.fs = firestore
        self.db = firestore.Client(project=project)
        self.ref = self.db.collection(CURSOR_DOC[0]).document(CURSOR_DOC[1])
        self.tile_deg = tile_deg
        self.mirror = mirror

    def read(self) -> dict:
        snap = self.ref.get()
        c = snap.to_dict() if snap.exists else None
        if not c or c.get("tile_deg") != self.tile_deg or c.get("order_version") != ORDER_VERSION:
            return _fresh(self.tile_deg)
        return c

    def _txn(self, fn):
        @self.fs.transactional
        def run(tx):
            snap = self.ref.get(transaction=tx)
            c = snap.to_dict() if snap.exists else None
            if not c or c.get("tile_deg") != self.tile_deg or c.get("order_version") != ORDER_VERSION:
                c = _fresh(self.tile_deg)
            result = fn(c)
            tx.set(self.ref, c)
            return result, c
        result, c = run(self.db.transaction())
        if self.mirror:
            self._mirror(c)
        return result, c

    def _mirror(self, c):
        self.mirror.parent.mkdir(parents=True, exist_ok=True)
        self.mirror.write_text(json.dumps(c, indent=1, default=str))

    def claim(self, n: int, owner: str, lease_s: int = 3600) -> list[int]:
        def fn(c):
            lease = c.get("lease")
            if lease and lease.get("until", 0) > time.time() and lease.get("owner") != owner:
                return []
            retry = [int(x) for x in c.get("retry", [])][:n]
            fresh = list(range(c["next_index"], c["next_index"] + (n - len(retry))))
            c["retry"] = c.get("retry", [])[len(retry):]
            c["next_index"] += len(fresh)
            c["status"] = "running"
            c["lease"] = {"owner": owner, "until": time.time() + lease_s, "positions": retry + fresh}
            return retry + fresh
        return self._txn(fn)[0]

    def finish(self, done, failed, owner, epochs_checked) -> dict:
        def fn(c):
            c["tiles_done"] += len(done)
            c["area_sq_deg"] = round(c["area_sq_deg"] + sum(t["area_sq_deg"] for t in done), 5)
            c["epoch_windows_checked"] += epochs_checked
            if done:
                c.update(current_tile_id=done[-1]["id"], ra_deg=done[-1]["ra"], dec_deg=done[-1]["dec"])
            c["retry"] = sorted(set(c.get("retry", [])) | set(failed))[:200]
            c["last_run_at"] = _now()
            c["status"] = "idle"
            c["lease"] = None
        return self._txn(fn)[1]
