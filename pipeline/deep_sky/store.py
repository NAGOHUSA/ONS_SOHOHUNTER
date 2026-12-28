"""Published output of the deep-sky pipeline.

Static tree (served from GitHub Pages next to the SOHO data, never committed to git)::

    data/deepsky/status.json          telemetry for the workbench bar (cursor, area, archives, schedule)
    data/deepsky/registry.json        ranked Discovery Candidate Registry (capped, see config keep_*)
    data/deepsky/held.json            leads that did not earn a place in the registry, each with the reason (confirm.py)
    data/deepsky/tiles.json           log of recently scanned tiles
    data/deepsky/cursor.json          scan cursor (file backend, or a mirror of the Firestore document)
    data/deepsky/strips/<id>.webp     aligned multi-epoch blink strip: row 1 epochs, row 2 differences

Optional mirrors: Firestore ``deep_sky_candidates/{id}`` (machine fields under ``auto`` so a re-scan never
overwrites a human ``review``), and Cloud Storage ``gs://<bucket>/deep_sky/strips/<id>.webp`` plus
``.../headers/<id>.json`` (Blaze plan only).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .confirm import merge_held, split
from .vetting import Frame, Grid, robust_stats

REVIEW_DEFAULT = "unreviewed"


def candidate_id(c: dict) -> str:
    """Also takes a bare {archive, kind, epochs: [{ra, dec, mjd}]}, which is how rejected tracks are named."""
    e = c["epochs"][0]
    key = f"{c['archive']}|{c['kind']}|{e['ra']:.4f}|{e['dec']:.4f}|{e['mjd']:.3f}"
    return f"ds-{c['archive'].lower()}-{hashlib.sha1(key.encode()).hexdigest()[:10]}"


def _u8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    a = np.where(np.isfinite(a), a, lo)
    return (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)


def paint(imgs: list[np.ndarray], diffs: list[np.ndarray], k: int) -> bytes:
    """The strip itself: cut-outs over their differences, each pixel drawn k times as large."""
    size = imgs[0].shape[0]
    stack = np.concatenate([i[np.isfinite(i)] for i in imgs]) if imgs else np.zeros(1)
    med, sig = robust_stats(stack) if stack.size > 50 else (0.0, 1.0)
    sig = sig if np.isfinite(sig) and sig > 0 else 1.0
    hi = np.nanpercentile(stack, 99.7) if stack.size else 1.0
    asin = lambda a: np.arcsinh((a - med) / (2 * sig))
    lo_a, hi_a = asin(med - 2 * sig), asin(max(hi, med + 10 * sig))
    dstack = np.concatenate([d[np.isfinite(d)] for d in diffs]) if diffs else np.zeros(1)
    _, dsig = robust_stats(dstack) if dstack.size > 50 else (0.0, sig)
    dsig = dsig if np.isfinite(dsig) and dsig > 0 else sig
    # array row 0 is the south edge of the grid; flip so north is up and east left, as on the sky
    row1 = [_u8(asin(i), lo_a, hi_a)[::-1] for i in imgs]
    row2 = [_u8(d, -6 * dsig, 6 * dsig)[::-1] for d in diffs]
    n = len(imgs)
    W, H = n * size * k + (n - 1) * 2, 2 * size * k + 2
    canvas = Image.new("L", (W, H), 24)
    for j in range(n):
        for row, arr in ((0, row1[j]), (1, row2[j])):
            im = Image.fromarray(arr).resize((size * k, size * k), Image.NEAREST)
            canvas.paste(im, (j * (size * k + 2), row * (size * k + 2)))
    buf = io.BytesIO()
    canvas.save(buf, "WEBP", quality=82, method=6)
    return buf.getvalue()


def render_strip(c: dict, res: dict, frames: list[Frame], grid: Grid, max_cells: int = 10) -> tuple[bytes, dict]:
    """Two-row WebP strip on the common grid: aligned epochs (asinh) over differences (linear, +/-6 sigma)."""
    rd = c["_render"]
    kind = rd["kind"]
    epochs = res["epochs_raw"]
    fwhm = res["fwhm_px"]
    if kind == "intra":
        visit = frames[rd["dets"][0][0]].visit
        e_idx = next(k for k, e in enumerate(epochs) if e["visit"] == visit)
        cells_src = [(i, frames[i].det, frames[i].mjd, "+".join(sorted(frames[i].bands))) for i in epochs[e_idx]["idx"]]
        others = [e["img"] for k, e in enumerate(epochs) if k != e_idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tpl = np.nanmedian(np.stack(others), axis=0) if len(others) >= 2 else np.nanmedian(
                np.stack([frames[i].det for i in epochs[e_idx]["idx"]]), axis=0)
        templates = {i: tpl for i, *_ in cells_src}
    else:
        cells_src = [(k, e["img"], e["mjd"], "+".join(sorted(frames[e["idx"][0]].bands))) for k, e in enumerate(epochs)]
        templates = {}
        keys = ["+".join(sorted({b for i in e["idx"] for b in frames[i].bands})) for e in epochs]
        for k in range(len(epochs)):
            same = [e["img"] for j, e in enumerate(epochs) if j != k and keys[j] == keys[k]]
            others = same if len(same) >= 2 else [e["img"] for j, e in enumerate(epochs) if j != k]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                templates[k] = np.nanmedian(np.stack(others), axis=0) if len(others) > 1 else others[0]
    det_at = {f: (x, y) for f, x, y in rd["dets"]}
    if len(cells_src) > max_cells:                     # keep the detected cells, then fill evenly
        keep = [s for s in cells_src if s[0] in det_at]
        rest = [s for s in cells_src if s[0] not in det_at]
        step = max(1, len(rest) // max(1, max_cells - len(keep)))
        cells_src = sorted(keep + rest[::step][: max(0, max_cells - len(keep))], key=lambda s: s[2])
    xs = [x for _, x, _ in rd["dets"]]
    ys = [y for _, _, y in rd["dets"]]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    # The cut-out must hold the whole path: a fixed cap used to leave the first position of a fast
    # mover outside its own picture (ds-ztf-654d025a3c). Only the grid itself limits it now.
    reach = 0.5 * max(max(xs) - min(xs), max(ys) - min(ys)) + 3 * fwhm
    half = int(math.ceil(min(grid.n // 2, max(16, 4 * fwhm, reach))))
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    size = 2 * half + 1
    k = int(max(1, min(6, math.ceil(112 / size))))

    def crop(a):
        out = np.full((size, size), np.nan, np.float32)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(a.shape[1], x0 + size), min(a.shape[0], y0 + size)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
        return out

    imgs = [crop(src) for _, src, _, _ in cells_src]
    diffs = [crop(src - templates[f]) for f, src, _, _ in cells_src]
    n = len(imgs)
    first = c["epochs"][0]
    gx, gy = grid.to_pix(first["ra"], first["dec"])
    to_cell = lambda x, y: [round((x - x0 + 0.5) * k, 1), round((y0 + size - 0.5 - y) * k, 1)]
    meta = {
        "cell": size * k, "gap": 2, "n": n, "scale": k, "crop": [x0, y0, size], "grid": grid.describe(),
        "orientation": "north up, east left; cell px -> grid px: gx = x0 - 0.5 + cx/scale, gy = y0 + size - 0.5 - cy/scale",
        "crosshair": to_cell(float(gx[0]), float(gy[0])),
        "rows": ["aligned epochs (asinh)", "difference vs template (+/-6 sigma)"],
        "cells": [{"mjd": round(m, 6), "iso": _iso(m), "band": b,
                   "det": (to_cell(*det_at[f]) if f in det_at else None)} for f, _, m, b in cells_src],
    }
    return paint(imgs, diffs, k), meta


def _iso(mjd):
    from .vetting import mjd_to_iso
    return mjd_to_iso(mjd)


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------- registry
def _read(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), default=_json_default))
    tmp.replace(p)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o).__name__)


def merge_run(out_dir: Path, run_dir: Path, cfg: dict, schedule: dict | None = None) -> dict:
    """Fold one scan run (run_dir/run.json + strips) into the published tree and prune it."""
    out_dir, run_dir = Path(out_dir), Path(run_dir)
    run = _read(run_dir / "run.json", None)
    if run is None:
        raise SystemExit(f"{run_dir}/run.json not found")
    (out_dir / "strips").mkdir(parents=True, exist_ok=True)
    for f in (run_dir / "strips").glob("*.webp"):
        (out_dir / "strips" / f.name).write_bytes(f.read_bytes())
    reg = _read(out_dir / "registry.json", {"candidates": []})
    by_id = {c["id"]: c for c in reg.get("candidates", [])}
    for c in run.get("candidates", []) + run.get("held", []):
        old = by_id.get(c["id"])
        if old and "held" in c and old["class"].startswith("KNOWN"):
            continue                                     # named already; this time only the service was down
        c = {k: v for k, v in c.items() if k != "held"}
        if old:
            c["first_registered"] = old.get("first_registered", c.get("first_registered"))
            c["review"] = old.get("review", c.get("review"))
        by_id[c["id"]] = c
    # Withdraw records this run looked at again and rejected (e.g. tracks made of fixed stars), unless a person
    # has reviewed them. Only an explicit rejection removes a record: a failed download never does.
    for cid in set(run.get("rejected_ids", [])) - {c["id"] for c in run.get("candidates", [])}:
        if cid in by_id and (by_id[cid].get("review") or {}).get("status") in (None, REVIEW_DEFAULT):
            del by_id[cid]
    # Only proven leads stay in the registry; the rest waits in held.json with its reason (confirm.py).
    cands, unproven = split(list(by_id.values()))
    held = merge_held(_read(out_dir / "held.json", {"held": []})["held"], unproven,
                      {c["id"] for c in cands} | set(run.get("rejected_ids", [])), cfg["keep_held"])
    _write(out_dir / "held.json", {"generated_at": now_iso(), "count": len(held), "held": held})
    unc = sorted([c for c in cands if c["class"] == "UNCATALOGED_CANDIDATE"], key=lambda c: -c["score"])
    known = sorted([c for c in cands if c["class"].startswith("KNOWN")], key=lambda c: c.get("registered_at", ""), reverse=True)
    art = sorted([c for c in cands if c["class"] == "ARTIFACT_SUSPECT"], key=lambda c: c.get("registered_at", ""), reverse=True)
    reviewed = [c for c in cands if (c.get("review") or {}).get("status") not in (None, REVIEW_DEFAULT)]
    keep = {c["id"]: c for c in unc[: cfg["keep_uncataloged"]] + known[: cfg["keep_known"]] + art[: cfg["keep_artifacts"]] + reviewed}
    final = sorted(keep.values(), key=lambda c: (c["class"] != "UNCATALOGED_CANDIDATE", -c["score"]))
    _write(out_dir / "registry.json", {"generated_at": now_iso(), "count": len(final), "candidates": final})
    used = {Path(c["strip"]["file"]).name for c in final + held if c.get("strip")}        # held ones too: the dashboard lists them
    for f in (out_dir / "strips").glob("*.webp"):
        if f.name not in used:
            f.unlink()
    tiles = _read(out_dir / "tiles.json", {"tiles": []})["tiles"]
    tiles = (run.get("tiles", []) + tiles)[: cfg["keep_tiles_log"]]
    _write(out_dir / "tiles.json", {"generated_at": now_iso(), "tiles": tiles})
    if run.get("cursor"):
        _write(out_dir / "cursor.json", run["cursor"])
    cursor = run.get("cursor") or _read(out_dir / "cursor.json", {})
    counts = {}
    for c in final:
        counts[c["class"]] = counts.get(c["class"], 0) + 1
    status = {
        "generated_at": now_iso(),
        "cursor": {k: cursor.get(k) for k in ("current_tile_id", "ra_deg", "dec_deg", "next_index", "tiles_done",
                                              "area_sq_deg", "epoch_windows_checked", "last_run_at", "status", "tile_deg")},
        "cursor_backend": run.get("cursor_backend", "file"),
        "last_run": {k: run.get(k) for k in ("started_at", "finished_at", "tiles_scanned", "tiles_failed", "http", "archives", "duration_s")},
        "registry": {"total": len(final), "by_class": counts}, "held": len(held),
        "archives": sorted({a for t in tiles[:50] for a in t.get("archives", {})}) or cfg["archives"],
        "schedule": schedule or {},
        "sky_total_tiles": run.get("sky_total_tiles"),
        "data_mb": round(sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e6, 2),
    }
    _write(out_dir / "status.json", status)
    return status


# ---------------------------------------------------------------------------- optional cloud mirrors
class CloudMirror:
    """Firestore registry + Cloud Storage strips. Both optional and fail-soft."""

    def __init__(self, project: str | None, bucket: str | None):
        self.db = self.bucket = None
        self.notes = []
        if project:
            try:
                from google.cloud import firestore  # type: ignore
                self.fs = firestore
                self.db = firestore.Client(project=project)
            except Exception as e:                     # pragma: no cover - depends on credentials
                self.notes.append(f"firestore unavailable: {e}")
        if bucket:
            try:
                from google.cloud import storage  # type: ignore
                self.bucket = storage.Client(project=project).bucket(bucket)
            except Exception as e:                     # pragma: no cover
                self.notes.append(f"storage unavailable: {e}")

    def upload_strip(self, cid: str, webp: bytes, headers: dict) -> str | None:
        if not self.bucket:
            return None
        try:
            b = self.bucket.blob(f"deep_sky/strips/{cid}.webp")
            b.cache_control = "public, max-age=31536000, immutable"
            b.upload_from_string(webp, content_type="image/webp")
            h = self.bucket.blob(f"deep_sky/headers/{cid}.json")
            h.cache_control = "public, max-age=86400"
            h.upload_from_string(json.dumps(headers, default=_json_default), content_type="application/json")
            return f"https://storage.googleapis.com/{self.bucket.name}/deep_sky/strips/{cid}.webp"
        except Exception as e:                         # pragma: no cover
            self.notes.append(f"strip upload failed: {str(e)[:120]}")
            return None

    def write_candidates(self, cands: list[dict], min_score: float = 0.0) -> int:
        if not self.db:
            return 0
        n = 0
        batch = self.db.batch()
        for c in cands:
            if c["class"] == "ARTIFACT_SUSPECT" or c["score"] < min_score:
                continue
            auto = {k: c.get(k) for k in ("archive", "kind", "regime", "class", "score", "breakdown", "flags", "bands",
                                          "motion", "colour", "match", "epochs", "vetting_log", "obs_code", "tile",
                                          "strip", "registered_at")}
            ref = self.db.collection("deep_sky_candidates").document(c["id"])
            batch.set(ref, {"auto": json.loads(json.dumps(auto, default=_json_default)), "archive": c["archive"],
                            "class": c["class"], "score": c["score"], "regime": c["regime"],
                            "registeredAt": c["registered_at"], "updatedAt": self.fs.SERVER_TIMESTAMP}, merge=True)
            n += 1
            if n % 400 == 0:
                batch.commit()
                batch = self.db.batch()
        batch.commit()
        return n

    def export_reviews(self, ids: list[str]) -> dict:
        """Human review state for candidates on the public registry (so visitors read static JSON)."""
        if not self.db:
            return {}
        out = {}
        for i in range(0, len(ids), 30):
            q = self.db.collection("deep_sky_candidates").where("__name__", "in",
                [self.db.collection("deep_sky_candidates").document(x) for x in ids[i:i + 30]])
            for d in q.stream():
                r = (d.to_dict() or {}).get("review")
                if r and r.get("status"):
                    out[d.id] = {"status": r["status"], "note": (r.get("note") or "")[:280], "by": r.get("byName")}
        return out
