"""Pictures for Greg's own Sungrazer reports: python scripts/report_media.py [report_gh_... ...]   (no id = every report that has none yet)

Reads the filed positions from the official report, fetches the original SOHO C2 frames and writes to web/submitted/:
  gh-<id>-stack.webp, -track.webp   only if missing (the card and the marked path)
  gh-<id>-wide.webp                 every frame, whole view            } sprite sheets for the time-lapse
  gh-<id>-raw.webp                  the same frames, close up, as sent } on the live stream (scene `lapse`,
  gh-<id>-clean.webp                the Sun's steady glow removed      } branch live-stream of OurNightSky_IMAGES)
  gh-<id>-add.webp                  following the dot, 1, 2, 3 ... n frames added
and the `lapse` block of web/submitted/reports.json: frame times, path, crop box, signal in each frame and after k frames, and the
positions as filed. The report page (web/report.html) and the live stream both read it.
Needs a network connection. Nothing is drawn into the frames and nothing is invented: brightness is only stretched."""
from __future__ import annotations

import io, json, math, os, re, sys, tempfile, urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hunter import geometry as G                                                    # noqa: E402
from hunter.config import INSTRUMENTS, HunterConfig                                 # noqa: E402
from hunter.followup import path_at                                                 # noqa: E402
from hunter.http import HttpClient                                                  # noqa: E402
from hunter.preprocess import build_stack                                           # noqa: E402
from hunter.sources.lasco_nascom import LascoNascom                                 # noqa: E402
from hunter.stacksearch import _clean_cube                                          # noqa: E402

OUT = ROOT / "web/submitted"
LIST = OUT / "reports.json"
LIMIT = 380_000                          # CI refuses files over 400 KB
WIDE, CW, CH, HALF, ADD = 440, 528, 297, 20, 164
Z = "%Y-%m-%dT%H:%M:%SZ"


def filed_positions(rep: dict) -> list[dict]:
    with urllib.request.urlopen(rep["url"], timeout=60) as r:
        text = re.sub(r"<[^>]+>", "\n", r.read().decode("utf-8", "replace"))
    t = datetime.fromisoformat(rep["first"].replace("Z", "+00:00"))
    day, out = t.replace(hour=0, minute=0, second=0), []
    for hhmm, x, y in re.findall(r"^\s*(\d{4}) (\d{1,4}) (\d{1,4})\s*$", text, re.M):
        at = day + timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[2:]))
        if out and at < out[-1][0]:
            day += timedelta(days=1); at += timedelta(days=1)
        out.append((at, int(x), int(y)))
    if len(out) != rep["frames"] or out[0][0] != t:
        raise SystemExit(f"{rep['id']}: the official report has {len(out)} positions from {out[0][0] if out else '-'}, reports.json says {rep['frames']} from {t}")
    return [{"t": a.strftime(Z), "x": x, "y": y} for a, x, y in out]


def save(img: Image.Image, path: Path, quality: int = 80) -> None:
    while True:
        b = io.BytesIO(); img.save(b, "WEBP", quality=quality, method=6)
        if b.tell() > LIMIT and quality <= 28:
            raise SystemExit(f"{path.name}: {b.tell() // 1024} KB at quality {quality}; CI allows 400 KB")
        if b.tell() <= LIMIT:
            path.write_bytes(b.getvalue()); print(f"  {path.name} {img.size} q{quality} {b.tell() // 1024} KB"); return
        quality -= 6


def sheet(tiles: list[Image.Image], cols: int) -> Image.Image:
    w, h = tiles[0].size
    im = Image.new(tiles[0].mode, (w * cols, h * math.ceil(len(tiles) / cols)))
    for i, t in enumerate(tiles):
        im.paste(t, (i % cols * w, i // cols * h))
    return im


def flatten(st, k) -> tuple[np.ndarray, np.ndarray]:
    """One frame minus the usual look of each place, minus slow brightness changes and the column stripes SOHO's compression leaves."""
    ok = (st.fov & ~st.missing[k]).astype(float)
    d = np.where(ok > 0, st.data[k] - st.median, 0.0)
    d = np.where(ok > 0, d - gaussian_filter(d, 6) / np.maximum(gaussian_filter(ok, 6), 0.05), 0.0)
    d = np.clip(d, -25, 25)
    d -= uniform_filter1d(np.clip(d, -4, 4), 41, axis=0) / np.maximum(uniform_filter1d(ok, 41, axis=0), 0.1)
    return np.where(ok > 0, d, 0.0), ok


def crop_box(x, y, n=1024) -> tuple[int, int, int, int]:
    """A 16:9 window (native pixels) around the whole path."""
    w = max(420.0, float(np.ptp(x)) + 130, (float(np.ptp(y)) + 90) * CW / CH)
    w = min(w, n); h = w * CH / CW
    x0 = min(max((x.min() + x.max()) / 2 - w / 2, 0), n - w); y0 = min(max((y.min() + y.max()) / 2 - h / 2, 0), n - h)
    return round(x0), round(y0), round(w), round(h)


def make(rep: dict, src: LascoNascom, frames_dir: Path) -> dict:
    key = rep["id"].removeprefix("report_gh_")
    pos = filed_positions(rep)
    a, b = (datetime.fromisoformat(pos[i]["t"].replace("Z", "+00:00")) for i in (0, -1))
    cfg = HunterConfig()
    refs = src.list_frames("C2", a - timedelta(hours=3), b + timedelta(hours=3))
    paths = [src.fetch(r, frames_dir) for r in refs]
    st = build_stack(paths, [r.time for r in refs], INSTRUMENTS["C2"], G.sun_state_meeus(a).rsun_arcsec, cfg.detect)
    ks = [k for k, t in enumerate(st.times) if a - timedelta(minutes=1) <= t <= b + timedelta(minutes=1)]
    x, y = path_at(pos, [st.times[k] for k in ks])
    x0, y0, w, h = crop_box(x, y)

    rgb = [Image.open(paths[k]).convert("RGB") for k in ks]
    save(sheet([i.resize((WIDE, WIDE), Image.LANCZOS) for i in rgb], 5), OUT / f"gh-{key}-wide.webp")
    save(sheet([i.crop((x0, y0, x0 + w, y0 + h)).resize((CW, CH), Image.LANCZOS) for i in rgb], 3), OUT / f"gh-{key}-raw.webp")

    # each frame minus the usual look of that place (median of about 6 hours more), slow brightness changes taken out
    clean = [flatten(st, k) for k in ks]
    tiles = []
    for d, ok in clean:
        c = gaussian_filter(d, 0.85); near = np.minimum(np.abs(c), 3 * np.median(np.abs(c[ok > 0])))
        c /= np.sqrt(gaussian_filter(near ** 2, 15) / np.maximum(gaussian_filter(ok, 15), 0.05)) + 1e-3      # the same graininess everywhere
        c = np.where(ok > 0, c, -1)[y0:y0 + h, x0:x0 + w]
        tiles.append(Image.fromarray(np.uint8(np.clip((c - 0.4) / 5.5, 0, 1) * 255)).resize((CW, CH), Image.BICUBIC))
    save(sheet(tiles, 3), OUT / f"gh-{key}-clean.webp", 70)

    # follow the dot: 1, 2, ... n frames averaged, all on one brightness scale, so what fades is noise
    g = np.arange(-HALF, HALF + 1); gx, gy = np.meshgrid(g, g)
    acc = np.zeros(gx.shape); wt = np.zeros(gx.shape); means = []
    for (d, ok), xx, yy in zip(clean, x, y):
        v = map_coordinates(ok, [gy + yy, gx + xx], order=0, cval=0)
        acc += map_coordinates(d, [gy + yy, gx + xx], order=1, cval=0) * v; wt += v
        means.append(gaussian_filter(acc / np.maximum(wt, 1), 0.8))
    top = means[-1][HALF - 2:HALF + 3, HALF - 2:HALF + 3].max()
    save(sheet([Image.fromarray(np.uint8(np.clip(m / top, 0, 1) * 255)).resize((ADD, ADD), Image.BICUBIC) for m in means], 6), OUT / f"gh-{key}-add.webp")

    cap = cfg.stacked.clip                                       # the search counts no single frame for more than this, so one bright speck cannot make a comet
    cube, wts = _clean_cube(st, None, None, replace(cfg.stacked, clip=99.0))
    best = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            xi, yi = np.rint(x + dx).astype(int), np.rint(y + dy).astype(int)
            v = np.array([float(cube[k, j, i]) if 0 <= i < 1024 and 0 <= j < 1024 and wts[k, j, i] > 0 else np.nan for k, i, j in zip(ks, xi, yi)])
            if np.nansum(np.minimum(v, cap)) > np.nansum(np.minimum(best, cap)): best = v
    n = np.cumsum(np.isfinite(best))
    sig = np.nancumsum(np.clip(best, -cap, cap)) / np.sqrt(np.maximum(n, 1))
    rad = [math.dist((i, j), st.sun_center) / st.rsun_px for i, j in zip(x, y)]
    still(rep, key, rgb[len(rgb) // 2], pos, means[-1])
    print(f"{rep['id']}: {len(ks)} frames, signal {sig[-1]:.1f}")
    return {"v": 1, "t": [st.times[k].strftime(Z) for k in ks], "x": [round(float(i), 1) for i in x], "y": [round(float(j), 1) for j in y],
            "box": [x0, y0, w, h], "sun": [round(float(c), 1) for c in st.sun_center], "rsun": round(float(st.rsun_px), 1), "near": round(min(rad), 1),
            "signal": [round(float(s), 1) for s in sig], "cap": cap, "each": [None if np.isnan(v) else round(float(v), 1) for v in best],
            "filed": [[p["t"], p["x"], p["y"]] for p in pos], "base": f"submitted/gh-{key}"}


def still(rep, key, frame, pos, mean) -> None:
    """The card picture and the marked path, for a new report."""
    if not (OUT / f"gh-{key}-stack.webp").exists():
        lo = np.median(mean); sd = 1.4826 * np.median(np.abs(mean - lo)); hi = max(mean[HALF - 2:HALF + 3, HALF - 2:HALF + 3].max(), lo + 4 * sd)
        save(Image.fromarray(np.uint8(np.clip((mean - lo) / (hi - lo), 0, 1) * 255)).resize((340, 340), Image.BICUBIC), OUT / f"gh-{key}-stack.webp", 85)
    if not (OUT / f"gh-{key}-track.webp").exists():
        big = frame.resize((2048, 2048), Image.LANCZOS); d = ImageDraw.Draw(big); col = (150, 170, 190); P = [(p["x"] * 2, p["y"] * 2) for p in pos]
        d.line(P, fill=col, width=3)
        for q in P:
            d.ellipse([q[0] - 8, q[1] - 8, q[0] + 8, q[1] + 8], outline=col, width=2)
        f = ImageFont.load_default(30)
        for i in (0, -1):
            s = pos[i]["t"][11:16] + " UT"; tw = d.textlength(s, font=f); right = P[i][0] < 1100
            d.text((P[i][0] + 28 if right else P[i][0] - 28 - tw, max(4, min(P[i][1] - 17, 2010))), s, font=f, fill=col)
        save(big.resize((1024, 1024), Image.LANCZOS), OUT / f"gh-{key}-track.webp", 82)
    rep.setdefault("image", f"submitted/gh-{key}-stack.webp"); rep.setdefault("track", f"submitted/gh-{key}-track.webp")


def _one(rep: dict, tmp: str) -> dict:
    work = Path(os.environ.get("REPORT_MEDIA_CACHE") or tmp) / rep["id"]
    rep["lapse"] = make(rep, LascoNascom(HttpClient(cache_dir=work / "http")), work / "frames")
    return rep


def main(ids: list[str]) -> None:
    doc = json.loads(LIST.read_text())
    todo = [r for r in doc["reports"] if (r["id"] in ids if ids else "lapse" not in r) and r["camera"].endswith("C2")]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(min(4, max(1, len(todo)))) as pool:
        for r, done in zip(todo, pool.map(_one, todo, [tmp] * len(todo))):
            r.update(done)
    text = json.dumps(doc, indent=1, ensure_ascii=False)
    text = re.sub(r"\[\s+((?:[-\d.,\s]|null|\"\d{4}-[-\d:TZ]+\")+?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)       # number lists on one line
    LIST.write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
