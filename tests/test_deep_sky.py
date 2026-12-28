"""Deep-sky pipeline: synthetic end-to-end, tiling/cursor, adapters' parsing. No network."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("astropy")

from astropy.wcs import WCS  # noqa: E402

from pipeline.deep_sky import vetting as V  # noqa: E402
from pipeline.deep_sky.adapters.base import Exposure, ExposureMeta, group_visits, pick_spread  # noqa: E402
from pipeline.deep_sky.config import for_archive, load  # noqa: E402
from pipeline.deep_sky.store import candidate_id, merge_run, render_strip  # noqa: E402
from pipeline.deep_sky.tiles import LocalCursor, TileGrid  # noqa: E402

RA0, DEC0, PIX, N = 150.0, 2.0, 1.0, 241      # optical-like grid, 1"/px


def _wcs(rot_deg=0.0, dx=0.0, dy=0.0, n=N, pix=PIX):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = [(n + 1) / 2 + dx, (n + 1) / 2 + dy]
    s = pix / 3600
    c, si = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    w.wcs.cd = [[-s * c, s * si], [s * si, s * c]]
    return w


def _star(img, w, ra, dec, flux, fwhm):
    x, y = w.wcs_world2pix([ra], [dec], 0)
    s = fwhm / 2.3548
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    img += flux / (2 * math.pi * s * s) * np.exp(-((xx - x[0]) ** 2 + (yy - y[0]) ** 2) / (2 * s * s))


def make_scene(seed=1):
    rng = np.random.default_rng(seed)
    stars = [(RA0 + rng.uniform(-0.028, 0.028), DEC0 + rng.uniform(-0.028, 0.028), rng.uniform(2000, 20000))
             for _ in range(40)]
    # inter-visit mover: 2"/yr toward PA ~ 230 deg, starting near the centre
    pm = (-1.6, -1.2)                                       # arcsec/yr (mu_ra*, mu_dec)
    # intra-visit mover in visit 2: 40"/h eastward-ish
    fast = (30.0, 25.0)                                    # arcsec/h
    visits = [55200.0, 55930.0, 56660.0, 57390.0, 58120.0]  # 5 visits, 2 yr apart
    exps = []
    for vi, t0 in enumerate(visits):
        nf = 4 if vi == 2 else 3
        for f in range(nf):
            mjd = t0 + f * 0.02                            # ~29 min apart
            w = _wcs(rot_deg=rng.uniform(-3, 3), dx=rng.uniform(-4, 4), dy=rng.uniform(-4, 4))
            img = rng.normal(100.0, 5.0, (N, N)).astype(np.float64)
            for ra, dec, fl in stars:
                _star(img, w, ra, dec, fl, 2.0)
            dt_yr = (mjd - visits[0]) / 365.25
            ra_m = RA0 + 0.004 + pm[0] * dt_yr / 3600 / math.cos(math.radians(DEC0))
            dec_m = DEC0 - 0.003 + pm[1] * dt_yr / 3600
            _star(img, w, ra_m, dec_m, 3000, 2.0)
            if vi == 2:
                dt_h = (mjd - t0) * 24
                _star(img, w, RA0 - 0.012 + fast[0] * dt_h / 3600 / math.cos(math.radians(DEC0)),
                      DEC0 + 0.006 + fast[1] * dt_h / 3600, 4000, 2.0)
            if vi == 1 and f == 1:                         # cosmic ray: one sharp pixel
                img[60, 180] += 2500
            m = ExposureMeta("ZTF", "zr", mjd, f"synthetic://{vi}/{f}", "I41", zp=25.0)
            exps.append(Exposure(m, img.astype(np.float32), w, {"SYN": True}, zp=25.0, saturate=None,
                                 fwhm_arcsec=2.0, exptime=30.0))
    group_visits([e.meta for e in exps], gap_days=0.5)
    return exps, pm, fast


@pytest.fixture(scope="module")
def run_scene():
    exps, pm, fast = make_scene()
    cfg = for_archive(load(), "ZTF")
    grid = V.Grid(RA0, DEC0, PIX, N)
    frames, flog = V.build_frames(exps, grid, {}, cfg)
    res = V.analyze(frames, grid, {}, cfg)
    tile = {"id": "t150-test", "ra": RA0, "dec": DEC0, "size_deg": N / 3600, "size_arcmin": N / 60}
    cands = V.build_candidates(res, frames, grid, {}, cfg, None, V.JplBudget(0), tile)
    return exps, pm, fast, frames, res, cands, grid


def test_frames_aligned_and_normalised(run_scene):
    exps, _, _, frames, *_ = run_scene
    assert len(frames) == len(exps)
    for f in frames:
        assert np.isfinite(f.sigma) and f.sigma > 0
        assert abs(np.nanmedian(f.det)) < 0.5 * f.sigma          # background removed


def test_proper_motion_tracklet_recovered(run_scene):
    _, pm, _, _, _, cands, _ = run_scene
    inter = [c for c in cands if c["kind"] == "inter"]
    assert len(inter) == 1, [c["motion"] for c in inter]
    m = inter[0]["motion"]
    assert m["unit"] == "arcsec/yr"
    assert abs(m["mu_ra"] - pm[0]) < 0.3 and abs(m["mu_dec"] - pm[1]) < 0.3
    assert inter[0]["regime"] == "slow"
    assert len(inter[0]["epochs"]) >= 4


def test_fast_mover_recovered(run_scene):
    _, _, fast, _, _, cands, _ = run_scene
    intra = [c for c in cands if c["kind"] == "intra"]
    assert len(intra) == 1, [c["motion"] for c in intra]
    m = intra[0]["motion"]
    assert m["unit"] == "arcsec/h" and intra[0]["regime"] == "fast"
    assert abs(m["mu_ra"] - fast[0]) < 3 and abs(m["mu_dec"] - fast[1]) < 3


def test_no_static_or_cosmic_ray_candidates(run_scene):
    *_, cands, grid = run_scene
    ra_cr, dec_cr = grid.to_world(180, 60)
    for c in cands:
        e = c["epochs"][0]
        assert V.sep_arcsec(e["ra"], e["dec"], ra_cr[0], dec_cr[0]) > 5 or c["class"] == "ARTIFACT_SUSPECT"
    assert len([c for c in cands if c["class"] == "UNCATALOGED_CANDIDATE"]) <= 2


def test_strip_renders(run_scene):
    *_, frames, res, cands, grid = run_scene
    c = dict(cands[0])
    webp, meta = render_strip(c, res, frames, grid)
    assert webp[:4] == b"RIFF" and len(webp) < 200_000
    assert meta["n"] >= 3 and any(cell["det"] for cell in meta["cells"])


def test_strip_holds_the_whole_path_of_a_fast_mover(run_scene):
    """ds-ztf-654d025a3c moved ~230 px: its first dot fell outside a cut-out capped at 161 px."""
    *_, frames, res, cands, grid = run_scene
    c = dict(next(c for c in cands if c["kind"] == "intra"))
    dets = c["_render"]["dets"]
    n = grid.n
    far = [(dets[0][0], 0.06 * n, 0.2 * n), *dets[1:-1], (dets[-1][0], 0.94 * n, 0.8 * n)]
    c["_render"] = {**c["_render"], "dets": far}
    _, meta = render_strip(c, res, frames, grid)
    dots = [cell["det"] for cell in meta["cells"] if cell["det"]]
    assert len(dots) >= 2 and all(0 <= v <= meta["cell"] for d in dots for v in d)


def test_merge_run_and_registry(tmp_path, run_scene):
    *_, frames, res, cands, grid = run_scene
    run_dir, out = tmp_path / "run", tmp_path / "out"
    (run_dir / "strips").mkdir(parents=True)
    recs = []
    for c in cands:
        c = dict(c)
        c["id"] = candidate_id(c)
        webp, meta = render_strip(c, res, frames, grid)
        (run_dir / "strips" / f"{c['id']}.webp").write_bytes(webp)
        meta["file"] = f"strips/{c['id']}.webp"
        c.pop("_render")
        c.update(strip=meta, registered_at="2026-12-10T00:00:00Z", review={"status": "unreviewed"})
        recs.append(c)
    (run_dir / "run.json").write_text(json.dumps({"candidates": recs, "tiles": [{"id": "t", "archives": {"ZTF": {}}}],
                                                  "cursor": {"tiles_done": 1, "area_sq_deg": 0.02}}, default=float))
    st = merge_run(out, run_dir, load())
    reg = json.loads((out / "registry.json").read_text())
    # the star has proof of motion; the asteroid was only caught in three frames, so it is held back
    held = json.loads((out / "held.json").read_text())["held"]
    assert [c["kind"] for c in reg["candidates"]] == ["inter"] and st["registry"]["total"] == 1 and st["held"] == 1
    assert [(c["kind"], "3 detections" in c["held"]) for c in held] == [("intra", True)]
    assert (out / "strips" / f"{held[0]['id']}.webp").exists()          # the dashboard lists it, so its pictures stay
    assert all((out / c["strip"]["file"]).exists() for c in reg["candidates"])
    # a second merge keeps a human review
    reg["candidates"][0]["review"] = {"status": "followup"}
    (out / "registry.json").write_text(json.dumps(reg))
    merge_run(out, run_dir, load())
    reg2 = json.loads((out / "registry.json").read_text())
    assert {c["id"]: c["review"]["status"] for c in reg2["candidates"]}[reg["candidates"][0]["id"]] == "followup"


def test_same_night_track_made_of_fixed_stars_is_rejected(run_scene):
    """ds-ztf-654d025a3c, -b03f3dc458, -50ca4df2fd: leftovers of two fixed stars were linked as one mover."""
    _, _, _, frames, res, cands, grid = run_scene
    cfg = for_archive(load(), "ZTF")
    k = next(i for i, e in enumerate(res["epochs"]) if e["frames"] == 4)
    tpl = np.nanmedian(np.stack([e["img"] for j, e in enumerate(res["epochs_raw"]) if j != k]), axis=0)
    fwhm = res["fwhm_px"]
    _, sig = V.robust_stats(tpl)
    mover = next(t for kind, t in res["tracklets"] if kind == "intra")
    assert V.static_hits(mover.dets, tpl, sig, fwhm, grid, {}, cfg) <= 0.5 * len(mover.dets)
    # two bright pixels of the template = two fixed stars, each "seen" by a weak difference detection
    y1, x1 = np.unravel_index(np.nanargmax(np.where(np.isfinite(tpl), tpl, -np.inf)), tpl.shape)
    far = np.where(np.isfinite(tpl), tpl, -np.inf).copy()
    yy, xx = np.mgrid[0:grid.n, 0:grid.n]
    far[np.hypot(xx - x1, yy - y1) < 30] = -np.inf
    y2, x2 = np.unravel_index(np.argmax(far), far.shape)
    dets = [V.Det(f, 56660.0 + dt, float(x), float(y), 10.0, 300.0, fwhm, 1.0)
            for f, dt, x, y in ((0, 0.0, x1, y1), (1, 0.08, x2, y2), (2, 0.081, x2, y2))]
    assert V.static_hits(dets, tpl, sig, fwhm, grid, {}, cfg) == 3
    # brighter than the star underneath: not a leftover
    for d in dets:
        d.flux = 1e6
    assert V.static_hits(dets, tpl, sig, fwhm, grid, {}, cfg) == 0


def test_merge_withdraws_rejected_records_but_not_reviewed_ones(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    run.mkdir(), out.mkdir()
    rec = lambda i, st: {"id": i, "class": "KNOWN_VARIABLE", "score": 70, "review": {"status": st}}
    (out / "registry.json").write_text(json.dumps({"candidates": [
        rec("gone", "unreviewed"), rec("reviewed", "followup"), rec("other", "unreviewed")]}))
    (run / "run.json").write_text(json.dumps({"candidates": [], "tiles": [], "rejected_ids": ["gone", "reviewed"]}))
    merge_run(out, run, load())
    assert {c["id"] for c in json.loads((out / "registry.json").read_text())["candidates"]} == {"reviewed", "other"}


def test_withdrawn_list_removes_records_and_strips(tmp_path):
    from scripts.withdraw_deepsky import withdraw
    (tmp_path / "strips").mkdir()
    (tmp_path / "strips" / "a.webp").write_bytes(b"x")
    (tmp_path / "registry.json").write_text(json.dumps({"count": 2, "candidates": [
        {"id": "a", "class": "KNOWN_VARIABLE"}, {"id": "b", "class": "KNOWN_SOLAR_SYSTEM_BODY"}]}))
    (tmp_path / "status.json").write_text(json.dumps({"registry": {"total": 2}}))
    assert withdraw(tmp_path, {"a"}) == ["a"] and withdraw(tmp_path, {"a"}) == []
    assert json.loads((tmp_path / "registry.json").read_text())["count"] == 1
    assert json.loads((tmp_path / "status.json").read_text())["registry"] == {"total": 1, "by_class": {"KNOWN_SOLAR_SYSTEM_BODY": 1}}
    assert not (tmp_path / "strips" / "a.webp").exists()


def _gauss(n, x, y, fwhm, flux=1000.0):
    s = fwhm / 2.3548
    yy, xx = np.mgrid[0:n, 0:n]
    return flux / (2 * math.pi * s * s) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))


def test_sharp_fraction_tells_a_cosmic_ray_from_a_star():
    """ds-ztf-3a175e190d began on a cosmic ray that PSF matching had blurred into a star shape."""
    star = _gauss(41, 20.3, 19.8, 3.0)
    ray = np.zeros((41, 41))
    ray[20, 20], ray[20, 21] = 600.0, 400.0
    lim = V.sharp_limit(3.0)
    assert V.sharp_fraction(star, 20.3, 19.8, 3.0) < lim < V.sharp_fraction(ray, 20.5, 20.0, 3.0)
    assert math.isnan(V.sharp_limit(1.0))              # too few pixels per star to tell


def test_streak_ratio_flags_a_knot_on_a_trail_but_not_stars():
    """ds-ztf-67b180e99c, -e3eca9c82f, -30323f8945: knots on glare streaks through bright stars."""
    rng = np.random.default_rng(3)
    img = rng.normal(0, 1, (120, 120)) + _gauss(120, 60, 60, 4.0, 3000)
    img += _gauss(120, 74, 62, 4.0, 3000)               # a neighbouring star 3.5 FWHM away
    cfg = load()
    assert V.streak_ratio(img, 60, 60, 4.0) < cfg["streak_max_ratio"]
    trail = img.copy()
    trail[58:63, 10:61] += 120.0                        # a streak about as bright as the knot, ending at it
    assert V.streak_ratio(trail, 60, 60, 4.0) > cfg["streak_max_ratio"]


def test_point_there_all_night_is_fixed_but_a_mover_is_not():
    cfg = load()
    n, fw = 80, 3.0
    times = [56660.0 + k * 0.02 for k in range(5)]
    frames = [V.Frame(t, 1, {}, np.zeros((n, n)), 1.0, np.zeros((n, n), bool), fw, {}, {}, "I41", "ZTF") for t in times]
    mover = V.Tracklet([], 10.0, 0.0, 20.0, 40.0, times[0], 0.2, "h")   # 10 px/h east
    fixed = {i: _gauss(n, 50, 40, fw, 500) + np.random.default_rng(i).normal(0, 1, (n, n)) for i in range(5)}
    empty = {i: np.random.default_rng(i).normal(0, 1, (n, n)) for i in range(5)}
    sig = {i: 1.0 for i in range(5)}
    d = V.Det(2, times[2], 50.0, 40.0, 20.0, 500.0, fw, 1.0)
    assert V.same_night_fixed(mover, d, frames, list(range(5)), fixed, sig, fw, cfg)
    assert not V.same_night_fixed(mover, d, frames, list(range(5)), empty, sig, fw, cfg)


def test_lone_spot_on_a_pan_starrs_source():
    class Http:
        def json(self, url, **kw):
            assert "nDetections.gte=10" in url
            return {"data": [["PSO J193.6656-04.3298", 193.66556, -4.32981, 61, 18.84]]}
    hit = V.ps1_source(Http(), 193.6650329, -4.3299103, 3.0, 10)
    assert hit and hit["n_detections"] == 61 and 1.5 < hit["sep_arcsec"] < 2.5 and hit["catalog"] == "Pan-STARRS1 DR2"
    assert V.ps1_source(Http(), 193.70, -4.33, 3.0, 10) is None


def test_scan_job_restores_the_cache_the_publish_job_saves():
    """GitHub matches a cache by its exact path list; a mismatch froze the scan on its first 4 tiles."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / ".github"

    def paths(f, step):
        lines = f.read_text().splitlines()
        i = next(k for k, l in enumerate(lines) if step in l)
        i = next(k for k in range(i, len(lines)) if lines[k].strip() == "path: |") + 1
        out = []
        while not lines[i].strip().startswith("key:"):
            out.append(lines[i].strip())
            i += 1
        return out

    saved = paths(root / "actions/publish/action.yml", "actions/cache/save")
    assert saved == paths(root / "workflows/deep_sky_tile_scan.yml", "actions/cache/restore")
    assert saved == paths(root / "actions/setup/action.yml", "actions/cache/restore")


# ------------------------------------------------------------------ tiling & cursor
def test_tiling_is_deterministic_and_covers_sky():
    tg = TileGrid(0.15)
    assert 1_700_000 < tg.total < 1_900_000
    t = tg.tile_at(133.79, -7.245)
    assert tg.tile(t["flat"])["id"] == t["id"]
    assert abs(t["ra"] - 133.79) < 0.15 and abs(t["dec"] + 7.245) < 0.15
    o1, o2 = tg.order(), TileGrid(0.15).order()
    assert (o1[:1000] == o2[:1000]).all() and len(np.unique(o1)) == tg.total
    first = tg.tile(int(o1[0]))
    assert tg.tier(first["flat"]) == 0
    area = sum(tg.tile(int(i))["area_sq_deg"] for i in range(0, tg.total, 997)) * 997
    assert abs(area - 41253) / 41253 < 0.02


def test_cursor_claims_are_disjoint_and_retry(tmp_path):
    c = LocalCursor(tmp_path / "cursor.json", 0.15)
    a = c.claim(3, "w1")
    assert a == [0, 1, 2]
    assert c.claim(2, "w2") == []                          # leased by w1
    tg = TileGrid(0.15)
    done = [tg.tile(int(tg.order()[p])) for p in a[:2]]
    st = c.finish(done, [a[2]], "w1", epochs_checked=7)
    assert st["tiles_done"] == 2 and st["retry"] == [2] and st["epoch_windows_checked"] == 7
    b = c.claim(3, "w2")
    assert b[0] == 2 and b[1:] == [3, 4]


def test_pick_spread_keeps_baseline():
    assert pick_spread(list(range(10)), 3) == [0, 4, 9] or pick_spread(list(range(10)), 3) == [0, 5, 9]
    assert pick_spread([1, 2], 5) == [1, 2]


def test_ecliptic_helpers():
    assert abs(V.ecliptic_latitude(90, 23.4393)) < 0.01
    assert V.pa_diff(V.ecliptic_pa(0, 0), 66.56) < 0.5     # ecliptic heads NE at the equinox


# ------------------------------------------------------------------ adapters (parsing only)
class FakeHttp:
    def __init__(self, text):
        self._t = text

    def text(self, url, **kw):
        return self._t


def test_neowise_plan_pairs_bands_and_spreads_visits():
    from pipeline.deep_sky.adapters.irsa_neowise import NeowiseAdapter
    hdr = "band,magzp,scan_id,scangrp,frame_num,mjd_obs,qual_frame,moon_sep,saa_sep"
    rows = []
    for v in range(10):
        for f in range(12):
            for b in (1, 2):
                rows.append(f"{b},20.5,{v:05d}a,{v % 10}a,{f},{56700 + v * 180 + f * 0.066:.5f},10,90,90")
    ad = NeowiseAdapter(FakeHttp("\n".join([hdr] + rows)), max_visits=4, per_visit=5, include_2010=False)
    metas = ad.plan(150, 2, 600)
    visits = {m.visit for m in metas}
    assert len(visits) == 4 and len(metas) == 4 * 5 * 2
    assert {m.band for m in metas} == {"W1", "W2"}
    assert "-w1-int-1b.fits?center=150.000000,2.000000&size=600arcsec" in metas[0].url


def test_ps1_plan_prefers_quad_night():
    from pipeline.deep_sky.adapters.mast_panstarrs import PanstarrsAdapter
    lines = ["projcell subcell ra dec filter mjd type filename shortname badflag"]
    for k, mjd in enumerate([55191.53, 55191.54, 55191.55, 55191.56, 55500.4, 55900.3, 56300.2]):
        lines.append(f"1360 59 150.0 2.0 r {mjd} warp /x/f{k}.fits f{k}.fits 0")
    ad = PanstarrsAdapter(FakeHttp("\n".join(lines)), max_nights=3, per_night=1, quad_night=4)
    metas = ad.plan(150, 2, 600)
    assert sum(1 for m in metas if 55191 < m.mjd < 55192) == 4
    assert "output_size=600" in metas[0].url and "size=2400" in metas[0].url


def test_image_seams_and_detector_columns_are_not_sources():
    """2026-12-22: 76 false "movers" from three tiles sat on a bad column or on the edge of an old exposure."""
    depth = np.full((120, 120), 6, np.int16)
    depth[:, 60:] = 3
    seam = V.seam_mask(depth, 4)
    assert seam[:, 57:64].all() and not seam[:, :50].any() and not seam[:, 72:].any()

    def det(x, y, frame=0):
        return V.Det(frame, 58000.0 + frame * 0.02, float(x), float(y), 12.0, 500.0, 3.0, 1.1, {})

    column = [det(44 + 0.3 * (i % 2), 20 + 25 * i, i % 4) for i in range(8)]
    star = [det(90, 40, f) for f in range(6)]                       # one place, seen in every frame
    mover = [det(100 + 6 * f, 60 + 5 * f, f) for f in range(4)]
    kept, n = V.drop_lines(column + star + mover, 3.0, 5)
    assert n == len(column) and {id(d) for d in kept} == {id(d) for d in star + mover}


def test_noise_is_judged_per_template_depth():
    """A shallow part of the template is noisier; it must not flood the detection list."""
    rng = np.random.default_rng(3)
    img = rng.normal(0, 1.0, (300, 300)).astype(np.float32)
    depth = np.full(img.shape, 8, np.int16)
    img[:, 220:] *= 4
    depth[:, 220:] = 1
    none = np.zeros(img.shape, bool)
    assert len(V.detect(img, none, 3.0, 5.0, 0, 58000.0)) > 5
    seam = V.seam_mask(depth, 4)                                    # the pipeline masks the step itself
    assert len(V.detect(img, seam, 3.0, 5.0, 0, 58000.0)) > 5
    assert len(V.detect(img, seam, 3.0, 5.0, 0, 58000.0, depth=depth)) == 0


def test_glow_is_not_a_point_source():
    yy, xx = np.mgrid[0:121, 0:121]
    r2 = (xx - 60) ** 2 + (yy - 60) ** 2
    rng = np.random.default_rng(7)
    fwhm = 4.0
    star = 100 * np.exp(-r2 / (2 * (fwhm / 2.3548) ** 2)) + rng.normal(0, 3, r2.shape)
    glow = 100 * np.exp(-r2 / (2 * (4 * fwhm / 2.3548) ** 2)) + rng.normal(0, 3, r2.shape)
    assert V.glow_ratio(star, 60, 60, fwhm) < 0.15
    assert V.glow_ratio(glow, 60, 60, fwhm) > 0.4
    assert np.isnan(V.glow_ratio(np.full((20, 20), np.nan), 10, 10, fwhm))


def _exposure(img, mjd=60753.3, band="zr", visit=0, sat=None):
    m = ExposureMeta("ZTF", band, mjd, f"synthetic://{band}/{mjd}", "I41", visit=visit, zp=25.0)
    return Exposure(m, img.astype(np.float32), _wcs(), {}, zp=25.0, saturate=sat, fwhm_arcsec=2.0, exptime=30.0)


def test_red_galaxies_do_not_become_movers_when_nights_mix_filters():
    """ds-ztf-3a175e190d, -c4df08ff0e, -6c9e02793f: the reference was the fainter of a g and an r frame."""
    rng = np.random.default_rng(11)
    red = [(RA0 + dx / 3600, DEC0 + dy / 3600) for dx, dy in
           ((-60, -60), (0, 0), (60, 60), (-50, 40), (45, -30), (10, 70), (-80, 10), (70, 5))]
    exps = []
    for v, (t0, bands) in enumerate(((59392.0, "gr"), (60000.0, "gr"), (60753.0, "rrrr"), (61200.0, "gr"))):
        for f, b in enumerate(bands):
            img = rng.normal(100.0, 5.0, (N, N))
            for ra, dec in red:
                _star(img, _wcs(), ra, dec, 1500 if b == "r" else 300, 2.0)
            exps.append(_exposure(img, t0 + 0.03 * f, "z" + b, v, sat=50000.0))
    grid, cfg = V.Grid(RA0, DEC0, PIX, N), for_archive(load(), "ZTF")
    frames, _ = V.build_frames(exps, grid, {}, cfg)
    res = V.analyze(frames, grid, {}, cfg)
    assert not [t for kind, t in res["tracklets"] if kind == "intra"] and not res["transients"], res["log"]
    # not only no track: the red sources must not be detected as new light in the first place
    night = next(l for l in res["log"] if l.startswith("intra-visit 2 "))
    assert " 0 detections" in night, night


def test_cosmic_ray_is_told_from_a_star_on_the_untouched_exposure():
    rng, w, cfg = np.random.default_rng(5), _wcs(), load()
    img = rng.normal(100.0, 5.0, (N, N))
    grid = V.Grid(RA0, DEC0, PIX, N)
    for k, v in enumerate((79, 129, 143, 97, 60)):                    # thin diagonal hit
        img[60 + k, 60 + k // 2] += 2 * v
    _star(img, w, *(float(v[0]) for v in w.wcs_pix2world([150], [150], 0)), 700, 2.0)
    for q in (-1.2, -0.6, 0.0, 0.6, 1.2):                             # a fast mover, trailed by 2.4"
        _star(img, w, *(float(v[0]) for v in w.wcs_pix2world([60 + q], [170], 0)), 200, 2.0)
    fr = V.Frame(60753.3, 0, {"zr": img}, img, 1.0, np.zeros(img.shape, bool), 3.0, {}, {}, "I41", "ZTF",
                 exposures=[_exposure(img)])
    assert V.too_sharp(fr, grid, 61, 62, cfg)
    assert not V.too_sharp(fr, grid, 150, 150, cfg) and not V.too_sharp(fr, grid, 60, 170, cfg)
