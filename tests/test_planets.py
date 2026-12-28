"""Planet Hunter: made-up stars with known answers, no network."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.planets import catalogs, run, search, tess, vet

STAR = {"tic": 1, "ra": 100.0, "dec": 20.0, "tmag": 10.0, "teff": 5700.0, "logg": 4.44, "rad": 1.0, "crowd": 1.0}


def light(period=3.3, depth=0.0006, dur_h=2.8, second=0.0, odd=0.0, spots=0.0, shift=0.0, vshape=False, seed=1, noise=6e-4, sector=10, t_off=0.0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 26.5, 2 / 1440) + 1000 + t_off
    t = t[(t - t[0] < 12.6) | (t - t[0] > 13.7)]
    f = 1 + rng.normal(0, noise, len(t)) + spots * np.sin(2 * np.pi * t / period) + 0.002 * np.sin(2 * np.pi * t / 9.1)
    dip = np.zeros(len(t))
    if depth:
        t0, d = 1001.1 + t_off, dur_h / 24
        ph = search.phase(t, period, t0)
        n = np.round((t - t0) / period)
        shape = np.clip((d / 2 - np.abs(ph)) / (d / 2 if vshape else 0.12 * d), 0, 1)
        dip = depth * shape * (1 + odd * (n % 2))
        dip += second * np.clip((d / 2 - np.abs(search.phase(t, period, t0 + period / 2))) / (0.12 * d), 0, 1)
    c = lambda: rng.normal(0, 0.002, len(t))
    return {"t": t, "f": f - dip, "sap": f - dip, "x": c() + shift * dip, "y": c(), "star": dict(STAR), "sector": sector, "camccd": "1-1", "dumps": np.array([1004.2, 1008.9])}


def test_finds_and_passes_a_planet():
    lc = light()
    tb, fb = search.rebin(lc["t"], search.flatten(lc["t"], lc["f"]))
    hit = search.search(tb, fb)
    assert hit["period"] == pytest.approx(3.3, rel=0.003) and hit["sde"] > vet.MIN_SDE
    v = vet.vet(lc, hit)
    assert not [k for k, c in v["checks"].items() if not c[0]], v["checks"]
    assert v["depth"] == pytest.approx(0.0006, rel=0.12) and v["rp"] == pytest.approx(2.67, rel=0.1)


@pytest.mark.parametrize("kw, check", [
    (dict(depth=0.02, second=0.006), "no_second"), (dict(depth=0.01, odd=0.6), "odd_even"), (dict(depth=0.09), "size"),
    (dict(depth=0.003, shift=25.0), "on_star"), (dict(depth=0.03, vshape=True), "shape"), (dict(depth=0.001, spots=0.01), "calm")])
def test_impostors_fail_the_right_check(kw, check):
    lc = light(**kw)
    v = vet.vet(lc, {"period": 3.3, "t0": 1001.1, "dur": 2.8 / 24, "sde": 20})
    assert not v["checks"][check][0], v["checks"]


def test_noise_gives_nothing():
    for seed in range(6):
        lc = light(depth=0, seed=seed)
        hit = search.search(*search.rebin(lc["t"], search.flatten(lc["t"], lc["f"])))
        if hit and hit["sde"] >= vet.MIN_SDE:
            assert not vet.vet(lc, hit)["checks"].get("strong", [False])[0]


def sig():
    return {"period": 3.3, "t0": 1001.1, "dur_h": 2.8, "depth": 6e-4, "snr": 20.0, "checks": {"strong": [True, ""]}}


def test_second_month_confirms_or_refutes():
    yes = vet.repeat_in(light(seed=5, sector=40, t_off=823.4), sig())
    no = vet.repeat_in(light(depth=0, seed=6, sector=41, t_off=900.0), sig())
    assert yes["ok"] and not (no and no["ok"])


def test_judge():
    K = catalogs.Known([{"kind": "planet", "name": "X b", "tic": 7, "period": 6.6, "ra": 100.0, "dec": 20.0, "rade": 2.0},
                        {"kind": "eb", "name": "EB", "tic": 9, "period": 3.301, "ra": 200.0, "dec": 0.03, "rade": None}])
    ok = {"tested": [{"ok": True}], "ok": 1, "missed": 0, "errors": 0}
    far = STAR | {"ra": 50.0}
    assert run.judge(STAR | {"tic": 7}, sig(), K, [], ok)[0] == "planet"            # twice the period still matches
    assert run.judge(far, sig(), K, [], ok)[0] == "lead"
    assert run.judge(STAR | {"ra": 200.0, "dec": 0.0}, sig(), K, [], ok)[0] == "spill"
    assert run.judge(far, sig(), K, [{"tic": 3}], ok)[0] == "impostor"
    for months in (None, {"tested": [], "ok": 0, "missed": 0, "errors": 0}, {"tested": [], "ok": 0, "missed": 0, "errors": 2}):
        assert run.judge(far, sig(), K, [], months)[0] == "held"
    assert run.judge(far, sig(), K, [], ok | {"ok": 0})[0] == "impostor"
    assert run.judge(far, sig(), catalogs.Known(K.rows, ["TOI: down"]), [], ok)[0] == "held"     # never a lead on half a catalogue


def test_merge_counts_once_and_hides_lead_stars(tmp_path):
    def it(i, cls, tic, match=None):
        return {"id": i, "class": cls, "why": "w", "match": match, "sector": 5, "star": STAR | {"tic": tic}, "period": 3.3, "t0": 1.0, "dur_h": 2.0, "depth_ppm": 900, "snr": 20.0,
                "rp": 3.0, "dips": 6, "checks": {"strong": [True, ""]}, "months": {"ok": 2, "months": 2, "tested": []}, "found": "2026-12-28T04:30:00Z", "checked": "2026-12-28T04:30:00Z",
                "curves": {"fold": [[0, -900]], "points": [], "month": [[0, 0]], "mids": [1.0]}}
    r = {"id": "1", "at": "2026-12-28T04:30:00Z", "sector": 5, "index": 0, "next": 100, "sector_stars": 100, "sectors": 9, "fixed": False, "stars": 100, "unreadable": 0, "rechecked": [], "signals": [],
         "known_errors": [], "items": [it("ph-1", "lead", 987654), it("ph-2", "planet", 5, {"kind": "planet", "name": "X b", "rade": 3.1})]}
    (tmp_path / "run").mkdir()
    (tmp_path / "run/run.json").write_text(json.dumps(r))
    a = SimpleNamespace(data=str(tmp_path / "d"), run_dir=str(tmp_path / "run"), public=str(tmp_path / "pub.json"))
    run.merge(a)
    run.merge(a)
    st = json.loads((tmp_path / "d/status.json").read_text())
    assert st["totals"]["stars"] == 100 and st["totals"]["lead"] == 1 and list(st["days"]) == ["2026-12-27"]       # Greg's day, not UTC
    assert json.loads((tmp_path / "d/cursor.json").read_text())["done"] == [5]
    pub = (tmp_path / "pub.json").read_text()
    assert "987654" not in pub and "ph-1" not in pub and "X b" in pub


def test_file_names():
    n = "tess2026277215959-s0109-0000000000595279-0311-s_lc.fits"
    assert tess.tic_of(n) == 595279 and tess.url_of(n).endswith("s0109/0000/0000/0059/5279/" + n)


def test_one_bad_file_never_stops_a_scan(monkeypatch):
    import http.client

    def cut(*a, **k):
        raise http.client.IncompleteRead(b"x", 9)
    monkeypatch.setattr("hunter.http.HttpClient.get", cut)
    r = run.look("tess2026277215959-s0109-0000000000595279-0311-s_lc.fits")
    assert r["signals"] == [] and "IncompleteRead" in r["error"]
