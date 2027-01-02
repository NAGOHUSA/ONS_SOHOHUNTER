"""Planet Hunter: made-up stars with known answers, no network."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.planets import catalogs, locate, run, search, tess, vet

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


def test_rough_community_entries_still_count_as_listed():
    """TIC 178215685, 2026-12-28: called new, but published in 2025 with a period 0.7% off."""
    row = lambda p, kind="community": catalogs.Known([{"kind": kind, "name": "CTOI-1.01", "tic": 1, "period": p, "ra": 1.0, "dec": 1.0, "rade": None}])
    assert row(0.618).match(1, 0.62257) and row(None).match(1, 0.62257) and row(0.0).match(1, 3.0)
    assert not row(0.7).match(1, 0.62257) and not row(0.618, "planet").match(1, 0.62257) and not row(None).match(2, 0.6)


def test_far_too_deep_is_never_held():
    K, star = catalogs.Known([]), STAR | {"rad": None}
    def cls(depth, **more):
        return run.judge(star, sig() | {"depth": depth, "rp": None, "checks": {"size": [False, "The star's size is not known"], **more}}, K, [], None)
    assert cls(1.33)[0] == cls(0.86)[0] == "double" and "another star" in cls(1.33)[1] and "86%" in cls(0.86)[1]
    assert cls(0.17)[0] == cls(0.035)[0] == "held"           # a giant planet of a very small star can hide this much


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
    feed = json.loads(pub)
    assert feed["leads"] == [] and feed["totals"]["lead"] == 1
    assert "2026-12-28T04:30:00Z" not in json.dumps(feed["leads"])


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


def test_second_dip_hidden_in_one_month_shows_in_five():
    """TIC 98802123, 2026-12-28: a pair of stars passed as the first lead, because no single month showed its shallow dip clearly."""
    kw = dict(depth=0.0022, dur_h=2.0, noise=0.0032)
    months = lambda second: [vet.second_dips(light(second=second, seed=20 + k, t_off=0.0, **kw), 3.3, 1001.1, 2 / 24) for k in range(5)]
    d, z, x = vet.hidden_second(months(0.0008), 2 / 24, 3.3)
    assert z > 3.8 and x == pytest.approx(0.5, abs=0.02) and d == pytest.approx(0.0008, rel=0.35)
    assert vet.hidden_second(months(0.0), 2 / 24, 3.3)[1] < 3.8
    far, K = STAR | {"ra": 50.0}, catalogs.Known([])
    good = {"tested": [{"ok": True}], "ok": 1, "missed": 0, "errors": 0}
    assert run.judge(far, sig(), K, [], good | {"second": [800, 5.0, 0.5]})[0] == "double"
    assert run.judge(far, sig(), K, [], good | {"against": [("on_star", 40)]})[0] == "impostor"
    assert run.judge(far | {"crowd": 0.1}, sig(), K, [], good)[0] == "held"


def test_withdrawn_lead_leaves_the_counts(tmp_path):
    old = {"id": "ph-1", "class": "lead", "found": "2026-12-28T03:54:38Z", "match": None, "checks": {}, "snr": 9, "star": STAR}
    d = tmp_path / "d"
    run.dump(d / "registry.json", {"items": [old]})
    run.dump(d / "status.json", {"runs": [], "days": {"2026-12-27": run.blank_day() | {"lead": 1}}, "totals": run.blank_day() | {"lead": 1}, "since": old["found"], "impostors": {}})
    r = {"id": "2", "at": "2026-12-28T04:30:00Z", "sector": 5, "index": 0, "next": 1, "sector_stars": 9, "sectors": 9, "fixed": False, "stars": 1, "signals": [], "known_errors": [], "items": [],
         "rechecked": [old | {"class": "double", "why": "two stars"}]}
    run.dump(tmp_path / "run/run.json", r)
    run.merge(SimpleNamespace(data=str(d), run_dir=str(tmp_path / "run"), public=str(tmp_path / "p.json")))
    st = json.loads((d / "status.json").read_text())
    assert (st["totals"]["lead"], st["totals"]["double"], st["now"]["lead"], st["days"]["2026-12-27"]["lead"]) == (0, 1, 0, 0)


@pytest.mark.parametrize("glow, caught", [(0.0011, True), (0.0004, False)])
def test_small_second_dip_too_bright_for_a_planet(monkeypatch, glow, caught):
    """TIC 594723: a red dwarf's own light, only 7% of the main dip. A very hot planet's glow stays allowed."""
    P, months = 3.3, {5: 0.0, 40: 823.4, 41: 900.0}
    monkeypatch.setattr(tess, "find_in_sector", lambda http, tic, s: str(s) if s in months else None)
    monkeypatch.setattr(tess, "url_of", lambda n: n)
    monkeypatch.setattr(tess, "read", lambda n: light(period=P, depth=0.0163, second=glow, noise=0.003, seed=int(n), sector=int(n), t_off=months[int(n)]))
    m = run.other_months(SimpleNamespace(get=lambda u: u), 1, 5, list(months), sig() | {"depth": 0.0163})
    assert m["ok"] == 2 and bool(m["second"]) == caught


# ---- gate 5 (2026-12-28): the four dips that stayed under "Waiting" were none of them planets
def test_every_third_pulse_is_not_a_planet():
    """TIC 415224879 and TIC 151267250: the search starts at 0.6 days, so it caught every third wave of a fast pulse."""
    lc = light(period=0.645, depth=0, noise=6e-4)
    lc["f"] = lc["f"] + 0.003 * np.sin(2 * np.pi * lc["t"] / 0.215)
    lc["sap"] = lc["f"].copy()
    hit = search.search(*search.rebin(lc["t"], search.flatten(lc["t"], lc["f"])))
    v = vet.vet(lc, hit)
    assert not v["checks"]["calm"][0] and v["waves"] > 0.5
    quiet = vet.vet(light(), {"period": 3.3, "t0": 1001.1, "dur": 2.8 / 24, "sde": 20})
    assert quiet["checks"]["calm"][0] and quiet["waves"] < 0.1


def cube(col, row, seed=2, depth=0.1):
    """A small picture series: the target at (5, 5), a brighter star at (col, row) that dips."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 20, 2 / 1440)
    dip = np.abs(search.phase(t, 1.5, 0.7)) < 0.04
    still = 100 * locate.star_image((11, 11), 5, 5, 0.7)
    other = 100 * locate.star_image((11, 11), col, row, 0.7)
    return t, still + other * (1 - depth * dip)[:, None, None] + rng.normal(0, 1.0, (len(t), 11, 11))


def test_pixels_tell_which_star_dips():
    near = locate.offset(*cube(4.3, 5.35), 1.5, 0.7, 0.08, 5.0, 5.0)
    assert near["off"] and near["px"] == pytest.approx(0.78, abs=0.15)
    same = locate.offset(*cube(5.0, 5.0), 1.5, 0.7, 0.08, 5.0, 5.0)
    assert not same["off"] and same["px"] < 0.2
    assert locate.offset(*cube(5.0, 5.0, depth=0.0), 1.5, 0.7, 0.08, 5.0, 5.0) is None          # nothing dims: no verdict


def test_unknown_size_no_longer_hides_the_other_checks():
    """HD 25631: its second eclipse was found by the stacked months but never used, because the star's size was missing."""
    K, star = catalogs.Known([]), STAR | {"rad": None}
    s = lambda: sig() | {"depth": 0.035, "rp": None, "checks": {"size": [False, "The star's size is not known"]}}
    months = {"tested": [{"ok": True}], "ok": 1, "missed": 0, "errors": 0}
    assert run.judge(star, s(), K, [], months | {"second": [3527, 23.5, 0.5]})[0] == "double"
    assert run.judge(star, s(), K, [], months | {"second": [400, 14.0, 0.3], "against": [("calm", 34)]})[:2] == ("impostor", "The star brightens and fades by itself, and that makes the dips")
    assert run.judge(star, s(), K, [], months)[0] == "held"


def test_closer_look_verdicts():
    look = lambda **k: {"pixels": None, "variable": None, "errors": []} | k
    px = lambda off: {"px": 0.7, "err": 0.06, "arcsec": 15, "dips": 16, "off": off}
    var = {"kind": "variable", "name": "V1", "period": 1.1, "arcsec": 0, "rade": None}
    J = lambda cls, l: run.judge_close(cls, "w", sig(), l)[0]
    assert J("lead", look(pixels=px(False))) == "lead" and J("held", look(pixels=px(True))) == "impostor"
    assert J("held", look(variable=var)) == "impostor" and J("lead", look(variable=var | {"kind": "eb"})) == "double"
    assert J("held", look(variable=var | {"arcsec": 30})) == "spill"
    assert J("lead", look(errors=["variables"])) == "held"                       # a lead only when everything could be read


def test_gaia_companion():
    """TIC 49824041, 2026-12-28: passed every check but the second month. Gaia DR4: two equal stars, 6.8566 days, twice the dip's rhythm."""
    head = "solution_type,period,semi_amplitude_primary,semi_amplitude_secondary\n"
    ask = lambda row: catalogs.companion(SimpleNamespace(get_text=lambda u, **k: head + row), 48.06, -0.85, 3.42802)
    asked = []
    catalogs.companion(SimpleNamespace(get_text=lambda u, **k: asked.append(u) or head), 48.06, -0.85, 3.4)
    assert "gaia_source" in asked[0]                         # the orbit table alone has no position for this star
    pair = ask("SB2,6.856624486568363,71.1986,73.5178\n")
    assert pair["two"] and pair["same"]
    assert ask("") is None and ask("SB1,3.428,0.3,\n") is None                     # nothing there, or a planet's gentle pull
    other = ask("SB1,412.0,14.2,\n")
    look = lambda g: {"pixels": None, "variable": None, "companion": g, "errors": []}
    J = lambda cls, g: run.judge_close(cls, "w", sig(), look(g))[0]
    assert J("held", pair) == J("lead", pair) == J("lead", ask("SB1,3.428,40,\n")) == "double" and J("lead", other) == "held" and J("lead", None) == "lead"
    with pytest.raises(ValueError):
        catalogs.companion(SimpleNamespace(get_text=lambda u, **k: "<html>down</html>"), 48.06, -0.85, 3.4)


def test_variable_star_list_and_its_copy():
    row = {"Name": "V1", "RA2000": "100.0", "Declination2000": "20.0", "VariabilityType": "RRC", "Period": "0.214948"}
    main = lambda u, **k: json.dumps({"VSXObjects": {"VSXObject": [row]}})
    assert catalogs.variable(SimpleNamespace(get_text=main), 100.0, 20.0, 0.6449)["kind"] == "variable"      # three times its period
    assert catalogs.variable(SimpleNamespace(get_text=main), 100.0, 20.0, 0.5) is None
    assert catalogs.variable(SimpleNamespace(get_text=lambda u, **k: json.dumps({"VSXObjects": []})), 100.0, 20.0, 0.5) is None

    def blocked(u, **k):
        if "aavso" in u:
            raise OSError("turned away")
        return "#Name: B/vsx\nName\tType\tPeriod\tRAJ2000\tDEJ2000\nV2\tEA\t3.3\t100.00000\t20.00000\n"
    assert catalogs.variable(SimpleNamespace(get_text=blocked), 100.0, 20.0, 3.3)["kind"] == "eb"
    with pytest.raises(ValueError):
        catalogs.variable(SimpleNamespace(get_text=lambda u, **k: "<html>down</html>"), 100.0, 20.0, 3.3)


def test_proof_report_is_written_once_and_never_changed(tmp_path):
    from pipeline.planets import proof
    lead = {"id": "ph-9-aaaa", "class": "lead", "why": "w", "match": None, "sector": 97, "star": STAR | {"tic": 9}, "period": 3.4, "t0": 4300.5, "dur_h": 3.0, "depth_ppm": 7600, "snr": 60.0, "rp": 17.0,
            "dips": 5, "checks": {"strong": [True, ""], "again": [True, ""]}, "months": {"tested": [{"sector": 109, "ok": True, "n": 6, "snr": 60.0, "t0": 4600.25, "period": 3.4001}]}, "nasa": False, "found": "2026-12-28T04:30:00Z", "gate": 5}
    held = lead | {"id": "ph-8-bbbb", "class": "held", "checks": {"strong": [True, ""], "again": [False, ""]}, "months": None}
    weak = held | {"id": "ph-7-cccc", "checks": {"strong": [True, ""], "calm": [False, ""], "again": [False, ""]}}
    for i in (lead, held, weak):
        run.dump(tmp_path / "curves" / f"{i['id']}.json", {"month": [[4300.0, 0]], "mids": [4300.5], "fold": [[0, -7600]], "points": []})
    new = proof.freeze(tmp_path, [lead, held, weak], "2026-12-28T05:00:00Z")
    idx = json.loads((tmp_path / "proof/index.json").read_text())
    assert set(idx) == {"ph-9-aaaa.lead.json", "ph-8-bbbb.held.json"} and len(new) == 2
    raw = (tmp_path / "proof/ph-9-aaaa.lead.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == idx["ph-9-aaaa.lead.json"]["sha256"]
    doc = json.loads(raw)
    assert doc["best_timing"]["sector"] == 109 and doc["dip"]["planet_radius_earths"] == 17.0 and doc["light"]["mid_dips"]
    assert proof.freeze(tmp_path, [lead | {"depth_ppm": 1}], "2027-01-01T00:00:00Z") == []
    assert (tmp_path / "proof/ph-9-aaaa.lead.json").read_bytes() == raw
    # once the second month arrives, the held dip gets a second report and keeps the first
    assert len(proof.freeze(tmp_path, [held | {"class": "lead"}], "2027-01-01T00:00:00Z")) == 1
    assert "ph-8-bbbb.held.json" in json.loads((tmp_path / "proof/index.json").read_text())
