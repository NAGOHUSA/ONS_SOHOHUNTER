"""Missing pictures of held leads: the right exposures are found again, and a dead archive ends the attempt."""
import json
import time
from types import SimpleNamespace as NS

from pipeline.deep_sky import redraw, run_tile_scan
from pipeline.deep_sky.adapters import SurveyError


def test_finds_the_exposures_behind_a_cell():
    metas = [NS(mjd=58397.28566 + d, quality=q) for d, q in ((0, 20.1), (0.001828, 20.3), (0.044757, 19.8), (0.057951, 20.0), (0.0589, 20.2), (0.9, 21.0))]
    want = [metas[0], metas[2], metas[4]]
    got = redraw.exposures_of({"mjd": round(sum(m.mjd for m in want) / 3, 6)}, metas, False)
    assert {id(m) for m in got} == {id(m) for m in want}
    assert redraw.exposures_of({"mjd": 58397.287488}, metas, True) == [metas[1]]
    assert redraw.exposures_of({"mjd": 58300.0}, metas, True) == redraw.exposures_of({"mjd": 58300.0}, metas, False) == []


def test_draws_only_what_is_missing_and_gives_up_on_a_dead_archive(tmp_path, monkeypatch):
    held = [{"id": f"h{i}", "archive": "ZTF", "score": i, "strip": {"file": f"strips/h{i}.webp"}} for i in range(5)]
    (tmp_path / "held.json").write_text(json.dumps({"held": held}))
    (tmp_path / "strips").mkdir()
    (tmp_path / "strips/h4.webp").write_bytes(b"x")
    assert [c["id"] for c in redraw.lost(tmp_path)] == ["h3", "h2", "h1", "h0"]
    tried = []

    def draw(c, http):
        tried.append(c["id"])
        if c["id"] != "h3":
            raise SurveyError("https://x", 502, "down")
        return b"new"
    monkeypatch.setattr(redraw, "draw", draw)
    run_tile_scan.redraw_held(tmp_path, tmp_path / "run", None, time.time() + 60)
    assert tried == ["h3", "h2", "h1"] and (tmp_path / "run/strips/h3.webp").read_bytes() == b"new"
