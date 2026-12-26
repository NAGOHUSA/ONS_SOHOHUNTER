"""The published archive must not be lost to a growing cache, and can be put back if it is."""
import json
import os
import sys
import time
from pathlib import Path

from hunter.http import MAX_KEPT_BYTES, HttpClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import restore_archive as R


def test_prune_drops_oversized_and_old_downloads(tmp_path):
    def put(name, size, days):
        for ext, n in ((".bin", size), (".json", 2)):
            p = tmp_path / (name + ext)
            p.write_bytes(b"x" * n)
            os.utime(p, (time.time() - days * 86400,) * 2)
    put("fits", MAX_KEPT_BYTES + 1, 0)
    put("old_image", 300_000, 2)
    put("new_image", 300_000, 0.2)
    put("page", 5_000, 5)
    put("old_page", 5_000, 20)
    assert HttpClient(cache_dir=tmp_path).prune() == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new_image.bin", "new_image.json", "page.bin", "page.json"]


def test_big_bodies_are_returned_but_not_kept(tmp_path):
    src = tmp_path / "f.bin"
    src.write_bytes(b"x" * (MAX_KEPT_BYTES + 1))
    http = HttpClient(cache_dir=tmp_path / "c")
    assert len(http.get(src.as_uri())) == MAX_KEPT_BYTES + 1
    assert not list((tmp_path / "c").iterdir())


def test_restore_adds_what_is_missing_and_keeps_what_is_newer(tmp_path):
    old, cur = tmp_path / "old", tmp_path / "cur"
    for root, tag, ids in ((old, "old", ("a", "b")), (cur, "new", ("b", "c"))):
        (root / "reports" / "C2").mkdir(parents=True)
        (root / "deepsky").mkdir()
        (root / "reports" / "C2" / f"{tag}.json").write_text(tag)
        (root / "latest_C2.json").write_text(tag)
        (root / "deepsky" / "registry.json").write_text(json.dumps(
            {"count": 2, "candidates": [{"id": i, "class": "X", "score": 1, "from": tag} for i in ids]}))
        (root / "deepsky" / "tiles.json").write_text(json.dumps({"tiles": [{"t": tag}]}))
    R.restore(old, cur)
    assert (cur / "reports/C2/old.json").exists() and (cur / "reports/C2/new.json").exists()
    assert (cur / "latest_C2.json").read_text() == "new"
    reg = json.loads((cur / "deepsky/registry.json").read_text())
    assert {c["id"]: c["from"] for c in reg["candidates"]} == {"a": "old", "b": "new", "c": "new"} and reg["count"] == 3
    assert len(json.loads((cur / "deepsky/tiles.json").read_text())["tiles"]) == 2
