"""Jobs that write data/ share the lock "site". GitHub keeps one waiting job per lock unless every member says
``queue: max``; a planet or deep-sky result waiting for its turn was cancelled by the next hunt (2026-12-31, 2027-01-01)."""
import re
from pathlib import Path

FLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def test_no_job_is_pushed_out_of_the_line_for_the_site():
    blocks = [(f.name, m.group(0)) for f in FLOWS.glob("*.yml") for m in re.finditer(r"group: site\n(?: +[\w-]+:.*\n){2}", f.read_text())]
    assert sorted(n for n, _ in blocks) == ["deep_sky_tile_scan.yml", "hunt.yml", "planet_hunt.yml", "sweep.yml"]
    for name, text in blocks:
        assert "queue: max" in text and "cancel-in-progress: false" in text, name
