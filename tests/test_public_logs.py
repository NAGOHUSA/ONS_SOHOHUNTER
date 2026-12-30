"""Public logs and artifacts do not show where a lead is."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID = "C2-20261228-0724-0547-0199"


def test_quiet_hides_names_even_when_it_fails():
    for code in (0, 3):
        r = subprocess.run(["bash", str(ROOT / "scripts/quiet.sh"), "bash", "-c", f"echo Copying {ID}.png ds-ztf-0bf4f18812 ph-100-ab12; exit {code}"], capture_output=True, text=True)
        assert r.returncode == code and not re.search(r"0547|0bf4f|ab12", r.stdout + r.stderr)


def test_workflows_upload_nothing_readable():
    for f in [*ROOT.glob(".github/workflows/*.yml"), ROOT / ".github/actions/publish/action.yml"]:
        for m in re.finditer(r"upload-artifact@.*?\n(.*?)(?=\n    - |\n      - |\Z)", f.read_text(), re.S):
            assert "bench" in m[1] or "name: site-data" in m[1], f"{f.name}: an artifact of a public repository can be read by anyone"
