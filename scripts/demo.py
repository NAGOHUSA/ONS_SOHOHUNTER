#!/usr/bin/env python3
"""Offline demo / development loop: no network, no NASA, no Firebase.

    python scripts/demo.py            # writes synthetic frames, runs the pipeline, assembles _site/
    python -m http.server 8765 -d _site
    open http://localhost:8765

The synthetic C3 scene contains two planted comets, ~120 drifting stars, cosmic rays,
a hot pixel, a clutter line, a telemetry drop-out and a cadence gap, so every stage of
the pipeline and every panel of the web app has something real to show.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np            # noqa: E402
from PIL import Image         # noqa: E402

from hunter.synthetic import make_scene   # noqa: E402


def main() -> int:
    frames = ROOT / ".cache" / "demo" / "frames"
    data = ROOT / ".cache" / "demo" / "data"
    shutil.rmtree(frames.parent, ignore_errors=True)
    scene = make_scene("C3")
    (frames / "C3").mkdir(parents=True)
    for img, name in zip(scene.data, scene.names):
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save((frames / "C3" / name).with_suffix(".png"))
    end = scene.times[-1].strftime("%Y-%m-%dT%H:%M:%SZ")
    rc = subprocess.call([sys.executable, "-m", "hunter", "hunt", "--instruments", "C3", "--source", "local",
                          "--local-root", str(frames), "--offline", "--end", end, "--hours", "12",
                          "--out", str(data), "--cache", str(ROOT / ".cache" / "demo" / "cache"), "--keep-days", "100000"], cwd=ROOT)
    if rc:
        return rc
    site = ROOT / "_site"
    shutil.rmtree(site, ignore_errors=True)
    shutil.copytree(ROOT / "web", site)
    shutil.copytree(data, site / "data")
    print(f"\nDemo site assembled in {site}\n  python -m http.server 8765 -d _site\n  http://localhost:8765/#inst=C3")
    print("Planted comets (x0, y0 at the first frame; vx, vy in px/h):")
    for c in scene.comets:
        print("  ", c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
