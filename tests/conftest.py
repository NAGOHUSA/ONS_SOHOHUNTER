import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def cfg():
    from hunter.config import load_config
    return load_config(ROOT / "config" / "hunter.toml")


@pytest.fixture(scope="session")
def scene():
    from hunter.synthetic import make_scene
    return make_scene("C3")


@pytest.fixture(scope="session")
def scene_report(scene, cfg):
    """Full pipeline on the synthetic scene (computed once per test session)."""
    from hunter.pipeline import run_window
    from hunter.sources.base import FrameRef
    from hunter.synthetic import scene_stack
    refs = [FrameRef("C3", t, n, "synthetic://" + n) for t, n in zip(scene.times, scene.names)]
    stack = scene_stack(scene, "C3", cfg)
    rep = run_window("C3", refs, [], cfg, sun=scene.sun, stack=stack).report
    return rep, stack
