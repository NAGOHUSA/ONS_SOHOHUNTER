"""Frames already on disk: fixtures, tests, or a manual download."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ..timeutil import parse_frame_time
from .base import FrameRef


class LocalDir:
    name = "local"

    def __init__(self, root: Path):
        self.root = Path(root)

    def list_frames(self, instrument: str, start: datetime, end: datetime) -> list[FrameRef]:
        out = []
        folder = self.root / instrument
        if not folder.is_dir():
            return out
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            t = parse_frame_time(p.name)
            if t and start <= t <= end:
                out.append(FrameRef(instrument, t, p.name, p.resolve().as_uri()))
        return sorted(out, key=lambda r: r.time)

    def fetch(self, ref: FrameRef, dest_dir: Path) -> Path:
        return self.root / ref.instrument / ref.name
