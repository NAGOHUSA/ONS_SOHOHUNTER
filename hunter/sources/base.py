"""Source adapter interface.

A source knows how to *list* frames of an instrument in a time range and how
to *fetch* one. Everything downstream (alignment, detection, publishing) is
source-agnostic, so adding STEREO COR2 or GOES CCOR-1 means writing one
class here plus an ``Instrument`` entry in config.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from ..http import HttpClient


@dataclass(frozen=True)
class FrameRef:
    instrument: str        # "C2" / "C3" / "CCOR1" / "CCOR2"
    time: datetime         # observation time, UTC
    name: str              # canonical file name, e.g. 20261209_0430_c3_1024.jpg
    url: str               # where it came from (shown to the user as provenance)


class Source(Protocol):
    name: str
    # Cameras this source serves. Absent = any (the local-directory source).
    instruments: tuple[str, ...]

    def list_frames(self, instrument: str, start: datetime, end: datetime) -> list[FrameRef]:
        """Frames with start <= time <= end, sorted by time."""
        ...

    def fetch(self, ref: FrameRef, dest_dir: Path) -> Path:
        """Ensure the frame is on disk under ``dest_dir`` and return its path."""
        ...


def get_source(name: str, http: HttpClient, **kw) -> Source:
    if name == "lasco_nascom":
        from .lasco_nascom import LascoNascom
        return LascoNascom(http)
    if name == "ccor_swpc":
        from .ccor_swpc import CcorSwpc
        return CcorSwpc(http)
    if name == "helioviewer":
        from .helioviewer import Helioviewer
        return Helioviewer(http)
    if name == "local":
        from .local import LocalDir
        return LocalDir(Path(kw["root"]))
    raise ValueError(f"unknown source {name!r}")
