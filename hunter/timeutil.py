"""Timestamps, cadence and gap bookkeeping."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Iterable, Sequence

_NAME_RE = re.compile(r"(?<!\d)(\d{8})_(\d{4})(\d{2})?(?!\d)")


def parse_frame_time(name: str) -> datetime | None:
    """``20261209_0430_c3_1024.jpg`` (or the legacy ``C3_2026...``) -> UTC datetime."""
    m = _NAME_RE.search(name)
    if not m:
        return None
    d, hm, s = m.groups()
    try:
        return datetime(int(d[:4]), int(d[4:6]), int(d[6:8]), int(hm[:2]), int(hm[2:]), int(s or 0), tzinfo=timezone.utc)
    except ValueError:
        return None


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str) -> datetime:
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def hours_since(t0: datetime, times: Iterable[datetime]) -> list[float]:
    return [(t - t0).total_seconds() / 3600.0 for t in times]


def cadence_report(times: Sequence[datetime], nominal_min: float) -> dict:
    """Median cadence and every gap longer than 1.8x nominal."""
    if len(times) < 2:
        return {"median_min": None, "gaps": [], "longest_gap_min": None}
    steps = [(b - a).total_seconds() / 60.0 for a, b in zip(times, times[1:])]
    gaps = [{"after": iso(a), "minutes": round(s, 1)} for a, s in zip(times, steps) if s > 1.8 * nominal_min]
    return {"median_min": round(median(steps), 1), "gaps": gaps, "longest_gap_min": round(max(steps), 1)}


def split_windows(start: datetime, end: datetime, window_h: float, overlap_h: float) -> list[tuple[datetime, datetime]]:
    """Overlapping windows covering [start, end]; overlap keeps tracks that
    straddle a boundary detectable in at least one window."""
    if end <= start:
        return []
    step = timedelta(hours=max(window_h - overlap_h, 0.5))
    out, a = [], start
    while a < end:
        b = min(a + timedelta(hours=window_h), end)
        out.append((a, b))
        if b >= end:
            break
        a = a + step
    return out
