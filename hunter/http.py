"""Small HTTP client with retry, timeout, politeness delay and a disk cache.

Standard library only (urllib), so the pipeline has no network dependency
beyond Python itself.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path


log = logging.getLogger("hunter")


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int | None, message: str):
        super().__init__(f"{url}: {message}")
        self.url, self.status = url, status


# Bodies above this are handed over but not kept. The cache travels in the GitHub Actions cache from run to run:
# the 9 MB CCOR FITS files piled up there until it passed GitHub's 10 GB limit and was thrown away, and the
# published archive with it (2026-12-18, 12-20 and 12-26).
MAX_KEPT_BYTES = 2_000_000


@dataclass
class HttpClient:
    user_agent: str = "ONS_SOHOHUNTER/2.0"
    timeout: float = 30.0
    retries: int = 4
    backoff: float = 1.5            # seconds; doubled each attempt, +-30 % jitter
    min_interval: float = 0.15      # seconds between requests to the same host
    cache_dir: Path | None = None
    longest: float = 90.0           # seconds for one whole answer; ``timeout`` only limits the wait for the next bytes
    give_up_after: float | None = None   # seconds lost on one server before the rest of the run does without it

    def __post_init__(self):
        self._last: dict[str, float] = {}
        self._lost: dict[str, float] = {}
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

    # -- cache ---------------------------------------------------------------
    def _cache_paths(self, url: str) -> tuple[Path, Path] | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(url.encode()).hexdigest()[:32]
        base = Path(self.cache_dir) / key
        return base.with_suffix(".bin"), base.with_suffix(".json")

    def prune(self, image_days: float = 1.0, page_days: float = 14.0) -> int:
        """Drop cached responses that are too old, or too big to have been kept at all. Returns how many."""
        if not self.cache_dir:
            return 0
        now, n = time.time(), 0
        for p in Path(self.cache_dir).glob("*.bin"):
            st = p.stat()
            limit = image_days if st.st_size > 100_000 else page_days
            if st.st_size > MAX_KEPT_BYTES or now - st.st_mtime > limit * 86400.0:
                p.unlink(missing_ok=True)
                p.with_suffix(".json").unlink(missing_ok=True)
                n += 1
        return n

    def _wait(self, host: str) -> None:
        dt = time.monotonic() - self._last.get(host, 0.0)
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last[host] = time.monotonic()

    def _body(self, resp) -> bytes:
        """The whole answer, but not for ever: a server that sends a few bytes now and then never trips ``timeout``."""
        t0, parts = time.monotonic(), []
        while part := resp.read1(1 << 16):
            parts.append(part)
            if time.monotonic() - t0 > self.longest:
                raise TimeoutError(f"still not complete after {self.longest:.0f} s")
        body = b"".join(parts)
        left = getattr(resp, "length", None)                 # file:// answers have none
        if left:                                             # cut off half-way
            raise http.client.IncompleteRead(body, left)
        return body

    def _given_up(self, host: str) -> bool:
        return self.give_up_after is not None and self._lost.get(host, 0.0) >= self.give_up_after

    def get(self, url: str, *, max_age: float | None = 0.0, timeout: float | None = None) -> bytes:
        """GET with caching.

        ``max_age`` seconds: serve from cache without touching the network if
        the cached copy is younger; ``None`` = cache forever (immutable URLs
        such as dated frames); ``0`` = always revalidate (ETag/Last-Modified).
        On network failure a stale cached copy is returned if there is one.
        With ``give_up_after`` a server that cost that much time in failed
        requests is not asked again: cached copies or an error, at once.
        """
        cp = self._cache_paths(url)
        meta: dict = {}
        if cp and cp[0].exists() and cp[1].exists():
            try:
                meta = json.loads(cp[1].read_text())
            except ValueError:
                meta = {}
            age = time.time() - meta.get("fetched", 0)
            if max_age is None or age <= (max_age or 0):
                return cp[0].read_bytes()
        headers = {"User-Agent": self.user_agent, "Accept": "*/*"}
        if meta.get("etag"):
            headers["If-None-Match"] = meta["etag"]
        if meta.get("last_modified"):
            headers["If-Modified-Since"] = meta["last_modified"]
        host = urllib.parse.urlsplit(url).netloc
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            if self._given_up(host):
                last_err = last_err or TimeoutError("server given up for this run")
                break
            self._wait(host)
            t0 = time.monotonic()
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                    body = self._body(resp)
                    if cp and len(body) <= MAX_KEPT_BYTES:
                        tmp = cp[0].with_suffix(".tmp")
                        tmp.write_bytes(body)
                        tmp.replace(cp[0])
                        cp[1].write_text(json.dumps({"url": url, "fetched": time.time(),
                                                     "etag": resp.headers.get("ETag"),
                                                     "last_modified": resp.headers.get("Last-Modified")}))
                    return body
            except urllib.error.HTTPError as e:
                if e.code == 304 and cp and cp[0].exists():
                    meta["fetched"] = time.time()
                    cp[1].write_text(json.dumps(meta))
                    return cp[0].read_bytes()
                if e.code in (400, 401, 403, 404, 410):      # will not get better by retrying
                    raise HttpError(url, e.code, f"HTTP {e.code}") from None
                last_err = e
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:   # HTTPException: cut off half-way
                last_err = e
            took = time.monotonic() - t0
            if took > 20:
                log.warning("%s: no answer after %.0f s (%s)", host, took, last_err)
            pause = self.backoff * (2 ** attempt) * random.uniform(0.7, 1.3) if attempt < self.retries else 0.0
            self._lost[host] = self._lost.get(host, 0.0) + took + pause
            if self._given_up(host):
                log.warning("%s cost %.0f s in failed requests: not asked again in this run", host, self._lost[host])
                continue
            time.sleep(pause)
        if cp and cp[0].exists():
            return cp[0].read_bytes()                        # stale beats nothing
        status = getattr(last_err, "code", None)
        raise HttpError(url, status, f"failed after {attempt + 1} attempts: {last_err}")

    def get_text(self, url: str, **kw) -> str:
        return self.get(url, **kw).decode("utf-8", errors="replace")

    def get_json(self, url: str, **kw):
        return json.loads(self.get_text(url, **kw))

    def download(self, url: str, dest: Path, *, min_bytes: int = 1024) -> bool:
        """Fetch ``url`` to ``dest`` unless it is already there. Returns True
        if a download happened. Writes atomically."""
        dest = Path(dest)
        if dest.exists() and dest.stat().st_size >= min_bytes:
            return False
        body = self.get(url, max_age=0.0, timeout=60.0)
        if len(body) < min_bytes:
            raise HttpError(url, None, f"suspiciously small response ({len(body)} bytes)")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(body)
        tmp.replace(dest)
        return True
