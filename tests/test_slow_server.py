"""A server that stalls must not hold up a scan (three hung for 40 minutes on 2027-01-01)."""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hunter.http import HttpClient, HttpError


class _Server(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.asked += 1
        kind = self.path.strip("/").split("?")[0] if self.server.ill else "good"
        self.send_response(200)
        self.send_header("Content-Length", "5000")
        self.end_headers()
        try:
            if kind == "cut":
                self.wfile.write(b"x" * 100)
            elif kind == "drip":                       # never silent for long, never done
                for _ in range(200):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.05)
            else:
                self.wfile.write(b"x" * 5000)
        except OSError:
            pass

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    s.daemon_threads, s.asked, s.ill = True, 0, True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s, f"http://127.0.0.1:{s.server_port}/"
    s.shutdown()


def _client(**kw):
    return HttpClient(timeout=1.0, backoff=0.01, min_interval=0.0, longest=0.3, **kw)


def test_an_answer_that_drips_in_is_dropped(server):
    t0 = time.monotonic()
    with pytest.raises(HttpError, match="still not complete"):
        _client(retries=1).get(server[1] + "drip")
    assert time.monotonic() - t0 < 2


def test_an_answer_cut_off_half_way_is_not_taken_for_whole(server):
    with pytest.raises(HttpError, match="IncompleteRead"):
        _client(retries=1).get(server[1] + "cut")
    assert server[0].asked == 2


def test_a_stalled_server_is_given_up_and_the_kept_copies_serve(server, tmp_path):
    s, url = server
    http = _client(cache_dir=tmp_path, give_up_after=0.5)
    s.ill = False
    for k in range(20):
        http.get(f"{url}drip?{k}")
    s.ill, s.asked, t0 = True, 0, time.monotonic()
    assert all(len(http.get(f"{url}drip?{k}")) == 5000 for k in range(20))      # 20 pictures, each from its kept copy
    assert s.asked == 2 and time.monotonic() - t0 < 2
    with pytest.raises(HttpError, match="given up"):
        http.get(url + "drip?new")


def test_without_a_limit_a_server_is_asked_every_time(server):
    http = _client(retries=0)
    for _ in range(3):
        with pytest.raises(HttpError):
            http.get(server[1] + "drip")
    assert server[0].asked == 3
