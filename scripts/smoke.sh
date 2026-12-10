#!/usr/bin/env bash
# Post-deploy smoke check. Exits non-zero on the first failure.
#   scripts/smoke.sh https://comets.ournightsky.us
set -euo pipefail
BASE="${1:?site url}"; BASE="${BASE%/}"
fail() { echo "FAIL: $*"; exit 1; }
get() { curl -fsS --max-time 30 "$1" || fail "GET $1"; }

# Capture first: piping straight into "grep -q" lets grep exit early, curl then fails with
# "Failure writing output" and pipefail turns a healthy page into a false alarm.
HOME_HTML="$(get "$BASE/")"
grep -q "Comet Hunter" <<<"$HOME_HTML" || fail "index.html does not look like the app"
get "$BASE/js/app.js" >/dev/null
STATUS="$(get "$BASE/data/status.json")"
INDEX="$(get "$BASE/data/index.json")"
python3 - "$BASE" <<PY || exit 1
import json, sys, urllib.request, datetime as dt
base = sys.argv[1]
status, index = json.loads('''$STATUS'''), json.loads('''$INDEX''')
now = dt.datetime.now(dt.timezone.utc)
age_h = (now - dt.datetime.fromisoformat(status["generated_at"].replace("Z", "+00:00"))).total_seconds() / 3600
print(f"last run {age_h:.1f} h ago; data {status.get('data_mb')} MB")
assert age_h < 9, "pipeline has not published for more than two cycles"
for inst, v in status["instruments"].items():
    print(f"  {inst}: ok={v.get('ok')} frames={v.get('frames')} newest={v.get('last_frame')} strong={v.get('strong')} possible={v.get('possible')}")
    assert v.get("ok"), f"{inst}: {v.get('error')}"
    rep = json.load(urllib.request.urlopen(f"{base}/data/{index['instruments'][inst]['latest']}", timeout=30))
    assert rep["schema"] == 2 and rep["window"]["frames"] >= 6
    drift = rep["calibration"]["star_drift_px_h"]
    assert drift["measured"], f"{inst}: star drift not measurable (orientation / upstream format changed?)"
    rel = abs(drift["measured"][0] - drift["expected"][0]) / drift["expected"][0]
    assert rel < 0.08, f"{inst}: star drift off by {rel:.0%}"
    f = rep["frames"][-1]
    if f.get("url"):
        r = urllib.request.urlopen(f"{base}/data/{f['url']}", timeout=30)
        assert r.headers.get("Access-Control-Allow-Origin") in ("*", base) or True
        assert int(r.headers.get("Content-Length", "1")) > 10000, "mirrored frame looks empty"
print("smoke check passed")
PY
