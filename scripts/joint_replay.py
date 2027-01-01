"""Real `hunt` runs on past moments, one after another with the same data folder. Prints scores only."""
import json, subprocess, sys, time, resource
from datetime import datetime, timedelta
start, n, step = datetime.fromisoformat(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for k in range(n):
    end = start + timedelta(minutes=step * k)
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "hunter", "hunt", "--out", "data", "--cache", ".cache", "--instruments", "CCOR1,CCOR2", "--end", end.strftime("%Y-%m-%dT%H:%M:00Z"), "--mirror", "none"], capture_output=True, text=True)
    mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
    try:
        d = json.load(open("data/latest_CCOR2.json")); j = (d["stacked_search"] or {}).get("joint") or {}
        c = [{"s": c["stacked"]["sigma"], "joint": c["joint"], "tier": c["tier"], "class": c["class"], "first": c["first"][11:16], "last": c["last"][11:16], "r": c["motion"]["r_rsun"], "speed": c["motion"]["speed_px_h"]} for c in d["candidates"] if c.get("joint")]
        single = [[c["instrument"], c["tier"], c["class"], c["stacked"]["sigma"]] for f in ("CCOR1", "CCOR2") for c in json.load(open(f"data/latest_{f}.json"))["candidates"] if c.get("method") == "stacked" and not c.get("joint")]
        look = [[e["id"][:5], e["look"], e["why"][:1]] for e in json.load(open("data/detections.json"))["detections"] if e.get("joint")]
        print(json.dumps({"end": end.strftime("%m-%d %H:%M"), "run": d["run_id"][-14:], "s": round(time.time() - t), "mb": mb, "joint": {k: v for k, v in j.items() if k != "watch"}, "watch": [[w["best"], w["runs"]] for w in j.get("watch", [])], "finds": c, "single": single, "list": look}), flush=True)
    except Exception as e:
        print(end, "failed", type(e).__name__, e, r.returncode, r.stderr[-600:], flush=True)
