"""Phone / e-mail alert for a new Planet Hunter lead (passed every check and seen again in another month).

data/planets/alerted.json remembers what was announced. Prints counts only: this repository's logs are public.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import notify

SITE = "https://comets.ournightsky.us/planets"
FLOOD = 4


def main(data: Path) -> None:
    reg, mem = data / "registry.json", data / "alerted.json"
    if not reg.exists():
        return
    done = set(json.loads(mem.read_text())) if mem.exists() else set()
    new = [i for i in json.loads(reg.read_text())["items"] if i["class"] == "lead" and i["id"] not in done]
    if not new:
        return
    idx = data / "proof/index.json"
    prints = {v["id"]: v["sha256"] for v in (json.loads(idx.read_text()) if idx.exists() else {}).values() if v["stage"] == "lead"}
    stamp = lambda i: f" Fingerprint of the dated proof report (keep this message): {prints[i]}" if i in prints else ""
    if len(new) >= FLOOD:
        msgs = [(f"{len(new)} planet leads at once: probably a glitch", "Real leads come one at a time. No rush.", SITE)]
    else:
        msgs = [("Planet Hunter: a new lead", f"A star dips {i['depth_ppm'] / 1e4:.2f}% every {i['period']:.2f} days. If it is a planet, it is about {i['rp']} times as wide as Earth. "
                 "It passed every check, came back in another month of NASA data, and is on no list. A lead, not a discovery. Tap to check it and find a partner." + stamp(i['id']), f"{SITE}#team:{i['id']}") for i in new]
    ok = [any(notify.send(t, b, link).values()) for t, b, link in msgs]
    print(f"{len(new)} new lead(s), delivered: {all(ok)}")
    if all(ok):
        mem.write_text(json.dumps(sorted(done | {i["id"] for i in new})))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/planets"))
