#!/usr/bin/env bash
# Run a command without showing its output: the logs of this repository are public, and file names hold the time and
# position of a detection. On failure the last lines are shown with those names taken out.
#   quiet.sh gcloud storage rsync ...
log=$(mktemp)
if "$@" > "$log" 2>&1; then echo "done: $1 ($(wc -l < "$log") lines hidden)"; rm -f "$log"; exit 0; else code=$?; fi
tail -15 "$log" | sed -E 's/(C2|C3|CCOR1|CCOR2)-[0-9]{8}-[0-9-]+/[id]/g; s/ds-[a-z0-9]+-[0-9a-f]+/[id]/g; s/ph-[0-9]+-[0-9a-f]+/[id]/g'
rm -f "$log"; exit "$code"
