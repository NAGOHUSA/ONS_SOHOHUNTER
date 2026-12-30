#!/usr/bin/env bash
# Before every publish: if this run lost most of the archive (the Actions cache was evicted; that happened on
# 12-18, 12-20 and 12-26), take it back from the private bucket. Otherwise the publish that follows would
# delete it there too. Usage: heal_from_bucket.sh <bucket> [data dir]
set -euo pipefail
BUCKET="$1"; DATA="${2:-data}"; MIN=40
here=$(find "$DATA/reports" -name '*.json' 2>/dev/null | wc -l)
if ! there=$(gcloud storage ls "gs://$BUCKET/data/reports/**" 2>/dev/null | grep -c '\.json$'); then there=0; fi
echo "reports: $here in this run, $there in the bucket"
if [ "$there" -lt "$MIN" ]; then
  # An empty answer can also mean the bucket could not be read: only a run with a healthy archive may go on.
  [ "$here" -ge "$MIN" ] && exit 0
  echo "::error::too few reports here and none readable in the bucket; not publishing"; exit 1
fi
if [ $(( here * 2 )) -lt "$there" ]; then
  echo "::warning::this run had lost most of the archive; restoring it from the bucket"
  old=$(mktemp -d)
  "$(dirname "$0")/quiet.sh" gcloud storage rsync "gs://$BUCKET/data" "$old" --recursive
  python "$(dirname "$0")/restore_archive.py" "$old" "$DATA"
  rm -rf "$old"
fi
