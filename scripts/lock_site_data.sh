#!/usr/bin/env bash
# Pack the JSON of data/ and lock it for the owner. Artifacts of this public repository can be downloaded by anyone
# with a GitHub account, and the JSON says where and when every open lead is. Only the holder of the private key can
# open it (Greg's Claude project, doc claude/site-data-key.md; it is not in this repository).
#   lock_site_data.sh <data dir> <output file>
# Open: openssl cms -decrypt -binary -inform DER -in site-data.enc -inkey key.pem | tar xz
set -euo pipefail
DATA="$1"; OUT="$2"; CERT="$(dirname "$0")/../config/site-data-cert.pem"
mkdir -p "$(dirname "$OUT")"
( cd "$(dirname "$DATA")" && find "$(basename "$DATA")" -name '*.json' -not -path '*/planets/curves/*' -print0 | tar cz --null -T - ) \
  | openssl cms -encrypt -aes-256-cbc -binary -stream -outform DER -out "$OUT" "$CERT"
test -s "$OUT"
