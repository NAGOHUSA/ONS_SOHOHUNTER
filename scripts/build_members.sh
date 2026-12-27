#!/usr/bin/env bash
# Build the members site: static files into _site/, the three app pages into the function that guards them.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site && mkdir _site && cp -r web/. _site/
rm -f _site/CNAME
for p in index detections deepsky; do
  sed '0,/<\/nav>/s//  <a href="\/account">Account<\/a>\n  <\/nav>/' "web/$p.html" > "firebase/functions/pages/$p.html"
  grep -q 'href="/account"' "firebase/functions/pages/$p.html" || { echo "no <nav> found in $p.html"; exit 1; }
  rm "_site/$p.html"
done
test ! -e _site/data || { echo "data must never be in the public site"; exit 1; }
