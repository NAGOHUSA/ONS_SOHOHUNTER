#!/usr/bin/env bash
# Build the members site: static files into firebase/_site/, the four app pages into the function that guards them.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf firebase/_site && mkdir firebase/_site && cp -r web/. firebase/_site/
rm -f firebase/_site/CNAME
for p in index detections deepsky planets; do
  sed '0,/<\/nav>/s//  <a href="\/account">Account<\/a>\n  <\/nav>/' "web/$p.html" > "firebase/functions/pages/$p.html"
  grep -q 'href="/account"' "firebase/functions/pages/$p.html" || { echo "no <nav> found in $p.html"; exit 1; }
  rm "firebase/_site/$p.html"
done
test ! -e firebase/_site/data || { echo "data must never be in the public site"; exit 1; }
