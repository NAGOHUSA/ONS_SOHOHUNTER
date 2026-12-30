#!/usr/bin/env bash
# Build the members site: static files into firebase/_site/, the five app pages into the function that guards them.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf firebase/_site && mkdir firebase/_site && cp -r web/. firebase/_site/
rm -f firebase/_site/CNAME
# Stamp scripts and styles with their content, so a browser never runs a new page with old cached files.
v=$(cat $(find web -name '*.js' -o -name '*.css' | LC_ALL=C sort) | sha256sum | cut -c1-10)
sed -i -E "s#(from |import\()\"(\.{1,2}/[A-Za-z0-9_/-]+\.js)\"#\1\"\2?v=$v\"#g" firebase/_site/js/*.js
sed -i -E "s#(src|href)=\"(js/[A-Za-z0-9_-]+\.js|styles\.css)\"#\1=\"\2?v=$v\"#g" firebase/_site/*.html
if grep -nE "(from|import\() ?[\"']\.{1,2}/[^\"'?]+\.js[\"']" firebase/_site/js/*.js; then echo "an import was not stamped"; exit 1; fi
for p in index detections deepsky planets report; do
  sed '0,/<\/nav>/s//  <a href="\/account">Account<\/a>\n  <\/nav>/' "firebase/_site/$p.html" > "firebase/functions/pages/$p.html"
  grep -q 'href="/account"' "firebase/functions/pages/$p.html" || { echo "no <nav> found in $p.html"; exit 1; }
  rm "firebase/_site/$p.html"
done
test ! -e firebase/_site/data || { echo "data must never be in the public site"; exit 1; }
