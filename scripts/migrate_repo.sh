#!/usr/bin/env bash
# One-time migration of NAGOHUSA/ONS_SOHOHUNTER from "data committed to git" (v1)
# to "code only" (v2).
#
# What it does, in a fresh throw-away clone:
#   1. creates an ORPHAN branch holding only the v2 tree (no history, no binaries)
#   2. shows you exactly what would be pushed and how big it is
#   3. with --push: force-pushes it to main
#
# After the push, every reference to the old multi-GB history is gone from the default
# branch. New clones are a few hundred KB immediately. GitHub's own size counter drops
# only after its next garbage collection; if you want that sooner, ask GitHub Support
# to run GC on the repository.
#
# Irreversible on GitHub. The old detections/ imagery is regenerable from NASA and is
# not worth keeping; if you want a local copy anyway, clone the old repo first.
#
# Usage:  scripts/migrate_repo.sh /path/to/v2-tree            # dry run
#         scripts/migrate_repo.sh /path/to/v2-tree --push     # do it
set -euo pipefail

SRC="${1:?path to the v2 tree (the folder containing hunter/, web/, .github/)}"
PUSH="${2:-}"
REPO="${REPO:-https://github.com/NAGOHUSA/ONS_SOHOHUNTER.git}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

test -d "$SRC/hunter" -a -d "$SRC/web" -a -d "$SRC/.github" || { echo "not a v2 tree: $SRC"; exit 1; }

echo "==> shallow clone (history is not needed)"
git clone --depth 1 --no-checkout "$REPO" "$WORK/repo"
cd "$WORK/repo"
git checkout --orphan v2
git rm -rf --cached . >/dev/null 2>&1 || true
git clean -fdx >/dev/null

echo "==> copy v2 tree"
# Excludes are anchored (./data) on purpose: a bare "data" would also drop hunter/data/.
(cd "$SRC" && tar --exclude=./.git --exclude=./data --exclude=./.cache --exclude=./_site --exclude=node_modules \
                  --exclude=__pycache__ --exclude=.pytest_cache -cf - .) | tar -xf -
test -f hunter/data/groups.json || { echo "!! hunter/data/ is missing from the copy; aborting"; exit 1; }
git add -A
git -c user.name="${GIT_AUTHOR_NAME:-$(git config user.name || echo migrate)}" \
    -c user.email="${GIT_AUTHOR_EMAIL:-$(git config user.email || echo migrate@localhost)}" \
    commit -q -m "ONS_SOHOHUNTER v2: code-only repository, data published as a Pages artifact"

echo "==> what would be pushed"
git count-objects -vH | sed 's/^/    /'
echo "    files: $(git ls-files | wc -l)"
echo "    largest tracked files:"
git ls-files -z | xargs -0 du -k | sort -rn | head -5 | sed 's/^/      /'
if git ls-files | grep -E '\.(png|jpe?g|gif|mp4|fits?|npz|webp)$' | grep -v '^web/' ; then
  echo "!! imagery is tracked; aborting"; exit 1
fi

if [ "$PUSH" != "--push" ]; then
  echo
  echo "Dry run only. Re-run with --push to replace main on $REPO."
  exit 0
fi

read -r -p "Force-push this single commit to main on $REPO ? Type REPLACE to continue: " ok
[ "$ok" = "REPLACE" ] || { echo "aborted"; exit 1; }
git push --force origin v2:main
echo "==> done. Next: Settings -> Pages -> Source = GitHub Actions, then run the 'Hunt (live)' workflow once."
