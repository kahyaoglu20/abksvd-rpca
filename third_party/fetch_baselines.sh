#!/usr/bin/env bash
# Fetch the third-party baseline code used in the papers into data/baselines/, pinned to the exact
# commits that produced the published numbers, and apply the one MATLAB-compatibility patch.
#
#   bash third_party/fetch_baselines.sh
#
# Licences differ (see THIRD_PARTY.md): NORST and ReProCS are MIT; LRSLibrary is licensed per
# algorithm by the original authors, which is why this repository does not redistribute it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/baselines"
mkdir -p "$DEST"

clone() {  # name url commit
  if [ ! -d "$DEST/$1/.git" ]; then
    git -c core.longpaths=true clone --quiet "$2" "$DEST/$1"
  fi
  git -C "$DEST/$1" -c core.longpaths=true checkout --quiet "$3"
}

clone lrslibrary https://github.com/andrewssobral/lrslibrary 07cb09d69666e81b4bbc1da24b22943674b2afe3
clone NORST      https://github.com/praneethmurthy/NORST      8d4404e76290ee86ca52924051734eb22da88a1a
clone ReProCS    https://github.com/praneethmurthy/ReProCS    c8b6218e10d8b737f41c4feb15534356118844ad

# YALL1 v1.4 (inside NORST) declares variables only in nested functions, which MATLAB >= R2019
# rejects; the patch initialises them in the parent scope (numerics unchanged).
if git -C "$DEST/NORST" apply --check "$ROOT/third_party/yall1_r2024a.patch" 2>/dev/null; then
  git -C "$DEST/NORST" apply "$ROOT/third_party/yall1_r2024a.patch"
fi
echo "baselines ready in $DEST"
