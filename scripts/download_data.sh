#!/usr/bin/env bash
# Re-download the raw data (nycflights23, CC0) at the exact commit used for this project.
set -euo pipefail
COMMIT=ea09faf26385070c90d49c30fb016e3f2e87719f
TMP=$(mktemp -d)
git clone --quiet https://github.com/moderndive/nycflights23.git "$TMP/nycflights23"
git -C "$TMP/nycflights23" checkout --quiet "$COMMIT"
mkdir -p data/raw
cp "$TMP"/nycflights23/data/{flights,weather,planes,airlines,airports}.rda data/raw/
rm -rf "$TMP"
echo "Data copied to data/raw/"
