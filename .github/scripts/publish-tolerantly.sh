#!/usr/bin/env bash
# Publish the distribution files matching a glob, one file at a time,
# skipping (with a warning) any file the index already has.
#
# A release uploads several packages from one tag: when one upload fails,
# re-running the workflow must finish the release instead of failing on the
# files already uploaded. Files are uploaded one by one so that a package
# whose wheel landed but whose sdist did not still gets its sdist.
#
# Usage: publish-tolerantly.sh '<dist-glob>' <publish-url>
# The URL is required: no default, so no step can publish to the wrong index.
set -euo pipefail

GLOB="${1:?Usage: $0 '<dist-glob>' <publish-url>}"
URL="${2:?Usage: $0 '<dist-glob>' <publish-url>}"

shopt -s nullglob
# shellcheck disable=SC2206  # the glob is expanded here on purpose
FILES=($GLOB)
shopt -u nullglob

if [[ "${#FILES[@]}" -eq 0 ]]; then
  echo "::error::No file matches $GLOB"
  exit 1
fi

for FILE in "${FILES[@]}"; do
  OUT=$(uv publish "$FILE" --publish-url "$URL" 2>&1) && RC=0 || RC=$?
  if [[ "$RC" -eq 0 ]]; then
    printf '%s\n' "$OUT"
  elif printf '%s' "$OUT" | grep -q "File already exists"; then
    echo "::warning::$FILE already published ($URL); skipped."
  else
    printf '%s\n' "$OUT"
    exit "$RC"
  fi
done
