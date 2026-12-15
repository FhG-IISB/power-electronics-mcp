#!/usr/bin/env bash
# Re-vendor libs/lepy from a le-kb checkout (LEPY_SRC_KB, required).
set -euo pipefail

SRC="${LEPY_SRC_KB:-}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${SRC}" ]]; then
  echo "error: set LEPY_SRC_KB to a le-kb checkout (its lib/lepy will be copied)" >&2
  exit 1
fi

rsync -a --delete \
  --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'tests' \
  "${SRC}/lib/lepy/src" "${SRC}/lib/lepy/pyproject.toml" "${SRC}/lib/lepy/README.md" \
  "${REPO}/libs/lepy/"

find "${REPO}/libs/lepy" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

echo "re-vendored libs/lepy from ${SRC}/lib/lepy (${REPO}/libs/lepy)"
