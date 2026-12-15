#!/usr/bin/env bash
# Re-vendor libs/lepy from a le-kb checkout (LEPY_SRC_KB, default ~/LE-Workbench/le-kb).
set -euo pipefail

SRC="${LEPY_SRC_KB:-${HOME}/LE-Workbench/le-kb}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -d "${SRC}/lib/lepy/src/lepy" ]]; then
  echo "error: no lepy at ${SRC}/lib/lepy (set LEPY_SRC_KB)" >&2
  exit 1
fi

rsync -a --delete \
  --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'tests' \
  "${SRC}/lib/lepy/src" "${SRC}/lib/lepy/pyproject.toml" "${SRC}/lib/lepy/README.md" \
  "${REPO}/libs/lepy/"

find "${REPO}/libs/lepy" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

echo "re-vendored libs/lepy from ${SRC}/lib/lepy (${REPO}/libs/lepy)"
