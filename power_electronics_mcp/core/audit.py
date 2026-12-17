"""Append-only line-delimited JSON audit log of MCP tool calls.

AuditLog(None) is disabled; AuditLog(path) appends one JSON line per record
(tool name, args, result summary, timestamp) and flushes per record so a crash
loses at most the in-flight record. Single-threaded stdio server: no locking.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path | None):
        self._path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return self._path is not None

    def record(self, tool: str, args: dict, result: dict) -> None:
        if self._path is None:
            return
        line = json.dumps(
            {
                "ts": time.time(),
                "tool": tool,
                "args": args,
                "result": result,
            },
            default=str,
        )
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
