"""power-electronics-mcp MCP server CLI: power-electronics-mcp --kb <dir> (stdio transport)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from power_electronics_mcp.core.audit import AuditLog
from power_electronics_mcp.core.hardening import apply_mem_limit
from power_electronics_mcp.server import serve


def _bundled_data() -> Path:
    bundled = Path(__file__).resolve().parent / "data"
    if bundled.is_dir():
        return bundled
    # this file is power_electronics_mcp/cli.py (no src/ layer)
    return Path(__file__).resolve().parents[1] / "data"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="power-electronics-mcp",
        description="MCP server for power-electronics design: typed tools over the verified lepy library (no shell, no arbitrary code)",
    )
    ap.add_argument(
        "--kb",
        type=Path,
        default=None,
        help="knowledge base root (default: $LEPY_KB or the bundled data/ dir)",
    )
    ap.add_argument(
        "--audit-log",
        type=Path,
        default=None,
        help="append an audit log of every tool call to this file (default: $PE_DESIGN_MCP_AUDIT, disabled)",
    )
    ap.add_argument(
        "--mem-limit",
        type=float,
        default=None,
        help="soft RLIMIT_AS in GB (default: $PE_DESIGN_MCP_MEM_LIMIT, disabled; cap is inherited by the ngspice child)",
    )
    args = ap.parse_args(argv)
    kb = args.kb or Path(os.environ.get("LEPY_KB", _bundled_data()))
    os.environ["LEPY_KB"] = str(kb)
    audit_path = args.audit_log or os.environ.get("PE_DESIGN_MCP_AUDIT")
    mem_gb = (
        args.mem_limit
        if args.mem_limit is not None
        else os.environ.get("PE_DESIGN_MCP_MEM_LIMIT")
    )
    if mem_gb is not None:
        apply_mem_limit(float(mem_gb))
    serve(kb, audit=AuditLog(Path(audit_path)) if audit_path else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
