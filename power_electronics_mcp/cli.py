"""power-electronics-mcp MCP server CLI: power-electronics-mcp --data <dir> --kb <dir> (stdio transport)."""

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
        description="MCP server for power-electronics design: typed tools over the verified power-electronics-mcp library (no shell, no arbitrary code)",
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=None,
        help="data root: materials/cores/semis (default: $PEM_DATA, else $PEM_KB, else the bundled data/ dir)",
    )
    ap.add_argument(
        "--kb",
        type=Path,
        default=None,
        help="knowledge base root: demo orchestration + recipes (default: $PEM_KNOWLEDGE, else <data>/../knowledge)",
    )
    ap.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="base URL of a remote power-electronics-mcp endpoint (default: $PEM_SERVER_URL); enables run_on='server'",
    )
    ap.add_argument(
        "--server-token",
        type=str,
        default=None,
        help="token for the remote endpoint (default: $PEM_SERVER_TOKEN; header X-MCP-Token)",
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
    data = args.data or Path(
        os.environ.get("PEM_DATA") or os.environ.get("PEM_KB") or _bundled_data()
    )
    data = data.resolve()
    kb = (
        args.kb
        or (
            os.environ.get("PEM_KNOWLEDGE")
            and Path(os.environ["PEM_KNOWLEDGE"]).resolve()
        )
        or data.parent / "knowledge"
    )
    os.environ["PEM_DATA"] = str(data)
    os.environ["PEM_KB"] = str(data)
    os.environ["PEM_KNOWLEDGE"] = str(kb)

    remote = None
    server_url = args.server_url or os.environ.get("PEM_SERVER_URL")
    if server_url:
        from power_electronics_mcp.remote import RemoteRunner

        remote = RemoteRunner(
            server_url, token=args.server_token or os.environ.get("PEM_SERVER_TOKEN")
        )
        if args.server_token:
            os.environ["PEM_SERVER_TOKEN"] = args.server_token

    audit_path = args.audit_log or os.environ.get("PE_DESIGN_MCP_AUDIT")
    mem_gb = (
        args.mem_limit
        if args.mem_limit is not None
        else os.environ.get("PE_DESIGN_MCP_MEM_LIMIT")
    )
    if mem_gb is not None:
        apply_mem_limit(float(mem_gb))
    serve(
        data,
        kb,
        audit=AuditLog(Path(audit_path)) if audit_path else None,
        remote=remote,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
