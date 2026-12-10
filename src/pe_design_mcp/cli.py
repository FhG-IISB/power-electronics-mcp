"""pe-design-mcp MCP server CLI: pe-design-mcp --kb <dir> (stdio transport)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pe_design_mcp.server import serve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="pe-design-mcp",
        description="MCP server for power-electronics design: typed tools over the verified lepy library (no shell, no arbitrary code)",
    )
    ap.add_argument(
        "--kb",
        type=Path,
        default=None,
        help="knowledge base root (default: $LEPY_KB or the lepy checkout parent)",
    )
    args = ap.parse_args(argv)
    kb = args.kb or Path(
        os.environ.get("LEPY_KB", "/user_data/coelho/LE-Workbench/le-kb")
    )
    serve(kb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
