"""One-command setup: sync the venv and write opencode.json with auto-detected paths."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _elmer_prefix() -> str | None:
    candidates = [
        os.environ.get("PEM_ELMER_PREFIX"),
        str(Path.home() / "opt" / "elmer-mumps"),
    ]
    for c in candidates:
        if c and (Path(c) / "bin" / "ElmerSolver").is_file():
            return str(Path(c))
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="setup", description=__doc__)
    ap.add_argument(
        "--sync", action="store_true", default=True, help="run uv sync --dev"
    )
    ap.add_argument("--no-sync", action="store_true", help="skip uv sync")
    a = ap.parse_args(argv)

    if not a.no_sync and a.sync:
        subprocess.run(["uv", "sync", "--dev"], cwd=str(REPO), check=True)

    python = str(REPO / ".venv" / "bin" / "python")
    if not Path(python).is_file():
        print(
            f"error: venv python not found: {python} (run without --no-sync)",
            file=sys.stderr,
        )
        return 1
    data = str(REPO / "data")
    kb = str(REPO / "knowledge")
    cfg: dict = {
        "$schema": "https://opencode.ai/config.json",
        "mcp": {
            "servers": {
                "power-electronics-mcp": {
                    "type": "local",
                    "command": [
                        python,
                        "-m",
                        "power_electronics_mcp.cli",
                        "--data",
                        data,
                        "--kb",
                        kb,
                    ],
                    "environment": {},
                }
            }
        },
        "agents": {
            "demo": {
                "description": "Run the power-electronics-mcp demo: MCP tools only, shell hard-denied, read/glob scoped to the repo.",
                "mode": "primary",
                "permissions": [
                    {"action": "shell", "resource": "*", "effect": "deny"},
                    {"action": "*", "resource": "*", "effect": "deny"},
                    {
                        "action": "power-electronics-mcp_*",
                        "resource": "*",
                        "effect": "allow",
                    },
                    {
                        "action": "read",
                        "resource": "knowledge/**",
                        "effect": "allow",
                    },
                    {"action": "read", "resource": "docs/**", "effect": "allow"},
                    {"action": "read", "resource": "data/**", "effect": "allow"},
                    {
                        "action": "glob",
                        "resource": "knowledge/**",
                        "effect": "allow",
                    },
                    {"action": "glob", "resource": "docs/**", "effect": "allow"},
                    {"action": "glob", "resource": "data/**", "effect": "allow"},
                    {"action": "external_directory", "resource": "*", "effect": "deny"},
                ],
            }
        },
    }
    prev = REPO / "opencode.json"
    if prev.is_file():
        try:
            model = json.loads(prev.read_text()).get("model")
        except (json.JSONDecodeError, OSError):
            model = None
        if model:
            cfg["model"] = model
    elmer = _elmer_prefix()
    if elmer:
        cfg["mcp"]["servers"]["power-electronics-mcp"]["environment"][
            "PEM_ELMER_PREFIX"
        ] = elmer
    else:
        print("warning: Elmer not found - elmer_* tools will report a clear error")
    (REPO / "opencode.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote opencode.json (data={data}, kb={kb}, elmer={elmer or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
