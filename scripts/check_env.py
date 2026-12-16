"""Probe the external solvers the tools need and print a status table."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

CHECKS = [
    ("ngspice", "LEPY_NGSPICE_PREFIX"),
    ("kicad-cli", "LEPY_KICAD_CLI_PREFIX"),
    ("fasthenry", "LEPY_FASTHENRY_PREFIX"),
    ("fastcap", "LEPY_FASTCAP_PREFIX"),
]

PY_MODULES = ["gmsh", "meshio", "pyvista", "kiutils", "pdfplumber", "tables"]


def _find(name: str, prefix_env: str) -> str | None:
    base = os.environ.get(prefix_env, "")
    if base:
        for cand in (Path(base) / "bin" / name, Path(base) / name):
            if cand.is_file():
                return str(cand)
    return shutil.which(name)


def _py_module(name: str) -> str | None:
    import importlib.util

    return name if importlib.util.find_spec(name) else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="check_env", description=__doc__)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args(argv)
    prefix = os.environ.get("LEPY_ELMER_PREFIX", "") or str(
        Path.home() / "opt" / "elmer-mumps"
    )
    elmer_bin = Path(prefix) / "bin" / "ElmerSolver"
    elmer = str(elmer_bin) if elmer_bin.is_file() else shutil.which("ElmerSolver")
    rows = [("elmer (LEPY_ELMER_PREFIX / PATH)", elmer)]
    for name, env in CHECKS:
        rows.append((f"{name} ({env} / PATH)", _find(name, env)))
    for name in PY_MODULES:
        rows.append((f"{name} (python module)", _py_module(name)))
    if a.json:
        out = {k: v for k, v in rows if v}
        print(json_dumps(out))
        return 0
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(
            f"{k.ljust(w)}  {'OK  ' + str(v) if v else 'MISSING (tool degrades with a clear error)'}"
        )
    return 0


def json_dumps(d: dict) -> str:
    import json

    return json.dumps(d, indent=1, sort_keys=True)


if __name__ == "__main__":
    raise SystemExit(main())
