"""Probe the external solvers the tools need and print a status table."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

CHECKS = [
    ("ngspice", ["ngspice", "/opt/ngspice47/bin/ngspice"]),
    ("kicad-cli", ["kicad-cli", str(Path.home() / "bin" / "kicad-cli")]),
    ("fasthenry", ["fasthenry"]),
    ("fastcap", ["fastcap"]),
]

PY_MODULES = ["gmsh", "meshio", "pyvista", "kiutils", "pdfplumber", "tables"]


def _find(cands: list[str]) -> str | None:
    for c in cands:
        if shutil.which(c):
            return shutil.which(c)
        if "/" in c and Path(c).is_file():
            return c
    return None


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
    for name, cands in CHECKS:
        rows.append((name, _find(cands)))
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
