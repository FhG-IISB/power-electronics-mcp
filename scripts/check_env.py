"""Probe the external solvers the tools need and print a status table."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

CHECKS = [
    ("ngspice", ["ngspice", "/opt/ngspice47/bin/ngspice"]),
    ("kicad-cli", ["kicad-cli", str(Path.home() / "bin" / "kicad-cli")]),
    ("ElmerSolver", ["ElmerSolver"]),
    ("fasthenry2", ["fasthenry2"]),
    ("fastcap2", ["fastcap2"]),
    ("gmsh", ["gmsh"]),
]


def _find(cands: list[str]) -> str | None:
    for c in cands:
        if shutil.which(c):
            return shutil.which(c)
        if "/" in c and Path(c).is_file():
            return c
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="check_env", description=__doc__)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args(argv)
    elmer = Path(
        os.environ.get("LEPY_ELMER_PREFIX", "") or (Path.home() / "opt/elmer-mumps")
    )
    rows = [("elmer (LEPY_ELMER_PREFIX)", elmer / "bin" / "ElmerSolver")]
    for name, cands in CHECKS:
        rows.append((name, _find(cands)))
    if a.json:
        out = {k: (str(v) if v else None) for k, v in rows if v}
        if (elmer / "bin" / "ElmerSolver").is_file():
            out["elmer (LEPY_ELMER_PREFIX)"] = str(elmer / "bin" / "ElmerSolver")
        print(json_dumps(out))
        return 0
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(
            f"{k.ljust(w)}  {'OK  ' + v if v else 'MISSING (tool degrades with a clear error)'}"
        )
    return 0


def json_dumps(d: dict) -> str:
    import json

    return json.dumps(d, indent=1, sort_keys=True)


if __name__ == "__main__":
    raise SystemExit(main())
