"""Rebuild the bundled data/ seed KB from a le-kb checkout (LEPY_SRC_KB)."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

FILES = [
    "components/magnetics/cores/pq/card.md",
    "components/magnetics/cores/pq/pq40_40_tdk.yaml",
    "components/magnetics/cores/pq/pq50_50_tdk.yaml",
    "components/semis/IMT65R020M2H/card.md",
    "components/semis/IMT65R020M2H/data.yaml",
    "components/semis/IMT65R020M2H/models/own.lib",
    "components/semis/IMT65R020M2H/switching.yaml",
    "components/semis/IMT65R020M2H/swloss_lut.json",
    "recipes/ngspice/dab_sps_power_control.py",
]

DIRS = [
    "components/magnetics/materials",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="package_data", description=__doc__)
    ap.add_argument(
        "--src", type=Path, default=Path(os.environ.get("LEPY_SRC_KB", "")) or None
    )
    ap.add_argument(
        "--dst", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    a = ap.parse_args(argv)
    if a.src is None:
        raise SystemExit("set LEPY_SRC_KB or pass --src (path to a le-kb checkout)")
    src = a.src.resolve()
    if not (src / "components").is_dir():
        raise SystemExit(f"source KB has no components/ dir: {src}")
    dst = a.dst.resolve()
    for rel in FILES:
        s, d = src / rel, dst / rel
        if not s.is_file():
            print(f"skip missing {rel}")
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
    for rel in DIRS:
        s, d = src / rel, dst / rel
        if not s.is_dir():
            print(f"skip missing dir {rel}")
            continue
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("__pycache__"))
    n = sum(1 for p in dst.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    print(f"packaged {n} files, {size / 1024:.0f} KiB -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
