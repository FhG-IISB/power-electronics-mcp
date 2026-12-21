"""Rebuild the bundled data/ seed KB from a knowledge-base checkout (PEM_SRC_KB)."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

FILES = [
    "magnetics/cores/pq/card.md",
    "magnetics/cores/pq/pq40_40_tdk.yaml",
    "magnetics/cores/pq/pq50_50_tdk.yaml",
    "semiconductors/mosfets/IMT65R020M2H/card.md",
    "semiconductors/mosfets/IMT65R020M2H/data.yaml",
    "semiconductors/mosfets/IMT65R020M2H/models/own.lib",
    "semiconductors/mosfets/IMT65R020M2H/switching.yaml",
    "semiconductors/mosfets/IMT65R020M2H/swloss_lut.json",
]

DIRS = [
    "magnetics/materials",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="package_data", description=__doc__)
    ap.add_argument(
        "--src", type=Path, default=Path(os.environ.get("PEM_SRC_KB", "")) or None
    )
    ap.add_argument(
        "--dst", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    a = ap.parse_args(argv)
    if a.src is None:
        raise SystemExit(
            "set PEM_SRC_KB or pass --src (path to a knowledge-base checkout)"
        )
    src = a.src.resolve()
    if not any((src / d).is_dir() for d in ("magnetics", "semiconductors")):
        raise SystemExit(f"source KB has no magnetics/semiconductors dirs: {src}")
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
