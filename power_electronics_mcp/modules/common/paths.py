"""Locate the knowledge base. Order: env LEPY_KB, else the wheel-bundled power_electronics_mcp/data,
else the repo checkout's data/ sibling of the package."""

import os
from pathlib import Path


def kb_root() -> Path:
    if os.environ.get("LEPY_KB"):
        return Path(os.environ["LEPY_KB"])
    # this file is power_electronics_mcp/modules/common/paths.py
    pkg = Path(__file__).resolve().parents[2]  # the power_electronics_mcp package dir
    bundled = pkg / "data"
    if bundled.is_dir():  # inside the installed wheel
        return bundled
    return pkg.parent / "data"  # repo checkout layout (<root>/data)


def semi(part: str) -> Path:
    """Path of a semiconductor part under the KB.

    Layout: data/semiconductors/<category>/<part> (categories: mosfets,
    diodes, ...). Resolves the part across all categories; falls back to the legacy
    components/semis/<part> for old checkouts."""
    base = kb_root() / "semiconductors"
    legacy = kb_root() / "components" / "semis" / part
    legacy2 = kb_root() / "semis" / part
    if base.is_dir():
        for exact in sorted(base.glob(f"*/{part}")):
            if exact.is_dir():
                return exact
        return legacy if legacy.is_dir() else legacy2
    return legacy if legacy.is_dir() else legacy2


def material(name: str) -> Path:
    return kb_root() / "magnetics/materials" / name.lower()


def vendor_lib(name: str) -> Path:
    return kb_root() / "semiconductors/_vendor_libs" / name


def demo_root() -> Path:
    """Repo knowledge dir (the demo orchestration + recipes live here)."""
    return kb_root().parent / "knowledge"


def demo_dab() -> Path:
    """The DAB demo orchestration (scenario, fixtures, recipes)."""
    return demo_root() / "demo_dab"


def blob(sha_prefix: str) -> Path:
    """Path of a blob in the blob store (sibling of the knowledge base) by sha256 prefix."""
    base = (
        Path(os.environ.get("LEPY_BLOBS", kb_root().parent / "power-electronics-mcp-blobs")) / "sha256"
    )
    hits = list(base.glob(f"{sha_prefix[:2]}/{sha_prefix}*"))
    if len(hits) != 1:
        raise FileNotFoundError(f"blob {sha_prefix}: {len(hits)} matches")
    return hits[0]
