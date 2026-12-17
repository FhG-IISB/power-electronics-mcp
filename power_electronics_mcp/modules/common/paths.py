"""Locate the data root and the knowledge root.

Data root (materials/cores/semis, the tool-facing seed): env PEM_DATA, else the
legacy PEM_KB name, else the wheel-bundled power_electronics_mcp/data, else the
repo checkout's data/ sibling of the package.

Knowledge root (demo orchestration + recipes): env PEM_KNOWLEDGE, else the
repo layout <data>/../knowledge."""

import os
from pathlib import Path


def data_root() -> Path:
    env = os.environ.get("PEM_DATA") or os.environ.get("PEM_KB")
    if env:
        return Path(env)
    # this file is power_electronics_mcp/modules/common/paths.py
    pkg = Path(__file__).resolve().parents[2]  # the power_electronics_mcp package dir
    bundled = pkg / "data"
    if bundled.is_dir():  # inside the installed wheel
        return bundled
    return pkg.parent / "data"  # repo checkout layout (<root>/data)


# Backwards-compatible alias: historical callers used "kb" for the data root.
kb_root = data_root


def knowledge_root() -> Path:
    env = os.environ.get("PEM_KNOWLEDGE")
    if env:
        return Path(env)
    return data_root().parent / "knowledge"  # repo layout (<root>/knowledge)


def semi(part: str) -> Path:
    """Path of a semiconductor part under the data root.

    Layout: data/semiconductors/<category>/<part> (categories: mosfets,
    diodes, ...). Resolves the part across all categories; falls back to the legacy
    components/semis/<part> for old checkouts."""
    base = data_root() / "semiconductors"
    legacy = data_root() / "components" / "semis" / part
    legacy2 = data_root() / "semis" / part
    if base.is_dir():
        for exact in sorted(base.glob(f"*/{part}")):
            if exact.is_dir():
                return exact
        return legacy if legacy.is_dir() else legacy2
    return legacy if legacy.is_dir() else legacy2


def material(name: str) -> Path:
    return data_root() / "magnetics/materials" / name.lower()


def vendor_lib(name: str) -> Path:
    return data_root() / "semiconductors/_vendor_libs" / name


def demo_root() -> Path:
    """Knowledge root (the demo orchestration + recipes live here)."""
    return knowledge_root()


def demo_dab() -> Path:
    """The DAB demo orchestration (scenario, fixtures, recipes)."""
    return demo_root() / "demo_dab"


def blob(sha_prefix: str) -> Path:
    """Path of a blob in the blob store (sibling of the knowledge base) by sha256 prefix."""
    base = (
        Path(
            os.environ.get(
                "PEM_BLOBS", data_root().parent / "power-electronics-mcp-blobs"
            )
        )
        / "sha256"
    )
    hits = list(base.glob(f"{sha_prefix[:2]}/{sha_prefix}*"))
    if len(hits) != 1:
        raise FileNotFoundError(f"blob {sha_prefix}: {len(hits)} matches")
    return hits[0]
