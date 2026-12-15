"""Locate the knowledge base. Order: env LEPY_KB, else the le-kb checkout this package lives in (…/le-kb/lib/lepy/src/lepy)."""
import os
from pathlib import Path

def kb_root() -> Path:
    if os.environ.get("LEPY_KB"):
        return Path(os.environ["LEPY_KB"])
    return Path(__file__).resolve().parents[4]

def semi(part: str) -> Path:
    return kb_root() / "components/semis" / part

def material(name: str) -> Path:
    return kb_root() / "components/magnetics/materials" / name.lower()

def vendor_lib(name: str) -> Path:
    return kb_root() / "components/semis/_vendor_libs" / name

def blob(sha_prefix: str) -> Path:
    """Path of a blob in le-kb-blobs (sibling of le-kb) by sha256 prefix."""
    base = Path(os.environ.get("LEPY_BLOBS", kb_root().parent / "le-kb-blobs")) / "sha256"
    hits = list(base.glob(f"{sha_prefix[:2]}/{sha_prefix}*"))
    if len(hits) != 1:
        raise FileNotFoundError(f"blob {sha_prefix}: {len(hits)} matches")
    return hits[0]
