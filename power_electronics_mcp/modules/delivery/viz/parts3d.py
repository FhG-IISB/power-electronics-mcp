"""Central 3D STEP model catalog loader & gmsh OCC tessellator for LE-Atlas (model viewer) and DRC.

Reads the model viewer's models3d_catalog.yaml in fixed source priority (vendor STEP -> local KiCad STEP -> build123d).
Every catalog entry carries mount type (SMD/THT), pin_z_min_mm, and bbox_mm so power_electronics_mcp.modules.layout.drc detects THT-vs-heatsink
and 3D body collisions automatically from the exact same component models rendered in LE-Atlas. Units: mm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ...common.paths import kb_root

KB_ROOT = kb_root()
CATALOG_PATH = KB_ROOT / "tools" / "model_viewer" / "models3d_catalog.yaml"
TOLL_COL = {"mould": (40, 40, 42), "mark": (190, 190, 190), "metal": (200, 200, 205)}


def load_catalog(path: Path | None = None) -> dict:
    """Load the central 3D model catalog YAML (the model viewer tool directory's models3d_catalog.yaml)."""
    p = Path(path) if path else CATALOG_PATH
    return yaml.safe_load(p.read_text())


def get_spec(key: str, catalog: dict | None = None) -> dict:
    """Return catalog specification dict for model `key` (raises KeyError if unknown)."""
    cat = catalog or load_catalog()
    if key not in cat["models"]:
        raise KeyError(
            f"Unknown 3D catalog model {key!r}; available: {sorted(cat['models'])}"
        )
    return dict(cat["models"][key])


def resolve_step_path(key: str, catalog: dict | None = None) -> Path:
    """Resolve the absolute STEP path for catalog entry `key`."""
    cat = catalog or load_catalog()
    spec = get_spec(key, cat)
    src = spec["source"]
    rel = spec["path"]
    if src == "kicad_step":
        p = Path(cat["kicad_root"]) / rel
    elif src == "vendor_step":
        # Resolve relative to the KB root (or one level up when inside a project kb)
        candidates = [
            KB_ROOT.parent / rel,
            KB_ROOT.parent.parent / rel,
            Path(rel),
        ]
        p = next((c for c in candidates if c.exists()), candidates[0])
    else:
        p = Path(rel)
    if not p.exists():
        raise FileNotFoundError(
            f"STEP file for {key!r} not found at {p} (source={src})"
        )
    return p


def tessellate(step: Path, size: float = 0.45) -> list[dict]:
    """Tessellate a STEP file into coloured surface triangle groups via gmsh OCC."""
    import gmsh

    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
        gmsh.model.occ.importShapes(str(step))
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(size))
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(size) / 8.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.model.mesh.generate(2)
        out = []
        for _, v in gmsh.model.getEntities(3):
            surfs = [
                t
                for d, t in gmsh.model.getBoundary(
                    [(3, v)], oriented=False, recursive=False
                )
                if d == 2
            ]
            P, I, F = [], [], []
            off = 0
            col = None
            for s in surfs:
                c = gmsh.model.getColor(2, s)
                fc = tuple(c[:3]) if c[3] > 0 else None
                col = col or fc
                tags, xyz, _ = gmsh.model.mesh.getNodes(2, s, includeBoundary=True)
                et, _, en = gmsh.model.mesh.getElements(2, s)
                if not len(et):
                    continue
                loc = {t: k for k, t in enumerate(tags)}
                tri = np.array([loc[t] for t in en[0]]).reshape(-1, 3)
                P.append(xyz.reshape(-1, 3))
                I.append(tri + off)
                F.append(
                    np.full(
                        len(tri),
                        -1 if fc is None else fc[0] * 65536 + fc[1] * 256 + fc[2],
                    )
                )
                off += len(tags)
            if not P:
                continue
            out.append(
                dict(
                    vol=v,
                    color=col,
                    mass=gmsh.model.occ.getMass(3, v),
                    bbox=gmsh.model.getBoundingBox(3, v),
                    pos=np.concatenate(P),
                    idx=np.concatenate(I),
                    fcol=np.concatenate(F),
                )
            )
        return out
    finally:
        gmsh.finalize()


def _cached(step: Path, cache_dir: Path, size: float) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{step.stem}.npz"
    if f.exists():
        return list(np.load(f, allow_pickle=True)["parts"])
    parts = tessellate(step, size=size)
    np.savez(f, parts=np.array(parts, dtype=object))
    return parts


def _merge(ps: list[dict], color: tuple[int, int, int]) -> dict:
    pos, idx, off = [], [], 0
    for p in ps:
        pos.append(p["pos"])
        idx.append(p["idx"] + off)
        off += len(p["pos"])
    return dict(
        color=list(map(int, color)), pos=np.concatenate(pos), idx=np.concatenate(idx)
    )


def load_meshes(
    key: str,
    cache_dir: Path,
    *,
    size: float | None = None,
    center_xy: bool | None = None,
    z_shift: float = 0.0,
    catalog: dict | None = None,
) -> list[dict]:
    """Load LE-Atlas triangle meshes `[{color, pos, idx}]` for catalog entry `key`."""
    cat = catalog or load_catalog()
    spec = get_spec(key, cat)
    step = resolve_step_path(key, cat)
    sz = float(spec.get("size_mm", 0.45) if size is None else size)
    parts = _cached(step, Path(cache_dir), sz)

    if spec.get("toll_color_split"):
        mould = max(parts, key=lambda p: p["mass"])
        groups = {"mould": [], "mark": [], "metal": []}
        for p in parts:
            if p is mould:
                groups["mould"].append(p)
            elif p["bbox"][2] >= mould["bbox"][5] - 0.05:
                groups["mark"].append(p)
            else:
                groups["metal"].append(p)
        return [_merge(v, TOLL_COL[k]) for k, v in groups.items() if v]

    cxy = bool(spec.get("center_xy", False) if center_xy is None else center_xy)
    dx = dy = 0.0
    if cxy:
        all_p = np.concatenate([p["pos"] for p in parts])
        dx = 0.5 * (all_p[:, 0].min() + all_p[:, 0].max())
        dy = 0.5 * (all_p[:, 1].min() + all_p[:, 1].max())
    out = []
    for p in parts:
        P = p["pos"].copy()
        P[:, 0] -= dx
        P[:, 1] -= dy
        P[:, 2] += float(z_shift)
        for c in np.unique(p["fcol"]):
            m = p["fcol"] == c
            rgb = (
                (180, 180, 185)
                if c < 0
                else (int(c >> 16 & 255), int(c >> 8 & 255), int(c & 255))
            )
            out.append(dict(color=list(rgb), pos=P, idx=p["idx"][m]))
    return out


def part_footprint(
    key: str,
    x: float,
    y: float,
    rot_deg: float = 0.0,
    z: float = 0.0,
    catalog: dict | None = None,
) -> dict:
    """Return axis-aligned 3D bounding box & mount metadata of a placed catalog part for DRC checks."""
    spec = get_spec(key, catalog)
    bx, by, bz = [float(v) for v in spec["bbox_mm"]]
    r = int(round(rot_deg)) % 180
    if r == 90:
        bx, by = by, bx
    return dict(
        key=key,
        mount=str(spec["mount"]),
        x0=float(x - bx / 2.0),
        x1=float(x + bx / 2.0),
        y0=float(y - by / 2.0),
        y1=float(y + by / 2.0),
        z0=float(z + float(spec["pin_z_min_mm"])),
        z1=float(z + bz),
        pin_z_min_mm=float(spec["pin_z_min_mm"]),
    )
