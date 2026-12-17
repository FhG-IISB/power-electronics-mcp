"""vischeck.geom — geometry checks as TEXT (replaces rendering CAD/mesh/scene pictures to see whether things fit).
Checks from the original test corpus: a board↔transformer mismatch and unrotated windings, a board out of its pocket,
a revolved-prism render without axis cells (fake bore), a PQ stair-step contour, switch-cell vias twice the board thickness. Units: mm.
Use:
  from power_electronics_mcp.modules.qa.vischeck import geom as vg
  rep = vg.check_assembly(parts, envelope=(x0, y0, z0, x1, y1, z1), clearance={("pcb", "heatsink"): 0.5}); print(rep.text())
      parts: dict name→build123d shape, or list of (name, shape[, kind]) (the assembly list works as is); 'X~sub' = sub-part of X
  rep = vg.check_mesh(grid, body_key="GeometryIds", expect_volume={1: 1234.5}, expect_genus=0, reference=ref_surface, contour_tol=0.1)
  rep = vg.check_boxes({"via3": (x0, y0, z0, x1, y1, z1), …}, container=stack_box)     # LE-Atlas scene dumps, layer stacks
  print(vg.summary(parts))                       # text table: bbox, size, volume, nearest neighbour — read this instead of a picture
  python -m power_electronics_mcp.modules.qa.vischeck geom <file.step|file.vtu> [--envelope x0,y0,z0,x1,y1,z1] [--genus 0]
"""

import itertools
import time

import numpy as np

from . import rules as R
from .core import Report


# ---------------- assemblies (build123d / OCC) ----------------
def _parts(parts):
    if isinstance(parts, dict):
        return [(str(k), v) for k, v in parts.items()]
    out = []
    for p in parts:
        out.append((str(p[0]), p[1]))
    return out


def _bb(shape):
    b = shape.bounding_box()
    return np.array([b.min.X, b.min.Y, b.min.Z, b.max.X, b.max.Y, b.max.Z], float)


def _bb_overlap(a, b, tol=0.0):
    return bool(np.all(a[:3] < b[3:] + tol) and np.all(b[:3] < a[3:] + tol))


def _base(name):
    return name.split(R.GEOM["group_sep"])[0]


def _volume(shape):
    try:
        return float(shape.volume)
    except Exception:
        return 0.0


def _inter_volume(a, b):
    try:
        c = a & b
        return _volume(c) if c is not None else 0.0
    except Exception:
        return float("nan")


def _distance(a, b):
    try:
        return float(a.distance_to(b))
    except Exception:
        return float("nan")


def check_assembly(
    parts, envelope=None, clearance=None, allow_pairs=(), floating=True, name="assembly"
):
    """Collisions (intersection volume), required clearances, envelope (box tuple or a build123d solid), floating parts.
    clearance: number (all pairs of different parts) or {(a, b): mm} with part BASE names; allow_pairs: {(a, b)} accepted overlaps."""
    t0 = time.perf_counter()
    G = R.GEOM
    rep = Report("geom", name)
    P = _parts(parts)
    bbs = {}
    for n, s in P:
        v = _volume(s)
        ok = True
        try:
            ok = bool(s.is_valid())
        except Exception:
            pass
        if not ok or v <= 0:
            rep.add(
                "GEOM-INVALID",
                f"{'invalid OCC shape' if not ok else 'volume ' + format(v, '.3g') + ' mm³'}",
                n,
            )
        bbs[n] = _bb(s)
    allow = {frozenset(map(_base, p)) for p in allow_pairs}
    clr = clearance if isinstance(clearance, dict) else {}
    clr_all = clearance if isinstance(clearance, (int, float)) else None
    clr = {frozenset(k): v for k, v in clr.items()}
    need = max([clr_all or 0.0] + list(clr.values()) + [G["touch_mm"]])
    touched = {n: False for n, _ in P}
    shapes = dict(P)
    ncheck = 0
    for (na, sa), (nb, sb) in itertools.combinations(P, 2):
        same = _base(na) == _base(nb)
        if not _bb_overlap(bbs[na], bbs[nb], need):
            continue
        if same:
            touched[na] = touched[nb] = (
                True  # sub-parts of one component count as attached
            )
            continue
        ncheck += 1
        pair = frozenset((_base(na), _base(nb)))
        iv = _inter_volume(sa, sb) if _bb_overlap(bbs[na], bbs[nb]) else 0.0
        if iv > G["collide_mm3"] and pair not in allow:
            ib = np.r_[
                np.maximum(bbs[na][:3], bbs[nb][:3]),
                np.minimum(bbs[na][3:], bbs[nb][3:]),
            ]
            rep.add(
                "GEOM-COLLIDE",
                f"{na} × {nb}: {iv:.4g} mm³ overlap, region x {ib[0]:.2f}…{ib[3]:.2f}, y {ib[1]:.2f}…{ib[4]:.2f}, "
                f"z {ib[2]:.2f}…{ib[5]:.2f}",
                f"{_base(na)}/{_base(nb)}",
            )
            touched[na] = touched[nb] = True
            continue
        req = clr.get(pair, clr_all)
        if req is not None or floating:
            d = 0.0 if iv > G["collide_mm3"] else _distance(sa, sb)
            if d <= G["touch_mm"]:
                touched[na] = touched[nb] = True
            if req is not None and np.isfinite(d) and d < req - 1e-9:
                rep.add(
                    "GEOM-CLEARANCE",
                    f"{na} ↔ {nb}: {d:.3f} mm < required {req:g} mm",
                    f"{_base(na)}/{_base(nb)}",
                )
    if envelope is not None:
        env_box = (
            None if hasattr(envelope, "bounding_box") else np.asarray(envelope, float)
        )
        for n, s in P:
            if env_box is not None:
                b = bbs[n]
                out = np.r_[env_box[:3] - b[:3], b[3:] - env_box[3:]]
                if out.max() > G["envelope_tol_mm"]:
                    ax = "xyzxyz"[int(np.argmax(out))]
                    rep.add(
                        "GEOM-ENVELOPE",
                        f"{n} sticks out of the envelope by {out.max():.3f} mm in {'−' if np.argmax(out) < 3 else '+'}{ax}",
                        n,
                    )
            else:
                try:
                    rest = _volume(s - envelope)
                except Exception:
                    rest = float("nan")
                if rest > G["collide_mm3"]:
                    rep.add(
                        "GEOM-ENVELOPE",
                        f"{n}: {rest:.4g} mm³ outside the envelope solid",
                        n,
                    )
    if floating and len({_base(n) for n, _ in P}) > 1:
        bases = {}
        for n, t in touched.items():
            bases[_base(n)] = bases.get(_base(n), False) or t
        for b, t in bases.items():
            if not t:
                d = min(
                    (
                        _distance(shapes[n], shapes[m])
                        for n in shapes
                        if _base(n) == b
                        for m in shapes
                        if _base(m) != b and _bb_overlap(bbs[n], bbs[m], 50.0)
                    ),
                    default=float("inf"),
                )
                rep.add(
                    "GEOM-FLOATING",
                    f"touches no other part (nearest {d:.3f} mm)"
                    if np.isfinite(d)
                    else "touches no other part",
                    b,
                )
    rep.stats = dict(
        parts=len(P), pairs_checked=ncheck, seconds=round(time.perf_counter() - t0, 2)
    )
    return rep


def summary(parts, max_rows=60):
    """Text table instead of a picture: per part bbox, size, volume and nearest other part with distance."""
    P = _parts(parts)
    bbs = {n: _bb(s) for n, s in P}
    L = [
        f"{'part':28s} {'x0':>8s} {'y0':>8s} {'z0':>8s} {'dx':>7s} {'dy':>7s} {'dz':>7s} {'vol mm³':>10s}  nearest (mm)"
    ]
    for n, s in P[:max_rows]:
        b = bbs[n]
        near = [
            (m, _distance(s, t))
            for m, t in P
            if _base(m) != _base(n) and _bb_overlap(b, bbs[m], 5.0)
        ]
        near = min(near, key=lambda x: x[1]) if near else ("—", float("nan"))
        L.append(
            f"{n[:28]:28s} {b[0]:8.2f} {b[1]:8.2f} {b[2]:8.2f} {b[3] - b[0]:7.2f} {b[4] - b[1]:7.2f} {b[5] - b[2]:7.2f} "
            f"{_volume(s):10.4g}  {near[0][:22]} {near[1]:.3f}"
        )
    if len(P) > max_rows:
        L.append(f"… {len(P) - max_rows} more")
    return "\n".join(L)


def to_polydata(shape, tol=None):
    """build123d shape → pyvista PolyData (triangulated surface)."""
    import pyvista as pv

    v, t = shape.tessellate(tol or R.GEOM["tess_tol_mm"])
    pts = np.array([[p.X, p.Y, p.Z] for p in v], float)
    faces = (
        np.hstack([np.r_[3, tri] for tri in t]).astype(np.int64)
        if len(t)
        else np.zeros(0, np.int64)
    )
    return pv.PolyData(pts, faces).clean()


# ---------------- meshes (pyvista) ----------------
_VOL3D = (10, 11, 12, 13, 14, 24, 25, 26, 27, 29, 32, 33)
_NAMES = {
    10: "tetra",
    11: "voxel",
    12: "hexahedron",
    13: "wedge",
    14: "pyramid",
    24: "quadratic_tetra",
    25: "quadratic_hexahedron",
    26: "quadratic_wedge",
    27: "quadratic_pyramid",
    5: "triangle",
    9: "quad",
    22: "quadratic_triangle",
    23: "quadratic_quad",
}


def scaled_jacobian(mesh):
    """Per-cell scaled Jacobian (NaN where VTK has no metric for the cell type). pyvista ≥ 0.45: cell_quality; older: compute_cell_quality."""
    try:
        q = mesh.cell_quality("scaled_jacobian", null_value=np.nan)
        return np.asarray(q.cell_data["scaled_jacobian"], float)
    except AttributeError:
        q = mesh.compute_cell_quality("scaled_jacobian", null_value=np.nan)
        return np.asarray(q.cell_data["CellQuality"], float)
    except Exception:
        return None


def _genus(surf):
    """Per connected component of a closed triangulated surface: genus = (2 − χ) / 2, χ = V − E + F."""
    out = []
    conn = surf.connectivity()
    rid = (
        conn["RegionId"]
        if "RegionId" in conn.cell_data
        else conn.point_data.get("RegionId")
    )
    regions = (
        np.unique(conn.cell_data["RegionId"]) if "RegionId" in conn.cell_data else [0]
    )
    for r in regions:
        comp = (
            conn.extract_cells(np.nonzero(conn.cell_data["RegionId"] == r)[0])
            .extract_surface(algorithm="dataset_surface")
            .clean()
        )
        V, F = comp.n_points, comp.n_cells
        E = comp.extract_all_edges().n_cells
        out.append(
            dict(
                region=int(r),
                chi=V - E + F,
                genus=(2 - (V - E + F)) / 2,
                area=float(comp.area),
            )
        )
    del rid
    return out


def check_mesh(
    mesh,
    body_key=None,
    expect_cell_types=None,
    expect_volume=None,
    volume_rtol=None,
    expect_genus=None,
    reference=None,
    contour_tol=None,
    name="mesh",
):
    """FEM/render mesh checks per body (body_key = cell array with body ids, e.g. 'GeometryIds'; None = whole mesh one body).
    expect_cell_types: names that must be present ('tetra', 'wedge', …); expect_volume: number or {body: mm³}; expect_genus: int or
    {body: int} for the OUTER surface of each body; reference: PolyData/build123d shape (or {body: …}) for MESH-CONTOUR with contour_tol mm."""
    import pyvista as pv

    t0 = time.perf_counter()
    rep = Report("geom", name)
    if isinstance(mesh, (str, bytes)) or hasattr(mesh, "__fspath__"):
        mesh = pv.read(str(mesh))
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine()
    types = {int(t) for t in np.unique(mesh.celltypes)} if mesh.n_cells else set()
    tnames = sorted(_NAMES.get(t, str(t)) for t in types)
    rep.stats["cell_types"] = tnames
    for t in expect_cell_types or ():
        if t not in tnames and f"quadratic_{t}" not in tnames:
            rep.add(
                "MESH-CELLTYPES",
                f"no '{t}' cells (present: {', '.join(tnames)}) — a render/subset that drops them shows false holes",
                name,
            )
    if body_key and body_key in mesh.cell_data:
        ids = np.asarray(mesh.cell_data[body_key])
        bodies = {int(b): np.nonzero(ids == b)[0] for b in np.unique(ids)}
    else:
        bodies = {0: np.arange(mesh.n_cells)}
    vol3d = any(t in types for t in _VOL3D)
    sizes = mesh.compute_cell_sizes(length=False, area=not vol3d, volume=vol3d)
    vols = np.asarray(sizes.cell_data["Volume" if vol3d else "Area"])
    q = scaled_jacobian(mesh)
    if q is not None:
        q[np.isin(np.asarray(mesh.celltypes), (8, 11))] = (
            np.nan
        )  # pixel/voxel: VTK rates them with hexahedron node order → spurious < 0
    bad = np.nonzero(
        (vols <= 0) | (np.nan_to_num(q, nan=1.0) <= 0 if q is not None else False)
    )[0]
    if len(bad):
        rep.add(
            "MESH-INVERTED",
            f"{len(bad)} cells with volume ≤ 0 or Jacobian ≤ 0 (first ids {bad[:5].tolist()})",
            name,
        )
    rtol = volume_rtol or R.GEOM["volume_rtol"]
    rep.stats["bodies"] = {}
    for b, cid in bodies.items():
        sub = mesh.extract_cells(cid)
        v = float(vols[cid].sum())
        info = dict(cells=len(cid), volume=round(v, 6))
        ev = expect_volume.get(b) if isinstance(expect_volume, dict) else expect_volume
        if ev is not None and abs(v - ev) > rtol * abs(ev):
            rep.add(
                "MESH-VOLUME",
                f"volume {v:.6g} vs expected {ev:.6g} ({(v / ev - 1) * 100:+.3f} %, tol ±{rtol * 100:g} %)",
                f"body {b}",
            )
        if vol3d:
            surf = (
                sub.extract_surface(algorithm="dataset_surface").triangulate().clean()
            )
            nb = surf.extract_feature_edges(
                boundary_edges=True,
                feature_edges=False,
                manifold_edges=False,
                non_manifold_edges=False,
            ).n_cells
            if nb:
                rep.add(
                    "MESH-OPEN",
                    f"outer surface has {nb} boundary edges (gap / unmatched faces)",
                    f"body {b}",
                )
            g = _genus(surf)
            info["genus"] = [c["genus"] for c in g]
            eg = expect_genus.get(b) if isinstance(expect_genus, dict) else expect_genus
            if eg is not None and not nb:
                outer = max(g, key=lambda c: c["area"])
                if outer["genus"] != eg:
                    rep.add(
                        "MESH-GENUS",
                        f"outer surface genus {outer['genus']:g} (expected {eg}): "
                        f"{'a through-hole/bore that should not be there' if outer['genus'] > eg else 'a hole/bore is missing'}"
                        f"{' — cell types ' + ', '.join(tnames) if outer['genus'] > eg else ''}",
                        f"body {b}",
                    )
            ref = reference.get(b) if isinstance(reference, dict) else reference
            if ref is not None and contour_tol is not None:
                if not isinstance(ref, pv.DataSet):  # build123d shape
                    ref = to_polydata(ref)
                d1 = np.abs(
                    np.asarray(surf.compute_implicit_distance(ref)["implicit_distance"])
                )
                rs = (
                    ref.extract_surface(algorithm="dataset_surface")
                    if not isinstance(ref, pv.PolyData)
                    else ref
                )
                d2 = np.abs(
                    np.asarray(rs.compute_implicit_distance(surf)["implicit_distance"])
                )
                dmax, drms = (
                    max(d1.max(), d2.max()),
                    float(np.sqrt(np.mean(np.r_[d1, d2] ** 2))),
                )
                info.update(
                    contour_max=round(float(dmax), 5), contour_rms=round(drms, 5)
                )
                if dmax > contour_tol:
                    rep.add(
                        "MESH-CONTOUR",
                        f"surface deviates up to {dmax:.4f} mm from the reference (rms {drms:.4f}, tol {contour_tol:g})",
                        f"body {b}",
                    )
        rep.stats["bodies"][b] = info
    rep.stats["seconds"] = round(time.perf_counter() - t0, 2)
    return rep


# ---------------- scene boxes ----------------
def check_boxes(boxes, container, tol=None, name="scene"):
    """boxes: {name: (x0, y0, z0, x1, y1, z1)}; container: one box for all, or {name: box}. → GEOM-ENVELOPE for every box outside."""
    tol = R.GEOM["envelope_tol_mm"] if tol is None else tol
    rep = Report("geom", name)
    for n, b in boxes.items():
        c = np.asarray(
            container[n] if isinstance(container, dict) else container, float
        )
        b = np.asarray(b, float)
        out = np.r_[c[:3] - b[:3], b[3:] - c[3:]]
        if out.max() > tol:
            k = int(np.argmax(out))
            rep.add(
                "GEOM-ENVELOPE",
                f"{n} extends {out.max():.4g} beyond its container in {'−+'[k >= 3]}{'xyz'[k % 3]} "
                f"(box {np.round(b, 4).tolist()}, container {np.round(c, 4).tolist()})",
                n,
            )
    rep.stats["boxes"] = len(boxes)
    return rep


def add_cli(sub):
    p = sub.add_parser(
        "geom", help="check a STEP assembly or a mesh file (vtu/vtk/msh via pyvista)"
    )
    p.add_argument("file")
    p.add_argument("--envelope")
    p.add_argument("--genus", type=int)
    p.add_argument("--body-key")
    p.add_argument("--clearance", type=float)
    p.add_argument("--summary", action="store_true")

    def run(a):
        f = a.file
        if f.lower().endswith((".step", ".stp")):
            from build123d import import_step

            shp = import_step(f)
            solids = list(shp.solids()) if hasattr(shp, "solids") else [shp]
            parts = [
                (getattr(s, "label", "") or f"solid{i}", s)
                for i, s in enumerate(solids)
            ]
            env = [float(x) for x in a.envelope.split(",")] if a.envelope else None
            rep = check_assembly(parts, envelope=env, clearance=a.clearance, name=f)
            if a.summary:
                print(summary(parts))
        else:
            rep = check_mesh(f, body_key=a.body_key, expect_genus=a.genus, name=f)
            print(
                f"cell types: {rep.stats.get('cell_types')}; bodies: {rep.stats.get('bodies')}"
            )
        print(rep.text())
        return 1 if rep.errors else 0

    p.set_defaults(func=run)
