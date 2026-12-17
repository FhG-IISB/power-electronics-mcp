"""Layered prism mesh for PCB / busbar stacks → Elmer mesh directory (wedges 706), no ElmerGrid needed.

Idea (same as power_electronics_mcp.modules.magnetics.rev3d, which proved prisms ≫ free tets for thin conductors): a 2D triangle mesh of the
xy footprint (all box outlines embedded, refined at outlines) is extruded through z levels (every box face is a level,
each interval split into graded sub-layers). Each prism gets the body of the LAST box (priority = list order)
containing its centroid, else the background body ("air").

Boundaries written:
  - domain faces, split by adjacent body:  "<side>:<body>"  with side ∈ xmin,xmax,ymin,ymax,zmin,zmax
  - interfaces between bodies on request:  interfaces=[("cu_top", "air"), ...] → "cu_top|air"
Units: whatever the boxes are given in (use m with Coordinate Scaling 1, or mm with Coordinate Scaling 0.001).

    from power_electronics_mcp.modules.layout.stackmesh import Box, build
    boxes = [Box("top", 0, 20, -2.5, 2.5, 0.1, 0.17), ...]
    info = build(boxes, domain=(xmin, xmax, ymin, ymax, zmin, zmax), mdir="m", h_edge=0.05, h_max=3.0, dz_max={...})
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Box:
    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float
    h: float | None = None  # local xy mesh size at this box's outline (default h_edge)
    nz: int | None = None  # sub-layers across this box's z range (default from dz_max)
    h_in: float | None = (
        None  # max xy mesh size INSIDE the box (keeps prism aspect h/dz bounded in thin planes)
    )


def _xy_mesh(boxes, dom, h_edge, h_max, grow, threads=1):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        # threads > 1 makes the 2D mesh NON-deterministic (same input → 579 510 vs 581 014 nodes);
        # 1 thread is deterministic and the xy mesh takes only seconds → default 1 (resumable runs need the identical mesh)
        gmsh.option.setNumber("General.NumThreads", threads)
        o = gmsh.model.occ
        X0, X1, Y0, Y1 = dom[:4]
        base = o.addRectangle(X0, Y0, 0, X1 - X0, Y1 - Y0)
        rects = []
        for b in boxes:
            x0, x1 = max(b.x0, X0), min(b.x1, X1)
            y0, y1 = max(b.y0, Y0), min(b.y1, Y1)
            if x1 - x0 > 0 and y1 - y0 > 0:
                rects.append((2, o.addRectangle(x0, y0, 0, x1 - x0, y1 - y0)))
        if rects:
            o.fragment([(2, base)], rects)
        o.synchronize()
        # size field: distance to every box outline, per-box size
        f = gmsh.model.mesh.field
        fields = []
        curves_all = [c for _, c in gmsh.model.getEntities(1)]
        hs = sorted({b.h or h_edge for b in boxes}) or [h_edge]
        # curve end points from the boundary vertices (exact) — OCC bounding boxes are padded (a known gmsh pitfall)
        ends = {}
        for c in curves_all:
            pts = gmsh.model.getBoundary([(1, c)], oriented=False)
            xy = [gmsh.model.getValue(0, abs(pt), []) for _, pt in pts]
            ends[c] = (
                min(p[0] for p in xy),
                min(p[1] for p in xy),
                max(p[0] for p in xy),
                max(p[1] for p in xy),
            )
        tol = 1e-9 * max(1.0, abs(X1 - X0))
        for k, hk in enumerate(hs):
            cs = []
            for c in curves_all:
                ex0, ey0, ex1, ey1 = ends[c]
                for b in boxes:
                    if (b.h or h_edge) != hk:
                        continue
                    onx = (abs(ex0 - b.x0) < tol or abs(ex0 - b.x1) < tol) and abs(
                        ex1 - ex0
                    ) < tol
                    ony = (abs(ey0 - b.y0) < tol or abs(ey0 - b.y1) < tol) and abs(
                        ey1 - ey0
                    ) < tol
                    inx = ex0 >= b.x0 - tol and ex1 <= b.x1 + tol
                    iny = ey0 >= b.y0 - tol and ey1 <= b.y1 + tol
                    if (onx and iny) or (ony and inx):
                        cs.append(c)
                        break
            if not cs:
                continue
            d = f.add("Distance")
            f.setNumbers(d, "CurvesList", cs)
            f.setNumber(d, "Sampling", 200)
            t = f.add("Threshold")
            f.setNumber(t, "InField", d)
            f.setNumber(t, "SizeMin", hk)
            f.setNumber(t, "SizeMax", h_max)
            f.setNumber(t, "DistMin", hk)
            f.setNumber(t, "DistMax", hk + (h_max - hk) * grow)
            fields.append(t)
        for b in boxes:
            if b.h_in:
                bf = f.add("Box")
                f.setNumber(bf, "VIn", b.h_in)
                f.setNumber(bf, "VOut", h_max)
                for k, v in (
                    ("XMin", b.x0),
                    ("XMax", b.x1),
                    ("YMin", b.y0),
                    ("YMax", b.y1),
                    ("ZMin", -1.0),
                    ("ZMax", 1.0),
                ):
                    f.setNumber(bf, k, v)
                fields.append(bf)
        if fields:
            mn = f.add("Min")
            f.setNumbers(mn, "FieldsList", fields)
            f.setAsBackgroundMesh(mn)
        for k in [
            "Mesh.MeshSizeExtendFromBoundary",
            "Mesh.MeshSizeFromPoints",
            "Mesh.MeshSizeFromCurvature",
        ]:
            gmsh.option.setNumber(k, 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        P = xyz.reshape(-1, 3)[:, :2]
        idx = {int(t): i for i, t in enumerate(tags)}
        tris = []
        for s in gmsh.model.getEntities(2):
            et, _, nt = gmsh.model.mesh.getElements(2, s[1])
            for e, n in zip(et, nt):
                if e == 2:
                    tris.append(np.vectorize(idx.get)(n.reshape(-1, 3).astype(int)))
        T = np.vstack(tris)
    finally:
        gmsh.finalize()
    # drop unused nodes
    used = np.unique(T)
    remap = -np.ones(len(P), int)
    remap[used] = np.arange(len(used))
    return P[used], remap[T]


def _z_levels(boxes, dom, dz_max, dz_min_air, grow_air):
    Z0, Z1 = dom[4], dom[5]
    zs = sorted({Z0, Z1, *[min(max(z, Z0), Z1) for b in boxes for z in (b.z0, b.z1)]})
    zb = [b for b in boxes]
    lv = [zs[0]]
    occupied_lo = min(b.z0 for b in boxes)
    occupied_hi = max(b.z1 for b in boxes)
    for a, c in zip(zs[:-1], zs[1:]):
        dz = c - a
        if (
            c <= occupied_lo + 1e-15 or a >= occupied_hi - 1e-15
        ):  # air above/below the stack: geometric grading
            n, s, h = [], 0.0, dz_min_air
            pts = []
            while s + h < dz:
                s += h
                pts.append(s)
                h *= grow_air
            if pts and dz - pts[-1] < 0.5 * h / grow_air:
                pts.pop()
            rel = np.array(pts)
            if a >= occupied_hi - 1e-15:
                seq = a + rel
            else:
                seq = c - rel[::-1]
            lv += [*seq.tolist(), c] if a >= occupied_hi - 1e-15 else [*seq.tolist(), c]
            continue
        nz = None
        for b in zb:
            if b.nz and b.z0 <= a + 1e-15 and b.z1 >= c - 1e-15:
                nz = max(nz or 0, int(np.ceil(b.nz * dz / (b.z1 - b.z0))))
        if nz is None:
            nz = max(1, int(np.ceil(dz / dz_max)))
        lv += [a + dz * (i + 1) / nz for i in range(nz)]
    lv = np.array(sorted(set(np.round(lv, 15))))
    return lv


def build(
    boxes: list[Box],
    domain,
    mdir,
    h_edge: float,
    h_max: float,
    dz_max: float,
    dz_min_air: float | None = None,
    grow_air: float = 1.5,
    grow_xy: float = 0.5,
    background: str = "air",
    interfaces=(),
    threads: int = 1,
    holes=(),
) -> dict:
    """Write an Elmer mesh dir; returns info dict (bodies → id, boundaries → id, counts). See module doc."""
    mdir = Path(mdir)
    mdir.mkdir(parents=True, exist_ok=True)
    for fn in (
        "mesh.header",
        "mesh.nodes",
        "mesh.elements",
        "mesh.boundary",
        "mesh.names",
    ):
        (mdir / fn).unlink(missing_ok=True)
    P, T = _xy_mesh(boxes, domain, h_edge, h_max, grow_xy, threads)
    zl = _z_levels(boxes, domain, dz_max, dz_min_air or dz_max, grow_air)
    n2, ne2, nl = len(P), len(T), len(zl) - 1
    # body labels per (layer, triangle)
    cx, cy = P[T, 0].mean(1), P[T, 1].mean(1)
    zc = 0.5 * (zl[:-1] + zl[1:])
    names = [background] + [b.name for b in boxes if b.name != background]
    names = list(dict.fromkeys(names))
    bid_of = {n: i + 1 for i, n in enumerate(names)}
    lab = np.full((nl, ne2), bid_of[background], int)
    for b in boxes:
        inxy = (cx > b.x0) & (cx < b.x1) & (cy > b.y0) & (cy < b.y1)
        inz = (zc > b.z0) & (zc < b.z1)
        lab[np.ix_(inz, inxy)] = bid_of[b.name]
    # holes: bodies removed from the mesh (cavity); their faces to kept bodies become ONE-parent boundaries "<kept>|<hole>"
    # (Elmer WhitneyAV: potential Dirichlet on two-parent interior interfaces drives no current — a known Elmer pitfall)
    hid = {bid_of[h] for h in holes}
    keep = ~np.isin(lab, list(hid)) if hid else np.ones_like(lab, bool)
    enew = np.zeros((nl, ne2), int)
    enew[keep] = np.arange(1, int(keep.sum()) + 1)
    used = np.zeros(n2 * (nl + 1) + 1, bool)
    for j in range(nl):
        kk = keep[j]
        for c in (0, 1, 2):
            used[T[kk, c] + 1 + j * n2] = True
            used[T[kk, c] + 1 + (j + 1) * n2] = True
    nmap = np.zeros(len(used), int)
    nmap[used] = np.arange(1, int(used.sum()) + 1)
    nid = lambda i, j: nmap[
        i + 1 + j * n2
    ]  # (renumbered) node id of 2D node i on level j
    # nodes
    with open(mdir / "mesh.nodes", "w") as fh:
        for j, z in enumerate(zl):
            g = np.arange(n2) + 1 + j * n2
            u = used[g]
            X = np.c_[
                nmap[g[u]],
                -np.ones(int(u.sum()), int),
                P[u, 0],
                P[u, 1],
                np.full(int(u.sum()), z),
            ]
            np.savetxt(fh, X, fmt="%d %d %.15g %.15g %.15g")
    eid = lambda k, j: enew[j, k]
    with open(mdir / "mesh.elements", "w") as fh:
        for j in range(nl):
            kk = keep[j]
            Tk = T[kk]
            X = np.c_[
                enew[j, kk],
                lab[j, kk],
                np.full(int(kk.sum()), 706),
                nid(Tk[:, 0], j),
                nid(Tk[:, 1], j),
                nid(Tk[:, 2], j),
                nid(Tk[:, 0], j + 1),
                nid(Tk[:, 1], j + 1),
                nid(Tk[:, 2], j + 1),
            ]
            np.savetxt(fh, X, fmt="%d")
    inv = {v: k for k, v in bid_of.items()}
    # 2D edge adjacency
    edges = {}
    for k, tri in enumerate(T):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.setdefault((min(a, b), max(a, b)), []).append(k)
    X0, X1, Y0, Y1 = domain[:4]
    tol = 1e-9 * max(1.0, X1 - X0)
    bnames: dict[str, int] = {}
    rows = []
    cnt = {"303": 0, "404": 0}

    def bc(name):
        if name not in bnames:
            bnames[name] = len(bnames) + 1
        return bnames[name]

    want = {tuple(sorted((bid_of[a], bid_of[b]))): f"{a}|{b}" for a, b in interfaces}
    for h in hid:  # every kept|hole face is written
        for n, i in bid_of.items():
            if i not in hid:
                want.setdefault(tuple(sorted((i, h))), f"{n}|{inv[h]}")
    # horizontal faces: domain bottom/top and inter-layer interfaces
    for j in (0, nl):
        side = "zmin" if j == 0 else "zmax"
        lj = 0 if j == 0 else nl - 1
        for k, tri in enumerate(T):
            if keep[lj, k]:
                rows.append(
                    (
                        bc(f"{side}:{inv[lab[lj, k]]}"),
                        eid(k, lj),
                        0,
                        303,
                        nid(tri[0], j),
                        nid(tri[1], j),
                        nid(tri[2], j),
                    )
                )
    if want:
        for j in range(1, nl):
            a, b = lab[j - 1], lab[j]
            for k in np.where(a != b)[0]:
                key = tuple(sorted((a[k], b[k])))
                if key in want:
                    tri = T[k]
                    p1, p2 = eid(k, j - 1), eid(k, j)
                    rows.append(
                        (
                            bc(want[key]),
                            p1 or p2,
                            p2 if p1 else 0,
                            303,
                            nid(tri[0], j),
                            nid(tri[1], j),
                            nid(tri[2], j),
                        )
                    )
    # vertical faces
    for (a, b), ks in edges.items():
        if len(ks) == 1:
            k = ks[0]
            xa, ya = P[a]
            xb, yb = P[b]
            if abs(xa - X0) < tol and abs(xb - X0) < tol:
                side = "xmin"
            elif abs(xa - X1) < tol and abs(xb - X1) < tol:
                side = "xmax"
            elif abs(ya - Y0) < tol and abs(yb - Y0) < tol:
                side = "ymin"
            else:
                side = "ymax"
            for j in range(nl):
                if keep[j, k]:
                    rows.append(
                        (
                            bc(f"{side}:{inv[lab[j, k]]}"),
                            eid(k, j),
                            0,
                            404,
                            nid(a, j),
                            nid(b, j),
                            nid(b, j + 1),
                            nid(a, j + 1),
                        )
                    )
        elif want:
            k1, k2 = ks
            for j in range(nl):
                key = tuple(sorted((lab[j, k1], lab[j, k2])))
                if lab[j, k1] != lab[j, k2] and key in want:
                    p1, p2 = eid(k1, j), eid(k2, j)
                    rows.append(
                        (
                            bc(want[key]),
                            p1 or p2,
                            p2 if p1 else 0,
                            404,
                            nid(a, j),
                            nid(b, j),
                            nid(b, j + 1),
                            nid(a, j + 1),
                        )
                    )
    with open(mdir / "mesh.boundary", "w") as fh:
        for i, r in enumerate(rows, 1):
            fh.write(
                f"{i} {r[0]} {r[1]} {r[2]} {r[3]} "
                + " ".join(str(int(v)) for v in r[4:])
                + "\n"
            )
            cnt[str(r[3])] += 1
    nn, ne = int(used.sum()), int(keep.sum())
    et = [(706, ne)] + [(int(t), n) for t, n in cnt.items() if n]
    (mdir / "mesh.header").write_text(
        f"{nn} {ne} {len(rows)}\n{len(et)}\n" + "".join(f"{t} {n}\n" for t, n in et)
    )
    lines = ["! ----- names for bodies -----"] + [
        f"$ {n} = {i}" for n, i in bid_of.items()
    ]
    lines += ["! ----- names for boundaries -----"] + [
        f"$ {n} = {i}" for n, i in bnames.items()
    ]
    (mdir / "mesh.names").write_text("\n".join(lines) + "\n")
    used_bodies = {inv[v]: int((lab == v).sum()) for v in np.unique(lab)}
    for b in boxes:
        if b.name not in used_bodies:
            raise ValueError(
                f"box {b.name} got no prisms (thinner than a layer or outside the domain?)"
            )
    info = dict(
        nodes=int(nn),
        prisms=int(ne),
        tri2d=int(ne2),
        layers=int(nl),
        bodies=bid_of,
        boundaries=bnames,
        prisms_per_body=used_bodies,
        z_levels=zl.tolist(),
    )
    (mdir / "stackmesh.json").write_text(json.dumps(info, indent=1))
    return info
