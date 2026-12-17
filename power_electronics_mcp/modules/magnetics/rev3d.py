"""3D magnetostatics of (nearly) axisymmetric magnetics on a REVOLVED prism mesh — quarter model (φ 0…90°, full height), Elmer WhitneyAV.

The P1 meridian mesh (gmsh) has zones: 'post' (always core), 'pz' (plate zones |z| > D) and 'lz' (outer-leg zone) which are assigned per prism
from its centroid (x, y) with an outline test (core if inside, else air) — e.g. power_electronics_mcp.modules.magnetics.cores.PQCore.plate()/leg() — plus conductor
regions (Disk turns or Rect blocks) with azimuthal current density (jfix, MATC −J y/r, J x/r) and air.
BCs: φ = 0 and φ = 90° planes and outer boundary: n×A = 0 (B in the meridian plane is tangential to the φ planes); axis: none (mesh to r = 0,
pyramids/tetrahedra at the axis). Valid for parts with x = 0 / y = 0 mirror symmetry (PQ, pot, ETD with round leg …).
Results: W (full model), L_sc = 2W/I², ∫|H|² per conductor, core nodal quadrature (r, z, φ, w, |B|). Wedges only in the post-processing
(axis pyramids/tets carry < 0.1 % of the volume). Verification: same meridian mesh, axisymmetric relabel ↔ power_electronics_mcp.modules.magnetics.axi2d P1.
Best practices (Elmer MGDynamics, revolved-prism relabel): BiCGStabl(4) without preconditioner; jfix BiCGStab without preconditioner;
φ layers ~30 per 90° (≤ 0.1 %); in-plane resolution matters more than φ layers.
"""

from __future__ import annotations

import glob
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from power_electronics_mcp.engine.magnetics.backends.axi2d import (
    MU0,
    Disk,
    Rect,
    _area,
    _bbox,
    _shapes,
)

SIF = """Header
  Mesh DB "." "m"
End
Simulation
  Coordinate System = Cartesian 3D
  Simulation Type = Steady
  Steady State Max Iterations = 1
  Output Intervals = 1
End
Constants
  Permeability of Vacuum = Real {mu0}
End
{bodies}
Equation 1
  Active Solvers(2) = 1 2
End
Material 1
  Relative Permeability = Real {mur}
End
Material 2
  Relative Permeability = Real 1
End
{forces}
Solver 1
  Equation = MGDynamics
  Procedure = "MagnetoDynamics" "WhitneyAVSolver"
  Fix Input Current Density = True
  jfix: Linear System Solver = Iterative
  jfix: Linear System Iterative Method = BiCGStab
  jfix: Linear System Preconditioning = None
  jfix: Linear System Convergence Tolerance = 1e-10
  jfix: Linear System Max Iterations = 5000
  Linear System Solver = Iterative
  Linear System Iterative Method = BiCGStabl
  BiCGStabl Polynomial Degree = 4
  Linear System Preconditioning = None
  Linear System Max Iterations = 8000
  Linear System Convergence Tolerance = {tol}
  Linear System Residual Output = 200
  Linear System Abort Not Converged = False
End
Solver 2
  Equation = MGDynamicsCalc
  Procedure = "MagnetoDynamics" "MagnetoDynamicsCalcFields"
  Potential Variable = String "AV"
  Calculate Elemental Fields = True
  Calculate Nodal Fields = False
  Calculate Magnetic Field Strength = False
  Calculate Current Density = False
  Linear System Solver = Iterative
  Linear System Iterative Method = CG
  Linear System Preconditioning = ILU0
  Linear System Convergence Tolerance = 1e-9
  Linear System Max Iterations = 3000
End
Solver 3
  Exec Solver = After all
  Equation = Result output
  Procedure = "ResultOutputSolve" "ResultOutputSolver"
  Output File Name = {out}
  Vtu Format = Logical True
  Single Precision = Logical False
  Save Geometry Ids = Logical True
  Discontinuous Bodies = Logical True
  Save Bulk Only = Logical True
End
Boundary Condition 1
  Target Boundaries(2) = 1 2
  AV {{e}} = Real 0
End
"""


@dataclass
class RevModel:
    post: Rect  # always core (r ≤ r_post)
    plate_zones: list[Rect]  # outline-tested (plate)
    leg_zone: Rect  # outline-tested (outer legs)
    conductors: dict[str, object]  # name → Rect | Disk | list
    mu_r: float
    plate_inside: Callable  # (x, y) arrays (Q1, ≥ 0) → bool
    leg_inside: Callable
    nphi: int = 30
    R_air: float | None = None
    h_core: float = 1.0e-3
    h_cond: float = 0.4e-3
    h_air: float = 8e-3
    tol: float = 1e-8
    meta: dict = field(default_factory=dict)

    # ---------- meridian mesh ----------
    def _mesh2d(self, path: Path):
        import gmsh

        if gmsh.isInitialized():
            gmsh.finalize()
        gmsh.initialize(readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 8)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.model.add("mer")
        occ = gmsh.model.occ
        zones = self._zones()
        rmax = max(z.r1 for _, z in zones)
        zmax = max(max(abs(z.z0), abs(z.z1)) for _, z in zones)
        R = self.R_air or 4 * max(rmax, zmax)
        dom = occ.addRectangle(0, -R, 0, R, 2 * R)
        zt = [
            (2, occ.addRectangle(z.r0, z.z0, 0, z.r1 - z.r0, z.z1 - z.z0))
            for _, z in zones
        ]
        ct, owner = [], []
        for n, c in self.conductors.items():
            for x in _shapes(c):
                ct.append(
                    (
                        2,
                        occ.addDisk(x.r, x.z, 0, x.radius, x.radius)
                        if isinstance(x, Disk)
                        else occ.addRectangle(x.r0, x.z0, 0, x.r1 - x.r0, x.z1 - x.z0),
                    )
                )
                owner.append(n)
        _, m = occ.fragment([(2, dom)], zt + ct)
        occ.synchronize()
        groups = {}
        for i, (nm, _) in enumerate(zones):
            groups.setdefault(nm, []).extend(t for _, t in m[1 + i])
        cstart = 1 + len(zones)
        for i, n in enumerate(owner):
            groups.setdefault(f"c_{n}", []).extend(t for _, t in m[cstart + i])
        cond = {t for k, v in groups.items() if k.startswith("c_") for t in v}
        for k in {nm for nm, _ in zones}:  # conductors win over zones
            groups[k] = [t for t in groups[k] if t not in cond]
        used = {t for v in groups.values() for t in v}
        groups["air"] = [t for _, t in gmsh.model.getEntities(2) if t not in used]
        pid = {}
        for i, (k, v) in enumerate(groups.items(), 1):
            assert v, f"empty region {k}"
            gmsh.model.addPhysicalGroup(2, sorted(set(v)), i, k)
            pid[k] = i
        outer = []
        for _, t in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, t)
            if (abs(x0 - R) < 1e-6 and abs(x1 - R) < 1e-6) or (
                abs(abs(y0) - R) < 1e-6 and abs(y0 - y1) < 1e-6
            ):
                outer.append(t)
        assert outer, "outer boundary not found"
        gmsh.model.addPhysicalGroup(1, outer, 1, "outer")
        self._structure(gmsh, groups)  # hook: transfinite zones (body-fitted builders)
        f = gmsh.model.mesh.field
        ids = []
        boxes = [(z, self.h_core) for _, z in zones] + [
            (_bbox(c), self.h_cond) for c in self.conductors.values()
        ]
        for k, (b, h) in enumerate(boxes, 1):
            f.add("Box", k)
            for key, v in dict(
                VIn=h,
                VOut=self.h_air,
                XMin=b.r0,
                XMax=b.r1,
                YMin=b.z0,
                YMax=b.z1,
                Thickness=2 * h,
            ).items():
                f.setNumber(k, key, v)
            ids.append(k)
        f.add("Min", 99)
        f.setNumbers(99, "FieldsList", ids)
        f.setAsBackgroundMesh(99)
        for k in (
            "Mesh.MeshSizeExtendFromBoundary",
            "Mesh.MeshSizeFromPoints",
            "Mesh.MeshSizeFromCurvature",
        ):
            gmsh.option.setNumber(k, 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
        gmsh.finalize()

    # ---------- hooks (overridden by body-fitted builders, e.g. power_electronics_mcp.modules.magnetics.pq_rev3d) ----------
    def _zones(self):
        return (
            [("post", self.post)]
            + [("pz", z) for z in self.plate_zones]
            + [("lz", self.leg_zone)]
        )

    def _structure(self, gmsh, groups):
        pass

    def _phi(self):
        return np.linspace(0, np.pi / 2, self.nphi + 1)

    def _after_write(self, mdir: Path, msh: Path, phi) -> dict:
        return {}

    def relabel(self, names, rc, zc, phi, axisym=False):
        """Zone → core/air per triangle for one φ layer (centroid in Q1)."""
        out = names.copy()
        out[names == "post"] = "core"
        x, y = rc * np.cos(phi), rc * np.sin(phi)
        for z, fn in (("pz", self.plate_inside), ("lz", self.leg_inside)):
            m = names == z
            if axisym:  # verification: zone fully core (axisymmetric surrogate)
                out[m] = "core"
            elif m.any():
                out[m] = np.where(fn(x[m], y[m]), "core", "air")
        return out

    # ---------- revolve + write Elmer mesh ----------
    def _write_mesh(self, msh: Path, mdir: Path, axisym=False):
        import meshio

        m = meshio.read(msh)
        P = m.points[:, :2]
        tri = [
            (c.data, t)
            for c, t in zip(m.cells, m.cell_data["gmsh:physical"])
            if c.type == "triangle"
        ]
        lin = [
            (c.data, t)
            for c, t in zip(m.cells, m.cell_data["gmsh:physical"])
            if c.type == "line"
        ]
        T = np.vstack([c for c, _ in tri])
        Tp = np.concatenate([t for _, t in tri])
        E = np.vstack([c for c, _ in lin])
        Ep = np.concatenate([t for _, t in lin])
        names = {v[0]: k for k, v in m.field_data.items() if v[1] == 2}
        phi = np.asarray(self._phi(), float)
        np_, ne2 = len(P), len(T)
        nphi = len(phi) - 1
        nm2 = np.array([names[p] for p in Tp], dtype=object)
        rc = P[T, 0].mean(axis=1)
        zc = P[T, 1].mean(axis=1)
        lay = [
            self.relabel(nm2, rc, zc, 0.5 * (phi[j] + phi[j + 1]), axisym)
            for j in range(nphi)
        ]
        order = ["core", "air"] + sorted({n for l in lay for n in l} - {"core", "air"})
        bid_of = {n: i + 1 for i, n in enumerate(order)}
        mdir.mkdir(parents=True, exist_ok=True)
        on_ax = P[:, 0] < 1e-12
        with open(mdir / "mesh.nodes", "w") as fh:
            for j, ph in enumerate(phi):
                keep = np.ones(np_, bool) if j == 0 else ~on_ax
                X = np.c_[
                    np.arange(1, np_ + 1) + j * np_,
                    -np.ones(np_, int),
                    P[:, 0] * np.cos(ph),
                    P[:, 0] * np.sin(ph),
                    P[:, 1],
                ][keep]
                np.savetxt(fh, X, fmt="%d %d %.15g %.15g %.15g")
        nid = lambda i, j: np.where(
            on_ax[np.asarray(i)], np.asarray(i) + 1, np.asarray(i) + 1 + j * np_
        )
        ntype = {706: 0, 605: 0, 504: 0}
        nax = on_ax[T].sum(1)
        with open(mdir / "mesh.elements", "w") as fh:
            for j in range(nphi):
                ids = np.arange(ne2) + 1 + j * ne2
                bids = np.array([bid_of[n] for n in lay[j]])
                w = nax == 0
                X = np.c_[
                    ids[w],
                    bids[w],
                    np.full(w.sum(), 706),
                    nid(T[w, 0], j),
                    nid(T[w, 1], j),
                    nid(T[w, 2], j),
                    nid(T[w, 0], j + 1),
                    nid(T[w, 1], j + 1),
                    nid(T[w, 2], j + 1),
                ]
                np.savetxt(fh, X, fmt="%d")
                ntype[706] += int(w.sum())
                for k in np.where(nax > 0)[0]:
                    t = T[k]
                    ax = [v for v in t if on_ax[v]]
                    off = [v for v in t if not on_ax[v]]
                    if len(ax) == 1:
                        b, c = off
                        nodes = [
                            int(nid(b, j)),
                            int(nid(c, j)),
                            int(nid(c, j + 1)),
                            int(nid(b, j + 1)),
                            int(ax[0] + 1),
                        ]
                        et = 605
                    else:
                        nodes = [
                            int(ax[0] + 1),
                            int(ax[1] + 1),
                            int(nid(off[0], j)),
                            int(nid(off[0], j + 1)),
                        ]
                        et = 504
                    fh.write(
                        f"{ids[k]} {bids[k]} {et} " + " ".join(map(str, nodes)) + "\n"
                    )
                    ntype[et] += 1
        edge_tri = {}
        for k, (a, b, c) in enumerate(T):
            for e in ((a, b), (b, c), (c, a)):
                edge_tri.setdefault(tuple(sorted(e)), k)
        rows, bid = [], 0
        for j, side in ((0, 0), (nphi, nphi - 1)):  # φ planes → boundary 1 (sym)
            for k, (a, b, c) in enumerate(T):
                bid += 1
                rows.append(
                    f"{bid} 1 {k + 1 + side * ne2} 0 303 {nid(a, j)} {nid(b, j)} {nid(c, j)}"
                )
        n303 = 2 * ne2
        n404 = 0
        for (a, b), pid in zip(E, Ep):  # outer → boundary 2
            if on_ax[a] and on_ax[b]:
                continue
            k = edge_tri[tuple(sorted((a, b)))]
            for j in range(nphi):
                bid += 1
                if on_ax[a] or on_ax[b]:
                    q = a if on_ax[a] else b
                    o = b if on_ax[a] else a
                    rows.append(
                        f"{bid} 2 {k + 1 + j * ne2} 0 303 {q + 1} {int(nid(o, j))} {int(nid(o, j + 1))}"
                    )
                    n303 += 1
                else:
                    rows.append(
                        f"{bid} 2 {k + 1 + j * ne2} 0 404 {nid(a, j)} {nid(b, j)} {nid(b, j + 1)} {nid(a, j + 1)}"
                    )
                    n404 += 1
        (mdir / "mesh.boundary").write_text("\n".join(rows) + "\n")
        nn = np_ * (nphi + 1) - int(on_ax.sum()) * nphi
        et = (
            [(t, n) for t, n in ntype.items() if n]
            + [(303, n303)]
            + ([(404, n404)] if n404 else [])
        )
        (mdir / "mesh.header").write_text(
            f"{nn} {ne2 * nphi} {bid}\n{len(et)}\n"
            + "".join(f"{t} {n}\n" for t, n in et)
        )
        lines = ["! ----- names for bodies -----"] + [
            f"$ {n} = {i}" for n, i in bid_of.items()
        ]
        lines += ["! ----- names for boundaries -----", "$ sym = 1", "$ outer = 2"]
        (mdir / "mesh.names").write_text("\n".join(lines) + "\n")
        info = dict(
            nodes=int(nn), prisms=int(ne2 * nphi), tri2d=int(ne2), nphi=int(nphi)
        )
        info.update(self._after_write(mdir, msh, phi))
        return bid_of, info

    # ---------- run ----------
    def run_cases(
        self, workdir, cases: dict[str, dict[str, float]], ranks: int = 6
    ) -> dict:
        """Several excitations on ONE mesh (fields superposable point by point, e.g. per-winding fields for the viewer).
        cases: {name: {conductor: amp-turns}} → results m/res_<name>_*.vtu, summary_<name>.json, core_<name>.npz."""
        out = {}  # Elmer lower-cases SIF strings → file names lower case
        d = Path(workdir)
        have_mesh = (d / "mesh_info.json").exists() and (
            d / "m" / "mesh.header"
        ).exists()
        for k, (name, nis) in enumerate(cases.items()):
            sj = d / f"summary_{name.lower()}.json"
            if (
                have_mesh and sj.exists()
            ):  # resumable: finished case on the existing mesh
                out[name] = json.loads(sj.read_text())
                continue
            out[name] = self.run(
                workdir,
                nis,
                ranks=ranks,
                out=f"res_{name.lower()}",
                remesh=not have_mesh,
            )
            have_mesh = True
        return out

    def run(
        self,
        workdir,
        nis: dict[str, float],
        ranks: int = 6,
        axisym: bool = False,
        out: str = "res",
        remesh: bool = True,
    ) -> dict:
        """nis: {conductor: amp-turns}. Writes summary.json and core.npz into workdir (suffix _<case> if out != "res").
        remesh=False reuses the mesh of a previous run in workdir (same geometry required)."""
        import shutil

        from power_electronics_mcp.modules.solvers.elmer import partition, solve

        out = out.lower()  # Elmer lower-cases the Output File Name
        d = Path(workdir)
        d.mkdir(parents=True, exist_ok=True)
        if remesh or not (d / "m" / "mesh.header").exists():
            if (d / "m").exists():
                shutil.rmtree(d / "m")
            self._mesh2d(d / "mer.msh")
            bid_of, info = self._write_mesh(d / "mer.msh", d / "m", axisym)
            (d / "mesh_info.json").write_text(
                json.dumps(dict(bid_of=bid_of, info=info))
            )
            if ranks > 1:
                partition("m", ranks, cwd=d)
        else:
            mi = json.loads((d / "mesh_info.json").read_text())
            bid_of, info = mi["bid_of"], mi["info"]
        bodies, forces = [], []
        for nm, eid in sorted(bid_of.items(), key=lambda x: x[1]):
            bf = ""
            if nm.startswith("c_") and abs(nis.get(nm[2:], 0.0)) > 0:
                J = nis[nm[2:]] / _area(self.conductors[nm[2:]])
                k = len(forces) + 1
                forces.append(
                    f"Body Force {k}\n  Current Density 1 = Variable Coordinate 1, Coordinate 2\n"
                    f'    Real MATC "-({J!r})*tx(1)/sqrt(tx(0)^2+tx(1)^2)"\n'
                    f"  Current Density 2 = Variable Coordinate 1, Coordinate 2\n"
                    f'    Real MATC "({J!r})*tx(0)/sqrt(tx(0)^2+tx(1)^2)"\n  Current Density 3 = Real 0\nEnd'
                )
                bf = f"\n  Body Force = {k}"
            bodies.append(
                f"Body {eid}\n  Target Bodies(1) = {eid}\n  Equation = 1\n  Material = {1 if nm == 'core' else 2}{bf}\nEnd"
            )
        sif = "case.sif" if out == "res" else f"case_{out}.sif"
        (d / sif).write_text(
            SIF.format(
                mu0=MU0,
                mur=self.mu_r,
                bodies="\n".join(bodies),
                forces="\n".join(forces),
                tol=self.tol,
                out=out,
            )
        )
        import time

        t0 = time.time()
        solve(
            sif, ranks=ranks, cwd=d, log="run.log" if out == "res" else f"run_{out}.log"
        )
        t_solve = time.time() - t0
        res = self._post(d, bid_of, ranks, out)
        res.update(info, t_solve_s=round(t_solve, 1), axisym=axisym, **self.meta)
        (
            d / ("summary.json" if out == "res" else f"summary_{out[4:]}.json")
        ).write_text(json.dumps(res, indent=1))
        return res

    def _post(self, d: Path, bid_of: dict, ranks: int, stem: str = "res") -> dict:
        import meshio

        files = (
            sorted(glob.glob(str(d / "m" / f"{stem}_{ranks}np*_t*.vtu")))
            if ranks > 1
            else sorted(glob.glob(str(d / "m" / f"{stem}_t*.vtu")))
        )
        assert files, "no result files"
        inv = {v: k for k, v in bid_of.items()}
        V, B, X, G = [], [], [], []
        for fp in files:
            v = meshio.read(fp)
            keyB = [k for k in v.point_data if "magnetic flux density e" in k.lower()][
                0
            ]
            for blk, ids in zip(v.cells, v.cell_data["GeometryIds"]):
                if blk.type != "wedge":
                    continue
                p = [v.points[blk.data[:, i]] for i in range(6)]
                tv = lambda a, b, c, e: (
                    np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, e - a))) / 6
                )
                ve = (
                    tv(p[0], p[1], p[2], p[3])
                    + tv(p[1], p[2], p[3], p[4])
                    + tv(p[2], p[3], p[4], p[5])
                )
                V.append(np.repeat(ve / 6, 6))
                B.append(np.asarray(v.point_data[keyB])[blk.data].reshape(-1, 3))
                X.append(v.points[blk.data].reshape(-1, 3))
                G.append(np.repeat(np.asarray(ids), 6))
        V = np.concatenate(V)
        B = np.vstack(B)
        X = np.vstack(X)
        G = np.concatenate(G)
        names = np.array([inv.get(int(g), "?") for g in G]).astype(str)
        core = names == "core"
        mu = np.where(core, self.mu_r, 1.0) * MU0
        B2 = np.sum(B**2, axis=1)
        out = {
            "W": float(4 * 0.5 * np.sum(V * B2 / mu))
        }  # ×4: quarter model (full height)
        for nm in set(names):
            m = names == nm
            out[f"H2_{nm}"] = float(4 * np.sum(V[m] * B2[m] / mu[m] ** 2))
            out[f"V_{nm}"] = float(4 * V[m].sum())
        r = np.hypot(X[:, 0], X[:, 1])
        np.savez_compressed(
            d / ("core.npz" if stem == "res" else f"core_{stem[4:]}.npz"),
            r=r[core],
            z=X[core, 2],
            phi=np.arctan2(X[core, 1], X[core, 0]),
            w=4 * V[core],
            b=np.sqrt(B2[core]),
        )
        return out


def for_core(core, conductors, mu_r, **kw):
    """Builder for standard cores — the caller decides nothing about the mesh: PQ → body-fitted power_electronics_mcp.modules.magnetics.pq_rev3d (smooth
    drawing-true outline). Other core families: add a builder module and a branch here (staircase RevModel only as fallback)."""
    from power_electronics_mcp.modules.magnetics.cores import PQCore

    if isinstance(core, PQCore):
        from power_electronics_mcp.modules.magnetics.pq_rev3d import pq_model

        return pq_model(core, conductors, mu_r, **kw)
    raise NotImplementedError(
        f"no rev3d builder for {type(core).__name__} — write one (see pq_rev3d) instead of the staircase relabel"
    )
