"""2D axisymmetric magnetostatic Elmer model (A_φ, linear core) for inductors and transformers — generic, reusable.

Geometry = rectangles in the (r, z) half plane: core parts (one linear μ_r) and named conductor regions (homogenised windings,
uniform azimuthal current density = amp-turns / area). Several excitation cases on ONE mesh (e.g. short circuit P:+NI, S:−NI and
magnetising P only). Per case: field energy W (full model), ∫|B|²dV and ∫|H|²dV per region, core quadrature points (r, z, w, |B|).

    from power_electronics_mcp.engine.magnetics.backends.axi2d import Rect, AxiModel
    m = AxiModel(core=[Rect(0, 10e-3, -25e-3, 25e-3), ...], mu_r=1500, conductors={"P": Rect(...), "S": Rect(...)})
    res = m.run(workdir, {"sc": {"P": N*1.0, "S": -N*1.0}, "mag": {"P": N*1.0}})
    L_sc = 2 * res["sc"]["W"] / 1.0**2

Mesh sizes: round turns h_cond ≈ d/6 (≤ 0.05 % vs d/16), core/air coarse is fine.
Runs Elmer through power_electronics_mcp.modules.solvers.elmer (SIF check, lock, log scan). MagnetoDynamics2D axisymmetric with high μ_r → Direct/Banded (CG+ILU1 fails).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MU0 = 4e-7 * np.pi
ID_CORE, ID_AIR, ID_COND0 = 1, 2, 10


@dataclass(frozen=True)
class Rect:
    r0: float
    r1: float
    z0: float
    z1: float

    @property
    def area(self):
        return (self.r1 - self.r0) * (self.z1 - self.z0)

    @property
    def volume(self):
        return np.pi * (self.r1**2 - self.r0**2) * (self.z1 - self.z0)


@dataclass(frozen=True)
class Disk:
    """Round conductor (cross-section of one turn) centred at (r, z)."""

    r: float
    z: float
    radius: float

    @property
    def area(self):
        return np.pi * self.radius**2

    @property
    def r0(self):
        return self.r - self.radius

    @property
    def r1(self):
        return self.r + self.radius

    @property
    def z0(self):
        return self.z - self.radius

    @property
    def z1(self):
        return self.z + self.radius


def _shapes(c):
    return list(c) if isinstance(c, (list, tuple)) else [c]


def _area(c):
    return sum(x.area for x in _shapes(c))


SIF = """Header
  Mesh DB "." "m"
End
Simulation
  Coordinate System = Axi Symmetric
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
  Equation = MgDyn2D
  Procedure = "MagnetoDynamics2D" "MagnetoDynamics2D"
  Variable = Potential
  Linear System Solver = Direct
  Linear System Direct Method = Banded
End
Solver 2
  Exec Solver = After all
  Equation = Result output
  Procedure = "ResultOutputSolve" "ResultOutputSolver"
  Output File Name = {case}
  Vtu Format = Logical True
  Single Precision = Logical False
  Save Geometry Ids = Logical True
End
Boundary Condition 1
  Target Boundaries(1) = 1
  Potential = Real 0
End
"""


@dataclass
class AxiModel:
    core: list[Rect]
    mu_r: float
    conductors: dict[
        str, Rect | Disk | list
    ]  # a region may consist of several shapes (e.g. all turns of P)
    R_air: float | None = None  # default 4 × outer core radius
    h_core: float = 1.0e-3
    h_cond: float = 0.5e-3
    h_air: float = 8e-3
    order: int = 2
    refine: dict = field(
        default_factory=dict
    )  # {Rect: h} extra boxes (e.g. gaps between windings)

    def _mesh(self, path: Path):
        import gmsh

        rc = max(r.r1 for r in self.core)
        zc = max(abs(z) for r in self.core for z in (r.z0, r.z1))
        R = self.R_air or 4 * max(rc, zc)
        if gmsh.isInitialized():  # another library in this process (e.g. FEMMT) left gmsh open with its options → reset
            gmsh.finalize()
        gmsh.initialize(readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 8)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.model.add("axi")
        occ = gmsh.model.occ
        dom = occ.addRectangle(0, -R, 0, R, 2 * R)
        core = [
            (2, occ.addRectangle(c.r0, c.z0, 0, c.r1 - c.r0, c.z1 - c.z0))
            for c in self.core
        ]
        core = occ.fuse(core[:1], core[1:])[0] if len(core) > 1 else core
        names = list(self.conductors)
        cond, owner = [], []
        for n, c in self.conductors.items():
            for x in _shapes(c):
                cond.append(
                    (
                        2,
                        occ.addDisk(x.r, x.z, 0, x.radius, x.radius)
                        if isinstance(x, Disk)
                        else occ.addRectangle(x.r0, x.z0, 0, x.r1 - x.r0, x.z1 - x.z0),
                    )
                )
                owner.append(n)
        _, m = occ.fragment([(2, dom)], core + cond)
        occ.synchronize()
        core_t = [t for e in m[1 : 1 + len(core)] for _, t in e]
        cond_t = {n: [] for n in names}
        for i, n in enumerate(owner):
            cond_t[n] += [t for _, t in m[1 + len(core) + i]]
        used = set(core_t) | {t for v in cond_t.values() for t in v}
        air_t = [t for _, t in gmsh.model.getEntities(2) if t not in used]
        assert core_t and air_t and all(cond_t.values()), "region classification failed"
        gmsh.model.addPhysicalGroup(2, core_t, ID_CORE, "core")
        gmsh.model.addPhysicalGroup(2, air_t, ID_AIR, "air")
        for i, n in enumerate(names):
            gmsh.model.addPhysicalGroup(2, cond_t[n], ID_COND0 + i, f"c_{n}")
        outer = []
        for _, t in gmsh.model.getEntities(1):
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, t)
            if (abs(x0 - R) < 1e-6 and abs(x1 - R) < 1e-6) or (
                abs(abs(y0) - R) < 1e-6 and abs(y0 - y1) < 1e-6
            ):
                outer.append(t)
        assert outer, "outer boundary not found"
        gmsh.model.addPhysicalGroup(
            1, outer, 1, "outer"
        )  # axis r = 0: natural (A_φ formulation handles it)
        f = gmsh.model.mesh.field
        ids = []
        boxes = (
            [(c, self.h_core) for c in self.core]
            + [(_bbox(c), self.h_cond) for c in self.conductors.values()]
            + list(self.refine.items())
        )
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
        gmsh.option.setNumber("Mesh.ElementOrder", self.order)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
        n = len(gmsh.model.mesh.getNodes()[0])
        gmsh.finalize()
        return n

    def run(self, workdir, cases: dict[str, dict[str, float]]) -> dict:
        """cases: {case: {conductor: amp-turns}}. Returns {case: {...}, 'nodes': n}; writes summary.json and core_<case>.npz."""
        from power_electronics_mcp.modules.solvers.elmer import convert_mesh, solve

        d = Path(workdir)
        d.mkdir(parents=True, exist_ok=True)
        n = self._mesh(d / "axi.msh")
        convert_mesh("axi.msh", "m", cwd=d)
        bm = _body_map(d / "m")
        names = list(self.conductors)
        out = {"nodes": n}
        for case, nis in cases.items():
            bodies, forces = [], []
            for nm, eid in sorted(bm.items(), key=lambda x: x[1]):
                mat = 1 if nm == "core" else 2
                bf = ""
                if nm.startswith("c_") and abs(nis.get(nm[2:], 0.0)) > 0:
                    k = len(forces) + 1
                    J = nis[nm[2:]] / _area(self.conductors[nm[2:]])
                    forces.append(
                        f"Body Force {k}\n  Current Density = Real {J!r}\nEnd"
                    )
                    bf = f"\n  Body Force = {k}"
                bodies.append(
                    f"Body {eid}\n  Target Bodies(1) = {eid}\n  Equation = 1\n  Material = {mat}{bf}\nEnd"
                )
            (d / f"{case}.sif").write_text(
                SIF.format(
                    mu0=MU0,
                    mur=self.mu_r,
                    bodies="\n".join(bodies),
                    forces="\n".join(forces),
                    case=case,
                )
            )
            solve(f"{case}.sif", cwd=d, log=f"{case}.log")
            out[case] = self._post(d, case, bm, names)
        (d / "summary.json").write_text(json.dumps(out, indent=1))
        return out

    def _post(self, d: Path, case: str, bm: dict, names: list[str]) -> dict:
        import meshio

        v = meshio.read(sorted((d / "m").glob(f"{case}*.vtu"))[-1])
        P = v.points[:, :2]
        A = np.asarray(v.point_data["potential"]).reshape(-1)
        tri = [
            (b.data, ids)
            for b, ids in zip(v.cells, v.cell_data["GeometryIds"])
            if b.type in ("triangle6", "triangle")
        ]
        order = 2 if tri[0][0].shape[1] == 6 else 1
        conn = np.vstack([t for t, _ in tri])
        gid = np.concatenate([i for _, i in tri]).astype(int)
        q = _quad(P[conn], A[conn], order)
        q["gid"] = np.tile(gid, len(_GW))
        inv = {eid: nm for nm, eid in bm.items()}
        reg = np.array([inv.get(g, "?") for g in q["gid"]])
        mu = np.where(reg == "core", self.mu_r, 1.0) * MU0
        B2 = q["Br"] ** 2 + q["Bz"] ** 2
        res = {"W": float(0.5 * np.sum(q["w"] * B2 / mu))}
        for nm in ["core", "air"] + [f"c_{x}" for x in names]:
            m = reg == nm
            res[f"B2_{nm}"] = float(np.sum(q["w"][m] * B2[m]))
            res[f"H2_{nm}"] = float(np.sum(q["w"][m] * B2[m] / mu[m] ** 2))
            res[f"V_{nm}"] = float(np.sum(q["w"][m]))
        c = reg == "core"
        np.savez_compressed(
            d / f"core_{case}.npz",
            r=q["r"][c],
            z=q["z"][c],
            w=q["w"][c],
            b=np.sqrt(B2[c]),
        )
        return res


def _bbox(c) -> Rect:
    xs = _shapes(c)
    return Rect(
        min(x.r0 for x in xs),
        max(x.r1 for x in xs),
        min(x.z0 for x in xs),
        max(x.z1 for x in xs),
    )


def _body_map(mdir: Path) -> dict:
    out, cur = {}, None
    for line in (mdir / "mesh.names").read_text().splitlines():
        if line.startswith("!"):
            cur = (
                "bodies"
                if "bodies" in line
                else "boundaries"
                if "boundaries" in line
                else cur
            )
        elif line.startswith("$") and "=" in line and cur == "bodies":
            k, v = line[1:].split("=")
            out[k.strip()] = int(v)
    return out


_GA = np.array(
    [
        [0.445948490915965, 0.445948490915965],
        [0.445948490915965, 0.108103018168070],
        [0.108103018168070, 0.445948490915965],
        [0.091576213509771, 0.091576213509771],
        [0.091576213509771, 0.816847572980459],
        [0.816847572980459, 0.091576213509771],
    ]
)
_GW = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3) / 2


def _shape(xi, eta, order):
    if order == 1:
        return (
            np.array([1 - xi - eta, xi, eta]),
            np.array([-1.0, 1.0, 0.0]),
            np.array([-1.0, 0.0, 1.0]),
        )
    l1, l2, l3 = 1 - xi - eta, xi, eta
    N = np.array(
        [
            l1 * (2 * l1 - 1),
            l2 * (2 * l2 - 1),
            l3 * (2 * l3 - 1),
            4 * l1 * l2,
            4 * l2 * l3,
            4 * l3 * l1,
        ]
    )
    dxi = np.array([-(4 * l1 - 1), 4 * l2 - 1, 0, 4 * (l1 - l2), 4 * l3, -4 * l3])
    deta = np.array([-(4 * l1 - 1), 0, 4 * l3 - 1, -4 * l2, 4 * l2, 4 * (l1 - l3)])
    return N, dxi, deta


def _quad(X, Ae, order):
    """Quadrature points of all elements: r, z, w (= dV incl. 2πr), Br, Bz (B = curl(A_φ e_φ))."""
    out = {k: [] for k in ("r", "z", "w", "Br", "Bz")}
    for (xi, eta), wq in zip(_GA, _GW):
        N, dxi, deta = _shape(xi, eta, order)
        x = np.einsum("k,ekd->ed", N, X)
        J = np.stack(
            [np.einsum("k,ekd->ed", dxi, X), np.einsum("k,ekd->ed", deta, X)], axis=1
        )
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        a_xi, a_eta = Ae @ dxi, Ae @ deta
        dr = (J[:, 1, 1] * a_xi - J[:, 0, 1] * a_eta) / det
        dz = (-J[:, 1, 0] * a_xi + J[:, 0, 0] * a_eta) / det
        a = Ae @ N
        r = x[:, 0]
        out["r"].append(r)
        out["z"].append(x[:, 1])
        out["w"].append(wq * np.abs(det) * 2 * np.pi * r)
        out["Br"].append(-dz)
        out["Bz"].append(dr + a / np.maximum(r, 1e-12))
    return {k: np.concatenate(v) for k, v in out.items()}
