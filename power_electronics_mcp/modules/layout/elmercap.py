"""Maxwell capacitance matrix of box geometries with Elmer StatElec in ONE run.
Conductors are stackmesh HOLES (not meshed); their surfaces become `Capacitance Body = i`; dielectric bodies carry ε_r; the outer domain
boundary is 0 V (reference at infinity; keep `margin` ≥ ~3× the largest conductor extent for < 1 % on mutual terms).
Recipe from the planar-transformer capacitance example (Kirchhoff +0.3 %), re-verified against FastCap.

    from power_electronics_mcp.modules.layout.stackmesh import Box
    from power_electronics_mcp.modules.layout.elmercap import cmatrix
    C, names, info = cmatrix(boxes, conductors=["sw", "pe"], eps={"fr4": 4.4, "tim": 5.0}, domain=dom, wd=wd)   # F, Maxwell matrix
Units: boxes/domain in mm. Mutual capacitance between i and j = −C[i, j].
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from power_electronics_mcp.modules.layout.stackmesh import build
from power_electronics_mcp.modules.solvers.elmer import solve


def cmatrix(
    boxes,
    conductors,
    eps: dict,
    domain,
    wd,
    h_edge=0.3,
    h_max=4.0,
    dz_max=0.5,
    background="air",
    timeout=7200,
    dz_min_air=None,
    grow_air=1.5,
    tol=1e-10,
):
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    info = build(
        boxes,
        domain,
        wd / "m",
        h_edge=h_edge,
        h_max=h_max,
        dz_max=dz_max,
        background=background,
        holes=tuple(conductors),
        dz_min_air=dz_min_air,
        grow_air=grow_air,
    )
    bo, bn = info["bodies"], info["boundaries"]
    sif = [
        'Header\n  Mesh DB "." "m"\nEnd',
        "Simulation\n  Coordinate System = Cartesian 3D\n  Coordinate Scaling = 0.001\n  Simulation Type = Steady state\n"
        "  Steady State Max Iterations = 1\nEnd",
        "Constants\n  Permittivity of Vacuum = 8.8541878128e-12\nEnd",
    ]
    k = 0
    for n, i in sorted(bo.items(), key=lambda x: x[1]):
        if n in conductors:
            continue
        k += (
            1  # sections 1..n (E-NUM); mesh ids have gaps where conductors were removed
        )
        sif.append(
            f"Body {k}\n  Target Bodies(1) = {i}\n  Equation = 1\n  Material = {k}\nEnd"
        )
        sif.append(
            f"Material {k}\n  Relative Permittivity = Real {eps.get(n, 1.0)}\nEnd"
        )
    sif.append("Equation 1\n  Active Solvers(1) = 1\nEnd")
    sif.append(
        'Solver 1\n  Equation = Stat Elec Solver\n  Procedure = "StatElecSolve" "StatElecSolver"\n  Variable = Potential\n'
        "  Calculate Capacitance Matrix = True\n  Capacitance Matrix Filename = cmat.dat\n  Calculate Electric Energy = False\n"
        "  Linear System Solver = Iterative\n  Linear System Iterative Method = CG\n  Linear System Preconditioning = ILU0\n"
        f"  Linear System Max Iterations = 20000\n  Linear System Convergence Tolerance = {tol:g}\nEnd"
    )
    outer = [i for n, i in bn.items() if ":" in n]
    sif.append(
        f"Boundary Condition 1\n  Target Boundaries({len(outer)}) = {' '.join(map(str, outer))}\n  Potential = Real 0\nEnd"
    )
    for ci, c in enumerate(conductors, 1):
        ids = [i for n, i in bn.items() if n.endswith(f"|{c}")]
        if not ids:
            raise ValueError(
                f"conductor '{c}' has no surface (boundaries: {sorted(bn)[:20]} …)"
            )
        sif.append(
            f"Boundary Condition {ci + 1}\n  Target Boundaries({len(ids)}) = {' '.join(map(str, ids))}\n  Capacitance Body = {ci}\nEnd"
        )
    (wd / "case.sif").write_text("\n".join(sif) + "\n")
    (wd / "cmat.dat").unlink(missing_ok=True)
    solve("case.sif", cwd=wd, log="run.log", timeout=timeout)
    Cp = np.atleast_2d(np.loadtxt(wd / "cmat.dat"))
    # Elmer 26.2 writes the PARTIAL form (off-diagonal = mutual C_ij > 0, diagonal = C_i0 to the 0 V outer boundary), not Maxwell
    # (diag 0.60 pF vs mutual 38.0 pF). Convert to Maxwell: M_ij = −C_ij, M_ii = C_i0 + Σ_j C_ij.
    off = Cp - np.diag(np.diag(Cp))
    if np.all(off >= -1e-18):
        C = -off + np.diag(np.diag(Cp) + off.sum(axis=1))
    else:  # already Maxwell (negative off-diagonals)
        C = Cp
    res = {
        "conductors": list(conductors),
        "C_F": C.tolist(),
        "C_partial_elmer_F": Cp.tolist(),
        "nodes": info["nodes"],
    }
    (wd / "cmat.json").write_text(json.dumps(res, indent=1))
    return C, list(conductors), info
