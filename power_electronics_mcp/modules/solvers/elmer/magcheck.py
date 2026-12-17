"""Automatic physics gates for Elmer 3D/2D magnetics.

Catches silent unphysical solutions (such as circulating flux in high-μr cores where an iterative solver
reports 'converged' because the 1/μr-scaled core block contributes little to the global residual):
  1. Solver convergence check on run.log (no 'did not converge' / divergence / NaN).
  2. Flux coherence per core cross-section: η = |Φ_net| / Φ_abs >= 0.95.
  3. Ampère's law ∮ H·dl:
       - current-free closed loops inside the core: |∮ H·dl| / (N·I) <= 1 %
       - loops enclosing the winding: |∮ H·dl - N·I| / (N·I) <= 1 %
  4. Energy consistency (½ L I² vs ∑ ∫ ½ B·H dV) and core/air energy split plausibility.
  5. μr sweep check: L(μr) monotone non-decreasing and <= L(μ → ∞) bound, core flux stability.
  6. Core mesh quality metrics (min triangle angle / aspect ratio on core cells) logged.

All hard gates raise ElmerPhysicsError (subclass of ElmerRunError) when failed.
"""

from __future__ import annotations

import glob
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .run import BAD_LOG, NOCONV_LOG, ElmerRunError

MU0 = 4.0e-7 * math.pi


class ElmerPhysicsError(ElmerRunError):
    """Raised when a converged Elmer magnetics run violates physical invariants."""


@dataclass
class GateResult:
    name: str
    passed: bool
    value: float | None
    limit: str
    detail: str = ""

    def to_dict(self) -> dict:
        v = (
            float(self.value)
            if isinstance(self.value, (int, float, np.number))
            else self.value
        )
        return dict(
            name=self.name,
            passed=bool(self.passed),
            value=v,
            limit=self.limit,
            detail=self.detail,
        )


@dataclass
class MagCheckReport:
    passed: bool
    gates: list[GateResult]
    metrics: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"MagCheck: {'PASS' if self.passed else 'FAIL'}"]
        for g in self.gates:
            st = "PASS" if g.passed else "FAIL"
            val = (
                f"{g.value:.4g}"
                if isinstance(g.value, (int, float)) and not math.isnan(g.value)
                else str(g.value)
            )
            lines.append(
                f"  [{st}] {g.name}: {val} (limit {g.limit})"
                + (f" — {g.detail}" if g.detail else "")
            )
        return "\n".join(lines)

    def raise_if_failed(self) -> MagCheckReport:
        if not self.passed:
            raise ElmerPhysicsError(self.summary())
        return self

    def to_dict(self) -> dict:
        return dict(
            passed=bool(self.passed),
            gates=[g.to_dict() for g in self.gates],
            metrics=self.metrics,
        )


@dataclass
class CoreCut:
    """One cross-section cut through a magnetic core body for flux coherence η = |Φ_net| / Φ_abs."""

    name: str
    # normal(C) -> (n, 3) unit normal vectors at cell centroids C (m), or axis index 0/1/2
    normal: int | Callable[[np.ndarray], np.ndarray]
    # mask(C) -> boolean mask selecting cells inside the thin cut slab (C in m)
    mask: Callable[[np.ndarray], np.ndarray]
    slab_thickness_m: float
    min_cells: int = 5


@dataclass
class AmpereLoop:
    """Closed integration contour for ∮ H·dl."""

    name: str
    points_m: np.ndarray  # shape (M, 3), closed automatically (last -> first)
    expected_NI: (
        float  # 0.0 for current-free loop inside core; N*I for loop enclosing winding
    )
    NI_ref: float  # reference N*I (A-turns) for relative error normalisation
    tol_rel: float = 0.01  # default ±1 %
    body_filter: str | None = (
        None  # e.g. "core" for strictly interior core loops (avoids air-cell H leakage)
    )
    subdivide_m: float | None = None


def _tet_vol(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6.0


def _cell_volumes(pts: np.ndarray, ctype: str, conn: np.ndarray) -> np.ndarray:
    if ctype == "tetra":
        return _tet_vol(
            pts[conn[:, 0]], pts[conn[:, 1]], pts[conn[:, 2]], pts[conn[:, 3]]
        )
    if ctype == "wedge":
        p = [pts[conn[:, i]] for i in range(6)]
        return (
            _tet_vol(p[0], p[1], p[2], p[3])
            + _tet_vol(p[1], p[2], p[3], p[4])
            + _tet_vol(p[2], p[3], p[4], p[5])
        )
    if ctype == "hexahedron":
        p = [pts[conn[:, i]] for i in range(8)]
        # Split hex into 6 tets around diagonal 0-6
        return (
            _tet_vol(p[0], p[1], p[2], p[6])
            + _tet_vol(p[0], p[2], p[3], p[6])
            + _tet_vol(p[0], p[3], p[7], p[6])
            + _tet_vol(p[0], p[7], p[4], p[6])
            + _tet_vol(p[0], p[4], p[5], p[6])
            + _tet_vol(p[0], p[5], p[1], p[6])
        )
    raise ValueError(f"Unsupported 3D cell type: {ctype}")


def _wedge_min_angle_and_aspect(
    pts: np.ndarray, conn: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute minimum triangle base angle (deg) and xy/z aspect ratio for prism (wedge) elements."""
    p0, p1, p2 = pts[conn[:, 0]], pts[conn[:, 1]], pts[conn[:, 2]]
    p3 = pts[conn[:, 3]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    l01 = np.linalg.norm(e01, axis=1)
    l12 = np.linalg.norm(e12, axis=1)
    l20 = np.linalg.norm(e20, axis=1)

    def _ang(u, v, lu, lv):
        cos = np.clip(
            np.einsum("ij,ij->i", u, v) / np.maximum(lu * lv, 1e-30), -1.0, 1.0
        )
        return np.degrees(np.arccos(cos))

    a0 = _ang(e01, -e20, l01, l20)
    a1 = _ang(e12, -e01, l12, l01)
    a2 = _ang(e20, -e12, l20, l12)
    min_ang = np.minimum(np.minimum(a0, a1), a2)
    h_xy = np.maximum(np.maximum(l01, l12), l20)
    h_z = np.maximum(np.linalg.norm(p3 - p0, axis=1), 1e-30)
    aspect = np.maximum(
        h_xy / h_z, h_z / np.maximum(np.minimum(np.minimum(l01, l12), l20), 1e-30)
    )
    return min_ang, aspect


def _tet_min_angle_and_aspect(
    pts: np.ndarray, conn: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute minimum face angle (deg) and edge length ratio for tetrahedra."""
    p = [pts[conn[:, i]] for i in range(4)]
    edges = [
        np.linalg.norm(p[j] - p[i], axis=1) for i in range(4) for j in range(i + 1, 4)
    ]
    lmax = np.max(edges, axis=0)
    lmin = np.maximum(np.min(edges, axis=0), 1e-30)
    aspect = lmax / lmin
    # Check angles on all 4 triangular faces
    faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    min_ang = np.full(len(conn), 180.0)
    for i, j, k in faces:
        u, v, w = p[j] - p[i], p[k] - p[j], p[i] - p[k]
        lu, lv, lw = (
            np.linalg.norm(u, axis=1),
            np.linalg.norm(v, axis=1),
            np.linalg.norm(w, axis=1),
        )
        for a, b, la, lb in ((u, -w, lu, lw), (v, -u, lv, lu), (w, -v, lw, lv)):
            cos = np.clip(
                np.einsum("ij,ij->i", a, b) / np.maximum(la * lb, 1e-30), -1.0, 1.0
            )
            min_ang = np.minimum(min_ang, np.degrees(np.arccos(cos)))
    return min_ang, aspect


def find_vtu_files(
    mesh_dir: str | Path, prefix: str = "res", ranks: int | None = None
) -> list[Path]:
    """Locate serial or MPI Elmer VTU files in mesh_dir."""
    md = Path(mesh_dir)
    if ranks is not None and ranks > 1:
        files = sorted(
            Path(p) for p in glob.glob(str(md / f"{prefix}_{ranks}np*_t*.vtu"))
        )
        if files:
            return files
    par = sorted(Path(p) for p in glob.glob(str(md / f"{prefix}_*np*_t*.vtu")))
    if par and (ranks is None or ranks > 1):
        return par
    ser = sorted(Path(p) for p in glob.glob(str(md / f"{prefix}_t*.vtu")))
    if ser:
        return ser
    return sorted(Path(p) for p in glob.glob(str(md / "*.vtu")))


def parse_mesh_names(mesh_dir: str | Path) -> dict[str, int]:
    """Parse the bodies section of Elmer mesh.names -> {name: id}."""
    p = Path(mesh_dir) / "mesh.names"
    if not p.exists():
        return {}
    bodies: dict[str, int] = {}
    in_bodies = False
    for line in p.read_text(errors="replace").splitlines():
        s = line.strip()
        if s.startswith("!"):
            low = s.lower()
            if "bodies" in low:
                in_bodies = True
            elif "boundaries" in low:
                in_bodies = False
            continue
        if in_bodies and "=" in s:
            m = re.match(r"^\$\s*([^\s=]+)\s*=\s*(\d+)", s)
            if m:
                bodies[m.group(1)] = int(m.group(2))
    return bodies


def _read_vtu_blocks(
    fp: Path,
) -> tuple[
    np.ndarray,
    list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Read VTU via pyvista (VTK, immune to meshio's CoilSolver/jfix array-length bugs), fallback to meshio.

    Returns (points, blocks, point_data, cell_data_raw) where each block is
    (ctype, conn, gids, cell_B_optional).
    """
    try:
        import pyvista as pv  # type: ignore

        g = pv.read(str(fp))
        pts = np.asarray(g.points, dtype=float)
        pdata = {k: np.asarray(g.point_data[k]) for k in g.point_data}
        cdata = {k: np.asarray(g.cell_data[k]) for k in g.cell_data}
        gids_all = cdata.get("GeometryIds")
        if gids_all is None:
            raise KeyError(
                f"No 'GeometryIds' cell_data in {fp} (set Save Geometry Ids = Logical True)"
            )
        gids_all = np.asarray(gids_all).reshape(-1)
        vtk_map = {13: "wedge", 10: "tetra", 12: "hexahedron"}
        cdict = g.cells_dict
        ctypes = np.asarray(g.celltypes)
        blocks = []
        for vtk_id, cname in vtk_map.items():
            if vtk_id not in cdict:
                continue
            conn = np.asarray(cdict[vtk_id], dtype=np.int64)
            if len(conn) == 0:
                continue
            mask = ctypes == vtk_id
            blocks.append((cname, conn, gids_all[mask], mask))
        return pts, blocks, pdata, cdata
    except ImportError:
        import meshio

        v = meshio.read(str(fp))
        pts = np.asarray(v.points, dtype=float)
        pdata = {k: np.asarray(val) for k, val in v.point_data.items()}
        gid_blocks = v.cell_data.get("GeometryIds")
        if gid_blocks is None:
            raise KeyError(
                f"No 'GeometryIds' cell_data in {fp} (set Save Geometry Ids = Logical True)"
            )
        cdata_concat = {
            k: np.concatenate([np.asarray(b) for b in blks], axis=0)
            for k, blks in v.cell_data.items()
        }
        blocks = []
        offset = 0
        for blk, gids in zip(v.cells, gid_blocks):
            n = len(blk.data)
            if blk.type in ("wedge", "tetra", "hexahedron") and n > 0:
                idx = np.arange(offset, offset + n, dtype=np.int64)
                blocks.append(
                    (
                        blk.type,
                        np.asarray(blk.data, dtype=np.int64),
                        np.asarray(gids).reshape(-1),
                        idx,
                    )
                )
            offset += n
        return pts, blocks, pdata, cdata_concat


def load_elmer_field(
    vtu_files: Iterable[str | Path],
    body_map: dict[str, int],
    mu_r_map: dict[str, float],
) -> dict:
    """Load 3D cell centroids C (m), volumes V (m³), B (T), H (A/m), body names, and cell quality from Elmer VTU(s)."""
    inv = {int(v): k for k, v in body_map.items()}
    Cs, Vs, Bs, B2s, names, min_angs, aspects = [], [], [], [], [], [], []
    jfix_grads: list[np.ndarray] = []
    has_jfix = False
    files = [Path(f) for f in vtu_files]
    if not files:
        raise FileNotFoundError("No VTU files found for magnetics post-check")

    for fp in files:
        pts, blocks, pdata, cdata = _read_vtu_blocks(fp)
        pkeys = [k for k in pdata if "magnetic flux density" in k.lower()]
        ckeys = [k for k in cdata if "magnetic flux density" in k.lower()]
        use_cell = False
        if any(" e" in k.lower() or k.lower().endswith(" e") for k in pkeys):
            keyB = [k for k in pkeys if " e" in k.lower() or k.lower().endswith(" e")][
                0
            ]
        elif pkeys:
            keyB = pkeys[0]
        elif ckeys:
            keyB = ckeys[0]
            use_cell = True
        else:
            raise KeyError(
                f"No 'magnetic flux density' array in {fp}; point={list(pdata)}, cell={list(cdata)}"
            )

        jf_arr = None
        for jk in pdata:
            if jk.lower() == "jfix":
                jf_arr = np.asarray(pdata[jk], dtype=float).reshape(-1)
                has_jfix = True
                break

        for cname, conn, gids, cell_sel in blocks:
            ve = _cell_volumes(pts, cname, conn)
            cen = pts[conn].mean(axis=1)
            if use_cell:
                B_cell = np.asarray(cdata[keyB][cell_sel], dtype=float)
                B2_cell = np.sum(B_cell**2, axis=1)
            else:
                B_nodes = np.asarray(pdata[keyB], dtype=float)[
                    conn
                ]  # (n_cells, n_verts, 3)
                B_cell = B_nodes.mean(axis=1)
                B2_cell = np.mean(np.sum(B_nodes**2, axis=2), axis=1)
            nm = np.array(
                [inv.get(int(g), f"body_{int(g)}") for g in gids], dtype=object
            )
            if cname == "wedge":
                ma, asp = _wedge_min_angle_and_aspect(pts, conn)
            elif cname == "tetra":
                ma, asp = _tet_min_angle_and_aspect(pts, conn)
            else:
                ma = np.full(len(conn), 90.0)
                asp = np.ones(len(conn))
            if jf_arr is not None:
                jv = jf_arr[conn]
                span = np.linalg.norm(
                    pts[conn].max(axis=1) - pts[conn].min(axis=1), axis=1
                )
                jfix_grads.append(
                    (jv.max(axis=1) - jv.min(axis=1)) / np.maximum(span, 1e-12)
                )
            else:
                jfix_grads.append(np.zeros(len(conn), dtype=float))
            Cs.append(cen)
            Vs.append(ve)
            Bs.append(B_cell)
            B2s.append(B2_cell)
            names.append(nm)
            min_angs.append(ma)
            aspects.append(asp)

    if not Cs:
        raise ValueError(
            "No 3D volume cells (wedge/tetra/hexahedron) found in VTU files"
        )

    C = np.concatenate(Cs, axis=0)
    V = np.concatenate(Vs, axis=0)
    B = np.concatenate(Bs, axis=0)
    B2 = np.concatenate(B2s, axis=0)
    body = np.concatenate(names, axis=0)
    min_ang = np.concatenate(min_angs, axis=0)
    aspect = np.concatenate(aspects, axis=0)
    jfix_grad = np.concatenate(jfix_grads, axis=0) if has_jfix else None
    mu_r = np.array([float(mu_r_map.get(str(b), 1.0)) for b in body], dtype=float)
    H = B / (MU0 * mu_r[:, None])
    return dict(
        C=C,
        V=V,
        B=B,
        B2=B2,
        H=H,
        body=body,
        mu_r=mu_r,
        min_angle_deg=min_ang,
        aspect=aspect,
        jfix_grad=jfix_grad,
    )


def check_solver_log(log_path: str | Path) -> GateResult:
    """Verify Elmer log converged cleanly without divergence, NaN, or 'did not converge'."""
    p = Path(log_path)
    if not p.exists():
        return GateResult(
            "solver_convergence", False, None, "clean convergence", f"log missing: {p}"
        )
    txt = p.read_text(errors="replace")
    lines = txt.splitlines()
    bad = [l.strip() for l in lines if BAD_LOG.search(l)]
    noconv = [l.strip() for l in lines if NOCONV_LOG.search(l)]
    hypre_err = [
        l.strip()
        for l in lines
        if "ERROR detected by Hypre" in l or "INFs and/or NaNs" in l
    ]
    has_done = "ALL DONE" in txt
    # Extract last relative residual if iterative, plus check Hypre AMS (method 602) and CoilSolver current balance
    res_val = None
    for l in lines:
        mh_ams = re.search(
            r"SolveHypre:\s*Required iterations\s+\d+\s+\(method\s+602\)\s+to norm\s+([0-9.eEdD+-]+|nan|inf)",
            l,
            re.IGNORECASE,
        )
        if mh_ams:
            try:
                rv = float(mh_ams.group(1).replace("D", "E").replace("d", "e"))
                if not math.isfinite(rv) or rv > 1e-2:
                    hypre_err.append(f"Hypre AMS unconverged (norm={rv:.3e} > 1e-2)")
            except ValueError:
                hypre_err.append(f"Hypre AMS non-numeric norm: {l.strip()}")
        mc_disc = re.search(
            r"CoilSolver:\s*Discrepancy of start and end coil currents:\s*([0-9.eEdD+-]+)",
            l,
            re.IGNORECASE,
        )
        if mc_disc:
            try:
                dv = float(mc_disc.group(1).replace("D", "E").replace("d", "e"))
                if not math.isfinite(dv) or abs(dv) > 1e-3:
                    hypre_err.append(
                        f"CoilSolver current discrepancy={dv:.3e} (> 1e-3)"
                    )
            except ValueError:
                pass
    for l in reversed(lines):
        m = re.search(
            r"(?:BiCGStabl|BiCGStab|CG|GMRes|PCG|FlexGMRes|GCR|IDR)[^:]*:\s*\d+\s+([0-9.eEdD+-]+)",
            l,
        )
        if m:
            try:
                res_val = float(m.group(1).replace("D", "E").replace("d", "e"))
                break
            except ValueError:
                pass
        mh = re.search(
            r"SolveHypre:\s*Required iterations\s+\d+.*to norm\s+([0-9.eEdD+-]+)", l
        )
        if mh:
            try:
                res_val = float(mh.group(1).replace("D", "E").replace("d", "e"))
                break
            except ValueError:
                pass
    if not has_done or bad or noconv or hypre_err:
        detail = "; ".join((bad + noconv + hypre_err)[:3]) or "missing ALL DONE"
        return GateResult(
            "solver_convergence", False, res_val, "converged + ALL DONE", detail
        )
    return GateResult(
        "solver_convergence",
        True,
        res_val,
        "converged + ALL DONE",
        "direct/converged" if res_val is None else f"last relres={res_val:.3e}",
    )


def check_jfix_core_leakage(
    field: dict,
    core_bodies: Iterable[str] = ("core",),
    max_b_leak_ratio: float = 0.05,
) -> tuple[GateResult, dict]:
    """Detect spurious Jfix leakage current (-∇φ_fix) inside high-μr core bodies.

    Estimates the spurious magnetic flux density B_leak ~ μ0 * μr * |∇jfix|_med * L_char inside the core
    relative to the core's median |B|. Fails if B_leak / B_core_med > max_b_leak_ratio.
    """
    jg = field.get("jfix_grad")
    if jg is None:
        return GateResult(
            "jfix_core_leakage",
            True,
            0.0,
            f"<= {max_b_leak_ratio * 100:.0f} %",
            "no jfix field in VTU",
        ), {}
    core_set = set(core_bodies)
    mc = np.array([str(b) in core_set for b in field["body"]], dtype=bool)
    if not mc.any():
        return GateResult(
            "jfix_core_leakage",
            True,
            0.0,
            f"<= {max_b_leak_ratio * 100:.0f} %",
            "no core cells",
        ), {}
    V_c = field["V"][mc]
    jg_c = jg[mc]
    B_c = np.sqrt(field["B2"][mc])
    mur_c = float(np.median(field["mu_r"][mc]))
    # Characteristic core cross-section width ~ V_core^(1/3) / 3
    L_char = float(np.cbrt(V_c.sum())) / 3.0
    j_med = float(np.median(jg_c))
    j_p90 = float(np.percentile(jg_c, 90))
    j_max = float(np.max(jg_c))
    B_med = max(float(np.median(B_c)), 1e-12)
    B_leak_est = MU0 * mur_c * j_p90 * L_char
    ratio = B_leak_est / B_med
    passed = ratio <= max_b_leak_ratio
    det = (
        f"|∇jfix| med={j_med:.2e}, p90={j_p90:.2e}, max={j_max:.2e} A/m² in core (μr={mur_c:.0f}) → "
        f"B_leak/B_med≈{ratio * 100:.1f} % (fix: use CoilSolver + Use Elemental CoilCurrent = True)"
    )
    return GateResult(
        "jfix_core_leakage", passed, ratio, f"<= {max_b_leak_ratio * 100:.0f} %", det
    ), dict(
        jfix_grad_med_A_m2=j_med,
        jfix_grad_p90_A_m2=j_p90,
        jfix_grad_max_A_m2=j_max,
        B_leak_est_T=B_leak_est,
        B_leak_ratio=ratio,
    )


def check_flux_coherence(
    field: dict,
    cuts: Iterable[CoreCut],
    core_bodies: Iterable[str] = ("core",),
    eta_min_limit: float = 0.95,
) -> tuple[GateResult, dict]:
    """Compute flux coherence η = |Φ_net| / Φ_abs over core cross-section cuts."""
    core_set = set(core_bodies)
    is_core = np.array([str(b) in core_set for b in field["body"]], dtype=bool)
    if not is_core.any():
        return GateResult(
            "flux_coherence",
            False,
            None,
            f">= {eta_min_limit}",
            f"no core cells matching {core_set}",
        ), {}

    C = field["C"][is_core]
    V = field["V"][is_core]
    B = field["B"][is_core]

    cut_rows = []
    for cut in cuts:
        m = np.asarray(cut.mask(C), dtype=bool)
        if int(m.sum()) < cut.min_cells:
            continue
        if isinstance(cut.normal, int):
            Bn = B[m, cut.normal]
        else:
            nvec = np.asarray(cut.normal(C[m]), dtype=float)
            Bn = np.einsum("ij,ij->i", B[m], nvec)
        dphi = Bn * V[m] / cut.slab_thickness_m
        phi_net = float(dphi.sum())
        phi_abs = float(np.abs(dphi).sum())
        if phi_abs <= 0.0:
            continue
        eta = abs(phi_net) / phi_abs
        cut_rows.append(
            dict(
                name=cut.name,
                n_cells=int(m.sum()),
                phi_net_Wb=phi_net,
                phi_abs_Wb=phi_abs,
                eta=eta,
            )
        )

    if not cut_rows:
        return GateResult(
            "flux_coherence",
            False,
            None,
            f">= {eta_min_limit}",
            "no valid cuts evaluated",
        ), {"cuts": []}

    etas = [r["eta"] for r in cut_rows]
    eta_min = float(min(etas))
    eta_med = float(np.median(etas))
    worst = min(cut_rows, key=lambda r: r["eta"])
    passed = eta_min >= eta_min_limit
    gate = GateResult(
        "flux_coherence",
        passed,
        eta_min,
        f">= {eta_min_limit:.2f}",
        f"eta_med={eta_med:.4f}, n_cuts={len(cut_rows)}, worst={worst['name']} ({worst['eta']:.4f})",
    )
    return gate, dict(
        eta_min=eta_min, eta_med=eta_med, n_cuts=len(cut_rows), cuts=cut_rows
    )


def _sample_contour_integral(field: dict, loop: AmpereLoop) -> float:
    """Compute ∮ H·dl along closed polyline loop.points_m using KDTree nearest-cell H lookup."""
    from scipy.spatial import cKDTree

    if loop.body_filter is not None:
        m = np.array([str(b) == loop.body_filter for b in field["body"]], dtype=bool)
        if not m.any():
            raise ValueError(
                f"Ampère loop '{loop.name}': no cells in body '{loop.body_filter}'"
            )
        C = field["C"][m]
        H = field["H"][m]
    else:
        C = field["C"]
        H = field["H"]

    tree = cKDTree(C)
    pts = np.asarray(loop.points_m, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        raise ValueError(
            f"Ampère loop '{loop.name}': points_m must have shape (>=3, 3)"
        )
    # Close loop if not closed
    if np.linalg.norm(pts[-1] - pts[0]) > 1e-12:
        pts = np.vstack([pts, pts[0:1]])

    total = 0.0
    sub = loop.subdivide_m
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dl = p1 - p0
        seg_len = float(np.linalg.norm(dl))
        if seg_len <= 0.0:
            continue
        n_sub = max(1, int(math.ceil(seg_len / sub))) if (sub and sub > 0) else 20
        ts = (np.arange(n_sub) + 0.5) / n_sub
        mids = p0[None, :] + ts[:, None] * dl[None, :]
        _, idx = tree.query(mids)
        step_dl = dl / n_sub
        total += float(np.sum(H[idx] @ step_dl))
    return total


def check_ampere_loops(
    field: dict, loops: Iterable[AmpereLoop]
) -> tuple[list[GateResult], dict]:
    """Evaluate Ampère's law ∮ H·dl on all provided loops (current-free core loops and/or winding loops)."""
    gates: list[GateResult] = []
    details: dict[str, dict] = {}
    for lp in loops:
        val = _sample_contour_integral(field, lp)
        if abs(lp.expected_NI) == 0.0:
            err_rel = abs(val) / max(abs(lp.NI_ref), 1e-30)
            passed = err_rel <= lp.tol_rel
            limit = f"|∮H·dl|/(N·I) <= {lp.tol_rel * 100:.1f} %"
            det = f"∮H·dl={val:.4g} A (N·I_ref={lp.NI_ref:.4g} A, rel={err_rel * 100:.2f} %)"
        else:
            # Allow orientation sign invariance if expected_NI > 0 and caller didn't care about CW vs CCW?
            # Keep signed check if expected_NI signed, or abs comparison against |expected_NI|
            err_rel = abs(abs(val) - abs(lp.expected_NI)) / max(
                abs(lp.expected_NI), 1e-30
            )
            passed = err_rel <= lp.tol_rel
            limit = f"|∮H·dl| = N·I ± {lp.tol_rel * 100:.1f} %"
            det = f"∮H·dl={val:.4g} A vs expected {lp.expected_NI:.4g} A (rel={err_rel * 100:.2f} %)"
        gates.append(GateResult(f"ampere:{lp.name}", passed, err_rel, limit, det))
        details[lp.name] = dict(
            integral_A=val, expected_NI=lp.expected_NI, rel_err=err_rel, passed=passed
        )
    return gates, details


def check_energy(
    field: dict,
    I_A: float = 1.0,
    W_ref_J: float | None = None,
    L_ref_H: float | None = None,
    tol_rel: float = 0.01,
    core_bodies: Iterable[str] = ("core",),
    max_core_share: float = 1.0,
) -> tuple[list[GateResult], dict]:
    """Check magnetic energy consistency W = ∑ ½ (B²/μ) V and core/air energy split."""
    w_cell = 0.5 * field["V"] * field["B2"] / (MU0 * field["mu_r"])
    W_tot = float(np.sum(w_cell))
    by_body: dict[str, float] = {}
    for bname in sorted({str(b) for b in field["body"]}):
        m = np.array([str(b) == bname for b in field["body"]], dtype=bool)
        by_body[bname] = float(np.sum(w_cell[m]))
    core_set = set(core_bodies)
    W_core = sum(v for k, v in by_body.items() if k in core_set)
    W_air = W_tot - W_core
    core_share = W_core / W_tot if W_tot > 0 else float("nan")
    L_H = 2.0 * W_tot / (I_A**2)

    gates: list[GateResult] = []
    pos_ok = (
        math.isfinite(W_tot)
        and W_tot > 0.0
        and all(math.isfinite(v) and v >= 0.0 for v in by_body.values())
    )
    gates.append(
        GateResult(
            "energy_positive",
            pos_ok,
            W_tot,
            "> 0 and finite",
            f"L={L_H * 1e6:.4g} µH, W_core/W_tot={core_share * 100:.2f} %",
        )
    )
    if core_share > max_core_share + 1e-12:
        gates.append(
            GateResult(
                "energy_core_share",
                False,
                core_share,
                f"<= {max_core_share:.3f}",
                f"core share {core_share:.4f} exceeds limit",
            )
        )
    else:
        gates.append(
            GateResult(
                "energy_core_share",
                True,
                core_share,
                f"<= {max_core_share:.3f}",
                f"W_core={W_core:.4e} J, W_air={W_air:.4e} J",
            )
        )

    if L_ref_H is not None and W_ref_J is None:
        W_ref_J = 0.5 * L_ref_H * (I_A**2)
    if W_ref_J is not None and W_ref_J > 0:
        rel = abs(W_tot - W_ref_J) / W_ref_J
        gates.append(
            GateResult(
                "energy_consistency",
                rel <= tol_rel,
                rel,
                f"<= {tol_rel * 100:.1f} %",
                f"W_int={W_tot:.6e} J vs W_ref={W_ref_J:.6e} J ({rel * 100:.3f} %)",
            )
        )

    metrics = dict(
        W_tot_J=W_tot,
        W_core_J=W_core,
        W_air_J=W_air,
        core_share=core_share,
        L_H=L_H,
        W_by_body_J=by_body,
    )
    return gates, metrics


def core_mesh_quality(field: dict, core_bodies: Iterable[str] = ("core",)) -> dict:
    """Compute core mesh quality statistics (min angle deg, aspect ratio)."""
    core_set = set(core_bodies)
    m = np.array([str(b) in core_set for b in field["body"]], dtype=bool)
    if not m.any():
        return {}
    ang = field["min_angle_deg"][m]
    asp = field["aspect"][m]
    return dict(
        n_core_cells=int(m.sum()),
        min_angle_deg=float(np.min(ang)),
        p05_angle_deg=float(np.percentile(ang, 5)),
        median_angle_deg=float(np.median(ang)),
        max_aspect=float(np.max(asp)),
        p95_aspect=float(np.percentile(asp, 95)),
    )


def check_mur_sweep(
    points: Iterable[tuple[float, float] | dict],
    L_inf_bound_H: float | None = None,
    mono_tol_rel: float = 0.002,
    bound_tol_rel: float = 0.01,
    max_flux_jump_rel: float | None = None,
) -> MagCheckReport:
    """Check L(μr) monotonicity, μ→∞ upper bound, and optional core-flux stability across a μr sweep.

    Each item in `points` is either `(mu_r, L_H)` or a dict with keys `mu_r`, `L_H`, and optional `flux_Wb`.
    """
    rows = []
    for item in points:
        if isinstance(item, dict):
            rows.append(
                dict(
                    mu_r=float(item["mu_r"]),
                    L_H=float(item["L_H"]),
                    flux_Wb=float(item["flux_Wb"])
                    if item.get("flux_Wb") is not None
                    else None,
                )
            )
        else:
            rows.append(dict(mu_r=float(item[0]), L_H=float(item[1]), flux_Wb=None))
    rows.sort(key=lambda r: r["mu_r"])
    gates: list[GateResult] = []
    if len(rows) < 2:
        gates.append(
            GateResult(
                "mur_monotone", False, None, ">= 2 points", "need at least 2 μr points"
            )
        )
        return MagCheckReport(False, gates, {"points": rows})

    worst_drop = 0.0
    mono_ok = True
    for a, b in zip(rows[:-1], rows[1:]):
        rel_step = (b["L_H"] - a["L_H"]) / max(abs(a["L_H"]), 1e-30)
        if rel_step < -mono_tol_rel:
            mono_ok = False
        worst_drop = min(worst_drop, rel_step)
    gates.append(
        GateResult(
            "mur_monotone",
            mono_ok,
            worst_drop,
            f">= -{mono_tol_rel * 100:.2f} %",
            f"min step ΔL/L={worst_drop * 100:+.3f} % over μr={[r['mu_r'] for r in rows]}",
        )
    )

    if L_inf_bound_H is not None:
        L_max = max(r["L_H"] for r in rows)
        over = (L_max - L_inf_bound_H) / max(abs(L_inf_bound_H), 1e-30)
        ok = over <= bound_tol_rel
        gates.append(
            GateResult(
                "mur_inf_bound",
                ok,
                over,
                f"<= +{bound_tol_rel * 100:.1f} %",
                f"max L={L_max:.4e} H vs L_inf={L_inf_bound_H:.4e} H ({over * 100:+.2f} %)",
            )
        )

    if max_flux_jump_rel is not None:
        flux_rows = [r for r in rows if r["flux_Wb"] is not None]
        if len(flux_rows) >= 2:
            jumps = [
                abs(b["flux_Wb"] - a["flux_Wb"]) / max(abs(a["flux_Wb"]), 1e-30)
                for a, b in zip(flux_rows[:-1], flux_rows[1:])
            ]
            jmax = float(max(jumps))
            gates.append(
                GateResult(
                    "mur_flux_stability",
                    jmax <= max_flux_jump_rel,
                    jmax,
                    f"<= {max_flux_jump_rel * 100:.1f} %",
                    f"max ΔΦ/Φ={jmax * 100:.2f} %",
                )
            )

    return MagCheckReport(all(g.passed for g in gates), gates, {"points": rows})


def make_rect_core_loop(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    plane: str = "xz",
    name: str = "core_internal",
    NI_ref: float = 1.0,
    body_filter: str = "core",
    tol_rel: float = 0.01,
    subdivide_m: float = 2e-4,
) -> AmpereLoop:
    """Helper: closed rectangular current-free loop strictly inside a core leg/yoke (coordinates in m)."""
    xm, ym, zm = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    if plane == "xz":
        pts = np.array([[x0, ym, z0], [x1, ym, z0], [x1, ym, z1], [x0, ym, z1]])
    elif plane == "yz":
        pts = np.array([[xm, y0, z0], [xm, y1, z0], [xm, y1, z1], [xm, y0, z1]])
    elif plane == "xy":
        pts = np.array([[x0, y0, zm], [x1, y0, zm], [x1, y1, zm], [x0, y1, zm]])
    else:
        raise ValueError(f"Unknown plane: {plane}")
    return AmpereLoop(
        name=name,
        points_m=pts,
        expected_NI=0.0,
        NI_ref=NI_ref,
        tol_rel=tol_rel,
        body_filter=body_filter,
        subdivide_m=subdivide_m,
    )


def check_magnetics_run(
    mesh_dir: str | Path,
    body_map: dict[str, int],
    mu_r_map: dict[str, float],
    *,
    log_path: str | Path | None = None,
    ranks: int | None = None,
    vtu_prefix: str = "res",
    cuts: Iterable[CoreCut] | None = None,
    loops: Iterable[AmpereLoop] | None = None,
    core_bodies: Iterable[str] = ("core",),
    eta_min_limit: float = 0.95,
    I_A: float = 1.0,
    W_ref_J: float | None = None,
    L_ref_H: float | None = None,
    energy_tol_rel: float = 0.01,
    max_core_share: float = 1.0,
    raise_on_fail: bool = True,
) -> MagCheckReport:
    """Run all configured physics gates on an Elmer magnetics result directory. Raises ElmerPhysicsError on failure if raise_on_fail=True."""
    gates: list[GateResult] = []
    metrics: dict = {}

    if log_path is not None:
        gates.append(check_solver_log(log_path))

    vtus = find_vtu_files(mesh_dir, prefix=vtu_prefix, ranks=ranks)
    field = load_elmer_field(vtus, body_map, mu_r_map)

    if cuts is not None:
        g_eta, m_eta = check_flux_coherence(
            field, cuts, core_bodies=core_bodies, eta_min_limit=eta_min_limit
        )
        gates.append(g_eta)
        metrics["flux_coherence"] = m_eta

    if loops is not None:
        g_amp, m_amp = check_ampere_loops(field, loops)
        gates.extend(g_amp)
        metrics["ampere"] = m_amp

    g_en, m_en = check_energy(
        field,
        I_A=I_A,
        W_ref_J=W_ref_J,
        L_ref_H=L_ref_H,
        tol_rel=energy_tol_rel,
        core_bodies=core_bodies,
        max_core_share=max_core_share,
    )
    gates.extend(g_en)
    metrics["energy"] = m_en

    g_jf, m_jf = check_jfix_core_leakage(field, core_bodies=core_bodies)
    gates.append(g_jf)
    if m_jf:
        metrics["jfix_core_leakage"] = m_jf

    mq = core_mesh_quality(field, core_bodies=core_bodies)
    if mq:
        metrics["core_mesh_quality"] = mq

    # Also compute core B quantiles
    core_set = set(core_bodies)
    mc = np.array([str(b) in core_set for b in field["body"]], dtype=bool)
    if mc.any():
        Bc = np.sqrt(field["B2"][mc])
        Vc = field["V"][mc]
        o = np.argsort(Bc)
        cv = np.cumsum(Vc[o]) / Vc.sum()
        metrics["core_B_T"] = dict(
            max=float(Bc.max()),
            p99=float(Bc[o][min(np.searchsorted(cv, 0.99), len(Bc) - 1)]),
            mean=float(np.sum(Bc * Vc) / Vc.sum()),
            V_core_mm3=float(Vc.sum() * 1e9),
        )

    rep = MagCheckReport(all(g.passed for g in gates), gates, metrics)
    if raise_on_fail:
        rep.raise_if_failed()
    return rep


def _cluster_2d_components(pts_2d: np.ndarray, radius: float) -> list[np.ndarray]:
    """Split 2D points into connected components where points within `radius` are linked (BFS over KDTree)."""
    from scipy.spatial import cKDTree

    n = len(pts_2d)
    if n == 0:
        return []
    tree = cKDTree(pts_2d)
    adj = tree.query_ball_tree(tree, r=radius)
    visited = np.zeros(n, dtype=bool)
    comps: list[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(np.array(comp, dtype=int))
    return comps


def auto_core_coherence(
    field: dict,
    core_bodies: Iterable[str] = ("core",),
    eta_min_limit: float = 0.95,
    n_slices_per_axis: int = 9,
    min_cells: int = 12,
    dom_align_min: float = 0.70,
) -> tuple[GateResult, dict]:
    """Automatic geometry-agnostic flux coherence check using connected cross-section islands per axis slice.

    Handles C-cores, E-cores, U-cores, and toroids without false alarms: each slice perpendicular to x/y/z
    is clustered into spatially connected islands (separating left/right legs automatically), and only islands
    where the slice-normal component dominates local |B| (mean |B_n|/|B| >= dom_align_min, excluding bends/corners)
    are evaluated for η = |Φ_net| / Φ_abs >= eta_min_limit.
    """
    core_set = set(core_bodies)
    is_core = np.array([str(b) in core_set for b in field["body"]], dtype=bool)
    if not is_core.any():
        return GateResult(
            "flux_coherence_auto",
            False,
            None,
            f">= {eta_min_limit}",
            f"no core cells matching {core_set}",
        ), {}

    C = field["C"][is_core]
    V = field["V"][is_core]
    B = field["B"][is_core]
    Bmag = np.linalg.norm(B, axis=1)
    h_char = float(np.median(np.cbrt(np.maximum(V, 1e-30))))
    dl = max(1.8 * h_char, 1e-6)
    cluster_r = max(3.0 * h_char, 1.5 * dl)

    lo, hi = C.min(axis=0), C.max(axis=0)
    span = hi - lo
    rows = []
    for ax, ax_name in enumerate(("x", "y", "z")):
        if span[ax] < 3.0 * dl:
            continue
        other = [j for j in (0, 1, 2) if j != ax]
        positions = np.linspace(
            lo[ax] + 0.15 * span[ax], hi[ax] - 0.15 * span[ax], n_slices_per_axis
        )
        for idx_s, pos in enumerate(positions):
            m = np.abs(C[:, ax] - pos) <= 0.5 * dl
            if int(m.sum()) < min_cells:
                continue
            sub_idx = np.flatnonzero(m)
            comps = _cluster_2d_components(C[sub_idx][:, other], radius=cluster_r)
            for ci, loc in enumerate(comps):
                if len(loc) < min_cells:
                    continue
                gidx = sub_idx[loc]
                v_i = V[gidx]
                bmag_i = Bmag[gidx]
                tot_bm = float(np.sum(bmag_i * v_i))
                if tot_bm <= 0.0:
                    continue
                bn_i = B[gidx, ax]
                align = float(np.sum(np.abs(bn_i) * v_i)) / tot_bm
                if align < dom_align_min:
                    continue
                dphi = bn_i * v_i / dl
                phi_net = float(dphi.sum())
                phi_abs = float(np.abs(dphi).sum())
                if phi_abs <= 0.0:
                    continue
                eta = abs(phi_net) / phi_abs
                rows.append(
                    dict(
                        name=f"auto_{ax_name}{idx_s}_c{ci}",
                        axis=ax_name,
                        pos_m=float(pos),
                        n_cells=len(loc),
                        align=align,
                        eta=eta,
                        phi_net_Wb=phi_net,
                    )
                )

    if not rows:
        return GateResult(
            "flux_coherence_auto",
            True,
            None,
            f">= {eta_min_limit:.2f}",
            "no axis-aligned core leg slices met alignment threshold (skipped)",
        ), {"cuts": []}

    etas = [r["eta"] for r in rows]
    eta_min = float(min(etas))
    eta_med = float(np.median(etas))
    worst = min(rows, key=lambda r: r["eta"])
    passed = eta_min >= eta_min_limit
    gate = GateResult(
        "flux_coherence_auto",
        passed,
        eta_min,
        f">= {eta_min_limit:.2f}",
        f"eta_med={eta_med:.4f}, n_islands={len(rows)}, worst={worst['name']} ({worst['eta']:.4f})",
    )
    return gate, dict(eta_min=eta_min, eta_med=eta_med, n_cuts=len(rows), cuts=rows)


def parse_sif_magnetics(sif_path: str | Path, cwd: str | Path) -> dict | None:
    """Extract mesh dir, VTU prefix, body->name map, and body->mu_r map for a MagnetoDynamics SIF.

    Returns None if the SIF does not run MagnetoDynamics or has no ResultOutputSolver VTU.
    """
    from .sifcheck import _norm, _sections

    p = Path(sif_path)
    text = p.read_text(errors="replace")
    secs = list(_sections(text))
    has_mgdyn = False
    vtu_prefix = None
    mesh_dir = Path(cwd) / "m"

    # Header mesh DB
    for line in text.splitlines():
        m = re.search(r'Mesh\s+DB\s+"([^"]+)"\s+"([^"]+)"', line, re.IGNORECASE)
        if m:
            mesh_dir = (Path(cwd) / m.group(1) / m.group(2)).resolve()
            break

    mat_mur: dict[int, float] = {}
    body_mat: dict[int, int] = {}
    for kind, num, _, kv in secs:
        if kind == "solver":
            kv_map = {_norm(k): v.strip('"').strip() for _, k, v in kv}
            proc = kv_map.get("procedure", "").lower().replace('"', "").replace(" ", "")
            if "whitneyavsolver" in proc or "whitneyavharmonicsolver" in proc:
                has_mgdyn = True
            if "resultoutputsolver" in proc:
                vtu_prefix = kv_map.get("output file name", "res").lower()
        elif kind == "material" and num is not None:
            for _, k, v in kv:
                if _norm(k) == "relative permeability":
                    toks = v.split()
                    try:
                        mat_mur[num] = float(
                            toks[-1].replace("D", "E").replace("d", "e")
                        )
                    except ValueError:
                        pass
        elif kind == "body" and num is not None:
            for _, k, v in kv:
                if _norm(k) == "material":
                    try:
                        body_mat[num] = int(v.split()[-1])
                    except ValueError:
                        pass

    if not has_mgdyn or not vtu_prefix:
        return None

    body_map = parse_mesh_names(mesh_dir)
    if not body_map:
        body_map = {f"body_{i}": i for i in body_mat}
    inv_names = {v: k for k, v in body_map.items()}
    mu_r_map: dict[str, float] = {}
    high_mu_bodies: list[str] = []
    for bid, mid in body_mat.items():
        bname = inv_names.get(bid, f"body_{bid}")
        mur = mat_mur.get(mid, 1.0)
        mu_r_map[bname] = mur
        if mur >= 10.0:
            high_mu_bodies.append(bname)
    return dict(
        mesh_dir=mesh_dir,
        vtu_prefix=vtu_prefix,
        body_map=body_map,
        mu_r_map=mu_r_map,
        high_mu_bodies=high_mu_bodies,
    )
