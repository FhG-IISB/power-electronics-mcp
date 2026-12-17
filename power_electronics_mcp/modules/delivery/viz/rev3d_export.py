"""Viewer data set (module 'magnetics', format 3) from power_electronics_mcp.modules.magnetics.rev3d results with ONE case per winding on one mesh
(RevModel.run_cases(d, {"P": {"P": N_P}, "S": {"S": N_S}}) — every winding alone at 1 A per turn).

Usage (whole project script ≈ 30 lines, see the model viewer recipe magnetics_rev3d_viewer.py):
    ws = [Winding("Primary", "res_p", "c_P", N=8, conductor="Litz 1000×0.04", j_per_A=0.44), Winding("Secondary", "res_s", "c_S", ...)]
    ops = [Op("nom", "Nominal point 6.4 kW", t, [i_P, i_S], [v_1, v_2], source="analytical", i_mag=i_m)]
    e = export(run_dir, out_dir, "fk", "Title", "Description", ws, ops, core=Core(mu_r=2300, loss=curve_model, f=300e3))
    power_electronics_mcp.modules.delivery.viz.viewer_data.publish(view_dir, [e, …], title=…, project=…)

Fields: B as vectors per winding (exact superposition in the viewer), J per winding (homogenised), core p_V per operating point
(element-wise local iGSE with the operating point's magnetising current i_mag(t) and the pattern |b| of the winding `mag_from`),
3D sample grid for the section plane. B shares ONE colour scale over all regions (core ~100× the leakage field); linear by default,
log switchable. Region extraction by Elmer body names (mesh.names)."""

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from power_electronics_mcp.modules.delivery.viz.viewer_data import (
    grid,
    op_entry,
    region,
    write_model,
)


@dataclass
class Winding:
    name: str  # "Primary"
    stem: str  # result stem of its case, e.g. "res_p" (lower case, Elmer)
    body: str  # Elmer body name, e.g. "c_P"
    N: int
    conductor: str = ""
    j_per_A: float = 0.0  # A/mm² per A (homogenised bundle); 0 → no J field
    color: str = ""
    i_tex: str = ""  # "i_P"
    v_tex: str = ""  # "v_1"


@dataclass
class Op:
    key: str
    label: str
    t: np.ndarray  # one period, t[0] = 0, t[-1] = T
    i: list  # currents per winding (field convention: into the dotted end)
    v: list  # voltages per winding (display)
    source: str = ""
    i_mag: np.ndarray = (
        None  # magnetising current for the core loss (None → no p_V for this op)
    )
    loss_note: str = ""  # e.g. "11.7 W" (shown in the field note)


@dataclass
class Core:
    body: str = "core"
    mu_r: float = 2300.0
    loss: object = (
        None  # power_electronics_mcp.modules.magnetics.coreloss_map model (CurveModel …) for igse_local
    )
    f: float = 0.0
    mag_from: int = 0  # winding whose |b| gives the magnetising pattern
    name: str = "Core"
    color: str = "#9aa7b8"
    clim_B: tuple = (0, 300)


@dataclass
class Air:
    name: str = "Winding window (air)"
    body: str = "air"
    keep: object = None  # f(cell_centres (n,3) in m) → bool mask; None → whole air body
    color: str = "#cfe3f7"


WCOLS = ["#eb6834", "#2a78d6", "#1baf7a", "#6250d6"]


def _read(d, stem):
    import pyvista as pv

    files = sorted(glob.glob(str(Path(d) / "m" / f"{stem}_*np*_t0001.vtu"))) or sorted(
        glob.glob(str(Path(d) / "m" / f"{stem}_t0001.vtu"))
    )
    assert files, f"no results {stem} in {d}"
    g = pv.merge([pv.read(f) for f in files], merge_points=False)
    key = [k for k in g.point_data if "magnetic flux density e" in k.lower()][0]
    return g, np.asarray(g.point_data[key]) * 1e3  # mT per A (case = 1 A per turn)


def body_names(d):
    out, sec = {}, None
    for line in (Path(d) / "m" / "mesh.names").read_text().splitlines():
        if line.startswith("!"):
            sec = "b" if "bodies" in line else "x"
        elif line.startswith("$") and sec == "b":
            k, v = line[1:].split("=")
            out[int(v)] = k.strip()
    return out


def inductance_matrix(g, vecs, gid, core_ids, mu_r):
    """L_jk = ∫ b_j·b_k / μ dV over the wedges (quarter model ×4), b in mT per A → H. Same quadrature as RevModel._post."""
    import pyvista as pv

    w = np.asarray(g.celltypes) == pv.CellType.WEDGE
    C = g.cells_dict[pv.CellType.WEDGE]
    X = np.asarray(g.points)
    gw = gid[w]
    assert len(C) == int(w.sum())
    q = [X[C[:, i]] for i in range(6)]
    tv = lambda a, b, c, e: (
        np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, e - a))) / 6
    )
    V = (
        tv(q[0], q[1], q[2], q[3])
        + tv(q[1], q[2], q[3], q[4])
        + tv(q[2], q[3], q[4], q[5])
    )
    mu = np.where(np.isin(gw, core_ids), mu_r, 1.0) * 4e-7 * np.pi
    n = len(vecs)
    L = np.zeros((n, n))
    for j in range(n):
        for k in range(j, n):
            p = np.einsum("cij,cij->ci", vecs[j][C], vecs[k][C]).mean(axis=1) * 1e-6
            L[j, k] = L[k, j] = 4 * np.sum(V * p / mu)
    return L


def esb_check(L, op):
    """Do the operating point's waveforms follow the FEM equivalent circuit? Flux linkage ∫v_k dt vs Σ_j L_kj i_j (means removed,
    resistive drop neglected). Two windings: common (magnetising) and differential (leakage) part separately; returns rel. rms errors."""
    from scipy.integrate import cumulative_trapezoid

    t = np.asarray(op.t)
    psi = [cumulative_trapezoid(np.asarray(v), t, initial=0) for v in op.v]
    psi = [p - p.mean() for p in psi]
    lam = [
        sum(L[k, j] * np.asarray(op.i[j]) for j in range(len(op.i)))
        for k in range(len(op.i))
    ]
    lam = [l - l.mean() for l in lam]
    rel = lambda a, b: float(
        np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b**2)), 1e-30)
    )
    if len(psi) == 2:
        return dict(
            common=rel((lam[0] + lam[1]) / 2, (psi[0] + psi[1]) / 2),
            diff=rel(lam[0] - lam[1], psi[0] - psi[1]),
        )
    return {f"w{k}": rel(lam[k], psi[k]) for k in range(len(psi))}


def export(
    run_dir,
    out_dir,
    mid,
    title,
    desc,
    windings,
    ops,
    core=Core(),
    air=Air(),
    grid_bounds=None,
    grid_h=0.5e-3,
    facts=None,
    clim_B_air=(0, 60),
    clim_pv=(0, 2000),
    clim_J=None,
    log_B=False,
    geom=None,
    esb_tol=0.05,
):
    """Every operating point must follow the equivalent circuit of THESE fields (esb_check ≤ esb_tol, else ValueError) — waveforms
    from another model (other L_σ/L_m, other winding sense) cannot be shown by accident. geom: exact materials for section planes."""
    from power_electronics_mcp.modules.magnetics.coreloss_map import igse_local

    d = Path(run_dir)
    base, b = None, []
    for w in windings:
        g, bw = _read(d, w.stem)
        if base is None:
            base = g
        else:
            assert np.allclose(base.points, g.points), (
                "winding cases are not on one mesh (use RevModel.run_cases)"
            )
        b.append(bw)
    g = base.copy()
    gid = np.asarray(g.cell_data["GeometryIds"])
    g.clear_data()
    g.cell_data["GeometryIds"] = gid
    vec = {}
    for k, bw in enumerate(b):
        g.point_data[f"b{k}"] = bw
        vec[k] = f"b{k}"
    nm = body_names(d)
    core_ids = [k for k, v in nm.items() if v == core.body]
    L = inductance_matrix(g, b, gid, core_ids, core.mu_r)
    esb = {}
    for o in ops:
        ck = esb_check(L, o)
        esb[o.key] = ck
        if max(ck.values()) > esb_tol:
            raise ValueError(
                f"{mid}/{o.key}: waveforms do not follow the FEM equivalent circuit {ck} (tol {esb_tol:.0%})"
            )
        o.source = (
            (o.source + "; " if o.source else "")
            + "equivalent-circuit check ∫v dt = L·i: "
            + ", ".join(
                {"common": "common mode", "diff": "differential"}.get(k, k)
                + f" {100 * v:.1f} %"
                for k, v in ck.items()
            ).replace(".", ",")
        )
    part = lambda body: g.extract_cells(
        np.isin(gid, [k for k, v in nm.items() if v == body])
    )
    FB = dict(
        key="B",
        name="flux density B (vector sum of the windings)",
        tex="B",
        unit_tex=r"\mathrm{mT}",
        unit="mT",
        type="vec",
        src_vec_by_w=vec,
        log=log_B,
    )
    regs = []
    # core
    c = part(core.body).copy()
    fields = [dict(FB, clim=list(core.clim_B))]
    scal = list(vec.values())
    bm = np.maximum(
        np.linalg.norm(np.asarray(c.point_data[vec[core.mag_from]]), axis=1) * 1e-3,
        1e-12,
    )  # T per A
    by_op, notes = {}, []
    for o in ops:
        if o.i_mag is None or core.loss is None:
            continue
        nmk = f"pv_{o.key}"
        c.point_data[nmk] = (
            igse_local(core.loss, core.f, o.t[:-1], o.i_mag[:-1], bm) / 1e3
        )
        by_op[o.key] = nmk
        scal.append(nmk)
        notes.append(o.loss_note)
    if by_op:
        fields.append(
            dict(
                key="pv",
                name="element-wise loss density (local iGSE) per operating point",
                tex=r"p_\mathrm{V}",
                unit_tex=r"\mathrm{kW/m^3}",
                unit="kW/m³",
                type="static",
                src_by_op=by_op,
                clim=list(clim_pv),
                log=False,
                note=("Sum per operating point: " + " / ".join(notes))
                if any(notes)
                else "",
            )
        )
    regs.append(region(core.name, "core", c, core.mu_r, fields, scal, core.color))
    # windings (J range from the largest operating-point current unless given)
    if clim_J is None:
        jmax = max(
            (
                float(np.max(np.abs(o.i[k]))) * w.j_per_A
                for o in ops
                for k, w in enumerate(windings)
                if w.j_per_A
            ),
            default=1.0,
        )
        clim_J = (0, float(f"{jmax:.2g}"))
    for k, w in enumerate(windings):
        gw = part(w.body).copy()
        fl = [dict(FB, clim=list(clim_B_air))]
        sc = list(vec.values())
        if w.j_per_A:
            gw.point_data["jA"] = np.full(gw.n_points, w.j_per_A)
            sc.append("jA")
            fl.append(
                dict(
                    key="J",
                    name="current density (homogenised bundle)",
                    tex="J",
                    unit_tex=r"\mathrm{A/mm^2}",
                    unit="A/mm²",
                    type="anim",
                    src_by_w={k: "jA"},
                    clim=list(clim_J),
                )
            )
        regs.append(
            region(
                f"{w.name} winding ({w.N} turns)",
                "winding",
                gw,
                1.0,
                fl,
                sc,
                w.color or WCOLS[k % 4],
                opacity=0.6,
                winding=k,
            )
        )
    # air
    if air is not None:
        a = part(air.body)
        if air.keep is not None:
            a = a.extract_cells(air.keep(a.cell_centers().points))
        regs.append(
            region(
                air.name,
                "air",
                a.copy(),
                1.0,
                [dict(FB, clim=list(clim_B_air))],
                list(vec.values()),
                air.color,
                visible=False,
                opacity=0.35,
            )
        )
    # grid for the section plane
    G = None
    if grid_bounds is not None:
        rmap = {
            core.body: 0,
            **{w.body: k + 1 for k, w in enumerate(windings)},
            air.body if air else "air": len(windings) + 1,
        }
        rid = np.array([rmap.get(nm.get(int(x), "?"), -1) for x in gid])
        regs_g = (
            [dict(name=core.name, mu_r=core.mu_r)]
            + [dict(name=f"{w.name} winding", mu_r=1.0) for w in windings]
            + [dict(name="Air", mu_r=1.0)]
        )
        G = grid(g, vec, rid, regs_g, grid_bounds, grid_h)
    opd = {
        o.key: op_entry(
            o.label,
            o.t[-1] - o.t[0],
            o.t,
            o.i,
            o.v,
            o.source,
            [w.i_tex or f"i_{k + 1}" for k, w in enumerate(windings)],
            [w.v_tex or f"v_{k + 1}" for k, w in enumerate(windings)],
        )
        for o in ops
    }
    wd = [
        dict(name=w.name, N=w.N, conductor=w.conductor, homogeneous=True)
        for w in windings
    ]
    e = write_model(
        out_dir, mid, title, desc, regs, wd, opd, grid=G, facts=facts, geom=geom
    )
    e["esb"] = dict(L_H=L.tolist(), checks=esb)
    return e
