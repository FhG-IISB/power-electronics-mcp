"thermal tools: implementations (Tools mixin) + MCP wrappers."

from __future__ import annotations

from typing import Any

import numpy as np

from power_electronics_mcp.core._base import _logged
from power_electronics_mcp.core.runner import RunnerError


class ThermalTools:
    @_logged
    def elmer_thermal(
        self,
        bodies: list[dict],
        k_wmk: dict,
        sources_w: dict,
        bcs: list[dict],
        probes_mm: list[list],
        h_edge_mm: float = 2.0,
        h_max_mm: float = 2.0,
        dz_max_mm: float = 0.5,
    ):
        """elmer_thermal - thin mixin; implementation in backends/elmer.py."""
        from power_electronics_mcp.engine.thermal.backends.elmer import (
            run_elmer_thermal,
        )

        return run_elmer_thermal(
            self,
            bodies,
            k_wmk,
            sources_w,
            bcs,
            probes_mm,
            h_edge_mm,
            h_max_mm,
            dz_max_mm,
        )

    @_logged
    def thermal_zth(
        self,
        t_s: list[float],
        z_kw: list[float],
        n_max: int = 6,
    ):
        """Transient thermal impedance: Foster fit + Cauer conversion (power_electronics_mcp.modules.thermal.zth)."""
        from power_electronics_mcp.engine.thermal.backends.zth import (
            foster_fit,
            foster_to_cauer,
            foster_z,
        )

        t = np.asarray(t_s, float)
        z = np.asarray(z_kw, float)
        if len(t) != len(z) or len(t) < 3:
            raise RunnerError(
                "t_s and z_kw must be equal-length lists with >= 3 points (a Foster fit needs more points than terms)"
            )
        if n_max < 1:
            raise RunnerError("n_max must be >= 1")
        if np.any(t <= 0.0):
            raise RunnerError("t_s must be strictly positive")
        if not np.all(np.diff(t) > 0):
            raise RunnerError("t_s must be strictly increasing")
        if np.any(z <= 0.0):
            raise RunnerError("z_kw must be strictly positive")
        try:
            r, tau = foster_fit(t, z, n_max=n_max)
            rc, cc = foster_to_cauer(r, tau)
        except ValueError as e:
            raise RunnerError(f"thermal_zth fit failed: {e}") from e
        err = float(np.max(np.abs(foster_z(t, r, tau) / z - 1)))
        return {
            "R_KperW": [float(x) for x in r],
            "tau_s": [float(x) for x in tau],
            "Rc_KperW": [float(x) for x in rc],
            "Cc_JperK": [float(x) for x in cc],
            "max_fit_rel_err": err,
        }

    @_logged
    def thermal_spreading(
        self,
        a_m: float,
        b_m: float,
        h_bottom: float,
        stack: list[dict],
        sources: list[dict],
        targets: list[dict] | None = None,
        nterms: int = 200,
        converged: bool = True,
        rtol: float = 1e-3,
        via_k: dict | None = None,
    ):
        """Layered-plate spreading resistance via power_electronics_mcp.modules.thermal.spreading .

        a_m/b_m: plate size (m); h_bottom: bottom film coefficient (W/(m2 K), > 0). stack: top ->
        bottom, each entry one of {kind: layer, t_m, k, k_xy?}, {kind: contact, r_m2k_w},
        {kind: solder, t_m?, void?}, {kind: tim, blt_m, k, r_contact_m2k_w?},
        {kind: pcb, t_m, cu_fraction?, via?{pitch, d_drill, t_plate}, k_board?, k_board_xy?}.
        sources/targets: [{xc, yc, c, d}] (m) uniform heat sources (rects must lie inside the
        plate), targets default = sources. Returns the R matrix (K/W, mean excess over target i
        per W over source j), the single-source spreading breakdown (R_1d, R_s - sums exactly to
        the self resistance), via_field_k (W/(m K)) on a via_k query, and the convergence status.
        converged: term-doubling until relative change < rtol; converged=False reports whether the
        rtol was met at the given nterms."""
        from power_electronics_mcp.engine.thermal.backends.spreading import (
            Contact,
            Layer,
            Rect,
            rmatrix,
            rmatrix_converged,
            stack_impedance,
        )
        from power_electronics_mcp.modules.thermal.layers import (
            K,
            pcb_layer,
            solder,
            tim,
            via_field_k,
        )

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        a, b = _num(a_m, "a_m"), _num(b_m, "b_m")
        h = _num(h_bottom, "h_bottom")
        if a <= 0 or b <= 0 or h <= 0:
            raise RunnerError("a_m, b_m, h_bottom must all be > 0")
        nt = int(_num(nterms, "nterms"))
        if nt < 1:
            raise RunnerError("nterms must be >= 1")
        if _num(rtol, "rtol") <= 0:
            raise RunnerError("rtol must be > 0")
        if not stack:
            raise RunnerError("stack must be a non-empty list")
        st = []
        for i, x in enumerate(stack):
            kind = str(x.get("kind", ""))
            name = str(x.get("name", ""))
            if kind == "layer":
                t = _num(x.get("t_m"), f"stack {i} t_m")
                k = _num(x.get("k"), f"stack {i} k")
                kxy = x.get("k_xy")
                if (
                    t <= 0
                    or k <= 0
                    or (kxy is not None and _num(kxy, f"stack {i} k_xy") <= 0)
                ):
                    raise RunnerError(f"stack {i}: t_m/k/k_xy must be > 0")
                st.append(Layer(t, k, None if kxy is None else float(kxy), name))
            elif kind == "contact":
                r = _num(x.get("r_m2k_w"), f"stack {i} r_m2k_w")
                if r <= 0:
                    raise RunnerError(f"stack {i}: r_m2k_w must be > 0")
                st.append(Contact(r, name))
            elif kind == "solder":
                t = _num(x.get("t_m", 100e-6), f"stack {i} t_m")
                void = _num(x.get("void", 0.0), f"stack {i} void")
                if t <= 0 or not (0.0 <= void < 1.0):
                    raise RunnerError(f"stack {i}: solder t_m > 0 and 0 <= void < 1")
                st.append(solder(t, void, name=name))
            elif kind == "tim":
                blt = _num(x.get("blt_m"), f"stack {i} blt_m")
                k = _num(x.get("k"), f"stack {i} k")
                rc = _num(x.get("r_contact_m2k_w", 0.0), f"stack {i} r_contact_m2k_w")
                if blt <= 0 or k <= 0 or rc < 0:
                    raise RunnerError(
                        f"stack {i}: tim blt_m/k > 0, r_contact_m2k_w >= 0"
                    )
                st.extend(tim(blt, k, rc, name=name))
            elif kind == "pcb":
                t = _num(x.get("t_m"), f"stack {i} t_m")
                cf = _num(x.get("cu_fraction", 0.0), f"stack {i} cu_fraction")
                k_board = x.get("k_board")
                k_board_xy = x.get("k_board_xy")
                via = x.get("via")
                if t <= 0 or not (0.0 <= cf <= 1.0):
                    raise RunnerError(
                        f"stack {i}: pcb t_m > 0 and 0 <= cu_fraction <= 1"
                    )
                if k_board is not None and _num(k_board, f"stack {i} k_board") <= 0:
                    raise RunnerError(f"stack {i}: k_board must be > 0")
                if (
                    k_board_xy is not None
                    and _num(k_board_xy, f"stack {i} k_board_xy") <= 0
                ):
                    raise RunnerError(f"stack {i}: k_board_xy must be > 0")
                if via is not None:
                    vp = _num(via.get("pitch"), f"stack {i} via.pitch")
                    vd = _num(via.get("d_drill"), f"stack {i} via.d_drill")
                    vt = _num(via.get("t_plate"), f"stack {i} via.t_plate")
                    if vp <= 0 or vd <= 0 or vt <= 0:
                        raise RunnerError(
                            f"stack {i}: via pitch/d_drill/t_plate must be > 0"
                        )
                    if vd / 2 + vt > vp / 2:
                        raise RunnerError(
                            f"stack {i}: via barrels overlap (d_drill/2 + t_plate > pitch/2)"
                        )
                    via = {"pitch": vp, "d_drill": vd, "t_plate": vt}
                st.append(
                    pcb_layer(
                        t,
                        cf,
                        via,
                        k_board=K["fr4"] if k_board is None else float(k_board),
                        k_board_xy=K["fr4_xy"]
                        if k_board_xy is None
                        else float(k_board_xy),
                        name=name,
                    )
                )
            else:
                raise RunnerError(f"stack {i}: unknown kind {kind!r}")

        def _rects(entries, what):
            if not entries:
                raise RunnerError(f"{what} must be a non-empty list")
            out = []
            for j, x in enumerate(entries):
                xc, yc, c, d = (
                    _num(x.get(q), f"{what} {j} {q}") for q in ("xc", "yc", "c", "d")
                )
                if c <= 0 or d <= 0:
                    raise RunnerError(f"{what} {j}: c/d must be > 0")
                if xc - c / 2 < 0 or xc + c / 2 > a or yc - d / 2 < 0 or yc + d / 2 > b:
                    raise RunnerError(f"{what} {j}: rect must lie inside the plate")
                out.append(Rect(xc, yc, c, d, str(x.get("name", ""))))
            return out

        src = _rects(sources, "sources")
        tgt = None if targets is None else _rects(targets, "targets")
        if converged:
            R, n_used = rmatrix_converged(a, b, st, h, src, tgt, nterms=nt, rtol=rtol)
            reached = n_used < 3200
        else:
            R, n_used = rmatrix(a, b, st, h, src, tgt, nterms=nt), nt
            reached = True
        out: dict = {
            "ok": True,
            "R_thermal_kpw": [[float(x) for x in row] for row in np.atleast_2d(R)],
            "nterms_used": int(n_used),
            "converged": bool(reached),
        }
        if len(src) == 1:
            z0 = float(stack_impedance(np.asarray([0.0]), st, h)[0])
            r1 = z0 / (a * b)
            out["R_1d_kpw"] = float(r1)
            out["R_s_kpw"] = float(float(R[0, 0]) - r1)
        if via_k is not None:
            vp = _num(via_k.get("pitch"), "via_k.pitch")
            vd = _num(via_k.get("d_drill"), "via_k.d_drill")
            vt = _num(via_k.get("t_plate"), "via_k.t_plate")
            if vp <= 0 or vd <= 0 or vt <= 0:
                raise RunnerError("via_k pitch/d_drill/t_plate must be > 0")
            if vd / 2 + vt > vp / 2:
                raise RunnerError(
                    "via_k: barrels overlap (d_drill/2 + t_plate > pitch/2)"
                )
            out["via_field_k_w_per_m_k"] = float(via_field_k(vp, vd, vt))
        return out

    @_logged
    def thermal_grid(
        self,
        boxes: list,
        domain: list,
        k: dict,
        holes: list | None = None,
        h_max_mm: float = 1.0,
        dz_max_mm: float = 1.0,
        flux: list | None = None,
        source: list | None = None,
        robin: list | None = None,
        probes: list | None = None,
        face_means: list | None = None,
        solve_tol: float = 1e-4,
        maxit: int = 60,
    ):
        """2.5D finite-volume thermal network via power_electronics_mcp.modules.thermal.grid .

        COORDINATES IN mm (stackmesh convention - unlike most other tools). boxes: [{name, x0, x1,
        y0, y1, z0, z1, nz?}] (nz: integer >= 1 sub-layers across the box's z range; several boxes
        may share a name - the same body rasterised in list order); domain: [X0, X1, Y0, Y1, Z0,
        Z1] mm; k: {name: W/(m K) or (kx, ky, kz) orthotropic} (hole bodies need no k); holes: body
        names treated as removed, default ['air'] = the removed background (pass [] only when the
        background 'air' has a k entry); h_max_mm/dz_max_mm: mesh refinement. BCs: flux [{body,
        side (xmin..zmax), p_w, name?}] - face names must be globally unique (two fluxes on one
        body default to the same name; give distinct names), source [{body, p_w}] (volumetric),
        robin [{bodies: [names] | '*', sides: [...], h (scalar or strictly-increasing [[t_c, h]]
        table), t_ext_c, name}] (sides may include 'hole'). Returns the mean SURFACE temperature of
        every flux face (half-cell corrected), the heat out per robin face (q_w), probe
        temperatures, node count, Picard iterations and the convergence flag - True only when the
        loop exited early on the tolerance; iterations == maxit means the loop used its full
        budget (power-electronics-mcp does not expose the stopping condition, so a fixed point reached exactly on
        the last allowed iteration is reported conservative False). face_means requests power-electronics-mcp's
        face_mean for other faces: surface temperature for flux faces, CELL-CENTER for robin
        faces."""
        from power_electronics_mcp.modules.layout.stackmesh import Box
        from power_electronics_mcp.modules.thermal.grid import Grid

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if len(domain) != 6:
            raise RunnerError("domain must be [X0, X1, Y0, Y1, Z0, Z1]")
        X0, X1, Y0, Y1, Z0, Z1 = (_num(x, "domain") for x in domain)
        if not (X1 > X0 and Y1 > Y0 and Z1 > Z0):
            raise RunnerError("domain must have positive extents")
        if not boxes:
            raise RunnerError("boxes must be a non-empty list")
        if not k:
            raise RunnerError("k must be a non-empty dict of body conductivities")
        bx = []
        names = set()
        for i, b in enumerate(boxes):
            name = str(b.get("name", ""))
            if not name:
                raise RunnerError(f"box {i}: name required")
            names.add(name)
            vals = {
                q: _num(b.get(q), f"box {i} {q}")
                for q in ("x0", "x1", "y0", "y1", "z0", "z1")
            }
            if not (
                vals["x1"] > vals["x0"]
                and vals["y1"] > vals["y0"]
                and vals["z1"] > vals["z0"]
            ):
                raise RunnerError(f"box {i}: x1/x0, y1/y0, z1/z0 must be increasing")
            if not (
                X0 <= vals["x0"]
                and vals["x1"] <= X1
                and Y0 <= vals["y0"]
                and vals["y1"] <= Y1
                and Z0 <= vals["z0"]
                and vals["z1"] <= Z1
            ):
                raise RunnerError(f"box {i} ({name!r}) lies outside the domain")
            nz = b.get("nz")
            if nz is not None:
                nzv = _num(nz, f"box {i} nz")
                if nzv < 1 or nzv != int(nzv):
                    raise RunnerError(f"box {i}: nz must be an integer >= 1")
            bx.append(
                Box(
                    name,
                    vals["x0"],
                    vals["x1"],
                    vals["y0"],
                    vals["y1"],
                    vals["z0"],
                    vals["z1"],
                    nz=None if nz is None else int(nzv),
                )
            )
        kk = {}
        for nm, kv in k.items():
            if isinstance(kv, (list, tuple)):
                if len(kv) != 3:
                    raise RunnerError(
                        f"k[{nm!r}] orthotropic form must be (kx, ky, kz)"
                    )
                v = tuple(_num(x, f"k[{nm!r}]") for x in kv)
                if any(x <= 0 for x in v):
                    raise RunnerError(f"k[{nm!r}] must be > 0")
                kk[nm] = v
            else:
                v = _num(kv, f"k[{nm!r}]")
                if v <= 0:
                    raise RunnerError(f"k[{nm!r}] must be > 0")
                kk[nm] = v
        holes = ["air"] if holes is None else list(holes)
        hole_unknown = [h for h in holes if h not in names and h != "air"]
        if hole_unknown:
            raise RunnerError(
                f"holes {hole_unknown} are not box names (the background body is 'air')"
            )
        active_names = names - set(holes)
        if "air" not in holes and "air" not in kk:
            active_names.add("air")
        missing = sorted(active_names - set(kk))
        if missing:
            raise RunnerError(f"missing conductivity for bodies {missing}")
        hmax = _num(h_max_mm, "h_max_mm")
        dzmax = _num(dz_max_mm, "dz_max_mm")
        if hmax <= 0 or dzmax <= 0:
            raise RunnerError("h_max_mm and dz_max_mm must be > 0")
        try:
            g = Grid(
                bx,
                (X0, X1, Y0, Y1, Z0, Z1),
                kk,
                holes=tuple(holes),
                h_max=hmax,
                dz_max=dzmax,
            )
        except (KeyError, ValueError) as e:
            raise RunnerError(str(e)) from e

        VALID_SIDES = {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax", "hole"}
        try:
            face_names = {}
            for i, f in enumerate(flux or []):
                body, side = str(f.get("body", "")), str(f.get("side", ""))
                if body not in names or side not in VALID_SIDES:
                    raise RunnerError(
                        f"flux {i}: body must be a box name, side one of {sorted(VALID_SIDES)}"
                    )
                p = _num(f.get("p_w"), f"flux {i} p_w")
                if p <= 0:
                    raise RunnerError(f"flux {i}: p_w must be > 0")
                nm = str(f.get("name")) if f.get("name") else f"flux:{body}"
                if nm in face_names:
                    raise RunnerError(
                        f"flux {i}: face name {nm!r} collides with {face_names[nm]} - "
                        "give distinct names (two fluxes on one body default to the same name)"
                    )
                face_names[nm] = f"flux {i}"
                g.flux(body, side, p, name=nm)
            for i, s in enumerate(source or []):
                body = str(s.get("body", ""))
                if body not in names:
                    raise RunnerError(f"source {i}: body must be a box name")
                p = _num(s.get("p_w"), f"source {i} p_w")
                if p <= 0:
                    raise RunnerError(f"source {i}: p_w must be > 0")
                g.source(body, p)
            for i, rb in enumerate(robin or []):
                bodies = rb.get("bodies")
                if bodies != "*" and (
                    not isinstance(bodies, (list, tuple))
                    or not bodies
                    or any(b not in names for b in bodies)
                ):
                    raise RunnerError(f"robin {i}: bodies must be '*' or box names")
                sides_r = rb.get("sides")
                if (
                    not isinstance(sides_r, (list, tuple))
                    or not sides_r
                    or any(s not in VALID_SIDES for s in sides_r)
                ):
                    raise RunnerError(
                        f"robin {i}: sides must be a non-empty list of {sorted(VALID_SIDES)}"
                    )
                nm = str(rb.get("name", ""))
                if not nm:
                    raise RunnerError(f"robin {i}: name required")
                if nm in face_names:
                    raise RunnerError(
                        f"robin {i}: name {nm!r} collides with {face_names[nm]}"
                    )
                face_names[nm] = f"robin {i}"
                hh = rb.get("h")
                if isinstance(hh, (list, tuple)):
                    if not hh or any(
                        not isinstance(x, (list, tuple)) or len(x) != 2 for x in hh
                    ):
                        raise RunnerError(
                            f"robin {i}: h table must be a list of [t_c, h] pairs"
                        )
                    if any(_num(x[1], f"robin {i} h") <= 0 for x in hh):
                        raise RunnerError(f"robin {i}: h table entries must have h > 0")
                    hh = [
                        [
                            _num(x[0], f"robin {i} h table t"),
                            _num(x[1], f"robin {i} h table h"),
                        ]
                        for x in hh
                    ]
                    if any(hh[j][0] >= hh[j + 1][0] for j in range(len(hh) - 1)):
                        raise RunnerError(
                            f"robin {i}: h table temperatures must be strictly increasing"
                        )
                else:
                    hh = _num(hh, f"robin {i} h")
                    if hh <= 0:
                        raise RunnerError(f"robin {i}: h must be > 0")
                g.robin(
                    bodies,
                    list(sides_r),
                    hh,
                    _num(rb.get("t_ext_c"), f"robin {i} t_ext_c"),
                    nm,
                )
        except ValueError as e:
            raise RunnerError(str(e)) from e
        tol = _num(solve_tol, "solve_tol")
        mi = int(_num(maxit, "maxit"))
        if tol <= 0 or mi < 1:
            raise RunnerError("solve_tol must be > 0 and maxit >= 1")
        r = g.solve(tol=tol, maxit=mi)
        mean_t = {}
        for f in g.faces:
            if f.kind == "flux":
                mean_t[f.name] = float(r.face_mean(f.name))
        for nm in face_means or []:
            if not any(f.name == str(nm) for f in g.faces):
                raise RunnerError(f"face_means: unknown face {nm!r}")
            mean_t[str(nm)] = float(r.face_mean(str(nm)))
        probes_c = []
        for p in probes or []:
            if len(p) != 3:
                raise RunnerError(f"probe {p!r} must be [x, y, z]")
            px, py, pz = (_num(q, "probe") for q in p)
            if not (X0 <= px <= X1 and Y0 <= py <= Y1 and Z0 <= pz <= Z1):
                raise RunnerError(f"probe {p!r} lies outside the domain")
            try:
                probes_c.append(float(r.probe((px, py, pz))))
            except ValueError as e:
                raise RunnerError(str(e)) from e
        return {
            "ok": True,
            "mean_t_c": mean_t,
            "q_w": {k: float(v) for k, v in r.Q.items()},
            "probes_c": probes_c,
            "nodes": int(g.n),
            "iterations": int(r.iters),
            "converged": bool(r.iters < mi),
        }

    @_logged
    def thermal_electrothermal(
        self,
        r_th_kw: dict,
        p_fixed_w: dict,
        k_per_k: dict,
        t_ref_c: dict,
        t_amb_c: float,
        t0_c: dict,
        tol: float = 0.2,
        max_pass: int = 20,
        relax: float = 1.0,
        t_abort_c: float = 400.0,
    ):
        """Electro-thermal fixed point via power_electronics_mcp.modules.thermal.electrothermal.loop (cell-thermal stage 5).

        Node model: T = t_amb_c + r_th_kw*P and P = p_fixed_w + k_per_k*(T - t_ref_c) per node
        (the linear T-dependent loss is how SiC R_DS(on) rising with temperature is captured).
        t0_c: starting temperatures. The fixed point is solved by successive substitution with
        under-relaxation (relax); thermal RUN-AWAY is a RESULT (converged False with a reason),
        never an error - a node exceeding t_abort_c or non-shrinking increments reports runaway."""
        from power_electronics_mcp.modules.thermal.electrothermal import loop

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        keys = sorted(
            set(r_th_kw) | set(p_fixed_w) | set(k_per_k) | set(t_ref_c) | set(t0_c)
        )
        if not keys:
            raise RunnerError("at least one node is required")
        for name, d in (
            ("r_th_kw", r_th_kw),
            ("p_fixed_w", p_fixed_w),
            ("k_per_k", k_per_k),
            ("t_ref_c", t_ref_c),
            ("t0_c", t0_c),
        ):
            for k, v in d.items():
                if not isinstance(k, str) or not k:
                    raise RunnerError(f"{name} keys must be non-empty strings")
                _num(v, f"{name}[{k}]")
        for k in keys:
            if (
                k not in r_th_kw
                or k not in p_fixed_w
                or k not in k_per_k
                or k not in t_ref_c
                or k not in t0_c
            ):
                raise RunnerError(
                    f"node {k!r} must appear in all of r_th_kw/p_fixed_w/k_per_k/t_ref_c/t0_c"
                )
            if _num(r_th_kw[k], f"r_th_kw[{k}]") <= 0:
                raise RunnerError(f"r_th_kw[{k}] must be > 0")
        ta = _num(t_amb_c, "t_amb_c")
        if _num(tol, "tol") <= 0:
            raise RunnerError("tol must be > 0")
        if _num(max_pass, "max_pass") < 1:
            raise RunnerError("max_pass must be >= 1")
        if _num(relax, "relax") <= 0 or _num(relax, "relax") > 1.0:
            raise RunnerError("relax must be in (0, 1]")
        if _num(t_abort_c, "t_abort_c") <= 0:
            raise RunnerError("t_abort_c must be > 0")

        rth = {k: float(r_th_kw[k]) for k in keys}
        pfix = {k: float(p_fixed_w[k]) for k in keys}
        kk = {k: float(k_per_k[k]) for k in keys}
        tref = {k: float(t_ref_c[k]) for k in keys}

        def thermal(P: dict) -> dict:
            return {k: ta + rth[k] * P.get(k, 0.0) for k in keys}

        def losses(T: dict) -> dict:
            return {k: pfix[k] + kk[k] * (T.get(k, tref[k]) - tref[k]) for k in keys}

        T0 = {k: float(t0_c[k]) for k in keys}
        res = loop(
            thermal,
            losses,
            T0,
            tol=tol,
            max_pass=max_pass,
            relax=relax,
            T_abort=t_abort_c,
        )
        return {
            "ok": True,
            "converged": bool(res["converged"]),
            "reason": res["reason"],
            "T": {k: float(v) for k, v in res["T"].items()},
            "P": {k: float(v) for k, v in res["P"].items()},
            "passes": int(res["passes"]),
        }

    @_logged
    def thermal_uncertainty(
        self,
        params: list[dict],
        model: str,
        n: int = 1000,
        seed: int = 1,
        q: list | tuple = (5, 50, 95),
        output_name: str = "y",
    ):
        """LHS uncertainty propagation via power_electronics_mcp.modules.thermal.uncertainty .

        params: [{name, nominal, dist ('fixed'/'normal'/'lognormal'/'uniform'/'triangular'), spread,
        lo?, hi?}] - 'spread' is the relative sigma for normal (nominal*(1+spread*N)) and the factor
        for lognormal; uniform/triangular use lo/hi. model: a LINEAR COMBINATION of the parameter
        names, e.g. 'x + 10*y' (coefficients and +/- only - the power-electronics-mcp API needs a Python callable,
        which cannot cross MCP; a whitelisted grammar is a future extension). The model's single
        output is evaluated over n LHS samples at the given seed, returning the requested percentiles
        and a one-at-a-time tornado (q=(0.05, 0.95) points, others nominal, sorted by |swing|).
        Fixed params are held at nominal in the tornado."""
        import re as _re

        from power_electronics_mcp.modules.thermal.uncertainty import (
            Param,
            band,
            propagate,
            tornado,
        )

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not params:
            raise RunnerError("params must be a non-empty list")
        ps, seen = [], set()
        for i, p in enumerate(params):
            name = str(p.get("name", ""))
            if not _re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise RunnerError(
                    f"param {i}: name must be an identifier, got {name!r}"
                )
            if name in seen:
                raise RunnerError(f"param {i}: duplicate name {name!r}")
            seen.add(name)
            dist = str(p.get("dist", ""))
            if dist not in ("fixed", "normal", "lognormal", "uniform", "triangular"):
                raise RunnerError(f"param {name!r}: bad dist {dist!r}")
            nominal = _num(p.get("nominal"), f"{name} nominal")
            spread = _num(p.get("spread", 0.0), f"{name} spread")
            lo = None if p.get("lo") is None else _num(p.get("lo"), f"{name} lo")
            hi = None if p.get("hi") is None else _num(p.get("hi"), f"{name} hi")
            if spread < 0:
                raise RunnerError(f"param {name!r}: spread must be >= 0")
            if dist == "lognormal" and spread <= 0:
                raise RunnerError(f"param {name!r}: lognormal needs spread > 0")
            if dist in ("uniform", "triangular"):
                if lo is None or hi is None or hi <= lo:
                    raise RunnerError(f"param {name!r}: {dist} needs lo < hi")
                if nominal < lo or nominal > hi:
                    raise RunnerError(f"param {name!r}: nominal must lie in [lo, hi]")
            ps.append(Param(name, nominal, dist, spread, lo, hi))
        if not isinstance(model, str) or not model.strip():
            raise RunnerError("model must be a non-empty linear-combination string")
        s = _re.sub(r"\s+", "", model)
        if not s.startswith(("+", "-")):
            s = "+" + s
        parts = _re.split(r"([+-])", s)
        coeffs = {}
        for i in range(1, len(parts), 2):
            sign, body = parts[i], parts[i + 1]
            m = _re.fullmatch(
                r"(?:(\d+(?:\.\d+)?|\.\d+)\*)?([A-Za-z_][A-Za-z0-9_]*)", body
            )
            if m is None:
                raise RunnerError(f"model {model!r}: bad term {body!r}")
            coef, name = m.group(1), m.group(2)
            if name not in seen:
                raise RunnerError(f"model {model!r}: unknown parameter {name!r}")
            c = 1.0 if coef is None else float(coef)
            coeffs[name] = coeffs.get(name, 0.0) + (-c if sign == "-" else c)
        if not coeffs:
            raise RunnerError(
                f"model {model!r} must be a linear combination like 'x + 10*y'"
            )
        n_i = int(_num(n, "n"))
        if n_i < 2:
            raise RunnerError("n must be >= 2")
        seed_i = int(seed)
        qq = [_num(x, "q") for x in q]
        if not qq or any(x <= 0 or x >= 100 for x in qq):
            raise RunnerError("q must contain values in (0, 100)")
        out_name = str(output_name)

        def _model(s):
            return {out_name: sum(c * s[name] for name, c in coeffs.items())}

        S = propagate(_model, ps, n=n_i, seed=seed_i)
        vals = S[out_name]
        if len(vals) != n_i:
            raise RunnerError("model produced fewer samples than n")
        return {
            "ok": True,
            "lhs_n": n_i,
            "band": {f"q{x:g}": float(v) for x, v in zip(qq, band(vals, tuple(qq)))},
            "tornado": [
                {
                    "name": nm,
                    "out_at_lo": float(lo_),
                    "out_at_hi": float(hi_),
                    "swing": float(sw),
                }
                for nm, lo_, hi_, sw in tornado(_model, ps, out_name)
            ],
        }


def thermal_zth(
    t,
    t_s: list[float],
    z_kw: list[float],
    n_max: int = 6,
) -> dict[str, Any]:
    """Transient thermal impedance Z_th(t): Foster fit + Foster-to-Cauer conversion .

    Fit Z(t) = sum R_i (1 - exp(-t/tau_i)) with up to n_max terms (NNLS + refinement, <= 2 % fit error for
    t >= 1 ms - verified V6.2), then convert to the chainable Cauer ladder (R_k series, C_k to reference).
    The Cauer ladder can be CHAINED (e.g. datasheet Z_jc + cell Z_ca); Foster terms only sum when the
    downstream impedance is ideal (heat sink at fixed T). Feed it a Z_th(t) curve from a measurement, a grid
    step response, or a datasheet. Raises on degenerate input (t <= 0, z <= 0, n_max < 1)."""
    try:
        return t.thermal_zth(list(t_s), list(z_kw), n_max)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def thermal_spreading(
    t,
    a_m: float,
    b_m: float,
    h_bottom: float,
    stack: list[dict],
    sources: list[dict],
    targets: list[dict] | None = None,
    nterms: int = 200,
    converged: bool = True,
    rtol: float = 1e-3,
    via_k: dict | None = None,
) -> dict[str, Any]:
    """Layered-plate spreading resistance via power_electronics_mcp.modules.thermal.spreading .

    a_m/b_m plate size (m); h_bottom bottom film coefficient (W/(m2 K), > 0). stack top -> bottom:
    {kind: layer, t_m, k, k_xy?}, {kind: contact, r_m2k_w}, {kind: solder, t_m?, void?},
    {kind: tim, blt_m, k, r_contact_m2k_w?}, {kind: pcb, t_m, cu_fraction?, via?{pitch, d_drill,
    t_plate}, k_board?, k_board_xy?}. sources/targets [{xc, yc, c, d}] (m) must lie inside the
    plate, targets default = sources. Returns the R matrix (K/W), the single-source R_1d/R_s
    breakdown (sums exactly to the self resistance), the via-field effective k on a via_k query,
    and the convergence status. converged: term-doubling until relative change < rtol."""
    try:
        return t.thermal_spreading(
            a_m,
            b_m,
            h_bottom,
            stack,
            sources,
            targets,
            nterms,
            converged,
            rtol,
            via_k,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def thermal_grid(
    t,
    boxes: list,
    domain: list,
    k: dict,
    holes: list | None = None,
    h_max_mm: float = 1.0,
    dz_max_mm: float = 1.0,
    flux: list | None = None,
    source: list | None = None,
    robin: list | None = None,
    probes: list | None = None,
    face_means: list | None = None,
    solve_tol: float = 1e-4,
    maxit: int = 60,
) -> dict[str, Any]:
    """2.5D finite-volume thermal network via power_electronics_mcp.modules.thermal.grid .

    COORDINATES IN mm (stackmesh convention - unlike most other tools). boxes [{name, x0..z1,
    nz?}] (several boxes may share a name; nz integer >= 1), domain [X0..Z1] mm, k {name:
    W/(m K) | (kx, ky, kz)} (hole bodies need no k), holes (default ['air'] = removed
    background; [] only when 'air' has a k). BCs: flux [{body, side (xmin..zmax), p_w, name?}]
    - face names globally unique, source [{body, p_w}], robin [{bodies: [names] | '*', sides
    (incl. 'hole'), h scalar or strictly-increasing [[t_c, h]], t_ext_c, name}]. Returns the
    mean surface temperature of every flux face, heat out per robin face (q_w), probe
    temperatures, node count, iterations and the convergence flag (True only on an early
    tolerance exit; == maxit means the full budget was used - power-electronics-mcp does not expose the
    stopping condition). face_means gives power-electronics-mcp's face_mean: surface for flux faces, cell-center
    for robin faces."""
    try:
        return t.thermal_grid(
            boxes,
            domain,
            k,
            holes,
            h_max_mm,
            dz_max_mm,
            flux,
            source,
            robin,
            probes,
            face_means,
            solve_tol,
            maxit,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def thermal_electrothermal(
    t,
    r_th_kw: dict,
    p_fixed_w: dict,
    k_per_k: dict,
    t_ref_c: dict,
    t_amb_c: float,
    t0_c: dict,
    tol: float = 0.2,
    max_pass: int = 20,
    relax: float = 1.0,
    t_abort_c: float = 400.0,
) -> dict[str, Any]:
    """Electro-thermal fixed point via power_electronics_mcp.modules.thermal.electrothermal.loop (cell-thermal stage 5).

    Per-node model: T = t_amb_c + r_th_kw*P and P = p_fixed_w + k_per_k*(T - t_ref_c) - the
    linear T-dependent loss captures SiC R_DS(on) rising with temperature. t0_c: starting
    temperatures; tol/max_pass/relax control the successive-substitution convergence. Thermal
    RUN-AWAY is a RESULT (converged False with a reason), never an error. Returns converged,
    reason, final T and P per node, and pass count."""
    try:
        return t.thermal_electrothermal(
            r_th_kw,
            p_fixed_w,
            k_per_k,
            t_ref_c,
            t_amb_c,
            t0_c,
            tol,
            max_pass,
            relax,
            t_abort_c,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def thermal_uncertainty(
    t,
    params: list[dict],
    model: str,
    n: int = 1000,
    seed: int = 1,
    q: list | tuple = (5, 50, 95),
    output_name: str = "y",
) -> dict[str, Any]:
    """LHS uncertainty propagation via power_electronics_mcp.modules.thermal.uncertainty .

    params: [{name, nominal, dist ('fixed'/'normal'/'lognormal'/'uniform'/'triangular'), spread,
        lo?, hi?}]. model: a LINEAR COMBINATION of the parameter names, e.g. 'x + 10*y' (the power-electronics-mcp
    API needs a Python callable which cannot cross MCP; coefficients and +/- only). Evaluates the
    model over n LHS samples at the given seed and returns the requested percentiles plus a
    one-at-a-time tornado (q=0.05/0.95 points, others at nominal, sorted by |swing|); fixed
    params stay at nominal in the tornado."""
    try:
        return t.thermal_uncertainty(params, model, n, seed, q, output_name)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def elmer_thermal(
    t,
    bodies: list[dict],
    k_wmk: dict,
    sources_w: dict,
    bcs: list[dict],
    probes_mm: list[list],
    h_edge_mm: float = 2.0,
    h_max_mm: float = 2.0,
    dz_max_mm: float = 0.5,
) -> dict[str, Any]:
    """Steady-state thermal FEM via power_electronics_mcp.modules.solvers.elmer (Elmer HeatSolver on a stackmesh mesh).

    Bodies are [{name, x0, x1, y0, y1, z0, z1}] in MILLIMETRES (matching Elmer's Coordinate
    Scaling = 0.001); k_wmk = body name -> conductivity (W/mK); sources_w = body name -> volumetric
    heat source (W/m3); bcs = [{name, targets, flux_w_m2 | h_wm2k, t_ext_c}] (targets are stackmesh
    boundary names like 'zmax:cu'); probes_mm = list of (x, y, z) mm. Every numeric value and name is
    validated before any solver call - a bad value raises, nothing reaches the SIF unvalidated.
    Elmer heat is the reference model (thermal.cell-models: <= 5 % vs the 2.5D network); returns probe
    temperatures and boundary mean temperatures. Requires the Elmer toolchain (ElmerSolver) AND gmsh on
    PATH - without them the tool returns a clear error, never a fake temperature."""
    try:
        return t.elmer_thermal(
            bodies, k_wmk, sources_w, bcs, probes_mm, h_edge_mm, h_max_mm, dz_max_mm
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


TOOLS = [
    thermal_zth,
    thermal_spreading,
    thermal_grid,
    thermal_electrothermal,
    thermal_uncertainty,
    elmer_thermal,
]
