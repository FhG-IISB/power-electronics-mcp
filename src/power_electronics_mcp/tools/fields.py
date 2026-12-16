"fields tools: implementations (Tools mixin) + MCP wrappers."

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from power_electronics_mcp.runner import RunnerError, _resolve_bin
from power_electronics_mcp.tools._base import _logged, _np, _require_out_dir


class FieldsTools:
    @_logged
    def elmer_magnetics(
        self,
        core: str,
        mu_r: float,
        conductors: list[dict],
        cases: dict,
        axisym: bool = False,
        ranks: int = 1,
        timeout_s: int = 3600,
        out_dir: str | None = None,
    ):
        """FEM magnetostatics of a PQ core via lepy.elmer .

        core: bundled PQ core name (pq40_40_tdk, pq50_50_tdk). conductors: winding regions in the
        r-z meridian (metres) - each {winding, shape: 'rect'|'disk', ...} with rect (r0,r1,z0,z1) or
        disk (r,z,radius) fields. cases: {case_name: {winding: amp_turns}}; one mesh, superposable
        fields (run_cases). axisym=True: 2D AxiModel surrogate; False: 3D revolve (for_core), which
        auto-runs the lepy magcheck physics gates (energy, core coherence, J-fix leakage)."""
        import re as _re
        import shutil as _shutil
        import tempfile as _tempfile
        import time as _time

        from lepy.elmer.magcheck import ElmerPhysicsError
        from lepy.elmer.run import ElmerBusy, ElmerRunError, SifError
        from lepy.elmer.sifcheck import resolve_prefix
        from lepy.magnetics.axi2d import Disk, Rect
        from lepy.magnetics.cores import PQCore

        _ident = _re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not _ident.fullmatch(str(core)):
            raise RunnerError(
                f"bad core name {core!r} (must match [A-Za-z_][A-Za-z0-9_]*)"
            )
        base = self.kb / "components" / "magnetics" / "cores" / "pq"
        yaml_path = (base / f"{core}.yaml").resolve()
        if not yaml_path.is_relative_to(base.resolve()) or not yaml_path.is_file():
            raise RunnerError(f"core {core!r} not found in the bundled PQ core data")
        mur = _num(mu_r, "mu_r")
        if mur <= 1.0:
            raise RunnerError("mu_r must be > 1")
        if not conductors:
            raise RunnerError("conductors must be a non-empty list")
        if not cases:
            raise RunnerError("cases must be a non-empty dict")
        if not isinstance(axisym, bool):
            raise RunnerError("axisym must be a bool")
        if ranks < 1 or ranks > 6:
            raise RunnerError("ranks must be in 1..6 (lepy resources rule)")
        if timeout_s <= 0:
            raise RunnerError("timeout_s must be > 0")
        names = []
        cond: dict[str, list] = {}
        for c in conductors:
            w = c.get("winding")
            if not _ident.fullmatch(str(w)):
                raise RunnerError(f"bad winding name {w!r} in conductor {c!r}")
            shape = c.get("shape")
            if shape == "rect":
                shp = Rect(
                    _num(c.get("r0"), "r0"),
                    _num(c.get("r1"), "r1"),
                    _num(c.get("z0"), "z0"),
                    _num(c.get("z1"), "z1"),
                )
                if not (shp.r1 > shp.r0 and shp.z1 > shp.z0):
                    raise RunnerError(f"conductor {c!r}: need r1>r0 and z1>z0")
            elif shape == "disk":
                shp = Disk(
                    _num(c.get("r"), "r"),
                    _num(c.get("z"), "z"),
                    _num(c.get("radius"), "radius"),
                )
                if shp.radius <= 0:
                    raise RunnerError(f"conductor {c!r}: radius must be > 0")
            else:
                raise RunnerError(f"conductor {c!r}: shape must be 'rect' or 'disk'")
            cond.setdefault(str(w), []).append(shp)
            if str(w) not in names:
                names.append(str(w))
        known = set(names)
        for case_name, nis in cases.items():
            if not _ident.fullmatch(str(case_name)):
                raise RunnerError(f"bad case name {case_name!r}")
            if not nis:
                raise RunnerError(f"case {case_name!r}: empty excitation map")
            for w, n in nis.items():
                if str(w) not in known:
                    raise RunnerError(
                        f"case {case_name!r}: winding {w!r} not in conductors ({sorted(known)})"
                    )
                if _num(n, f"case {case_name} amp-turns {w}") <= 0:
                    raise RunnerError(
                        f"case {case_name!r}: amp-turns for {w!r} must be > 0"
                    )
        _pref = resolve_prefix()
        _solver = (_pref / "bin" / "ElmerSolver") if _pref is not None else None
        if (_solver is None or not _solver.is_file()) and _shutil.which(
            "ElmerSolver"
        ) is None:
            return {
                "ok": False,
                "error": "Elmer FEM is not installed (set LEPY_ELMER_PREFIX or put ElmerSolver on PATH)",
            }
        try:
            import gmsh  # noqa: F401  rev3d/axi2d mesh through the Python module, not a CLI
            import meshio  # noqa: F401  rev3d/axi2d post-process through meshio
        except ImportError as e:
            return {
                "ok": False,
                "error": f"magnetics mesh deps unavailable (gmsh/meshio): {e}",
            }
        try:
            pc = PQCore.from_yaml(yaml_path)
        except Exception as e:
            raise RunnerError(f"core {core!r}: cannot load: {e}") from e
        with _tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            t0 = _time.time()
            try:
                if axisym:
                    from lepy.magnetics.axi2d import AxiModel

                    a_legs = 4 * pc.leg().area_q1()
                    r_o = float(np.sqrt((pc.E / 2) ** 2 + a_legs / np.pi))
                    core_rects = [
                        Rect(0, pc.r_post, -pc.D, pc.D),
                        Rect(pc.E / 2, r_o, -pc.D, pc.D),
                        Rect(0, r_o, pc.D, pc.B),
                        Rect(0, r_o, -pc.B, -pc.D),
                    ]
                    res = AxiModel(
                        core=core_rects, mu_r=mur, conductors=cond, h_cond=0.1e-3
                    ).run(wd, {str(k): v for k, v in cases.items()})
                    case_out = {str(k): dict(v) for k, v in res.items() if k != "nodes"}
                    gates = None  # 2D MagnetoDynamics2D: no WhitneyAV auto-gate
                else:
                    from lepy.magnetics.rev3d import for_core

                    m = for_core(pc, cond, mur)
                    res = m.run_cases(
                        wd, {str(k): v for k, v in cases.items()}, ranks=ranks
                    )
                    case_out = {str(k): dict(v) for k, v in res.items()}
                    gates = {"auto": "magcheck ran inside solve() (raise on failure)"}
                out = {}
                for case_name, d in case_out.items():
                    w = {k: v for k, v in d.items()}
                    nis = cases[case_name]
                    if len(nis) == 1:
                        i_t = float(next(iter(nis.values())))
                        w["L_H"] = float(2 * d["W"] / i_t**2)
                    out[case_name] = w
                l_h = None
                if all(len(cases[n]) == 1 for n in cases):
                    l_h = out[next(iter(out))]["L_H"]
            except ElmerPhysicsError as e:
                return {"ok": False, "error": f"magcheck gate failed: {e}", "cases": {}}
            except (SifError, ElmerRunError, ElmerBusy) as e:
                return {
                    "ok": False,
                    "error": f"magnetics solve failed: {e}",
                    "cases": {},
                }
            artifacts = []
            if out_dir is not None:
                dest = _require_out_dir(out_dir, self.kb)
                dest.mkdir(parents=True, exist_ok=True)
                for f in wd.iterdir():
                    if f.is_dir() and f.name == "m":
                        (dest / "m").mkdir(exist_ok=True)
                        for mf in f.iterdir():
                            (dest / "m" / mf.name).write_bytes(mf.read_bytes())
                        artifacts.append(str(dest / "m"))
                    elif f.is_file():
                        (dest / f.name).write_bytes(f.read_bytes())
                        artifacts.append(str(dest / f.name))
            return {
                "ok": True,
                "cases": out,
                "L_H": l_h,
                "axisym": axisym,
                "gates": gates,
                "solve_s": round(_time.time() - t0, 1),
                "artifacts": artifacts,
            }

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
        """FEM steady-state thermal via lepy.elmer ."""
        import re
        import shutil
        import tempfile

        from lepy.thermal.elmerheat import BC, HeatCase

        _ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not bodies:
            raise RunnerError("bodies must be a non-empty list")
        if h_edge_mm <= 0 or h_max_mm <= 0 or dz_max_mm <= 0:
            raise RunnerError("h_edge_mm, h_max_mm, dz_max_mm must all be > 0")
        try:
            from lepy.layout.stackmesh import Box, build
        except ImportError as e:
            raise RunnerError(f"stackmesh unavailable: {e}") from e
        bl = []
        for b in bodies:
            try:
                name = b.get("name", "body")
                if not _ident.fullmatch(str(name)):
                    raise RunnerError(
                        f"bad body name {name!r} (must match [A-Za-z_][A-Za-z0-9_]*)"
                    )
                bl.append(
                    Box(
                        x0=_num(b["x0"], "x0"),
                        x1=_num(b["x1"], "x1"),
                        y0=_num(b["y0"], "y0"),
                        y1=_num(b["y1"], "y1"),
                        z0=_num(b["z0"], "z0"),
                        z1=_num(b["z1"], "z1"),
                        name=str(name),
                    )
                )
            except KeyError as e:
                raise RunnerError(f"bad body {b!r}: missing {e}") from e
        if not all(b.x1 > b.x0 and b.y1 > b.y0 and b.z1 > b.z0 for b in bl):
            raise RunnerError("every body needs x1>x0, y1>y0, z1>z0")
        kk = {}
        for name, v in dict(k_wmk).items():
            if not _ident.fullmatch(str(name)):
                raise RunnerError(
                    f"bad body name {name!r} (must match [A-Za-z_][A-Za-z0-9_]*)"
                )
            kk[str(name)] = _num(v, f"k[{name}]")
            if kk[str(name)] <= 0:
                raise RunnerError(f"conductivity k[{name}] must be > 0")
        src = {}
        for name, v in dict(sources_w).items():
            if not _ident.fullmatch(str(name)):
                raise RunnerError(
                    f"bad body name {name!r} (must match [A-Za-z_][A-Za-z0-9_]*)"
                )
            src[str(name)] = _num(v, f"sources[{name}]")
            if src[str(name)] < 0:
                raise RunnerError(f"heat source sources[{name}] must be >= 0")
        bc_objs = []
        for c in bcs:
            try:
                name = str(c["name"])
                if not _ident.fullmatch(name):
                    raise RunnerError(
                        f"bad BC name {name!r} (must match [A-Za-z_][A-Za-z0-9_]*)"
                    )
                targets = [str(t) for t in c["targets"]]
                if not targets or not all(
                    not re.search(r"[\s\n\r\0]", t) for t in targets
                ):
                    raise RunnerError(
                        f"bad BC targets {c['targets']!r} (no whitespace allowed)"
                    )
                flux = (
                    None
                    if c.get("flux_w_m2") is None
                    else _num(c["flux_w_m2"], "flux_w_m2")
                )
                h = None if c.get("h_wm2k") is None else _num(c["h_wm2k"], "h_wm2k")
                if h is not None and h < 0:
                    raise RunnerError("convection h_wm2k must be >= 0")
                t_ext = _num(c.get("t_ext_c", 40.0), "t_ext_c")
                if flux is None and h is None:
                    raise RunnerError(f"BC {name} needs flux_w_m2 or h_wm2k")
                bc_objs.append(
                    BC(name=name, targets=targets, flux=flux, h=h, T_ext=t_ext)
                )
            except KeyError as e:
                raise RunnerError(f"bad BC {c!r}: missing {e}") from e
        if not bc_objs:
            raise RunnerError("bcs must be a non-empty list")
        probes = []
        for p in probes_mm:
            if len(p) != 3:
                raise RunnerError(f"each probe must be (x, y, z) mm, got {p!r}")
            probes.append(tuple(_num(x, "probe coord") for x in p))
        from lepy.elmer.sifcheck import resolve_prefix

        _pref = resolve_prefix()
        _solver = (_pref / "bin" / "ElmerSolver") if _pref is not None else None
        if (_solver is None or not _solver.is_file()) and shutil.which(
            "ElmerSolver"
        ) is None:
            return {
                "ok": False,
                "error": "Elmer FEM is not installed (set LEPY_ELMER_PREFIX or put ElmerSolver on PATH)",
            }
        try:
            import gmsh  # noqa: F401  stackmesh meshes through the Python module, not a CLI
        except ImportError:
            return {
                "ok": False,
                "error": "gmsh (python package) is not installed - the Elmer mesh cannot be built",
            }
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            xa = min(b.x0 for b in bl)
            xb = max(b.x1 for b in bl)
            ya = min(b.y0 for b in bl)
            yb = max(b.y1 for b in bl)
            za = min(b.z0 for b in bl)
            zb = max(b.z1 for b in bl)
            info = build(
                bl,
                (xa, xb, ya, yb, za, zb),
                wd / "m",
                h_edge=h_edge_mm,
                h_max=h_max_mm,
                dz_max=dz_max_mm,
            )
            hc = HeatCase(info, kk, bc_objs, sources=src, probes=probes)
            res = hc.run(wd)
            return {
                "ok": True,
                "probes_degC": {str(i): float(v) for i, v in enumerate(res["probe"])},
                "mean_degC": {k: float(v) for k, v in res["mean"].items()},
            }

    @_logged
    def fasthenry_parasitics(
        self,
        sigma: float,
        freqs_hz: list[float],
        segments: list[dict],
        nodes: list[dict] | None = None,
        ports: list[dict] | None = None,
        timeout_s: float = 300.0,
    ):
        """Loop R/L via lepy.layout.fasthenry (FastHenry 3.0.1 filaments, card ).

        sigma: conductivity S/m (SI, lepy converts for the .units mm file). freqs_hz: one or more
        frequencies (lepy writes a single .freq line - FastHenry silently drops all but the last
        otherwise). segments: [{n1, n2, w_m, h_m, nw?, nh?}] in METRES between node names; nodes:
        [{name, x, y, z}] in METRES (defaults are the segment endpoints); ports: [{n1, n2}] define
        the measured terminals. Returns per-frequency R_ohm and L_H for the first port."""
        import re as _re
        import tempfile as _tempfile

        from lepy.layout.fasthenry import Model

        _ident = _re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not segments:
            raise RunnerError("segments must be a non-empty list")
        if not freqs_hz:
            raise RunnerError("freqs_hz must be a non-empty list")
        if sigma <= 0:
            raise RunnerError("sigma must be > 0")
        fs = np.array([_num(f, "freq_hz") for f in freqs_hz], float)
        if np.any(fs <= 0):
            raise RunnerError("freqs_hz must all be > 0")
        m = Model(sigma=float(sigma))
        seen_nodes: set[str] = set()
        if nodes:
            for n in nodes:
                name = n.get("name")
                if not _ident.fullmatch(str(name)):
                    raise RunnerError(f"bad node name {name!r}")
                m.node(
                    str(name),
                    _num(n.get("x"), "x"),
                    _num(n.get("y"), "y"),
                    _num(n.get("z"), "z"),
                )
                seen_nodes.add(str(name))
        for s in segments:
            n1, n2 = str(s.get("n1")), str(s.get("n2"))
            for n in (n1, n2):
                if not _ident.fullmatch(n):
                    raise RunnerError(f"bad node name {n!r} in segment {s!r}")
            w = _num(s.get("w_m"), "w_m")
            h = _num(s.get("h_m"), "h_m")
            if not (w > 0 and h > 0):
                raise RunnerError(f"segment {s!r}: w_m and h_m must be > 0")
            for n in (n1, n2):
                if n not in seen_nodes:
                    raise RunnerError(f"segment {s!r}: node {n!r} not defined in nodes")
            m.seg(
                n1,
                n2,
                w,
                h,
                nw=int(_num(s.get("nw", 1), "nw")),
                nh=int(_num(s.get("nh", 1), "nh")),
            )
        ports_l = ports or [{"n1": segments[0]["n1"], "n2": segments[0]["n2"]}]
        for p in ports_l:
            a, b = str(p.get("n1")), str(p.get("n2"))
            for n in (a, b):
                if n not in seen_nodes:
                    raise RunnerError(f"port {p!r}: node {n!r} not defined in nodes")
            m.port(a, b)
        fasthenry = _resolve_bin("fasthenry", "LEPY_FASTHENRY_PREFIX")
        if fasthenry is None:
            return {
                "ok": False,
                "error": "fasthenry binary not found (set LEPY_FASTHENRY_PREFIX or put fasthenry on PATH; build per kb/tools/fasthenry/card.md)",
            }
        with _tempfile.TemporaryDirectory() as td:
            try:
                fz, Z = m.run(Path(td), fs.tolist(), exe=fasthenry, timeout=timeout_s)
            except (RuntimeError, OSError) as e:
                return {"ok": False, "error": f"fasthenry failed: {e}"}
        from lepy.layout.fasthenry import rl

        R, L = rl(fz, Z, 0, 0)
        return {
            "ok": True,
            "freqs_hz": [float(x) for x in fz],
            "R_ohm": [float(x) for x in R],
            "L_H": [float(x) for x in L],
        }

    @_logged
    def peec_parasitics(
        self,
        boxes: list[dict],
        f_hz: float,
        h_mm: float,
        dz_max_mm: float | None = None,
        port_gap: dict | None = None,
        port_axis: str = "z",
        timeout_s: int = 120,
    ):
        """Layout parasitic R/L via lepy.layout.peec (magnetostatic PEEC."""
        import time as _time

        from lepy.layout.peec import PEEC, voxelize
        from lepy.layout.peec.voxel import Box, PortSpec

        if f_hz <= 0.0 or h_mm <= 0.0:
            raise RunnerError("f_hz and h_mm must be > 0")
        if timeout_s <= 0:
            raise RunnerError("timeout_s must be > 0")
        if port_gap is None:
            raise RunnerError(
                "port_gap is required (a thin insulating slot across the conductor)"
            )
        if port_axis not in ("x", "y", "z"):
            raise RunnerError(f"port_axis must be 'x', 'y' or 'z', got {port_axis!r}")
        if not boxes:
            raise RunnerError("boxes must be a non-empty list")
        bl = []
        for b in boxes:
            try:
                sigma = float(b.get("sigma", 5.8e7))
                if sigma < 0:
                    raise RunnerError(f"box {b!r}: sigma must be >= 0")
                bl.append(
                    Box(
                        x0=float(b["x0"]),
                        x1=float(b["x1"]),
                        y0=float(b["y0"]),
                        y1=float(b["y1"]),
                        z0=float(b["z0"]),
                        z1=float(b["z1"]),
                        sigma=sigma,
                        name=b.get("name", ""),
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                raise RunnerError(f"bad box {b!r}: {e}") from e
        if not all(b.x1 > b.x0 and b.y1 > b.y0 and b.z1 > b.z0 for b in bl):
            raise RunnerError("every box needs x1>x0, y1>y0, z1>z0")
        # pre-allocation cost gate: estimate the voxel count from the geometry before voxelize/PEEC
        # allocate anything (a fine geometry can exhaust memory during setup - review F5)
        h = h_mm * 1e-3
        dz = h if dz_max_mm is None else dz_max_mm * 1e-3
        nx = max(int(np.ceil(max(b.x1 for b in bl) / h)) + 1, 1)
        ny = max(int(np.ceil(max(b.y1 for b in bl) / h)) + 1, 1)
        nz = max(int(np.ceil(max(b.z1 for b in bl) / dz)) + 1, 1)
        est_cells = nx * ny * nz
        est_gb = est_cells * 64 / 2**30  # ~64 B/cell of FFT work arrays (conservative)
        if est_gb * 40.0 > timeout_s:
            raise RunnerError(
                f"PEEC solve would need ~{est_gb:.1f} GB by geometry estimate (est. >{timeout_s} s at ~40 s/GB) "
                f"- refine h/dz or raise timeout_s"
            )
        try:
            g = port_gap
            ports = [
                PortSpec(
                    gap=Box(
                        x0=float(g["x0"]),
                        x1=float(g["x1"]),
                        y0=float(g["y0"]),
                        y1=float(g["y1"]),
                        z0=float(g["z0"]),
                        z1=float(g["z1"]),
                        sigma=0.0,
                        name=g.get("name", "gap"),
                    ),
                    axis=port_axis,
                )
            ]
        except (KeyError, TypeError, ValueError) as e:
            raise RunnerError(f"bad port_gap {port_gap!r}: {e}") from e
        try:
            v = voxelize(
                bl,
                h_mm * 1e-3,
                ports=ports,
                dz_max=None if dz_max_mm is None else dz_max_mm * 1e-3,
                scale=1.0,
            )
        except ValueError as e:
            raise RunnerError(f"voxelize failed: {e}") from e
        try:
            p = PEEC(v, guard=None, verbose=False)
        except ValueError as e:
            raise RunnerError(
                f"PEEC setup failed (are the port electrodes connected?): {e}"
            ) from e
        mem = float(p.peak_estimate() / 2**30)
        if mem * 40.0 > timeout_s:
            # fft-peec: ~10-80 s at 2.5 GB (roughly 40 s per GB); a synchronous solve can't be
            # interrupted, so a large estimate is rejected up front rather than hanging the session
            raise RunnerError(
                f"PEEC solve would need ~{mem:.1f} GB (est. >{timeout_s} s at ~40 s/GB) - refine h/dz or raise timeout_s"
            )
        t0 = _time.time()
        r = p.solve(f_hz)
        info = r.get("info")
        if info is not None and info != 0:
            raise RunnerError(f"PEEC GMRES did not converge (info={info})")
        return {
            "ok": True,
            "R_ohm": float(r["R"]),
            "L_H": float(r["L"]),
            "Z_ohm_complex": str(complex(r["Z"])),
            "kcl_max": float(r["kcl_max"]),
            "method": r["method"],
            "iters": int(r["iters"]),
            "solve_s": round(_time.time() - t0, 2),
            "mem_est_gb": mem,
            "voxels": str(v.shape),
        }

    @_logged
    def fastcap_capacitance(
        self,
        conductors: list[dict],
        dielectrics: list[dict] | None = None,
        order: int = 2,
        tol: float = 1e-3,
    ):
        """Capacitance matrix via lepy.layout.fastcap (FastCap2 boundary elements, card ).

        conductors: [{name, shape, ...}] in METRES - shape 'sphere' (radius_m, level), 'disk'
        (radius_m, z_m), 'box' (x0,y0,z0, dx,dy,dz) - each becomes one conductor of the C matrix.
        dielectrics: optional [{name, panels?, eps_ref, eps_other, ref}] - leave empty for free space
        (piecewise-constant dielectrics are the card's slow-converging case; thin PCB dielectrics are
        better served by elmer electrostatics). Returns the Maxwell capacitance matrix C in farad
        (rows/cols = conductor names); the two-terminal C of an isolated pair is
        (C11*C22 - C12^2)/(C11 + C22 + 2*C12)."""
        import re as _re
        import tempfile as _tempfile

        from lepy.layout.fastcap import Problem, box, disk, icosphere

        _ident = _re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not conductors:
            raise RunnerError("conductors must be a non-empty list")
        if order < 1:
            raise RunnerError("order must be >= 1")
        if tol <= 0:
            raise RunnerError("tol must be > 0")
        names = []
        p = Problem()
        for c in conductors:
            name = c.get("name")
            if not _ident.fullmatch(str(name)):
                raise RunnerError(
                    f"bad conductor name {name!r} (must match [A-Za-z_][A-Za-z0-9_]*)"
                )
            shape = c.get("shape")
            if shape == "sphere":
                rad = _num(c.get("radius_m"), "radius_m")
                lv = int(_num(c.get("level", 3), "level"))
                if rad <= 0:
                    raise RunnerError(f"conductor {c!r}: radius_m must be > 0")
                if lv < 1 or lv > 5:
                    raise RunnerError(f"conductor {c!r}: level must be in 1..5")
                pan = icosphere(rad, level=lv)
            elif shape == "disk":
                rad = _num(c.get("radius_m"), "radius_m")
                if rad <= 0:
                    raise RunnerError(f"conductor {c!r}: radius_m must be > 0")
                pan = disk(rad, _num(c.get("z_m"), "z_m"))
            elif shape == "box":
                dx = _num(c.get("dx"), "dx")
                dy = _num(c.get("dy"), "dy")
                dz = _num(c.get("dz"), "dz")
                if not (dx > 0 and dy > 0 and dz > 0):
                    raise RunnerError(f"conductor {c!r}: dx, dy, dz must all be > 0")
                pan = box(
                    _num(c.get("x0"), "x0"),
                    _num(c.get("y0"), "y0"),
                    _num(c.get("z0"), "z0"),
                    dx,
                    dy,
                    dz,
                )
            else:
                raise RunnerError(
                    f"conductor {c!r}: shape must be 'sphere', 'disk' or 'box'"
                )
            if not np.all(np.isfinite(pan)):
                raise RunnerError(f"conductor {c!r}: panels not finite")
            p.conductor(str(name), pan)
            names.append(str(name))
        for d in dielectrics or []:
            name = d.get("name")
            if not _ident.fullmatch(str(name)):
                raise RunnerError(f"bad dielectric name {name!r}")
            ref = d.get("ref")
            if not isinstance(ref, (list, tuple)) or len(ref) != 3:
                raise RunnerError(
                    f"dielectric {name!r}: ref must be [x, y, z] (interior point)"
                )
            p.dielectric(
                str(name),
                np.asarray(d.get("panels"), float),
                _num(d.get("eps_ref"), "eps_ref"),
                _num(d.get("eps_other"), "eps_other"),
                tuple(float(x) for x in ref),
            )
        fastcap = _resolve_bin("fastcap", "LEPY_FASTCAP_PREFIX")
        if fastcap is None:
            return {
                "ok": False,
                "error": "fastcap binary not found (set LEPY_FASTCAP_PREFIX or put fastcap on PATH; build per kb/tools/fastcap/build.sh)",
            }
        with _tempfile.TemporaryDirectory() as td:
            try:
                C = p.run(Path(td), exe=fastcap, order=order, tol=tol, timeout=300)
            except (RuntimeError, OSError) as e:
                return {"ok": False, "error": f"fastcap failed: {e}"}
        return {
            "ok": True,
            "C_farad": {
                a: {b: float(C[i, j]) for j, b in enumerate(names)}
                for i, a in enumerate(names)
            },
        }

    @_logged
    def capacitance_reference(
        self,
        kind: str,
        a_m: float | None = None,
        b_m: float | None = None,
        eps_r: float | None = None,
        r_m: float | None = None,
        d_m: float | None = None,
        n: int = 400,
        area_m2: float | None = None,
        layers: list | None = None,
    ):
        """Analytic capacitance references via lepy.layout.capref .

        kind 'sphere' (a_m -> C = 4 pi eps0 a), 'coated_sphere' (a_m, b_m, eps_r -> concentric
        shell), 'love_disks' (r_m, d_m, n -> two coaxial disks, Love integral; the kernel is
        sharply peaked for small kappa = d/R so n must resolve it - n >= ~40/kappa is ENFORCED
        and unresolvable geometries (need > 4000) are rejected),
        'layered_plate' (area_m2, layers [{t_m, eps_r}] -> exact series EPS0*A/sum(t/e)). All
        values in F (SI). These are analytic references for the field solvers (fastcap_capacitance,
        elmer electrostatics)."""
        from lepy.layout.capref import coated_sphere, love_disks, sphere
        from lepy.layout.capref import layered_plate as lp_cap

        def _num(v, what, required=True):
            if v is None:
                if required:
                    raise RunnerError(f"{what} is required for kind {kind!r}")
                return None
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if kind == "sphere":
            a = _num(a_m, "a_m")
            if a <= 0:
                raise RunnerError("a_m must be > 0")
            return {"ok": True, "C_f": float(sphere(a))}
        if kind == "coated_sphere":
            a, b = _num(a_m, "a_m"), _num(b_m, "b_m")
            er = _num(eps_r, "eps_r")
            if a <= 0 or b < a:
                raise RunnerError("coated_sphere needs 0 < a_m <= b_m")
            if er <= 1:
                raise RunnerError("eps_r must be > 1")
            return {"ok": True, "C_f": float(coated_sphere(a, b, er))}
        if kind == "love_disks":
            R, d = _num(r_m, "r_m"), _num(d_m, "d_m")
            ni = int(_num(n, "n"))
            if R <= 0 or d <= 0:
                raise RunnerError("r_m and d_m must be > 0")
            if not (4 <= ni <= 4000):
                raise RunnerError("n must be in [4, 4000]")
            kappa = d / R
            need = 40.0 / kappa
            if need > 4000:
                raise RunnerError(
                    f"kappa = d/R = {kappa:g} is so small the Love kernel needs "
                    f"n >= {need:.0f} (> 4000) - not resolvable with the supported n"
                )
            if ni < int(np.ceil(need)):
                raise RunnerError(
                    f"kappa = d/R = {kappa:g} needs n >= {int(np.ceil(need)):d} to resolve "
                    f"the Love kernel (got {ni})"
                )
            c = float(love_disks(R, d, ni))
            if not np.isfinite(c) or c <= 0:
                raise RunnerError(
                    "love_disks returned a non-positive or non-finite capacitance"
                )
            return {"ok": True, "C_f": c}
        if kind == "layered_plate":
            area = _num(area_m2, "area_m2")
            if area <= 0:
                raise RunnerError("area_m2 must be > 0")
            if not layers:
                raise RunnerError("layers must be a non-empty list of {t_m, eps_r}")
            lay = []
            for i, x in enumerate(layers):
                t = _num(x.get("t_m"), f"layers {i} t_m")
                er = _num(x.get("eps_r"), f"layers {i} eps_r")
                if t <= 0 or er <= 1:
                    raise RunnerError(f"layers {i}: t_m > 0 and eps_r > 1 required")
                lay.append((t, er))
            return {"ok": True, "C_f": float(lp_cap(area, lay))}
        raise RunnerError(
            f"kind must be one of sphere/coated_sphere/love_disks/layered_plate, got {kind!r}"
        )

    @_logged
    def ngspice_dab_sps(
        self,
        vin_v: float,
        vout_v: float,
        p_nom_w: float,
        f_hz: float,
        l_sig_uh: float,
        n_turns: float = 1.0,
        dead_ns: float = 100.0,
        switch: str = "smooth",
        rac_f_hz: list[float] | None = None,
        rac_r_ohm: list[float] | None = None,
    ):
        """DAB SPS operating point in ngspice via the verified recipe template (fast smooth-switch model).
        Transformer: series L_σ + magnetising L_m on the primary, ideal secondary (n = n_turns).
        With rac_f_hz/rac_r_ohm (R_ac(f) points) the primary winding becomes a fitted Rac ladder.
        Requires ngspice on PATH."""
        import importlib.util
        import sys as _sys

        from lepy.magnetics.rac_ladder import Ladder, fit_ladder

        if (rac_f_hz is None) != (rac_r_ohm is None):
            raise RunnerError(
                "rac_f_hz and rac_r_ohm must be given together (or both omitted)"
            )
        recipe = self.kb / "recipes" / "ngspice" / "dab_sps_power_control.py"
        if not recipe.is_file():
            raise RunnerError(f"ngspice DAB template not found: {recipe}")
        spec = importlib.util.spec_from_file_location("dab_spice_recipe", recipe)
        mod = importlib.util.module_from_spec(spec)
        _sys.modules["dab_spice_recipe"] = mod
        spec.loader.exec_module(mod)
        v = vout_v * n_turns
        l_sig = l_sig_uh * 1e-6
        l_m = max(10 * l_sig, 1e-3 * n_turns * n_turns)
        if rac_f_hz is not None:
            f = np.asarray(rac_f_hz, float)
            r = np.asarray(rac_r_ohm, float)
            if len(f) != len(r) or len(f) < 2:
                raise RunnerError(
                    "rac_f_hz and rac_r_ohm must be equal-length lists with >= 2 points"
                )
            if np.any(f <= 0.0) or np.any(r <= 0.0):
                raise RunnerError("rac_f_hz and rac_r_ohm must all be positive")
            lad = fit_ladder(f, r, float(r[0]), l_sig, n_sec=20, f_lo=1e3, f_hi=200e6)
            if lad.L_main < 0.0:
                raise RunnerError(
                    f"fitted ladder low-frequency inductance exceeds L_sigma ({l_sig_uh} uH) - increase L_sigma or reduce the ladder's low-frequency inductance"
                )
            lad_p = lad
            winding_model = "rac-ladder"
        else:
            lad_p = Ladder(
                R0=1e-3, Rk=np.array([], float), tau=np.array([], float), L_main=l_sig
            )
            winding_model = "ideal"
        lad_s = Ladder(
            R0=1e-3, Rk=np.array([], float), tau=np.array([], float), L_main=l_sig
        )
        c = mod.Case(
            f=f_hz,
            L_sigma=l_sig,
            L_m=l_m,
            ladP=lad_p,
            ladS=lad_s,
            I_set=p_nom_w / max(v, 1.0),
            phi0=0.3,
            t_dead=dead_ns * 1e-9,
            n_per=100,
            n_avg=4,
            reltol=1e-4,
            maxstep_div=400,
            ic_mag=True,
            dc_loop=True,
            tau_ctrl=10.0,
            edge=2e-9,
            switch="smooth",
        )
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            res = mod.run(c, Path(td), "dab", timeout=600)
        out = {
            k: (_np(v) if not isinstance(v, (str, dict, list)) else v)
            for k, v in res.items()
        }
        out["winding_model"] = winding_model
        return out

    @_logged
    def viz_publish(
        self,
        out_dir: str,
        run_dir: str,
        mid: str,
        title: str,
        description: str,
        windings: list[dict],
        ops: list[dict],
        core_mu_r: float = 2300.0,
        core_body: str = "core",
        facts: list | None = None,
        esb_tol: float = 0.05,
    ):
        """LE-Atlas browser data set from a persisted elmer_magnetics 3D run (lepy.viz.rev3d_export.export).

        run_dir: the directory elmer_magnetics wrote with out_dir (mesh m/, per-case
        res_<case>_*_t0001.vtu, mesh.names). windings: [{name, stem (result case name, lower case),
        body (Elmer body, e.g. c_p), n (turns)}] - one per case, the export checks they share ONE
        mesh (run_cases). ops: [{key, label, t_s (one period), i (per-winding currents), v (voltages)}]
        - every op must follow the FEM equivalent circuit (esb_check <= esb_tol, else an error, never
        a silent publish). Writes the LE-Atlas data set into out_dir (write-gated, OUTSIDE the KB)
        and returns the written files. Requires pyvista."""
        import importlib.util as _ilu

        from lepy.viz.rev3d_export import Air, Core, Op, Winding, export

        if _ilu.find_spec("pyvista") is None:
            return {
                "ok": False,
                "error": "pyvista not installed - viz_publish needs it (pip install pyvista)",
            }
        if not windings:
            raise RunnerError("windings must be a non-empty list")
        if not ops:
            raise RunnerError("ops must be a non-empty list")
        if core_mu_r <= 1.0:
            raise RunnerError("core_mu_r must be > 1")
        if esb_tol <= 0:
            raise RunnerError("esb_tol must be > 0")
        run = Path(run_dir)
        if not run.is_dir() or not (run / "m").is_dir():
            raise RunnerError(
                f"run_dir {run_dir!r} has no m/ mesh (persist it via elmer_magnetics out_dir)"
            )
        ws = []
        for w in windings:
            name = str(w.get("name", ""))
            stem = str(w.get("stem", "")).lower()
            body = str(w.get("body", ""))
            n = int(w.get("n", 0))
            if not (name and stem and body and n > 0):
                raise RunnerError(
                    f"bad winding {w!r}: name/stem/body and n > 0 required"
                )
            ws.append(Winding(name=name, stem=stem, body=body, N=n))
        ops_l = []
        for o in ops:
            key = str(o.get("key", ""))
            label = str(o.get("label", ""))
            t = np.asarray(o.get("t_s"), float)
            if not key or not label or t.ndim != 1 or len(t) < 2:
                raise RunnerError(
                    f"bad op {o!r}: key/label and t_s (>=2 points) required"
                )
            i = [np.asarray(v, float) for v in o.get("i", [])]
            v = [np.asarray(v, float) for v in o.get("v", [])]
            if not i or not v or len(i) != len(v) or len(i) != len(ws):
                raise RunnerError(
                    f"op {key!r}: i and v must be one array per winding ({len(ws)} windings)"
                )
            ops_l.append(Op(key=key, label=label, t=t, i=i, v=v))
        dest = _require_out_dir(out_dir, self.kb)
        dest.mkdir(parents=True, exist_ok=True)
        try:
            export(
                run,
                dest,
                mid,
                title,
                description,
                ws,
                ops_l,
                core=Core(mu_r=core_mu_r, body=core_body),
                air=Air(),
                facts=facts,
                esb_tol=esb_tol,
            )
        except (ValueError, AssertionError) as e:
            return {"ok": False, "error": f"viz_publish failed: {e}"}
        files = sorted(str(p) for p in dest.rglob("*") if p.is_file())
        return {"ok": True, "files": files, "out_dir": str(dest)}


def elmer_magnetics(t, 
    core: str,
    mu_r: float,
    conductors: list[dict],
    cases: dict,
    axisym: bool = False,
    ranks: int = 1,
    timeout_s: int = 3600,
    out_dir: str | None = None,
) -> dict[str, Any]:
    """FEM magnetostatics of a bundled PQ core via lepy.elmer .

    core: bundled PQ core name (pq40_40_tdk, pq50_50_tdk); mu_r: relative permeability of the
    core (> 1). conductors: winding regions in the r-z meridian in METRES - each
    {winding, shape: 'rect'|'disk', ...} with rect (r0, r1, z0, z1) or disk (r, z, radius) fields
    (windings are homogeneous/litz regions, magnetoquasistatic, no eddy currents). cases:
    {case_name: {winding: amp_turns}} - one mesh with superposable per-winding fields. axisym=True
    runs the verified 2D axisymmetric surrogate (AxiModel), False the 3D revolve (for_core) which
    additionally auto-runs the lepy magcheck physics gates (energy, core coherence, J-fix leakage)
    and fails loudly if a gate is violated. Returns per-case stored energy W and, for single-winding
    cases, L = 2W/I^2. out_dir (optional): a write-gated directory OUTSIDE the KB to persist the
    run (mesh m/, summaries, VTU) - the input for viz_publish kind 'rev3d'. Requires ElmerSolver
    (LEPY_ELMER_PREFIX or PATH), the gmsh python module and meshio - otherwise a clear error,
    never a fake L."""
    try:
        return t.elmer_magnetics(
            core, mu_r, conductors, cases, axisym, ranks, timeout_s, out_dir
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def elmer_thermal(t, 
    bodies: list[dict],
    k_wmk: dict,
    sources_w: dict,
    bcs: list[dict],
    probes_mm: list[list],
    h_edge_mm: float = 2.0,
    h_max_mm: float = 2.0,
    dz_max_mm: float = 0.5,
) -> dict[str, Any]:
    """Steady-state thermal FEM via lepy.elmer (Elmer HeatSolver on a stackmesh mesh).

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


def fasthenry_parasitics(t, 
    sigma: float,
    freqs_hz: list[float],
    segments: list[dict],
    nodes: list[dict] | None = None,
    ports: list[dict] | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Loop R/L of conductor filaments via FastHenry 3.0.1 (lepy.layout.fasthenry, card ).

    sigma in S/m; freqs_hz one or more frequencies (lepy writes ONE .freq line - FastHenry
    silently keeps only the last of several). segments: [{n1, n2, w_m, h_m}] in METRES between
    node names; nodes: [{name, x, y, z}] in METRES define the segment endpoints; ports:
    [{n1, n2}] the measured terminals (default: the first segment). Returns per-frequency
    R_ohm and L_H. Requires the fasthenry binary on PATH (build per kb/tools/fasthenry/card.md)
    - otherwise a clear error, never a fake R/L. Verified (card): straight bar R tracks DC;
    L within a few % of the Grover-class estimate."""
    try:
        return t.fasthenry_parasitics(
            sigma, freqs_hz, segments, nodes, ports, timeout_s
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def peec_parasitics(t, 
    boxes: list[dict],
    f_hz: float,
    h_mm: float,
    dz_max_mm: float | None = None,
    port_gap: dict | None = None,
    port_axis: str = "z",
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Layout parasitic R/L via lepy FFT-PEEC (magnetostatic.

    Give conductor boxes as [{name, x0, x1, y0, y1, z0, z1, sigma}] (metres, sigma S/m, 0 = void) and a
    frequency. port_gap is REQUIRED: a thin insulating slot (box + port_axis x/y/z) that leaves the
    conductor connected around it - a full cut is rejected. Returns port R and L, the KCL residual
    (must be tiny) and mem_est_gb so you can see the cost before refining h/dz.
    Caveats : magnetoquasistatic - no capacitance; thick bodies are under-resolved when
    h/skin-depth > 1 (skin loss underestimated); cost scales steeply with finer h (10-80 s, up to ~2.5 GB
    at dz 0.25, ~40 s/GB) - solves above the timeout_s cost budget are rejected up front, and a
    non-converged GMRES (info != 0) is an error, never a success. For small models the dense solve is
    the reference."""
    try:
        return t.peec_parasitics(
            boxes, f_hz, h_mm, dz_max_mm, port_gap, port_axis, timeout_s
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def fastcap_capacitance(t, 
    conductors: list[dict],
    dielectrics: list[dict] | None = None,
    order: int = 2,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Capacitance matrix via FastCap2 boundary elements (lepy.layout.fastcap, card ).

    conductors: [{name, shape, ...}] in METRES - shape 'sphere' (radius_m, level 2-4), 'disk'
    (radius_m, z_m) or 'box' (x0, y0, z0, dx, dy, dz); each name becomes a row/column of the
    returned Maxwell capacitance matrix C_farad (F). dielectrics: optional piecewise-constant
    regions [{name, panels, eps_ref, eps_other, ref}] - leave empty for free space. The
    two-terminal C of an isolated pair is (C11*C22 - C12^2)/(C11 + C22 + 2*C12). Requires the
    fastcap binary on PATH (build per kb/tools/fastcap/build.sh) - otherwise a clear error,
    never a fake C. Verified reference (card): isolated sphere C = 4*pi*eps0*a within ~1 %."""
    try:
        return t.fastcap_capacitance(conductors, dielectrics, order, tol)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def capacitance_reference(t, 
    kind: str,
    a_m: float | None = None,
    b_m: float | None = None,
    eps_r: float | None = None,
    r_m: float | None = None,
    d_m: float | None = None,
    n: int = 400,
    area_m2: float | None = None,
    layers: list | None = None,
) -> dict[str, Any]:
    """Analytic capacitance references via lepy.layout.capref .

    kind 'sphere' (a_m), 'coated_sphere' (a_m, b_m, eps_r), 'love_disks' (r_m, d_m, n - Love
    integral, n >= ~40/kappa with kappa = d/R ENFORCED, unresolvable geometries rejected),
    'layered_plate' (area_m2, layers [{t_m, eps_r}] - exact series EPS0*A/sum(t/e)). Values
    in F (SI); analytic references for fastcap_capacitance / elmer electrostatics."""
    try:
        return t.capacitance_reference(
            kind, a_m, b_m, eps_r, r_m, d_m, n, area_m2, layers
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def ngspice_dab_sps(t, 
    vin_v: float,
    vout_v: float,
    p_nom_w: float,
    f_hz: float,
    l_sig_uh: float,
    n_turns: float = 1.0,
    dead_ns: float = 100.0,
    switch: str = "smooth",
    rac_f_hz: list[float] | None = None,
    rac_r_ohm: list[float] | None = None,
) -> dict[str, Any]:
    """DAB SPS point in ngspice via the verified recipe template (fast smooth-switch model, 1-3 s/point).

    Uses the recipe's  FAST preset (reltol 1e-4, 100 periods, dc_loop, ic_mag): P_out tracks P_set to
    ~0.02 %, P per period ~0.06 % - do not loosen reltol (1e-3 leaves a random DC offset in L_sigma).
    Transformer: series L_sigma + magnetising L_m (10x L_sigma) on the primary, ideal secondary (n = n_turns).
    By default there is NO Rac ladder -> winding AC loss is not modelled. Pass rac_f_hz/rac_r_ohm (R_ac(f)
    points, e.g. from the rac_ladder tool's input) to replace the primary winding with a fitted Rac ladder
    (winding_model: 'rac-ladder'); results carry the winding loss then. Requires ngspice 47 on PATH."""
    try:
        return t.ngspice_dab_sps(
            vin_v,
            vout_v,
            p_nom_w,
            f_hz,
            l_sig_uh,
            n_turns,
            dead_ns,
            switch,
            rac_f_hz,
            rac_r_ohm,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def viz_publish(t, 
    out_dir: str,
    run_dir: str,
    mid: str,
    title: str,
    description: str,
    windings: list[dict],
    ops: list[dict],
    core_mu_r: float = 2300.0,
    core_body: str = "core",
    facts: list | None = None,
    esb_tol: float = 0.05,
) -> dict[str, Any]:
    """LE-Atlas browser data set from a persisted elmer_magnetics 3D run (lepy.viz.rev3d_export.export).

    run_dir: the directory elmer_magnetics wrote with its out_dir (mesh m/, per-case
    res_<case>_*_t0001.vtu, mesh.names). windings: [{name, stem (result case, lower case), body
    (Elmer body e.g. c_p), n (turns)}] - the export verifies all cases share ONE mesh. ops:
    [{key, label, t_s (one period), i (currents per winding), v (voltages)}] - every op must
    follow the FEM equivalent circuit (esb_check <= esb_tol, otherwise an error, never a silent
    publish). Writes the LE-Atlas data set into out_dir (write-gated, OUTSIDE the KB) and
    returns the written files. Requires pyvista; degrades with a clear error when absent."""
    try:
        return t.viz_publish(
            out_dir,
            run_dir,
            mid,
            title,
            description,
            windings,
            ops,
            core_mu_r,
            core_body,
            facts,
            esb_tol,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


TOOLS = [elmer_magnetics, elmer_thermal, fasthenry_parasitics, peec_parasitics, fastcap_capacitance, capacitance_reference, ngspice_dab_sps, viz_publish]
