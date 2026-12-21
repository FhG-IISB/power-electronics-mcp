from __future__ import annotations

from pathlib import Path

import numpy as np

from power_electronics_mcp.core._base import _require_out_dir
from power_electronics_mcp.core.runner import RunnerError


def run_elmer_magnetics(
    t,
    core: str,
    mu_r: float,
    conductors: list[dict],
    cases: dict,
    axisym: bool = False,
    ranks: int = 1,
    timeout_s: int = 3600,
    out_dir: str | None = None,
):
    """FEM magnetostatics of a PQ core via power_electronics_mcp.modules.solvers.elmer .
    core: bundled PQ core name (pq40_40_tdk, pq50_50_tdk). conductors: winding regions in the
    r-z meridian (metres) - each {winding, shape: 'rect'|'disk', ...} with rect (r0,r1,z0,z1) or
    disk (r,z,radius) fields. cases: {case_name: {winding: amp_turns}}; one mesh, superposable
    fields (run_cases); the SIGN of an amp-turn is the winding direction, so a short-circuit /
    leakage case is {p: +NI, s: -NI} (opposing windings) and a magnetizing one is equal signs.
    axisym=True: 2D AxiModel surrogate; False: 3D revolve (for_core), which
    auto-runs the power-electronics-mcp magcheck physics gates (energy, core coherence, J-fix leakage)."""
    import re as _re
    import shutil as _shutil
    import tempfile as _tempfile
    import time as _time

    from power_electronics_mcp.engine.magnetics.backends.axi2d import Disk, Rect
    from power_electronics_mcp.modules.magnetics.cores import PQCore
    from power_electronics_mcp.modules.solvers.elmer.magcheck import ElmerPhysicsError
    from power_electronics_mcp.modules.solvers.elmer.run import (
        ElmerBusy,
        ElmerRunError,
        SifError,
    )
    from power_electronics_mcp.modules.solvers.elmer.sifcheck import resolve_prefix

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
        raise RunnerError(f"bad core name {core!r} (must match [A-Za-z_][A-Za-z0-9_]*)")
    base = t.kb / "magnetics" / "cores" / "pq"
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
        raise RunnerError(
            "ranks must be in 1..6 (power-electronics-mcp resources rule)"
        )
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
            if _num(n, f"case {case_name} amp-turns {w}") == 0:
                raise RunnerError(
                    f"case {case_name!r}: amp-turns for {w!r} must be non-zero "
                    "(negative values are allowed: the sign selects the winding direction, "
                    "e.g. a short-circuit case {p: +NI, s: -NI})"
                )
    _pref = resolve_prefix()
    _solver = (_pref / "bin" / "ElmerSolver") if _pref is not None else None
    if (_solver is None or not _solver.is_file()) and _shutil.which(
        "ElmerSolver"
    ) is None:
        return {
            "ok": False,
            "error": "Elmer FEM is not installed (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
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
                from power_electronics_mcp.engine.magnetics.backends.axi2d import (
                    AxiModel,
                )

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
                from power_electronics_mcp.modules.magnetics.rev3d import for_core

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
            dest = _require_out_dir(out_dir, t.kb)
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
