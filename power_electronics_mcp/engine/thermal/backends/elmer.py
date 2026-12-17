from __future__ import annotations

from pathlib import Path

import numpy as np

from power_electronics_mcp.core.runner import RunnerError


def run_elmer_thermal(
    t,
    bodies: list[dict],
    k_wmk: dict,
    sources_w: dict,
    bcs: list[dict],
    probes_mm: list[list],
    h_edge_mm: float = 2.0,
    h_max_mm: float = 2.0,
    dz_max_mm: float = 0.5,
):
    """FEM steady-state thermal via power_electronics_mcp.modules.solvers.elmer ."""
    import re
    import shutil
    import tempfile

    from power_electronics_mcp.modules.thermal.elmerheat import BC, HeatCase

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
        from power_electronics_mcp.modules.layout.stackmesh import Box, build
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
            if not targets or not all(not re.search(r"[\s\n\r\0]", t) for t in targets):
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
            bc_objs.append(BC(name=name, targets=targets, flux=flux, h=h, T_ext=t_ext))
        except KeyError as e:
            raise RunnerError(f"bad BC {c!r}: missing {e}") from e
    if not bc_objs:
        raise RunnerError("bcs must be a non-empty list")
    probes = []
    for p in probes_mm:
        if len(p) != 3:
            raise RunnerError(f"each probe must be (x, y, z) mm, got {p!r}")
        probes.append(tuple(_num(x, "probe coord") for x in p))
    from power_electronics_mcp.modules.solvers.elmer.sifcheck import resolve_prefix

    _pref = resolve_prefix()
    _solver = (_pref / "bin" / "ElmerSolver") if _pref is not None else None
    if (_solver is None or not _solver.is_file()) and shutil.which(
        "ElmerSolver"
    ) is None:
        return {
            "ok": False,
            "error": "Elmer FEM is not installed (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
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
