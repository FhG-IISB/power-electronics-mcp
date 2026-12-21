from __future__ import annotations

from pathlib import Path

import numpy as np

from power_electronics_mcp.core._base import _require_out_dir
from power_electronics_mcp.core.runner import RunnerError


def run_viz_publish(
    t,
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
    """LE-Atlas browser data set from a persisted elmer_magnetics 3D run (power_electronics_mcp.modules.delivery.viz.rev3d_export.export).
    run_dir: the directory elmer_magnetics wrote with out_dir (mesh m/, per-case
    res_<case>_*_t0001.vtu, mesh.names). windings: [{name, stem (result case name, lower case),
    body (Elmer body, e.g. c_p), n (turns)}] - one per case, the export checks they share ONE
    mesh (run_cases). ops: [{key, label, t_s (one period), i (per-winding currents), v (voltages)}]
    - every op must follow the FEM equivalent circuit (esb_check <= esb_tol, else an error, never
    a silent publish). Writes the LE-Atlas data set into out_dir (write-gated, OUTSIDE the KB)
    and returns the written files. Requires pyvista."""
    import importlib.util as _ilu

    from power_electronics_mcp.modules.delivery.viz.rev3d_export import (
        Air,
        Core,
        Op,
        Winding,
        export,
    )

    # Input validation first: rejecting bad inputs must not depend on the optional
    # pyvista dependency being installed.
    if not windings:
        raise RunnerError("windings must be a non-empty list")
    if not ops:
        raise RunnerError("ops must be a non-empty list")
    if core_mu_r <= 1.0:
        raise RunnerError("core_mu_r must be > 1")
    if esb_tol <= 0:
        raise RunnerError("esb_tol must be > 0")
    if _ilu.find_spec("pyvista") is None:
        return {
            "ok": False,
            "error": "pyvista not installed - viz_publish needs it (pip install pyvista)",
        }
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
            raise RunnerError(f"bad winding {w!r}: name/stem/body and n > 0 required")
        ws.append(Winding(name=name, stem=stem, body=body, N=n))
    ops_l = []
    for o in ops:
        key = str(o.get("key", ""))
        label = str(o.get("label", ""))
        t = np.asarray(o.get("t_s"), float)
        if not key or not label or t.ndim != 1 or len(t) < 2:
            raise RunnerError(f"bad op {o!r}: key/label and t_s (>=2 points) required")
        i = [np.asarray(v, float) for v in o.get("i", [])]
        v = [np.asarray(v, float) for v in o.get("v", [])]
        if not i or not v or len(i) != len(v) or len(i) != len(ws):
            raise RunnerError(
                f"op {key!r}: i and v must be one array per winding ({len(ws)} windings)"
            )
        ops_l.append(Op(key=key, label=label, t=t, i=i, v=v))
    dest = _require_out_dir(out_dir, t.kb)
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
