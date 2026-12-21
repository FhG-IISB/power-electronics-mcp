from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np

from power_electronics_mcp.core._base import _np
from power_electronics_mcp.core.runner import RunnerError, _resolve_bin, run


def run_ngspice_converter_transient(
    topology: str,
    vin_v: float,
    inductance_h: float,
    capacitance_f: float,
    load_ohm: float,
    frequency_hz: float,
    duty: float,
    periods: int = 8,
    points_per_period: int = 100,
) -> dict:
    if topology not in ("buck", "boost"):
        raise RunnerError("topology must be 'buck' or 'boost'")
    values = (vin_v, inductance_h, capacitance_f, load_ohm, frequency_hz)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise RunnerError(
            "vin_v, inductance_h, capacitance_f, load_ohm and frequency_hz must be positive and finite"
        )
    if not math.isfinite(duty) or not 0 < duty < 1:
        raise RunnerError("duty must be between 0 and 1")
    if not 1 <= periods <= 100 or not 20 <= points_per_period <= 2000:
        raise RunnerError("periods must be 1..100 and points_per_period 20..2000")
    binary = _resolve_bin("ngspice", "PEM_NGSPICE_PREFIX")
    if binary is None:
        raise RunnerError(
            "ngspice not found (set PEM_NGSPICE_PREFIX or add it to PATH)"
        )
    period = 1.0 / frequency_hz
    gate = f"Vgate gate 0 PULSE(0 1 0 1n 1n {duty * period:.12g} {period:.12g})"
    elements = (
        "S1 in sw gate 0 swmodel\nBdiode 0 sw I=v(0,sw)/1e6+max(v(0,sw)-0.7,0)*999.999999\nL1 sw out {l}"
        if topology == "buck"
        else "L1 in sw {l}\nS1 sw 0 gate 0 swmodel\nBdiode sw out I=v(sw,out)/1e6+max(v(sw,out)-0.7,0)*999.999999"
    ).format(l=f"{inductance_h:.12g}")
    netlist = (
        f"{topology} transient\nV1 in 0 {vin_v:.12g}\n{gate}\n{elements}\n"
        f"C1 out 0 {capacitance_f:.12g}\nR1 out 0 {load_ohm:.12g}\n"
        ".model swmodel SW(Ron=0.001 Roff=1Meg Vt=0.5 Vh=0)\n"
        f".tran {period / points_per_period:.12g} {periods * period:.12g} 0 {period / points_per_period:.12g} uic\n"
        ".control\nset wr_singlescale\nset wr_vecnames\nrun\n"
        "wrdata traces.dat v(out) v(sw) i(l1)\nquit\n.endc\n.end\n"
    )
    with tempfile.TemporaryDirectory(prefix="pem-ngspice-") as temporary:
        directory = Path(temporary)
        (directory / "circuit.cir").write_text(netlist, encoding="ascii")
        start = time.perf_counter()
        result = run([binary, "-b", "circuit.cir"], cwd=directory, timeout=30)
        elapsed = time.perf_counter() - start
        trace = directory / "traces.dat"
        if not result.ok or not trace.is_file():
            raise RunnerError(f"ngspice transient failed: {result.text()[-3000:]}")
        data = np.loadtxt(trace, skiprows=1, ndmin=2)
        if data.shape[1] != 4 or data.shape[0] < 2 or not np.isfinite(data).all():
            raise RunnerError(f"ngspice produced invalid transient data: {data.shape}")
        return {
            "ok": True,
            "solver": "ngspice",
            "topology": topology,
            "seconds": elapsed,
            "time_s": data[:, 0].tolist(),
            "v_out_v": data[:, 1].tolist(),
            "v_switch_v": data[:, 2].tolist(),
            "i_inductor_a": data[:, 3].tolist(),
        }


def run_ngspice_dab_sps(
    t,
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

    from power_electronics_mcp.engine.magnetics.backends.rac_ladder import (
        Ladder,
        fit_ladder,
    )

    if (rac_f_hz is None) != (rac_r_ohm is None):
        raise RunnerError(
            "rac_f_hz and rac_r_ohm must be given together (or both omitted)"
        )
    recipe = t.knowledge / "demo_dab" / "recipes" / "dab_sps_power_control.py"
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
