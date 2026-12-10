"""MCP server exposing verified lepy power-electronics tools.

Every tool is a fixed lepy entry point with validated data parameters only: no
script path, no shell string, no freeform code. The server resolves the KB via
LEPY_KB (or the lepy checkout default) and returns structured results inline.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pe_design_mcp.runner import Result, RunnerError, run


def _np(v):
    return None if v is None else float(np.ravel(v)[0])


def _arr(x):
    return None if x is None else np.asarray(x, float)


@dataclass
class Tools:
    kb: Path

    def __post_init__(self):
        if os.environ.get("PATH", "").find("/opt/ngspice47/bin") < 0:
            os.environ["PATH"] = "/opt/ngspice47/bin:" + os.environ.get("PATH", "")

    def _mat(self, material: str):
        from lepy.magnetics.coreloss import fit
        return fit(material)

    def core_loss(self, material: str, f_hz: float, b_pk_t: float, t_c: float = 100.0, waveform: str = "sin", d0: float | None = None):
        """Core specific loss P_v (W/m3) of a ferrite material at f, B_peak, T.
        waveform: 'sin' | 'trapezoid' (flux from a three-level voltage, D0 = zero-volt fraction).
        sine uses the datasheet curve model (CurveModel, verified 2026-12 pilot: N97 42.3 kW/m3 at 100 kHz/0.1 T/100 C);
        trapezoid uses the band-fitted Steinmetz (BandSteinmetz)."""
        from lepy.paths import material as material_path
        from lepy.magnetics import coreloss as cl
        from lepy.magnetics.coreloss_map import CurveModel
        import csv
        p = material_path(material)
        if waveform == "sin":
            curve = p / "pv_f_vector.csv"
            if curve.is_file():
                rows = [(float(r["f_Hz"]), float(r["B_T"]), float(r["Pv_W_m3"]))
                        for r in csv.DictReader(curve.open(newline="")) if float(r["T_C"]) == t_c]
                if rows:
                    f, B, pv = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
                    model = CurveModel(f, B, pv, T_C=t_c)
                    pv_val = float(model.pv_sin(f_hz, b_pk_t))
                    return self._core_loss_out(material, pv_val, f_hz, b_pk_t, t_c, waveform, "curve")
            s, _ = cl.fit_band(material)
            return self._core_loss_out(material, float(s.pv_sin(f_hz, b_pk_t, t_c)), f_hz, b_pk_t, t_c, waveform, "band")
        if waveform == "trapezoid":
            if d0 is None:
                raise RunnerError("trapezoid waveform needs d0 (zero-volt fraction of the period)")
            feq = f_hz / (1 - d0)
            curve = p / "pv_f_vector.csv"
            if curve.is_file():
                rows = [(float(r["f_Hz"]), float(r["B_T"]), float(r["Pv_W_m3"]))
                        for r in csv.DictReader(curve.open(newline="")) if float(r["T_C"]) == t_c]
                if rows:
                    f, B, pv = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
                    model = CurveModel(f, B, pv, T_C=t_c)
                    k, a, b = model.local(feq, b_pk_t)
                    a, b = float(np.ravel(a)[0]), float(np.ravel(b)[0])
                    st = cl.Steinmetz(material, float(k), float(a), float(b),
                                      (1.0, 0.0, 0.0), (f.min(), f.max()), (B.min(), B.max()), (t_c, t_c), len(rows))
                    pv_val = float(st.pv_trapezoid(f_hz, b_pk_t, d0, t_c))
                    return self._core_loss_out(material, pv_val, f_hz, b_pk_t, t_c, waveform, "local-steinmetz")
            s, _ = cl.fit_band(material)
            return self._core_loss_out(material, float(s.pv_trapezoid(f_hz, b_pk_t, d0, t_c)), f_hz, b_pk_t, t_c, waveform, "band")
        raise RunnerError("waveform must be 'sin' or 'trapezoid'")

    def _core_loss_out(self, material, pv, f_hz, b_pk_t, t_c, waveform, fit):
        return {"material": material, "P_v": pv, "f_hz": f_hz, "B_pk_T": b_pk_t, "T_C": t_c, "fit": fit}

    def material_lookup(self, material: str):
        """Return the bundled data of a ferrite material (manufacturer, composition, source)."""
        from lepy.paths import material as material_path
        p = material_path(material)
        if not p.is_dir():
            raise RunnerError(f"material not found: {material}")
        import yaml
        d = yaml.safe_load((p / "data.yaml").read_text(encoding="utf-8"))
        return {"material": d.get("material"), "manufacturer": d.get("manufacturer"),
                "composition": d.get("composition"), "source": d.get("source")}

    def dab_operating_point(self, v1_v: float, v2_v: float, n: float, l_uh: float, f_hz: float,
                            a1_deg: float = 0.0, a2_deg: float = 0.0, phi_rad: float = 0.4,
                            dev_hv: str = "IMT65R020M2H", dev_lv: str | None = None, kh: int = 1, kl: int = 1,
                            dead_hv_ns: float = 100.0, dead_lv_ns: float | None = None):
        """DAB operating point via the verified lepy.dab.cycle_vec model: P_in/out, Irms, Ipk, per-edge ZVS residuals.
        Returns losses incl. switching via the LUT, and the residual voltages for the ZVS check."""
        from lepy.dab import cycle_vec as CV
        from lepy.devices.model import build
        dev_lv = dev_lv or dev_hv
        dead = (dead_hv_ns * 1e-9, (dead_lv_ns or dead_hv_ns) * 1e-9)
        a1 = np.deg2rad(a1_deg); a2 = np.deg2rad(a2_deg)
        r = CV.simulate(v1_v, v2_v, n, l_uh * 1e-6, f_hz, np.array([a1]), np.array([a2]), np.array([phi_rad]),
                        build(dev_hv), build(dev_lv), kh, kl, dead)
        from lepy.devices.swloss import SwLoss, dab_losses
        sw = dab_losses(r, SwLoss(dev_hv), SwLoss(dev_lv), kh, kl, v1_v, v2_v, f_hz)
        return {"P_in": _np(r["P_in"]), "P_out": _np(r["P_out"]), "Irms": _np(r["Irms"]), "Ipk": _np(r["Ipk"]),
                "P_cond": _np(r["P_cond"]), "P_diode": _np(r["P_diode"]), "P_sw": _np(sw["P_sw"]),
                "P_sw_on": _np(sw["P_sw_on"]), "P_sw_off": _np(sw["P_sw_off"]),
                "n_hard": _np(sw["n_hard"]), "n_partial": _np(sw["n_partial"]),
                "v_r_max_rel": float(np.nanmax(r["v_r"][0])) if np.isfinite(r["v_r"][0]).any() else None,
                "conv": bool(r["conv"][0])}

    def heatsink_sizing(self, p_w: float, ta_c: float, base_w_mm: float, base_l_mm: float, h_mm: float,
                        t_fin_mm: float, n_fins: int, v_air_ms: float = 0.0, k_wmk: float = 200.0,
                        eps: float = 0.1, orientation: str = "vertical"):
        """Base temperature of a plate-fin heat sink for a dissipated power (lepy.thermal.convection)."""
        from lepy.thermal.convection import PlateFinHeatsink
        hs = PlateFinHeatsink(W=base_w_mm * 1e-3, L=base_l_mm * 1e-3, t_base=3e-3, H=h_mm * 1e-3,
                              t_fin=t_fin_mm * 1e-3, n_fins=n_fins, k=k_wmk, eps=eps, v_air=v_air_ms)
        if orientation != "vertical":
            raise RunnerError("orientation must be 'vertical'")
        tb = hs.solve_Tb(p_w, ta_c)
        return {"T_base_C": float(tb), "R_sa_KperW": float(hs.R_sa(tb, ta_c)),
                "h_conv": float(hs.h_conv(tb, ta_c)), "fin_gap_mm": float(hs.s * 1e3)}

    def switch_loss(self, part: str, i_a: float, v_v: float, t_c: float = 100.0):
        """Hard-switching turn-on/turn-off energies of a semiconductor from the bundled DPT LUT (lepy.devices.swloss)."""
        from lepy.devices.swloss import SwLoss
        s = SwLoss(part)
        if s.missing:
            raise RunnerError(f"part {part} LUT incomplete ({s.missing} missing points)")
        return {"part": part, "E_on_J": float(np.ravel(s.e_on_tot(i_a, v_v, t_c))[0]),
                "E_off_J": float(np.ravel(s.e_off_ch(i_a, v_v, t_c))[0]),
                "conditions": s.conditions}

    def ngspice_dab_sps(self, vin_v: float, vout_v: float, p_nom_w: float, f_hz: float, l_sig_uh: float,
                        n_turns: float = 1.0, dead_ns: float = 100.0, switch: str = "smooth"):
        """DAB SPS operating point in ngspice via the verified recipe template (fast smooth-switch model).
        Transformer: series L_σ + magnetising L_m on the primary, ideal secondary (n = n_turns); no Rac ladder.
        Requires ngspice on PATH."""
        import importlib.util
        import sys as _sys
        from lepy.magnetics.rac_ladder import Ladder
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
        lad = Ladder(R0=1e-3, Rk=np.array([], float), tau=np.array([], float), L_main=l_sig)
        c = mod.Case(f=f_hz, L_sigma=l_sig, L_m=l_m, ladP=lad, ladS=lad,
                     I_set=p_nom_w / max(v, 1.0), phi0=0.3, t_dead=dead_ns * 1e-9, n_per=60, n_avg=4,
                     reltol=1e-3, maxstep_div=400, ic_mag=True, dc_loop=True, tau_ctrl=10.0, edge=2e-9,
                     switch="smooth")
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            res = mod.run(c, Path(td), "dab", timeout=600)
        return {k: (_np(v) if not isinstance(v, (str, dict, list)) else v) for k, v in res.items()}


def build_server(kb: Path) -> Any:
    try:
        from mcp.server.mcpserver import MCPServer as ServerClass
    except ImportError:
        from mcp.server.fastmcp import FastMCP as ServerClass

    server = ServerClass("pe-design-mcp")
    t = Tools(kb)

    def tool(fn: Any) -> Any:
        server.add_tool(fn)
        return fn

    @tool
    def core_loss(material: str, f_hz: float, b_pk_t: float, t_c: float = 100.0, waveform: str = "sin",
                  d0: float | None = None) -> dict[str, Any]:
        """Ferrite core specific loss P_v [W/m3]. waveform 'sin' or 'trapezoid' (DAB-style flux, d0 = zero-volt fraction)."""
        try:
            return t.core_loss(material, f_hz, b_pk_t, t_c, waveform, d0)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def material_lookup(material: str) -> dict[str, Any]:
        """Bundled ferrite material data (manufacturer, composition, source)."""
        try:
            return t.material_lookup(material)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def dab_operating_point(v1_v: float, v2_v: float, n: float, l_uh: float, f_hz: float, a1_deg: float = 0.0,
                            a2_deg: float = 0.0, phi_rad: float = 0.4, dev_hv: str = "IMT65R020M2H",
                            dev_lv: str | None = None, kh: int = 1, kl: int = 1,
                            dead_hv_ns: float = 100.0, dead_lv_ns: float | None = None) -> dict[str, Any]:
        """DAB operating point (lepy.dab.cycle_vec): powers, Irms, per-edge ZVS residuals, LUT switching losses."""
        try:
            return t.dab_operating_point(v1_v, v2_v, n, l_uh, f_hz, a1_deg, a2_deg, phi_rad,
                                         dev_hv, dev_lv, kh, kl, dead_hv_ns, dead_lv_ns)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def heatsink_sizing(p_w: float, ta_c: float, base_w_mm: float, base_l_mm: float, h_mm: float,
                        t_fin_mm: float, n_fins: int, v_air_ms: float = 0.0, k_wmk: float = 200.0,
                        eps: float = 0.1) -> dict[str, Any]:
        """Plate-fin heat-sink base temperature and R_sa for a dissipated power (lepy.thermal.convection)."""
        try:
            return t.heatsink_sizing(p_w, ta_c, base_w_mm, base_l_mm, h_mm, t_fin_mm, n_fins, v_air_ms, k_wmk, eps)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def switch_loss(part: str, i_a: float, v_v: float, t_c: float = 100.0) -> dict[str, Any]:
        """Hard-switching E_on/E_off of a semiconductor from the bundled DPT LUT."""
        try:
            return t.switch_loss(part, i_a, v_v, t_c)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def ngspice_dab_sps(vin_v: float, vout_v: float, p_nom_w: float, f_hz: float, l_sig_uh: float,
                        n_turns: float = 1.0, dead_ns: float = 100.0, switch: str = "smooth") -> dict[str, Any]:
        """DAB SPS point in ngspice via the verified template (smooth-switch fast model)."""
        try:
            return t.ngspice_dab_sps(vin_v, vout_v, p_nom_w, f_hz, l_sig_uh, n_turns, dead_ns, switch)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    return server


def serve(kb: Path) -> None:
    build_server(kb).run()
