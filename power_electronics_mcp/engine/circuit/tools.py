"circuit tools: implementations (Tools mixin) + MCP wrappers."

from __future__ import annotations

from typing import Any

import numpy as np

from power_electronics_mcp.core._base import _logged
from power_electronics_mcp.core.runner import RunnerError


class CircuitTools:
    @_logged
    def efficiency_summary(
        self,
        p_out_w: float,
        p_cond_w: float,
        p_sw_w: float,
        p_core_w: float,
        p_wdg_w: float,
        t_amb_c: float | None = None,
        r_th_jc_kw: float | None = None,
        r_sa_kw: float | None = None,
    ):
        """Sum a converter loss breakdown into input power and efficiency, plus (optionally) junction temperature.

        P_loss = P_cond + P_sw + P_core + P_wdg; P_in = P_out + P_loss; eta = P_out / P_in. When t_amb_c,
        r_th_jc_kw and r_sa_kw are ALL given: T_j = T_amb + P_loss * (R_th_jc + R_sa) (get R_sa from
        heatsink_sizing). Pass all three thermal parameters or none - a partial set raises."""
        vals = {
            "p_out_w": p_out_w,
            "p_cond_w": p_cond_w,
            "p_sw_w": p_sw_w,
            "p_core_w": p_core_w,
            "p_wdg_w": p_wdg_w,
        }
        for k, v in vals.items():
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{k} must be a number, got {v!r}") from e
            if not np.isfinite(f) or f < 0:
                raise RunnerError(f"{k} must be a finite number >= 0, got {v!r}")
            vals[k] = f
        if vals["p_out_w"] <= 0:
            raise RunnerError("p_out_w must be > 0")
        p_loss = vals["p_cond_w"] + vals["p_sw_w"] + vals["p_core_w"] + vals["p_wdg_w"]
        p_in = vals["p_out_w"] + p_loss
        out = {
            "ok": True,
            "p_loss_w": float(p_loss),
            "p_in_w": float(p_in),
            "eta": float(vals["p_out_w"] / p_in),
            "p_cond_w": vals["p_cond_w"],
            "p_sw_w": vals["p_sw_w"],
            "p_core_w": vals["p_core_w"],
            "p_wdg_w": vals["p_wdg_w"],
        }
        thermal = (t_amb_c, r_th_jc_kw, r_sa_kw)
        if any(x is not None for x in thermal):
            if any(x is None for x in thermal):
                raise RunnerError(
                    "t_amb_c, r_th_jc_kw and r_sa_kw must be given together (all or none)"
                )
            ta, rjc, rsa = (float(x) for x in thermal)
            if rjc < 0 or rsa < 0:
                raise RunnerError("r_th_jc_kw and r_sa_kw must be >= 0")
            out["t_j_c"] = float(ta + p_loss * (rjc + rsa))
        return out

    @_logged
    def heatsink_sizing(
        self,
        p_w: float,
        ta_c: float,
        base_w_mm: float,
        base_l_mm: float,
        h_mm: float,
        t_fin_mm: float,
        n_fins: int,
        v_air_ms: float = 0.0,
        k_wmk: float = 200.0,
        eps: float = 0.1,
        orientation: str = "vertical",
    ):
        """Base temperature of a plate-fin heat sink for a dissipated power (power_electronics_mcp.modules.thermal.convection)."""
        from power_electronics_mcp.modules.thermal.convection import PlateFinHeatsink

        hs = PlateFinHeatsink(
            W=base_w_mm * 1e-3,
            L=base_l_mm * 1e-3,
            t_base=3e-3,
            H=h_mm * 1e-3,
            t_fin=t_fin_mm * 1e-3,
            n_fins=n_fins,
            k=k_wmk,
            eps=eps,
            v_air=v_air_ms,
        )
        if orientation != "vertical":
            raise RunnerError("orientation must be 'vertical'")
        tb = hs.solve_Tb(p_w, ta_c)
        return {
            "ok": True,
            "T_base_C": float(tb),
            "R_sa_KperW": float(hs.R_sa(tb, ta_c)),
            "h_conv": float(hs.h_conv(tb, ta_c)),
            "fin_gap_mm": float(hs.s * 1e3),
        }

    @_logged
    def devices_zvs(
        self,
        t_s: list,
        switches: dict,
        v_bus: float,
        guard_s: float = 0.0,
        tol: float = 0.05,
        t_from: float | None = None,
        c_oss_f: float | None = None,
    ):
        """ZVS evaluation of bridge-converter switches via power_electronics_mcp.modules.circuit.devices.zvs .

        t_s: common time axis (s). switches: {name: {vds (V), cmd (logic 0/1), compl=<complementary
        switch name>, lo=0, hi=1}} - arrays on t_s. v_bus: bus voltage (V). For every turn-on command
        (rising crossing at 0.5*(lo+hi)) the tool reports v_res = |v_ds| at the last sample before
        t_on - guard, the commutation margin (dead-time reserve; None when the commutation never
        finishes before the probe or the complement turned off outside the data window - JSON has no
        -inf), the class (zvs/partial/hard by v_res vs tol/0.5 of V_bus) and the capacitive turn-on
        energy (C_oss * v_res^2, None without c_oss). Returns per-edge events plus a worst-case
        summary (per switch, v_res_max, margin_min, P_on_cap - None without c_oss). A window with no
        turn-on commands returns n_events 0 and summary None."""
        from power_electronics_mcp.modules.circuit.devices.zvs import evaluate, summary

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not t_s:
            raise RunnerError("t_s must be a non-empty list")
        t = np.asarray([_num(x, "t_s") for x in t_s], float)
        if not switches:
            raise RunnerError("switches must be a non-empty dict")
        if _num(v_bus, "v_bus") <= 0:
            raise RunnerError("v_bus must be > 0")
        guard = _num(guard_s, "guard_s")
        if guard < 0:
            raise RunnerError("guard_s must be >= 0")
        tol_f = _num(tol, "tol")
        if not (0 < tol_f <= 0.5):
            raise RunnerError("tol must be in (0, 0.5]")
        tf = None if t_from is None else _num(t_from, "t_from")
        c_oss = None if c_oss_f is None else _num(c_oss_f, "c_oss_f")
        if c_oss is not None and c_oss < 0:
            raise RunnerError("c_oss_f must be >= 0")
        sig = {}
        for nm, s in switches.items():
            if not isinstance(s, dict):
                raise RunnerError(f"switch {nm!r} must be a dict")
            for q in ("vds", "cmd"):
                v = s.get(q)
                if not isinstance(v, (list, tuple)) or len(v) != len(t):
                    raise RunnerError(f"switch {nm!r}: {q} must match t_s length")
                a = np.asarray([_num(x, f"{nm} {q}") for x in v], float)
                if not np.all(np.isfinite(a)):
                    raise RunnerError(f"switch {nm!r}: {q} must be finite")
                sig.setdefault(nm, {})[q] = a.tolist()
            compl = s.get("compl")
            if compl is None or compl not in switches:
                raise RunnerError(f"switch {nm!r}: compl must name another switch")
            sig[nm]["compl"] = compl
            lo = _num(s.get("lo", 0.0), f"{nm} lo")
            hi = _num(s.get("hi", 1.0), f"{nm} hi")
            if hi <= lo:
                raise RunnerError(f"switch {nm!r}: hi must be > lo")
            sig[nm]["lo"], sig[nm]["hi"] = lo, hi
        evs = evaluate(
            t, sig, float(v_bus), guard=guard, tol=tol_f, t_from=tf, c_oss=c_oss
        )
        events = []
        for e in evs:
            d = {k: v for k, v in e.__dict__.items()}
            d["margin"] = (
                None
                if d["margin"] is None or not np.isfinite(d["margin"])
                else float(d["margin"])
            )
            events.append(d)
        if not events:
            return {
                "ok": True,
                "events": [],
                "n_events": 0,
                "summary": None,
            }
        summ = summary(evs, duration=float(t[-1] - t[0]))
        per = {
            k: {
                kk: (None if vv is None or not np.isfinite(vv) else float(vv))
                if isinstance(vv, float)
                else vv
                for kk, vv in w.items()
            }
            for k, w in summ.get("per_switch", {}).items()
        }
        out = {
            "ok": True,
            "events": events,
            "n_events": len(events),
            "summary": {
                "per_switch": per,
                "v_res_max": float(summ.get("v_res_max", 0.0)),
                "margin_min": None
                if not np.isfinite(summ.get("margin_min", float("inf")))
                else float(summ["margin_min"]),
                "cls": summ.get("cls", "zvs"),
                "P_on_cap": None if c_oss is None else float(summ.get("P_on_cap", 0.0)),
            },
        }
        return out

    @_logged
    def switch_loss(self, part: str, i_a: float, v_v: float, t_c: float = 100.0):
        """Hard-switching turn-on/turn-off energies of a semiconductor from the bundled DPT LUT (power_electronics_mcp.modules.circuit.devices.swloss)."""
        from power_electronics_mcp.modules.circuit.devices.swloss import SwLoss

        s = SwLoss(part)
        if s.missing:
            raise RunnerError(
                f"part {part} LUT incomplete ({s.missing} missing points)"
            )
        return {
            "part": part,
            "E_on_J": float(np.ravel(s.e_on_tot(i_a, v_v, t_c))[0]),
            "E_off_J": float(np.ravel(s.e_off_ch(i_a, v_v, t_c))[0]),
            "conditions": s.conditions,
        }

    @_logged
    def gatedrive_design(
        self,
        kind: str,
        t_s: list[float] | None = None,
        v_drive_v: float | None = None,
        r_ohm: float | None = None,
        c_f: float | None = None,
        c_gd_f: float | None = None,
        c_gs_f: float | None = None,
        dv_v: float | None = None,
        dv_dt_vps: float | None = None,
        t_plateau_s: float | None = None,
    ):
        """Analytic gate-drive waveforms (power_electronics_mcp.modules.circuit.gatedrive.analytic, card )."""
        from power_electronics_mcp.modules.circuit.gatedrive import analytic as ga

        if kind == "rc_step":
            if t_s is None or r_ohm is None or c_f is None or v_drive_v is None:
                raise RunnerError("rc_step needs t_s, r_ohm, c_f, v_drive_v")
            t = self._check_t(t_s, "t_s")
            if r_ohm <= 0 or c_f <= 0:
                raise RunnerError("r_ohm and c_f must be > 0")
            return {
                "ok": True,
                "v_gate_v": [float(x) for x in ga.rc_step(t, v_drive_v, r_ohm, c_f)],
                "tau_s": float(r_ohm * c_f),
            }
        if kind == "divider":
            if c_gd_f is None or c_gs_f is None or dv_v is None:
                raise RunnerError("divider needs c_gd_f, c_gs_f, dv_v")
            if c_gd_f <= 0 or c_gs_f <= 0:
                raise RunnerError("c_gd_f and c_gs_f must be > 0")
            return {
                "ok": True,
                "v_gs_shift_v": [float(ga.divider(c_gd_f, c_gs_f, dv_v))],
            }
        if kind == "miller_ramp":
            if (
                t_s is None
                or r_ohm is None
                or c_gd_f is None
                or c_gs_f is None
                or dv_dt_vps is None
                or t_plateau_s is None
            ):
                raise RunnerError(
                    "miller_ramp needs t_s, r_ohm, c_gd_f, c_gs_f, dv_dt_vps, t_plateau_s"
                )
            t = self._check_t(t_s, "t_s")
            if r_ohm <= 0 or c_gd_f <= 0 or c_gs_f <= 0 or t_plateau_s <= 0:
                raise RunnerError("r_ohm, c_gd_f, c_gs_f, t_plateau_s must be > 0")
            return {
                "ok": True,
                "v_gs_v": [
                    float(x)
                    for x in ga.miller_ramp(
                        t, r_ohm, c_gd_f, c_gs_f, dv_dt_vps, t_plateau_s
                    )
                ],
            }
        raise RunnerError(
            f"unknown kind {kind!r} (expected 'rc_step', 'divider' or 'miller_ramp')"
        )

    @_logged
    def gatedrive_victim(
        self,
        c_gs_f: float,
        c_gd_f: float,
        partner_dvdt_vps: float,
        partner_v_swing_v: float,
        r_gint_ohm: float = 0.0,
        r_off_ohm: float = 1.0,
        l_g_h: float = 0.0,
        l_cs_h: float = 0.0,
        v_off_v: float = 0.0,
        r_clamp_ohm: float | None = None,
        i_clamp_a: float | None = None,
        t_after_s: float | None = None,
        partner_didt_a_per_s: float | None = None,
        partner_current_a: float | None = None,
        edge: str = "turn_on",
        n_out: int = 4000,
    ):
        """Victim gate-loop crosstalk via power_electronics_mcp.modules.circuit.gatedrive .

        Simulates the OFF gate of a half-bridge during the partner's switching edge:
        partner_dvdt_vps / partner_v_swing_v define the drain swing (edge 'turn_on' = rising drain,
        the classic victim re-turn-on crosstalk; 'turn_off' = falling), optional
        partner_didt_a_per_s / partner_current_a add the common-source di/dt component.
        GateLoop params: c_gs_f, c_gd_f (internal capacitances), r_gint_ohm, r_off_ohm (external R_G,off
        + driver sink), l_g_h / l_cs_h (gate-loop and common-source inductance), v_off_v (driver low
        level), r_clamp_ohm / i_clamp_a (Miller clamp). Returns peak/valley of the internal v_gs
        (channel-relevant) and the trace; a clamp must lower the peak (verified)."""
        from power_electronics_mcp.modules.circuit.gatedrive.victim import (
            GateLoop,
            simulate,
        )

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        cgs = _num(c_gs_f, "c_gs_f")
        cgd = _num(c_gd_f, "c_gd_f")
        dvdt = _num(partner_dvdt_vps, "partner_dvdt_vps")
        swing = _num(partner_v_swing_v, "partner_v_swing_v")
        if cgs <= 0 or cgd <= 0:
            raise RunnerError("c_gs_f and c_gd_f must be > 0")
        if dvdt <= 0 or swing <= 0:
            raise RunnerError("partner_dvdt_vps and partner_v_swing_v must be > 0")
        if edge not in ("turn_on", "turn_off"):
            raise RunnerError(f"edge must be 'turn_on' or 'turn_off', got {edge!r}")
        for name, v in (
            ("r_gint_ohm", r_gint_ohm),
            ("r_off_ohm", r_off_ohm),
            ("l_g_h", l_g_h),
            ("l_cs_h", l_cs_h),
        ):
            if _num(v, name) < 0:
                raise RunnerError(f"{name} must be >= 0")
        if r_clamp_ohm is not None and _num(r_clamp_ohm, "r_clamp_ohm") <= 0:
            raise RunnerError("r_clamp_ohm must be > 0 when given")
        i_clamp = float("inf") if i_clamp_a is None else _num(i_clamp_a, "i_clamp_a")
        if i_clamp <= 0:
            raise RunnerError("i_clamp_a must be > 0 when given")
        g = GateLoop(
            C_gs=cgs,
            C_gd=cgd,
            R_gint=_num(r_gint_ohm, "r_gint_ohm"),
            R_off=_num(r_off_ohm, "r_off_ohm"),
            L_g=_num(l_g_h, "l_g_h"),
            L_cs=_num(l_cs_h, "l_cs_h"),
            V_off=_num(v_off_v, "v_off_v"),
            R_clamp=None if r_clamp_ohm is None else _num(r_clamp_ohm, "r_clamp_ohm"),
            I_clamp=i_clamp,
        )
        from power_electronics_mcp.modules.circuit.gatedrive.edges import (
            partner_turn_off,
            partner_turn_on,
        )

        I_p = (
            _num(partner_current_a, "partner_current_a")
            if partner_current_a is not None
            else 1.0
        )
        didt = (
            _num(partner_didt_a_per_s, "partner_didt_a_per_s")
            if partner_didt_a_per_s is not None
            else 1e12
        )
        if edge == "turn_on":
            vds, ids = partner_turn_on(swing, I_p, dvdt, didt, t_after=t_after_s)
        else:
            vds, ids = partner_turn_off(swing, I_p, dvdt, didt, t_after=t_after_s)
        res = simulate(g, vds, ids, n_out=n_out)
        return {
            "ok": True,
            "peak_v_gs": res.peak,
            "valley_v_gs": res.valley,
            "n_points": len(res.t),
        }

    def _check_t(self, t_s, name="t_s"):
        t = np.asarray(t_s, float)
        if t.ndim != 1 or len(t) < 1:
            raise RunnerError(f"{name} must be a 1-D list")
        if not np.all(np.isfinite(t)):
            raise RunnerError(f"{name} must be finite")
        return t


def efficiency_summary(
    t,
    p_out_w: float,
    p_cond_w: float,
    p_sw_w: float,
    p_core_w: float,
    p_wdg_w: float,
    t_amb_c: float | None = None,
    r_th_jc_kw: float | None = None,
    r_sa_kw: float | None = None,
) -> dict[str, Any]:
    """Sum a converter loss breakdown into input power and efficiency, plus (optionally) junction temperature.

    P_loss = P_cond + P_sw + P_core + P_wdg; eta = P_out / (P_out + P_loss). With t_amb_c, r_th_jc_kw and
    r_sa_kw ALL given: T_j = T_amb + P_loss * (R_th_jc + R_sa) (get R_sa from heatsink_sizing). Pass all
    three thermal parameters or none; a partial set raises."""
    try:
        return t.efficiency_summary(
            p_out_w,
            p_cond_w,
            p_sw_w,
            p_core_w,
            p_wdg_w,
            t_amb_c,
            r_th_jc_kw,
            r_sa_kw,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def heatsink_sizing(
    t,
    p_w: float,
    ta_c: float,
    base_w_mm: float,
    base_l_mm: float,
    h_mm: float,
    t_fin_mm: float,
    n_fins: int,
    v_air_ms: float = 0.0,
    k_wmk: float = 200.0,
    eps: float = 0.1,
) -> dict[str, Any]:
    """Plate-fin heat-sink base temperature and R_sa for a dissipated power (power_electronics_mcp.modules.thermal.convection).

    Correlations are NOT accurate to +/-25 % across profiles - carry the result as a band, never a single
    number :
    - forced air 1-2 m/s: Teertstra (fully ducted, no bypass) is optimistic vs catalog -> model h too high;
      expected h_scale band 0.55...1.10 at 1-2 m/s.
    - free convection: Bar-Cohen treats the gap as a closed channel -> pessimistic for short open fins
      (real R up to ~40-60 % lower than the model at low H/S).
    - R_sa rises with |T_base - T_amb| (radiation term, eps); rankings between designs are robust, absolute
      temperatures are not. fins gap is returned so you can sanity-check manufacturability."""
    try:
        return t.heatsink_sizing(
            p_w,
            ta_c,
            base_w_mm,
            base_l_mm,
            h_mm,
            t_fin_mm,
            n_fins,
            v_air_ms,
            k_wmk,
            eps,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def devices_zvs(
    t,
    t_s: list,
    switches: dict,
    v_bus: float,
    guard_s: float = 0.0,
    tol: float = 0.05,
    t_from: float | None = None,
    c_oss_f: float | None = None,
) -> dict[str, Any]:
    """ZVS evaluation of bridge-converter switches via power_electronics_mcp.modules.circuit.devices.zvs .

    t_s: common time axis (s). switches: {name: {vds (V), cmd (logic 0/1), compl=<complementary
    switch name>, lo=0, hi=1}} on t_s; v_bus (V). For every turn-on command (rising crossing at
    0.5*(lo+hi)) returns v_res (|v_ds| at the last sample before t_on - guard), the commutation
    margin (dead-time reserve; None when never finished / outside the window), the class
    (zvs/partial/hard by v_res vs tol/0.5 of V_bus) and the capacitive turn-on energy
    (C_oss * v_res^2). Plus a worst-case summary with P_on_cap over the window."""
    try:
        return t.devices_zvs(t_s, switches, v_bus, guard_s, tol, t_from, c_oss_f)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def switch_loss(
    t, part: str, i_a: float, v_v: float, t_c: float = 100.0
) -> dict[str, Any]:
    """Hard-switching turn-on/turn-off energies from the bundled double-pulse LUT (power_electronics_mcp.modules.circuit.devices.swloss).

    The LUT conditions are fixed and returned in 'conditions': same-type MOSFET half-bridge (body-diode
    partner, no external diode), vgs_on 18 V / vgs_off -3 V, Rg 1.8 ohm, t_dead 100 ns, L_loop 5 nH.

    Use and caveats :
    - Switching-loss results depend on the commutation partner - these numbers are only valid for the same
      partner type (same-type body diode); never transfer them to another partner (SiC SBD, synchronous,
      GaN). Datasheet curves have the same restriction.
    - Hard / partially hard switching is extremely layout-sensitive; simulated losses carry a reservation,
      and paralleled devices need a switch-cell simulation before k > 1 designs are trusted.
    - E_off here is the channel current-scaled value; T dependence enters through the LUT temperature axis."""
    try:
        return t.switch_loss(part, i_a, v_v, t_c)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def gatedrive_design(
    t,
    kind: str,
    t_s: list[float] | None = None,
    v_drive_v: float | None = None,
    r_ohm: float | None = None,
    c_f: float | None = None,
    c_gd_f: float | None = None,
    c_gs_f: float | None = None,
    dv_v: float | None = None,
    dv_dt_vps: float | None = None,
    t_plateau_s: float | None = None,
) -> dict[str, Any]:
    """Analytic gate-drive waveforms (power_electronics_mcp.modules.circuit.gatedrive.analytic, card ).

    kind 'rc_step': t_s [s], v_drive_v, r_ohm, c_f -> v_gate(t) and tau = R*C.
    kind 'divider': c_gd_f, c_gs_f, dv_v -> the capacitive-divider gate shift for a dv/dt on the drain.
    kind 'miller_ramp': t_s [s], r_ohm, c_gd_f, c_gs_f, dv_dt_vps, t_plateau_s -> v_GS during the Miller
    plateau (gate loop R only, L = 0).
    Caveats : analytic only - no parasitics, no GIT gate diode; use the RC
    interface for CoolGaN GITs (a voltage source overloads the gate); negative V_GS raises V_SD in dead
    time. Params depend on the kind - pass only the ones the kind needs; missing or invalid params raise."""
    try:
        return t.gatedrive_design(
            kind,
            t_s,
            v_drive_v,
            r_ohm,
            c_f,
            c_gd_f,
            c_gs_f,
            dv_v,
            dv_dt_vps,
            t_plateau_s,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def gatedrive_victim(
    t,
    c_gs_f: float,
    c_gd_f: float,
    partner_dvdt_vps: float,
    partner_v_swing_v: float,
    r_gint_ohm: float = 0.0,
    r_off_ohm: float = 1.0,
    l_g_h: float = 0.0,
    l_cs_h: float = 0.0,
    v_off_v: float = 0.0,
    r_clamp_ohm: float | None = None,
    i_clamp_a: float | None = None,
    t_after_s: float | None = None,
    partner_didt_a_per_s: float | None = None,
    partner_current_a: float | None = None,
    edge: str = "turn_on",
    n_out: int = 4000,
) -> dict[str, Any]:
    """Victim gate-loop crosstalk via power_electronics_mcp.modules.circuit.gatedrive .

    Simulates the OFF gate of a half-bridge during the partner's switching edge (dv/dt drain
    swing via partner_dvdt_vps / partner_v_swing_v, optional di/dt component; edge 'turn_on' =
    rising drain - the classic victim re-turn-on crosstalk, 'turn_off' = falling).
    GateLoop params: c_gs_f, c_gd_f, r_gint_ohm, r_off_ohm, l_g_h / l_cs_h, v_off_v, and the
    Miller clamp r_clamp_ohm / i_clamp_a (a clamp must lower the peak). Returns the internal
    v_gs peak/valley (channel-relevant) - the crosstalk that can re-turn-on the victim.
    Pure Python (no Elmer)."""
    try:
        return t.gatedrive_victim(
            c_gs_f,
            c_gd_f,
            partner_dvdt_vps,
            partner_v_swing_v,
            r_gint_ohm,
            r_off_ohm,
            l_g_h,
            l_cs_h,
            v_off_v,
            r_clamp_ohm,
            i_clamp_a,
            t_after_s,
            partner_didt_a_per_s,
            partner_current_a,
            edge,
            n_out,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


TOOLS = [
    efficiency_summary, 
    heatsink_sizing, 
    devices_zvs, 
    switch_loss, 
    gatedrive_design, 
    gatedrive_victim]
