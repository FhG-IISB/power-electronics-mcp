"""DAB power-stage workflows - converter-specific logic (modules layer).

Customized workflows that the user base grows: DAB operating point, modulation,
design space, L1 tables and the ngspice DAB SPS driver. The general, reusable
building blocks live in the engine backbone (engine/circuit, engine/spice). The
physics lives in modules/circuit/{dab,gatedrive,devices}.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from power_electronics_mcp.core._base import (
    _logged,
    _np,
    _require_out_dir,
    _safe_dest,
)
from power_electronics_mcp.core.runner import RunnerError


class DabTools:
    def dab_phi_solve(
        self,
        v1_v: float,
        v2_v: float,
        n: float,
        l_uh: float,
        f_hz: float,
        p_target_w: float,
        a1_deg: float = 0.0,
        a2_deg: float = 0.0,
    ):
        """Inverse DAB design: phase shift phi for a target power (analytic waveform model)."""
        from power_electronics_mcp.modules.circuit.dab.analytic import (
            metrics,
            solve_phi,
            waveform,
        )

        a1, a2 = np.deg2rad(a1_deg), np.deg2rad(a2_deg)
        l = l_uh * 1e-6
        phi = solve_phi(v1_v, v2_v, n, l, f_hz, a1, a2, p_target_w)
        if phi is None:
            raise RunnerError(
                f"power {p_target_w:.1f} W not reachable (above the converter maximum at this L)"
            )
        wf = waveform(v1_v, v2_v, n, l, f_hz, a1, a2, phi)
        return {
            "ok": True,
            "phi_rad": float(phi),
            "phi_deg": float(np.rad2deg(phi)),
            "p_analytic_w": float(metrics(wf, n)["P1"]),
        }

    @_logged
    def dab_operating_point(
        self,
        v1_v: float,
        v2_v: float,
        n: float,
        l_uh: float,
        f_hz: float,
        a1_deg: float = 0.0,
        a2_deg: float = 0.0,
        phi_rad: float = 0.4,
        dev_hv: str = "IMT65R020M2H",
        dev_lv: str | None = None,
        kh: int = 1,
        kl: int = 1,
        dead_hv_ns: float = 100.0,
        dead_lv_ns: float | None = None,
    ):
        """DAB operating point via the verified power_electronics_mcp.modules.circuit.dab.cycle_vec model: P_in/out, Irms, Ipk, per-edge ZVS residuals.
        Returns losses incl. switching via the LUT, and the residual voltages for the ZVS check."""
        from power_electronics_mcp.modules.circuit.dab import cycle_vec as CV
        from power_electronics_mcp.modules.circuit.devices.model import build

        dev_lv = dev_lv or dev_hv
        dead = (dead_hv_ns * 1e-9, (dead_lv_ns or dead_hv_ns) * 1e-9)
        a1 = np.deg2rad(a1_deg)
        a2 = np.deg2rad(a2_deg)
        r = CV.simulate(
            v1_v,
            v2_v,
            n,
            l_uh * 1e-6,
            f_hz,
            np.array([a1]),
            np.array([a2]),
            np.array([phi_rad]),
            build(dev_hv),
            build(dev_lv),
            kh,
            kl,
            dead,
        )
        from power_electronics_mcp.modules.circuit.devices.swloss import (
            SwLoss,
            dab_losses,
        )

        sw = dab_losses(r, SwLoss(dev_hv), SwLoss(dev_lv), kh, kl, v1_v, v2_v, f_hz)
        return {
            "P_in": _np(r["P_in"]),
            "P_out": _np(r["P_out"]),
            "Irms": _np(r["Irms"]),
            "Ipk": _np(r["Ipk"]),
            "P_cond": _np(r["P_cond"]),
            "P_diode": _np(r["P_diode"]),
            "P_sw": _np(sw["P_sw"]),
            "P_sw_on": _np(sw["P_sw_on"]),
            "P_sw_off": _np(sw["P_sw_off"]),
            "n_hard": _np(sw["n_hard"]),
            "n_partial": _np(sw["n_partial"]),
            "v_r_max_rel": float(np.nanmax(r["v_r"][0]))
            if np.isfinite(r["v_r"][0]).any()
            else None,
            "conv": bool(r["conv"][0]),
        }

    @_logged
    def dab_modulation(
        self,
        mode: str,
        v1_v: float,
        v2_v: float,
        n: float,
        l_uh: float,
        f_hz: float,
        a1_deg: float | list | None = 0.0,
        a2_deg: float | list | None = 0.0,
        phi_rad: float | list | None = None,
        q_a: float | None = None,
        core_alpha: float = 1.4,
        core_beta: float = 2.6,
        full: bool = False,
        nh: int = 50,
        p_target_w: float | list | None = None,
        family: str = "TPS",
        objective: str = "Irms",
    ):
        """Level-1 DAB modulation analysis via power_electronics_mcp.modules.circuit.dab.modulation .

        All modes take the converter point (v1_v, v2_v, n, l_uh, f_hz; L_sigma primary-referred,
        normalised d = n*V2/V1, P_b = V1^2/(8 f L), I_b = V1/(8 f L)).
        mode 'evaluate': a1_deg/a2_deg (deg)/phi_rad (scalars or broadcastable lists) -> physical
        metrics (P_w, P2_w, Irms_a, Ipk_a, backflow per side, DC-side rms/avg, capacitor rms,
        per-edge ZVS switching currents i_zvs_a - ACTUAL side currents, secondary x n, dlam_wb,
        dimensionless core_idx; zvs_n/zvs_all/zvs_min_a against the physical q_a; theta/i_a/
        v1_v/v2_v waveforms when full).
        mode 'harmonics': odd current harmonics h = 1, 3, ... with amplitudes i_h_a (A).
        mode 'sps_phi': p_target_w -> closed-form SPS phase (lower branch; raises beyond the SPS
        maximum d*P_b). mode 'optimise': p_target_w (scalar or list), family (SPS/EPS1/EPS2/DPS/
        TPS), objective (Irms/Ipk/back/back1/back2/Iin_rms/Iout_rms/Icin_rms/Icout/zvs) -> the
        optimised angles and metrics at the target power (multi-start grid + SLSQP polish)."""
        from power_electronics_mcp.modules.circuit.dab import modulation as M

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        def _ang(v, what, allow_list=True):
            if v is None:
                raise RunnerError(f"{what} is required for mode {mode!r}")
            if isinstance(v, (list, tuple)):
                if not v:
                    raise RunnerError(f"{what} must be a non-empty list or a scalar")
                a = np.asarray([_num(x, what) for x in v], float)
            else:
                a = np.asarray([_num(v, what)], float)
            return a

        v1, v2, nn, ll, ff = (
            _num(v1_v, "v1_v"),
            _num(v2_v, "v2_v"),
            _num(n, "n"),
            _num(l_uh, "l_uh"),
            _num(f_hz, "f_hz"),
        )
        if v1 <= 0 or v2 <= 0 or nn <= 0 or ll <= 0 or ff <= 0:
            raise RunnerError("v1_v, v2_v, n, l_uh, f_hz must all be > 0")
        d = nn * v2 / v1
        p_b = v1 * v1 / (8 * ff * ll * 1e-6)
        i_b = v1 / (8 * ff * ll * 1e-6)
        omega = 2 * np.pi * ff

        def _out(v, scale=1.0):
            a = np.asarray(v, float) * scale
            if a.ndim == 0:
                return float(a)
            if a.ndim == 1:
                return float(a[0]) if a.size == 1 else [float(x) for x in a]
            rows = [[float(x) for x in row] for row in a]
            return rows[0] if len(rows) == 1 else rows

        def _angles():
            a1d, a2d, phi = (
                _ang(a1_deg, "a1_deg"),
                _ang(a2_deg, "a2_deg"),
                _ang(phi_rad, "phi_rad"),
            )
            try:
                np.broadcast_arrays(a1d, a2d, phi)
            except ValueError as e:
                raise RunnerError(
                    f"a1_deg/a2_deg/phi_rad must broadcast together: {e}"
                ) from e
            if not (
                np.all(a1d >= 0)
                and np.all(a1d <= 180.0)
                and np.all(a2d >= 0)
                and np.all(a2d <= 180.0)
                and np.all(phi >= 0)
                and np.all(phi <= np.pi)
            ):
                raise RunnerError(
                    "a1/a2 must be within [0, 180] deg, phi within [0, pi]"
                )
            return np.deg2rad(a1d), np.deg2rad(a2d), phi

        if mode == "evaluate":
            a1, a2, phi = _angles()
            r = M.evaluate(
                d,
                a1,
                a2,
                phi,
                core_alpha=_num(core_alpha, "core_alpha"),
                core_beta=_num(core_beta, "core_beta"),
                full=bool(full),
            )
            izvs = np.asarray(r["i_zvs"], float)
            edg_scale = np.asarray(
                [1.0, 1.0, 1.0, 1.0, float(nn), float(nn), float(nn), float(nn)], float
            )
            izvs_a = izvs * edg_scale * i_b
            out = {
                "ok": True,
                "P_w": _out(r["P"], p_b),
                "P2_w": _out(r["P2"], p_b),
                "Irms_a": _out(r["Irms"], i_b),
                "Ipk_a": _out(r["Ipk"], i_b),
                "back1_w": _out(r["back1"], p_b),
                "back2_w": _out(r["back2"], p_b),
                "Iin_rms_a": _out(r["Iin_rms"], i_b),
                "Iout_rms_a": _out(r["Iout_rms"], i_b * nn),
                "Iin_avg_a": _out(r["Iin_avg"], i_b),
                "Iout_avg_a": _out(r["Iout_avg"], i_b * nn),
                "Icin_rms_a": _out(r["Icin_rms"], i_b),
                "Icout_rms_a": _out(r["Icout_rms"], i_b * nn),
                "i_zvs_a": _out(izvs_a),
                "dlam_wb": _out(r["dlam"], v1 / omega),
                "core_idx": _out(r["core_idx"]),
            }
            if q_a is not None:
                qp = _num(q_a, "q_a")
                if qp < 0:
                    raise RunnerError("q_a must be >= 0")
                last = -1 if izvs.ndim == 1 else -2
                sat = izvs_a >= qp
                out["zvs_n"] = [int(x) for x in np.sum(sat, axis=last)]
                out["zvs_all"] = [bool(x) for x in np.all(sat, axis=last)]
                out["zvs_min_a"] = _out(np.min(izvs_a, axis=last))
            if full:
                out["theta"] = _out(r["theta"])
                out["i_a"] = _out(r["i"], i_b)
                out["v1_v"] = _out(r["v1"], v1)
                out["v2_v"] = _out(r["v2"], v1 / nn)
            return out
        if mode == "harmonics":
            a1, a2, phi = _angles()
            if not (a1.size == 1 and a2.size == 1 and phi.size == 1):
                raise RunnerError(
                    "harmonics evaluates a single point - pass scalar angles"
                )
            if int(_num(nh, "nh")) < 1:
                raise RunnerError("nh must be >= 1")
            h, A = M.harmonics(
                d, float(a1[0]), float(a2[0]), float(phi[0]), nh=int(_num(nh, "nh"))
            )
            return {
                "ok": True,
                "h": [int(x) for x in np.asarray(h).reshape(-1)],
                "i_h_a": _out(A, i_b),
            }
        if mode == "sps_phi":
            if p_target_w is None:
                raise RunnerError("p_target_w is required for mode 'sps_phi'")
            pt = (
                [p_target_w]
                if not isinstance(p_target_w, (list, tuple))
                else p_target_w
            )
            if not pt:
                raise RunnerError("p_target_w must be a non-empty list or a scalar")
            pbase = [_num(x, "p_target_w") / p_b for x in pt]
            for x in pbase:
                if x <= 0:
                    raise RunnerError("p_target_w must be > 0")
                if x > d:
                    raise RunnerError(
                        f"p_target_w {x * p_b:.1f} W exceeds the SPS maximum {d * p_b:.1f} W"
                    )
            phi = M.sps_phi(np.asarray(d), np.asarray(pbase))
            phis = [float(x) for x in np.asarray(phi).reshape(-1)]
            return {"ok": True, "phi_rad": phis[0] if len(phis) == 1 else phis}
        if mode == "optimise":
            if p_target_w is None:
                raise RunnerError("p_target_w is required for mode 'optimise'")
            pt = (
                [p_target_w]
                if not isinstance(p_target_w, (list, tuple))
                else p_target_w
            )
            if not pt:
                raise RunnerError("p_target_w must be a non-empty list or a scalar")
            if family not in M.FAMILIES:
                raise RunnerError(
                    f"family must be one of {list(M.FAMILIES)}, got {family!r}"
                )
            valid_obj = {
                "Irms",
                "Ipk",
                "back",
                "back1",
                "back2",
                "Iin_rms",
                "Iout_rms",
                "Icin_rms",
                "Icout",
                "zvs",
            }
            if objective not in valid_obj:
                raise RunnerError(
                    f"objective must be one of {sorted(valid_obj)}, got {objective!r}"
                )
            pbase = np.asarray([_num(x, "p_target_w") / p_b for x in pt], float)
            if np.any(pbase <= 0):
                raise RunnerError("p_target_w must be > 0")
            q = 0.0 if q_a is None else _num(q_a, "q_a") / i_b
            if q < 0:
                raise RunnerError("q_a must be >= 0")
            o = M.optimise(d, pbase, family, objective=objective, q=q)
            if not bool(np.all(o["ok"])):
                raise RunnerError(
                    "optimise did not find a feasible modulation for the target power"
                )
            T = len(pbase)
            res = {
                "ok": True,
                "family": family,
                "a1_deg": [
                    float(np.rad2deg(x)) for x in np.asarray(o["a1"]).reshape(-1)
                ],
                "a2_deg": [
                    float(np.rad2deg(x)) for x in np.asarray(o["a2"]).reshape(-1)
                ],
                "phi_rad": [float(x) for x in np.asarray(o["phi"]).reshape(-1)],
                "P_w": _out(o["P"], p_b),
                "Irms_a": _out(o["Irms"], i_b),
                "Ipk_a": _out(o["Ipk"], i_b),
                "Iin_rms_a": _out(o["Iin_rms"], i_b),
                "Icout_rms_a": _out(o["Icout_rms"], i_b),
                "core_idx": _out(o["core_idx"]),
            }
            if T == 1:
                for k in ("a1_deg", "a2_deg", "phi_rad"):
                    res[k] = res[k][0]
            return res
        raise RunnerError(
            f"mode must be one of evaluate/harmonics/sps_phi/optimise, got {mode!r}"
        )

    @_logged
    def dab_design_space(
        self,
        design: dict,
        l1_table: str,
        points: list[dict],
        families: list[str] | None = None,
        keep: int = 3,
    ):
        """DAB design-space exploration via power_electronics_mcp.modules.circuit.dab.design (L1Table + best_per_family.

        design: the reference-design dict (n, L, f, core {material, ref}, winding, dev_hv, dev_lv,
        kh, kl, Tj, P_nom - validated before use). l1_table: path to a level-1 sweep .npz (keys d,
        p_rel, fam, a1, a2, phi, ok) - caller-supplied; an empty neighborhood falls back to SPS
        (reported). points: [{v1_v, v2_v, p_w}] operating points to evaluate. Returns per point the
        family optima from best_per_family (a1/a2/phi in rad, loss breakdown, P_out)."""
        import re as _re

        from power_electronics_mcp.modules.circuit.dab.design import (
            DesignModel,
            L1Table,
            best_per_family,
        )

        _ident = _re.compile(r"^[A-Za-z0-9_-]+$")

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not isinstance(design, dict) or not design:
            raise RunnerError("design must be a non-empty dict")
        for key in ("n", "L", "f", "dev_hv", "dev_lv", "core"):
            if key not in design:
                raise RunnerError(f"design missing required key {key!r}")
        if (
            _num(design["n"], "n") <= 0
            or _num(design["L"], "L") <= 0
            or _num(design["f"], "f") <= 0
        ):
            raise RunnerError("design n, L, f must all be > 0")
        if not isinstance(design["core"], dict) or "material" not in design["core"]:
            raise RunnerError("design.core must be a dict with 'material'")
        if not isinstance(design["dev_hv"], str) or not isinstance(
            design["dev_lv"], str
        ):
            raise RunnerError("design dev_hv/dev_lv must be device names")
        if not points:
            raise RunnerError("points must be a non-empty list")
        l1 = Path(l1_table)
        if l1.suffix != ".npz" or not l1.is_file():
            raise RunnerError(
                f"l1_table must be an existing .npz file, got {l1_table!r}"
            )
        if keep < 1:
            raise RunnerError("keep must be >= 1")
        fams = list(families) if families else None
        if fams is not None:
            if not fams:
                raise RunnerError("families must be a non-empty list or None")
            for f_ in fams:
                if not isinstance(f_, str) or not _ident.fullmatch(f_):
                    raise RunnerError(f"bad family name {f_!r}")
        pts = []
        for p in points:
            v1 = _num(p.get("v1_v"), "v1_v")
            v2 = _num(p.get("v2_v"), "v2_v")
            pw = _num(p.get("p_w"), "p_w")
            if v1 <= 0 or v2 <= 0 or pw <= 0:
                raise RunnerError(f"bad point {p!r}: v1_v, v2_v, p_w must all be > 0")
            pts.append((v1, v2, pw))
        T = L1Table(l1)
        X = DesignModel(design, lut_root=None)
        from power_electronics_mcp.modules.circuit.dab import modulation as _M

        fams = fams if fams is not None else list(_M.FAMILIES)
        out = []
        for v1, v2, pw in pts:
            r = best_per_family(X, T, v1, v2, pw, families=fams, keep=keep)
            fam = {}
            for name, rec in r.get("fam", {}).items():
                fam[str(name)] = {
                    "a1_rad": float(rec["a1"]),
                    "a2_rad": float(rec["a2"]),
                    "phi_rad": float(rec["phi"]),
                    "P_loss": float(rec["P_loss"]),
                    "P_out": float(rec["P_out"]),
                    "n_hard": float(rec["n_hard"]),
                    "n_partial": float(rec["n_partial"]),
                    "Irms": float(rec["Irms"]),
                    "Ipk": float(rec["Ipk"]),
                }
            out.append(
                {
                    "v1_v": v1,
                    "v2_v": v2,
                    "p_w": pw,
                    "d": float(r["d"]),
                    "p_rel": float(r["p_rel"]),
                    "infeasible": bool(r.get("infeasible", False)),
                    "fam": fam,
                }
            )
        return {"ok": True, "points": out}

    @_logged
    def dab_l1_table(
        self,
        design: dict,
        out_dir: str,
        families: list[str] | None = None,
        objective: str = "Irms",
        q: float = 0.0,
        n_d: int = 9,
        n_p: int = 7,
        p_lo: float = 0.05,
        p_hi: float = 0.95,
        polish: bool = False,
        step_deg: float = 2.0,
    ):
        """Build the level-1 DAB modulation sweep (L1 table) as an .npz for dab_design_space.

        design: reference-design dict (needs n, L, f, V1, and V2 or V2_range; V1_range optional -
        the d grid spans n*V2/V1 over the ranges). Runs the ideal level-1 optimiser (power_electronics_mcp.modules.circuit.dab.
        modulation.optimise, no losses) over a d x p_rel grid for each family/objective and writes
        the combined npz (keys d, p_rel, fam, a1, a2, phi, ok) into the caller-supplied out_dir
        (absolute, OUTSIDE the knowledge base - refused otherwise). Feeds dab_design_space's
        l1_table argument; a real table unlocks the non-SPS families (an all-infeasible sweep
        raises, never writes a stub). This is a BATCH build (about a minute for the default grid;
        polish=False solves the angle grid without the SLSQP polish - the table is a candidate
        source and best_per_family re-evaluates each candidate with the full loss model, so the
        grid-quantised angles are acceptable; pass polish=True / step_deg < 2 for a finer table)."""
        import tempfile

        from power_electronics_mcp.modules.circuit.dab import modulation as _M
        from power_electronics_mcp.modules.circuit.dab.design import L1Table

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not isinstance(design, dict) or not design:
            raise RunnerError("design must be a non-empty dict")
        for key in ("n", "L", "f", "V1"):
            if key not in design:
                raise RunnerError(f"design missing required key {key!r}")
        if "V2" not in design and "V2_range" not in design:
            raise RunnerError("design missing required key 'V2' (or 'V2_range')")
        n_ = _num(design["n"], "n")
        l_ = _num(design["L"], "L")
        f_ = _num(design["f"], "f")
        v1 = _num(design["V1"], "V1")
        rng2 = design.get("V2_range")
        if "V2" in design:
            v2 = _num(design["V2"], "V2")
        else:
            v2 = _num(float(np.mean([float(x) for x in rng2])), "V2_range")
        if n_ <= 0 or l_ <= 0 or f_ <= 0 or v1 <= 0 or v2 <= 0:
            raise RunnerError("design n, L, f, V1, V2 must all be > 0")
        valid_obj = {
            "Irms",
            "Ipk",
            "back",
            "back1",
            "back2",
            "Iin_rms",
            "Iout_rms",
            "Icin_rms",
            "Icout",
            "zvs",
        }
        if objective not in valid_obj:
            raise RunnerError(
                f"objective must be one of {sorted(valid_obj)}, got {objective!r}"
            )
        q = _num(q, "q")
        if q < 0:
            raise RunnerError("q must be >= 0")
        n_d = int(n_d)
        n_p = int(n_p)
        if n_d < 1 or n_p < 1:
            raise RunnerError("n_d and n_p must be >= 1")
        p_lo = _num(p_lo, "p_lo")
        p_hi = _num(p_hi, "p_hi")
        if p_lo < 0 or p_hi <= p_lo:
            raise RunnerError("p_lo must be >= 0 and p_hi > p_lo")
        step_deg = _num(step_deg, "step_deg")
        if step_deg <= 0:
            raise RunnerError("step_deg must be > 0")
        fams = list(families) if families is not None else list(_M.FAMILIES)
        if not fams:
            raise RunnerError("families must be a non-empty list or None")
        for fam in fams:
            if not isinstance(fam, str) or fam not in _M.FAMILIES:
                raise RunnerError(f"family must be one of {_M.FAMILIES}, got {fam!r}")

        rng1 = design.get("V1_range")
        rng2 = design.get("V2_range")
        v1_lo = min(v1, float(rng1[0])) if rng1 else v1
        v1_hi = max(v1, float(rng1[1])) if rng1 else v1
        v2_lo = min(v2, float(rng2[0])) if rng2 else v2
        v2_hi = max(v2, float(rng2[1])) if rng2 else v2
        d_grid = np.linspace(n_ * v2_lo / v1_hi, n_ * v2_hi / v1_lo, n_d)
        p_grid = np.linspace(p_lo, p_hi, n_p)
        p_b = v1 * v1 / (8 * f_ * l_)
        rows: dict[tuple, list] = {}
        for d in d_grid:
            for fam in fams:
                o = _M.optimise(
                    d,
                    p_grid,
                    fam,
                    objective=objective,
                    q=q,
                    polish=polish,
                    step_deg=step_deg,
                )
                for j in range(n_p):
                    if bool(o["ok"][j]):
                        key = (round(float(d), 3), round(float(p_grid[j]), 3))
                        rows.setdefault(key, []).append(
                            (
                                fam,
                                float(o["a1"][j]),
                                float(o["a2"][j]),
                                float(o["phi"][j]),
                            )
                        )
        if not rows:
            raise RunnerError(
                "level-1 sweep produced no feasible points - widen the p_rel range or check the design"
            )
        n_ok = sum(len(v) for v in rows.values())
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        dest = _safe_dest(out, "l1_table.npz")
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp = Path(td) / "l1_table.npz"
            l1 = L1Table.__new__(L1Table)
            l1.rows = rows
            l1.save_combined(tmp)
            os.replace(tmp, dest)
        return {
            "ok": True,
            "path": str(dest),
            "d_grid": [float(x) for x in d_grid],
            "p_rel_grid": [float(x) for x in p_grid],
            "families": list(fams),
            "n_points": int(n_d * n_p * len(fams)),
            "n_ok": int(n_ok),
            "p_b_w": float(p_b),
            "p_rel_ceiling": float(max(d_grid)),
        }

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
        """DAB SPS point in ngspice via the verified recipe template (fast smooth-switch model, 1-3 s/point).

        Implementation: engine/spice/backends/ngspice.py::run_ngspice_dab_sps (drives the
        recipe knowledge/demo_dab/recipes/dab_sps_power_control.py). Requires ngspice 47 on PATH."""
        from power_electronics_mcp.engine.spice.backends.ngspice import (
            run_ngspice_dab_sps,
        )

        return run_ngspice_dab_sps(
            self,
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


# ---- MCP wrappers (facade registered as tools) ----


def dab_phi_solve(
    t,
    v1_v: float,
    v2_v: float,
    n: float,
    l_uh: float,
    f_hz: float,
    p_target_w: float,
    a1_deg: float = 0.0,
    a2_deg: float = 0.0,
) -> dict[str, Any]:
    """Inverse DAB design: phase shift phi needed for a target power (analytic waveform model).

    Uses power_electronics_mcp.modules.circuit.dab.analytic.solve_phi (bracketed on the unimodal P(phi) curve of the piecewise-linear
    waveform model, which includes the inner angles alpha1/alpha2). The reported p_analytic_w is the power
    of that same waveform at the solved phi - consistent with the solver, not the ideal SPS closed form.
    The model ignores dead time, R and losses - expect +-3 % deviation vs the loss-inclusive cycle_vec
    model (budget >= 5 % when dead time is a large fraction of the phase shift). If the target power is
    above the converter maximum for this L, the tool returns an error ('not reachable'). Use
    dab_operating_point when you need losses, Irms or the ZVS check."""
    try:
        return t.dab_phi_solve(v1_v, v2_v, n, l_uh, f_hz, p_target_w, a1_deg, a2_deg)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def dab_operating_point(
    t,
    v1_v: float,
    v2_v: float,
    n: float,
    l_uh: float,
    f_hz: float,
    a1_deg: float = 0.0,
    a2_deg: float = 0.0,
    phi_rad: float = 0.4,
    dev_hv: str = "IMT65R020M2H",
    dev_lv: str | None = None,
    kh: int = 1,
    kl: int = 1,
    dead_hv_ns: float = 100.0,
    dead_lv_ns: float | None = None,
) -> dict[str, Any]:
    """DAB operating point via power_electronics_mcp.modules.circuit.dab.cycle_vec: P_in/out, Irms, Ipk, conduction + LUT switching losses, per-edge ZVS residuals.

    v_r_max_rel is the largest per-edge residual voltage relative to the leg voltage; ZVS holds when it is
    small (verified boundary: <= ~0.05, i.e. 5 % residual). n_hard / n_partial count hard / partial-ZVS edges.

    Accuracy :
    - cycle_vec is validated +/-10 % vs SPICE (P and I_rms); vs the ideal analytic waveform it deviates
      1.1-3.1 % at ZVS points because dead time is included - budget comparisons to >= 5 %.
    - No magnetising branch and no core loss: add those separately for full-loss totals.
    - The dead-band trap: when the phase shift is comparable to dead + t_off + t_on (e.g. phi < ~4.5 deg at
      100 kHz / 100 ns dead), P_out pins at a floor independent of phi and single-edge ZVS analysis is
      invalid - use this periodic model in that region.
    - ZVS load limit (400 V/48 V SPS): HV loses ZVS far above LV; LV keeps ZVS to ~1/4 of the HV boundary load."""
    try:
        return t.dab_operating_point(
            v1_v,
            v2_v,
            n,
            l_uh,
            f_hz,
            a1_deg,
            a2_deg,
            phi_rad,
            dev_hv,
            dev_lv,
            kh,
            kl,
            dead_hv_ns,
            dead_lv_ns,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def dab_modulation(
    t,
    mode: str,
    v1_v: float,
    v2_v: float,
    n: float,
    l_uh: float,
    f_hz: float,
    a1_deg: float | list | None = 0.0,
    a2_deg: float | list | None = 0.0,
    phi_rad: float | list | None = None,
    q_a: float | None = None,
    core_alpha: float = 1.4,
    core_beta: float = 2.6,
    full: bool = False,
    nh: int = 50,
    p_target_w: float | list | None = None,
    family: str = "TPS",
    objective: str = "Irms",
) -> dict[str, Any]:
    """Level-1 DAB modulation analysis via power_electronics_mcp.modules.circuit.dab.modulation .

    Converter point (v1_v, v2_v, n, l_uh, f_hz); normalised d = n*V2/V1, P_b = V1^2/(8 f L),
    I_b = V1/(8 f L). mode 'evaluate': a1_deg/a2_deg (deg)/phi_rad (scalars or broadcastable
    lists) -> P_w, P2_w, Irms_a, Ipk_a, backflow, DC-side and capacitor rms and per-edge ZVS
    switching currents in ACTUAL side units (secondary-side quantities x n), dlam_wb, core_idx
    (zvs_n/zvs_all/zvs_min_a against a physical q_a; waveforms with full). mode 'harmonics':
    odd current harmonics h and i_h_a. mode 'sps_phi': p_target_w > 0 -> SPS phase (lower
    branch; raises beyond d*P_b). mode 'optimise': p_target_w > 0, family (SPS/EPS1/EPS2/DPS/
    TPS), objective (Irms/Ipk/back/back1/back2/Iin_rms/Iout_rms/Icin_rms/Icout/zvs) ->
    optimised angles + metrics at the target power (multi-start grid + SLSQP polish)."""
    try:
        return t.dab_modulation(
            mode,
            v1_v,
            v2_v,
            n,
            l_uh,
            f_hz,
            a1_deg,
            a2_deg,
            phi_rad,
            q_a,
            core_alpha,
            core_beta,
            full,
            nh,
            p_target_w,
            family,
            objective,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def dab_design_space(
    t,
    design: dict,
    l1_table: str,
    points: list[dict],
    families: list[str] | None = None,
    keep: int = 3,
) -> dict[str, Any]:
    """DAB design-space exploration via power_electronics_mcp.modules.circuit.dab.design (L1Table + best_per_family.

    design: the reference-design dict - keys n, L, f (SI), core {material, ref}, winding,
    dev_hv/dev_lv (device names with a KB swloss LUT), kh, kl, Tj, P_nom. l1_table: path to a
    level-1 sweep .npz (keys d, p_rel, fam, a1, a2, phi, ok) - caller-supplied; an empty
    neighborhood falls back to SPS (best_per_family's own fallback, reported per family).
    points: [{v1_v, v2_v, p_w}] operating points. Returns per point the family optima
    (a1/a2/phi rad, P_loss, P_out, hard/partial-ZVS edge counts, Irms/Ipk) and d/p_rel;
    infeasible points (p_rel >= 0.995) are marked, not failed. Every value validated before any
    solver call; a bad L1 path, design or point raises."""
    try:
        return t.dab_design_space(design, l1_table, points, families, keep)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def dab_l1_table(
    t,
    design: dict,
    out_dir: str,
    families: list[str] | None = None,
    objective: str = "Irms",
    q: float = 0.0,
    n_d: int = 9,
    n_p: int = 7,
    p_lo: float = 0.05,
    p_hi: float = 0.95,
    polish: bool = False,
    step_deg: float = 2.0,
) -> dict[str, Any]:
    """Build the level-1 DAB modulation sweep (L1 table) as an .npz for dab_design_space.

    design: reference-design dict (needs n, L, f, V1, and V2 or V2_range; V1_range optional -
    the d grid spans n*V2/V1 over the ranges). Runs the ideal level-1 optimiser (power_electronics_mcp.modules.circuit.dab.
    modulation.optimise, no losses) over a d x p_rel grid for each family/objective and writes
    the combined npz (keys d, p_rel, fam, a1, a2, phi, ok) into the caller-supplied out_dir
    (absolute, OUTSIDE the knowledge base - refused otherwise). Feeds dab_design_space's
    l1_table argument; a real table unlocks the non-SPS families (an all-infeasible sweep
    raises, never writes a stub). This is a BATCH build (about a minute for the default grid;
    polish=False solves the angle grid without the SLSQP polish - the table is a candidate
    source and best_per_family re-evaluates each candidate with the full loss model, so the
    grid-quantised angles are acceptable; pass polish=True / step_deg < 2 for a finer table)."""
    try:
        return t.dab_l1_table(
            design,
            out_dir,
            families,
            objective,
            q,
            n_d,
            n_p,
            p_lo,
            p_hi,
            polish,
            step_deg,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def ngspice_dab_sps(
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
) -> dict[str, Any]:
    """DAB SPS point in ngspice via the verified recipe template (fast smooth-switch model, 1-3 s/point).

    Implementation: engine/spice/backends/ngspice.py::run_ngspice_dab_sps (drives the
    recipe knowledge/demo_dab/recipes/dab_sps_power_control.py). Requires ngspice 47 on PATH."""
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


DAB_TOOLS = [
    dab_phi_solve,
    dab_operating_point,
    dab_modulation,
    dab_design_space,
    dab_l1_table,
    ngspice_dab_sps,
]
