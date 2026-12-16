"circuit tools: implementations (Tools mixin) + MCP wrappers."

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from power_electronics_mcp.runner import RunnerError
from power_electronics_mcp.tools._base import _logged, _np, _require_out_dir, _safe_dest


class CircuitTools:
    @_logged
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
        from lepy.dab.analytic import metrics, solve_phi, waveform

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
        """DAB operating point via the verified lepy.dab.cycle_vec model: P_in/out, Irms, Ipk, per-edge ZVS residuals.
        Returns losses incl. switching via the LUT, and the residual voltages for the ZVS check."""
        from lepy.dab import cycle_vec as CV
        from lepy.devices.model import build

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
        from lepy.devices.swloss import SwLoss, dab_losses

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
        """Level-1 DAB modulation analysis via lepy.dab.modulation .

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
        from lepy.dab import modulation as M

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
        """DAB design-space exploration via lepy.dab.design (L1Table + best_per_family.

        design: the reference-design dict (n, L, f, core {material, ref}, winding, dev_hv, dev_lv,
        kh, kl, Tj, P_nom - validated before use). l1_table: path to a level-1 sweep .npz (keys d,
        p_rel, fam, a1, a2, phi, ok) - caller-supplied; an empty neighborhood falls back to SPS
        (reported). points: [{v1_v, v2_v, p_w}] operating points to evaluate. Returns per point the
        family optima from best_per_family (a1/a2/phi in rad, loss breakdown, P_out)."""
        import re as _re

        from lepy.dab.design import DesignModel, L1Table, best_per_family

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
        from lepy.dab import modulation as _M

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
        the d grid spans n*V2/V1 over the ranges). Runs the ideal level-1 optimiser (lepy.dab.
        modulation.optimise, no losses) over a d x p_rel grid for each family/objective and writes
        the combined npz (keys d, p_rel, fam, a1, a2, phi, ok) into the caller-supplied out_dir
        (absolute, OUTSIDE the knowledge base - refused otherwise). Feeds dab_design_space's
        l1_table argument; a real table unlocks the non-SPS families (an all-infeasible sweep
        raises, never writes a stub). This is a BATCH build (about a minute for the default grid;
        polish=False solves the angle grid without the SLSQP polish - the table is a candidate
        source and best_per_family re-evaluates each candidate with the full loss model, so the
        grid-quantised angles are acceptable; pass polish=True / step_deg < 2 for a finer table)."""
        import tempfile

        from lepy.dab import modulation as _M
        from lepy.dab.design import L1Table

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
        """Base temperature of a plate-fin heat sink for a dissipated power (lepy.thermal.convection)."""
        from lepy.thermal.convection import PlateFinHeatsink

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
        """ZVS evaluation of bridge-converter switches via lepy.devices.zvs .

        t_s: common time axis (s). switches: {name: {vds (V), cmd (logic 0/1), compl=<complementary
        switch name>, lo=0, hi=1}} - arrays on t_s. v_bus: bus voltage (V). For every turn-on command
        (rising crossing at 0.5*(lo+hi)) the tool reports v_res = |v_ds| at the last sample before
        t_on - guard, the commutation margin (dead-time reserve; None when the commutation never
        finishes before the probe or the complement turned off outside the data window - JSON has no
        -inf), the class (zvs/partial/hard by v_res vs tol/0.5 of V_bus) and the capacitive turn-on
        energy (C_oss * v_res^2, None without c_oss). Returns per-edge events plus a worst-case
        summary (per switch, v_res_max, margin_min, P_on_cap - None without c_oss). A window with no
        turn-on commands returns n_events 0 and summary None."""
        from lepy.devices.zvs import evaluate, summary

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
        """Hard-switching turn-on/turn-off energies of a semiconductor from the bundled DPT LUT (lepy.devices.swloss)."""
        from lepy.devices.swloss import SwLoss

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
        """Analytic gate-drive waveforms (lepy.gatedrive.analytic, card )."""
        from lepy.gatedrive import analytic as ga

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
        """Victim gate-loop crosstalk via lepy.gatedrive .

        Simulates the OFF gate of a half-bridge during the partner's switching edge:
        partner_dvdt_vps / partner_v_swing_v define the drain swing (edge 'turn_on' = rising drain,
        the classic victim re-turn-on crosstalk; 'turn_off' = falling), optional
        partner_didt_a_per_s / partner_current_a add the common-source di/dt component.
        GateLoop params: c_gs_f, c_gd_f (internal capacitances), r_gint_ohm, r_off_ohm (external R_G,off
        + driver sink), l_g_h / l_cs_h (gate-loop and common-source inductance), v_off_v (driver low
        level), r_clamp_ohm / i_clamp_a (Miller clamp). Returns peak/valley of the internal v_gs
        (channel-relevant) and the trace; a clamp must lower the peak (verified)."""
        from lepy.gatedrive.victim import GateLoop, simulate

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
        from lepy.gatedrive.edges import partner_turn_off, partner_turn_on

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


def dab_phi_solve(t, 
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

    Uses lepy.dab.analytic.solve_phi (bracketed on the unimodal P(phi) curve of the piecewise-linear
    waveform model, which includes the inner angles alpha1/alpha2). The reported p_analytic_w is the power
    of that same waveform at the solved phi - consistent with the solver, not the ideal SPS closed form.
    The model ignores dead time, R and losses - expect +-3 % deviation vs the loss-inclusive cycle_vec
    model (budget >= 5 % when dead time is a large fraction of the phase shift). If the target power is
    above the converter maximum for this L, the tool returns an error ('not reachable'). Use
    dab_operating_point when you need losses, Irms or the ZVS check."""
    try:
        return t.dab_phi_solve(
            v1_v, v2_v, n, l_uh, f_hz, p_target_w, a1_deg, a2_deg
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def dab_operating_point(t, 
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
    """DAB operating point via lepy.dab.cycle_vec: P_in/out, Irms, Ipk, conduction + LUT switching losses, per-edge ZVS residuals.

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


def dab_modulation(t, 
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
    """Level-1 DAB modulation analysis via lepy.dab.modulation .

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


def dab_design_space(t, 
    design: dict,
    l1_table: str,
    points: list[dict],
    families: list[str] | None = None,
    keep: int = 3,
) -> dict[str, Any]:
    """DAB design-space exploration via lepy.dab.design (L1Table + best_per_family.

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


def dab_l1_table(t, 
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
    the d grid spans n*V2/V1 over the ranges). Runs the ideal level-1 optimiser (lepy.dab.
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


def efficiency_summary(t, 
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


def heatsink_sizing(t, 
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
    """Plate-fin heat-sink base temperature and R_sa for a dissipated power (lepy.thermal.convection).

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


def devices_zvs(t, 
    t_s: list,
    switches: dict,
    v_bus: float,
    guard_s: float = 0.0,
    tol: float = 0.05,
    t_from: float | None = None,
    c_oss_f: float | None = None,
) -> dict[str, Any]:
    """ZVS evaluation of bridge-converter switches via lepy.devices.zvs .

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


def switch_loss(t, 
    part: str, i_a: float, v_v: float, t_c: float = 100.0
) -> dict[str, Any]:
    """Hard-switching turn-on/turn-off energies from the bundled double-pulse LUT (lepy.devices.swloss).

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


def gatedrive_design(t, 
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
    """Analytic gate-drive waveforms (lepy.gatedrive.analytic, card ).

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


def gatedrive_victim(t, 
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
    """Victim gate-loop crosstalk via lepy.gatedrive .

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


TOOLS = [dab_phi_solve, dab_operating_point, dab_modulation, dab_design_space, dab_l1_table, efficiency_summary, heatsink_sizing, devices_zvs, switch_loss, gatedrive_design, gatedrive_victim]
