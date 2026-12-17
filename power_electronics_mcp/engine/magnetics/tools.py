"magnetics tools: implementations (Tools mixin) + MCP wrappers."

from __future__ import annotations

from typing import Any

import numpy as np

from power_electronics_mcp.core._base import _logged
from power_electronics_mcp.core.runner import RunnerError


class MagneticsTools:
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
        """elmer_magnetics - thin mixin; implementation in backends/elmer.py."""
        from power_electronics_mcp.engine.magnetics.backends.elmer import (
            run_elmer_magnetics,
        )

        return run_elmer_magnetics(
            self, core, mu_r, conductors, cases, axisym, ranks, timeout_s, out_dir
        )

    @_logged
    def material_lookup(self, material: str):
        """Return the bundled data of a ferrite material (manufacturer, composition, source)."""
        from power_electronics_mcp.modules.common.paths import material as material_path

        p = material_path(material)
        if not p.is_dir():
            raise RunnerError(f"material not found: {material}")
        import yaml

        d = yaml.safe_load((p / "data.yaml").read_text(encoding="utf-8"))
        return {
            "material": d.get("material"),
            "manufacturer": d.get("manufacturer"),
            "composition": d.get("composition"),
            "source": d.get("source"),
        }

    @_logged
    def magnetics_cores(
        self,
        core: str,
        f_hz: float | None = None,
        b_pk_t: float | None = None,
        material: str = "n97",
        t_c: float = 100.0,
    ):
        """Core geometry (PQ) from the bundled YAMLs + optional loss scaling P_v x V_e."""
        import re

        from power_electronics_mcp.modules.magnetics.cores import PQCore

        if not re.fullmatch(r"[A-Za-z0-9_-]+", core):
            raise RunnerError(
                f"core name {core!r} must be a plain name ([A-Za-z0-9_-]+) - use e.g. 'pq40_40_tdk'"
            )
        base = self.kb / "magnetics" / "cores" / "pq"
        yaml_path = (base / f"{core}.yaml").resolve()
        if not yaml_path.is_relative_to(base.resolve()) or not yaml_path.is_file():
            raise RunnerError(
                f"core {core!r} not found in the bundled PQ core data (pq40_40_tdk, pq50_50_tdk)"
            )
        c = PQCore.from_yaml(yaml_path)
        out = {
            "ok": True,
            "name": c.name,
            "A_e_m2": float(c.A_e),
            "l_e_m": float(c.l_e),
            "V_e_m3": float(c.V_e),
            "A_min_m2": float(c.A_min),
            "mass_kg": float(c.mass),
            "source": c.source,
        }
        if f_hz is not None and b_pk_t is not None:
            pv = self.core_loss(material, f_hz, b_pk_t, t_c)["P_v"]
            out["core_loss_W"] = float(pv * c.V_e)
        return out

    @_logged
    def transformer_design(
        self,
        core: str,
        v1_v: float,
        f_hz: float,
        b_pk_target_t: float,
        n_ratio: float = 1.0,
        l_sigma_uh: float | None = None,
        material: str = "n97",
        build_m: float = 1e-3,
    ):
        """Transformer turns, flux and magnetising inductance for a full-bridge winding on a bundled PQ core.

        N_pri = V1 / (4 * B_pk * A_e * f) for the symmetric +-V1 square wave (B swings -B_pk..+B_pk per half
        period); B_pk reported for the rounded turn count. L_m = N^2 * A_L (ungapped A_L from the core YAML,
        e.g. N97 4500 nH). Mean turn length MLT = pi * (post diameter + build); winding length = N * MLT.
        l_sigma_uh (e.g. the DAB series inductance): also returns L_m/L_sigma and whether L_m >> L_sigma
        (>= 5x, so the magnetising branch does not disturb power transfer)."""
        import re as _re

        import yaml as _yaml

        from power_electronics_mcp.modules.magnetics.cores import PQCore

        if not _re.fullmatch(r"[A-Za-z0-9_-]+", core):
            raise RunnerError(
                f"core name {core!r} must be a plain name ([A-Za-z0-9_-]+) - use e.g. 'pq40_40_tdk'"
            )
        base = self.kb / "magnetics" / "cores" / "pq"
        yaml_path = (base / f"{core}.yaml").resolve()
        if not yaml_path.is_relative_to(base.resolve()) or not yaml_path.is_file():
            raise RunnerError(
                f"core {core!r} not found in the bundled PQ core data (pq40_40_tdk, pq50_50_tdk)"
            )
        c = PQCore.from_yaml(yaml_path)
        v1 = float(v1_v)
        f = float(f_hz)
        b_t = float(b_pk_target_t)
        nr = float(n_ratio)
        if v1 <= 0 or f <= 0 or b_t <= 0 or nr <= 0:
            raise RunnerError("v1_v, f_hz, b_pk_target_t and n_ratio must all be > 0")
        if c.A_e <= 0:
            raise RunnerError(f"core {core!r}: no effective area in the KB")
        b_max = v1 / (4 * c.A_e * f)  # one turn = the largest reachable flux density
        if b_t > b_max:
            raise RunnerError(
                f"b_pk_target_t {b_t:.4g} not reachable on {core!r}: one turn already gives "
                f"{b_max:.4g} T (lower B_pk or pick a bigger core)"
            )
        n_pri = max(1, round(v1 / (4 * b_t * c.A_e * f)))
        n_sec = max(1, round(n_pri / nr))
        b_actual = v1 / (4 * n_pri * c.A_e * f)
        y = _yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        al = None
        for row in y.get("AL_table_ungapped", []) or []:
            if str(row.get("material", "")).lower() == str(material).lower():
                al = row.get("AL_nH")
        if al is None:
            mats = sorted(
                str(r.get("material")) for r in y.get("AL_table_ungapped", []) or []
            )
            raise RunnerError(
                f"material {material!r} not in the ungapped A_L table of {core!r} "
                f"(available: {', '.join(mats) or 'none'})"
            )
        l_m = float(n_pri**2) * float(al) * 1e-9
        mlt = float(np.pi * (c.F + build_m))
        out = {
            "ok": True,
            "core": c.name,
            "material": material,
            "n_turns_pri": n_pri,
            "n_turns_sec": n_sec,
            "b_pk_actual_t": float(b_actual),
            "A_e_m2": float(c.A_e),
            "l_m_h": float(l_m),
            "i_m_a": float(v1 / (2 * np.pi * f * l_m)),
            "mlt_m": float(mlt),
            "winding_length_pri_m": float(n_pri * mlt),
            "winding_length_sec_m": float(n_sec * mlt),
            "source": c.source,
        }
        if l_sigma_uh is not None:
            l_s = float(l_sigma_uh) * 1e-6
            if l_s <= 0:
                raise RunnerError("l_sigma_uh must be > 0")
            out["l_sigma_h"] = l_s
            out["l_m_l_sigma_ratio"] = float(l_m / l_s)
            out["l_m_vs_l_sigma_ok"] = bool(l_m >= 5 * l_s)
        return out

    @_logged
    def core_loss(
        self,
        material: str,
        f_hz: float,
        b_pk_t: float,
        t_c: float = 100.0,
        waveform: str = "sin",
        d0: float | None = None,
    ):
        """Core specific loss P_v (W/m3) of a ferrite material at f, B_peak, T.
        waveform: 'sin' | 'trapezoid' (flux from a three-level voltage, D0 = zero-volt fraction).
        sine uses the datasheet curve model (CurveModel, verified 2026-12 pilot: N97 42.3 kW/m3 at 100 kHz/0.1 T/100 C)
        when pv_f_vector.csv exists, else the band fit; trapezoid uses a local Steinmetz evaluated at f_eq = f/(1-D0)
        (verified pilot: N97 58.2, 3C97 70.6 kW/m3), falling back to the band fit without a curve file."""
        import csv

        from power_electronics_mcp.engine.magnetics.backends import coreloss as cl
        from power_electronics_mcp.modules.common.paths import material as material_path
        from power_electronics_mcp.modules.magnetics.coreloss_map import CurveModel

        p = material_path(material)
        if waveform == "sin":
            curve = p / "pv_f_vector.csv"
            if curve.is_file():
                rows = [
                    (float(r["f_Hz"]), float(r["B_T"]), float(r["Pv_W_m3"]))
                    for r in csv.DictReader(curve.open(newline=""))
                    if float(r["T_C"]) == t_c
                ]
                if rows:
                    f, B, pv = (
                        np.array([r[0] for r in rows]),
                        np.array([r[1] for r in rows]),
                        np.array([r[2] for r in rows]),
                    )
                    model = CurveModel(f, B, pv, T_C=t_c)
                    pv_val = float(model.pv_sin(f_hz, b_pk_t))
                    return self._core_loss_out(
                        material, pv_val, f_hz, b_pk_t, t_c, waveform, "curve"
                    )
            s, _ = cl.fit_band(material)
            return self._core_loss_out(
                material,
                float(s.pv_sin(f_hz, b_pk_t, t_c)),
                f_hz,
                b_pk_t,
                t_c,
                waveform,
                "band",
            )
        if waveform == "trapezoid":
            if d0 is None:
                raise RunnerError(
                    "trapezoid waveform needs d0 (zero-volt fraction of the period)"
                )
            feq = f_hz / (1 - d0)
            curve = p / "pv_f_vector.csv"
            if curve.is_file():
                rows = [
                    (float(r["f_Hz"]), float(r["B_T"]), float(r["Pv_W_m3"]))
                    for r in csv.DictReader(curve.open(newline=""))
                    if float(r["T_C"]) == t_c
                ]
                if rows:
                    f, B, pv = (
                        np.array([r[0] for r in rows]),
                        np.array([r[1] for r in rows]),
                        np.array([r[2] for r in rows]),
                    )
                    model = CurveModel(f, B, pv, T_C=t_c)
                    k, a, b = model.local(feq, b_pk_t)
                    a, b = float(np.ravel(a)[0]), float(np.ravel(b)[0])
                    st = cl.Steinmetz(
                        material,
                        float(k),
                        float(a),
                        float(b),
                        (1.0, 0.0, 0.0),
                        (f.min(), f.max()),
                        (B.min(), B.max()),
                        (t_c, t_c),
                        len(rows),
                    )
                    pv_val = float(st.pv_trapezoid(f_hz, b_pk_t, d0, t_c))
                    return self._core_loss_out(
                        material, pv_val, f_hz, b_pk_t, t_c, waveform, "local-steinmetz"
                    )
            s, _ = cl.fit_band(material)
            return self._core_loss_out(
                material,
                float(s.pv_trapezoid(f_hz, b_pk_t, d0, t_c)),
                f_hz,
                b_pk_t,
                t_c,
                waveform,
                "band",
            )
        raise RunnerError("waveform must be 'sin' or 'trapezoid'")

    @_logged
    def core_loss_pwl(
        self,
        material: str,
        t_s: list,
        b_s: list,
        t_c: float,
        f_hz: float | None = None,
    ):
        """iGSE core loss from an arbitrary piecewise-linear flux waveform via power_electronics_mcp.modules.magnetics.coreloss .

        material: the KB material (fitted to a Steinmetz model - k, alpha, beta plus the quadratic
        temperature factor ct). t_s/b_s: one period of the flux waveform (s / T, strictly increasing
        t, signed B - peak is max|B|); f_hz: optional (default inferred from the period). Returns
        P_v (W/m3) and the fitted model parameters (k, alpha, beta, ct, ki) plus the valid
        f/B/T ranges - queries outside them raise (the fit extrapolates, never silently). The iGSE
        reduces to the Steinmetz value on a sine flux and to the closed-form 3-level expression on
        a trapezoid flux (both standard identities, verified in the tests)."""
        from power_electronics_mcp.engine.magnetics.backends.coreloss import fit

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        try:
            s, _ = fit(material)
        except (FileNotFoundError, KeyError, OSError) as e:
            raise RunnerError(
                f"unknown material {material!r} or missing datasheet data"
            ) from e
        t = np.asarray([_num(x, "t_s") for x in t_s], float)
        b = np.asarray([_num(x, "b_s") for x in b_s], float)
        if t.size == 0 or b.size == 0:
            raise RunnerError("t_s and b_s must be non-empty")
        if t.size != b.size:
            raise RunnerError("t_s and b_s must have the same length")
        if np.any(np.diff(t) <= 0):
            raise RunnerError("t_s must be strictly increasing")
        if t.size < 2:
            raise RunnerError("t_s needs at least two samples")
        tc = _num(t_c, "t_c")
        if not (s.T_range[0] <= tc <= s.T_range[1]):
            raise RunnerError(f"t_c {tc:g} C outside the fitted T range {s.T_range}")
        bpk = float(np.max(np.abs(b)))
        if not (s.B_range[0] <= bpk <= s.B_range[1]):
            raise RunnerError(
                f"peak |B| {bpk:g} T outside the fitted B range {s.B_range}"
            )
        f = 1.0 / float(t[-1] - t[0]) if f_hz is None else _num(f_hz, "f_hz")
        if f <= 0:
            raise RunnerError("period must be positive (f_hz or t_s span)")
        if f_hz is not None and abs(1.0 / (t[-1] - t[0]) - f) / f > 1e-6:
            raise RunnerError(
                f"f_hz {f:g} Hz does not match the waveform period "
                f"({1.0 / (t[-1] - t[0]):g} Hz) - the iGSE integrates over t_s"
            )
        lo, hi = s.f_range
        if not (f >= lo * (1 - 1e-9) and f <= hi * (1 + 1e-9)):
            raise RunnerError(f"f {f:g} Hz outside the fitted f range {s.f_range}")
        pv = float(s.pv_pwl(t, b, tc))
        if not np.isfinite(pv):
            raise RunnerError("iGSE produced a non-finite loss")
        return {
            "ok": True,
            "P_v_w_per_m3": pv,
            "k": float(s.k),
            "alpha": float(s.alpha),
            "beta": float(s.beta),
            "ct": [float(x) for x in s.ct],
            "ki": float(s.ki()),
            "f_hz": float(f),
            "b_range": [float(x) for x in s.B_range],
            "f_range": [float(x) for x in s.f_range],
            "t_range": [float(x) for x in s.T_range],
        }

    @_logged
    def magnetics_bias_loss(
        self,
        rows: list[dict],
        kind: str,
        t_c: float,
        f0_hz: float,
        f_hz: float | list,
        b_pk_t: float | list,
        h_am: float | list = 0.0,
        f_band: float = 1.45,
        biases_am: list | None = None,
    ):
        """Bias-aware ferrite core loss via power_electronics_mcp.modules.magnetics.magnet_model .

        rows: the measured/simulated loss dataset, one dict per point with columns Frequency [Hz],
        Flux_Density [T] (AC peak), DC_Bias [A/m], Duty_P/Duty_N, Temperature [degC],
        Power_Loss [W/m3]. kind: 'sine' selects rows with Duty_P == -1; 'tri<D>' (e.g. tri0.5)
        selects the duty pair Duty_P = D, Duty_N = 1-D. f0_hz: the model's reference frequency
        band centre; queries at f_hz / b_pk_t / h_am return P_v interpolated log-linearly in DC
        bias H. Returns P_v per query point, the local Steinmetz exponents (alpha, beta) at the
        LOWEST bias level, and a coverage report (query points outside the measured B range /
        above the highest bias level - the fit extrapolates there). Positive quantities
        (f, B, P) must be > 0; biases_am strictly ascending when given."""
        import pandas as pd

        from power_electronics_mcp.modules.magnetics.magnet_model import MagnetModel

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not rows:
            raise RunnerError("rows must be a non-empty list")
        cols = {
            "Frequency",
            "Flux_Density",
            "DC_Bias",
            "Duty_P",
            "Duty_N",
            "Temperature",
            "Power_Loss",
        }
        for i, r in enumerate(rows):
            missing = cols - set(r)
            if missing:
                raise RunnerError(f"row {i}: missing columns {sorted(missing)}")
            for c in sorted(cols):
                if not np.isfinite(float(r[c])):
                    raise RunnerError(f"row {i}: column {c!r} must be finite")
            for c in ("Frequency", "Flux_Density", "Power_Loss"):
                if float(r[c]) <= 0:
                    raise RunnerError(f"row {i}: column {c!r} must be > 0")
        if not isinstance(kind, str) or not (kind == "sine" or kind.startswith("tri")):
            raise RunnerError(f"kind must be 'sine' or 'tri<D>', got {kind!r}")
        if kind != "sine" and not (
            len(kind) > 3 and kind[3:].replace(".", "").isdigit()
        ):
            raise RunnerError(f"kind {kind!r}: 'tri<D>' needs a duty D, e.g. tri0.5")
        f0 = _num(f0_hz, "f0_hz")
        if f0 <= 0:
            raise RunnerError("f0_hz must be > 0")
        if _num(f_band, "f_band") <= 1.0:
            raise RunnerError("f_band must be > 1")
        fa = np.atleast_1d(
            np.asarray(
                [_num(x, "f_hz") for x in (f_hz if isinstance(f_hz, list) else [f_hz])],
                float,
            )
        )
        ba = np.atleast_1d(
            np.asarray(
                [
                    _num(x, "b_pk_t")
                    for x in (b_pk_t if isinstance(b_pk_t, list) else [b_pk_t])
                ],
                float,
            )
        )
        ha = np.atleast_1d(
            np.asarray(
                [_num(x, "h_am") for x in (h_am if isinstance(h_am, list) else [h_am])],
                float,
            )
        )
        if np.any(fa <= 0) or np.any(ba <= 0):
            raise RunnerError("f_hz and b_pk_t must all be > 0")
        if fa.size != ba.size or (ha.size != 1 and ha.size != ba.size):
            raise RunnerError("f_hz/b_pk_t must match; h_am must be scalar or match")
        H = ha if ha.size == ba.size else np.full_like(ba, ha[0])
        df = pd.DataFrame(rows)
        if biases_am is not None:
            if not biases_am:
                raise RunnerError("biases_am must be a non-empty list")
            biases = []
            for x in biases_am:
                b = _num(x, "biases_am")
                if b < 0:
                    raise RunnerError("biases_am must be >= 0")
                biases.append(b)
            if any(biases[i] >= biases[i + 1] for i in range(len(biases) - 1)):
                raise RunnerError(
                    "biases_am must be strictly ascending (power-electronics-mcp searchsorted)"
                )
        else:
            biases = (0, 15, 30, 45)
        M = MagnetModel(
            df, kind, _num(t_c, "t_c"), f0, f_band=f_band, biases=tuple(biases)
        )
        if len(M.levels) == 0:
            raise RunnerError(
                "no bias levels with >= 12 rows in the dataset - check rows/kind/T/f0"
            )
        pv = np.asarray(M.pv(fa, ba, H), float)
        if not np.all(np.isfinite(pv)):
            raise RunnerError("fit produced non-finite P_v at the query points")
        _k, a, b = M.local(float(fa[0]), np.asarray([float(ba[0])], float))
        cov = M.coverage(ba, H)
        return {
            "ok": True,
            "pv_w_per_m3": [float(x) for x in pv],
            "local_alpha": float(a[0]),
            "local_beta": float(b[0]),
            "bias_levels_am": [float(x) for x in M.levels],
            "coverage": {
                "b_below": [bool(x) for x in cov["B_below"]],
                "b_above": [bool(x) for x in cov["B_above"]],
                "h_above": [bool(x) for x in cov["H_above"]],
            },
        }

    @_logged
    def litz_winding_loss(
        self,
        n_strands: int,
        d_strand_um: float,
        d_bundle_mm: float,
        length_m: float,
        f_hz: float,
        h2_int: float | None = None,
        lam: float = 0.8,
    ):
        """Strand-level litz AC resistance: per-metre skin, whole-winding proximity (needs the field integral h2_int)."""
        from power_electronics_mcp.engine.magnetics.backends.litz import Litz, delta

        if not (0.0 <= lam <= 1.0):
            raise RunnerError("lam (skin interpolation factor) must be in [0, 1]")
        if n_strands < 1 or d_strand_um <= 0.0 or d_bundle_mm <= 0.0:
            raise RunnerError(
                "n_strands >= 1, d_strand_um > 0, d_bundle_mm > 0 required"
            )
        if length_m <= 0.0:
            raise RunnerError("length_m must be > 0")
        if f_hz <= 0.0:
            raise RunnerError("f_hz must be > 0")
        if h2_int is not None and h2_int < 0.0:
            raise RunnerError(
                "h2_int (field integral over the winding volume) must be >= 0"
            )
        d_s = d_strand_um * 1e-6
        if d_bundle_mm * 1e-3 < d_s:
            raise RunnerError("bundle diameter must be >= strand diameter")
        lz = Litz(n_strands, d_s, d_bundle_mm * 1e-3)
        r_dc = float(lz.r_dc_per_m())
        r_skin = float(lz.r_skin_real_per_m(f_hz, lam))
        r_prox = None if h2_int is None else float(lz.r_prox(f_hz, h2_int))
        r_ac = r_skin * length_m + (r_prox if r_prox is not None else 0.0)
        return {
            "R_dc_per_m": r_dc,
            "R_skin_per_m": r_skin,
            "R_prox_ohm": r_prox,
            "R_ac_ohm": r_ac,
            "R_ac_over_R_dc": r_ac / (r_dc * length_m),
            "d_s_over_delta": float(d_s / delta(f_hz)),
        }

    @_logged
    def magnetics_foil_loss(
        self,
        layers: list[dict],
        i_p_a: float,
        f_hz: float,
        l_m: float,
        b_m: float,
        rho: float,
        n_turns_p: int = 1,
        n_s: int = 6,
        mode: str = "free",
    ):
        """Foil/parallel-layer AC resistance via power_electronics_mcp.modules.magnetics.parallel_layers .

        layers: [{winding ('P'/'S'), z (m, layer position), t (m, copper thickness)}] top-to-bottom;
        i_p_a: primary current (A, peak); f_hz; l_m/b_m: foil length/width (m); rho: resistivity
        (Ohm m). mode 'free': secondary layers share one group (sum current), else each layer its
        own. Returns per-layer currents (A) and losses (W, peak-phasor: P = 0.5*R*|I|^2), the P/S
        loss split and the short-circuit inductance L (H). At low f the per-layer loss approaches
        the DC value 0.5*rho*l/(b*t)*I^2."""
        from power_electronics_mcp.modules.magnetics.parallel_layers import solve

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not layers:
            raise RunnerError("layers must be a non-empty list")
        if mode not in ("free", "imposed"):
            raise RunnerError("mode must be 'free' or 'imposed'")
        lp = []
        for i, x in enumerate(layers):
            w = str(x.get("winding", ""))
            if w not in ("P", "S"):
                raise RunnerError(f"layer {i}: winding must be 'P' or 'S', got {w!r}")
            t = _num(x.get("t"), f"layer {i} t")
            z = _num(x.get("z"), f"layer {i} z")
            if t <= 0:
                raise RunnerError(f"layer {i}: t must be > 0")
            lp.append((w, z, t))
        if not any(w == "P" for w, _, _ in lp) or not any(w == "S" for w, _, _ in lp):
            raise RunnerError("layers must contain at least one 'P' and one 'S' foil")
        Ip = _num(i_p_a, "i_p_a")
        f = _num(f_hz, "f_hz")
        lm = _num(l_m, "l_m")
        bm = _num(b_m, "b_m")
        rh = _num(rho, "rho")
        if Ip <= 0:
            raise RunnerError("i_p_a must be > 0")
        if f <= 0 or lm <= 0 or bm <= 0 or rh <= 0:
            raise RunnerError("f_hz, l_m, b_m, rho must all be > 0")
        if n_turns_p < 1 or n_s < 1:
            raise RunnerError("n_turns_p and n_s must be >= 1")
        res = solve(
            lp, Ip, f, lm, bm, rh, mode=mode, ns=int(n_s), n_turns_p=int(n_turns_p)
        )
        return {
            "ok": True,
            "I_layer_a": [complex(x) for x in res["I_layer"]],
            "P_layer_w": [float(x) for x in res["P_layer"]],
            "P_pri": float(res["P_pri"]),
            "P_sec": float(res["P_sec"]),
            "L_H": float(res["L"]),
        }

    @_logged
    def magnetics_partial_l(
        self,
        kind: str,
        bar: dict | None = None,
        bar_a: dict | None = None,
        bar_b: dict | None = None,
        l_m: float | None = None,
        d_m: float | None = None,
        w_m: float | None = None,
        t_m: float | None = None,
        gap_m: float | None = None,
        stacked: bool = True,
    ):
        """Exact partial inductances of rectangular bars via power_electronics_mcp.modules.layout.partial (Hoer & Love 1965).

        Bars are axis-aligned with current along +z: {x, y, z} = minimum corner, {wx, wy} cross-
        section, l length (m). kind: 'self' (bar -> L_self), 'mutual' (bar_a, bar_b -> L_mutual),
        'filament' (l_m, d_m - coaxial filaments, Grover/Ruehli), 'grover' (l_m, w_m, t_m - long
        straight bar, valid l >> w + t), 'loop' (l_m, w_m, t_m, gap_m, stacked - go/return pair,
        L_loop = 2(L_p - M)). All values in H (SI); the Hoer-Love sum is evaluated in mpmath (40
        digits) because the 64-term cancellation is catastrophic in float64."""
        from power_electronics_mcp.engine.layout.backends.hoer_love import (
            Bar,
            filament_mutual,
            grover_self,
            loop_pair,
            mutual,
            self_l,
        )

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

        def _bar(d, what):
            if d is None:
                raise RunnerError(f"{what} is required for kind {kind!r}")
            if not isinstance(d, dict):
                raise RunnerError(f"{what} must be a dict")
            for q in ("x", "y", "z", "wx", "wy", "l"):
                if q not in d:
                    raise RunnerError(f"{what}: missing key {q!r}")
            vals = {
                q: _num(d[q], f"{what}.{q}") for q in ("x", "y", "z", "wx", "wy", "l")
            }
            if vals["wx"] <= 0 or vals["wy"] <= 0 or vals["l"] <= 0:
                raise RunnerError(f"{what}: wx/wy/l must be > 0")
            return Bar(
                vals["x"], vals["y"], vals["z"], vals["wx"], vals["wy"], vals["l"]
            )

        if kind == "self":
            b = _bar(bar, "bar")
            return {"ok": True, "L_h": float(self_l(b))}
        if kind == "mutual":
            b1, b2 = _bar(bar_a, "bar_a"), _bar(bar_b, "bar_b")
            return {"ok": True, "L_h": float(mutual(b1, b2))}
        if kind == "filament":
            l, d = _num(l_m, "l_m"), _num(d_m, "d_m")
            if l <= 0 or d <= 0:
                raise RunnerError("l_m and d_m must be > 0")
            return {"ok": True, "L_h": float(filament_mutual(l, d))}
        if kind == "grover":
            l, w, t = _num(l_m, "l_m"), _num(w_m, "w_m"), _num(t_m, "t_m")
            if l <= 0 or w <= 0 or t <= 0:
                raise RunnerError("l_m, w_m, t_m must be > 0")
            return {"ok": True, "L_h": float(grover_self(l, w, t))}
        if kind == "loop":
            l, w, t, g = (
                _num(l_m, "l_m"),
                _num(w_m, "w_m"),
                _num(t_m, "t_m"),
                _num(gap_m, "gap_m"),
            )
            if l <= 0 or w <= 0 or t <= 0 or g <= 0:
                raise RunnerError("l_m, w_m, t_m, gap_m must be > 0")
            return {
                "ok": True,
                "L_h": float(loop_pair(l, w, t, g, stacked=bool(stacked))),
            }
        raise RunnerError(
            f"kind must be one of self/mutual/filament/grover/loop, got {kind!r}"
        )

    @_logged
    def rac_ladder(
        self,
        f_hz: list[float],
        r_ohm: list[float],
        l_target_h: float,
        n_sec: int = 20,
    ):
        """Fit a passive Foster RL ladder to R_ac(f) (power_electronics_mcp.modules.magnetics.rac_ladder, NNLS)."""
        from power_electronics_mcp.engine.magnetics.backends.rac_ladder import (
            fit_ladder,
        )

        f = np.asarray(f_hz, float)
        r = np.asarray(r_ohm, float)
        if len(f) != len(r) or len(f) < 2:
            raise RunnerError(
                "f_hz and r_ohm must be equal-length lists with >= 2 points"
            )
        if l_target_h <= 0.0:
            raise RunnerError("l_target_h must be > 0")
        if n_sec < 1:
            raise RunnerError("n_sec must be >= 1")
        if np.any(f <= 0.0) or np.any(r <= 0.0):
            raise RunnerError("f_hz and r_ohm must all be positive")
        if not np.all(np.diff(f) > 0):
            raise RunnerError("f_hz must be strictly increasing")
        r0 = float(r[0])
        lad = fit_ladder(f, r, r0, l_target_h, n_sec=n_sec, f_lo=1e3, f_hi=200e6)
        if lad.L_main < 0.0:
            raise RunnerError(
                f"fitted ladder low-frequency inductance exceeds L_target ({l_target_h} H) - increase L_target or reduce n_sec"
            )
        err = float(np.max(np.abs(lad.R(f) / r - 1)))
        return {
            "R0_ohm": lad.R0,
            "Rk_ohm": [float(x) for x in lad.Rk],
            "tau_s": [float(x) for x in lad.tau],
            "L_main_h": float(lad.L_main),
            "fit_max_rel_err": err,
        }

    @_logged
    def magnetics_planar(self, row: dict):
        """Planar transformer geometry from a sweep row via power_electronics_mcp.modules.magnetics.planar .

        row: {Lp (layer pairs), G (interleaving: 1 = separate, 2 = S-P-S, 2*Lp-1 = fully
        interleaved), Np (primary turns), tcu (copper thickness m), d_ins (insulation m, optional),
        weff (window copper width m), c, dd (core centre-leg width/depth m), N (total turns)}.
        Returns the layer sequence, per-layer stack (z positions), core Ae and the Trafo module
        bounding box - the geometry that feeds CAD/LE-Atlas."""
        from power_electronics_mcp.modules.magnetics.planar import from_row

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        for key in ("Lp", "G", "Np", "tcu", "weff", "c", "dd", "N"):
            if key not in row:
                raise RunnerError(f"row missing required key {key!r}")
        for key in ("Lp", "G", "Np", "N"):
            if int(_num(row[key], key)) < 1:
                raise RunnerError(f"row {key} must be >= 1")
        for key in ("tcu", "weff", "c", "dd"):
            if _num(row[key], key) <= 0:
                raise RunnerError(f"row {key} must be > 0")
        r = dict(row)
        r.setdefault("d_ins", 0.3e-3)
        tr = from_row(r)
        return {
            "ok": True,
            "n_layers": len(tr.stack.layers),
            "seq": [l.winding for l in tr.stack.layers],
            "layers": [
                {
                    "winding": l.winding,
                    "t_cu": float(l.t_cu),
                    "turns": int(l.turns),
                    "z0": float(l.z0),
                }
                for l in tr.stack.layers
            ],
            "core": {
                "Ae": float(tr.core.Ae),
                "c": float(tr.core.c),
                "dd": float(tr.core.dd),
                "w": float(tr.core.w),
                "h": float(tr.core.h),
            },
            "stack": {"height": float(tr.stack.height), "w_eff": float(tr.stack.w_eff)},
            "module_bbox": [float(x) for x in tr.module_bbox()],
        }

    def _core_loss_out(self, material, pv, f_hz, b_pk_t, t_c, waveform, fit):
        return {
            "material": material,
            "P_v": pv,
            "f_hz": f_hz,
            "B_pk_T": b_pk_t,
            "T_C": t_c,
            "fit": fit,
        }


def material_lookup(t, material: str) -> dict[str, Any]:
    """Bundled ferrite material metadata (manufacturer, composition, source). Use to confirm a material name
    exists and which manufacturer/datasheet it comes from before running core_loss."""
    try:
        return t.material_lookup(material)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def magnetics_cores(
    t,
    core: str,
    f_hz: float | None = None,
    b_pk_t: float | None = None,
    material: str = "n97",
    t_c: float = 100.0,
) -> dict[str, Any]:
    """Core geometry (PQ) from the bundled data (power_electronics_mcp.modules.magnetics.cores.PQCore.from_yaml).

    Returns the effective parameters (A_e, l_e, V_e, A_min, mass) straight from the KB YAMLs
    (pq40_40_tdk, pq50_50_tdk). When f_hz and b_pk_t are given, also returns core_loss_W =
    P_v(material, f, B, T) * V_e - the lumped estimate: card  warns the
    lumped 'B in the centre leg x V_e' overestimates up to x2.7 vs element-wise FEM for linear
    cores (use that when winding/leakage flux matters). No DC bias. Unknown core names raise."""
    try:
        return t.magnetics_cores(core, f_hz, b_pk_t, material, t_c)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def transformer_design(
    t,
    core: str,
    v1_v: float,
    f_hz: float,
    b_pk_target_t: float,
    n_ratio: float = 1.0,
    l_sigma_uh: float | None = None,
    material: str = "n97",
    build_m: float = 1e-3,
) -> dict[str, Any]:
    """Transformer turns, flux and magnetising inductance for a full-bridge winding on a bundled PQ core.

    N_pri = V1 / (4 * B_pk * A_e * f) for the symmetric +-V1 square wave (B swings -B_pk..+B_pk per half
    period); B_pk reported for the rounded turn count. L_m = N^2 * A_L (ungapped A_L from the core YAML,
    e.g. N97 4500 nH). Mean turn length MLT = pi * (post diameter + build); winding length = N * MLT.
    l_sigma_uh (e.g. the DAB series inductance) -> L_m/L_sigma and whether L_m >> L_sigma (>= 5x). Raises
    when the core/material is unknown or B_pk is unreachable on the core."""
    try:
        return t.transformer_design(
            core, v1_v, f_hz, b_pk_target_t, n_ratio, l_sigma_uh, material, build_m
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def core_loss(
    t,
    material: str,
    f_hz: float,
    b_pk_t: float,
    t_c: float = 100.0,
    waveform: str = "sin",
    d0: float | None = None,
) -> dict[str, Any]:
    """Ferrite core specific loss P_v [W/m3] at f, B_peak, T.

    waveform 'sin' uses the datasheet P_V(f) curves (CurveModel) when available, else the band Steinmetz fit;
    waveform 'trapezoid' is for DAB-style three-level flux and needs d0 (zero-volt fraction of the period).
    Model choice is decided inside the tool and reported in 'fit' ('curve' | 'band' | 'local-steinmetz').

    Verified at 100 kHz / 0.1 T / 100 C (2026-12 pilot): N97 sin 42.3 kW/m3, N97 trap(D0=0.5) 58.2, 3C97 sin 54.7.
    N97 beats 3C97 on both waveforms (-23 % sin, -17 % trap); the trapezoid penalises both (trap/sin ~1.38 N97).

    Known limits :
    - Band/curve fits carry a ~20 % interpolation reserve between datasheet frequencies; above the highest
      datasheet frequency it is extrapolation (risk). Valid f/B ranges differ per material.
    - The trapezoid branch evaluates local alpha at f_eq = f/(1-d0) - this is required; evaluating at the data
      boundary underestimates alpha ~2x and can flip material rankings.
    - No DC bias, no saturation: loss density only."""
    try:
        return t.core_loss(material, f_hz, b_pk_t, t_c, waveform, d0)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def core_loss_pwl(
    t,
    material: str,
    t_s: list,
    b_s: list,
    t_c: float,
    f_hz: float | None = None,
) -> dict[str, Any]:
    """iGSE core loss from an arbitrary piecewise-linear flux waveform via power_electronics_mcp.modules.magnetics.coreloss .

    material: KB material fitted to a Steinmetz model; t_s/b_s: one period of the flux
    waveform (s / T, strictly increasing t, signed B - peak is max|B|); f_hz optional
    (default from the period). Returns P_v (W/m3) and the fitted model parameters (k, alpha,
    beta, ct, ki) plus the valid f/B/T ranges - queries outside them raise (never silent
    extrapolation). The iGSE reduces to the Steinmetz value on a sine and to the closed-form
    3-level value on a trapezoid flux (standard identities, verified in tests)."""
    try:
        return t.core_loss_pwl(material, t_s, b_s, t_c, f_hz)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def magnetics_bias_loss(
    t,
    rows: list[dict],
    kind: str,
    t_c: float,
    f0_hz: float,
    f_hz: float | list,
    b_pk_t: float | list,
    h_am: float | list = 0.0,
    f_band: float = 1.45,
    biases_am: list | None = None,
) -> dict[str, Any]:
    """Bias-aware ferrite core loss via power_electronics_mcp.modules.magnetics.magnet_model .

    rows: one dict per measured point - columns Frequency [Hz], Flux_Density [T] (AC peak),
    DC_Bias [A/m], Duty_P/Duty_N, Temperature [degC], Power_Loss [W/m3]. kind: 'sine' selects
    rows with Duty_P == -1; 'tri<D>' selects the duty pair Duty_P = D, Duty_N = 1-D. f0_hz the
    reference frequency band centre. Queries at f_hz / b_pk_t / h_am return P_v interpolated
    log-linearly in DC bias H (beyond the last level: linear extrapolation of ln P). Returns
    P_v per query point, the local Steinmetz exponents at the LOWEST bias level, and a
    coverage report (points outside the measured B range / above the highest bias level -
    extrapolated). f/B/P must be > 0; biases_am strictly ascending when given; a dataset with
    <12 rows per bias level raises."""
    try:
        return t.magnetics_bias_loss(
            rows, kind, t_c, f0_hz, f_hz, b_pk_t, h_am, f_band, biases_am
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def litz_winding_loss(
    t,
    n_strands: int,
    d_strand_um: float,
    d_bundle_mm: float,
    length_m: float,
    f_hz: float,
    h2_int: float | None = None,
    lam: float = 0.8,
) -> dict[str, Any]:
    """Strand-level litz AC resistance .

    R_ac = R_skin_per_m * length_m + R_prox_ohm. Skin is per metre (Albach: lam * ideal + (1-lam) *
    solid-equivalent); proximity is whole-winding and needs h2_int = integral of |H_hat/I_hat|^2 over the
    WINDING VOLUME from a 1 A magnetostatic FEM with homogenised winding current - pass it to include
    proximity (R_prox_ohm, not per metre); without it R_prox_ohm is None (honest absence). Proximity
    dominates at switching frequencies (card: ~98 % of R_ac - R_dc at 150 kHz for 0.1 mm strands).
    Valid while strand diameter d_s <= ~2 skin depths (delta); d_s_over_delta is returned so you can check.
    lam = Albach skin interpolation factor, typical 0.7-0.9 for real litz (measurable), must be in [0,1].
    DC resistance is exact (sigma at 100 C)."""
    try:
        return t.litz_winding_loss(
            n_strands, d_strand_um, d_bundle_mm, length_m, f_hz, h2_int, lam
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def magnetics_foil_loss(
    t,
    layers: list[dict],
    i_p_a: float,
    f_hz: float,
    l_m: float,
    b_m: float,
    rho: float,
    n_turns_p: int = 1,
    n_s: int = 6,
    mode: str = "free",
) -> dict[str, Any]:
    """Foil/parallel-layer AC resistance via power_electronics_mcp.modules.magnetics.parallel_layers .

    layers: [{winding ('P'/'S'), z (m), t (m copper thickness)}]; i_p_a primary current (A peak),
    f_hz, l_m/b_m foil length/width (m), rho (Ohm m). mode 'free': secondary layers share one
    current group, else each its own. Returns per-layer currents (A) and losses (W, peak-phasor
    P = 0.5*R*|I|^2), the P/S split and the short-circuit L (H); at low f losses approach the
    DC value 0.5*rho*l/(b*t)*I^2."""
    try:
        return t.magnetics_foil_loss(
            layers, i_p_a, f_hz, l_m, b_m, rho, n_turns_p, n_s, mode
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def magnetics_partial_l(
    t,
    kind: str,
    bar: dict | None = None,
    bar_a: dict | None = None,
    bar_b: dict | None = None,
    l_m: float | None = None,
    d_m: float | None = None,
    w_m: float | None = None,
    t_m: float | None = None,
    gap_m: float | None = None,
    stacked: bool = True,
) -> dict[str, Any]:
    """Exact partial inductances of rectangular bars via power_electronics_mcp.modules.layout.partial (Hoer & Love 1965).

    Axis-aligned bars with current along +z: {x, y, z} minimum corner, {wx, wy} cross-section,
    l length (m). kind 'self' (bar), 'mutual' (bar_a, bar_b), 'filament' (l_m, d_m), 'grover'
    (l_m, w_m, t_m - long bar, l >> w + t), 'loop' (l_m, w_m, t_m, gap_m, stacked). All values
    in H (SI); the Hoer-Love 64-term sum runs in mpmath (40 digits) against float64
    cancellation. Complements fasthenry/peec with an instant analytic path."""
    try:
        return t.magnetics_partial_l(
            kind, bar, bar_a, bar_b, l_m, d_m, w_m, t_m, gap_m, stacked
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def rac_ladder(
    t,
    f_hz: list[float],
    r_ohm: list[float],
    l_target_h: float,
    n_sec: int = 20,
) -> dict[str, Any]:
    """Fit R_ac(f) to a passive Foster RL ladder .

    Uses power_electronics_mcp.modules.magnetics.rac_ladder.fit_ladder (NNLS, R_k >= 0, tau log-spaced 1 kHz-200 MHz, 20 sections
    default - the card's verified recipe). Give R_ac(f) points (R0 = DC resistance = first point), a target
    low-frequency inductance L_target, and the number of ladder sections. The ladder reproduces the winding
    AC resistance in the time domain (loss = sum v_R^2/R); winding loss from the ladder vs harmonic sum
    agrees to <= 0.3 %. Feed the result into ngspice_dab_sps via rac_f_hz/rac_r_ohm to include winding loss
    in the DAB sim. Raises if L_target is too small for the fitted low-frequency inductance (increase it or
    reduce n_sec)."""
    try:
        return t.rac_ladder(list(f_hz), list(r_ohm), l_target_h, n_sec)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def magnetics_planar(t, row: dict) -> dict[str, Any]:
    """Planar transformer geometry from a sweep row via power_electronics_mcp.modules.magnetics.planar .

    row: {Lp (layer pairs), G (interleaving 1/2/2*Lp-1), Np (primary turns), tcu (m),
    d_ins (m, optional), weff, c, dd (m), N (total turns)}. Returns the layer sequence,
    per-layer stack, core Ae and the module bounding box - the geometry for CAD/LE-Atlas."""
    try:
        return t.magnetics_planar(row)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def elmer_magnetics(
    t,
    core: str,
    mu_r: float,
    conductors: list[dict],
    cases: dict,
    axisym: bool = False,
    ranks: int = 1,
    timeout_s: int = 3600,
    out_dir: str | None = None,
) -> dict[str, Any]:
    """FEM magnetostatics of a bundled PQ core via power_electronics_mcp.modules.solvers.elmer .

    core: bundled PQ core name (pq40_40_tdk, pq50_50_tdk); mu_r: relative permeability of the
    core (> 1). conductors: winding regions in the r-z meridian in METRES - each
    {winding, shape: 'rect'|'disk', ...} with rect (r0, r1, z0, z1) or disk (r, z, radius) fields
    (windings are homogeneous/litz regions, magnetoquasistatic, no eddy currents). cases:
    {case_name: {winding: amp_turns}} - one mesh with superposable per-winding fields. axisym=True
    runs the verified 2D axisymmetric surrogate (AxiModel), False the 3D revolve (for_core) which
    additionally auto-runs the power-electronics-mcp magcheck physics gates (energy, core coherence, J-fix leakage)
    and fails loudly if a gate is violated. Returns per-case stored energy W and, for single-winding
    cases, L = 2W/I^2. out_dir (optional): a write-gated directory OUTSIDE the KB to persist the
    run (mesh m/, summaries, VTU) - the input for viz_publish kind 'rev3d'. Requires ElmerSolver
    (PEM_ELMER_PREFIX or PATH), the gmsh python module and meshio - otherwise a clear error,
    never a fake L."""
    try:
        return t.elmer_magnetics(
            core, mu_r, conductors, cases, axisym, ranks, timeout_s, out_dir
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


TOOLS = [
    material_lookup,
    magnetics_cores,
    transformer_design,
    core_loss,
    core_loss_pwl,
    magnetics_bias_loss,
    litz_winding_loss,
    magnetics_foil_loss,
    magnetics_partial_l,
    rac_ladder,
    magnetics_planar,
    elmer_magnetics,
]
