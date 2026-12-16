"""MCP server exposing verified lepy power-electronics tools.

Every tool is a fixed lepy entry point with validated data parameters only: no
script path, no shell string, no freeform code. The server resolves the KB via
LEPY_KB (or the lepy checkout default) and returns structured results inline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from power_electronics_mcp.audit import AuditLog
from power_electronics_mcp.hardening import install_ngspice_sandbox
from power_electronics_mcp.runner import RunnerError


def _require_out_dir(out_dir: str, kb: Path) -> Path:
    """Validate a caller-supplied output dir: absolute, outside the knowledge base. The KB must
    stay clean (check_kb); this is the only sanctioned file-write vector in the server."""
    p = Path(out_dir).expanduser()
    if not p.is_absolute():
        raise RunnerError(f"out_dir must be an absolute path, got {out_dir!r}")
    if p.resolve().is_relative_to(kb.resolve()):
        raise RunnerError(f"out_dir must be outside the knowledge base ({kb})")
    return p


def _safe_dest(out_dir: Path, name: str) -> Path:
    """Resolve a final artifact path inside out_dir and refuse any escape: name must be a single
    path component, and neither the destination nor any ancestor may be a symlink (a symlinked
    artifact would follow the link and write outside out_dir)."""
    n = Path(name)
    if n.is_absolute() or len(n.parts) != 1 or n.name in ("", ".", ".."):
        raise RunnerError(
            f"artifact name must be a single file component, got {name!r}"
        )
    dest = (out_dir.resolve() / n.name).resolve()
    if not dest.is_relative_to(out_dir.resolve()):
        raise RunnerError(f"artifact {name!r} escapes out_dir")
    probe = dest
    while probe != out_dir.resolve().parent:
        if probe.is_symlink():
            raise RunnerError(
                f"artifact {name!r} is a symlink - refusing to write through it"
            )
        probe = probe.parent
    return dest


def _np(v):
    return None if v is None else float(np.ravel(v)[0])


def _resolve_bin(name: str, prefix_env: str | None) -> str | None:
    """Locate an external solver binary: $<prefix_env>/bin/<name> then $<prefix_env>/<name>
    when the env var is set, otherwise search PATH. Returns the path or None."""
    import shutil as _shutil

    base = os.environ.get(prefix_env) if prefix_env else None
    if base:
        base_p = Path(base)
        for cand in (base_p / "bin" / name, base_p / name):
            if cand.is_file():
                return str(cand)
    return _shutil.which(name)


_EXTRA_FOR_MODULE = {
    "gmsh": "field",
    "meshio": "field",
    "kiutils": "kicad",
    "pyvista": "render",
    "pdfplumber": "datasheet",
    "tables": "datasheet",
}


def _missing_extra_message(fn_name: str, err: ImportError) -> str:
    extra = _EXTRA_FOR_MODULE.get(getattr(err, "name", "") or "")
    hint = f" (pip install power-electronics-mcp[{extra}])" if extra else ""
    return f"{fn_name} needs a missing dependency: {err}{hint}"


def _logged(fn):
    """Record every tool call (name, bound args, result/error) to Tools.audit."""
    import functools
    import inspect

    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call_args = dict(bound.arguments)
        call_args.pop("self", None)
        try:
            result = fn(self, *args, **kwargs)
        except RunnerError as e:
            result = {"ok": False, "error": str(e)}
            self.audit.record(fn.__name__, call_args, result)
            raise
        except ImportError as e:
            raise RunnerError(_missing_extra_message(fn.__name__, e)) from e
        except Exception as e:
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            self.audit.record(fn.__name__, call_args, result)
            raise
        self.audit.record(fn.__name__, call_args, result)
        return result

    return wrapper


def _arr(x):
    return None if x is None else np.asarray(x, float)


def _patch_signal_for_worker_threads():
    """gmsh.initialize() calls signal.signal(), which raises outside the main thread; the MCP SDK
    runs tool calls in worker threads (anyio.to_thread), so signal.signal must be a no-op there
    (signals only ever arrive on the main thread anyway). Idempotent, one patch per process."""
    import signal as _signal
    import threading as _threading

    if getattr(_patch_signal_for_worker_threads, "_done", False):
        return
    main = _threading.main_thread()
    real_signal = _signal.signal

    def _safe_signal(signum, handler):
        if _threading.current_thread() is main:
            return real_signal(signum, handler)
        return None

    _signal.signal = _safe_signal
    _patch_signal_for_worker_threads._done = True


@dataclass
class Tools:
    kb: Path
    audit: AuditLog | None = None

    def __post_init__(self):
        self.kb = Path(self.kb)
        os.environ["LEPY_KB"] = str(self.kb)
        if self.audit is None:
            self.audit = AuditLog(None)
        install_ngspice_sandbox(Path(__file__).resolve().parent / "sandbox")
        _patch_signal_for_worker_threads()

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

        from lepy.magnetics import coreloss as cl
        from lepy.magnetics.coreloss_map import CurveModel
        from lepy.paths import material as material_path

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

    def _core_loss_out(self, material, pv, f_hz, b_pk_t, t_c, waveform, fit):
        return {
            "material": material,
            "P_v": pv,
            "f_hz": f_hz,
            "B_pk_T": b_pk_t,
            "T_C": t_c,
            "fit": fit,
        }

    @_logged
    def material_lookup(self, material: str):
        """Return the bundled data of a ferrite material (manufacturer, composition, source)."""
        from lepy.paths import material as material_path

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
    def vischeck(
        self,
        kind: str,
        target: str | None = None,
        boxes: dict | None = None,
        container: dict | list | None = None,
        tol: float | None = None,
        expect_cell_types: list[str] | None = None,
        expect_volume: float | dict | None = None,
        volume_rtol: float | None = None,
        expect_genus: int | dict | None = None,
        allow: list[str] | None = None,
    ):
        """Text checks of generated artifacts via lepy.vischeck - answer overlaps/cut-off/collisions as text.

        kind 'boxes': boxes {name: (x0,y0,z0,x1,y1,z1)} inside a container box (pure numpy).
        kind 'report': target = a markdown file path (placeholders, list formatting, raw math...).
        kind 'mesh': target = a mesh file (vtu/vtk/...), with expect_cell_types / expect_volume /
        volume_rtol / expect_genus (pyvista + meshio).
        kind 'atlas': target = a view directory (needs playwright, degrades when absent).
        Returns {ok, passed, result, findings: [{id, level, msg, where}], stats}; errors vs warnings
        follow vischeck's rule table (REP-*/GEOM-*/MESH-*/ATLAS-*). allow: rule ids to tolerate."""
        import importlib.util as _ilu

        if kind not in ("boxes", "report", "mesh", "atlas"):
            raise RunnerError(
                f"kind must be one of boxes/report/mesh/atlas, got {kind!r}"
            )
        allow_l = list(allow) if allow else []
        rep = None
        if kind == "boxes":
            from lepy.vischeck.geom import check_boxes

            if not boxes:
                raise RunnerError("kind 'boxes' needs a non-empty 'boxes' dict")
            if container is None:
                raise RunnerError(
                    "kind 'boxes' needs 'container' (one box or {name: box})"
                )
            rep = check_boxes(boxes, container, tol)
        elif kind == "report":
            from lepy.vischeck.core import Report as _R
            from lepy.vischeck.report import check_markdown

            if not target:
                raise RunnerError("kind 'report' needs 'target' (a markdown file path)")
            md = Path(target)
            if not md.is_file():
                raise RunnerError(f"report target not found: {target}")
            rep = _R("report", str(md))
            check_markdown(md, rep)
        elif kind == "mesh":
            from lepy.vischeck.geom import check_mesh

            if not target:
                raise RunnerError("kind 'mesh' needs 'target' (a mesh file path)")
            if _ilu.find_spec("pyvista") is None:
                return {
                    "ok": False,
                    "error": "pyvista not installed - the mesh kind needs it (pip install pyvista)",
                }
            rep = check_mesh(
                Path(target),
                expect_cell_types=list(expect_cell_types)
                if expect_cell_types
                else None,
                expect_volume=expect_volume,
                volume_rtol=volume_rtol,
                expect_genus=expect_genus,
            )
        else:  # atlas
            if _ilu.find_spec("playwright") is None:
                return {
                    "ok": False,
                    "error": "playwright not installed - the atlas kind needs a browser check (pip install playwright)",
                }
            from lepy.vischeck.atlas import check_publish

            if not target:
                raise RunnerError("kind 'atlas' needs 'target' (a view directory)")
            rep = check_publish(Path(target), allow=tuple(allow_l))
        rep.apply_allow(allow_l)
        findings = [
            {
                "rule_id": f.id,
                "level": f.level,
                "msg": f.msg,
                "where": f.where,
            }
            for f in rep.findings
        ]
        return {
            "ok": True,
            "passed": rep.result == "pass",
            "result": rep.result,
            "findings": findings,
            "stats": rep.stats,
        }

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

    @_logged
    def thermal_electrothermal(
        self,
        r_th_kw: dict,
        p_fixed_w: dict,
        k_per_k: dict,
        t_ref_c: dict,
        t_amb_c: float,
        t0_c: dict,
        tol: float = 0.2,
        max_pass: int = 20,
        relax: float = 1.0,
        t_abort_c: float = 400.0,
    ):
        """Electro-thermal fixed point via lepy.thermal.electrothermal.loop (cell-thermal stage 5).

        Node model: T = t_amb_c + r_th_kw*P and P = p_fixed_w + k_per_k*(T - t_ref_c) per node
        (the linear T-dependent loss is how SiC R_DS(on) rising with temperature is captured).
        t0_c: starting temperatures. The fixed point is solved by successive substitution with
        under-relaxation (relax); thermal RUN-AWAY is a RESULT (converged False with a reason),
        never an error - a node exceeding t_abort_c or non-shrinking increments reports runaway."""
        from lepy.thermal.electrothermal import loop

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        keys = sorted(
            set(r_th_kw) | set(p_fixed_w) | set(k_per_k) | set(t_ref_c) | set(t0_c)
        )
        if not keys:
            raise RunnerError("at least one node is required")
        for name, d in (
            ("r_th_kw", r_th_kw),
            ("p_fixed_w", p_fixed_w),
            ("k_per_k", k_per_k),
            ("t_ref_c", t_ref_c),
            ("t0_c", t0_c),
        ):
            for k, v in d.items():
                if not isinstance(k, str) or not k:
                    raise RunnerError(f"{name} keys must be non-empty strings")
                _num(v, f"{name}[{k}]")
        for k in keys:
            if (
                k not in r_th_kw
                or k not in p_fixed_w
                or k not in k_per_k
                or k not in t_ref_c
                or k not in t0_c
            ):
                raise RunnerError(
                    f"node {k!r} must appear in all of r_th_kw/p_fixed_w/k_per_k/t_ref_c/t0_c"
                )
            if _num(r_th_kw[k], f"r_th_kw[{k}]") <= 0:
                raise RunnerError(f"r_th_kw[{k}] must be > 0")
        ta = _num(t_amb_c, "t_amb_c")
        if _num(tol, "tol") <= 0:
            raise RunnerError("tol must be > 0")
        if _num(max_pass, "max_pass") < 1:
            raise RunnerError("max_pass must be >= 1")
        if _num(relax, "relax") <= 0 or _num(relax, "relax") > 1.0:
            raise RunnerError("relax must be in (0, 1]")
        if _num(t_abort_c, "t_abort_c") <= 0:
            raise RunnerError("t_abort_c must be > 0")

        rth = {k: float(r_th_kw[k]) for k in keys}
        pfix = {k: float(p_fixed_w[k]) for k in keys}
        kk = {k: float(k_per_k[k]) for k in keys}
        tref = {k: float(t_ref_c[k]) for k in keys}

        def thermal(P: dict) -> dict:
            return {k: ta + rth[k] * P.get(k, 0.0) for k in keys}

        def losses(T: dict) -> dict:
            return {k: pfix[k] + kk[k] * (T.get(k, tref[k]) - tref[k]) for k in keys}

        T0 = {k: float(t0_c[k]) for k in keys}
        res = loop(
            thermal,
            losses,
            T0,
            tol=tol,
            max_pass=max_pass,
            relax=relax,
            T_abort=t_abort_c,
        )
        return {
            "ok": True,
            "converged": bool(res["converged"]),
            "reason": res["reason"],
            "T": {k: float(v) for k, v in res["T"].items()},
            "P": {k: float(v) for k, v in res["P"].items()},
            "passes": int(res["passes"]),
        }

    @_logged
    def magnetics_planar(self, row: dict):
        """Planar transformer geometry from a sweep row via lepy.magnetics.planar .

        row: {Lp (layer pairs), G (interleaving: 1 = separate, 2 = S-P-S, 2*Lp-1 = fully
        interleaved), Np (primary turns), tcu (copper thickness m), d_ins (insulation m, optional),
        weff (window copper width m), c, dd (core centre-leg width/depth m), N (total turns)}.
        Returns the layer sequence, per-layer stack (z positions), core Ae and the Trafo module
        bounding box - the geometry that feeds CAD/LE-Atlas."""
        from lepy.magnetics.planar import from_row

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

    @_logged
    def datasheet_curves(self, svg_path: str):
        """Digitise curves from a datasheet SVG via lepy.datasheet.svgcurves .

        svg_path: the caller's SVG file (strokes with fill=none and a stroke-width are read).
        Returns the digitised strokes (points in page coords) plus stroke attributes, so you can
        map them to physical axes (log_axis on f, linear on B) and feed core_loss curve data."""
        from lepy.datasheet.svgcurves import strokes

        svg = Path(svg_path)
        if svg.suffix.lower() != ".svg" or not svg.is_file():
            raise RunnerError(
                f"svg_path must be an existing .svg file, got {svg_path!r}"
            )
        st = strokes(str(svg))
        return {
            "ok": True,
            "strokes": [
                {
                    "pts": [[float(x), float(y)] for x, y in s.pts],
                    "width": float(s.width),
                    "dashed": bool(s.dashed),
                }
                for s in st
            ],
        }

    @_logged
    def layout_drc(
        self,
        placed_parts: list[dict],
        board: list | tuple,
        clearance_mm: float = 0.05,
        edge_part_min_mm: float = 0.5,
    ):
        """Layout design-rule check via lepy.layout.drc .

        placed_parts: [{key/label, x0, y0, z0, x1, y1, z1}] in mm (3D axis-aligned boxes);
        board: (bx0, bx1, by0, by1) mm outline. Checks DRC-4:COLLISION (3D body overlaps beyond
        clearance_mm) and DRC-4:EDGE (parts within edge_part_min_mm of the board edge). Returns
        the violations with rule ids; a clean layout passes. Pure Python."""
        from lepy.layout.drc import check_board_margin, check_part_collisions

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not placed_parts:
            raise RunnerError("placed_parts must be a non-empty list")
        if len(board) != 4:
            raise RunnerError("board must be (bx0, bx1, by0, by1)")
        if _num(clearance_mm, "clearance_mm") < 0:
            raise RunnerError("clearance_mm must be >= 0")
        if _num(edge_part_min_mm, "edge_part_min_mm") < 0:
            raise RunnerError("edge_part_min_mm must be >= 0")
        parts = []
        for p in placed_parts:
            label = str(p.get("label", p.get("key", "?")))
            try:
                part = {
                    "x0": _num(p["x0"], "x0"),
                    "y0": _num(p["y0"], "y0"),
                    "z0": _num(p["z0"], "z0"),
                    "x1": _num(p["x1"], "x1"),
                    "y1": _num(p["y1"], "y1"),
                    "z1": _num(p["z1"], "z1"),
                }
            except KeyError as e:
                raise RunnerError(f"part {label!r}: missing {e}") from e
            if not (
                part["x1"] > part["x0"]
                and part["y1"] > part["y0"]
                and part["z1"] > part["z0"]
            ):
                raise RunnerError(f"part {label!r}: need x1>x0, y1>y0, z1>z0")
            part["label"] = label
            parts.append(part)
        board_f = [float(x) for x in board]
        viol = check_part_collisions(parts, clearance_mm) + check_board_margin(
            parts, board_f, edge_part_min_mm
        )
        return {
            "ok": True,
            "passed": len(viol) == 0,
            "violations": [{"rule": v.rule, "message": v.message} for v in viol],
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
        """Bias-aware ferrite core loss via lepy.magnetics.magnet_model .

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
        from lepy.magnetics.magnet_model import MagnetModel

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
                    "biases_am must be strictly ascending (lepy searchsorted)"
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
        """Foil/parallel-layer AC resistance via lepy.magnetics.parallel_layers .

        layers: [{winding ('P'/'S'), z (m, layer position), t (m, copper thickness)}] top-to-bottom;
        i_p_a: primary current (A, peak); f_hz; l_m/b_m: foil length/width (m); rho: resistivity
        (Ohm m). mode 'free': secondary layers share one group (sum current), else each layer its
        own. Returns per-layer currents (A) and losses (W, peak-phasor: P = 0.5*R*|I|^2), the P/S
        loss split and the short-circuit inductance L (H). At low f the per-layer loss approaches
        the DC value 0.5*rho*l/(b*t)*I^2."""
        from lepy.magnetics.parallel_layers import solve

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
    def thermal_spreading(
        self,
        a_m: float,
        b_m: float,
        h_bottom: float,
        stack: list[dict],
        sources: list[dict],
        targets: list[dict] | None = None,
        nterms: int = 200,
        converged: bool = True,
        rtol: float = 1e-3,
        via_k: dict | None = None,
    ):
        """Layered-plate spreading resistance via lepy.thermal.spreading .

        a_m/b_m: plate size (m); h_bottom: bottom film coefficient (W/(m2 K), > 0). stack: top ->
        bottom, each entry one of {kind: layer, t_m, k, k_xy?}, {kind: contact, r_m2k_w},
        {kind: solder, t_m?, void?}, {kind: tim, blt_m, k, r_contact_m2k_w?},
        {kind: pcb, t_m, cu_fraction?, via?{pitch, d_drill, t_plate}, k_board?, k_board_xy?}.
        sources/targets: [{xc, yc, c, d}] (m) uniform heat sources (rects must lie inside the
        plate), targets default = sources. Returns the R matrix (K/W, mean excess over target i
        per W over source j), the single-source spreading breakdown (R_1d, R_s - sums exactly to
        the self resistance), via_field_k (W/(m K)) on a via_k query, and the convergence status.
        converged: term-doubling until relative change < rtol; converged=False reports whether the
        rtol was met at the given nterms."""
        from lepy.thermal.layers import K, pcb_layer, solder, tim, via_field_k
        from lepy.thermal.spreading import (
            Contact,
            Layer,
            Rect,
            rmatrix,
            rmatrix_converged,
            stack_impedance,
        )

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        a, b = _num(a_m, "a_m"), _num(b_m, "b_m")
        h = _num(h_bottom, "h_bottom")
        if a <= 0 or b <= 0 or h <= 0:
            raise RunnerError("a_m, b_m, h_bottom must all be > 0")
        nt = int(_num(nterms, "nterms"))
        if nt < 1:
            raise RunnerError("nterms must be >= 1")
        if _num(rtol, "rtol") <= 0:
            raise RunnerError("rtol must be > 0")
        if not stack:
            raise RunnerError("stack must be a non-empty list")
        st = []
        for i, x in enumerate(stack):
            kind = str(x.get("kind", ""))
            name = str(x.get("name", ""))
            if kind == "layer":
                t = _num(x.get("t_m"), f"stack {i} t_m")
                k = _num(x.get("k"), f"stack {i} k")
                kxy = x.get("k_xy")
                if (
                    t <= 0
                    or k <= 0
                    or (kxy is not None and _num(kxy, f"stack {i} k_xy") <= 0)
                ):
                    raise RunnerError(f"stack {i}: t_m/k/k_xy must be > 0")
                st.append(Layer(t, k, None if kxy is None else float(kxy), name))
            elif kind == "contact":
                r = _num(x.get("r_m2k_w"), f"stack {i} r_m2k_w")
                if r <= 0:
                    raise RunnerError(f"stack {i}: r_m2k_w must be > 0")
                st.append(Contact(r, name))
            elif kind == "solder":
                t = _num(x.get("t_m", 100e-6), f"stack {i} t_m")
                void = _num(x.get("void", 0.0), f"stack {i} void")
                if t <= 0 or not (0.0 <= void < 1.0):
                    raise RunnerError(f"stack {i}: solder t_m > 0 and 0 <= void < 1")
                st.append(solder(t, void, name=name))
            elif kind == "tim":
                blt = _num(x.get("blt_m"), f"stack {i} blt_m")
                k = _num(x.get("k"), f"stack {i} k")
                rc = _num(x.get("r_contact_m2k_w", 0.0), f"stack {i} r_contact_m2k_w")
                if blt <= 0 or k <= 0 or rc < 0:
                    raise RunnerError(
                        f"stack {i}: tim blt_m/k > 0, r_contact_m2k_w >= 0"
                    )
                st.extend(tim(blt, k, rc, name=name))
            elif kind == "pcb":
                t = _num(x.get("t_m"), f"stack {i} t_m")
                cf = _num(x.get("cu_fraction", 0.0), f"stack {i} cu_fraction")
                k_board = x.get("k_board")
                k_board_xy = x.get("k_board_xy")
                via = x.get("via")
                if t <= 0 or not (0.0 <= cf <= 1.0):
                    raise RunnerError(
                        f"stack {i}: pcb t_m > 0 and 0 <= cu_fraction <= 1"
                    )
                if k_board is not None and _num(k_board, f"stack {i} k_board") <= 0:
                    raise RunnerError(f"stack {i}: k_board must be > 0")
                if (
                    k_board_xy is not None
                    and _num(k_board_xy, f"stack {i} k_board_xy") <= 0
                ):
                    raise RunnerError(f"stack {i}: k_board_xy must be > 0")
                if via is not None:
                    vp = _num(via.get("pitch"), f"stack {i} via.pitch")
                    vd = _num(via.get("d_drill"), f"stack {i} via.d_drill")
                    vt = _num(via.get("t_plate"), f"stack {i} via.t_plate")
                    if vp <= 0 or vd <= 0 or vt <= 0:
                        raise RunnerError(
                            f"stack {i}: via pitch/d_drill/t_plate must be > 0"
                        )
                    if vd / 2 + vt > vp / 2:
                        raise RunnerError(
                            f"stack {i}: via barrels overlap (d_drill/2 + t_plate > pitch/2)"
                        )
                    via = {"pitch": vp, "d_drill": vd, "t_plate": vt}
                st.append(
                    pcb_layer(
                        t,
                        cf,
                        via,
                        k_board=K["fr4"] if k_board is None else float(k_board),
                        k_board_xy=K["fr4_xy"]
                        if k_board_xy is None
                        else float(k_board_xy),
                        name=name,
                    )
                )
            else:
                raise RunnerError(f"stack {i}: unknown kind {kind!r}")

        def _rects(entries, what):
            if not entries:
                raise RunnerError(f"{what} must be a non-empty list")
            out = []
            for j, x in enumerate(entries):
                xc, yc, c, d = (
                    _num(x.get(q), f"{what} {j} {q}") for q in ("xc", "yc", "c", "d")
                )
                if c <= 0 or d <= 0:
                    raise RunnerError(f"{what} {j}: c/d must be > 0")
                if xc - c / 2 < 0 or xc + c / 2 > a or yc - d / 2 < 0 or yc + d / 2 > b:
                    raise RunnerError(f"{what} {j}: rect must lie inside the plate")
                out.append(Rect(xc, yc, c, d, str(x.get("name", ""))))
            return out

        src = _rects(sources, "sources")
        tgt = None if targets is None else _rects(targets, "targets")
        if converged:
            R, n_used = rmatrix_converged(a, b, st, h, src, tgt, nterms=nt, rtol=rtol)
            reached = n_used < 3200
        else:
            R, n_used = rmatrix(a, b, st, h, src, tgt, nterms=nt), nt
            reached = True
        out: dict = {
            "ok": True,
            "R_thermal_kpw": [[float(x) for x in row] for row in np.atleast_2d(R)],
            "nterms_used": int(n_used),
            "converged": bool(reached),
        }
        if len(src) == 1:
            z0 = float(stack_impedance(np.asarray([0.0]), st, h)[0])
            r1 = z0 / (a * b)
            out["R_1d_kpw"] = float(r1)
            out["R_s_kpw"] = float(float(R[0, 0]) - r1)
        if via_k is not None:
            vp = _num(via_k.get("pitch"), "via_k.pitch")
            vd = _num(via_k.get("d_drill"), "via_k.d_drill")
            vt = _num(via_k.get("t_plate"), "via_k.t_plate")
            if vp <= 0 or vd <= 0 or vt <= 0:
                raise RunnerError("via_k pitch/d_drill/t_plate must be > 0")
            if vd / 2 + vt > vp / 2:
                raise RunnerError(
                    "via_k: barrels overlap (d_drill/2 + t_plate > pitch/2)"
                )
            out["via_field_k_w_per_m_k"] = float(via_field_k(vp, vd, vt))
        return out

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
    def thermal_uncertainty(
        self,
        params: list[dict],
        model: str,
        n: int = 1000,
        seed: int = 1,
        q: list | tuple = (5, 50, 95),
        output_name: str = "y",
    ):
        """LHS uncertainty propagation via lepy.thermal.uncertainty .

        params: [{name, nominal, dist ('fixed'/'normal'/'lognormal'/'uniform'/'triangular'), spread,
        lo?, hi?}] - 'spread' is the relative sigma for normal (nominal*(1+spread*N)) and the factor
        for lognormal; uniform/triangular use lo/hi. model: a LINEAR COMBINATION of the parameter
        names, e.g. 'x + 10*y' (coefficients and +/- only - the lepy API needs a Python callable,
        which cannot cross MCP; a whitelisted grammar is a future extension). The model's single
        output is evaluated over n LHS samples at the given seed, returning the requested percentiles
        and a one-at-a-time tornado (q=(0.05, 0.95) points, others nominal, sorted by |swing|).
        Fixed params are held at nominal in the tornado."""
        import re as _re

        from lepy.thermal.uncertainty import Param, band, propagate, tornado

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not params:
            raise RunnerError("params must be a non-empty list")
        ps, seen = [], set()
        for i, p in enumerate(params):
            name = str(p.get("name", ""))
            if not _re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise RunnerError(
                    f"param {i}: name must be an identifier, got {name!r}"
                )
            if name in seen:
                raise RunnerError(f"param {i}: duplicate name {name!r}")
            seen.add(name)
            dist = str(p.get("dist", ""))
            if dist not in ("fixed", "normal", "lognormal", "uniform", "triangular"):
                raise RunnerError(f"param {name!r}: bad dist {dist!r}")
            nominal = _num(p.get("nominal"), f"{name} nominal")
            spread = _num(p.get("spread", 0.0), f"{name} spread")
            lo = None if p.get("lo") is None else _num(p.get("lo"), f"{name} lo")
            hi = None if p.get("hi") is None else _num(p.get("hi"), f"{name} hi")
            if spread < 0:
                raise RunnerError(f"param {name!r}: spread must be >= 0")
            if dist == "lognormal" and spread <= 0:
                raise RunnerError(f"param {name!r}: lognormal needs spread > 0")
            if dist in ("uniform", "triangular"):
                if lo is None or hi is None or hi <= lo:
                    raise RunnerError(f"param {name!r}: {dist} needs lo < hi")
                if nominal < lo or nominal > hi:
                    raise RunnerError(f"param {name!r}: nominal must lie in [lo, hi]")
            ps.append(Param(name, nominal, dist, spread, lo, hi))
        if not isinstance(model, str) or not model.strip():
            raise RunnerError("model must be a non-empty linear-combination string")
        s = _re.sub(r"\s+", "", model)
        if not s.startswith(("+", "-")):
            s = "+" + s
        parts = _re.split(r"([+-])", s)
        coeffs = {}
        for i in range(1, len(parts), 2):
            sign, body = parts[i], parts[i + 1]
            m = _re.fullmatch(
                r"(?:(\d+(?:\.\d+)?|\.\d+)\*)?([A-Za-z_][A-Za-z0-9_]*)", body
            )
            if m is None:
                raise RunnerError(f"model {model!r}: bad term {body!r}")
            coef, name = m.group(1), m.group(2)
            if name not in seen:
                raise RunnerError(f"model {model!r}: unknown parameter {name!r}")
            c = 1.0 if coef is None else float(coef)
            coeffs[name] = coeffs.get(name, 0.0) + (-c if sign == "-" else c)
        if not coeffs:
            raise RunnerError(
                f"model {model!r} must be a linear combination like 'x + 10*y'"
            )
        n_i = int(_num(n, "n"))
        if n_i < 2:
            raise RunnerError("n must be >= 2")
        seed_i = int(seed)
        qq = [_num(x, "q") for x in q]
        if not qq or any(x <= 0 or x >= 100 for x in qq):
            raise RunnerError("q must contain values in (0, 100)")
        out_name = str(output_name)

        def _model(s):
            return {out_name: sum(c * s[name] for name, c in coeffs.items())}

        S = propagate(_model, ps, n=n_i, seed=seed_i)
        vals = S[out_name]
        if len(vals) != n_i:
            raise RunnerError("model produced fewer samples than n")
        return {
            "ok": True,
            "lhs_n": n_i,
            "band": {f"q{x:g}": float(v) for x, v in zip(qq, band(vals, tuple(qq)))},
            "tornado": [
                {
                    "name": nm,
                    "out_at_lo": float(lo_),
                    "out_at_hi": float(hi_),
                    "swing": float(sw),
                }
                for nm, lo_, hi_, sw in tornado(_model, ps, out_name)
            ],
        }

    @_logged
    def layout_creepage(
        self,
        mode: str = "ipc2221",
        v_v: float | None = None,
        cls: str = "B1",
        solids: list | None = None,
        layers: dict | None = None,
        outer: list | None = None,
        volts: list | None = None,
        volts_default_v: float | None = None,
        rules: dict | None = None,
    ):
        """PCB electrical spacing via lepy.layout.spacing (IPC-2221 Table 6-1, cards layout-creepage, switchcell design rules).

        mode 'ipc2221': min spacing in mm for peak working voltage v_v (V; abs applied) and
        IPC-2221 class cls (only 'B1' = internal conductors implemented - B2/B4/A6 need a primary
        copy of Table 6-1). Above 500 V the 500 V value plus 0.0025 mm/V.
        mode 'check': rule check on box geometry - solids [{name, x0..z1, net}] (mm, axis-aligned,
        net mandatory), layers {name: (z0, z1)}, outer: names of outer layers, volts: [{net_a,
        net_b, v}] peak voltages (pairs resolve both orders; a pair with v == 0 is skipped),
        volts_default_v: value for pairs not listed (default 0 = skipped), rules {outer: mm, inner:
        mm} NUMERIC only - lepy's callable form exists for user-licensed normative IEC tables
        (IEC 60664-1/61800-5-1/62477-1), which cannot cross MCP. Returns violations
        [{layer, net_a, net_b, gap_mm, required_mm, name_a, name_b}]."""
        from lepy.layout.spacing import check as spacing_check
        from lepy.layout.spacing import ipc2221

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if mode == "ipc2221":
            if cls not in ("B1",):
                raise RunnerError(
                    f"cls must be 'B1' (only internal conductors implemented), got {cls!r}"
                )
            if v_v is None:
                raise RunnerError("v_v is required in ipc2221 mode")
            return {"ok": True, "min_spacing_mm": float(ipc2221(_num(v_v, "v_v"), cls))}
        if mode != "check":
            raise RunnerError(f"mode must be 'ipc2221' or 'check', got {mode!r}")
        if not solids:
            raise RunnerError("solids must be a non-empty list")
        if not layers:
            raise RunnerError("layers must be a non-empty dict of {name: (z0, z1)}")
        lay = {}
        for nm, zz in layers.items():
            z0, z1 = _num(zz[0], f"layer {nm} z0"), _num(zz[1], f"layer {nm} z1")
            if z1 <= z0:
                raise RunnerError(f"layer {nm!r}: z1 must be > z0")
            lay[nm] = (z0, z1)
        outer_set = set(outer or [])
        unknown_outer = outer_set - set(lay)
        if unknown_outer:
            raise RunnerError(f"outer names {sorted(unknown_outer)} not in layers")
        if not rules or "inner" not in rules or "outer" not in rules:
            raise RunnerError(
                "rules must contain numeric 'inner' and 'outer' spacings (mm)"
            )
        nrules = {}
        for k in ("inner", "outer"):
            nrules[k] = _num(rules[k], f"rules.{k}")
            if nrules[k] < 0:
                raise RunnerError(f"rules.{k} must be >= 0")
        vdict = {}
        for i, e in enumerate(volts or []):
            if "net_a" not in e or "net_b" not in e or "v" not in e:
                raise RunnerError(f"volts {i}: each entry needs net_a, net_b, v")
            vdict[(str(e["net_a"]), str(e["net_b"]))] = _num(e["v"], f"volts {i} v")
        if volts_default_v is not None:
            vdict["*"] = _num(volts_default_v, "volts_default_v")

        class _Solid:
            __slots__ = ("name", "net", "x0", "x1", "y0", "y1", "z0", "z1")

            def __init__(self, d):
                for q in ("name", "x0", "y0", "z0", "x1", "y1", "z1", "net"):
                    setattr(self, q, d[q])

        sl = []
        for i, s in enumerate(solids):
            for q in ("name", "x0", "y0", "z0", "x1", "y1", "z1", "net"):
                if q not in s:
                    raise RunnerError(f"solid {i}: missing {q!r}")
            net = str(s["net"])
            if not net:
                raise RunnerError(f"solid {i}: net must be a non-empty name")
            vals = {
                q: _num(s[q], f"solid {i} {q}")
                for q in ("x0", "y0", "z0", "x1", "y1", "z1")
            }
            if (
                vals["x1"] <= vals["x0"]
                or vals["y1"] <= vals["y0"]
                or vals["z1"] <= vals["z0"]
            ):
                raise RunnerError(f"solid {i}: x1/x0, y1/y0, z1/z0 must be increasing")
            sl.append(_Solid({**s, "net": net, **vals}))
        for i, s in enumerate(sl):
            if not any(
                s.z0 >= lay[nm][0] - 1e-9 and s.z1 <= lay[nm][1] + 1e-9 for nm in lay
            ):
                raise RunnerError(
                    f"solid {i} ({s.name!r}) spans multiple layers - lepy only checks "
                    "solids fully inside one layer; split it or add a layer"
                )
        viol = spacing_check(sl, lay, outer_set, vdict, nrules)
        return {
            "ok": True,
            "passed": len(viol) == 0,
            "violations": [
                {
                    "layer": v[0],
                    "net_a": v[1],
                    "net_b": v[2],
                    "gap_mm": float(v[3]),
                    "required_mm": float(v[4]),
                    "name_a": v[5],
                    "name_b": v[6],
                }
                for v in viol
            ],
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
        """Exact partial inductances of rectangular bars via lepy.layout.partial (Hoer & Love 1965).

        Bars are axis-aligned with current along +z: {x, y, z} = minimum corner, {wx, wy} cross-
        section, l length (m). kind: 'self' (bar -> L_self), 'mutual' (bar_a, bar_b -> L_mutual),
        'filament' (l_m, d_m - coaxial filaments, Grover/Ruehli), 'grover' (l_m, w_m, t_m - long
        straight bar, valid l >> w + t), 'loop' (l_m, w_m, t_m, gap_m, stacked - go/return pair,
        L_loop = 2(L_p - M)). All values in H (SI); the Hoer-Love sum is evaluated in mpmath (40
        digits) because the 64-term cancellation is catastrophic in float64."""
        from lepy.layout.partial import (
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
    def core_loss_pwl(
        self,
        material: str,
        t_s: list,
        b_s: list,
        t_c: float,
        f_hz: float | None = None,
    ):
        """iGSE core loss from an arbitrary piecewise-linear flux waveform via lepy.magnetics.coreloss .

        material: the KB material (fitted to a Steinmetz model - k, alpha, beta plus the quadratic
        temperature factor ct). t_s/b_s: one period of the flux waveform (s / T, strictly increasing
        t, signed B - peak is max|B|); f_hz: optional (default inferred from the period). Returns
        P_v (W/m3) and the fitted model parameters (k, alpha, beta, ct, ki) plus the valid
        f/B/T ranges - queries outside them raise (the fit extrapolates, never silently). The iGSE
        reduces to the Steinmetz value on a sine flux and to the closed-form 3-level expression on
        a trapezoid flux (both standard identities, verified in the tests)."""
        from lepy.magnetics.coreloss import fit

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
    def thermal_grid(
        self,
        boxes: list,
        domain: list,
        k: dict,
        holes: list | None = None,
        h_max_mm: float = 1.0,
        dz_max_mm: float = 1.0,
        flux: list | None = None,
        source: list | None = None,
        robin: list | None = None,
        probes: list | None = None,
        face_means: list | None = None,
        solve_tol: float = 1e-4,
        maxit: int = 60,
    ):
        """2.5D finite-volume thermal network via lepy.thermal.grid .

        COORDINATES IN mm (stackmesh convention - unlike most other tools). boxes: [{name, x0, x1,
        y0, y1, z0, z1, nz?}] (nz: integer >= 1 sub-layers across the box's z range; several boxes
        may share a name - the same body rasterised in list order); domain: [X0, X1, Y0, Y1, Z0,
        Z1] mm; k: {name: W/(m K) or (kx, ky, kz) orthotropic} (hole bodies need no k); holes: body
        names treated as removed, default ['air'] = the removed background (pass [] only when the
        background 'air' has a k entry); h_max_mm/dz_max_mm: mesh refinement. BCs: flux [{body,
        side (xmin..zmax), p_w, name?}] - face names must be globally unique (two fluxes on one
        body default to the same name; give distinct names), source [{body, p_w}] (volumetric),
        robin [{bodies: [names] | '*', sides: [...], h (scalar or strictly-increasing [[t_c, h]]
        table), t_ext_c, name}] (sides may include 'hole'). Returns the mean SURFACE temperature of
        every flux face (half-cell corrected), the heat out per robin face (q_w), probe
        temperatures, node count, Picard iterations and the convergence flag - True only when the
        loop exited early on the tolerance; iterations == maxit means the loop used its full
        budget (lepy does not expose the stopping condition, so a fixed point reached exactly on
        the last allowed iteration is reported conservative False). face_means requests lepy's
        face_mean for other faces: surface temperature for flux faces, CELL-CENTER for robin
        faces."""
        from lepy.layout.stackmesh import Box
        from lepy.thermal.grid import Grid

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if len(domain) != 6:
            raise RunnerError("domain must be [X0, X1, Y0, Y1, Z0, Z1]")
        X0, X1, Y0, Y1, Z0, Z1 = (_num(x, "domain") for x in domain)
        if not (X1 > X0 and Y1 > Y0 and Z1 > Z0):
            raise RunnerError("domain must have positive extents")
        if not boxes:
            raise RunnerError("boxes must be a non-empty list")
        if not k:
            raise RunnerError("k must be a non-empty dict of body conductivities")
        bx = []
        names = set()
        for i, b in enumerate(boxes):
            name = str(b.get("name", ""))
            if not name:
                raise RunnerError(f"box {i}: name required")
            names.add(name)
            vals = {
                q: _num(b.get(q), f"box {i} {q}")
                for q in ("x0", "x1", "y0", "y1", "z0", "z1")
            }
            if not (
                vals["x1"] > vals["x0"]
                and vals["y1"] > vals["y0"]
                and vals["z1"] > vals["z0"]
            ):
                raise RunnerError(f"box {i}: x1/x0, y1/y0, z1/z0 must be increasing")
            if not (
                X0 <= vals["x0"]
                and vals["x1"] <= X1
                and Y0 <= vals["y0"]
                and vals["y1"] <= Y1
                and Z0 <= vals["z0"]
                and vals["z1"] <= Z1
            ):
                raise RunnerError(f"box {i} ({name!r}) lies outside the domain")
            nz = b.get("nz")
            if nz is not None:
                nzv = _num(nz, f"box {i} nz")
                if nzv < 1 or nzv != int(nzv):
                    raise RunnerError(f"box {i}: nz must be an integer >= 1")
            bx.append(
                Box(
                    name,
                    vals["x0"],
                    vals["x1"],
                    vals["y0"],
                    vals["y1"],
                    vals["z0"],
                    vals["z1"],
                    nz=None if nz is None else int(nzv),
                )
            )
        kk = {}
        for nm, kv in k.items():
            if isinstance(kv, (list, tuple)):
                if len(kv) != 3:
                    raise RunnerError(
                        f"k[{nm!r}] orthotropic form must be (kx, ky, kz)"
                    )
                v = tuple(_num(x, f"k[{nm!r}]") for x in kv)
                if any(x <= 0 for x in v):
                    raise RunnerError(f"k[{nm!r}] must be > 0")
                kk[nm] = v
            else:
                v = _num(kv, f"k[{nm!r}]")
                if v <= 0:
                    raise RunnerError(f"k[{nm!r}] must be > 0")
                kk[nm] = v
        holes = ["air"] if holes is None else list(holes)
        hole_unknown = [h for h in holes if h not in names and h != "air"]
        if hole_unknown:
            raise RunnerError(
                f"holes {hole_unknown} are not box names (the background body is 'air')"
            )
        active_names = names - set(holes)
        if "air" not in holes and "air" not in kk:
            active_names.add("air")
        missing = sorted(active_names - set(kk))
        if missing:
            raise RunnerError(f"missing conductivity for bodies {missing}")
        hmax = _num(h_max_mm, "h_max_mm")
        dzmax = _num(dz_max_mm, "dz_max_mm")
        if hmax <= 0 or dzmax <= 0:
            raise RunnerError("h_max_mm and dz_max_mm must be > 0")
        try:
            g = Grid(
                bx,
                (X0, X1, Y0, Y1, Z0, Z1),
                kk,
                holes=tuple(holes),
                h_max=hmax,
                dz_max=dzmax,
            )
        except (KeyError, ValueError) as e:
            raise RunnerError(str(e)) from e

        VALID_SIDES = {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax", "hole"}
        try:
            face_names = {}
            for i, f in enumerate(flux or []):
                body, side = str(f.get("body", "")), str(f.get("side", ""))
                if body not in names or side not in VALID_SIDES:
                    raise RunnerError(
                        f"flux {i}: body must be a box name, side one of {sorted(VALID_SIDES)}"
                    )
                p = _num(f.get("p_w"), f"flux {i} p_w")
                if p <= 0:
                    raise RunnerError(f"flux {i}: p_w must be > 0")
                nm = str(f.get("name")) if f.get("name") else f"flux:{body}"
                if nm in face_names:
                    raise RunnerError(
                        f"flux {i}: face name {nm!r} collides with {face_names[nm]} - "
                        "give distinct names (two fluxes on one body default to the same name)"
                    )
                face_names[nm] = f"flux {i}"
                g.flux(body, side, p, name=nm)
            for i, s in enumerate(source or []):
                body = str(s.get("body", ""))
                if body not in names:
                    raise RunnerError(f"source {i}: body must be a box name")
                p = _num(s.get("p_w"), f"source {i} p_w")
                if p <= 0:
                    raise RunnerError(f"source {i}: p_w must be > 0")
                g.source(body, p)
            for i, rb in enumerate(robin or []):
                bodies = rb.get("bodies")
                if bodies != "*" and (
                    not isinstance(bodies, (list, tuple))
                    or not bodies
                    or any(b not in names for b in bodies)
                ):
                    raise RunnerError(f"robin {i}: bodies must be '*' or box names")
                sides_r = rb.get("sides")
                if (
                    not isinstance(sides_r, (list, tuple))
                    or not sides_r
                    or any(s not in VALID_SIDES for s in sides_r)
                ):
                    raise RunnerError(
                        f"robin {i}: sides must be a non-empty list of {sorted(VALID_SIDES)}"
                    )
                nm = str(rb.get("name", ""))
                if not nm:
                    raise RunnerError(f"robin {i}: name required")
                if nm in face_names:
                    raise RunnerError(
                        f"robin {i}: name {nm!r} collides with {face_names[nm]}"
                    )
                face_names[nm] = f"robin {i}"
                hh = rb.get("h")
                if isinstance(hh, (list, tuple)):
                    if not hh or any(
                        not isinstance(x, (list, tuple)) or len(x) != 2 for x in hh
                    ):
                        raise RunnerError(
                            f"robin {i}: h table must be a list of [t_c, h] pairs"
                        )
                    if any(_num(x[1], f"robin {i} h") <= 0 for x in hh):
                        raise RunnerError(f"robin {i}: h table entries must have h > 0")
                    hh = [
                        [
                            _num(x[0], f"robin {i} h table t"),
                            _num(x[1], f"robin {i} h table h"),
                        ]
                        for x in hh
                    ]
                    if any(hh[j][0] >= hh[j + 1][0] for j in range(len(hh) - 1)):
                        raise RunnerError(
                            f"robin {i}: h table temperatures must be strictly increasing"
                        )
                else:
                    hh = _num(hh, f"robin {i} h")
                    if hh <= 0:
                        raise RunnerError(f"robin {i}: h must be > 0")
                g.robin(
                    bodies,
                    list(sides_r),
                    hh,
                    _num(rb.get("t_ext_c"), f"robin {i} t_ext_c"),
                    nm,
                )
        except ValueError as e:
            raise RunnerError(str(e)) from e
        tol = _num(solve_tol, "solve_tol")
        mi = int(_num(maxit, "maxit"))
        if tol <= 0 or mi < 1:
            raise RunnerError("solve_tol must be > 0 and maxit >= 1")
        r = g.solve(tol=tol, maxit=mi)
        mean_t = {}
        for f in g.faces:
            if f.kind == "flux":
                mean_t[f.name] = float(r.face_mean(f.name))
        for nm in face_means or []:
            if not any(f.name == str(nm) for f in g.faces):
                raise RunnerError(f"face_means: unknown face {nm!r}")
            mean_t[str(nm)] = float(r.face_mean(str(nm)))
        probes_c = []
        for p in probes or []:
            if len(p) != 3:
                raise RunnerError(f"probe {p!r} must be [x, y, z]")
            px, py, pz = (_num(q, "probe") for q in p)
            if not (X0 <= px <= X1 and Y0 <= py <= Y1 and Z0 <= pz <= Z1):
                raise RunnerError(f"probe {p!r} lies outside the domain")
            try:
                probes_c.append(float(r.probe((px, py, pz))))
            except ValueError as e:
                raise RunnerError(str(e)) from e
        return {
            "ok": True,
            "mean_t_c": mean_t,
            "q_w": {k: float(v) for k, v in r.Q.items()},
            "probes_c": probes_c,
            "nodes": int(g.n),
            "iterations": int(r.iters),
            "converged": bool(r.iters < mi),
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
        from lepy.magnetics.litz import Litz, delta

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
    def rac_ladder(
        self,
        f_hz: list[float],
        r_ohm: list[float],
        l_target_h: float,
        n_sec: int = 20,
    ):
        """Fit a passive Foster RL ladder to R_ac(f) (lepy.magnetics.rac_ladder, NNLS)."""
        from lepy.magnetics.rac_ladder import fit_ladder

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
    def thermal_zth(
        self,
        t_s: list[float],
        z_kw: list[float],
        n_max: int = 6,
    ):
        """Transient thermal impedance: Foster fit + Cauer conversion (lepy.thermal.zth)."""
        from lepy.thermal.zth import foster_fit, foster_to_cauer, foster_z

        t = np.asarray(t_s, float)
        z = np.asarray(z_kw, float)
        if len(t) != len(z) or len(t) < 3:
            raise RunnerError(
                "t_s and z_kw must be equal-length lists with >= 3 points (a Foster fit needs more points than terms)"
            )
        if n_max < 1:
            raise RunnerError("n_max must be >= 1")
        if np.any(t <= 0.0):
            raise RunnerError("t_s must be strictly positive")
        if not np.all(np.diff(t) > 0):
            raise RunnerError("t_s must be strictly increasing")
        if np.any(z <= 0.0):
            raise RunnerError("z_kw must be strictly positive")
        try:
            r, tau = foster_fit(t, z, n_max=n_max)
            rc, cc = foster_to_cauer(r, tau)
        except ValueError as e:
            raise RunnerError(f"thermal_zth fit failed: {e}") from e
        err = float(np.max(np.abs(foster_z(t, r, tau) / z - 1)))
        return {
            "R_KperW": [float(x) for x in r],
            "tau_s": [float(x) for x in tau],
            "Rc_KperW": [float(x) for x in rc],
            "Cc_JperK": [float(x) for x in cc],
            "max_fit_rel_err": err,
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
        if _resolve_bin("fastcap", "LEPY_FASTCAP_PREFIX") is None:
            return {
                "ok": False,
                "error": "fastcap binary not found (set LEPY_FASTCAP_PREFIX or put fastcap on PATH; build per kb/tools/fastcap/build.sh)",
            }
        with _tempfile.TemporaryDirectory() as td:
            try:
                C = p.run(Path(td), exe="fastcap", order=order, tol=tol, timeout=300)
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
        if _resolve_bin("fasthenry", "LEPY_FASTHENRY_PREFIX") is None:
            return {
                "ok": False,
                "error": "fasthenry binary not found (set LEPY_FASTHENRY_PREFIX or put fasthenry on PATH; build per kb/tools/fasthenry/card.md)",
            }
        with _tempfile.TemporaryDirectory() as td:
            try:
                fz, Z = m.run(Path(td), fs.tolist(), exe="fasthenry", timeout=timeout_s)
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

    def _check_t(self, t_s, name="t_s"):
        t = np.asarray(t_s, float)
        if t.ndim != 1 or len(t) < 1:
            raise RunnerError(f"{name} must be a 1-D list")
        if not np.all(np.isfinite(t)):
            raise RunnerError(f"{name} must be finite")
        return t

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

        from lepy.magnetics.cores import PQCore

        if not re.fullmatch(r"[A-Za-z0-9_-]+", core):
            raise RunnerError(
                f"core name {core!r} must be a plain name ([A-Za-z0-9_-]+) - use e.g. 'pq40_40_tdk'"
            )
        base = self.kb / "components" / "magnetics" / "cores" / "pq"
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
    def kicad_planar_winding(
        self,
        out_dir: str,
        n_turns: int,
        track_w_mm: float,
        spacing_mm: float,
        inner_r_mm: float,
        outer_r_mm: float,
        copper_um: float = 70.0,
    ):
        """Planar winding PCB via kiutils ; writes only into out_dir."""
        import json as _json
        import math as _math
        import subprocess
        import tempfile
        import uuid

        from kiutils.board import Board
        from kiutils.items.brditems import Segment, Via
        from kiutils.items.common import Net, Position

        if (
            n_turns < 1
            or track_w_mm <= 0
            or spacing_mm <= 0
            or inner_r_mm <= 0
            or outer_r_mm <= inner_r_mm
            or copper_um <= 0
        ):
            raise RunnerError(
                "n_turns >= 1, track_w_mm > 0, spacing_mm > 0, copper_um > 0, 0 < inner_r_mm < outer_r_mm required"
            )
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        pcb = _safe_dest(out, "planar_winding.kicad_pcb")
        b = Board.create_new()
        b.nets = [Net(0, ""), Net(1, "PRI_A"), Net(2, "PRI_B")]
        # connected Archimedean spiral on F.Cu: n_turns full revolutions from inner_r outwards;
        # geometry honors outer_r_mm (the spiral stops before it) and track_w/spacing (the pitch)
        pitch = track_w_mm + spacing_mm
        r_max = min(outer_r_mm, inner_r_mm + n_turns * pitch - spacing_mm)
        n_seg = max(24, n_turns * 48)
        prev = None
        for k in range(n_seg + 1):
            th = 2 * _math.pi * n_turns * k / n_seg
            r = inner_r_mm + (r_max - inner_r_mm) * k / n_seg
            x, y = r * _math.cos(th), r * _math.sin(th)
            if prev is not None:
                b.traceItems.append(
                    Segment(
                        start=Position(prev[0], prev[1]),
                        end=Position(x, y),
                        width=track_w_mm,
                        layer="F.Cu",
                        net=1,
                        tstamp=str(uuid.uuid4()),
                    )
                )
            prev = (x, y)
        # via at the spiral centre connects F.Cu (net 1) to B.Cu; the return trace runs on B.Cu
        # (net 2) as an outer ring, then a second via back up at the rim
        b.traceItems.append(
            Via(
                position=Position(0, 0),
                size=2 * track_w_mm,
                drill=track_w_mm,
                layers=["F.Cu", "B.Cu"],
                net=1,
                tstamp=str(uuid.uuid4()),
            )
        )
        b.traceItems.append(
            Via(
                position=Position(r_max, 0),
                size=2 * track_w_mm,
                drill=track_w_mm,
                layers=["F.Cu", "B.Cu"],
                net=2,
                tstamp=str(uuid.uuid4()),
            )
        )
        b.traceItems.append(
            Segment(
                start=Position(-r_max, 0),
                end=Position(r_max, 0),
                width=track_w_mm,
                layer="B.Cu",
                net=2,
                tstamp=str(uuid.uuid4()),
            )
        )
        # board outline on Edge.Cuts (margin beyond the spiral rim; DRC requires a closed outline)
        # graphic lines (GrLine), not tracks - kicad-cli only reads Edge.Cuts from graphics
        from kiutils.items.gritems import GrLine

        m = r_max + max(2.0, 2 * track_w_mm + spacing_mm)
        for x0, y0, x1, y1 in [
            (-m, -m, m, -m),
            (m, -m, m, m),
            (m, m, -m, m),
            (-m, m, -m, -m),
        ]:
            b.graphicItems.append(
                GrLine(
                    start=Position(x0, y0),
                    end=Position(x1, y1),
                    width=0.1,
                    layer="Edge.Cuts",
                    tstamp=str(uuid.uuid4()),
                )
            )
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp_pcb = Path(td) / "planar_winding.kicad_pcb"
            b.to_file(str(tmp_pcb))
            os.replace(tmp_pcb, pcb)
        kicad = _resolve_bin("kicad-cli", "LEPY_KICAD_CLI_PREFIX")
        drc = {
            "ok": None,
            "violations": 0,
            "detail": "kicad-cli not found (set LEPY_KICAD_CLI_PREFIX or put kicad-cli on PATH) - DRC skipped (generation only)",
        }
        if kicad is not None:
            rep = _safe_dest(out, "drc.json")
            try:
                r = subprocess.run(
                    [
                        kicad,
                        "pcb",
                        "drc",
                        "--format",
                        "json",
                        "--severity-error",
                        "-o",
                        str(rep),
                        str(pcb),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if r.returncode == 0 and rep.is_file():
                    try:
                        data = _json.loads(rep.read_text(encoding="utf-8"))
                    except _json.JSONDecodeError as e:
                        drc = {
                            "ok": None,
                            "violations": 0,
                            "detail": f"kicad-cli DRC output unreadable: {e}",
                        }
                    else:
                        viol = data.get("violations", [])
                        drc = {
                            "ok": not viol,
                            "violations": len(viol),
                            "detail": str(viol)[:200],
                        }
                else:
                    drc = {
                        "ok": None,
                        "violations": 0,
                        "detail": f"kicad-cli DRC failed (exit {r.returncode}): {r.stderr[-200:] or r.stdout[-200:]}",
                    }
            except (subprocess.TimeoutExpired, OSError) as e:
                drc = {"ok": None, "violations": 0, "detail": f"kicad-cli failed: {e}"}
        return {
            "ok": True,
            "kicad_pcb": str(pcb),
            "drc": drc,
            "n_turns": n_turns,
            "r_outer_used_mm": r_max,
        }

    @_logged
    def viz_report(
        self,
        out_dir: str,
        rows: list[dict],
        columns: list[str],
        title: str,
        sweep_id: str | None = None,
    ):
        """Design sweep report via lepy.viz.sweep.write_sweep; writes only into out_dir.

        Give a list of result rows [{col1: v, col2: v, ...}] and the columns to include.
        A column is numeric when EVERY value is a number; otherwise the whole column is
        exported as categorical strings (a mixed 'value' column like [3044, "PQ 40/40"]
        is fine - it becomes a category axis)."""
        import re as _re
        import tempfile

        import pandas as pd
        from lepy.viz.sweep import Col, write_sweep

        if not rows or not columns:
            raise RunnerError("rows and columns must be non-empty")
        for i, row in enumerate(rows):
            missing = [c for c in columns if c not in row or row[c] is None]
            if missing:
                raise RunnerError(
                    f"row {i} is missing columns {missing} - every row needs every column"
                )
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        sid = sweep_id or f"report_{len(rows)}"
        if not _re.fullmatch(r"[A-Za-z0-9_-]+", sid):
            raise RunnerError(f"sweep_id must match [A-Za-z0-9_-]+, got {sid!r}")
        dest = _safe_dest(out, f"sweep_{sid}.js")
        # write into a fresh temp dir inside out_dir, then atomically replace dest:
        # the write never follows a symlink (os.replace replaces the link itself), and _safe_dest
        # already refused any symlink in the chain
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp_out = Path(td)
            df = pd.DataFrame(rows)
            if "key" not in df.columns:
                df.insert(0, "key", [str(i) for i in range(len(df))])
            cols = []
            for c in columns:
                vals = df[c]
                is_num = all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    for v in vals
                )
                if is_num:
                    cols.append(Col(key=c, label=c, kind="num"))
                else:
                    df[c] = vals.astype(str)
                    cols.append(Col(key=c, label=c, kind="cat"))
            entry = write_sweep(tmp_out, df, cols, sweep_id=sid, title=title)
            os.replace(tmp_out / entry["file"], dest)
        return {
            "ok": True,
            "report_js": str(dest),
            "n_rows": int(entry["n"]),
        }

    @_logged
    def design_report(
        self,
        out_dir: str,
        title: str,
        sections: list[dict],
        conclusion: str | None = None,
    ):
        """Write a human-readable markdown design report into out_dir .

        sections: [{heading, rows: [{key, value, unit}]}] - one ## section per entry, each row a
        table line (Quantity | Value | Unit); conclusion: optional closing paragraph. Writes ONE
        report.md into the caller-supplied out_dir (absolute, OUTSIDE the knowledge base -
        refused otherwise; nothing is written anywhere else, a pre-existing symlink at the path is
        refused). No simulation happens here - feed it tool results. Returns the written path and
        the section/row counts. The report passes the vischeck 'report' checker."""
        import tempfile

        if not isinstance(title, str) or not title.strip():
            raise RunnerError("title must be a non-empty string")
        if not sections:
            raise RunnerError("sections must be a non-empty list of {heading, rows}")
        lines = [f"# {title.strip()}", ""]
        n_rows = 0
        for i, sec in enumerate(sections):
            heading = sec.get("heading")
            rows = sec.get("rows")
            if not isinstance(heading, str) or not heading.strip():
                raise RunnerError(f"sections {i}: heading must be a non-empty string")
            if not isinstance(rows, list) or not rows:
                raise RunnerError(f"sections {i}: rows must be a non-empty list")
            for j, row in enumerate(rows):
                for k in ("key", "value", "unit"):
                    if k not in row:
                        raise RunnerError(f"sections {i} row {j}: missing {k!r}")
                    if not isinstance(row[k], (str, int, float)) or isinstance(
                        row[k], bool
                    ):
                        raise RunnerError(
                            f"sections {i} row {j}: {k} must be a string or number"
                        )
            lines += [f"## {heading.strip()}", ""]
            lines += ["| Quantity | Value | Unit |", "|---|---|---|"]
            for row in rows:
                cells = [
                    str(row[k]).replace("|", "\\|").replace("\n", " ").strip()
                    for k in ("key", "value", "unit")
                ]
                lines.append(f"| {cells[0]} | {cells[1]} | {cells[2]} |")
            lines += ["", ""]
            n_rows += len(rows)
        if conclusion is not None:
            if not isinstance(conclusion, str) or not conclusion.strip():
                raise RunnerError("conclusion must be a non-empty string")
            lines.append(conclusion.strip())
            lines.append("")
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        dest = _safe_dest(out, "report.md")
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp = Path(td) / "report.md"
            tmp.write_text("\n".join(lines), encoding="utf-8")
            os.replace(tmp, dest)
        return {
            "ok": True,
            "path": str(dest),
            "n_sections": len(sections),
            "n_rows": n_rows,
        }

    def _design_html_chart_png(self, c: dict) -> str:
        import base64
        import io

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        kind, title = c["kind"], c["title"]
        x, y = c["x"], c["y"]
        fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=110)
        if kind == "bar":
            ax.bar([str(v) for v in x], list(y))
        elif kind == "scatter":
            ax.scatter(list(x), list(y), s=14)
        else:
            ax.plot(list(x), list(y))
        ax.set_title(title, fontsize=10)
        if c.get("x_label"):
            ax.set_xlabel(c["x_label"])
        if c.get("y_label"):
            ax.set_ylabel(c["y_label"])
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()

    def _design_html_pcb_png(self, pcb: str) -> str:
        import base64
        import subprocess
        import tempfile

        kicad = _resolve_bin("kicad-cli", "LEPY_KICAD_CLI_PREFIX")
        if kicad is None:
            raise RunnerError(
                "kicad-cli not found (set LEPY_KICAD_CLI_PREFIX or put kicad-cli on PATH)"
            )
        if not Path(pcb).is_file():
            raise RunnerError(f"pcb file not found: {pcb}")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pcb.png"
            r = subprocess.run(
                [
                    kicad,
                    "pcb",
                    "render",
                    "--side",
                    "top",
                    "--quality",
                    "high",
                    "--background",
                    "opaque",
                    "-o",
                    str(out),
                    pcb,
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=90,
            )
            if r.returncode != 0 or not out.is_file():
                raise RunnerError(f"kicad-cli pcb render failed: {r.stderr[-200:]}")
            return base64.b64encode(out.read_bytes()).decode()

    def _design_html_field_png(self, run_dir: str) -> str:
        import base64
        import glob
        import tempfile

        import pyvista as pv

        files = sorted(glob.glob(str(Path(run_dir) / "m" / "*_t0001.vtu")))
        if not files:
            raise RunnerError(f"no elmer result vtu in {run_dir}")
        g = pv.read(files[0]).linear_copy()
        keys = list(g.point_data)
        bkey = [k for k in keys if "magnetic flux density e" in k.lower()]
        if bkey:
            mag = np.linalg.norm(np.asarray(g.point_data[bkey[0]]), axis=1) * 1e3
        elif "potential" in keys:
            a = np.asarray(g.point_data["potential"], float)
            d = g.compute_derivative(scalars="potential", gradient=True).point_data[
                "gradient"
            ]
            r = np.asarray(g.points)[:, 0]
            br = -d[:, 1]
            bz = d[:, 0] + np.divide(a, r, out=np.zeros_like(a), where=np.abs(r) > 1e-9)
            mag = np.hypot(br, bz) * 1e3
        else:
            raise RunnerError("no magnetic flux density or potential in the result")
        g.point_data["|B| mT"] = mag
        pl = pv.Plotter(off_screen=True, window_size=[720, 560])
        pl.add_mesh(
            g,
            scalars="|B| mT",
            cmap="plasma",
            show_scalar_bar=True,
            scalar_bar_args={"title": "|B| (mT per A)"},
        )
        pl.camera_position = "iso"
        with tempfile.TemporaryDirectory() as td:
            shot = Path(td) / "field.png"
            pl.screenshot(str(shot))
            pl.close()
            return base64.b64encode(shot.read_bytes()).decode()

    def _design_html_build(
        self, title, sections, conclusion, chart_imgs, pcb_img, field_imgs
    ) -> str:
        import html as _html

        rows = [
            "<!doctype html>",
            "<html lang='en'>",
            "<head>",
            "<meta charset='utf-8'>",
        ]
        rows += [
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            f"<title>{_html.escape(title)}</title>",
            "<style>",
            "*{box-sizing:border-box;margin:0;padding:0}",
            "body{font-family:system-ui,Segoe UI,Roboto,sans-serif;background:#f6f7f9;color:#1c2330;line-height:1.5}",
            "header{background:#14213d;color:#fff;padding:28px 40px}",
            "header h1{font-size:24px;font-weight:650}",
            "header p{color:#c9d4e8;margin-top:6px;max-width:880px}",
            "main{max-width:1080px;margin:0 auto;padding:24px 40px 60px}",
            "section{margin-top:22px}",
            "h2{font-size:15px;text-transform:uppercase;letter-spacing:.06em;color:#14213d;margin-bottom:10px}",
            "table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e2e6ee;border-radius:8px;overflow:hidden}",
            "th,td{padding:9px 14px;text-align:left;border-bottom:1px solid #eef1f6;font-size:14px}",
            "th{background:#f0f3f9;color:#4a5568;font-weight:600}",
            "td:last-child{color:#5b6b82}",
            ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}",
            "figure{background:#fff;border:1px solid #e2e6ee;border-radius:8px;overflow:hidden}",
            "figure img{width:100%;display:block;cursor:zoom-in}",
            "figcaption{padding:8px 12px;font-size:13px;color:#4a5568}",
            ".nope{padding:40px;text-align:center;color:#8a94a6;background:#fff;border:1px dashed #d5dbe5;border-radius:8px}",
            "footer{color:#8a94a6;font-size:12px;text-align:center;padding:18px}",
            "#lb{display:none;position:fixed;inset:0;background:rgba(12,16,26,.86);z-index:10;cursor:zoom-out}",
            "#lb img{max-width:92vw;max-height:92vh;margin:4vh auto;display:block}",
            "</style>",
            "</head>",
            "<body>",
            "<header>",
            f"<h1>{_html.escape(title)}</h1>",
            (
                f"<p>Generated by power-electronics-mcp ({len(sections)} phases, "
                f"{sum(len(s['rows']) for s in sections)} values)</p>"
            ),
            "</header>",
            "<main>",
        ]
        for sec in sections:
            rows.append("<section>")
            rows.append(f"<h2>{_html.escape(sec['heading'])}</h2>")
            rows.append("<table><tr><th>Quantity</th><th>Value</th><th>Unit</th></tr>")
            for r_ in sec["rows"]:
                cells = [_html.escape(str(r_[k])) for k in ("key", "value", "unit")]
                rows.append(
                    f"<tr><td>{cells[0]}</td><td>{cells[1]}</td><td>{cells[2]}</td></tr>"
                )
            rows.append("</table></section>")
        if chart_imgs:
            rows.append("<section><h2>Charts</h2><div class='grid'>")
            for i, (b64, label) in enumerate(chart_imgs):
                rows.append(
                    f"<figure><img src='data:image/png;base64,{b64}' alt='{_html.escape(label)}' "
                    f"onclick='zoom(this)'><figcaption>{_html.escape(label)}</figcaption></figure>"
                )
            rows.append("</div></section>")
        if pcb_img or field_imgs:
            rows.append("<section><h2>Renders</h2><div class='grid'>")
            if pcb_img:
                rows.append(
                    "<figure><img src='data:image/png;base64,"
                    + pcb_img
                    + "' alt='PCB' onclick='zoom(this)'><figcaption>PCB layout (KiCad render)</figcaption></figure>"
                )
            else:
                rows.append("<div class='nope'>PCB render unavailable</div>")
            for b64 in field_imgs:
                rows.append(
                    "<figure><img src='data:image/png;base64,"
                    + b64
                    + "' alt='field' onclick='zoom(this)'><figcaption>Magnetic flux density |B| (Elmer)</figcaption></figure>"
                )
            rows.append("</div></section>")
        if conclusion:
            rows.append(
                f"<section><h2>Conclusion</h2><p>{_html.escape(conclusion)}</p></section>"
            )
        rows += [
            "</main>",
            "<footer>power-electronics-mcp &middot; design_html &middot; self-contained (no external assets)</footer>",
            "<div id='lb' onclick='zoomOut()'><img id='lbimg'></div>",
            "<script>",
            (
                "function zoom(i){var l=document.getElementById('lb'),m=document.getElementById('lbimg');"
                "m.src=i.src;l.style.display='block'}"
            ),
            "function zoomOut(){document.getElementById('lb').style.display='none'}",
            "</script>",
            "</body>",
            "</html>",
        ]
        return "\n".join(rows)

    @_logged
    def design_html(
        self,
        out_dir: str,
        title: str,
        sections: list[dict],
        charts: list[dict] | None = None,
        pcb_path: str | None = None,
        field_dirs: list[str] | None = None,
        conclusion: str | None = None,
    ):
        """Write ONE self-contained interactive demo.html into out_dir (write-gated).

        sections: [{heading, rows: [{key, value, unit}]}] - the per-phase value tables (same shape
        as design_report). charts: [{kind 'line'|'bar'|'scatter', title, x, y, x_label?, y_label?}]
        rendered to inline PNGs. pcb_path: a .kicad_pcb rendered via kicad-cli pcb render.
        field_dirs: elmer_magnetics out_dirs -> |B| field render via pyvista. The page is fully
        self-contained (base64 images, inline CSS/JS, no external assets - works offline). Every
        optional render degrades independently: a failure is reported in 'degraded' and shown as a
        placeholder, never breaks the page. Writes ONLY demo.html into the caller-supplied out_dir
        (absolute, OUTSIDE the knowledge base - refused otherwise, symlink refused)."""
        import tempfile

        if not isinstance(title, str) or not title.strip():
            raise RunnerError("title must be a non-empty string")
        if not sections:
            raise RunnerError("sections must be a non-empty list of {heading, rows}")
        for i, sec in enumerate(sections):
            heading = sec.get("heading")
            rows_ = sec.get("rows")
            if not isinstance(heading, str) or not heading.strip():
                raise RunnerError(f"sections {i}: heading must be a non-empty string")
            if not isinstance(rows_, list) or not rows_:
                raise RunnerError(f"sections {i}: rows must be a non-empty list")
            for j, row in enumerate(rows_):
                for k in ("key", "value", "unit"):
                    if k not in row:
                        raise RunnerError(f"sections {i} row {j}: missing {k!r}")
                    if not isinstance(row[k], (str, int, float)) or isinstance(
                        row[k], bool
                    ):
                        raise RunnerError(
                            f"sections {i} row {j}: {k} must be a string or number"
                        )
        charts = charts or []
        for i, c in enumerate(charts):
            if not isinstance(c, dict) or c.get("kind") not in (
                "line",
                "bar",
                "scatter",
            ):
                raise RunnerError(f"charts {i}: kind must be line/bar/scatter")
            for k in ("title", "x", "y"):
                if k not in c:
                    raise RunnerError(f"charts {i}: missing {k!r}")
            if not isinstance(c["title"], str) or not c["title"].strip():
                raise RunnerError(f"charts {i}: title must be a non-empty string")
            x, y = c["x"], c["y"]
            ya = np.asarray(y, float)
            if len(x) != len(ya) or len(x) < 2:
                raise RunnerError(
                    f"charts {i}: x and y must be equal-length arrays of >= 2 points"
                )
            if not np.all(np.isfinite(ya)):
                raise RunnerError(f"charts {i}: y must be finite numbers")
            if c["kind"] in ("line", "scatter"):
                xa = np.asarray(x, float)
                if len(xa) != len(ya) or not np.all(np.isfinite(xa)):
                    raise RunnerError(f"charts {i}: x must be finite numbers")
        if pcb_path is not None and not isinstance(pcb_path, str):
            raise RunnerError("pcb_path must be a string path or None")
        if field_dirs is not None and (
            not isinstance(field_dirs, list)
            or not all(isinstance(d, str) for d in field_dirs)
        ):
            raise RunnerError("field_dirs must be a list of string paths or None")
        if conclusion is not None and (
            not isinstance(conclusion, str) or not conclusion.strip()
        ):
            raise RunnerError("conclusion must be a non-empty string")

        degraded: list[str] = []
        chart_imgs = []
        for c in charts:
            try:
                chart_imgs.append((self._design_html_chart_png(c), c["title"]))
            except Exception:  # noqa: BLE001 - render failures degrade, never break the page
                degraded.append(f"chart:{c['title']}")
        pcb_img = None
        if pcb_path is not None:
            try:
                pcb_img = self._design_html_pcb_png(pcb_path)
            except Exception:  # noqa: BLE001
                degraded.append("pcb")
        field_imgs = []
        for d in field_dirs or []:
            try:
                field_imgs.append(self._design_html_field_png(d))
            except Exception:  # noqa: BLE001
                degraded.append("fields")

        html = self._design_html_build(
            title, sections, conclusion, chart_imgs, pcb_img, field_imgs
        )
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        dest = _safe_dest(out, "demo.html")
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp = Path(td) / "demo.html"
            tmp.write_text(html, encoding="utf-8")
            os.replace(tmp, dest)
        return {
            "ok": True,
            "path": str(dest),
            "n_sections": len(sections),
            "n_rows": sum(len(s["rows"]) for s in sections),
            "n_charts": len(chart_imgs),
            "images": {"pcb": pcb_img is not None, "fields": len(field_imgs)},
            "degraded": degraded,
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
        from lepy.magnetics.cores import PQCore

        if not _re.fullmatch(r"[A-Za-z0-9_-]+", core):
            raise RunnerError(
                f"core name {core!r} must be a plain name ([A-Za-z0-9_-]+) - use e.g. 'pq40_40_tdk'"
            )
        base = self.kb / "components" / "magnetics" / "cores" / "pq"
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


def build_server(kb: Path, audit: AuditLog | None = None) -> Any:
    try:
        from mcp.server.mcpserver import MCPServer as ServerClass
    except ImportError:
        from mcp.server.fastmcp import FastMCP as ServerClass

    server = ServerClass("power-electronics-mcp")
    t = Tools(kb, audit=audit)

    def tool(fn: Any) -> Any:
        import functools as _ft

        @_ft.wraps(fn)
        def wrapped(*a, **k):
            try:
                return fn(*a, **k)
            except ImportError as e:
                return {"ok": False, "error": _missing_extra_message(fn.__name__, e)}

        server.add_tool(wrapped)
        return wrapped

    @tool
    def core_loss(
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

    @tool
    def material_lookup(material: str) -> dict[str, Any]:
        """Bundled ferrite material metadata (manufacturer, composition, source). Use to confirm a material name
        exists and which manufacturer/datasheet it comes from before running core_loss."""
        try:
            return t.material_lookup(material)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def dab_operating_point(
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

    @tool
    def heatsink_sizing(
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

    @tool
    def switch_loss(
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

    @tool
    def dab_phi_solve(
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

    @tool
    def dab_design_space(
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

    @tool
    def dab_l1_table(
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

    @tool
    def vischeck(
        kind: str,
        target: str | None = None,
        boxes: dict | None = None,
        container: dict | list | None = None,
        tol: float | None = None,
        expect_cell_types: list[str] | None = None,
        expect_volume: float | dict | None = None,
        volume_rtol: float | None = None,
        expect_genus: int | dict | None = None,
        allow: list[str] | None = None,
    ) -> dict[str, Any]:
        """Text checks of generated artifacts via lepy.vischeck - answer overlaps / cut off /
        collisions / missing / scale? as text instead of looking at pictures.

        kind 'boxes': boxes {name: (x0,y0,z0,x1,y1,z1)} inside a container (one box or {name: box})
        - pure numpy, GEOM-ENVELOPE findings. kind 'report': target = markdown file path
        (REP-PLACEHOLDER, REP-LIST-NOBLANK, raw math...). kind 'mesh': target = a vtu/vtk mesh with
        optional expect_cell_types / expect_volume / volume_rtol / expect_genus (needs pyvista,
        else degrades). kind 'atlas' needs playwright - degrades with a clear error when the dep is
        missing, never a fake pass. Returns {ok, passed, result, findings: [{rule_id, level, msg,
        where}], stats}; 'allow' tolerates listed rule ids."""
        try:
            return t.vischeck(
                kind,
                target,
                boxes,
                container,
                tol,
                expect_cell_types,
                expect_volume,
                volume_rtol,
                expect_genus,
                allow,
            )
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def viz_publish(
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

    @tool
    def gatedrive_victim(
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

    @tool
    def thermal_electrothermal(
        r_th_kw: dict,
        p_fixed_w: dict,
        k_per_k: dict,
        t_ref_c: dict,
        t_amb_c: float,
        t0_c: dict,
        tol: float = 0.2,
        max_pass: int = 20,
        relax: float = 1.0,
        t_abort_c: float = 400.0,
    ) -> dict[str, Any]:
        """Electro-thermal fixed point via lepy.thermal.electrothermal.loop (cell-thermal stage 5).

        Per-node model: T = t_amb_c + r_th_kw*P and P = p_fixed_w + k_per_k*(T - t_ref_c) - the
        linear T-dependent loss captures SiC R_DS(on) rising with temperature. t0_c: starting
        temperatures; tol/max_pass/relax control the successive-substitution convergence. Thermal
        RUN-AWAY is a RESULT (converged False with a reason), never an error. Returns converged,
        reason, final T and P per node, and pass count."""
        try:
            return t.thermal_electrothermal(
                r_th_kw,
                p_fixed_w,
                k_per_k,
                t_ref_c,
                t_amb_c,
                t0_c,
                tol,
                max_pass,
                relax,
                t_abort_c,
            )
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def magnetics_planar(row: dict) -> dict[str, Any]:
        """Planar transformer geometry from a sweep row via lepy.magnetics.planar .

        row: {Lp (layer pairs), G (interleaving 1/2/2*Lp-1), Np (primary turns), tcu (m),
        d_ins (m, optional), weff, c, dd (m), N (total turns)}. Returns the layer sequence,
        per-layer stack, core Ae and the module bounding box - the geometry for CAD/LE-Atlas."""
        try:
            return t.magnetics_planar(row)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def datasheet_curves(svg_path: str) -> dict[str, Any]:
        """Digitise curves from a datasheet SVG via lepy.datasheet.svgcurves .

        svg_path: the caller's .svg file (strokes with fill=none + stroke-width are read). Returns
        the digitised strokes (points in page coords) + attributes, ready to map to physical axes
        (log_axis on f, linear on B) and feed core_loss curve data."""
        try:
            return t.datasheet_curves(svg_path)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def layout_drc(
        placed_parts: list[dict],
        board: list | tuple,
        clearance_mm: float = 0.05,
        edge_part_min_mm: float = 0.5,
    ) -> dict[str, Any]:
        """Layout design-rule check via lepy.layout.drc .

        placed_parts: [{key/label, x0, y0, z0, x1, y1, z1}] mm (3D axis-aligned boxes); board:
        (bx0, bx1, by0, by1) mm outline. Checks DRC-4:COLLISION (3D body overlaps beyond
        clearance_mm) and DRC-4:EDGE (parts within edge_part_min_mm of the board edge). Returns
        violations with rule ids; a clean layout passes. Pure Python."""
        try:
            return t.layout_drc(placed_parts, board, clearance_mm, edge_part_min_mm)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def magnetics_bias_loss(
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
        """Bias-aware ferrite core loss via lepy.magnetics.magnet_model .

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

    @tool
    def magnetics_foil_loss(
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
        """Foil/parallel-layer AC resistance via lepy.magnetics.parallel_layers .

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

    @tool
    def thermal_spreading(
        a_m: float,
        b_m: float,
        h_bottom: float,
        stack: list[dict],
        sources: list[dict],
        targets: list[dict] | None = None,
        nterms: int = 200,
        converged: bool = True,
        rtol: float = 1e-3,
        via_k: dict | None = None,
    ) -> dict[str, Any]:
        """Layered-plate spreading resistance via lepy.thermal.spreading .

        a_m/b_m plate size (m); h_bottom bottom film coefficient (W/(m2 K), > 0). stack top -> bottom:
        {kind: layer, t_m, k, k_xy?}, {kind: contact, r_m2k_w}, {kind: solder, t_m?, void?},
        {kind: tim, blt_m, k, r_contact_m2k_w?}, {kind: pcb, t_m, cu_fraction?, via?{pitch, d_drill,
        t_plate}, k_board?, k_board_xy?}. sources/targets [{xc, yc, c, d}] (m) must lie inside the
        plate, targets default = sources. Returns the R matrix (K/W), the single-source R_1d/R_s
        breakdown (sums exactly to the self resistance), the via-field effective k on a via_k query,
        and the convergence status. converged: term-doubling until relative change < rtol."""
        try:
            return t.thermal_spreading(
                a_m,
                b_m,
                h_bottom,
                stack,
                sources,
                targets,
                nterms,
                converged,
                rtol,
                via_k,
            )
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def devices_zvs(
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

    @tool
    def thermal_uncertainty(
        params: list[dict],
        model: str,
        n: int = 1000,
        seed: int = 1,
        q: list | tuple = (5, 50, 95),
        output_name: str = "y",
    ) -> dict[str, Any]:
        """LHS uncertainty propagation via lepy.thermal.uncertainty .

        params: [{name, nominal, dist ('fixed'/'normal'/'lognormal'/'uniform'/'triangular'), spread,
        lo?, hi?}]. model: a LINEAR COMBINATION of the parameter names, e.g. 'x + 10*y' (the lepy
        API needs a Python callable which cannot cross MCP; coefficients and +/- only). Evaluates the
        model over n LHS samples at the given seed and returns the requested percentiles plus a
        one-at-a-time tornado (q=0.05/0.95 points, others at nominal, sorted by |swing|); fixed
        params stay at nominal in the tornado."""
        try:
            return t.thermal_uncertainty(params, model, n, seed, q, output_name)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def layout_creepage(
        mode: str = "ipc2221",
        v_v: float | None = None,
        cls: str = "B1",
        solids: list | None = None,
        layers: dict | None = None,
        outer: list | None = None,
        volts: list | None = None,
        volts_default_v: float | None = None,
        rules: dict | None = None,
    ) -> dict[str, Any]:
        """PCB electrical spacing via lepy.layout.spacing (IPC-2221 Table 6-1, cards layout-creepage).

        mode 'ipc2221': min spacing in mm for peak working voltage v_v (V, abs applied), cls 'B1'
        (only internal conductors implemented). Above 500 V: +0.0025 mm/V. mode 'check': box-geometry
        rule check - solids [{name, x0..z1, net}] mm, layers {name: (z0, z1)}, outer layer names,
        volts [{net_a, net_b, v}] + optional volts_default_v (0 = skip), rules {outer: mm, inner: mm}
        NUMERIC (lepy's callable form is for user-licensed IEC tables and cannot cross MCP). Returns
        violations [{layer, net_a, net_b, gap_mm, required_mm, name_a, name_b}]."""
        try:
            return t.layout_creepage(
                mode, v_v, cls, solids, layers, outer, volts, volts_default_v, rules
            )
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def magnetics_partial_l(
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
        """Exact partial inductances of rectangular bars via lepy.layout.partial (Hoer & Love 1965).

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

    @tool
    def dab_modulation(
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

    @tool
    def capacitance_reference(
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

    @tool
    def core_loss_pwl(
        material: str,
        t_s: list,
        b_s: list,
        t_c: float,
        f_hz: float | None = None,
    ) -> dict[str, Any]:
        """iGSE core loss from an arbitrary piecewise-linear flux waveform via lepy.magnetics.coreloss .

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

    @tool
    def thermal_grid(
        boxes: list,
        domain: list,
        k: dict,
        holes: list | None = None,
        h_max_mm: float = 1.0,
        dz_max_mm: float = 1.0,
        flux: list | None = None,
        source: list | None = None,
        robin: list | None = None,
        probes: list | None = None,
        face_means: list | None = None,
        solve_tol: float = 1e-4,
        maxit: int = 60,
    ) -> dict[str, Any]:
        """2.5D finite-volume thermal network via lepy.thermal.grid .

        COORDINATES IN mm (stackmesh convention - unlike most other tools). boxes [{name, x0..z1,
        nz?}] (several boxes may share a name; nz integer >= 1), domain [X0..Z1] mm, k {name:
        W/(m K) | (kx, ky, kz)} (hole bodies need no k), holes (default ['air'] = removed
        background; [] only when 'air' has a k). BCs: flux [{body, side (xmin..zmax), p_w, name?}]
        - face names globally unique, source [{body, p_w}], robin [{bodies: [names] | '*', sides
        (incl. 'hole'), h scalar or strictly-increasing [[t_c, h]], t_ext_c, name}]. Returns the
        mean surface temperature of every flux face, heat out per robin face (q_w), probe
        temperatures, node count, iterations and the convergence flag (True only on an early
        tolerance exit; == maxit means the full budget was used - lepy does not expose the
        stopping condition). face_means gives lepy's face_mean: surface for flux faces, cell-center
        for robin faces."""
        try:
            return t.thermal_grid(
                boxes,
                domain,
                k,
                holes,
                h_max_mm,
                dz_max_mm,
                flux,
                source,
                robin,
                probes,
                face_means,
                solve_tol,
                maxit,
            )
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def litz_winding_loss(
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

    @tool
    def rac_ladder(
        f_hz: list[float],
        r_ohm: list[float],
        l_target_h: float,
        n_sec: int = 20,
    ) -> dict[str, Any]:
        """Fit R_ac(f) to a passive Foster RL ladder .

        Uses lepy.magnetics.rac_ladder.fit_ladder (NNLS, R_k >= 0, tau log-spaced 1 kHz-200 MHz, 20 sections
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

    @tool
    def thermal_zth(
        t_s: list[float],
        z_kw: list[float],
        n_max: int = 6,
    ) -> dict[str, Any]:
        """Transient thermal impedance Z_th(t): Foster fit + Foster-to-Cauer conversion .

        Fit Z(t) = sum R_i (1 - exp(-t/tau_i)) with up to n_max terms (NNLS + refinement, <= 2 % fit error for
        t >= 1 ms - verified V6.2), then convert to the chainable Cauer ladder (R_k series, C_k to reference).
        The Cauer ladder can be CHAINED (e.g. datasheet Z_jc + cell Z_ca); Foster terms only sum when the
        downstream impedance is ideal (heat sink at fixed T). Feed it a Z_th(t) curve from a measurement, a grid
        step response, or a datasheet. Raises on degenerate input (t <= 0, z <= 0, n_max < 1)."""
        try:
            return t.thermal_zth(list(t_s), list(z_kw), n_max)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def peec_parasitics(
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

    @tool
    def fastcap_capacitance(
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

    @tool
    def fasthenry_parasitics(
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

    @tool
    def elmer_thermal(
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

    @tool
    def elmer_magnetics(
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

    @tool
    def gatedrive_design(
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

    @tool
    def magnetics_cores(
        core: str,
        f_hz: float | None = None,
        b_pk_t: float | None = None,
        material: str = "n97",
        t_c: float = 100.0,
    ) -> dict[str, Any]:
        """Core geometry (PQ) from the bundled data (lepy.magnetics.cores.PQCore.from_yaml).

        Returns the effective parameters (A_e, l_e, V_e, A_min, mass) straight from the KB YAMLs
        (pq40_40_tdk, pq50_50_tdk). When f_hz and b_pk_t are given, also returns core_loss_W =
        P_v(material, f, B, T) * V_e - the lumped estimate: card  warns the
        lumped 'B in the centre leg x V_e' overestimates up to x2.7 vs element-wise FEM for linear
        cores (use that when winding/leakage flux matters). No DC bias. Unknown core names raise."""
        try:
            return t.magnetics_cores(core, f_hz, b_pk_t, material, t_c)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def kicad_planar_winding(
        out_dir: str,
        n_turns: int,
        track_w_mm: float,
        spacing_mm: float,
        inner_r_mm: float,
        outer_r_mm: float,
        copper_um: float = 70.0,
    ) -> dict[str, Any]:
        """Generate a planar-winding PCB via kiutils .

        Writes ONE file, planar_winding.kicad_pcb, into the caller-supplied out_dir (absolute, OUTSIDE the
        knowledge base - refused otherwise; nothing is written anywhere else). A simple spiral of n_turns
        turns (track_w_mm wide, spacing_mm apart, inner/outer radius mm) on F.Cu with a B.Cu return.
        Caveats : KiCad's y axis points DOWN - footprint coordinates taken into a
        right-handed model mirror the part; empty tstamps cause errors (uuids are generated here);
        copper-to-edge rule ~0.25 mm. DRC via kicad-cli runs when it is on PATH (drc.violations),
        otherwise generation-only with an explicit 'kicad-cli not on PATH' note - never a fake DRC pass."""
        try:
            return t.kicad_planar_winding(
                out_dir,
                n_turns,
                track_w_mm,
                spacing_mm,
                inner_r_mm,
                outer_r_mm,
                copper_um,
            )
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def viz_report(
        out_dir: str,
        rows: list[dict],
        columns: list[str],
        title: str,
        sweep_id: str | None = None,
    ) -> dict[str, Any]:
        """Design sweep report via lepy.viz.sweep.write_sweep .

        Give a list of result rows [{col1: v, col2: v, ...}] and the columns to include
        (numeric or string-valued). A column is numeric when EVERY value is a number;
        otherwise the whole column is exported as categorical strings - a mixed 'value'
        column like [3044, "PQ 40/40"] is fine. The tool writes ONE report file into the
        caller-supplied out_dir (absolute, OUTSIDE the knowledge base - refused otherwise;
        nothing is written anywhere else). No simulation happens here - feed it tool
        results (e.g. a frequency sweep of core_loss) to summarize.
        Raises when columns are missing from the rows."""
        try:
            return t.viz_report(out_dir, rows, columns, title, sweep_id)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def design_report(
        out_dir: str,
        title: str,
        sections: list[dict],
        conclusion: str | None = None,
    ) -> dict[str, Any]:
        """Write a human-readable markdown design report into out_dir .

        sections: [{heading, rows: [{key, value, unit}]}] - one ## section per entry, each row a
        table line (Quantity | Value | Unit); conclusion: optional closing paragraph. Writes ONE
        report.md into the caller-supplied out_dir (absolute, OUTSIDE the knowledge base -
        refused otherwise; nothing is written anywhere else, a pre-existing symlink at the path is
        refused). No simulation happens here - feed it tool results. Returns the written path and
        the section/row counts. The report passes the vischeck 'report' checker."""
        try:
            return t.design_report(out_dir, title, sections, conclusion)
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def design_html(
        out_dir: str,
        title: str,
        sections: list[dict],
        charts: list[dict] | None = None,
        pcb_path: str | None = None,
        field_dirs: list[str] | None = None,
        conclusion: str | None = None,
    ) -> dict[str, Any]:
        """Write ONE self-contained interactive demo.html into out_dir (write-gated).

        sections: [{heading, rows: [{key, value, unit}]}] - the per-phase value tables (same shape
        as design_report). charts: [{kind 'line'|'bar'|'scatter', title, x, y, x_label?, y_label?}]
        rendered to inline PNGs. pcb_path: a .kicad_pcb rendered via kicad-cli pcb render.
        field_dirs: elmer_magnetics out_dirs -> |B| field render via pyvista. The page is fully
        self-contained (base64 images, inline CSS/JS, no external assets - works offline). Every
        optional render degrades independently: a failure is reported in 'degraded' and shown as a
        placeholder, never breaks the page. Writes ONLY demo.html into the caller-supplied out_dir
        (absolute, OUTSIDE the knowledge base - refused otherwise, symlink refused)."""
        try:
            return t.design_html(
                out_dir,
                title,
                sections,
                charts,
                pcb_path,
                field_dirs,
                conclusion,
            )
        except RunnerError as e:
            return {"ok": False, "error": str(e)}

    @tool
    def ngspice_dab_sps(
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

    @tool
    def transformer_design(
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

    @tool
    def efficiency_summary(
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

    return server


def serve(kb: Path, audit: AuditLog | None = None) -> None:
    build_server(kb, audit=audit).run()
