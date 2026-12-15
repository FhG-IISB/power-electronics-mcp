"""Fast model of the OFF device's gate during a partner edge (parasitic turn-on / negative undershoot) — gate-drive P5.

Purpose: v_GS(t) of the switched-off transistor ("victim") for an imposed v_DS(t) and i_D(t) of its own drain (piecewise linear),
         with nonlinear C_GD(v_DG), C_GS, R_G,int, external R_G,off + driver sink, gate-loop L, common-source L inside the gate loop
         (0 = Kelvin source), V_GS,off, optional Miller clamp (latched in the off state, with current limit) and optional RC
         coupling capacitor (CoolGaN GIT drive: C_C ∥ R_SS in series).
Equations (states v_gs, i_g, v_c):
    (C_GS + C_GD(v_ds − v_gs))·dv_gs/dt = i_g + C_GD·dv_ds/dt
    (L_G + L_cs)·di_g/dt = V_off − v_x(i_g) − v_c − R_gint·i_g − v_gs − L_cs·di_d/dt
    C_C·dv_c/dt = i_g − v_c/R_SS                                   (only with RC coupling)
    v_x(i_g): voltage across the driver side (R_off ∥ clamp with current limit), i_g > 0 flows INTO the gate.
Sign of i_d: drain → source through the device (positive = forward). The victim freewheeling in its diode carries i_d < 0.
Limits: no channel current (valid while v_gs < V_th — that is the acceptance region), gate diode only as optional piecewise-linear
        clamp (`diode`, GaN GIT: ~3.0 V/10 Ω forward, ~−11 V/65 Ω reverse from DS diagrams 11/12), driver sink ideal resistor (no current limit), v_ds/i_d imposed (no feedback of the victim on the edge).
Verified: stage 0 of 2026-11_gate-drive (analytic.py closed forms + ngspice, verification/V0_*.md).
Units SI. Origin: 2026-11_gate-drive stage 0/2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class PWL:
    """Piecewise-linear waveform (t, y); derivative piecewise constant."""
    t: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.y = np.asarray(self.y, float)

    def __call__(self, t):
        return np.interp(t, self.t, self.y)

    def d(self, t):
        k = np.searchsorted(self.t, t, side="right") - 1
        if k < 0 or k >= len(self.t) - 1:
            return 0.0
        return (self.y[k + 1] - self.y[k]) / (self.t[k + 1] - self.t[k])

    @property
    def breaks(self):
        return self.t


def ramp(y0, y1, slope, t0=0.0, t_end=None):
    """PWL from y0 to y1 with |slope| starting at t0, flat until t_end."""
    T = abs(y1 - y0) / abs(slope)
    t_end = t0 + 5 * T if t_end is None else t_end
    return PWL([0.0, t0, t0 + T, max(t_end, t0 + T)], [y0, y0, y1, y1])


@dataclass
class GateLoop:
    C_gs: float                                   # F (internal gate–source)
    C_gd: float | Callable[[float], float]        # F or C_GD(v_DG) (≈ C_rss(v_DS))
    R_gint: float = 0.0                           # Ω internal gate resistance
    R_off: float = 1.0                            # Ω external R_G,off + driver sink output resistance
    L_g: float = 0.0                              # H gate-loop inductance (trace + package gate/Kelvin)
    L_cs: float = 0.0                             # H common-source inductance in the gate loop (0 = Kelvin source)
    V_off: float = 0.0                            # V driver low level (relative to the driver reference)
    R_clamp: float | None = None                  # Ω Miller clamp on-resistance (None = no clamp)
    I_clamp: float = np.inf                       # A clamp current limit
    C_c: float | None = None                      # F RC coupling capacitor (GaN GIT drive) — None = direct
    R_ss: float = np.inf                          # Ω resistor across C_c
    v_c0: float = 0.0                             # V initial C_c voltage (driver side + → gate side −)
    diode: tuple | None = None                    # GaN GIT gate diode (V_F, R_F, V_R, R_R): i = (v−V_F)/R_F above V_F, (v−V_R)/R_R below V_R

    def i_diode(self, v):
        if self.diode is None:
            return 0.0
        vf, rf, vr, rr = self.diode
        return (v - vf) / rf if v > vf else ((v - vr) / rr if v < vr else 0.0)

    def cgd(self, v_dg):
        return self.C_gd(v_dg) if callable(self.C_gd) else self.C_gd

    def v_x(self, i):
        """Driver-side drop for loop current i (R_off ∥ limited clamp)."""
        if self.R_clamp is None:
            return i * self.R_off
        rp = self.R_off * self.R_clamp / (self.R_off + self.R_clamp)
        v = i * rp
        if abs(v / self.R_clamp) <= self.I_clamp:
            return v
        return (i - np.sign(i) * self.I_clamp) * self.R_off


@dataclass
class Result:
    t: np.ndarray
    v_gs: np.ndarray          # internal gate–source voltage (channel-relevant)
    i_g: np.ndarray
    v_pin: np.ndarray         # gate pin voltage vs driver reference
    extra: dict = field(default_factory=dict)

    @property
    def peak(self):
        return float(self.v_gs.max())

    @property
    def valley(self):
        return float(self.v_gs.min())


def simulate(g: GateLoop, v_ds: PWL, i_d: PWL | None = None, t_end=None, v_gs0=None, max_step=None, rtol=1e-8, atol=None,
             n_out=4000, i_g0=0.0, t0=0.0) -> Result:
    """Integrate the victim gate loop from t0. Initial state: v_gs = V_off − v_c0 (settled) unless v_gs0, i_g = i_g0.
    Measured waveforms (> 200 breakpoints) are integrated in one span with max_step = smallest sample spacing."""
    if i_d is None:
        i_d = PWL([0.0, 1.0], [0.0, 0.0])
    L = g.L_g + g.L_cs
    use_c = g.C_c is not None
    v0 = (g.V_off - g.v_c0) if v_gs0 is None else v_gs0
    breaks = np.unique(np.concatenate([v_ds.breaks, i_d.breaks]))
    t_end = float(breaks[-1]) if t_end is None else t_end
    breaks = breaks[(breaks > t0) & (breaks < t_end)]
    if len(breaks) > 200:
        max_step = max_step or float(np.min(np.diff(np.unique(np.concatenate([v_ds.breaks, i_d.breaks])))) )
        breaks = np.array([])

    def rhs(t, x):
        v_gs, i_g = x[0], x[1]
        v_c = x[2] if use_c else 0.0
        dvds = v_ds.d(t)
        cgd = g.cgd(v_ds(t) - v_gs)
        dv = (i_g + cgd * dvds - g.i_diode(v_gs)) / (g.C_gs + cgd)
        if L > 0:
            di = (g.V_off - g.v_x(i_g) - v_c - g.R_gint * i_g - v_gs - g.L_cs * i_d.d(t)) / L
        else:
            di = 0.0
        out = [dv, di]
        if use_c:
            out.append((i_g - v_c / g.R_ss) / g.C_c)
        return out

    if L == 0:
        # algebraic loop current: i_g = (V_off − v_c − v_gs)/(R_ext + R_gint) — solve as 1st-order system in v_gs (and v_c)
        if g.R_clamp is not None and np.isfinite(g.I_clamp):
            raise ValueError("L_g + L_cs = 0 with a current-limited clamp: give a small gate-loop L")
        R_ext = g.R_off if g.R_clamp is None else g.R_off * g.R_clamp / (g.R_off + g.R_clamp)
        R = R_ext + g.R_gint

        def rhs(t, x):  # noqa: F811
            v_gs = x[0]
            v_c = x[1] if use_c else 0.0
            i_g = (g.V_off - v_c - v_gs) / R
            cgd = g.cgd(v_ds(t) - v_gs)
            out = [(i_g + cgd * v_ds.d(t) - g.i_diode(v_gs)) / (g.C_gs + cgd)]
            if use_c:
                out.append((i_g - v_c / g.R_ss) / g.C_c)
            return out
        x0 = [v0] + ([g.v_c0] if use_c else [])
    else:
        x0 = [v0, i_g0] + ([g.v_c0] if use_c else [])

    seg = np.concatenate([[t0], breaks, [t_end]])
    ts, xs = [], []
    x = np.array(x0, float)
    atol = atol if atol is not None else np.array([1e-9] * len(x0)) if L == 0 else np.array([1e-9, 1e-9] + ([1e-9] if use_c else []))
    for a, b in zip(seg[:-1], seg[1:]):
        if b <= a:
            continue
        n = max(int(n_out * (b - a) / (t_end - t0)), 20)
        te = np.linspace(a, b, n)
        sol = solve_ivp(rhs, (a, b), x, method="LSODA", t_eval=te, rtol=rtol, atol=atol,
                        max_step=max_step if max_step else (b - a) / 50)
        if not sol.success:
            raise RuntimeError(sol.message)
        ts.append(sol.t)
        xs.append(sol.y)
        x = sol.y[:, -1]
    t = np.concatenate(ts)
    X = np.concatenate(xs, axis=1)
    v_gs = X[0]
    if L == 0:
        v_c = X[1] if use_c else np.zeros_like(t)
        R_ext = g.R_off if g.R_clamp is None else g.R_off * g.R_clamp / (g.R_off + g.R_clamp)
        i_g = (g.V_off - v_c - v_gs) / (R_ext + g.R_gint)
    else:
        i_g = X[1]
        v_c = X[2] if use_c else np.zeros_like(t)
    v_pin = v_gs + g.R_gint * i_g
    return Result(t, v_gs, i_g, v_pin, {"v_c": v_c})
