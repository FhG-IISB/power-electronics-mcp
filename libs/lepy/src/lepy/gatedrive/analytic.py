"""Closed-form references for gate-loop coupling (gate-drive P5, stage 0; independent of the ODE model in victim.py).

Purpose: exact solutions of the LINEAR gate-loop cases used to verify lepy.gatedrive.victim and ngspice netlists:
  rc_step         RC gate loop, driver step                         v = V(1 − e^(−t/RC))
  divider         capacitive divider for an instantaneous Δv_DS    Δv_GS = C_GD/(C_GD+C_GS)·Δv_DS
  miller_ramp     dv/dt ramp S for T through R (no L)               v = R·C_GD·S·(1 − e^(−t/τ)), τ = R·(C_GD+C_GS); decay after T
  rlc_ramp        same with gate-loop L (2nd order)                 LC v'' + RC v' + v = R·C_GD·S
  cs_step         common-source L, constant di/dt D for T           LC v'' + RC v' + v = −L_cs·D,  L = L_G + L_cs
  cm_ramp         common-mode current of a series C–R–L driven by a voltage ramp S:  LC i'' + RC i' + i = C·S
All second-order cases use `second_order` (characteristic roots, complex arithmetic; not valid exactly at critical damping).
Units SI. Origin: 2026-11_gate-drive stage 0.
"""
from __future__ import annotations

import numpy as np


def rc_step(t, V, R, C):
    t = np.asarray(t, float)
    return V * (1.0 - np.exp(-np.clip(t, 0, None) / (R * C)))


def divider(C_gd, C_gs, dV):
    return C_gd / (C_gd + C_gs) * dV


def second_order(t, a, b, F, x0=0.0, dx0=0.0):
    """x(t) for a·x'' + b·x' + x = F (F constant), x(0)=x0, x'(0)=dx0. a = 0 → first order (dx0 ignored)."""
    t = np.asarray(t, float)
    if a == 0.0:
        return F + (x0 - F) * np.exp(-t / b)
    disc = complex(b * b - 4 * a)
    s1 = (-b + np.sqrt(disc)) / (2 * a)
    s2 = (-b - np.sqrt(disc)) / (2 * a)
    if abs(s1 - s2) < 1e-9 * abs(s1):
        raise ValueError("critical damping: perturb a or b")
    y0, dy0 = x0 - F, dx0
    c1 = (dy0 - s2 * y0) / (s1 - s2)
    c2 = y0 - c1
    return F + np.real(c1 * np.exp(s1 * t) + c2 * np.exp(s2 * t))


def _d_second_order(t, a, b, F, x0, dx0):
    """Derivative x'(t) of second_order (for continuing piecewise solutions)."""
    t = np.asarray(t, float)
    if a == 0.0:
        return -(x0 - F) / b * np.exp(-t / b)
    disc = complex(b * b - 4 * a)
    s1 = (-b + np.sqrt(disc)) / (2 * a)
    s2 = (-b - np.sqrt(disc)) / (2 * a)
    y0, dy0 = x0 - F, dx0
    c1 = (dy0 - s2 * y0) / (s1 - s2)
    c2 = y0 - c1
    return np.real(c1 * s1 * np.exp(s1 * t) + c2 * s2 * np.exp(s2 * t))


def _piecewise(t, a, b, F_during, x0, dx0, T, dx_jump_end=0.0):
    """Forcing F_during for 0 ≤ t ≤ T, 0 afterwards; x' jumps by dx_jump_end at T (source current switched off)."""
    t = np.asarray(t, float)
    out = np.empty_like(t)
    m = t <= T
    out[m] = second_order(t[m], a, b, F_during, x0, dx0)
    xT = float(second_order(T, a, b, F_during, x0, dx0))
    dxT = float(_d_second_order(T, a, b, F_during, x0, dx0)) + dx_jump_end
    out[~m] = second_order(t[~m] - T, a, b, 0.0, xT, dxT)
    return out


def miller_ramp(t, R, C_gd, C_gs, S, T):
    """v_GS(t) for a v_DS ramp of slope S during [0, T], gate loop R only (L = 0), constant C. Decays after T."""
    tau = R * (C_gd + C_gs)
    return _piecewise(t, 0.0, tau, R * C_gd * S, 0.0, 0.0, T)


def rlc_ramp(t, R, L, C_gd, C_gs, S, T):
    """v_GS(t) with gate-loop L: C=C_gd+C_gs; LC v'' + RC v' + v = R·C_gd·S during the ramp.
    Initial v'(0) = C_gd·S/C (injected current charges C while the inductor current is 0); at T the injection stops → v' jumps by −C_gd·S/C."""
    C = C_gd + C_gs
    return _piecewise(t, L * C, R * C, R * C_gd * S, 0.0, C_gd * S / C, T, dx_jump_end=-C_gd * S / C)


def cs_step(t, R, L_g, L_cs, C, D, T):
    """v_GS(t) for a common-source inductance L_cs inside the gate loop and drain di/dt = D during [0, T] (C = C_iss, no dv/dt)."""
    L = L_g + L_cs
    return _piecewise(t, L * C, R * C, -L_cs * D, 0.0, 0.0, T)


def cm_ramp(t, C, R, L, S, T):
    """Current i(t) of a series C–R–L branch (C = barrier capacitance) driven by a voltage ramp of slope S during [0, T]."""
    return _piecewise(t, L * C, R * C, C * S, 0.0, 0.0, T)


def cm_ground_bounce(t, C, R, L, S, T):
    """Voltage across the R–L ground return (R·i + L·di/dt) for cm_ramp."""
    t = np.asarray(t, float)
    a, b = L * C, R * C
    i = cm_ramp(t, C, R, L, S, T)
    m = t <= T
    di = np.empty_like(t)
    di[m] = _d_second_order(t[m], a, b, C * S, 0.0, 0.0)
    iT = float(second_order(T, a, b, C * S, 0.0, 0.0))
    diT = float(_d_second_order(T, a, b, C * S, 0.0, 0.0))
    di[~m] = _d_second_order(t[~m] - T, a, b, 0.0, iT, diT)
    return R * i + L * di
