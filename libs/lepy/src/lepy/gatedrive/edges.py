"""Imposed partner edges seen by the OFF device (victim) of a half-bridge — inputs for lepy.gatedrive.victim.simulate.

Purpose: piecewise-linear v_DS(t) and i_D(t) of the victim for the two hard-switching edges of its partner:
  partner_turn_on  (victim freewheels in its diode/3rd quadrant, partner takes the current):
                   1. di/dt phase: victim i_D from −I to 0 (+ optional reverse-recovery overshoot to +I_rr, triangular, Q_rr)
                   2. dv/dt phase: victim v_DS 0 → V_bus with slope S (Miller injection INTO the gate → positive V_GS)
                   → common-source L pushes the gate NEGATIVE during phase 1 (di_D/dt > 0), Miller positive in phase 2.
  partner_turn_off (victim takes the current back, its v_DS falls):
                   1. dv/dt phase: victim v_DS V_bus → 0 with slope S (Miller → negative V_GS)
                   2. di/dt phase: victim i_D 0 → −I (di_D/dt < 0 → common-source L pushes the gate POSITIVE)
Sign convention: i_D positive drain → source (forward). Units SI. Edges are idealised ramps (no ringing): the ringing of a real
cell is added by the SPICE stage (vendor models) — compare with stage 3 before trusting peaks at very small R.
Origin: 2026-11_gate-drive stage 2.
"""
from __future__ import annotations

import numpy as np

from .victim import PWL


def partner_turn_on(V, I, dvdt, didt, t0=2e-9, Q_rr=0.0, t_after=None, v_start=0.0):
    """v_start: victim v_DS before the edge = −V_SD (3rd quadrant). GaN: V_SD ≈ V_th − V_GS,off + I·R → −6…−9 V with negative
    V_GS,off — the drain swing then starts there and injects the extra Miller charge ∫C_GD dv from −V_SD to 0 (gate-drive D-006)."""
    t1 = t0 + I / didt                     # current reaches 0
    ts, ys_i = [0.0, t0, t1], [-I, -I, 0.0]
    t_v0 = t1
    if Q_rr > 0:                           # triangular recovery: rises with didt to I_rr, then falls during the dv/dt rise
        t_rr1 = np.sqrt(Q_rr / didt)       # rise time such that the rising part carries Q_rr/2 … approx: I_rr = didt·t_rr1, Q = I_rr·t_rr1
        I_rr = didt * t_rr1
        ts += [t1 + t_rr1]; ys_i += [I_rr]
        t_v0 = t1 + t_rr1
        ts += [t_v0 + t_rr1]; ys_i += [0.0]
    t_v1 = t_v0 + (V - v_start) / dvdt
    t_end = t_v1 + (t_after if t_after is not None else max(30e-9, 5 * (t_v1 - t0)))
    ts.append(t_end); ys_i.append(0.0)
    v = PWL([0.0, t_v0, t_v1, t_end], [v_start, v_start, V, V])
    i = PWL(ts, ys_i)
    return v, i


def partner_turn_off(V, I, dvdt, didt, t0=2e-9, t_after=None, v_end=0.0):
    t1 = t0 + (V - v_end) / dvdt
    t2 = t1 + I / didt
    t_end = t2 + (t_after if t_after is not None else max(30e-9, 5 * (t2 - t0)))
    v = PWL([0.0, t0, t1, t_end], [V, V, v_end, v_end])
    i = PWL([0.0, t1, t2, t_end], [0.0, 0.0, -I, -I])
    return v, i


def crss_from_curve(points, floor=None):
    """C_GD(v_DG) from a datasheet C_rss(V_DS) curve [[V, C], …] (log interpolation; v_DG ≈ v_DS for |v_GS| ≪ v_DS; v < 0 → C(0))."""
    p = np.asarray(points, dtype=float)
    lv, lc = p[:, 0], np.log(p[:, 1])

    def c(v):
        return float(np.exp(np.interp(max(v, 0.0), lv, lc)))
    return c
