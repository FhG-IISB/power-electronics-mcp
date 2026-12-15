"""R_ac(f) as a Foster RL ladder for SPICE (from 2026-11_potcore-loss, D-004/Stufe 4).

Z(jω) = R0 + jω L_main + Σ_k (R_k · jω L_k)/(R_k + jω L_k),  L_k = τ_k R_k.
Re Z is linear in R_k for fixed log-spaced τ_k → NNLS fit with R_k ≥ 0 (passive by construction).
Low-frequency inductance is L_main + Σ L_k → L_main = L_target − Σ L_k.
Netlist: per section 'Rk a b R' ∥ 'Lk a b L ic=I0' — set the initial current on EVERY L_k (else the DC flows through R_k at t=0).
Losses in a transient: Σ (Δv_k)²/R_k + R0 i² (NOT mean(v·i): stored-energy drift of 1 mA/period ≈ L·I·δ·f ≈ 0.25 W).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls


@dataclass
class Ladder:
    R0: float
    Rk: np.ndarray
    tau: np.ndarray
    L_main: float

    @property
    def Lk(self):
        return self.tau * self.Rk

    def Z(self, f):
        w = 2 * np.pi * np.asarray(f, float)[:, None]
        on = self.Rk > 0
        Rk, Lk = self.Rk[on], self.Lk[on]
        sec = (Rk * 1j * w * Lk) / (Rk + 1j * w * Lk)
        return self.R0 + 1j * w[:, 0] * self.L_main + sec.sum(axis=1)

    def R(self, f):
        return np.real(self.Z(f))

    def L(self, f):
        return np.imag(self.Z(f)) / (2 * np.pi * np.asarray(f, float))


def fit_ladder(f, R, R0, L_target, n_sec=8, f_lo=None, f_hi=None, rel=True):
    """Fit Re Z(f) to R(f) (R includes R0). Relative least squares (weights 1/R) → uniform relative accuracy."""
    f = np.asarray(f, float); R = np.asarray(R, float)
    f_lo = f_lo or f.min() / 3; f_hi = f_hi or f.max() * 3
    tau = 1 / (2 * np.pi * np.geomspace(f_lo, f_hi, n_sec))
    w = 2 * np.pi * f
    A = (w[:, None] * tau) ** 2 / (1 + (w[:, None] * tau) ** 2)
    y = R - R0
    W = 1 / R if rel else np.ones_like(R)
    Rk, _ = nnls(A * W[:, None], y * W)
    lad = Ladder(R0, Rk, tau, 0.0)
    lad.L_main = L_target - lad.Lk.sum()
    return lad
