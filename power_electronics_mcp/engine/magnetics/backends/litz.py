"""Round-wire and litz-wire AC resistance (exact Bessel solutions, orthogonality of skin and proximity).

Conventions: phasor amplitudes are PEAK values; time-averaged power P = ½ R Î².
k = (1 − j)/δ, δ = √(2/(ω μ0 σ)).
- Skin, per unit length (Ramo/Whinnery):     Z' = k/(2π a σ) · J0(ka)/J1(ka)              → R'_skin = Re Z'
- Proximity in a uniform transverse field Ĥ (per unit length, time average):
      P'_prox = −(2π/σ) · Ĥ² · Re{ ka · J1(ka)/J0(ka) }   =: G(f) · Ĥ²
  low-frequency limit G → (π/8) σ ω² μ0² a⁴.
Litz (n strands, radius a_s, bundle cross-section A_b, field Ĥ(r) at 1 A from a magnetostatic FEM with
homogenised winding current — includes the bundle-internal field):
      R_skin,ideal = l/n · R'_skin(a_s)
      R_prox       = 2 · (n/A_b) · G_s(f) · ∫_winding |Ĥ/Î|² dV          (P = ½ R Î²)
Real litz after Albach: R_skin,real = λ_s·R_skin,ideal + (1−λ_s)·R_skin,solid(a_b, σ_eff),
      solid conductor with the bundle cross-section A_b and σ_eff = σ·A_Cu/A_b (same R_DC); proximity as ideal litz.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jv

MU0 = 4e-7 * np.pi
SIGMA_CU_100C = 1 / (1.72e-8 * (1 + 0.00393 * 80))  # S/m at 100 °C


def delta(f, sigma=SIGMA_CU_100C, mu=MU0):
    return np.sqrt(2 / (2 * np.pi * np.asarray(f, float) * mu * sigma))


def _ka(a, f, sigma, mu=MU0):
    return (1 - 1j) / delta(f, sigma, mu) * a


def r_skin_per_m(a, f, sigma=SIGMA_CU_100C):
    """AC resistance per metre of a single round wire carrying its own current (skin effect only)."""
    f = np.atleast_1d(np.asarray(f, float))
    out = np.empty_like(f)
    for i, fi in enumerate(f):
        if fi <= 0:
            out[i] = 1 / (sigma * np.pi * a * a)
            continue
        x = _ka(a, fi, sigma)
        if abs(x) < 1e-3:
            out[i] = 1 / (sigma * np.pi * a * a)
            continue
        if abs(x) > 600:  # asymptotic: R' = 1/(2π a σ δ)·(1 + ...)
            out[i] = 1 / (2 * np.pi * a * sigma * delta(fi, sigma)) + 1 / (
                4 * np.pi * a * a * sigma
            )
            continue
        out[i] = np.real(x / (2 * np.pi * a * a * sigma) * jv(0, x) / jv(1, x))
    return out


def g_prox(a, f, sigma=SIGMA_CU_100C):
    """P'_prox / Ĥ² [W/m per (A/m)²] for a round wire in a uniform transverse field (time average, peak Ĥ)."""
    f = np.atleast_1d(np.asarray(f, float))
    out = np.empty_like(f)
    for i, fi in enumerate(f):
        if fi <= 0:
            out[i] = 0.0
            continue
        x = _ka(a, fi, sigma)
        if abs(x) < 1e-2:
            w = 2 * np.pi * fi
            out[i] = np.pi / 8 * sigma * w**2 * MU0**2 * a**4
            continue
        if (
            abs(x) > 600
        ):  # J1/J0 → −j·sign… use asymptote: Re{x J1/J0} → −Re{x}·... (thin skin): G → 2π a /(σ δ)
            out[i] = 2 * np.pi * a / (sigma * delta(fi, sigma))
            continue
        out[i] = -2 * np.pi / sigma * np.real(x * jv(1, x) / jv(0, x))
    return out


def _sc(x, f):
    """Scalar frequency in → float out (the Bessel helpers return 1-element arrays)."""
    return float(np.squeeze(x)) if np.ndim(f) == 0 else x


class Litz:
    """n strands of diameter d_s; bundle outer diameter d_b (round bundle)."""

    def __init__(self, n, d_s, d_b, sigma=SIGMA_CU_100C):
        self.n, self.a_s, self.a_b, self.sigma = n, d_s / 2, d_b / 2, sigma
        self.A_cu = n * np.pi * self.a_s**2
        self.A_b = np.pi * self.a_b**2
        self.fill = self.A_cu / self.A_b

    def r_dc_per_m(self):
        return 1 / (self.sigma * self.A_cu)

    def r_skin_ideal_per_m(self, f):
        return _sc(r_skin_per_m(self.a_s, f, self.sigma) / self.n, f)

    def r_skin_solid_eq_per_m(self, f):
        """Albach's reference: solid conductor with the bundle cross-section, σ scaled to equal R_DC."""
        return _sc(r_skin_per_m(self.a_b, f, self.sigma * self.fill), f)

    def r_skin_real_per_m(self, f, lam):
        return lam * self.r_skin_ideal_per_m(f) + (
            1 - lam
        ) * self.r_skin_solid_eq_per_m(f)

    def r_prox(self, f, h2_int):
        """h2_int = ∫_winding |Ĥ/Î|² dV [m³·(A/m)²/A²] from FEM at 1 A with homogenised winding current."""
        return _sc(2 * self.n / self.A_b * g_prox(self.a_s, f, self.sigma) * h2_int, f)
