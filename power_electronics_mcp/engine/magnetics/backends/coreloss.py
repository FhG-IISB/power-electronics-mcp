"""Core losses (spec stages 1.4 / 2.3): Steinmetz with temperature term + iGSE for piecewise linear flux waveforms.

Pv,sin(f, B̂, T) = k · f^α · B̂^β · (ct0 − ct1·T + ct2·T²)        [W/m³], T in °C
iGSE (Venkatachalam 2002): Pv = (1/T)∫ k_i |dB/dt|^α (ΔB)^(β−α) dt,
   k_i = k / ( (2π)^(α−1) ∫0^2π |cos θ|^α 2^(β−α) dθ ),  ΔB = peak-to-peak.
For piecewise linear B (DAB: rectangular/three-level voltage) closed form: Σ k_i |s_j|^α ΔB^(β−α) Δt_j / T.
"""

from __future__ import annotations

import dataclasses as dc

import numpy as np
import yaml
from scipy.integrate import quad
from scipy.optimize import least_squares

from power_electronics_mcp.modules.common import paths


@dc.dataclass
class Steinmetz:
    material: str
    k: float
    alpha: float
    beta: float
    ct: tuple  # (ct0, ct1, ct2), normalised: factor(T_ref) = 1
    f_range: tuple
    B_range: tuple
    T_range: tuple
    n_points: int

    def pv_sin(self, f, B, T):
        c0, c1, c2 = self.ct
        return self.k * f**self.alpha * B**self.beta * (c0 - c1 * T + c2 * T * T)

    def ki(self):
        a, b = self.alpha, self.beta
        integ = quad(lambda t: abs(np.cos(t)) ** a * 2 ** (b - a), 0, 2 * np.pi)[0]
        return self.k / ((2 * np.pi) ** (a - 1) * integ)

    def pv_pwl(self, t, B, T):
        """iGSE for a piecewise linear flux waveform over one period (t[0]..t[-1]), B in T."""
        c0, c1, c2 = self.ct
        dB = np.max(B) - np.min(B)
        dt = np.diff(t)
        s = np.abs(np.diff(B)) / np.where(dt > 0, dt, np.inf)
        per = t[-1] - t[0]
        return (
            self.ki()
            * np.sum(s**self.alpha * dt)
            * dB ** (self.beta - self.alpha)
            / per
            * (c0 - c1 * T + c2 * T * T)
        )

    def pv_trapezoid(self, f, Bpk, D0, T):
        """Flux from a three-level voltage with zero fraction D0 (share of the period with v=0, total):
        linear ramps ±, plateaus at v=0. Closed-form iGSE."""
        Tp = 1 / f
        tr = Tp * (1 - D0) / 2  # duration per ramp
        ki = self.ki()
        dB = 2 * Bpk
        s = dB / tr
        c0, c1, c2 = self.ct
        return (
            ki
            * (2 * s**self.alpha * tr)
            * dB ** (self.beta - self.alpha)
            * f
            * (c0 - c1 * T + c2 * T * T)
        )


def load_points(material):
    d = yaml.safe_load(open(paths.material(material) / "data.yaml"))
    p = np.array(d.get("pv_points") or [], dtype=float)
    return p, d


def fit(material, fmin=50e3, fmax=600e3, exclude_f=None):
    p, d = load_points(material)
    m = (p[:, 0] >= fmin) & (p[:, 0] <= fmax)
    if exclude_f is not None:
        m &= p[:, 0] != exclude_f
    p = p[m]
    f, B, T, Pv = p.T

    # temperature factor 1 + c2·(T − Tm)² (minimum at Tm) ≙ ct0 − ct1·T + ct2·T²
    def model(x, f, B, T):
        lk, a, b, c2, tm = x
        return np.exp(lk) * f**a * B**b * (1 + c2 * (T - tm) ** 2)

    def res(x):
        return np.log(model(x, f, B, T) / Pv)

    x0 = [np.log(1e-2), 1.4, 2.6, 1e-4, 90.0]
    sol = least_squares(
        res, x0, bounds=([-40, 1.0, 1.8, 0.0, 20.0], [10, 2.5, 3.5, 1e-2, 140.0])
    )
    lk, a, b, c2, tm = sol.x
    ct = (1 + c2 * tm * tm, 2 * c2 * tm, c2)
    return Steinmetz(
        material,
        float(np.exp(lk)),
        float(a),
        float(b),
        tuple(float(c) for c in ct),
        (float(f.min()), float(f.max())),
        (float(B.min()), float(B.max())),
        (float(T.min()), float(T.max())),
        len(p),
    ), p


@dc.dataclass
class BandSteinmetz:
    """Frequency-wise Steinmetz model: at each support frequency f_j: Pv = k_j·B̂^β_j·(1+c2(T−Tm)²);
    between the support points log-log interpolation of k and β, shared temperature term.
    Local α_eff = d ln Pv / d ln f (for iGSE) from the neighbouring support points."""

    material: str
    fj: np.ndarray
    lkj: np.ndarray
    bj: np.ndarray
    c2: float  # here: coefficients a1,a2,a3 of the temperature term exp(a1 u + a2 u² + a3 u³), u = (T−100)/50
    tm: tuple
    B_range: tuple
    T_range: tuple

    def _kb(self, f):
        fa = np.atleast_1d(np.asarray(f, float))
        if np.any(fa < self.fj[0] / 1.1) or np.any(fa > self.fj[-1] * 1.1):
            import warnings

            warnings.warn(
                f"BandSteinmetz {self.material}: f outside data {self.fj[0] / 1e3:.0f}…{self.fj[-1] / 1e3:.0f} kHz — coefficients are HELD "
                f"(not extrapolated); use power_electronics_mcp.modules.magnetics.materials.sources('{self.material}') for better data",
                stacklevel=2,
            )
        lf = np.log(np.clip(f, self.fj[0], self.fj[-1]))
        return np.interp(lf, np.log(self.fj), self.lkj), np.interp(
            lf, np.log(self.fj), self.bj
        )

    def tfac(self, T):
        u = (np.asarray(T, float) - 100.0) / 50.0
        a1, a2, a3 = self.tm
        return np.exp(a1 * u + a2 * u * u + a3 * u**3)

    def pv_sin(self, f, B, T):
        lk, b = self._kb(f)
        pv = np.exp(lk) * np.asarray(B) ** b * self.tfac(T)
        # extrapolation beyond the support points with the local α
        f = np.asarray(f, float)
        a_lo, a_hi = (
            self.alpha_eff(self.fj[0] * 1.01, B),
            self.alpha_eff(self.fj[-1] * 0.99, B),
        )
        pv = np.where(f < self.fj[0], pv * (f / self.fj[0]) ** a_lo, pv)
        pv = np.where(f > self.fj[-1], pv * (f / self.fj[-1]) ** a_hi, pv)
        return pv

    def alpha_eff(self, f, B):
        e = 1.05
        f1, f2 = f / e, f * e
        lk1, b1 = self._kb(f1)
        lk2, b2 = self._kb(f2)
        return ((lk2 + b2 * np.log(B)) - (lk1 + b1 * np.log(B))) / np.log(f2 / f1) + 0.0

    def pv_trapezoid(self, f, Bpk, D0, T):
        """iGSE for three-level flux (ramps + plateaus), locally linearised Steinmetz at the ramp's f_eq:
        Pv = Pv,sin(f_eq, B̂, T)·(f/f_eq)·η_iGSE  with f_eq = f/(1−D0) (ramp duration ≙ half-period of a sine at frequency f_eq)
        and η_iGSE = ratio iGSE(triangle)/iGSE(sine) at the same frequency (α-dependent)."""
        D0 = np.clip(D0, 0.0, 0.95)
        feq = f / (1 - D0)
        a = float(np.mean(np.atleast_1d(self.alpha_eff(feq, Bpk))))
        a = min(max(a, 1.0), 2.5)
        lk, b = self._kb(feq)
        integ = quad(lambda t: abs(np.cos(t)) ** a, 0, 2 * np.pi)[0]
        # triangle at frequency feq against a sine of the same frequency and amplitude (iGSE): (2/π)^? closed form:
        tri_over_sin = (2 * np.pi) ** a * (2 / np.pi) ** a * 2 / integ * (1 / 2) ** (
            a - 1
        ) * 0 + (4**a * 2 / (2 * np.pi)) / (
            (2 * np.pi) ** (a - 1) * integ / (2 * np.pi) ** 0
        ) * (2 * np.pi) ** (a - 1) / (2 * np.pi) ** (a - 1)
        # clean: iGSE-Pv(triangle,feq) / iGSE-Pv(sine,feq) = [2·(2B̂·2feq)^α·(1/(2feq))·feq] / [ (1/T)∫|dB/dt|^α dt ]_sin
        #         = 2·(4 B̂ feq)^α /(2) / ( (2π feq B̂)^α · integ/(2π) )
        tri_over_sin = (4.0**a) / ((2 * np.pi) ** a * integ / (2 * np.pi))
        return self.pv_sin(feq, Bpk, T) * tri_over_sin * (1 - D0)


def fit_band(
    material, fmin=50e3, fmax=1.1e6, Bmin=0.025, Tmin=40.0, Tmax=120.0, exclude_f=None
):
    p, d = load_points(material)
    m = (
        (p[:, 0] >= fmin)
        & (p[:, 0] <= fmax)
        & (p[:, 1] >= Bmin)
        & (p[:, 2] >= Tmin)
        & (p[:, 2] <= Tmax)
    )
    if exclude_f is not None:
        m &= p[:, 0] != exclude_f
    p = p[m]
    f, B, T, Pv = p.T
    fj = np.unique(f)
    J = len(fj)

    def unpack(x):
        return x[:J], x[J : 2 * J], x[2 * J : 2 * J + 3]

    u = (T - 100.0) / 50.0

    def res(x):
        lk, bb, a = unpack(x)
        idx = np.searchsorted(fj, f)
        return np.log(
            np.exp(lk[idx])
            * B ** bb[idx]
            * np.exp(a[0] * u + a[1] * u * u + a[2] * u**3)
            / Pv
        )

    x0 = np.r_[[np.log(np.median(Pv))] * J, [2.6] * J, 0.0, 0.5, 0.0]
    lb = np.r_[[-50] * J, [1.5] * J, -5, -5, -5]
    ub = np.r_[[60] * J, [3.8] * J, 5, 5, 5]
    sol = least_squares(res, x0, bounds=(lb, ub))
    lk, bb, a = unpack(sol.x)
    return BandSteinmetz(
        material,
        fj,
        lk,
        bb,
        0.0,
        tuple(float(v) for v in a),
        (float(B.min()), float(B.max())),
        (float(T.min()), float(T.max())),
    ), p
