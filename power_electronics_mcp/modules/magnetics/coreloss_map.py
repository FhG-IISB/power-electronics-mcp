"""Element-wise core loss for linear magnetics: B_e(t) = b_e · i(t).

iGSE (Venkatachalam 2002) for arbitrary periodic waveform B(t):
    Pv = (1/T) ∫ k_i |dB/dt|^α (ΔB)^(β−α) dt,  k_i = k / ((2π)^(α−1) ∫_0^{2π} |cos θ|^α 2^(β−α) dθ)
With B = b·i(t) (single excitation, linear core):
    Pv(b) = |b|^β · k_i · (1/T)∫|di/dt|^α dt · ΔI^(β−α)  =  |b|^β · C[i]
→ the loss-density map is |b_e|^β times one waveform constant; total P = C · Σ |b_e|^β V_e.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares


@dataclass
class LocalSteinmetz:
    """Pv = k f^α B̂^β at fixed temperature (fit around a working frequency)."""

    k: float
    alpha: float
    beta: float
    T_C: float
    f_range: tuple
    B_range: tuple
    rms_log_err: float
    max_rel_err: float

    def pv_sin(self, f, B):
        return (
            self.k
            * np.asarray(f, float) ** self.alpha
            * np.asarray(B, float) ** self.beta
        )

    def ki(self):
        a, b = self.alpha, self.beta
        integ = quad(lambda t: abs(np.cos(t)) ** a * 2 ** (b - a), 0, 2 * np.pi)[0]
        return self.k / ((2 * np.pi) ** (a - 1) * integ)

    def igse(self, t, B):
        """Pv [W/m³] for one period of B(t) (t[0]..t[-1] = one period, samples need not be uniform)."""
        t = np.asarray(t, float)
        B = np.asarray(B, float)
        dt = np.diff(t)
        dB = np.diff(B)
        per = t[-1] - t[0]
        rate = np.abs(dB) / dt
        dBpp = B.max() - B.min()
        return (
            self.ki()
            * np.sum(rate**self.alpha * dt)
            / per
            * dBpp ** (self.beta - self.alpha)
        )

    def waveform_constant(self, t, i):
        """C[i] such that Pv(b) = |b|^β · C for B = b·i(t)."""
        return self.igse(t, i)  # igse is homogeneous of degree β in B


class CurveModel:
    """Pv_sin(f, B̂) by log-log interpolation of datasheet curves at one temperature.
    For each B curve: log Pv interpolated in log f; between B curves: linear in log B;
    outside: extrapolation with the slope of the outermost pair. Local Steinmetz parameters
    α = ∂lnPv/∂ln f, β = ∂lnPv/∂ln B̂ by central differences."""

    def __init__(self, f, B, Pv, T_C=100.0):
        f, B, Pv = map(lambda x: np.asarray(x, float), (f, B, Pv))
        self.T_C = T_C
        self.curves = {}
        for b in np.unique(B):
            m = B == b
            o = np.argsort(f[m])
            self.curves[float(b)] = (np.log(f[m][o]), np.log(Pv[m][o]))
        self.Bs = np.array(sorted(self.curves))

    def _lnpv_at_curve(self, b, lf):
        x, y = self.curves[b]
        if lf < x[0]:
            s = (y[1] - y[0]) / (x[1] - x[0])
            return y[0] + s * (lf - x[0]), False
        if lf > x[-1]:
            s = (y[-1] - y[-2]) / (x[-1] - x[-2])
            return y[-1] + s * (lf - x[-1]), False
        return float(np.interp(lf, x, y)), True

    def ln_pv(self, f, B):
        lf = np.log(f)
        # curves that cover this frequency
        Bs = [b for b in self.Bs if self.curves[b][0][0] <= lf <= self.curves[b][0][-1]]
        lb = np.log(np.asarray(B, float))
        lB = np.log(Bs)
        v = np.array([self._lnpv_at_curve(b, lf)[0] for b in Bs])
        out = np.interp(lb, lB, v)
        lo = lb < lB[0]
        hi = lb > lB[-1]
        out = np.where(lo, v[0] + (v[1] - v[0]) / (lB[1] - lB[0]) * (lb - lB[0]), out)
        out = np.where(
            hi, v[-1] + (v[-1] - v[-2]) / (lB[-1] - lB[-2]) * (lb - lB[-1]), out
        )
        return out

    def pv_sin(self, f, B):
        return np.exp(self.ln_pv(f, B))

    ALPHA = (
        1.0,
        3.0,
    )  # physical ranges for ferrites; outside = extrapolation artefact at curve ends (e.g. α −1.2…−3.9
    BETA = (
        1.5,
        3.5,
    )  # for N97 0.2–0.3 T at 300 kHz, beyond the datasheet curve → element losses overflowed to 1e306)

    def local(self, f, B, h=0.02):
        """Local Steinmetz (k, α, β) at (f, B̂) – arrays over B allowed. α, β are clipped to ALPHA/BETA (extrapolation beyond the
        datasheet curves); the number of clipped points of the last call is in self.n_clipped (check it — warns if > 0)."""
        B = np.asarray(B, float)
        a = (self.ln_pv(f * np.exp(h), B) - self.ln_pv(f * np.exp(-h), B)) / (2 * h)
        b = (self.ln_pv(f, B * np.exp(h)) - self.ln_pv(f, B * np.exp(-h))) / (2 * h)
        bad = (
            (a < self.ALPHA[0])
            | (a > self.ALPHA[1])
            | (b < self.BETA[0])
            | (b > self.BETA[1])
        )
        self.n_clipped = int(np.sum(bad))
        if self.n_clipped:
            import warnings

            warnings.warn(
                f"CurveModel.local: {self.n_clipped} points with α/β outside {self.ALPHA}/{self.BETA} (beyond the datasheet curves) "
                f"→ clipped; f = {float(np.max(f)):.3g} Hz, B̂ up to {float(np.max(B)):.3g} T",
                stacklevel=2,
            )
        a, b = np.clip(a, *self.ALPHA), np.clip(b, *self.BETA)
        k = np.exp(self.ln_pv(f, B) - a * np.log(f) - b * np.log(B))
        return k, a, b


def igse_local(model: CurveModel, f0, t, i, b_e):
    """iGSE per element with Steinmetz parameters linearised at the element's own amplitude and f0.
    b_e: |B|/I per element [T/A]; i(t): one period. Returns Pv per element [W/m³]."""
    t = np.asarray(t, float)
    i = np.asarray(i, float)
    b_e = np.abs(np.asarray(b_e, float))
    dI = i.max() - i.min()
    per = t[-1] - t[0]
    dt = np.diff(t)
    keep = (
        dt > 0
    )  # SPICE output repeats time points (dt = 0 → 0/0 = NaN); they carry no time
    rate = np.abs(np.diff(i))[keep] / dt[keep]
    dt = dt[keep]
    Bpk = b_e * dI / 2
    k, a, b = model.local(f0, np.maximum(Bpk, 1e-6))
    ki = k / ((2 * np.pi) ** (a - 1) * cos_integral(a) * 2 ** (b - a))
    # (1/T)∫|di/dt|^α dt depends only on α (smooth) → tabulate on 200 α values and interpolate
    # (an elements × samples matrix would need 133 GB for 4.4e6 points × 4044 samples)
    lr = np.log(np.maximum(rate, 1e-300))
    ag = (
        np.linspace(a.min() - 1e-9, a.max() + 1e-9, 200)
        if a.max() > a.min()
        else np.array([a.min()])
    )
    Sg = np.array([np.sum(np.exp(x * lr) * dt) for x in ag]) / per
    S = np.exp(np.interp(a, ag, np.log(Sg))) if len(ag) > 1 else np.full_like(a, Sg[0])
    return ki * b_e**a * S * (b_e * dI) ** (b - a)


def cos_integral(a):
    """∫_0^{2π} |cos θ|^a dθ = 2√π Γ((a+1)/2) / Γ(a/2+1)."""
    from scipy.special import gammaln

    a = np.asarray(a, float)
    return 2 * np.sqrt(np.pi) * np.exp(gammaln((a + 1) / 2) - gammaln(a / 2 + 1))


def fit_local(f, B, Pv, f_lo, f_hi, B_lo, B_hi, T_C=100.0):
    f, B, Pv = map(lambda x: np.asarray(x, float), (f, B, Pv))
    m = (f >= f_lo) & (f <= f_hi) & (B >= B_lo) & (B <= B_hi)
    f, B, Pv = f[m], B[m], Pv[m]

    def res(x):
        lk, a, b = x
        return lk + a * np.log(f) + b * np.log(B) - np.log(Pv)

    sol = least_squares(res, [np.log(1e-2), 1.4, 2.5])
    lk, a, b = sol.x
    r = sol.fun
    return LocalSteinmetz(
        float(np.exp(lk)),
        float(a),
        float(b),
        T_C,
        (f.min(), f.max()),
        (B.min(), B.max()),
        float(np.sqrt(np.mean(r**2))),
        float(np.max(np.abs(np.expm1(r)))),
    )
