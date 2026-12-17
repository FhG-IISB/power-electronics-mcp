"""MagNet (Princeton) measured core-loss data as a material model.

Database columns: Frequency [Hz], Flux_Density [T] (AC peak), DC_Bias [A/m], Duty_P/Duty_N (−1/−1 sine; P+N = 1 triangle
with rising-edge share Duty_P; else trapezoid), Temperature [°C] (25/50/70/90), Power_Loss [W/m³].
Model: for each DC-bias level a local quadratic surface in (ln f, ln B̂) fitted around f0 (weighted least squares),
log-linear interpolation in H_DC between levels, extrapolation flagged. Same interface as coreloss_map.CurveModel
(ln_pv, pv_sin-like evaluation, local(f, B) → k, α, β) so it can feed igse_local (sine data) or be used directly (triangle data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load(h5: str) -> pd.DataFrame:
    with pd.HDFStore(h5, "r") as s:
        return s["dataframe"]


class LocalSurface:
    """ln P = c0 + c1 x + c2 y + c3 x² + c4 y² + c5 x y,  x = ln(f/f0), y = ln(B/B0)."""

    def __init__(self, f, B, P, f0, B0=0.05):
        self.f0, self.B0 = f0, B0
        x, y = np.log(f / f0), np.log(B / B0)
        A = np.c_[np.ones_like(x), x, y, x * x, y * y, x * y]
        self.c, *_ = np.linalg.lstsq(A, np.log(P), rcond=None)
        r = A @ self.c - np.log(P)
        self.rms = float(np.sqrt(np.mean(r**2)))
        self.maxrel = float(np.max(np.abs(np.expm1(r))))
        self.B_range = (float(B.min()), float(B.max()))
        self.f_range = (float(f.min()), float(f.max()))
        self.n = len(f)

    def ln_pv(self, f, B):
        x = np.log(np.asarray(f, float) / self.f0)
        y = np.log(np.asarray(B, float) / self.B0)
        c = self.c
        return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * y * y + c[5] * x * y

    def slopes(self, f, B):
        x = np.log(np.asarray(f, float) / self.f0)
        y = np.log(np.asarray(B, float) / self.B0)
        c = self.c
        return c[1] + 2 * c[3] * x + c[5] * y, c[2] + 2 * c[4] * y + c[5] * x  # α, β


class MagnetModel:
    def __init__(
        self,
        df: pd.DataFrame,
        kind: str,
        T: float,
        f0: float,
        f_band=1.45,
        biases=(0, 15, 30, 45),
        bias_tol=1.5,
        exclude_f=None,
        B_max=None,
    ):
        if kind == "sine":
            sel = df.Duty_P == -1
        elif kind.startswith("tri"):
            D = float(kind[3:]) if len(kind) > 3 else 0.5
            sel = ((df.Duty_P - D).abs() < 1e-6) & ((df.Duty_N - (1 - D)).abs() < 1e-6)
        else:
            raise ValueError(kind)
        d = df[
            sel & (df.Temperature == T) & df.Frequency.between(f0 / f_band, f0 * f_band)
        ]
        if exclude_f is not None:
            d = d[(d.Frequency - exclude_f).abs() > 0.01 * exclude_f]
        if B_max is not None:
            d = d[d.Flux_Density <= B_max]
        self.kind, self.T, self.f0 = kind, T, f0
        self.levels, self.surf = [], []
        for H in biases:
            g = d[(d.DC_Bias - H).abs() < bias_tol]
            if len(g) >= 12:
                self.levels.append(float(H))
                self.surf.append(
                    LocalSurface(
                        g.Frequency.values,
                        g.Flux_Density.values,
                        g.Power_Loss.values,
                        f0,
                    )
                )
        self.levels = np.array(self.levels)

    def ln_pv(self, f, B, H=0.0):
        """ln P_V at (f, B̂, H_DC); B, H arrays of equal shape. Interpolation in H log-linear; beyond the last level: linear extrapolation of ln P in H."""
        B = np.asarray(B, float)
        H = np.abs(np.broadcast_to(np.asarray(H, float), B.shape))
        L = np.stack([s.ln_pv(f, B) for s in self.surf])  # (levels, n)
        if len(self.levels) == 1:
            return L[0]
        out = np.empty_like(B)
        idx = np.clip(np.searchsorted(self.levels, H) - 1, 0, len(self.levels) - 2)
        h0, h1 = self.levels[idx], self.levels[idx + 1]
        w = (H - h0) / (h1 - h0)
        out = (1 - w) * L[idx, np.arange(B.size)] + w * L[idx + 1, np.arange(B.size)]
        return out

    def pv(self, f, B, H=0.0):
        return np.exp(self.ln_pv(f, B, H))

    # interface for coreloss_map.igse_local (bias 0)
    def local(self, f, B):
        s = self.surf[0]
        a, b = s.slopes(f, B)
        k = np.exp(s.ln_pv(f, B) - a * np.log(f) - b * np.log(np.asarray(B, float)))
        return k, a, b

    def pv_sin(self, f, B):
        return np.exp(self.surf[0].ln_pv(f, np.asarray(B, float)))

    def coverage(self, B, H):
        """Fractions outside the measured B range (per bias level) and beyond the highest bias level."""
        B = np.asarray(B)
        H = np.abs(np.asarray(H))
        lo = B < min(s.B_range[0] for s in self.surf)
        hi = B > max(s.B_range[1] for s in self.surf)
        return dict(B_below=lo, B_above=hi, H_above=H > self.levels.max())
