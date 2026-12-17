"""Multilayer rectangular flux channel — mean temperature excess of rectangular heat sources on a layered plate with a
convective (or effective-fin) bottom, adiabatic sides (verified in verification/ V0.3, V0.3b).

Generalises Muzychka, Culham & Yovanovich (2003), J. Electron. Packag. 125:178–185 (eccentric source, Eqs. 16–30) to
N layers (orthotropic k_xy/k_z, contact resistances) through thermal quadrupoles: for each Fourier mode ζ the stack
impedance Z(ζ) = θ_top/q_top is built bottom-up from Z = 1/h; a layer (t, k_xy, k_z) maps
    Z ← (Z + tanh(γt)/(k_z γ)) / (1 + k_z γ Z tanh(γt)),   γ = ζ·sqrt(k_xy/k_z)
and a contact resistance R'' adds Z ← Z + R''. Uniform mode: Z(0) = Σ t/k_z + Σ R'' + 1/h.
For a uniform flux Q on source rect s and the mean over target rect t (both on top, plate a × b, origin at a corner):
    θ̄_t = Q/(ab) [Z(0) + 2 Σ_m Z(λ_m) S_m^s S_m^t + 2 Σ_n Z(δ_n) S_n^s S_n^t + 4 ΣΣ Z(β_mn) S_m^s S_m^t S_n^s S_n^t]
    S_m(X, c) = cos(λ_m X) · sinc-type sin(λ_m c/2)/(λ_m c/2),  λ_m = mπ/a, δ_n = nπ/b, β_mn = sqrt(λ_m² + δ_n²).
Single isotropic layer reproduces the paper (φ(ζ) = 1/(k ζ Z(ζ))). Units SI.

    from power_electronics_mcp.engine.thermal.backends.spreading import Layer, Contact, Rect, rmatrix
    R = rmatrix(a, b, [Layer(5e-3, 200.0)], h=2000.0, sources=[Rect(x, y, c, d), ...])   # K/W, R[i, j] = θ̄_i per W in j
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Layer:
    t: float  # thickness, m
    k: float  # through-plane conductivity k_z, W/(m K)
    k_xy: float | None = None  # in-plane conductivity (None = isotropic)
    name: str = ""


@dataclass
class Contact:
    r: float  # area-specific contact/interface resistance R'', m² K/W
    name: str = ""


@dataclass
class Rect:
    xc: float  # centre x, m (plate from 0 … a)
    yc: float
    c: float  # size in x, m
    d: float  # size in y, m
    name: str = ""


def stack_impedance(zeta, stack, h):
    """Z(ζ) in m² K/W for an array of ζ (1/m); stack listed top → bottom; h bottom film coefficient (W/(m² K), > 0)."""
    zeta = np.asarray(zeta, dtype=float)
    Z = np.full_like(zeta, 1.0 / h)
    for el in reversed(stack):
        if isinstance(el, Contact):
            Z = Z + el.r
            continue
        kxy = el.k if el.k_xy is None else el.k_xy
        g = zeta * np.sqrt(kxy / el.k)
        kg = el.k * g
        with np.errstate(divide="ignore", invalid="ignore"):
            th = np.tanh(g * el.t)
            Zl = (Z + th / kg) / (1.0 + kg * Z * th)
        Z = np.where(g == 0.0, Z + el.t / el.k, Zl)
    return Z


def _S(lam, r_c, r_size):
    x = lam * r_size / 2.0
    return np.cos(lam * r_c) * np.where(
        x == 0, 1.0, np.sin(x) / np.where(x == 0, 1.0, x)
    )


def rmatrix(a, b, stack, h, sources, targets=None, nterms=200):
    """R[i, j] (K/W): mean temperature excess over target i per watt dissipated uniformly over source j.
    targets default = sources (self and mutual resistances). Includes the 1D part Z(0)/(ab)."""
    targets = sources if targets is None else targets
    m = np.arange(1, nterms + 1)
    lam, dl = m * np.pi / a, m * np.pi / b
    Zl, Zd = stack_impedance(lam, stack, h), stack_impedance(dl, stack, h)
    beta = np.sqrt(lam[:, None] ** 2 + dl[None, :] ** 2)
    Zb = stack_impedance(beta.ravel(), stack, h).reshape(beta.shape)
    Z0 = float(stack_impedance(np.array([0.0]), stack, h)[0])
    Sx = {id(r): _S(lam, r.xc, r.c) for r in (*sources, *targets)}
    Sy = {id(r): _S(dl, r.yc, r.d) for r in (*sources, *targets)}
    R = np.empty((len(targets), len(sources)))
    for i, t in enumerate(targets):
        for j, s in enumerate(sources):
            sx, sy = Sx[id(s)] * Sx[id(t)], Sy[id(s)] * Sy[id(t)]
            R[i, j] = (
                Z0
                + 2 * np.dot(Zl, sx)
                + 2 * np.dot(Zd, sy)
                + 4 * np.einsum("m,mn,n->", sx, Zb, sy)
            ) / (a * b)
    return R


def rmatrix_converged(
    a, b, stack, h, sources, targets=None, nterms=100, rtol=1e-3, nmax=3200
):
    """rmatrix with term doubling until max relative change < rtol; returns (R, nterms_used)."""
    R = rmatrix(a, b, stack, h, sources, targets, nterms)
    while nterms < nmax:
        R2 = rmatrix(a, b, stack, h, sources, targets, 2 * nterms)
        nterms *= 2
        if np.max(np.abs(R2 - R) / np.abs(R2)) < rtol:
            return R2, nterms
        R = R2
    return R, nterms


def spreading_resistance(a, b, stack, h, source, nterms=200):
    """Muzychka's split R_total = R_1D + R_s with R_1D = Z(0)/(a b) over the PLATE area (paper Eq. 2).
    Returns (R_total, R_1D, R_s)."""
    R = rmatrix(a, b, stack, h, [source], nterms=nterms)[0, 0]
    R1 = float(stack_impedance(np.array([0.0]), stack, h)[0]) / (a * b)
    return R, R1, R - R1
