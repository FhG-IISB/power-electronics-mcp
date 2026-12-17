"""Transient thermal impedance Z_th(t): Foster fit and Foster → Cauer conversion.

    R, tau = foster_fit(t, Z, n_max=6)          # Z(t) = Σ R_i (1 − exp(−t/τ_i)), R_i ≥ 0 (NNLS on a log τ grid, merged to ≤ n_max terms)
    Rc, Cc = foster_to_cauer(R, tau)            # Cauer ladder (C_k to the reference node, R_k in series), same Z(s)
    Z = foster_z(t, R, tau); Zc = cauer_step(t, Rc, Cc)
Foster terms have no physical node meaning; the Cauer ladder can be CHAINED (e.g. datasheet Z_jc + cell Z_ca) — Foster sums only when
the downstream impedance is ideal (heat sink at fixed T). Conversion: continued-fraction expansion of Y(s) = 1/Z(s) at s → ∞
(numpy polynomials, fine for ≤ ~6 terms with τ spread ≤ 1e8)."""

from __future__ import annotations

import numpy as np
from numpy.polynomial import polynomial as Pn
from scipy.optimize import nnls


def foster_z(t, R, tau):
    t = np.asarray(t, float)[:, None]
    return np.sum(
        np.asarray(R)[None, :] * (1 - np.exp(-t / np.asarray(tau)[None, :])), axis=1
    )


def foster_fit(t, Z, n_max=6, per_decade=4, rel_weight=True, refine=True):
    """NNLS on a fixed log-τ grid spanning the data, then greedy merging of neighbouring terms down to n_max (re-fit of τ by NNLS
    on the merged set). rel_weight: relative residuals (each decade counts)."""
    t, Z = np.asarray(t, float), np.asarray(Z, float)
    m = t > 0
    t, Z = t[m], Z[m]
    taus = np.logspace(
        np.log10(t.min()) - 0.5,
        np.log10(t.max()) + 0.5,
        int(per_decade * (np.log10(t.max() / t.min()) + 1)) + 1,
    )
    w = 1 / np.maximum(Z, 1e-12 * Z.max()) if rel_weight else np.ones_like(Z)
    A = (1 - np.exp(-t[:, None] / taus[None, :])) * w[:, None]
    R, _ = nnls(A, Z * w)
    keep = R > 1e-9 * R.sum()
    R, tau = R[keep], taus[keep]
    while len(R) > n_max:  # merge the pair with the closest τ (R-weighted log-mean τ)
        i = int(np.argmin(np.diff(np.log(tau))))
        Rs = R[i] + R[i + 1]
        ts = np.exp((R[i] * np.log(tau[i]) + R[i + 1] * np.log(tau[i + 1])) / Rs)
        R = np.r_[R[:i], Rs, R[i + 2 :]]
        tau = np.r_[tau[:i], ts, tau[i + 2 :]]
        A = (1 - np.exp(-t[:, None] / tau[None, :])) * w[:, None]
        R, _ = nnls(A, Z * w)
        k = R > 0
        R, tau = R[k], tau[k]
    if (
        refine and len(R) > 0
    ):  # joint nonlinear refinement of log R, log τ (start: NNLS)
        from scipy.optimize import least_squares

        x0 = np.r_[np.log(R), np.log(tau)]
        n = len(R)
        res = least_squares(
            lambda x: (foster_z(t, np.exp(x[:n]), np.exp(x[n:])) - Z) * w,
            x0,
            method="lm",
            max_nfev=4000,
        )
        if res.success and np.max(np.abs(res.fun)) <= np.max(
            np.abs((foster_z(t, R, tau) - Z) * w)
        ):
            R, tau = np.exp(res.x[:n]), np.exp(res.x[n:])
            o = np.argsort(tau)
            R, tau = R[o], tau[o]
    return R, tau


def foster_to_cauer(R, tau):
    """Foster (R_i, τ_i) → Cauer (R_k, C_k), k = 1 at the heat source."""
    R, tau = np.asarray(R, float), np.asarray(tau, float)
    C = tau / R
    # Z(s) = N(s)/D(s) = Σ R_i / (1 + s R_i C_i)
    num, den = np.array([0.0]), np.array([1.0])
    for Ri, Ci in zip(R, C):
        d_i = np.array([1.0, Ri * Ci])
        num = Pn.polyadd(Pn.polymul(num, d_i), Pn.polymul(den, [Ri]))
        den = Pn.polymul(den, d_i)
    # Y = den/num; continued fraction at s → ∞: Y = s C1 + 1/(R1 + 1/(s C2 + …))
    a, b = den, num  # Y = a/b
    Rc, Cc = [], []
    for _ in range(len(R)):
        a, b = np.trim_zeros(a, "b"), np.trim_zeros(b, "b")
        c = a[-1] / b[-1]  # deg a = deg b + 1
        Cc.append(c)
        a = Pn.polysub(a, Pn.polymul([0.0, c], b))[: len(b)]
        a = np.trim_zeros(a, "b")
        if len(a) == 0:
            break
        r = (
            b[-1] / a[-1] if len(b) == len(a) else None
        )  # Z_rest = b/a, deg b = deg a → constant term R
        if r is None:
            raise ValueError(
                "continued fraction failed (ill-conditioned Foster set — reduce n_max)"
            )
        Rc.append(r)
        b = Pn.polysub(b, Pn.polymul([r], a))[: len(a) - 1]
        a, b = a, b  # next: Y_rest = a/b
    return np.asarray(Rc), np.asarray(Cc)


def cauer_step(t, Rc, Cc, n_sub=400):
    """Step response (1 W into node 1) of the Cauer ladder ending at the reference (0 K) after R_n — via its Foster equivalent
    (eigen-decomposition of the ladder's state matrix)."""
    n = len(Rc)
    G = np.zeros((n, n))
    for k in range(n):
        g = 1.0 / Rc[k]
        G[k, k] += g
        if k + 1 < n:
            G[k, k] += 0
            G[k + 1, k + 1] += g
            G[k, k + 1] -= g
            G[k + 1, k] -= g
    Cm = np.diag(Cc[:n])
    # dT/dt = C^-1 (−G T + e1)
    w, V = np.linalg.eig(np.linalg.solve(Cm, G))
    Vi = np.linalg.inv(V)
    e = np.zeros(n)
    e[0] = 1.0
    Tss = np.linalg.solve(G, e)
    t = np.asarray(t, float)
    coef = Vi @ Tss
    return np.real(
        Tss[0]
        - (V[0, :][None, :] * coef[None, :] * np.exp(-np.outer(t, w))).sum(axis=1)
    )
