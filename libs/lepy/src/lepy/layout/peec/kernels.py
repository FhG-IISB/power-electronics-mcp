# Origin: 2026-11_fft-peec/src/peec/kernels.py (after archiving: archive/2026-11_fft-peec/src/peec/kernels.py); KB package lepy.layout.peec (fft-peec stage 5)
"""PEEC kernels — partial mutual inductance of parallel axis-aligned bars, vectorised (PREWORK for the FFT-PEEC project, B-014)
Purpose: near field exact (Hoer–Love via lepy.layout.partial), far field filament formula + Gauss–Legendre over the cross sections
Tools: numpy, mpmath (lepy.layout.partial)
Verified: vs exact Hoer–Love for h = 0.1 mm cells (35/70 µm, 0.5 mm thick): n = 4 error ≤ 1e-4 from offset (1,1)/(2,2) (check_kernel.py)
Runtime: far formula ~µs per offset and quadrature point; exact ~0.1 s per pair (mpmath)
Limits: parallel bars only (x–y coupling is zero); exact near zone radius 2 cells required (see spec model.fft-peec-spec)
Origin: archive/2026-11_switchcell-bot/src/peec/kernels.py (via kb/recipes/peec/kernels.py)
Partial mutual inductance between two parallel, axis-aligned bars (current along the bars' common axis), vectorised.
Near field: exact Hoer–Love (lepy.layout.partial, mpmath). Far field: filament formula, Gauss–Legendre quadrature over both cross
sections (uniform current). Coordinates in a frame where the current runs along u; the transverse axes are (a, b).
Units SI. Accuracy of the far formula vs exact: see tools/check_peec_kernel.py (switch radius chosen from it)."""
from __future__ import annotations

import numpy as np

MU0 = 4e-7 * np.pi


def _G(u, d):
    d = np.maximum(d, 1e-15)
    return u * np.arcsinh(u / d) - np.sqrt(u * u + d * d)


def filament_pair(l1, l2, s, d):
    """Mutual inductance of two parallel filaments: 1 on u ∈ [0, l1], 2 on u ∈ [s, s + l2], transverse distance d (arrays broadcast)."""
    return MU0 / (4 * np.pi) * (_G(s + l2, d) - _G(s, d) - _G(s + l2 - l1, d) + _G(s - l1, d))


def bar_far(size1, size2, off, n=3):
    """size = (lu, la, lb) per bar (current along u); off = (du, da, db) arrays: offset of bar 2's min corner from bar 1's min corner.
    Gauss–Legendre n×n points over each cross section (a, b); exact integration along u. Returns M (array)."""
    x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2
    lu1, la1, lb1 = size1; lu2, la2, lb2 = size2; du, da, db = (np.asarray(v, float) for v in off)
    M = np.zeros(np.broadcast(du, da, db).shape)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for m in range(n):
                    a = da + x[k] * la2 - x[i] * la1; b = db + x[m] * lb2 - x[j] * lb1
                    M += w[i] * w[j] * w[k] * w[m] * filament_pair(lu1, lu2, du, np.hypot(a, b))
    return M


def bar_exact(size1, size2, off):
    """Exact (Hoer–Love, mpmath) for scalar offsets — near field."""
    from lepy.layout.partial import Bar, mutual
    lu1, la1, lb1 = size1; lu2, la2, lb2 = size2; du, da, db = off
    # lepy Bar: current along z; map (a, b, u) → (x, y, z)
    return mutual(Bar(0.0, 0.0, 0.0, la1, lb1, lu1), Bar(float(da), float(db), float(du), la2, lb2, lu2))
