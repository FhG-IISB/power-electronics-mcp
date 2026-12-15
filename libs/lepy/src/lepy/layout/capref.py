"""Exact/numerically exact capacitance references for FastCap/Elmer verification (switchcell-bot V0.3).

- sphere(a): isolated sphere, C = 4π ε0 a
- coated_sphere(a, b, eps_r): sphere radius a with concentric dielectric shell to radius b
- love_disks(R, d): two coaxial thin disks (radius R, gap d) at ±V/2 — Love (1949) integral equation,
  solved by Gauss–Legendre Nyström (converges exponentially; checked vs single-disk 8ε0R/2 and plate limit)
- layered_plate(A, layers): infinite parallel plate with dielectric layers [(thickness, eps_r), ...] — series 1D
Palmer's fringing formula is NOT used as a reference (tool.elmer pitfall: corners double counted).
"""
from __future__ import annotations

import numpy as np

EPS0 = 8.8541878128e-12


def sphere(a: float) -> float:
    return 4 * np.pi * EPS0 * a


def coated_sphere(a: float, b: float, eps_r: float) -> float:
    return 4 * np.pi * EPS0 / ((1 / a - 1 / b) / eps_r + 1 / b)


def love_disks(R: float, d: float, n: int = 400) -> float:
    """Capacitance between two coaxial disks of radius R at distance d (oppositely charged), F.
    Love: f(x) − (1/π)∫_{-1}^{1} κ/(κ² + (x−t)²) f(t) dt = 1, κ = d/R;  C = 2 ε0 R ∫_{-1}^{1} f dt.
    For small κ the kernel is sharply peaked → n must resolve κ (n ≥ ~40/κ)."""
    k = d / R
    x, w = np.polynomial.legendre.leggauss(n)
    K = (k / np.pi) / (k * k + (x[:, None] - x[None, :]) ** 2)
    f = np.linalg.solve(np.eye(n) - K * w[None, :], np.ones(n))
    return 2 * EPS0 * R * float(w @ f)


def layered_plate(area: float, layers) -> float:
    """layers: [(thickness m, eps_r), ...] in series between two infinite plates; C for `area`."""
    return EPS0 * area / sum(t / e for t, e in layers)
