"""Exact partial inductances of rectangular bars (uniform current) — Hoer & Love (1965).

Reference: C. Hoer, C. Love, "Exact inductance equations for rectangular conductors with
applications to more complicated geometries", J. Res. NBS 69C (1965) 127–137, eq. (14)/(15).
Used as the analytic reference for FastHenry/Elmer at DC.

Bars are axis-aligned, current along z. Bar k: corner (x, y, z), size (w_x, w_y, l_z).
Evaluated with mpmath (the 64-term sum cancels catastrophically in float64 for l/w ≫ 10).
Units: SI (m, H).
"""

from __future__ import annotations

from dataclasses import dataclass

import mpmath as mp

MU0 = 4e-7 * mp.pi
mp.mp.dps = 40


@dataclass(frozen=True)
class Bar:
    """Axis-aligned bar, current along +z. (x, y, z) = minimum corner; wx, wy cross-section; l length."""

    x: float
    y: float
    z: float
    wx: float
    wy: float
    l: float


def _f(x, y, z):
    """Hoer–Love kernel f(x, y, z); limits for zero arguments taken as 0 (the terms vanish there)."""
    x, y, z = mp.mpf(x), mp.mpf(y), mp.mpf(z)
    x2, y2, z2 = x * x, y * y, z * z
    rho = mp.sqrt(x2 + y2 + z2)
    if rho == 0:
        return mp.mpf(0)
    t = mp.mpf(0)

    def lnterm(a, b, c):  # a * ln((a + rho)/sqrt(b^2 + c^2)), 0 if a == 0 or b = c = 0
        if a == 0:
            return mp.mpf(0)
        d = mp.sqrt(b * b + c * c)
        if d == 0:
            return mp.mpf(0)
        return a * mp.log((a + rho) / d)

    def atterm(
        a, b, c
    ):  # atan(a*b/(c*rho)); coefficient contains a*b*c → 0 if any is 0
        if a == 0 or b == 0 or c == 0:
            return mp.mpf(0)
        return mp.atan(a * b / (c * rho))

    t += (y2 * z2 / 4 - y2 * y2 / 24 - z2 * z2 / 24) * lnterm(x, y, z)
    t += (x2 * z2 / 4 - x2 * x2 / 24 - z2 * z2 / 24) * lnterm(y, x, z)
    t += (x2 * y2 / 4 - x2 * x2 / 24 - y2 * y2 / 24) * lnterm(z, x, y)
    t += (
        (x2 * x2 + y2 * y2 + z2 * z2 - 3 * x2 * y2 - 3 * y2 * z2 - 3 * x2 * z2)
        * rho
        / 60
    )
    t -= x * y * z2 * z / 6 * atterm(x, y, z)
    t -= x * y2 * y * z / 6 * atterm(x, z, y)
    t -= x2 * x * y * z / 6 * atterm(y, z, x)
    return t


def mutual(b1: Bar, b2: Bar) -> float:
    """Partial mutual inductance of two parallel bars (both currents along +z), H.
    mutual(b, b) is the partial self inductance."""
    a, b, l1 = mp.mpf(b1.wx), mp.mpf(b1.wy), mp.mpf(b1.l)
    c, d, l2 = mp.mpf(b2.wx), mp.mpf(b2.wy), mp.mpf(b2.l)
    E = mp.mpf(b2.x) - mp.mpf(b1.x)
    P = mp.mpf(b2.y) - mp.mpf(b1.y)
    l3 = mp.mpf(b2.z) - mp.mpf(b1.z)
    q = (E - a, E + c - a, E + c, E)
    r = (P - b, P + d - b, P + d, P)
    s = (l3 - l1, l3 + l2 - l1, l3 + l2, l3)
    acc = mp.mpf(0)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                sign = (
                    -1 if (i + j + k + 3 + 1) % 2 else 1
                )  # (-1)^(i+j+k+1) with 1-based indices
                acc += sign * _f(q[i], r[j], s[k])
    return float(MU0 / (4 * mp.pi) * acc / (a * b * c * d))


def self_l(bar: Bar) -> float:
    """Partial self inductance of a bar, H."""
    return mutual(bar, bar)


def filament_mutual(l: float, d: float) -> float:
    """Two parallel coaxially aligned filaments of length l at distance d (Grover/Ruehli), H."""
    l, d = mp.mpf(l), mp.mpf(d)
    return float(MU0 / (2 * mp.pi) * (l * mp.asinh(l / d) - mp.sqrt(l * l + d * d) + d))


def grover_self(l: float, w: float, t: float) -> float:
    """Grover approximation for a straight bar, valid for l ≫ w + t, H."""
    return float(
        MU0
        * l
        / (2 * mp.pi)
        * (mp.log(2 * l / (w + t)) + mp.mpf(1) / 2 + mp.mpf("0.2235") * (w + t) / l)
    )


def loop_pair(l: float, w: float, t: float, gap: float, stacked: bool = True) -> float:
    """Loop inductance of a go/return bar pair (uniform current, DC): 2(L_p − M), H.
    stacked=True: bars stacked in y (vertical loop, gap between faces), else side by side in x."""
    b1 = Bar(0, 0, 0, w, t, l)
    b2 = Bar(0, t + gap, 0, w, t, l) if stacked else Bar(w + gap, 0, 0, w, t, l)
    return 2 * (self_l(b1) - mutual(b1, b2))
