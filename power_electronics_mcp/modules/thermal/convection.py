"""Convection and radiation for heat sinks and plates — temperature-dependent film coefficients.

All correlations evaluate air properties at the film temperature, so h depends on T (natural convection additionally on ΔT).
Validity ranges are checked; outside them a warning is raised (`ConvectionRangeWarning`), never silently extrapolated.
Sources (correlation error bands as published, used by the uncertainty layer):
- Air: ideal gas, Sutherland viscosity, k(T) power law (≤ 1 % vs the VDI heat atlas, 0–150 °C), cp 1007 J/(kg K).
- Vertical parallel-plate fins, natural: Bar-Cohen & Rohsenow (1984), symmetric isothermal plates, ±~15 %.
- Plate-fin heat sink, forced (laminar developing channel flow): Teertstra, Yovanovich, Culham (1999), ±~10–20 %.
- Flat plates natural: Churchill–Chu (vertical), Lloyd–Moran (horizontal hot side up), Raymond 0.52 Ra^0.2 (hot side down).
- Radiation: h_rad = ε σ (T_s² + T_a²)(T_s + T_a); fin arrays radiate from their ENVELOPE (fins see each other).
Units SI, temperatures in °C at the interface (converted internally).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

SIGMA = 5.670374419e-8
G = 9.80665


class ConvectionRangeWarning(UserWarning):
    pass


def _warn(msg):
    warnings.warn(msg, ConvectionRangeWarning, stacklevel=3)


def air(T_C: float, p: float = 101325.0) -> dict:
    """Dry air at T (°C): rho, mu, nu, k, cp, Pr, alpha, beta."""
    T = T_C + 273.15
    rho = p / (287.05 * T)
    mu = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    k = 0.02414 * (T / 273.15) ** 0.82
    cp = 1007.0
    nu = mu / rho
    return {
        "rho": rho,
        "mu": mu,
        "nu": nu,
        "k": k,
        "cp": cp,
        "Pr": mu * cp / k,
        "alpha": k / (rho * cp),
        "beta": 1.0 / T,
    }


def h_rad(Ts_C, Ta_C, eps):
    Ts, Ta = Ts_C + 273.15, Ta_C + 273.15
    return eps * SIGMA * (Ts * Ts + Ta * Ta) * (Ts + Ta)


def h_plate_natural(Ts_C, Ta_C, L, orientation="vertical"):
    """Flat isothermal plate, natural convection. L: height (vertical) or A/P (horizontal). orientation: vertical | up | down."""
    dT = max(abs(Ts_C - Ta_C), 1e-6)
    a = air((Ts_C + Ta_C) / 2)
    Ra = G * a["beta"] * dT * L**3 / (a["nu"] * a["alpha"])
    if orientation == "vertical":
        Nu = (
            0.825
            + 0.387 * Ra ** (1 / 6) / (1 + (0.492 / a["Pr"]) ** (9 / 16)) ** (8 / 27)
        ) ** 2
    elif orientation == "up":
        if Ra < 1e4 or Ra > 1e11:
            _warn(f"Lloyd–Moran Ra={Ra:.3g} outside 1e4…1e11")
        Nu = 0.54 * Ra**0.25 if Ra < 1e7 else 0.15 * Ra ** (1 / 3)
    elif orientation == "down":
        if Ra < 1e5 or Ra > 1e10:
            _warn(f"hot-side-down plate Ra={Ra:.3g} outside 1e5…1e10")
        Nu = 0.52 * Ra**0.2
    else:
        raise ValueError(orientation)
    return Nu * a["k"] / L


def fin_efficiency(h, k, t, H):
    """Straight rectangular fin, corrected length (tip convection): η = tanh(m Lc)/(m Lc)."""
    if h <= 0:
        return 1.0
    m = math.sqrt(2 * h / (k * t))
    x = m * (H + t / 2)
    return math.tanh(x) / x


@dataclass
class PlateFinHeatsink:
    """Straight plate fins on a rectangular base. Fins run along L (flow / vertical direction), base W × L.
    orientation: 'vertical' (natural: fins and channels vertical) — forced convection uses v_air along L."""

    W: float  # base width (across fins), m
    L: float  # base length (along fins), m
    t_base: float  # base thickness, m
    H: float  # fin height, m
    t_fin: float  # fin thickness, m
    n_fins: int
    k: float = 200.0  # fin/base conductivity W/(m K)
    eps: float = 0.1  # emissivity (bare Al 0.05–0.1, anodised 0.8–0.9)
    v_air: float = 0.0  # approach velocity m/s (0 = natural convection)
    h_scale: float = 1.0  # multiplier on convective h (uncertainty hook)

    @property
    def s(self):
        """Fin gap (channel width)."""
        return (self.W - self.n_fins * self.t_fin) / (self.n_fins - 1)

    def h_conv(self, Tb_C, Ta_C):
        """Channel film coefficient W/(m² K) at base temperature Tb (fins assumed near Tb for property evaluation)."""
        s, L = self.s, self.L
        if s <= 0:
            raise ValueError("fins overlap")
        a = air((Tb_C + Ta_C) / 2)
        if self.v_air <= 0:
            dT = max(Tb_C - Ta_C, 1e-6)
            Ra_s = G * a["beta"] * dT * s**3 / (a["nu"] * a["alpha"])
            El = Ra_s * s / L
            if El < 0.1 or El > 1e4:
                _warn(f"Bar-Cohen–Rohsenow El={El:.3g} outside ~0.1…1e4")
            Nu = (576 / El**2 + 2.873 / math.sqrt(El)) ** -0.5
            h = Nu * a["k"] / s
        else:
            v_ch = self.v_air * (1 + self.t_fin / s)  # continuity, no bypass
            Re_b = v_ch * s / a["nu"]
            Re_s = Re_b * s / L
            if Re_s < 0.1 or Re_s > 100:
                _warn(f"Teertstra Re_b*={Re_s:.3g} outside 0.1…100")
            Pr = a["Pr"]
            Nu = (
                (Re_s * Pr / 2) ** -3
                + (
                    0.664
                    * math.sqrt(Re_s)
                    * Pr ** (1 / 3)
                    * math.sqrt(1 + 3.65 / math.sqrt(Re_s))
                )
                ** -3
            ) ** (-1 / 3)
            h = Nu * a["k"] / s
        return h * self.h_scale

    def conductance(self, Tb_C, Ta_C):
        """Base-to-ambient conductance of fins + exposed base + envelope radiation, W/K (base conduction excluded)."""
        h = self.h_conv(Tb_C, Ta_C)
        eta = fin_efficiency(h, self.k, self.t_fin, self.H)
        A_fins = self.n_fins * (2 * self.H + self.t_fin) * self.L
        A_base = (self.n_fins - 1) * self.s * self.L
        A_env = (
            self.W * self.L + 2 * self.H * self.L
        )  # tips plane + two outer fin faces (radiation envelope)
        return h * (eta * A_fins + A_base) + h_rad(Tb_C, Ta_C, self.eps) * A_env

    def R_sa(self, Tb_C, Ta_C):
        return 1.0 / self.conductance(Tb_C, Ta_C)

    def h_eff(self, Tb_C, Ta_C):
        """Effective film coefficient on the base footprint (Muzychka Eq. 10): h_eff = 1/(A_b R_fins)."""
        return self.conductance(Tb_C, Ta_C) / (self.W * self.L)

    def solve_Tb(self, P, Ta_C, tol=1e-4, maxit=100):
        """Mean base temperature for total power P (fixed point on the nonlinear h)."""
        Tb = Ta_C + 10.0
        for _ in range(maxit):
            Tn = Ta_C + P * self.R_sa(Tb, Ta_C)
            if abs(Tn - Tb) < tol:
                return Tn
            Tb = 0.5 * (Tb + Tn)
        raise RuntimeError("heatsink Tb did not converge")
