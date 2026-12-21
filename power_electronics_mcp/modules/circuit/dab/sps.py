"""DAB single phase shift, n = 1, V1 = V2 = V (power_electronics_mcp.modules.circuit.dab.sps): current, harmonics, power, core flux; transformer losses (winding via field method, core via OM).
Assumptions: magnetising current neglected for winding loss (no gap, L_m ≫ L_σ); leakage split symmetric → core sees
v_m = (v1 + v2)/2: three-level ±V / 0; ideal litz (strand Bessel + strand proximity)."""

from __future__ import annotations

import numpy as np

from power_electronics_mcp.engine.magnetics.backends.litz import Litz

V = 400.0
NH = 41  # odd harmonics up to 41


def power(phi, f, L):
    return V**2 * phi * (np.pi - phi) / (2 * np.pi**2 * f * L)


def i_peak(phi, f, L):
    return V * phi / (2 * np.pi * f * L)


def harmonics(phi):
    """Peak amplitudes of the odd harmonics k = 1, 3, … of the trapezoidal current per 1 A peak (Fourier of the ideal SPS waveform)."""
    th = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    t = np.mod(th, np.pi)
    i = np.where(t < phi, -1 + 2 * t / phi, 1.0) * np.where(th < np.pi, 1, -1)
    c = np.fft.rfft(i) / len(th) * 2
    k = np.arange(1, NH + 1, 2)
    return k, np.abs(c[k])


def irms(phi):
    return np.sqrt(1 - 2 * phi / (3 * np.pi))  # per 1 A peak


def b_peak(phi, f, N, A_e):
    return V * (1 - phi / np.pi) / (4 * f * N * A_e)


class WindingR:
    """R(f) of one winding from the field method: length, ∫|H/I|² over its bundles (FEM at 1 A, short-circuit excitation)."""

    def __init__(self, litz: Litz, length: float, h2: float):
        self.lz, self.length, self.h2 = litz, length, h2

    def R(self, f):
        return float(np.squeeze(self.lz.r_skin_ideal_per_m(f))) * self.length + float(
            np.squeeze(self.lz.r_prox(f, self.h2))
        )

    def loss(self, phi, f, Ipk):
        k, a = harmonics(phi)
        return sum(0.5 * self.R(kk * f) * (aa * Ipk) ** 2 for kk, aa in zip(k, a))


def core_loss_om(mag: dict, phi: float, f: float, T=100.0) -> float:
    """OpenMagnetics IGSE core loss for the three-level magnetising voltage on winding P of `mag`."""
    import PyOpenMagnetics as PyOM  # needs pip install power-electronics-mcp[openmagnetics]

    T0 = 1 / f
    a = phi / (2 * np.pi) * T0
    t = [0, a, a, T0 / 2, T0 / 2, T0 / 2 + a, T0 / 2 + a, T0]
    v = [0, 0, V, V, 0, 0, -V, -V]
    exc = {
        "name": "P",
        "frequency": f,
        "voltage": {"waveform": {"data": v, "time": t}},
        "current": {
            "waveform": {
                "data": [-0.1, -0.1, -0.1, 0.1, 0.1, 0.1, 0.1, -0.1],
                "time": t,
            }
        },
    }
    inp = PyOM.process_inputs(
        {
            "designRequirements": {
                "magnetizingInductance": {"nominal": 1e-3},
                "turnsRatios": [{"nominal": 1.0}],
            },
            "operatingPoints": [
                {
                    "name": "op",
                    "conditions": {"ambientTemperature": T},
                    "excitationsPerWinding": [exc],
                }
            ],
        }
    )
    r = PyOM.calculate_core_losses(
        mag["core"],
        mag["coil"],
        inp,
        {"coreLosses": "IGSE", "reluctance": "Zhang", "coreTemperature": "Maniktala"},
    )
    return r["coreLosses"]
