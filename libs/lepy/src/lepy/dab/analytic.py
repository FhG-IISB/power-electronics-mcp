"""Analytisches DAB-Modell im Zeitbereich (Spec Stufe 2.1) – stückweise linear, für SPS/EPS/DPS/TPS.

Konventionen (Winkel θ = ωt, eine Periode 0…2π):
- Primärbrücke: Zweig A hoch auf [α1/2, π+α1/2), Zweig B hoch auf [π−α1/2, 2π−α1/2)  ⇒ v1 = V1·(sA − sB)
  v1 = +V1 auf [α1/2, π−α1/2], 0, −V1 auf [π+α1/2, 2π−α1/2], 0.   α1 = innere Phasenverschiebung (0 = Rechteck).
- Sekundärbrücke analog mit α2 (Zweige C, D), insgesamt um φ verschoben (φ > 0: Leistung primär → sekundär).
- Strom i in Lσ (primärseitig bezogen), Richtung von Knoten A nach B. L·ω·di/dθ = v1 − n·v2.
- Halbwellensymmetrie: i(θ+π) = −i(θ).
SPS: α1=α2=0; EPS: α2=0; DPS: α1=α2; TPS: frei.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2 * np.pi


def _wrap(x):
    return np.mod(x, TWO_PI)


def bridge_events(alpha1, alpha2, phi):
    """Schaltzeitpunkte je Zweig: dict name → (θ_rise, θ_fall)."""
    return {
        "A": (_wrap(alpha1 / 2), _wrap(np.pi + alpha1 / 2)),
        "B": (_wrap(np.pi - alpha1 / 2), _wrap(TWO_PI - alpha1 / 2)),
        "C": (_wrap(alpha2 / 2 + phi), _wrap(np.pi + alpha2 / 2 + phi)),
        "D": (_wrap(np.pi - alpha2 / 2 + phi), _wrap(TWO_PI - alpha2 / 2 + phi)),
    }


def _state(theta, rise, fall):
    """Zweigzustand (1 = oben leitend) im Intervall, das bei θ beginnt."""
    if rise < fall:
        return 1.0 if rise <= theta < fall else 0.0
    return 1.0 if (theta >= rise or theta < fall) else 0.0


def waveform(V1, V2, n, L, f, alpha1, alpha2, phi):
    """Stückweise lineare Lösung. Rückgabe: dict mit Stützstellen θ_k, i_k (k=0..K, θ_K=2π), v1_k, v2_k je Segment."""
    ev = bridge_events(alpha1, alpha2, phi)
    bps = sorted(set([0.0] + [t for r, fl in ev.values() for t in (r, fl)]))
    bps = np.array([b for b in bps if b < TWO_PI - 1e-12] + [TWO_PI])
    w = TWO_PI * f
    v1s, v2s, di = [], [], []
    for a, b in zip(bps[:-1], bps[1:]):
        th = 0.5 * (a + b)
        sA, sB = _state(th, *ev["A"]), _state(th, *ev["B"])
        sC, sD = _state(th, *ev["C"]), _state(th, *ev["D"])
        v1 = V1 * (sA - sB); v2 = V2 * (sC - sD)
        v1s.append(v1); v2s.append(v2)
        di.append((v1 - n * v2) / (w * L) * (b - a))
    di = np.array(di)
    cum = np.r_[0.0, np.cumsum(di)]
    # Halbwellensymmetrie: i(π) = −i(0)
    ipi = np.interp(np.pi, bps, cum)
    i0 = -0.5 * ipi
    i = cum + i0
    return {"theta": bps, "i": i, "v1": np.array(v1s), "v2": np.array(v2s), "events": ev}


def i_at(wf, theta):
    return np.interp(_wrap(theta), wf["theta"], wf["i"])


def metrics(wf, n):
    """Leistung (pro V1 bezogen), RMS, Mittelwerte – exakt für stückweise lineares i."""
    th, i = wf["theta"], wf["i"]
    a, b = i[:-1], i[1:]; d = np.diff(th)
    irms = np.sqrt(np.sum(d * (a * a + a * b + b * b) / 3) / TWO_PI)
    iavg_seg = 0.5 * (a + b)
    p1 = np.sum(wf["v1"] * iavg_seg * d) / TWO_PI          # primärseitig aufgenommene Leistung
    p2 = np.sum(wf["v2"] * n * iavg_seg * d) / TWO_PI      # sekundärseitig abgegebene Leistung
    ipk = np.max(np.abs(i))
    return {"P1": p1, "P2": p2, "Irms": irms, "Ipk": ipk}


def p_sps(V1, V2, n, L, f, phi):
    """Geschlossene SPS-Formel (Referenz): P = V1·n·V2·φ(π−|φ|)/(2π²·f·L)·... mit ω=2πf → P = V1 nV2 φ(π−φ)/(ω L π)."""
    return V1 * n * V2 * phi * (np.pi - abs(phi)) / (2 * np.pi ** 2 * f * L)


def switching_currents(wf, n):
    """Strom im Moment jeder Zweigumschaltung, bezogen auf die jeweilige Brückenseite.
    Rückgabe: Liste (zweig, flanke, θ, i_side, zvs_vorzeichen_ok)
      A rise: i<0 nötig, A fall: i>0; B rise: i>0, B fall: i<0 (Strom in Knoten B = +i)
      Sekundär (Strom in Knoten C = n·i): C rise: i>0, C fall: i<0; D rise: i<0, D fall: i>0."""
    out = []
    need = {("A", "r"): -1, ("A", "f"): +1, ("B", "r"): +1, ("B", "f"): -1,
            ("C", "r"): +1, ("C", "f"): -1, ("D", "r"): -1, ("D", "f"): +1}
    for leg, (r, fl) in wf["events"].items():
        scale = 1.0 if leg in "AB" else n
        for edge, th in (("r", r), ("f", fl)):
            # Strom am Ereignis: Mittel aus links/rechts identisch (stetig)
            ii = i_at(wf, th) * scale
            out.append((leg, edge, th, ii, np.sign(ii) == need[(leg, edge)]))
    return out


def solve_phi(V1, V2, n, L, f, alpha1, alpha2, P, sign=+1):
    """Phasenverschiebung φ für Sollleistung P (Bisektion im monotonen Bereich 0…φ_max). None, wenn nicht erreichbar."""
    lo, hi = 0.0, np.pi / 2 + 0.5 * (alpha1 + alpha2) / 2
    hi = min(hi, np.pi)
    def pw(ph):
        return metrics(waveform(V1, V2, n, L, f, alpha1, alpha2, sign * ph), n)["P1"] * sign
    # Maximum suchen (P(φ) unimodal), dann Bisektion links davon
    phs = np.linspace(0, np.pi, 61)
    ps = np.array([pw(p) for p in phs])
    k = int(np.argmax(ps))
    if ps[k] < P:
        return None
    lo, hi = 0.0, phs[k]
    if pw(lo) > P:
        return None
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if pw(mid) < P:
            lo = mid
        else:
            hi = mid
    return sign * 0.5 * (lo + hi)
