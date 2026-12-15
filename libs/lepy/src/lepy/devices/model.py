"""Robuste Halbleiter-Eigenmodelle (Spec Stufe 1.3).

Struktur:
- Ausgangskapazität **ladungsbasiert**: Q(v) = C∞·v + Σ_k ΔC_k·½·[v − W_k·(lncosh((v−V_k)/W_k) − lncosh(V_k/W_k))]
  ⇒ C(v) = dQ/dv = C∞ + Σ_k ΔC_k·½·(1 − tanh((v−V_k)/W_k)) — glatt, monoton fallend, geschlossene Stammfunktion.
  Fit gleichzeitig auf Q_oss(V), E_oss(V) (Datenblatt) und C_oss(V) (log, niedrig gewichtet).
- C_iss, C_rss als Q-basierte Gate-Kapazitäten analog (vereinfachte Ladungsfunktion, nur C_gs konstant + C_gd(v) aus C_rss).
- Kanal symmetrisch (Drain/Source vertauschbar, GaN-Rückwärtsleitung automatisch):
  I = β(T)/n·[softplus(V_gs−V_th)^n − softplus(V_gd−V_th)^n],  softplus(x)=s·ln(1+e^(x/s))
  R_on(T) = 1/(β(T)·V_ov^(n−1)) → β(T) = β25 / r_norm(T).
- SiC: zusätzliche Bodydiode (Shockley + R_s), Fit auf die Kennlinie im dritten Quadranten.
- Gehäuseinduktivitäten L_d, L_s, L_g als Parameter (Default 0, aus Layout/FastHenry in Stufe 5).

Ausgabe: ngspice-Subcircuit mit B-Quellen (ddt(Q(v))).
"""
from __future__ import annotations

import dataclasses as dc
from pathlib import Path

import numpy as np
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2 (FEMMT pins) has only trapz
import yaml
from scipy.optimize import least_squares

from lepy import paths


def pts(node):
    if node is None:
        return None
    if isinstance(node, dict):
        node = node.get("points")
    return np.array(node, dtype=float) if node is not None else None


def lncosh(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2 * ax)) - np.log(2.0)


def softplus(x, s=0.05):
    return s * np.logaddexp(0.0, x / s)


@dc.dataclass
class CossModel:
    c_inf: float
    dc: np.ndarray
    vk: np.ndarray
    wk: np.ndarray

    def C(self, v):
        v = np.asarray(v, float)
        return self.c_inf + sum(d * 0.5 * (1 - np.tanh((v - a) / w)) for d, a, w in zip(self.dc, self.vk, self.wk))

    def Q(self, v):
        v = np.asarray(v, float)
        return self.c_inf * v + sum(d * 0.5 * (v - w * (lncosh((v - a) / w) - lncosh(a / w)))
                                    for d, a, w in zip(self.dc, self.vk, self.wk))

    def E(self, v):
        """E_oss(V) = ∫0^V u·C(u) du (numerisch, fein)."""
        v = np.atleast_1d(np.asarray(v, float))
        out = []
        for vv in v:
            u = np.linspace(0, vv, 4001)
            out.append(_trapz(u * self.C(u), u))
        return np.array(out)

    def spice_q(self, var="V(d,s)"):
        """Ladungsausdruck für ngspice (lncosh numerisch stabil)."""
        def lc(x):
            return f"(abs({x})+ln(1+exp(-2*abs({x})))-0.6931471805599453)"
        terms = [f"{self.c_inf:.6e}*({var})"]
        for d, a, w in zip(self.dc, self.vk, self.wk):
            x = f"(({var})-{a:.6e})/{w:.6e}"
            terms.append(f"{d:.6e}*0.5*(({var})-{w:.6e}*({lc(x)}-{float(lncosh(a / w)):.12e}))")
        return " + ".join(terms)


def fit_coss(Qpts, Epts, Cpts, vmax, K=3, anchors=(), vmin=0.0):
    """Fit der Q(v)-Funktion. Gewichte: Q, E je 1 (relativ, nur V ≥ vmin), C 0.2 (log), Tabellenanker 3.
    anchors: [("Q"|"E", V, Wert), ...]"""
    vs = []
    if Cpts is not None:
        vs = Cpts[:, 0]
    c_hi = Cpts[0, 1] if Cpts is not None else (Qpts[1, 1] / Qpts[1, 0] * 2)
    c_lo = Cpts[-1, 1] if Cpts is not None else (Qpts[-1, 1] - Qpts[-2, 1]) / (Qpts[-1, 0] - Qpts[-2, 0])
    # Startwerte: Stufen bei 0.05, 0.15, 0.4 · vmax
    V0 = np.array([0.03, 0.12, 0.35, 0.08])[:K] * vmax
    W0 = np.array([0.02, 0.06, 0.15, 0.03])[:K] * vmax
    D0 = np.array([0.5, 0.3, 0.2, 0.1])[:K] * max(c_hi - c_lo, c_lo * 0.1)
    x0 = np.r_[np.log(c_lo), np.log(D0), V0 / vmax, np.log(W0 / vmax)]

    def unpack(x):
        return CossModel(np.exp(x[0]), np.exp(x[1:1 + K]), x[1 + K:1 + 2 * K] * vmax, np.exp(x[1 + 2 * K:1 + 3 * K]) * vmax)

    def res(x):
        m = unpack(x)
        r = []
        if Qpts is not None:
            q = Qpts[Qpts[:, 0] > max(vmin, 0)]
            r += list((m.Q(q[:, 0]) - q[:, 1]) / q[:, 1])
        if Epts is not None:
            e = Epts[Epts[:, 0] > max(vmin, 0)]
            r += list((m.E(e[:, 0]) - e[:, 1]) / e[:, 1])
        for kind, va, val in anchors:
            r.append(3.0 * ((m.Q(va) if kind == "Q" else m.E([va])[0]) - val) / val)
        if Cpts is not None:
            c = Cpts[Cpts[:, 0] > 0]
            r += list(0.2 * np.log(m.C(c[:, 0]) / c[:, 1]))
        return np.array(r)

    # Physikalische Grenzen (Regularisierung): Stufen bei V ≥ 0, Breite ≥ 1 % V_max, Höhe ≤ 5·C(0)
    cmax = np.log(5 * c_hi)
    lb = np.r_[-40, [-40] * K, [0.0] * K, [np.log(1e-2)] * K]
    ub = np.r_[cmax, [cmax] * K, [1.2] * K, [np.log(1.0)] * K]
    sol = least_squares(res, np.clip(x0, lb + 1e-9, ub - 1e-9), bounds=(lb, ub), x_scale="jac", max_nfev=4000)
    return unpack(sol.x), sol


@dc.dataclass
class Device:
    part: str
    tech: str
    side: str
    vds_max: float
    vth: float
    vgs_on: float
    vgs_off: float
    r25: float
    sig: float                # Breite des tanh-Gate-Übergangs (V)
    rnorm_T: np.ndarray       # [[T_C, r_norm]]
    coss: CossModel
    cgs: float
    crss: CossModel | None
    diode: dict | None        # {Is, N, Rs}: SiC-Bodydiode bzw. GaN-Rückwärtsleitung bei V_GS,off
    rth_jc: float
    raw: dict

    # ---------- Kanal ----------
    def rnorm(self, T):
        return np.interp(T, self.rnorm_T[:, 0], self.rnorm_T[:, 1])

    def rpoly(self):
        """R_DS(on)(T) als kubisches Polynom über die Datenblattpunkte (für SPICE)."""
        return np.polyfit(self.rnorm_T[:, 0], self.rnorm_T[:, 1] * self.r25, 3)

    def ron_T(self, T):
        return np.polyval(self.rpoly(), T)

    def gate_factor(self, vgs):
        return 0.5 * (1 + np.tanh((np.asarray(vgs, float) - self.vth) / self.sig))

    def ids(self, vgs, vds, T=25.0):
        """Kanal: ohmsch in beiden Quadranten, Gate-Übergang tanh-förmig (Spec 1.3)."""
        return np.asarray(vds, float) / self.ron_T(T) * self.gate_factor(vgs)

    def solve_vds(self, i, T=25.0, vgs=None):
        vgs = self.vgs_on if vgs is None else vgs
        lo, hi = -50.0, 50.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if self.ids(vgs, mid, T) + self.idiode(mid, T) > i:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def idiode(self, vds, T=25.0):
        """Strom D→S der Bodydiode (negativ bei Rückwärtsleitung); ohne R_s (nur Kennlinie für Fit/Checks)."""
        if not self.diode:
            return 0.0 * vds
        d = self.diode
        vsd = -np.asarray(vds, float)
        # implizit mit Rs: i = Is(exp((vsd - i Rs)/(N Vt))-1) → hier Näherung über Fixpunkt
        Vt = 0.02585 * (273.15 + T) / 298.15
        i = np.zeros_like(vsd)
        for _ in range(60):
            i = d["Is"] * np.expm1(np.clip((vsd - i * d["Rs"]) / (d["N"] * Vt), -50, 50))
            i = np.maximum(i, -d["Is"])
        return -i

    # ---------- SPICE ----------
    def subckt(self, name=None, Ld=0.0, Ls=0.0, Lg=0.0, Tj=25.0):
        name = name or self.part
        rp = self.rpoly()
        lines = [f"* Eigenmodell {self.part} ({self.tech}) – generiert von dab.devices.model",
                 f"* Pins: d g s  | Parameter: TJ (°C)",
                 f".subckt {name} d g s TJ={Tj}"]
        # Gehäuseinduktivitäten
        def ind(tag, a, b, L):
            # L=0: ideale Verbindung über 0-V-Quelle (ein 1-µΩ-Widerstand ergab fs-Zeitkonstanten mit C_oss, D-012)
            return f"L{tag} {a} {b} {L:.4e}" if L > 0 else f"V{tag} {a} {b} 0"
        lines += [ind("d", "d", "di", Ld), ind("s", "s", "si", Ls), ind("g", "g", "gi", Lg)]
        # Kanal (D-012): I = V_ds / R_on(T) · ½(1+tanh((V_gs−V_th)/σ)); symmetrisch, keine Sättigung.
        # Rückwärtsleitung im Aus-Zustand über das Diodenelement (GaN: Kennlinie bei V_GS,off; SiC: Bodydiode).
        ron = f"({rp[0]:.8e}*TJ*TJ*TJ+{rp[1]:.8e}*TJ*TJ+{rp[2]:.8e}*TJ+{rp[3]:.8e})"
        ch = f"V(di,si)/{ron}*0.5*(1+tanh((V(gi,si)-{self.vth:.4f})/{self.sig:.4f}))"
        lines.append(f"Bch di si I={{{ch}}}")
        # C_oss = C_ds + C_gd: der D-S-Zweig trägt Q_oss − Q_rss (sonst wird C_gd doppelt gezählt)
        # Ladungs-Sense-Kreis (statt ddt()): Bq erzeugt U = Q·1e9 (1 V ≙ 1 nC), echter 1-nF-Kondensator
        # differenziert mit SPICE-Integrator/LTE-Kontrolle, F speist i = dQ/dt zwischen den Knoten ein.
        qds = self.coss.spice_q('V(di,si)')
        if self.crss is not None:
            qds = f"{qds} - ({self.crss.spice_q('V(di,si)')})"
        # Native ladungsbasierte Kondensatoren von ngspice (C… Q='Q(v)'): Integration durch SPICE selbst,
        # ladungserhaltend. (ddt()-B-Quellen und der Sense-Kreis waren in schwimmenden Brücken nicht robust, D-012.)
        lines.append(f"Cqds di si Q='{qds}'")
        if self.crss is not None:
            lines.append(f"Cqgd di gi Q='{self.crss.spice_q('V(di,gi)')}'")
        lines.append(f"Cgs gi si {self.cgs:.4e}")
        if self.diode:
            d = self.diode
            lines.append(f"Dbody si di DBODY_{name}")  # SiC: Bodydiode, GaN: Ersatz der Rückwärtsleitung bei V_GS,off
            lines.append(f".model DBODY_{name} D(IS={d['Is']:.4e} N={d['N']:.4f} RS={d['Rs']:.4e} TT=0 CJO=0)")
        lines.append("Rleak di si 1e9")
        lines.append(f".ends {name}")
        return "\n".join(lines) + "\n"


def table_anchors(oc):
    """Tabellenwerte Q_oss_typ_<V>V, E_oss_typ_<V>V, C_o_er/C_o_tr (Bezugsspannung = V aus Q_oss_typ-Schlüssel)."""
    import re
    a = []; vref = None
    for k, v in oc.items():
        m = re.match(r"(Q|E)_oss_typ_(\d+)V", k)
        if m and v:
            a.append((m.group(1), float(m.group(2)), float(v))); vref = float(m.group(2))
    if vref:
        if oc.get("C_o_er") and not any(x[0] == "E" for x in a):
            a.append(("E", vref, 0.5 * float(oc["C_o_er"]) * vref ** 2))
        if oc.get("C_o_tr") and not any(x[0] == "Q" for x in a):
            a.append(("Q", vref, float(oc["C_o_tr"]) * vref))
    return a


def drive_levels(d):
    tech = d["technology"]; g = d.get("gate", {})
    if tech.startswith("SiC"):
        on = 18.0
        off = -3.0 if d["manufacturer"].lower().startswith("onsemi") else -3.0
    elif d.get("side") == "HV":   # CoolGaN G5 650 V: stromgesteuert, effektiv ~3 V
        on, off = 3.0, 0.0
    else:                          # GaN 100 V: 5 V / 0 V
        on, off = 5.0, 0.0
    return on, off


def build(part: str) -> Device:
    d = yaml.safe_load(open(paths.semi(part) / "data.yaml"))
    oc = d.get("output_charge", {}); cap = d.get("capacitances", {}); tq = d.get("third_quadrant", {})
    vmax = float(d["ratings"]["V_DS_max"])
    Q = pts(oc.get("Q_oss_at")); E = pts(oc.get("E_oss_at")); C = pts(cap.get("C_oss_curve"))
    coss, _ = fit_coss(Q, E, C, vmax, anchors=table_anchors(oc), vmin=0.05 * vmax)
    Crss = pts(cap.get("C_rss_curve"))
    crss = None
    if Crss is not None:
        # Q_gd aus integriertem C_rss (nur Kurve), Fit mit gleicher Funktionsform
        u = np.linspace(0, Crss[-1, 0], 400); cu = np.exp(np.interp(u, Crss[:, 0], np.log(Crss[:, 1])))
        qcum = np.r_[0, np.cumsum(0.5 * (cu[1:] + cu[:-1]) * np.diff(u))]
        crss, _ = fit_coss(np.c_[u[::40], qcum[::40]], None, Crss, vmax)
    Ciss = pts(cap.get("C_iss_curve"))
    cgs = float(np.median(Ciss[:, 1]) - (np.median(Crss[:, 1]) if Crss is not None else 0)) if Ciss is not None else float(cap.get("at_V", {}).get("C_iss", 1e-9))
    on, off = drive_levels(d)
    vth = float(d["gate"]["V_th_typ"])
    r25 = float(d["r_ds_on"]["typ_25C"])
    rn = pts(d["r_ds_on"].get("vs_Tj"))
    if rn is None:
        rn = np.array([[25, 1.0], [150, float(d["r_ds_on"].get("typ_150C", r25 * 1.6)) / r25]])
    rn = rn[np.argsort(rn[:, 0])]
    rn[:, 1] = rn[:, 1] / np.interp(25.0, rn[:, 0], rn[:, 1])
    # Rückwärtsleitung im Aus-Zustand: Diodenelement, Fit auf die Kennlinie im dritten Quadranten
    #   GaN: bei V_GS = 0 V (= V_GS,off der Ansteuerung), SiC: Bodydiode (Kurve bei V_GS = −3 V bzw. 0 V)
    curve = pts(tq.get("curve_VGS0_25C")) if tq.get("curve_VGS0_25C") is not None else pts(tq.get("curve"))
    diode = None
    if curve is not None:
        c = curve[curve[:, 0] > 0.5]
        Vt = 0.02585
        def resd(x):
            lis, N, rs = x
            v = N * Vt * np.log(c[:, 0] / np.exp(lis) + 1) + c[:, 0] * rs
            return (v - c[:, 1]) / c[:, 1]
        sol = least_squares(resd, [np.log(1e-12), 1.5, 0.02], bounds=([np.log(1e-40), 1.0, 0], [np.log(1e-9), 2.0, 1]))  # Is ≤ 1 nA, N ≤ 2 (physikalisch, D-036)
        diode = {"Is": float(np.exp(sol.x[0])), "N": float(sol.x[1]), "Rs": float(sol.x[2]),
                 "fit_maxdev": float(np.max(np.abs(resd(sol.x))))}
    # tanh-Breite: Aus-Zustand bei V_GS = 0 muss < 1e-10·G_on sein → σ ≤ V_th/12 (sonst Leckstrom, D-012)
    sig = min(0.1 * max(on - vth, 0.5), vth / 12.0)  # bezogen auf V_GS = 0 (Datenblatt-Messbedingung)
    dev = Device(part=part, tech=d["technology"], side=d.get("side", ""), vds_max=vmax, vth=vth, vgs_on=on,
                  vgs_off=off, r25=r25, sig=sig, rnorm_T=rn, coss=coss, cgs=max(cgs, 1e-12), crss=crss,
                  diode=diode, rth_jc=float(d.get("thermal", {}).get("R_th_jc", 1.0)), raw=d)
    return dev
