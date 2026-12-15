"""ZVS-Umladung als Anfangswertproblem (D-051) statt Ladungsbilanz mit konstantem Strom.

Während der Totzeit lädt der Strom in L_σ die Ausgangskapazitäten der umschaltenden Zweige um. Gleichzeitig ändert sich
der Strom, weil an L_σ die Differenz der Brückenspannungen liegt:
    L_σ · di/dt = u − w          (u: HV-Brückenspannung, w = n·v_S, beide primärbezogen)
HV-Seite schaltet:  du/dt = −m · i / C_Zweig(v)         (m = 1 oder 2 gleichzeitig schaltende Zweige)
LV-Seite schaltet:  dv_S/dt = +m · n · i / C_Zweig,LV(v)
C_Zweig(v) = k · (C_oss(v) + C_oss(V − v)) für k parallele Bauteile je Position (Eigenmodell-C(v), ladungstreu).
Die Umladung ist abgeschlossen, wenn die Brückenspannung ihren Zielwert erreicht; kehrt der Strom vorher um, bleibt
sie stehen bzw. schwingt zurück. Ergebnis: Restspannung je Zweig beim Einschalten (bezogen auf die Zweigspannung).
Gültig, solange die Partner-Brücke während der Umladung geklemmt ist; im Dead-Band (Phasenshift ≲ Totzeit + Verzögerungen,
beide Brücken gleichzeitig in Totzeit) ist die Einzel-Flanken-Analyse ungültig → periodisches Modell `lepy.dab.cycle[_vec]`
(dab.sps-zvs-load-limit).
"""
import numpy as np
from .analytic import waveform, bridge_events


def transition(i0, L, side, u0, u1, w_or_u, V, Cleg, n=1.0, m=1, t_dead=200e-9, dt=0.05e-9):
    """Eine Flanke integrieren. side 'HV': u läuft u0→u1, w fest. side 'LV': v_S läuft u0→u1 (LV-Werte), u fest.
    Rückgabe: (Restspannung je Zweig / V, Umladezeit oder None, Strom am Ende)."""
    i = i0; x = u0; t = 0.0; sgn = np.sign(u1 - u0); span = abs(u1 - u0) / m     # Spannungshub je Zweig
    t_done = None
    while t < t_dead:
        vleg = np.clip(abs(x - u0) / m, 0, V)
        C = Cleg(vleg)
        if side == "HV":
            dx = -m * i / C; di = (x - w_or_u) / L
        else:
            dx = m * n * i / C; di = (w_or_u - n * x) / L
        if t_done is not None:                       # Zweig klemmt (Kanal/Rückwärtsleitung), Strom ändert sich weiter
            i += di * dt; t += dt; continue
        x += dx * dt; i += di * dt; t += dt
        if (x - u1) * sgn >= 0:                      # Zielspannung erreicht → ZVS
            x = u1; t_done = t
        if (x - u0) * sgn < 0: x = u0                # nicht unter den Startwert (Rückwärtsleitung des alten Schalters)
    rest = 0.0 if t_done is not None else abs(u1 - x) / m / V
    return float(rest), t_done, float(i)


def edges(V1, V2, n, L, f, a1, a2, phi, dev_hv, dev_lv, kh, kl, dead, t_off=(0.0, 0.0), t_on=0.0):
    """t_off: Ausschaltverzögerung (HV, LV) vom Befehl bis zum Beginn der Umladung; t_on: Zeit vom Einschaltbefehl bis zur Leitung.
    Alle Flanken einer Periode mit Restspannung nach dem Anfangswertproblem und nach der Ladungsbilanz (konstanter Strom).
    dead: dict wie in spice/dab_sys.py (Totzeit je Zweig und Flanke, s)."""
    wf = waveform(V1, V2, n, L, f, a1, a2, phi); ev = bridge_events(a1, a2, phi)
    th, ii = wf["theta"], wf["i"]; T = 1 / f
    i_at = lambda t: float(np.interp(t % (2 * np.pi), th, ii))
    CH = lambda v: kh * (dev_hv.coss.C(v) + dev_hv.coss.C(max(V1 - v, 0)))
    CL = lambda v: kl * (dev_lv.coss.C(v) + dev_lv.coss.C(max(V2 - v, 0)))
    def state(leg, t):
        r, fl = ev[leg]; t %= 2 * np.pi
        return 1.0 if ((r < fl and r <= t < fl) or (r > fl and (t >= r or t < fl))) else 0.0
    def u_of(t):  return V1 * (state("A", t) - state("B", t))
    def w_of(t):  return V2 * (state("C", t) - state("D", t))
    out = []
    # gleichzeitige Ereignisse zusammenfassen
    groups = {}
    for leg, (r, fl) in ev.items():
        for e, t_ in (("r", r), ("f", fl)):
            groups.setdefault(round(t_ % (2 * np.pi), 9), []).append((leg, e))
    for t_, lst in sorted(groups.items()):
        for side in ("HV", "LV"):
            legs = [(l, e) for l, e in lst if (l in "AB") == (side == "HV")]
            if not legs: continue
            m = len(legs); eps = 1e-9
            if side == "HV":
                u0, u1 = u_of(t_ - eps), u_of(t_ + eps); w = n * w_of(t_)
                td = min(dead[l + e] for l, e in legs) + t_on - t_off[0]
                i_s = i_at(t_) + (u0 - w) / L * t_off[0]            # Strom läuft bis zum Beginn der Umladung weiter
                rest, ttr, _ = transition(i_s, L, "HV", u0, u1, w, V1, CH, n, m, max(td, 0))
                Q = 2 * kh * dev_hv.coss.Q(V1); rest_q = max(0.0, 1 - abs(i_at(t_)) * td / Q) if np.sign(-i_at(t_)) == np.sign(u1 - u0) else 1.0
            else:
                u0, u1 = w_of(t_ - eps), w_of(t_ + eps); uu = u_of(t_)
                td = min(dead[l + e] for l, e in legs) + t_on - t_off[1]
                i_s = i_at(t_) + (uu - n * u0) / L * t_off[1]
                rest, ttr, _ = transition(i_s, L, "LV", u0, u1, uu, V2, CL, n, m, max(td, 0))
                Q = 2 * kl * dev_lv.coss.Q(V2); rest_q = max(0.0, 1 - n * abs(i_at(t_)) * td / Q) if np.sign(i_at(t_)) == np.sign(u1 - u0) else 1.0
            out.append({"theta": t_, "legs": "".join(l + e for l, e in legs), "side": side, "i0": i_at(t_),
                        "rest_ode": rest, "t_umlade_ns": None if ttr is None else ttr * 1e9, "rest_ladungsbilanz": rest_q})
    return out
