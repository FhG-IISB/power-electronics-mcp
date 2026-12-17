"""Periodic time-domain DAB model with output-capacitance transitions. Fast replacement for SPICE system simulation for ZVS questions.

Modeled:
  - L_σ (referred to the primary) with series resistance, ideal transformer (n)
  - per leg: node voltage v ∈ [0, V]; switch top/bottom conducting → v clamped; both off → dv/dt = i_node / C_leg(v),
    C_leg(v) = k·(C_oss(v) + C_oss(V − v)); overshooting the rail → clamped by reverse conduction (loss V_SD·|i|)
  - gate windows as in the SPICE testbench (edge + dead time), turn-off delay t_off, turn-on delay t_on
  - hard turn-on at residual voltage v_r: loss 2k·E_oss(v_r) + ½·v_r·|i|·t_ü (as in the loss model), node jumps to the rail
Returns: power, RMS current, loss breakdown, residual voltage per edge.
"""

import numpy as np

from .analytic import bridge_events, waveform


def simulate(
    V1,
    V2,
    n,
    L,
    f,
    a1,
    a2,
    phi,
    dev_hv,
    dev_lv,
    kh,
    kl,
    dead,
    R=0.0,
    t_off=(8e-9, 19e-9),
    t_on=5e-9,
    periods=30,
    dt=0.1e-9,
    ron_hv=None,
    ron_lv=None,
    vsd=(3.0, 2.0),
    t_ue=5e-9,
):
    T = 1 / f
    ev = bridge_events(a1, a2, phi)
    ron_hv = ron_hv if ron_hv is not None else dev_hv.r25 * 1.3
    ron_lv = ron_lv if ron_lv is not None else dev_lv.r25 * 1.3
    legs = {}
    for leg, (tr_, tf_) in ev.items():
        hv = leg in "AB"
        V = V1 if hv else V2
        k = kh if hv else kl
        dv = dev_hv if hv else dev_lv
        tr, tf = tr_ / (2 * np.pi) * T, tf_ / (2 * np.pi) * T
        if tf < tr:
            tf += T
        to = t_off[0] if hv else t_off[1]
        legs[leg] = dict(
            hv=hv,
            V=V,
            k=k,
            dev=dv,
            up=(tr + dead[leg + "r"] + t_on, tf + to),
            lo=(tf + dead[leg + "f"] + t_on, tr + T + to),
            v=0.0,
            state=None,
            edge_r=tr,
            edge_f=tf,
        )
    # Node-current sign (current from the transformer into the node): A −i, B +i, C +n·i, D −n·i
    sgn = {"A": -1.0, "B": 1.0, "C": n, "D": -n}

    def on(win, t):
        a, b = win
        t = t % T
        a0, b0 = a % T, b % T
        if (b - a) >= T:
            return True
        return (a0 <= t < b0) if a0 < b0 else (t >= a0 or t < b0)

    # Initial state from the ideal waveform
    i = float(waveform(V1, V2, n, L, f, a1, a2, phi)["i"][0])
    for lg in legs.values():
        lg["v"] = lg["V"] if on(lg["up"], 0.0) else 0.0
    Cf = {
        lg: (
            lambda v, d=legs[lg]: float(
                d["k"] * (d["dev"].coss.C(v) + d["dev"].coss.C(max(d["V"] - v, 0.0)))
            )
        )
        for lg in legs
    }
    nsteps = int(round(periods * T / dt))
    rec_from = nsteps - int(round(2 * T / dt))
    E_hard = 0.0
    E_diode = 0.0
    E_cond = 0.0
    E_R = 0.0
    E_in = 0.0
    E_out = 0.0
    i2 = 0.0
    ipk = 0.0
    events = []
    prev = {lg: None for lg in legs}
    for s in range(nsteps):
        t = s * dt
        rec = s >= rec_from
        for name, lg in legs.items():
            st = "up" if on(lg["up"], t) else ("lo" if on(lg["lo"], t) else None)
            if st != prev[name] and st is not None:  # Turn-on: check residual voltage
                target = lg["V"] if st == "up" else 0.0
                vr = abs(target - lg["v"])
                if rec:
                    events.append(
                        {"leg": name, "sw": st, "t": t % T, "v_rest": vr / lg["V"]}
                    )
                    E_hard += (
                        2 * lg["k"] * float(np.ravel(lg["dev"].coss.E(vr))[0])
                        + 0.5 * vr * abs(sgn[name] * i) * t_ue
                    )
                lg["v"] = target
            prev[name] = st
            lg["state"] = st
        # Knotendynamik
        for name, lg in legs.items():
            inode = sgn[name] * i
            if lg["state"] == "up":
                lg["v"] = lg["V"]
            elif lg["state"] == "lo":
                lg["v"] = 0.0
            else:
                lg["v"] += inode / Cf[name](min(max(lg["v"], 0.0), lg["V"])) * dt
                if lg["v"] > lg["V"]:
                    lg["v"] = lg["V"]
                    if rec:
                        E_diode += vsd[0 if lg["hv"] else 1] * abs(inode) * dt
                elif lg["v"] < 0:
                    lg["v"] = 0.0
                    if rec:
                        E_diode += vsd[0 if lg["hv"] else 1] * abs(inode) * dt
        u = legs["A"]["v"] - legs["B"]["v"]
        w = legs["C"]["v"] - legs["D"]["v"]
        di = (u - n * w - R * i) / L * dt
        if rec:
            E_in += u * i * dt
            E_out += n * w * i * dt
            E_R += R * i * i * dt
            i2 += i * i * dt
            ipk = max(ipk, abs(i))
            E_cond += (2 * ron_hv / kh * i * i + 2 * ron_lv / kl * (n * i) ** 2) * dt
        i += di
    Tw = 2 * T
    return {
        "P_ein": E_in / Tw,
        "P_aus": E_out / Tw,
        "Irms": float(np.sqrt(i2 / Tw)),
        "Ipk": ipk,
        "P_hart": E_hard / Tw,
        "P_diode": E_diode / Tw,
        "P_leit": E_cond / Tw,
        "P_R": E_R / Tw,
        "events": events,
    }
