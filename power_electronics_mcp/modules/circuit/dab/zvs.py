"""ZVS transition as an initial-value problem instead of a charge balance with constant current.

During the dead time the current in L_σ charges the output capacitances of the switching legs. At the same time the
current changes because the difference of the bridge voltages appears across L_σ:
    L_σ · di/dt = u − w          (u: HV bridge voltage, w = n·v_S, both referred to the primary)
HV side switches:  du/dt = −m · i / C_leg(v)         (m = 1 or 2 simultaneously switching legs)
LV side switches:  dv_S/dt = +m · n · i / C_leg,LV(v)
C_leg(v) = k · (C_oss(v) + C_oss(V − v)) for k parallel devices per position (device model C(v), charge-conserving).
The transition is complete when the bridge voltage reaches its target; if the current reverses first, the transition
stalls or swings back. Result: residual voltage per leg at turn-on (referred to the leg voltage).
Valid while the partner bridge is clamped during the transition; in the dead-band (phase shift ≲ dead time + delays,
both bridges in dead time simultaneously) the single-edge analysis is invalid → periodic model `power_electronics_mcp.modules.circuit.dab.cycle[_vec]`.
"""

import numpy as np

from .analytic import bridge_events, waveform


def transition(
    i0, L, side, u0, u1, w_or_u, V, Cleg, n=1.0, m=1, t_dead=200e-9, dt=0.05e-9
):
    """Integrate one edge. side 'HV': u runs u0→u1, w fixed. side 'LV': v_S runs u0→u1 (LV values), u fixed.
    Returns: (residual voltage per leg / V, transition time or None, current at the end)."""
    i = i0
    x = u0
    t = 0.0
    sgn = np.sign(u1 - u0)
    span = abs(u1 - u0) / m  # voltage swing per leg
    t_done = None
    while t < t_dead:
        vleg = np.clip(abs(x - u0) / m, 0, V)
        C = Cleg(vleg)
        if side == "HV":
            dx = -m * i / C
            di = (x - w_or_u) / L
        else:
            dx = m * n * i / C
            di = (w_or_u - n * x) / L
        if (
            t_done is not None
        ):  # leg clamps (channel/reverse conduction), current keeps changing
            i += di * dt
            t += dt
            continue
        x += dx * dt
        i += di * dt
        t += dt
        if (x - u1) * sgn >= 0:  # target voltage reached → ZVS
            x = u1
            t_done = t
        if (x - u0) * sgn < 0:
            x = u0  # not below the start value (reverse conduction of the old switch)
    rest = 0.0 if t_done is not None else abs(u1 - x) / m / V
    return float(rest), t_done, float(i)


def edges(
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
    t_off=(0.0, 0.0),
    t_on=0.0,
):
    """t_off: turn-off delay (HV, LV) from the command to the start of the transition; t_on: time from the turn-on command to conduction.
    All edges of one period with residual voltage from the initial-value problem and from the charge balance (constant current).
    dead: dict of dead time per leg and edge, s."""
    wf = waveform(V1, V2, n, L, f, a1, a2, phi)
    ev = bridge_events(a1, a2, phi)
    th, ii = wf["theta"], wf["i"]
    T = 1 / f
    i_at = lambda t: float(np.interp(t % (2 * np.pi), th, ii))
    CH = lambda v: kh * (dev_hv.coss.C(v) + dev_hv.coss.C(max(V1 - v, 0)))
    CL = lambda v: kl * (dev_lv.coss.C(v) + dev_lv.coss.C(max(V2 - v, 0)))

    def state(leg, t):
        r, fl = ev[leg]
        t %= 2 * np.pi
        return (
            1.0
            if ((r < fl and r <= t < fl) or (r > fl and (t >= r or t < fl)))
            else 0.0
        )

    def u_of(t):
        return V1 * (state("A", t) - state("B", t))

    def w_of(t):
        return V2 * (state("C", t) - state("D", t))

    out = []
    # group simultaneous events
    groups = {}
    for leg, (r, fl) in ev.items():
        for e, t_ in (("r", r), ("f", fl)):
            groups.setdefault(round(t_ % (2 * np.pi), 9), []).append((leg, e))
    for t_, lst in sorted(groups.items()):
        for side in ("HV", "LV"):
            legs = [(l, e) for l, e in lst if (l in "AB") == (side == "HV")]
            if not legs:
                continue
            m = len(legs)
            eps = 1e-9
            if side == "HV":
                u0, u1 = u_of(t_ - eps), u_of(t_ + eps)
                w = n * w_of(t_)
                td = min(dead[l + e] for l, e in legs) + t_on - t_off[0]
                i_s = (
                    i_at(t_) + (u0 - w) / L * t_off[0]
                )  # current keeps flowing until the transition starts
                rest, ttr, _ = transition(
                    i_s, L, "HV", u0, u1, w, V1, CH, n, m, max(td, 0)
                )
                Q = 2 * kh * dev_hv.coss.Q(V1)
                rest_q = (
                    max(0.0, 1 - abs(i_at(t_)) * td / Q)
                    if np.sign(-i_at(t_)) == np.sign(u1 - u0)
                    else 1.0
                )
            else:
                u0, u1 = w_of(t_ - eps), w_of(t_ + eps)
                uu = u_of(t_)
                td = min(dead[l + e] for l, e in legs) + t_on - t_off[1]
                i_s = i_at(t_) + (uu - n * u0) / L * t_off[1]
                rest, ttr, _ = transition(
                    i_s, L, "LV", u0, u1, uu, V2, CL, n, m, max(td, 0)
                )
                Q = 2 * kl * dev_lv.coss.Q(V2)
                rest_q = (
                    max(0.0, 1 - n * abs(i_at(t_)) * td / Q)
                    if np.sign(i_at(t_)) == np.sign(u1 - u0)
                    else 1.0
                )
            out.append(
                {
                    "theta": t_,
                    "legs": "".join(l + e for l, e in legs),
                    "side": side,
                    "i0": i_at(t_),
                    "rest_ode": rest,
                    "t_umlade_ns": None if ttr is None else ttr * 1e9,
                    "rest_ladungsbilanz": rest_q,
                }
            )
    return out
