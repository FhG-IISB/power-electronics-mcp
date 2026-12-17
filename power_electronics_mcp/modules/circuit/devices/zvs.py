"""Standard ZVS evaluation for bridge converters (half bridge, full bridge, DAB, LLC, PSFB) from simulated waveforms.

Per turn-on event of a switch: residual v_ds at the turn-on COMMAND, commutation margin (dead-time reserve), class, estimated
capacitive turn-on energy. Model-independent: the caller passes the command signals (logic, 50 % threshold = nominal instant) and a
`guard` = time before the nominal command at which the device model starts to conduct by itself:
    vendor/physical gate drive: 0 (gate delay keeps the channel off at the command);
    smooth/ideal conductance switch with tanh edge width t_e: ≈ 2.5·t_e (conductance ≈ 2e-5 of full) (else the probe sits where the switch has already discharged C_oss
    itself → false "ZVS", or mid-swing → false "hard").
Definitions:
    t_on   nominal turn-on command of the switch (rising crossing of cmd at 0.5·(lo+hi));   t_probe = t_on − guard
    t_off  last falling command of the complementary switch of the same leg before t_on (start of the dead time)
    v_res  |v_ds| at the last sample before t_probe (left value; v_ds collapses right after turn-on) — residual voltage
    t_done first time after t_off with |v_ds| ≤ tol·V_bus (commutation finished); margin = t_probe − t_done (> 0: reserve; −inf: never finished; None: t_off outside the data)
    class  "zvs" if v_res ≤ tol·V_bus, "partial" if v_res ≤ 0.5·V_bus, else "hard"
    E_on   capacitive turn-on energy estimate: linear C_oss: C·v_res² (own E_oss(v_res) + recharging the complement); with a
           Q_oss(V) table: E_oss(v) + V_bus·(Q(V_bus) − Q(V_bus − v)) − (E_oss(V_bus) − E_oss(V_bus − v)).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ZvsEvent:
    switch: str
    t_on: float
    t_off_compl: float | None
    v_res: float
    v_res_rel: float
    margin: (
        float | None
    )  # s; −inf = commutation never finished before the probe; None = unknown (window edge)
    cls: str
    E_on: float | None  # J; None without C_oss / Q_oss


def _crossings(t, x, level, rising=True):
    a, b = x[:-1], x[1:]
    k = (
        np.where((a < level) & (b >= level))[0]
        if rising
        else np.where((a >= level) & (b < level))[0]
    )
    return t[k] + (level - a[k]) * (t[k + 1] - t[k]) / np.where(
        b[k] != a[k], b[k] - a[k], 1.0
    )


def _cap_energy(v, V, c_oss=None, qoss=None):
    if qoss is not None:  # (V_table, Q_table), Q(0) = 0, ascending V
        vv, qq = (np.asarray(x, float) for x in qoss)
        Q = lambda u: float(np.interp(u, vv, qq))

        def E(u):  # E_oss(u) = ∫_0^u v dQ
            g = np.linspace(0.0, u, 400)
            return float(
                np.trapezoid(g, np.interp(g, vv, qq))
            )  # np.trapz removed in numpy ≥ 2.4

        return E(v) + V * (Q(V) - Q(V - v)) - (E(V) - E(V - v))
    if c_oss is not None:
        return c_oss * v * v
    return None


def evaluate(
    t,
    switches: dict,
    v_bus: float,
    *,
    guard: float = 0.0,
    tol: float = 0.05,
    t_from: float | None = None,
    c_oss: float | None = None,
    qoss=None,
) -> list[ZvsEvent]:
    """switches: {name: dict(vds=array, cmd=array, compl=<name of the complementary switch>, lo=0, hi=1)} on the common time axis t.
    Events with t_on ≥ t_from (default: all). Returns one ZvsEvent per turn-on command."""
    t = np.asarray(t, float)
    keep = np.concatenate([[True], np.diff(t) > 0])  # SPICE repeats time points
    t = t[keep]
    sig = {}
    for nm, s in switches.items():
        lo, hi = s.get("lo", 0.0), s.get("hi", 1.0)
        sig[nm] = (
            np.asarray(s["vds"], float)[keep],
            np.asarray(s["cmd"], float)[keep],
            0.5 * (lo + hi),
            s.get("compl"),
        )
    out = []
    for nm, (vds, cmd, lev, compl) in sig.items():
        offs = (
            _crossings(t, sig[compl][1], sig[compl][2], rising=False)
            if compl in sig
            else np.array([])
        )
        for ton in _crossings(t, cmd, lev, rising=True):
            if t_from is not None and ton < t_from:
                continue
            tp = ton - guard
            if tp <= t[0]:
                continue
            k = (
                int(np.searchsorted(t, tp, side="left")) - 1
            )  # last sample BEFORE the probe: v_ds collapses right after turn-on
            v_res = abs(float(vds[max(k, 0)]))
            prev = offs[offs < tp]
            toff = float(prev[-1]) if len(prev) else None
            margin = None  # unknown: complement turned off before the data window
            if toff is not None:
                m = (t >= toff) & (t <= tp) & (np.abs(vds) <= tol * v_bus)
                margin = (
                    float(tp - t[np.argmax(m)]) if m.any() else float("-inf")
                )  # −inf: commutation never finished
            rel = v_res / v_bus
            cls = "zvs" if rel <= tol else "partial" if rel <= 0.5 else "hard"
            out.append(
                ZvsEvent(
                    nm,
                    float(ton),
                    toff,
                    v_res,
                    rel,
                    margin,
                    cls,
                    _cap_energy(v_res, v_bus, c_oss, qoss),
                )
            )
    return sorted(out, key=lambda e: e.t_on)


def summary(events: list[ZvsEvent], duration: float | None = None) -> dict:
    """Worst case per switch and overall; P_on_cap = Σ E_on / duration (duration = evaluated time span, e.g. n periods · T)."""
    order = ["zvs", "partial", "hard"]
    per = {}
    for e in events:
        w = per.setdefault(
            e.switch,
            dict(n=0, v_res_max=0.0, margin_min=float("inf"), cls="zvs", E_on_sum=0.0),
        )
        w["n"] += 1
        w["v_res_max"] = max(w["v_res_max"], e.v_res)
        if e.margin is not None:
            w["margin_min"] = min(w["margin_min"], e.margin)
        w["cls"] = max(w["cls"], e.cls, key=order.index)
        w["E_on_sum"] += e.E_on or 0.0
    if not per:
        return {}
    res = dict(
        per_switch=per,
        v_res_max=max(w["v_res_max"] for w in per.values()),
        margin_min=min(w["margin_min"] for w in per.values()),
        cls=max((w["cls"] for w in per.values()), key=order.index),
    )
    if duration:
        res["P_on_cap"] = sum(w["E_on_sum"] for w in per.values()) / duration
    return res


def as_dicts(events):
    return [asdict(e) for e in events]
