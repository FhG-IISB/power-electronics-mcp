"""Electro-thermal fixed point: losses depend on temperature, temperature on losses.

    res = loop(thermal, losses, T0={"hs": 80, "ls": 80}, tol=0.2)
    thermal(P: dict) -> dict of temperatures (must contain the keys losses() reads, e.g. T_j per switch, T_cu)
    losses(T: dict) -> dict of powers (keys thermal() reads, e.g. per switch and per copper layer)
Plain successive substitution with optional under-relaxation; converges in 2–4 passes for cells far from runaway.
Runaway check (SiC R_DS(on) rises with T): if the temperature increments do not shrink (ratio ≥ 1 for two passes) or any
temperature exceeds T_abort, the loop stops with converged=False and reason — thermal runaway is a RESULT, not an error."""

from __future__ import annotations


def loop(
    thermal, losses, T0: dict, tol=0.2, max_pass=20, relax=1.0, T_abort=400.0, keys=None
):
    T = dict(T0)
    hist = []
    d_prev = None
    grow = 0
    for k in range(1, max_pass + 1):
        P = losses(T)
        Tn = thermal(P)
        ks = keys or [x for x in T0 if x in Tn]
        d = max(abs(Tn[x] - T[x]) for x in ks)
        hist.append({"pass": k, "P": dict(P), "T": {x: Tn[x] for x in ks}, "dT": d})
        if any(Tn[x] > T_abort for x in ks):
            return {
                "converged": False,
                "reason": f"T > {T_abort} °C (runaway)",
                "T": Tn,
                "P": P,
                "passes": k,
                "history": hist,
            }
        if d < tol:
            return {
                "converged": True,
                "reason": "",
                "T": Tn,
                "P": P,
                "passes": k,
                "history": hist,
            }
        if d_prev is not None and d >= d_prev:
            grow += 1
            if grow >= 2:
                return {
                    "converged": False,
                    "reason": "increments not shrinking (runaway or oscillation)",
                    "T": Tn,
                    "P": P,
                    "passes": k,
                    "history": hist,
                }
        d_prev = d
        T = {x: T.get(x, Tn[x]) + relax * (Tn[x] - T.get(x, Tn[x])) for x in Tn}
    return {
        "converged": False,
        "reason": "max passes",
        "T": T,
        "P": P,
        "passes": max_pass,
        "history": hist,
    }
