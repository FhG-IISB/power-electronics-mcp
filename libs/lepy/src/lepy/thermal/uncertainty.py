"""Uncertainty propagation for thermal (or any fast) models: Latin hypercube sampling, percentile bands, tornado sensitivities.

    params = [Param("k_tim", 3.0, "lognormal", 1.3), Param("void", 0.1, "uniform", lo=0.0, hi=0.25), ...]
    S = propagate(model, params, n=2000)      # model(dict) -> dict of outputs
    band(S["R_jc_hs"])                         # P5, P50, P95
    tornado(model, params, "T_j_hs")           # one-at-a-time swing between each parameter's P5 and P95

Distributions: normal (spread = relative sd), lognormal (spread = geometric sd factor, nominal = median),
uniform (lo, hi), triangular (lo, mode = nominal, hi), fixed. Seeded → reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Param:
    name: str
    nominal: float
    dist: str = "fixed"
    spread: float = 0.0
    lo: float | None = None
    hi: float | None = None
    source: str = ""          # where the band comes from (datasheet, literature, assumption A-xxx)

    def ppf(self, u):
        u = np.asarray(u, float)
        if self.dist == "fixed":
            return np.full_like(u, self.nominal)
        if self.dist == "normal":
            return self.nominal * (1 + self.spread * stats.norm.ppf(u))
        if self.dist == "lognormal":
            return self.nominal * np.exp(np.log(self.spread) * stats.norm.ppf(u))
        if self.dist == "uniform":
            return self.lo + (self.hi - self.lo) * u
        if self.dist == "triangular":
            c = (self.nominal - self.lo) / (self.hi - self.lo)
            return stats.triang.ppf(u, c, loc=self.lo, scale=self.hi - self.lo)
        raise ValueError(self.dist)


def lhs(params, n, seed=1):
    rng = np.random.default_rng(seed)
    cols = {}
    for p in params:
        u = (rng.permutation(n) + rng.random(n)) / n
        cols[p.name] = p.ppf(u)
    return [{k: float(v[i]) for k, v in cols.items()} for i in range(n)]


def propagate(model, params, n=1000, seed=1):
    out = {}
    for s in lhs(params, n, seed):
        for k, v in model(s).items():
            out.setdefault(k, []).append(v)
    return {k: np.asarray(v) for k, v in out.items()}


def band(x, q=(5, 50, 95)):
    return tuple(float(v) for v in np.percentile(x, q))


def tornado(model, params, output, q=(0.05, 0.95)):
    """[(name, out_at_lo, out_at_hi, swing)] sorted by |swing|, others at nominal."""
    base = {p.name: p.nominal for p in params}
    rows = []
    for p in params:
        if p.dist == "fixed":
            continue
        lo, hi = (float(p.ppf(qq)) for qq in q)
        o_lo = model({**base, p.name: lo})[output]
        o_hi = model({**base, p.name: hi})[output]
        rows.append((p.name, o_lo, o_hi, o_hi - o_lo))
    return sorted(rows, key=lambda r: -abs(r[3]))
