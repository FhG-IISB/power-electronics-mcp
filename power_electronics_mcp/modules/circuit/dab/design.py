"""DAB modulation design on levels 2/3: pick the modulation per operating point by TOTAL loss.

Building blocks
  L1Table(npz)           level-1 optima (power_electronics_mcp.modules.circuit.dab.modulation sweep) as candidate source: (d, p_rel) → angle sets of all families/objectives
  DesignModel(D, lut_root, Lfac, ffac)
                         one design (dict): devices (power_electronics_mcp.modules.circuit.devices.model), switching-loss LUTs
                         (power_electronics_mcp.modules.circuit.devices.swloss), real bridge (power_electronics_mcp.modules.circuit.dab.cycle_vec), transformer scaled from a reference point (winding
                         R1 calibrated to P_w,ref with harmonic weight (1 + c h²)/(1 + c); core = P_ref · iGSE shape factor ratio)
  mirror_design(D)       reverse power flow = forward power of the mirrored design (sides swapped, n' = 1/n, L' = L/n²)
  best_per_family(model, table, V1, V2, P)
                         candidates → φ solved for P with real transitions → losses → best 3 per family re-run over dead_set →
                         {family: best record}
Losses (W): P_cond (R_on(T_j), two switches per bridge), P_diode (dead-time body diode, V_SD = V0 + r_D|i|), P_sw_off / P_sw_on
(LUT; partial ZVS via c_p(v_r)), P_w, P_core. Hard-switching parts under semi.hard-switching-reservation.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from power_electronics_mcp.engine.magnetics.backends import coreloss
from power_electronics_mcp.modules.circuit.dab import cycle_vec as CV
from power_electronics_mcp.modules.circuit.dab import modulation as M
from power_electronics_mcp.modules.circuit.devices.model import build
from power_electronics_mcp.modules.circuit.devices.swloss import SwLoss, dab_losses


class L1Table:
    """Level-1 optima. Source: a directory of per-d npz files (l1 sweep) or one combined npz (keys d, p_rel, fam, a1, a2, phi, ok)."""

    def __init__(self, src):
        src = Path(src)
        files = sorted(src.glob("*.npz")) if src.is_dir() else [src]
        self.rows = {}
        ds = set()
        ps = set()
        for f in files:
            z = np.load(f)
            dd = np.broadcast_to(z["d"], z["p_rel"].shape)
            for j in range(len(z["p_rel"])):
                if z["ok"][j]:
                    key = (round(float(dd[j]), 3), round(float(z["p_rel"][j]), 3))
                    ds.add(key[0])
                    ps.add(key[1])
                    self.rows.setdefault(key, []).append(
                        (
                            str(z["fam"][j]),
                            float(z["a1"][j]),
                            float(z["a2"][j]),
                            float(z["phi"][j]),
                        )
                    )
        self.d = np.array(sorted(ds))
        self.p = np.array(sorted(ps))

    def candidates(self, d, p_rel, fam):
        di = np.argsort(np.abs(self.d - d))[:2]
        pi = np.argsort(np.abs(self.p - p_rel))[:2]
        fams = M.FAMILIES if fam == "TPS" else (fam,)
        out = set()
        for a, b in itertools.product(di, pi):
            for ff, a1, a2, ph in self.rows.get(
                (float(self.d[a]), float(self.p[b])), []
            ):
                if ff in fams:
                    out.add((round(a1, 4), round(a2, 4), round(ph, 4)))
        if fam == "SPS" or not out:
            out.add((0.0, 0.0, float(M.sps_phi(d, min(p_rel, 0.999) * d))))
        return sorted(out)

    def save_combined(self, path):
        rec = [
            (k[0], k[1], f, a1, a2, ph)
            for k, v in self.rows.items()
            for (f, a1, a2, ph) in v
        ]
        np.savez_compressed(
            path,
            d=np.array([r[0] for r in rec]),
            p_rel=np.array([r[1] for r in rec]),
            fam=np.array([r[2] for r in rec]),
            a1=np.array([r[3] for r in rec]),
            a2=np.array([r[4] for r in rec]),
            phi=np.array([r[5] for r in rec]),
            ok=np.ones(len(rec), bool),
        )


class DesignModel:
    def __init__(
        self, D, lut_root=None, Lfac=1.0, ffac=1.0, sw_scale=1.0
    ):  # lut_root None → swloss_lut.json files
        self.sw_scale = sw_scale  # sensitivity of the LUT switching energies (vendor E_on +53…98 % vs DS)
        self.D = D
        self.L = D["L"] * Lfac
        self.f = D["f"] * ffac
        self.f0 = D["f"]
        self.hv, self.lv = build(D["dev_hv"]), build(D["dev_lv"])
        self.lut_hv = SwLoss(D["dev_hv"], lut_root, self.hv)
        self.lut_lv = SwLoss(D["dev_lv"], lut_root, self.lv)
        s, _ = coreloss.fit(D["core"]["material"])
        self.ca, self.cb = s.alpha, s.beta
        self.ron = (self.hv.ron_T(D["Tj"]), self.lv.ron_T(D["Tj"]))
        ref = D["core"]["ref"]
        pb_ref = ref["V1"] ** 2 / (8 * self.f0 * D["L"])
        phr = float(M.sps_phi(ref["d"], min(ref["P"] / pb_ref, 0.99 * ref["d"])))
        self.S_ref = self._S(ref["d"], 0.0, 0.0, phr, ref["V1"], self.f0)
        h, A = M.harmonics(ref["d"], 0.0, 0.0, phr, nh=25, n=1024)
        c = D["winding"]["c"]
        Ib = ref["V1"] / (8 * self.f0 * D["L"])
        self.R1 = D["winding"]["P_ref"] / np.sum(
            (A * Ib) ** 2 / 2 * (1 + c * h**2) / (1 + c)
        )

    def _S(self, d, a1, a2, phi, V1, f):
        r = M.evaluate(d, a1, a2, phi, core_alpha=self.ca, core_beta=self.cb)
        vref = 0.5 * (1 + d)
        return (
            r["core_idx"]
            * vref**self.ca
            * (vref * np.pi) ** (self.cb - self.ca)
            * V1**self.cb
            * f ** (self.ca - self.cb)
        )

    def transformer(self, d, a1, a2, phi, V1):
        Ib = V1 / (8 * self.f * self.L)
        Pw = np.zeros(len(a1))
        Pc = np.zeros(len(a1))
        c = self.D["winding"]["c"]
        for j in range(len(a1)):
            h, A = M.harmonics(d, a1[j], a2[j], phi[j], nh=25, n=1024)
            x = h * self.f / self.f0
            Pw[j] = np.sum((A * Ib) ** 2 / 2 * self.R1 * (1 + c * x**2) / (1 + c))
            Pc[j] = (
                self.D["core"]["P_ref"]
                * self._S(d, a1[j], a2[j], phi[j], V1, self.f)
                / self.S_ref
            )
        return Pw, Pc

    def run(self, V1, V2, a1, a2, phi, dead):
        D = self.D
        return CV.simulate(
            V1,
            V2,
            D["n"],
            self.L,
            self.f,
            a1,
            a2,
            phi,
            self.hv,
            self.lv,
            D["kh"],
            D["kl"],
            tuple(dead),
            t_off=tuple(D["t_off"]),
            t_on=D["t_on"],
            vsd=tuple(tuple(x) if np.ndim(x) else x for x in D["vsd"]),
            ron=self.ron,
        )

    def solve(self, V1, V2, a1, a2, phi0, P, dead, it=6):
        """Secant on φ per candidate so that P_out = P (vectorised). Returns phi, res, ok (|ΔP| ≤ 0.5 %)."""
        x0 = np.asarray(phi0, float)
        r0 = self.run(V1, V2, a1, a2, x0, dead)
        g0 = r0["P_out"] - P
        x1 = x0 * (1 + 0.05 * np.sign(-g0)) + 1e-3
        for _ in range(it):
            r1 = self.run(V1, V2, a1, a2, x1, dead)
            g1 = r1["P_out"] - P
            den = np.where(np.abs(g1 - g0) > 1e-9, g1 - g0, np.nan)
            x2 = x1 - g1 * (x1 - x0) / den
            x2 = np.where(np.isfinite(x2), np.clip(x2, 1e-3, np.pi - 1e-3), x1)
            x0, g0, x1 = x1, g1, x2
            if np.all(np.abs(g1) <= 2e-3 * max(P, 1.0)):
                break
        r = self.run(V1, V2, a1, a2, x1, dead)
        ok = np.abs(r["P_out"] - P) <= 5e-3 * max(P, 1.0)
        return x1, r, ok

    def total(self, V1, V2, a1, a2, phi, r):
        D = self.D
        sw = dab_losses(
            r, self.lut_hv, self.lut_lv, D["kh"], D["kl"], V1, V2, self.f, D["Tj"]
        )
        Pw, Pc = self.transformer(D["n"] * V2 / V1, a1, a2, phi, V1)
        k = self.sw_scale
        tot = r["P_cond"] + r["P_diode"] + k * sw["P_sw"] + Pw + Pc
        return dict(
            P_cond=r["P_cond"],
            P_diode=r["P_diode"],
            P_sw_off=k * sw["P_sw_off"],
            P_sw_on=k * sw["P_sw_on"],
            P_w=Pw,
            P_core=Pc,
            P_loss=tot,
            n_hard=sw["n_hard"],
            n_partial=sw["n_partial"],
            Irms=r["Irms"],
            Ipk=r["Ipk"],
            P_out=r["P_out"],
        )


def mirror_design(D):
    """Reverse power flow as a mirrored design: side 1 ↔ side 2 (devices, counts, dead times, delays, V_SD,
    voltages), n' = 1/n, L' = L/n², transformer reference referred to the new side 1 (V1' = d·V1/n, d' = 1/d). The models are positional,
    so FORWARD power of the mirror = REVERSE power of D. Checked: transformer losses mirror vs original ≤ 0.05 %, I_rms ratio = n."""
    R = dict(D)
    n = D["n"]
    R["name"] = str(D.get("name", "design")) + "_rev"
    R["V1"], R["V2"] = (D["V2"] if "V2" in D else 0.5 * sum(D["V2_range"])), D["V1"]
    R["V1_range"] = list(D["V2_range"])
    R["V2_range"] = list(D.get("V1_range", (D["V1"], D["V1"])))
    R["n"] = 1.0 / n
    if D.get("L"):
        R["L"] = D["L"] / n**2
    R["dev_hv"], R["dev_lv"] = D["dev_lv"], D["dev_hv"]
    R["kh"], R["kl"] = D["kl"], D["kh"]
    for k in ("dead", "t_off", "vsd"):
        R[k] = list(reversed(D[k]))
    R["dead_set"] = [list(reversed(x)) for x in D.get("dead_set", [])]
    ref = dict(D["core"]["ref"])
    ref.update(V1=ref["d"] * ref["V1"] / n, d=1.0 / ref["d"])
    R["core"] = dict(D["core"], ref=ref)
    return R


def best_per_family(X: DesignModel, T: L1Table, V1, V2, P, families=M.FAMILIES, keep=3):
    """Operating point (V1, V2, P > 0, forward). Returns dict(d, p_rel, fam={family: record}) or infeasible."""
    D = X.D
    d = D["n"] * V2 / V1
    Pb = V1**2 / (8 * X.f * X.L)
    p_rel = P / (d * Pb)
    rec = dict(V1=V1, V2=V2, P=P, d=d, p_rel=p_rel, fam={})
    if p_rel >= 0.995:
        rec["infeasible"] = True
        return rec
    cand, fam_of = [], []
    for fam in families:
        for c in T.candidates(d, p_rel, fam):
            cand.append(c)
            fam_of.append(fam)
    a1 = np.array([c[0] for c in cand])
    a2 = np.array([c[1] for c in cand])
    ph = np.array([c[2] for c in cand])
    phi, r, ok = X.solve(V1, V2, a1, a2, ph, P, D["dead"])
    tot = X.total(V1, V2, a1, a2, phi, r)
    best_k = []
    for fam in families:
        idx = sorted(
            [j for j, f_ in enumerate(fam_of) if f_ == fam and ok[j]],
            key=lambda j: tot["P_loss"][j],
        )
        best_k += [(fam, j) for j in idx[:keep]]
    best = {}
    for fam, j in best_k:
        best.setdefault(fam, []).append(
            dict(
                dead=list(D["dead"]),
                a1=a1[j],
                a2=a2[j],
                phi=phi[j],
                **{k: float(v[j]) for k, v in tot.items()},
            )
        )
    js = [j for _, j in best_k]
    for dead in D.get("dead_set", []):
        if list(dead) == list(D["dead"]) or not js:
            continue
        phd, rd, okd = X.solve(V1, V2, a1[js], a2[js], phi[js], P, dead)
        td = X.total(V1, V2, a1[js], a2[js], phd, rd)
        for m, (fam, j) in enumerate(best_k):
            if okd[m]:
                best[fam].append(
                    dict(
                        dead=list(dead),
                        a1=a1[j],
                        a2=a2[j],
                        phi=float(phd[m]),
                        **{k: float(v[m]) for k, v in td.items()},
                    )
                )
    for fam, lst in best.items():
        b = min(lst, key=lambda x: x["P_loss"])
        rec["fam"][fam] = {
            k: (float(v) if isinstance(v, (float, np.floating, int, np.integer)) else v)
            for k, v in b.items()
        }
        rec["fam"][fam]["n_cand"] = sum(1 for f_ in fam_of if f_ == fam)
    return rec
