"""Switching-loss LUT from double-pulse simulations (recipe kb/recipes/ngspice/swloss_lut.py,; dab-modulation 2026-11).

Per device (one die), conditions fixed by the LUT run (gate drive, layout L, dead time → `conditions`):
  e_off_ch(I, V, Tj)   channel turn-off loss = E_off,pin − E_oss(V)  [J]   (C_oss energy is recovered under ZVS)
  e_on_tot(I, V, Tj)   hard turn-on loss = E_on,pin + E_oss(V)       [J]   (own C_oss + partner charge + partner Q_rr)
  e_on_partial(v_r, V) partial-ZVS turn-on at residual voltage v_r (at the turn-on COMMAND): c_p(v_r/V) · 2·E_oss(v_r)  [J]
                       2·E_oss = own C_oss discharge + partner recharge for a linear C (= intrinsic law of power_electronics_mcp.modules.circuit.dab.cycle);
                       c_p(x) piecewise linear through the 'partial' runs with anchors (0, 0) and (1, 1): IMT65R020M2H gave
                       c_p 0.01 @ x 0.18, 0.58 @ 0.67, 0.91 @ 0.88 — the node keeps swinging during the turn-on delay and the
                       nonlinear C_oss holds most of E_oss at low voltage → the intrinsic law overestimates partial-ZVS loss
Interpolation: log-log in I and V, linear in T_j; I below the grid → e_off_ch ∝ I² towards 0, e_on_tot power law (clipped);
above → power-law extrapolation (V6: linear interpolation missed EPC E_off at 60 A by +35 %).
dab_losses(res, ...) turns the gate-event records of power_electronics_mcp.modules.circuit.dab.cycle_vec into switching-loss power.
Data: SwLoss(part) loads the KB file semiconductors/<category>/<part>/swloss_lut.json (IMT65R020M2H, IGT65R025D2, EPC2361; conditions
in the file = of dab-modulation); SwLoss(part, root) the raw recipe output; export_lut() writes the KB file.
Values carry their source (vendor model, conditions); absolute values carry a hard-switching reservation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def kb_lut_file(part):
    from power_electronics_mcp.modules.common import paths

    return paths.semi(part) / "swloss_lut.json"


def load_runs(part, root=None):
    """DPT run records of one part: root=None → the KB file semiconductors/<category>/<part>/swloss_lut.json (export_lut); a directory →
    <root>/<part>/*/result.json (raw recipe output); a .json file → that file."""
    if root is None:
        f = kb_lut_file(part)
    else:
        root = Path(root)
        f = root if root.suffix == ".json" else None
        if f is None:
            rs = [
                json.loads(p.read_text())
                for p in sorted((root / part).glob("*/result.json"))
            ]
            if not rs:
                raise FileNotFoundError(f"no LUT results for {part} in {root}")
            return rs
    if not f.exists():
        raise FileNotFoundError(
            f"no LUT file {f} — run recipes/ngspice/swloss_lut.py and export_lut()"
        )
    return json.loads(f.read_text())["runs"]


def export_lut(part, root, out=None, note=""):
    """Collect the raw recipe output <root>/<part>/*/result.json into ONE file (default: KB semiconductors/<category>/<part>/swloss_lut.json)."""
    rs = load_runs(part, root)
    out = Path(out) if out else kb_lut_file(part)
    out.write_text(
        json.dumps(
            dict(
                part=part,
                source="recipes/ngspice/swloss_lut.py (vendor-model DPT)",
                note=note,
                n=len(rs),
                runs=rs,
            ),
            indent=0,
        )
    )
    return out


class SwLoss:
    def __init__(self, part: str, root=None, dev=None):
        rs = load_runs(part, root)
        if dev is None:
            from power_electronics_mcp.modules.circuit.devices.model import build

            dev = build(part)
        self.part, self.dev = part, dev
        lut = [r for r in rs if r.get("kind") == "lut"]
        self.V = np.array(sorted({r["V"] for r in lut}))
        self.I = np.array(sorted({r["I"] for r in lut}))
        self.T = np.array(sorted({r["Tj"] for r in lut}))
        shape = (len(self.V), len(self.I), len(self.T))
        self.Eoff = np.full(shape, np.nan)
        self.Eon = np.full(shape, np.nan)
        for r in lut:
            k = (
                np.searchsorted(self.V, r["V"]),
                np.searchsorted(self.I, r["I"]),
                np.searchsorted(self.T, r["Tj"]),
            )
            self.Eoff[k] = max(r["E_off_ch"], 0.0)
            self.Eon[k] = r["E_on_tot"]
        self.missing = int(np.isnan(self.Eoff).sum())
        if self.missing:  # fill a missing Tj point from the other temperature (documented in .missing)
            for arr in (self.Eoff, self.Eon):
                for a in range(shape[0]):
                    for b in range(shape[1]):
                        row = arr[a, b]
                        if np.isnan(row).any() and not np.isnan(row).all():
                            row[np.isnan(row)] = np.nanmean(row)
        part_runs = [
            r
            for r in rs
            if r.get("kind") == "partial" and 0.05 < r.get("v_r_rel", 0) < 0.95
        ]
        pts = []
        for r in part_runs:
            e_cap = 2 * float(np.ravel(dev.coss.E(r["v_r_rel"] * r["V"]))[0])
            e_on_p = r["E_A"] - float(self.e_off_ch(r["I"], r["V"], r["Tj"]))
            if e_cap > 0:
                pts.append((r["v_r_rel"], float(np.clip(e_on_p / e_cap, 0.0, 1.5))))
        pts = sorted(pts + [(0.0, 0.0), (1.0, 1.0)])
        self.cp_x = np.array([p[0] for p in pts])
        self.cp_y = np.array([p[1] for p in pts])
        self.c_p_all = pts
        self.conditions = {
            k: lut[0].get(k)
            for k in ("vgs_on", "vgs_off", "Rg_on", "Rg_off", "t_dead", "L_loop", "sub")
        }

    def _interp(self, arr, I, V, Tj):
        """Log-log interpolation in I and V (energies follow power laws, E_off ~ I^1.5…2, E_on ~ V^1…2), linear in T_j;
        outside the I/V grid: power-law extrapolation from the last two grid points (V: proportional beyond)."""
        I, V, Tj = np.broadcast_arrays(*(np.asarray(x, float) for x in (I, V, Tj)))
        shape = I.shape
        I, V, Tj = I.ravel(), V.ravel(), Tj.ravel()
        lI, lV = np.log(np.maximum(np.abs(I), 1e-6)), np.log(np.maximum(V, 1e-6))
        gI, gV = np.log(self.I), np.log(self.V)
        la = np.log(np.maximum(arr, 1e-15))

        def wts(grid, x):
            if len(grid) == 1:
                return np.zeros(x.shape, int), np.zeros_like(x)
            j = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
            return j, (x - grid[j]) / (grid[j + 1] - grid[j])

        jv, wv = wts(gV, np.clip(lV, gV[0], gV[-1]))
        jt, wt = wts(self.T, np.clip(Tj, self.T[0], self.T[-1]))
        ji, wi = wts(gI, lI)  # unclipped → power-law extrapolation in I
        wi = np.clip(wi, -3.0, 4.0)
        out = np.zeros_like(I)
        for dv, fv in ((0, 1 - wv), (1, wv)):
            for dt_, ft in ((0, 1 - wt), (1, wt)):
                iv = np.minimum(jv + dv, len(self.V) - 1)
                it = np.minimum(jt + dt_, len(self.T) - 1)
                y0 = la[iv, ji, it]
                y1 = la[iv, np.minimum(ji + 1, len(self.I) - 1), it]
                out += fv * ft * (y0 + wi * (y1 - y0))
        val = np.exp(out)
        val = val * np.where(
            V > self.V[-1], V / self.V[-1], np.where(V < self.V[0], V / self.V[0], 1.0)
        )
        return val.reshape(shape)

    def e_off_ch(self, I, V, Tj):
        e = self._interp(self.Eoff, I, V, Tj)
        lo = np.abs(I) < self.I[0]
        return np.where(lo, e * (np.abs(I) / self.I[0]) ** 2, e)

    def e_on_tot(self, I, V, Tj):
        return self._interp(self.Eon, I, V, Tj)

    def c_p(self, x):
        return np.interp(np.clip(x, 0, 1), self.cp_x, self.cp_y)

    def e_on_partial(self, v_r, V):
        v_r = np.clip(np.asarray(v_r, float), 0, None)
        return (
            self.c_p(v_r / V)
            * 2
            * np.asarray(self.dev.coss.E(v_r.ravel()), float).reshape(v_r.shape)
        )


def dab_losses(
    res,
    lut_hv: SwLoss,
    lut_lv: SwLoss,
    kh,
    kl,
    V1,
    V2,
    f,
    Tj=100.0,
    v_zvs=0.02,
    v_hard=0.95,
):
    """Switching-loss power [W] per point from power_electronics_mcp.modules.circuit.dab.cycle_vec.simulate records (res['leg'], res['cmd'], i_off, v_r, i_on).
    Turn-off with forward channel current (ZVS direction) → k·e_off_ch(I/k); reverse current → 0 (body diode takes over).
    Turn-on: v_r ≤ v_zvs → 0; v_r ≥ v_hard → k·e_on_tot(|i|/k) (hard, partner recovery); between → k·e_on_partial(v_r·V)
    (side of leg: HV legs A, B; LV legs C, D; currents are node currents, side-referred)."""
    from power_electronics_mcp.modules.circuit.dab.cycle_vec import FLOAT, UP

    N = res["leg"].shape[0]
    P_off = np.zeros(N)
    P_on = np.zeros(N)
    n_hard = np.zeros(N, int)
    n_part = np.zeros(N, int)
    for lg in range(4):
        hv = lg < 2
        lut, k, V = (lut_hv, kh, V1) if hv else (lut_lv, kl, V2)
        m_leg = res["leg"] == lg
        # off events: which switch turns off? the previous on-command of this leg; derive from the node-current sign convention:
        # upper switch forward current = −i_node, lower = +i_node; the off event k follows an UP or LO on-event of the same leg.
        cmd = res["cmd"]
        for j in range(cmd.shape[1]):
            off = m_leg[:, j] & (cmd[:, j] == FLOAT)
            if off.any():
                # previous command of this leg (cyclic search backwards)
                prev = np.full(N, -1)
                for back in range(1, cmd.shape[1]):
                    jj = (j - back) % cmd.shape[1]
                    m = (
                        off
                        & (prev < 0)
                        & (res["leg"][:, jj] == lg)
                        & (cmd[:, jj] != FLOAT)
                    )
                    prev[m] = cmd[m, jj]
                inode = np.nan_to_num(res["i_off"][:, j])
                i_fwd = np.where(prev == UP, -inode, inode)
                e = np.where(off & (i_fwd > 0), k * lut.e_off_ch(i_fwd / k, V, Tj), 0.0)
                P_off += e * f
            on = m_leg[:, j] & (cmd[:, j] != FLOAT)
            if on.any():
                vr = np.nan_to_num(res["v_r"][:, j])
                ia = np.abs(np.nan_to_num(res["i_on"][:, j]))
                hard = on & (vr >= v_hard)
                part = on & (vr > v_zvs) & (vr < v_hard)
                e = np.where(hard, k * lut.e_on_tot(ia / k, V, Tj), 0.0) + np.where(
                    part, k * lut.e_on_partial(vr * V, V), 0.0
                )
                P_on += e * f
                n_hard += hard
                n_part += part
    return {
        "P_sw_off": P_off,
        "P_sw_on": P_on,
        "P_sw": P_off + P_on,
        "n_hard": n_hard,
        "n_partial": n_part,
    }
