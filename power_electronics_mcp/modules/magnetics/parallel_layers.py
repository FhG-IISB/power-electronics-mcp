"""1D layer model with free current sharing between parallel layers (cross-check 17.11.).

Each copper layer is split into ns slices (thickness t/ns). 1D field (H only parallel to the layers, window/width b):
  W = μ0·l/(2b) ∫ (Σ_{z_k<z} i_k)² dz  →  L_jk = μ0·l/b · (z_ref − max(z_j, z_k))  (+ self term d/3 per slice)
valid for Σ i = 0 (short-circuit case, magnetisation neglected). R_j = ρ·l/(b·d_j).
Groups (equal voltage): slices of a layer are parallel (eddy currents within the layer). Primary layers in series
(current imposed per layer). Secondary layers: either all parallel (one common voltage, total current prescribed,
mode="free") or current imposed per layer (mode="imposed", the current model).
Transposition (trans=True): each secondary layer switches to the mirrored position halfway along the turn length
of the section (via), L_eff = ½(L(z) + L(z')).
"""

from __future__ import annotations

import numpy as np

MU0 = 4e-7 * np.pi


def build(layers, ns=6):
    """layers: list (winding 'P'/'S', z0, t). Returns slices z, d, layer index."""
    z, d, li = [], [], []
    for k, (w, z0, t) in enumerate(layers):
        for s in range(ns):
            z.append(z0 + (s + 0.5) * t / ns)
            d.append(t / ns)
            li.append(k)
    return np.array(z), np.array(d), np.array(li)


def lmat(z, d, l, b):
    zr = z.max() + d.max()
    L = MU0 * l / b * (zr - np.maximum.outer(z, z))
    L[np.diag_indices_from(L)] += MU0 * l / b * d / 3 - MU0 * l / b * 0.0
    return L


def solve(layers, I_p, f, l, b, rho, mode="free", trans=False, ns=6, n_turns_p=1):
    """Short-circuit case: primary layers each carry n_turns_p·I_p (magnetomotive force), secondary sum −N_p·I_p.
    Returns: dict with layer currents (complex), losses per layer, energy-L (referred to I_p)."""
    z, d, li = build(layers, ns)
    win = np.array([layers[k][0] for k in li])
    L = lmat(z, d, l, b)
    if trans:
        sec = sorted({k for k in li if layers[k][0] == "S"}, key=lambda k: layers[k][1])
        m = len(sec)
        perms = (
            [{k: sec[m - 1 - j] for j, k in enumerate(sec)}]
            if trans in (True, "mirror")
            else [
                {k: sec[(j + s) % m] for j, k in enumerate(sec)}
                for s in (range(1, m) if trans == "cyclic" else trans[1:])
            ]
        )  # cyclic, or a list of shifts (first = 0)
        Ls = [L]
        for mp in perms:
            z2 = z.copy()
            for j in range(len(z)):
                k = li[j]
                if k in mp:
                    z2[j] = z[j] - layers[k][1] + layers[mp[k]][1]
            Ls.append(lmat(z2, d, l, b))
        L = sum(Ls) / len(Ls)
    R = rho * l / (b * d)
    Z = np.diag(R) + 1j * 2 * np.pi * f * L
    nP = sum(1 for x in layers if x[0] == "P")
    nS = sum(1 for x in layers if x[0] == "S")
    Itot_s = -nP * n_turns_p * I_p
    # groups: each primary layer its own group; secondary: one group (free) or per layer (imposed)
    groups, gcur = [], []
    for k, x in enumerate(layers):
        if x[0] == "P":
            groups.append([k])
            gcur.append(n_turns_p * I_p)
    sk = [k for k, x in enumerate(layers) if x[0] == "S"]
    if mode == "free":
        groups.append(sk)
        gcur.append(Itot_s)
    else:
        for k in sk:
            groups.append([k])
            gcur.append(Itot_s / nS)
    n, G = len(z), len(groups)
    A = np.zeros((n + G, n + G), complex)
    rhs = np.zeros(n + G, complex)
    A[:n, :n] = Z
    for g, ks in enumerate(groups):
        m = np.isin(li, ks)
        A[:n, n + g][m] = -1.0  # Z i − V_g = 0 for slices of the group
        A[n + g, :n][m] = 1.0
        rhs[n + g] = gcur[g]
    x = np.linalg.solve(A, rhs)
    i = x[:n]
    p = 0.5 * R * np.abs(i) ** 2
    lay_I = np.array([i[li == k].sum() for k in range(len(layers))])
    lay_P = np.array([p[li == k].sum() for k in range(len(layers))])
    Lw = float(np.real(np.conj(i) @ L @ i)) / abs(I_p) ** 2
    return {
        "I_layer": lay_I,
        "P_layer": lay_P,
        "win": [x[0] for x in layers],
        "z": [x[1] for x in layers],
        "P_sec": float(lay_P[[w == "S" for w, _, _ in layers]].sum()),
        "P_pri": float(lay_P[[w == "P" for w, _, _ in layers]].sum()),
        "L": Lw,
    }


def layers_from_row(r, d_ins=None):
    """Layer list from the geometry source (design/sweep row), optionally a different d_ins."""
    from power_electronics_mcp.modules.magnetics.planar import from_row

    rr = dict(r) if d_ins is None else {**dict(r), "d_ins": d_ins}
    tr = from_row(rr)
    return [(L.winding, L.z0, L.t_cu) for L in tr.stack.layers], tr


# ---------------- Table for the design model (addendum 2) ----------------
TAB_LP = (1, 2, 3, 4, 6, 8)
TAB_TCU = (18e-6, 35e-6, 70e-6, 105e-6, 140e-6, 210e-6)
TAB_D = (0.2e-3, 0.3e-3, 0.5e-3, 0.8e-3, 1.2e-3, 2e-3, 3e-3, 5e-3, 8e-3, 13e-3, 20e-3)


def stack(Lp, G, tcu, d_ins, d_min=0.2e-3):
    """Layer sequence like dab.geometry.planar.from_row (G: 1 = separated, 2 = S-P-S, 2Lp−1 = fully interleaved)."""
    if G == 2 * Lp - 1:
        seq = ["P", "S"] * Lp
    elif G == 2:
        seq = ["S"] * (Lp // 2) + ["P"] * Lp + ["S"] * (Lp - Lp // 2)
    else:
        seq = ["P"] * Lp + ["S"] * Lp
    z, out = 0.0, []
    for k, w in enumerate(seq):
        out.append((w, z, tcu))
        if k < len(seq) - 1:
            z += tcu + (d_ins if seq[k + 1] != w else d_min)
    return out


def make_table(fhs, rho, ns=4):
    """R[Lp, Gi, tcu, fh, d] = P_sec,free/P_sec,imposed; K[...] = L_σ,free/L_σ,imposed (Gi: 0 → G=1, 1 → G=2, 2 → G=2Lp−1)."""
    sh = (len(TAB_LP), 3, len(TAB_TCU), len(fhs), len(TAB_D))
    R = np.ones(sh)
    K = np.ones(sh)
    for a, Lp in enumerate(TAB_LP):
        for gi, G in enumerate((1, 2, 2 * Lp - 1)):
            if Lp == 1 or (G == 2 and Lp % 2) or (gi == 2 and G in (1, 2)):
                continue
            for c, tcu in enumerate(TAB_TCU):
                for di, dd in enumerate(TAB_D):
                    lay = stack(Lp, G, tcu, dd)
                    for e, fh in enumerate(fhs):
                        si = solve(lay, 1.0, fh, 1.0, 1.0, rho, mode="imposed", ns=ns)
                        sf = solve(lay, 1.0, fh, 1.0, 1.0, rho, mode="free", ns=ns)
                        R[a, gi, c, e, di] = sf["P_sec"] / si["P_sec"]
                        K[a, gi, c, e, di] = sf["L"] / si["L"]
    return R, K
