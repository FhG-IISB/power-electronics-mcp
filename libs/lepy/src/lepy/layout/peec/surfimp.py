# Origin: 2026-11_fft-peec/src/peec/surfimp.py (after archiving: archive/2026-11_fft-peec/src/peec/surfimp.py); KB package lepy.layout.peec (fft-peec stage 5)
"""Skin correction for thick conductor bodies whose skin depth δ is smaller than the voxel (D-009 → D-018).
PEEC assumes uniform current per element; for δ < cell size the loss (and the internal-inductance drop) inside the cell is missed.
Per element, a slab model adds ΔZ = R_dc · F(u), F(u) = u·coth(u) − 1 − u²/3, k = (1+j)/δ:
  surface element (a neighbour voxel across its cross-section is not conductor): one-sided slab, u = k·a
  interior element: symmetric slab, u = k·a/2
  a = smaller cross-section dimension of the element. −1 removes R_dc, −u²/3 removes the uniform-current internal inductance that the
  partial-inductance self term already contains (low-f limit F → −u⁴/45 → 0, i.e. no change where δ ≫ a).
Only elements selected by `mask` (default: all) — in the switch cell: elements outside the copper layers (component bodies, vias).
Status: engineering correction, checked against the Bessel solution of a round wire (verification/stage4c_surfimp.py)."""
import numpy as np

MU0 = 4e-7 * np.pi


def _F(u):
    out = np.empty_like(u)
    small = np.abs(u) < 0.2
    us = u[small]; out[small] = -us ** 4 / 45 + 2 * us ** 6 / 945
    ub = u[~small]; out[~small] = ub / np.tanh(ub) - 1 - ub ** 2 / 3
    return out


def element_geometry(p):
    """Per element (solver order): smaller cross-section dimension a (m), sigma (S/m, harmonic mean of the two voxels), surface flag."""
    h = p.v.h; tk = p.tk; c = p.cond; s = p.v.sigma
    nk, nx, ny = c.shape
    cp = np.pad(c, 1, constant_values=False)
    A, S, SURF = [], [], []
    for o in ("x", "y", "z"):
        e = p.el[o]
        if not e["n"]:
            continue
        k, i, j = e["k"], e["i"], e["j"]; k2, i2, j2 = k + (o == "z"), i + (o == "x"), j + (o == "y")
        if o == "z":
            a = np.full(len(k), h); nb = [(0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        else:
            a = np.minimum(h, tk[k]); nb = [(1, 0, 0), (-1, 0, 0)] + ([(0, 0, 1), (0, 0, -1)] if o == "x" else [(0, 1, 0), (0, -1, 0)])
        surf = np.zeros(len(k), bool)
        for kk, ii, jj in ((k, i, j), (k2, i2, j2)):
            for dk, di, dj in nb:
                surf |= ~cp[kk + 1 + dk, ii + 1 + di, jj + 1 + dj]
        sig = 2 / (1 / s[k, i, j] + 1 / s[k2, i2, j2])
        A.append(a); S.append(sig); SURF.append(surf)
    return np.concatenate(A), np.concatenate(S), np.concatenate(SURF)


def make_zextra(p, mask=None, mode="sym"):
    """mode 'sym': symmetric slab u = k·a/2 for every element (variant 2, D-018); 'surf': one-sided for surface elements (variant 1, ✘ +142 %)."""
    a, sig, surf = element_geometry(p)
    m = np.ones(p.n_el, bool) if mask is None else np.asarray(mask, bool)

    def zextra(f):
        delta = 1 / np.sqrt(np.pi * f * MU0 * sig[m]); k = (1 + 1j) / delta
        u = np.where(surf[m] & (mode == "surf"), k * a[m], k * a[m] / 2)
        dz = np.zeros(p.n_el, complex); dz[m] = p.R[m] * _F(u)
        return dz
    return zextra
