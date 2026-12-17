"""Test geometries with closed-form references for the FFT-PEEC solver (spec §4 stages 0/1). Units SI (m).
Convention: x-elements run between voxel CENTRES → a bar of N voxel columns has the electrical length (N − 1)·h between its end
electrodes (end columns = supernodes). References use that length."""

from __future__ import annotations

import numpy as np

from .voxel import Voxels

SIG = 5.8e7


def _vox(h, zl, nx, ny):
    nk = len(zl) - 1
    z = np.zeros((nk, nx, ny))
    return Voxels(
        h,
        0.0,
        0.0,
        np.asarray(zl, float),
        z.copy(),
        np.zeros(z.shape, bool),
        np.zeros(z.shape, bool),
    )


def straight_bar(l, w, t, h, sigma=SIG):
    """Bar along x: N = l/h + 1 columns, width w (w/h cells), one level t; electrodes = end columns. Reference length l."""
    N = int(round(l / h)) + 1
    nw = int(round(w / h))
    v = _vox(h, [0.0, t], N, nw)
    v.sigma[:] = sigma
    v.port_a[0, 0, :] = True
    v.port_b[0, -1, :] = True
    return v, dict(l=(N - 1) * h, w=nw * h, t=t)


def vertical_bar(lz, a, h, dz, sigma=SIG):
    """Bar along z, cross section a × a (a/h cells), levels of dz; electrodes = bottom/top level. Reference length = zc_top − zc_bot."""
    nl = int(round(lz / dz)) + 1
    na = int(round(a / h))
    zl = np.arange(nl + 1) * dz
    v = _vox(h, zl, na, na)
    v.sigma[:] = sigma
    v.port_a[0] = True
    v.port_b[-1] = True
    return v, dict(l=(nl - 1) * dz, a=na * h)


def strip_pair(l, w, t, gap, h, stacked=True, end="short", sigma=SIG):
    """Go/return pair along x. Port electrodes a/b = left end columns of bar 1/2; far end: 'short' = ideal supernode joining the
    right end columns (zero-length short), 'wall' = conductor wall one column thick (z-elements; stacked only).
    stacked: bars on levels 0 and 2 (gap = level 1, empty); else side by side in y with gap (multiple of h)."""
    N = int(round(l / h)) + 1
    nw = int(round(w / h))
    ng = int(round(gap / h))
    if stacked:
        v = _vox(h, [0.0, t, t + gap, 2 * t + gap], N, nw)
        v.sigma[0] = sigma
        v.sigma[2] = sigma
        v.port_a[0, 0, :] = True
        v.port_b[2, 0, :] = True
        if end == "short":
            m = np.zeros(v.shape, bool)
            m[0, -1, :] = True
            m[2, -1, :] = True
            v.shorts = [m]
        else:
            v.sigma[1, -1, :] = sigma
    else:
        assert end == "short"
        v = _vox(h, [0.0, t], N, 2 * nw + ng)
        v.sigma[0, :, :nw] = sigma
        v.sigma[0, :, nw + ng :] = sigma
        v.port_a[0, 0, :nw] = True
        v.port_b[0, 0, nw + ng :] = True
        m = np.zeros(v.shape, bool)
        m[0, -1, :nw] = True
        m[0, -1, nw + ng :] = True
        v.shorts = [m]
    return v, dict(l=(N - 1) * h, w=nw * h, t=t, gap=ng * h if not stacked else gap)


def shorted_ring(l, w, t, gap, d, h, sigma=SIG):
    """Driven stacked strip pair (levels 0/2, ideal short at the far end) + floating shorted ring of the same shape d above it
    (levels 4/6, ideal shorts at both ends). Bars one or more columns wide."""
    N = int(round(l / h)) + 1
    nw = int(round(w / h))
    z = [0.0, t, t + gap, 2 * t + gap]
    z += [z[-1] + d, z[-1] + d + t, z[-1] + d + t + gap, z[-1] + d + 2 * t + gap]
    v = _vox(h, z, N, nw)
    for k in (0, 2, 4, 6):
        v.sigma[k] = sigma
    v.port_a[0, 0, :] = True
    v.port_b[2, 0, :] = True
    m1 = np.zeros(v.shape, bool)
    m1[0, -1] = True
    m1[2, -1] = True
    m2 = np.zeros(v.shape, bool)
    m2[4, 0] = True
    m2[6, 0] = True
    m3 = np.zeros(v.shape, bool)
    m3[4, -1] = True
    m3[6, -1] = True
    v.shorts = [m1, m2, m3]
    return v, dict(l=(N - 1) * h, w=nw * h, t=t, gap=gap, z=z)


def round_wire(r, l, h, sigma=SIG):
    """Wire along x with a staircase circular cross section in (y, z), radius r, cells h × h; electrodes = end columns."""
    n = int(np.ceil(2 * r / h)) + 2
    N = int(round(l / h)) + 1
    c = (np.arange(n) + 0.5) * h - n * h / 2
    Y, Z = np.meshgrid(c, c, indexing="ij")
    inside = (Y**2 + Z**2) <= r * r
    v = _vox(h, np.arange(n + 1) * h, N, n)
    for k in range(n):
        v.sigma[k, :, inside[:, k]] = sigma
    v.port_a[:, 0, :] = v.sigma[:, 0, :] > 0
    v.port_b[:, -1, :] = v.sigma[:, -1, :] > 0
    return v, dict(
        l=(N - 1) * h, area=inside.sum() * h * h, r_eq=np.sqrt(inside.sum() / np.pi) * h
    )
