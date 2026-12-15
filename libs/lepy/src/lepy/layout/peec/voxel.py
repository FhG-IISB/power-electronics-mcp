# Origin: 2026-11_fft-peec/src/peec/voxel.py (after archiving: archive/2026-11_fft-peec/src/peec/voxel.py); KB package lepy.layout.peec (fft-peec stage 5)
"""Voxeliser for the FFT-PEEC solver: axis-aligned boxes → uniform xy grid × z levels (conductivity per voxel, port electrodes).
Purpose: one data structure (Voxels) for analytic test geometries and the switch cell (SPEC §3, A-001/A-003)
Tools: numpy
Verified: stage 0 tests (verification/test_peec_impl.py): copper volume vs box sum, priority rule, port electrodes
Limits: axis-aligned boxes only; staircase at h (box faces not on the grid shift ≤ h/2); z faces exact (levels from all box faces)
Rules
- Priority: the LAST box containing a voxel centre wins (lepy.layout.stackmesh rule); sigma = 0 (void) carves earlier conductors.
- z levels: all box z faces (within the conductor extent), each level subdivided to ≤ dz_max.
- xy grid: cell i covers [x0 + i h, x0 + (i+1) h]; choose x0/y0 so that critical edges (antipads) lie on grid lines.
- Port: a gap box (insulating) with a normal axis; the conductor voxels face-adjacent to the gap on the − side are electrode a,
  on the + side electrode b (each merged to one supernode by the solver)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Box:
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float
    sigma: float = 5.8e7            # S/m; 0 = void (carves)
    name: str = ""


@dataclass
class PortSpec:
    gap: Box                        # insulating gap body (its voxels become non-conductors)
    axis: str = "z"                 # normal axis of the gap: electrode a on the − side, b on the + side
    name: str = "port"


@dataclass
class Voxels:
    h: float                        # xy cell size (m)
    x0: float                       # grid origin: cell i spans [x0 + i h, x0 + (i+1) h]
    y0: float
    zl: np.ndarray                  # level boundaries (nk + 1), m
    sigma: np.ndarray               # (nk, nx, ny) S/m, 0 = no conductor
    port_a: np.ndarray              # (nk, nx, ny) bool
    port_b: np.ndarray              # (nk, nx, ny) bool
    names: list = field(default_factory=list)
    shorts: list = field(default_factory=list)   # bool masks (nk, nx, ny): each merged to one ideal supernode

    @property
    def shape(self):
        return self.sigma.shape

    def centres(self):
        nk, nx, ny = self.shape
        return (self.x0 + (np.arange(nx) + 0.5) * self.h, self.y0 + (np.arange(ny) + 0.5) * self.h, (self.zl[:-1] + self.zl[1:]) / 2)


def z_levels(boxes, dz_max=None, extra=(), z_split=()):
    """z_split: [(z0, z1, n)] — every level interval inside [z0, z1] gets ≥ n·(b − a)/(z1 − z0) sub-levels (skin across a copper layer,
    stage 4b / D-008: e.g. (L1 bottom, L1 top, 4))."""
    z = sorted({round(v, 15) for b in boxes for v in (b.z0, b.z1)} | {round(v, 15) for v in extra})
    out = [z[0]]
    for a, b in zip(z[:-1], z[1:]):
        if b - a < 1e-12:
            continue
        n = 1 if not dz_max else int(np.ceil((b - a) / dz_max - 1e-9))
        for s0, s1, ns in z_split:
            if a >= s0 - 1e-12 and b <= s1 + 1e-12:
                n = max(n, int(np.ceil(ns * (b - a) / (s1 - s0) - 1e-9)))
        out += list(np.linspace(a, b, n + 1)[1:])
    return np.array(out)


def voxelize(boxes, h, ports=(), x0=None, y0=None, pad=0, dz_max=None, scale=1.0, area_fix=None, z_split=()):
    """boxes: list of Box (coordinates × scale → m); ports: list of PortSpec (one port supported by the solver: ports[0]).
    x0/y0: grid origin (default: min box corner − pad·h).
    area_fix: predicate(Box) → True for thin bolts (vias) whose staircase cross section must keep the box's conductance: per level,
    σ of the voxels the box owns is scaled by (box xy area)/(n_vox·h²) (A·σ preserved; FastHenry/Elmer use the exact box). Returns Voxels."""
    if scale != 1.0:
        sc = lambda b: Box(b.x0 * scale, b.x1 * scale, b.y0 * scale, b.y1 * scale, b.z0 * scale, b.z1 * scale, b.sigma, b.name)
        boxes = [sc(b) for b in boxes]
        ports = [PortSpec(sc(p.gap), p.axis, p.name) for p in ports]
        h = h * scale
        dz_max = None if dz_max is None else dz_max * scale        # same unit as the boxes (bug fixed 2026-11-22, stage 3)
        z_split = [(a * scale, b * scale, n) for a, b, n in z_split]
        x0 = None if x0 is None else x0 * scale; y0 = None if y0 is None else y0 * scale
    cond = [b for b in boxes if b.sigma > 0]
    xa = min(b.x0 for b in cond); xb = max(b.x1 for b in cond); ya = min(b.y0 for b in cond); yb = max(b.y1 for b in cond)
    if x0 is None:
        x0 = xa - pad * h
    if y0 is None:
        y0 = ya - pad * h
    nx = int(np.ceil((xb - x0) / h - 1e-9)) + pad; ny = int(np.ceil((yb - y0) / h - 1e-9)) + pad
    za, zb = min(b.z0 for b in cond), max(b.z1 for b in cond)
    zl = z_levels([b for b in boxes + [p.gap for p in ports] if b.z1 > za and b.z0 < zb], dz_max, z_split=z_split)
    zl = zl[(zl >= za - 1e-15) & (zl <= zb + 1e-15)]
    nk = len(zl) - 1
    xc = x0 + (np.arange(nx) + 0.5) * h; yc = y0 + (np.arange(ny) + 0.5) * h; zc = (zl[:-1] + zl[1:]) / 2
    sigma = np.zeros((nk, nx, ny))

    def mask(b):
        mi = (xc >= b.x0) & (xc < b.x1); mj = (yc >= b.y0) & (yc < b.y1); mk = (zc >= b.z0) & (zc < b.z1)
        return mk, mi, mj

    owner = -np.ones(sigma.shape, np.int32)
    for q, b in enumerate(boxes):
        mk, mi, mj = mask(b)
        sigma[np.ix_(mk, mi, mj)] = b.sigma; owner[np.ix_(mk, mi, mj)] = q
    if area_fix is not None:
        for q, b in enumerate(boxes):
            if b.sigma <= 0 or not area_fix(b):
                continue
            own = owner == q
            for k in np.flatnonzero(own.any(axis=(1, 2))):
                n = own[k].sum()
                sigma[k][own[k]] *= (b.x1 - b.x0) * (b.y1 - b.y0) / (n * h * h)
    pa = np.zeros(sigma.shape, bool); pb = np.zeros(sigma.shape, bool)
    if ports:
        p = ports[0]; mk, mi, mj = mask(p.gap)
        gap = np.zeros(sigma.shape, bool); gap[np.ix_(mk, mi, mj)] = True
        if not gap.any():
            raise ValueError(f"port gap {p.name} contains no voxel centre (h too coarse?)")
        sigma[gap] = 0.0
        ax = {"z": 0, "x": 1, "y": 2}[p.axis]
        cond_m = sigma > 0
        pa = np.roll(gap, -1, axis=ax) & cond_m              # voxel at index n−1 next to a gap voxel at n → − side
        pb = np.roll(gap, 1, axis=ax) & cond_m
        # np.roll wraps: remove wrapped faces
        sl = [slice(None)] * 3; sl[ax] = -1; pa[tuple(sl)] &= False
        sl[ax] = 0; pb[tuple(sl)] &= False
        if not pa.any() or not pb.any():
            raise ValueError(f"port {p.name}: electrode a/b empty (gap not between conductors along {p.axis})")
    return Voxels(h, x0, y0, zl, sigma, pa, pb)
