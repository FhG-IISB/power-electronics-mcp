"""PEEC results → layer current densities, via currents, LE-Atlas switchcell data sets; reader for Elmer switchcell files (comparison).
Purpose: same viewer format for PEEC and Elmer (spec §1/§7), common-raster comparison (loss share per layer, bottlenecks)
Tools: numpy, power_electronics_mcp.modules.delivery.viz.switchcell
Conventions: J in A/mm² per 1 A port current (switchcell format 1); in-plane J of a voxel = mean of the element currents entering and
leaving it along x (resp. y) divided by the element cross section (h·t); layer = all voxel levels inside a copper layer's z range,
thickness-weighted average (one level per layer in the cell model).
Limits: J inside port electrodes/shorts is the element current there (supernode elements carry induced currents only)."""

from __future__ import annotations

import base64
import json
import re

import numpy as np


def voxel_J(p, r, k):
    """(nx, ny, 2) complex A/m² at level k: averaged x/y element current densities."""
    nx, ny = p.nx, p.ny
    h = p.v.h
    t = p.tk[k]
    I = r["I"]
    J = np.zeros((nx, ny, 2), complex)
    cnt = np.zeros((nx, ny, 2))
    for c, o in enumerate(("x", "y")):
        e = p.el[o]
        sel = e["sel"].get(int(k))
        if sel is None:
            continue
        cur = I[e["off"] + sel] / (h * t)
        i, j = e["i"][sel], e["j"][sel]
        i2, j2 = i + (o == "x"), j + (o == "y")
        np.add.at(J[..., c], (i, j), cur)
        np.add.at(cnt[..., c], (i, j), 1)
        np.add.at(J[..., c], (i2, j2), cur)
        np.add.at(cnt[..., c], (i2, j2), 1)
    return np.where(cnt > 0, J / np.maximum(cnt, 1), 0)


def layer_levels(p, z0, z1):
    zc = p.zc
    return [int(k) for k in np.flatnonzero((zc > z0) & (zc < z1))]


def layer_J(p, r, z0, z1):
    """Thickness-weighted mean over the levels inside [z0, z1] (m) → (nx, ny, 2) complex A/m², conductor mask (nx, ny)."""
    ks = layer_levels(p, z0, z1)
    tk = p.tk
    J = sum(voxel_J(p, r, k) * tk[k] for k in ks) / sum(tk[k] for k in ks)
    cond = np.any(p.cond[ks], axis=0)
    return J, cond


def via_current(p, r, box_m):
    """Current (complex, A per A, + = upwards) through a via bolt box (x0, x1, y0, y1, z0, z1 in m): sum of the z-element currents of the
    voxel columns inside the box at the element nearest to the box's mid height."""
    x0, x1, y0, y1, z0, z1 = box_m
    xc, yc, zc = p.v.centres()
    e = p.el["z"]
    zm = (z0 + z1) / 2
    zel = (zc[e["k"]] + zc[e["k"] + 1]) / 2
    inbox = (
        (xc[e["i"]] > x0)
        & (xc[e["i"]] < x1)
        & (yc[e["j"]] > y0)
        & (yc[e["j"]] < y1)
        & (zel > z0)
        & (zel < z1)
    )
    if not inbox.any():
        return 0j
    kz = e["k"][inbox][np.argmin(abs(zel[inbox] - zm))]
    sel = inbox & (e["k"] == kz)
    return complex(r["I"][e["off"] + np.flatnonzero(sel)].sum())


def raster_tris(cond, x0, y0, h):
    """Two triangles per conductor voxel (mm): (n, 3, 2), voxel index per triangle."""
    ii, jj = np.nonzero(cond)
    xa = x0 + ii * h
    ya = y0 + jj * h
    A = np.stack([xa, ya], 1)
    B = np.stack([xa + h, ya], 1)
    C = np.stack([xa + h, ya + h], 1)
    D = np.stack([xa, ya + h], 1)
    tri = np.concatenate([np.stack([A, B, C], 1), np.stack([A, C, D], 1)])
    return tri, np.concatenate([ii, ii]), np.concatenate([jj, jj])


def coarsen(J, cond, f):
    """Block-average an (nx, ny, ...) field by an integer factor f (copper-area weighted)."""
    if f == 1:
        return J, cond
    nx, ny = cond.shape
    mx, my = nx // f * f, ny // f * f
    w = cond[:mx, :my].reshape(mx // f, f, my // f, f).sum((1, 3))
    Jb = (
        (J[:mx, :my] * cond[:mx, :my, None])
        .reshape(mx // f, f, my // f, f, -1)
        .sum((1, 3))
    )
    return np.where(w[..., None] > 0, Jb / np.maximum(w, 1)[..., None], 0), w > 0


# ---------------------------------------------------------------- Elmer switchcell file reader
def _b64(s, dt):
    return np.frombuffer(base64.b64decode(s), dtype=dt)


def read_switchcell(path):
    """Decode a switchcell_<id>.js → dict with freqs, Z, raster, layers [{name, z, idx (ny? see raster), c, area, sigma, J (nf, n, 2)}], vias."""
    txt = open(path).read()
    m = re.search(r"registerSwitchcell\((.*)\);\s*$", txt, re.DOTALL)
    o = json.loads(m.group(1))
    r = o["raster"]
    for L in o["layers"]:
        n = L["n"]
        L["idx_arr"] = _b64(
            L["idx"], np.uint16 if L["idx_dtype"] == "uint16" else np.uint32
        ).astype(np.int64)
        L["c_arr"] = _b64(L["c"], np.float32).reshape(n, 2)
        L["area_arr"] = _b64(L["area"], np.float32)
        L["sigma_arr"] = _b64(L["sigma"], np.float32)
        q = np.stack([_b64(s, np.float32).reshape(n, 4) for s in L["J"]])
        L["J_arr"] = np.stack(
            [q[..., 0] + 1j * q[..., 1], q[..., 2] + 1j * q[..., 3]], -1
        )
    if o.get("vias"):
        V = o["vias"]
        m_ = V["n"]
        V["xy_arr"] = _b64(V["xy"], np.float32).reshape(m_, 2)
        V["a_arr"] = _b64(V["a"], np.float32)
        V["I_arr"] = np.stack(
            [
                (lambda q: q[:, 0] + 1j * q[:, 1])(_b64(s, np.float32).reshape(m_, 2))
                for s in V["I"]
            ]
        )
    o["raster_dims"] = (r["nx"], r["ny"])
    return o
