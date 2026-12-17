"""PEEC switch-cell result → LE-Atlas switchcell data set (same format as the Elmer data sets, for side-by-side viewing).
Purpose: spec §7 deliverable; 3D decoration (stack, board, part models, mask) copied from the Elmer data set of the same geometry
Tools: power_electronics_mcp.modules.delivery.viz.switchcell.write_switchcell, peec.fields
Limits: layer J per voxel (two triangles per 0.1 mm voxel, full resolution); no component-body field (bodies) for PEEC yet."""

from __future__ import annotations

import numpy as np

from power_electronics_mcp.modules.delivery.viz.switchcell import write_switchcell

from . import fields as F


def _decode_models(E):
    out = {}
    for name, ms in (E.get("models") or {}).items():
        out[name] = [
            dict(
                color=m["color"],
                pos=F._b64(m["pos"], np.float32),
                idx=F._b64(m["idx"], np.uint32),
            )
            for m in ms
        ]
    return out


def write_peec_atlas(
    out_dir,
    sid,
    title,
    p,
    cell,
    freqs,
    currents,
    Z,
    elmer=None,
    description="",
    notes="",
):
    """currents: {f: element current vector}; Z: {f: complex}. Layers L1…L4 of cell.stack; vias = all solids named via*."""
    v = p.v
    h_mm = v.h * 1e3
    x0, y0 = v.x0 * 1e3, v.y0 * 1e3
    freqs = sorted(freqs)
    layers = []
    for name in ("L1", "L2", "L3", "L4"):
        z0, z1 = cell.stack[name]
        Js, cond = [], None
        for f in freqs:
            J, cond = F.layer_J(p, dict(I=currents[f]), z0 * 1e-3, z1 * 1e-3)
            Js.append(J)
        tri, ii, jj = F.raster_tris(cond, x0, y0, h_mm)
        ks = F.layer_levels(p, z0 * 1e-3, z1 * 1e-3)
        sig = np.max(v.sigma[ks][:, ii, jj], axis=0)
        layers.append(
            dict(
                name=name,
                z0=z0,
                z1=z1,
                tri=tri,
                sigma=sig,
                J=np.stack([J[ii, jj] * 1e-6 for J in Js]),
            )
        )
    vs = [s for s in cell.solids if s.name.startswith("via") and s.net is not None]
    vias = None
    if vs:
        I = np.array(
            [
                [
                    F.via_current(
                        p,
                        dict(I=currents[f]),
                        (
                            s.x0 * 1e-3,
                            s.x1 * 1e-3,
                            s.y0 * 1e-3,
                            s.y1 * 1e-3,
                            s.z0 * 1e-3,
                            s.z1 * 1e-3,
                        ),
                    )
                    for s in vs
                ]
                for f in freqs
            ]
        )
        vias = dict(
            xy=np.array([[(s.x0 + s.x1) / 2, (s.y0 + s.y1) / 2] for s in vs]),
            a=np.array([s.x1 - s.x0 for s in vs]),
            I=I,
            sigma=np.array([s.sigma or 5.8e7 for s in vs]),
            z=np.array([[s.z0, s.z1] for s in vs]),
        )
    w = 2 * np.pi * np.array(freqs)
    Zs = np.array([Z[f] for f in freqs])
    kw = {}
    if elmer is not None:
        kw = dict(
            stack=elmer.get("stack"),
            board=elmer.get("board"),
            models=_decode_models(elmer),
            parts=elmer.get("parts"),
            mask=elmer.get("mask"),
            ports=elmer.get("ports"),
        )
    return write_switchcell(
        out_dir,
        sid,
        title,
        layers=layers,
        freqs=freqs,
        Z=dict(R=Zs.real, L=Zs.imag / w),
        vias=vias,
        description=description,
        notes=notes,
        **kw,
    )
