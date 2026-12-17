"""FFT-accelerated voxel PEEC for PCB switch cells.
  from power_electronics_mcp.engine.layout.backends.peec import PEEC, voxelize, Box, PortSpec
  p = PEEC(voxelize(boxes, h, ports=[port], ...), guard=SysGuard(), spec_dtype=np.float32); p.prepare_batched(); r = p.solve(f)
Modules: solver (PEEC: MNA, GMRES + Schur-LU preconditioner, FFT matvec loop|batched), voxel (boxes → voxels, z_split for skin
across copper layers), kernels (Hoer–Love exact/far), fields (layer J, via currents, switchcell reader), atlas (LE-Atlas data set),
gpu (optional torch matvec, run only in the GPU run cage), surfimp (unverified skin correction for thick bodies), testgeoms
(analytic test geometries)."""

from power_electronics_mcp.core.runner import RunnerError

import numpy as np

from .solver import PEEC
from .voxel import Box, PortSpec, Voxels, voxelize, z_levels  # noqa: F401


def run_peec_parasitics(
    t,
    boxes: list[dict],
    f_hz: float,
    h_mm: float,
    dz_max_mm: float | None = None,
    port_gap: dict | None = None,
    port_axis: str = "z",
    timeout_s: int = 120,
):
    """Layout parasitic R/L via power_electronics_mcp.modules.layout.peec (magnetostatic PEEC."""
    import time as _time


    if f_hz <= 0.0 or h_mm <= 0.0:
        raise RunnerError("f_hz and h_mm must be > 0")
    if timeout_s <= 0:
        raise RunnerError("timeout_s must be > 0")
    if port_gap is None:
        raise RunnerError(
            "port_gap is required (a thin insulating slot across the conductor)"
        )
    if port_axis not in ("x", "y", "z"):
        raise RunnerError(f"port_axis must be 'x', 'y' or 'z', got {port_axis!r}")
    if not boxes:
        raise RunnerError("boxes must be a non-empty list")
    bl = []
    for b in boxes:
        try:
            sigma = float(b.get("sigma", 5.8e7))
            if sigma < 0:
                raise RunnerError(f"box {b!r}: sigma must be >= 0")
            bl.append(
                Box(
                    x0=float(b["x0"]),
                    x1=float(b["x1"]),
                    y0=float(b["y0"]),
                    y1=float(b["y1"]),
                    z0=float(b["z0"]),
                    z1=float(b["z1"]),
                    sigma=sigma,
                    name=b.get("name", ""),
                )
            )
        except (KeyError, TypeError, ValueError) as e:
            raise RunnerError(f"bad box {b!r}: {e}") from e
    if not all(b.x1 > b.x0 and b.y1 > b.y0 and b.z1 > b.z0 for b in bl):
        raise RunnerError("every box needs x1>x0, y1>y0, z1>z0")
    # pre-allocation cost gate: estimate the voxel count from the geometry before voxelize/PEEC
    # allocate anything (a fine geometry can exhaust memory during setup - review F5)
    h = h_mm * 1e-3
    dz = h if dz_max_mm is None else dz_max_mm * 1e-3
    nx = max(int(np.ceil(max(b.x1 for b in bl) / h)) + 1, 1)
    ny = max(int(np.ceil(max(b.y1 for b in bl) / h)) + 1, 1)
    nz = max(int(np.ceil(max(b.z1 for b in bl) / dz)) + 1, 1)
    est_cells = nx * ny * nz
    est_gb = est_cells * 64 / 2**30  # ~64 B/cell of FFT work arrays (conservative)
    if est_gb * 40.0 > timeout_s:
        raise RunnerError(
            f"PEEC solve would need ~{est_gb:.1f} GB by geometry estimate (est. >{timeout_s} s at ~40 s/GB) "
            f"- refine h/dz or raise timeout_s"
        )
    try:
        g = port_gap
        ports = [
            PortSpec(
                gap=Box(
                    x0=float(g["x0"]),
                    x1=float(g["x1"]),
                    y0=float(g["y0"]),
                    y1=float(g["y1"]),
                    z0=float(g["z0"]),
                    z1=float(g["z1"]),
                    sigma=0.0,
                    name=g.get("name", "gap"),
                ),
                axis=port_axis,
            )
        ]
    except (KeyError, TypeError, ValueError) as e:
        raise RunnerError(f"bad port_gap {port_gap!r}: {e}") from e
    try:
        v = voxelize(
            bl,
            h_mm * 1e-3,
            ports=ports,
            dz_max=None if dz_max_mm is None else dz_max_mm * 1e-3,
            scale=1.0,
        )
    except ValueError as e:
        raise RunnerError(f"voxelize failed: {e}") from e
    try:
        p = PEEC(v, guard=None, verbose=False)
    except ValueError as e:
        raise RunnerError(
            f"PEEC setup failed (are the port electrodes connected?): {e}"
        ) from e
    mem = float(p.peak_estimate() / 2**30)
    if mem * 40.0 > timeout_s:
        # fft-peec: ~10-80 s at 2.5 GB (roughly 40 s per GB); a synchronous solve can't be
        # interrupted, so a large estimate is rejected up front rather than hanging the session
        raise RunnerError(
            f"PEEC solve would need ~{mem:.1f} GB (est. >{timeout_s} s at ~40 s/GB) - refine h/dz or raise timeout_s"
        )
    t0 = _time.time()
    r = p.solve(f_hz)
    info = r.get("info")
    if info is not None and info != 0:
        raise RunnerError(f"PEEC GMRES did not converge (info={info})")
    return {
        "ok": True,
        "R_ohm": float(r["R"]),
        "L_H": float(r["L"]),
        "Z_ohm_complex": str(complex(r["Z"])),
        "kcl_max": float(r["kcl_max"]),
        "method": r["method"],
        "iters": int(r["iters"]),
        "solve_s": round(_time.time() - t0, 2),
        "mem_est_gb": mem,
        "voxels": str(v.shape),
    }
