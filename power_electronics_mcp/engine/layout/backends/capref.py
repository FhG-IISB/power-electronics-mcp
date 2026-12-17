from __future__ import annotations

import numpy as np

from power_electronics_mcp.core.runner import RunnerError


def run_capacitance_reference(
    t,
    kind: str,
    a_m: float | None = None,
    b_m: float | None = None,
    eps_r: float | None = None,
    r_m: float | None = None,
    d_m: float | None = None,
    n: int = 400,
    area_m2: float | None = None,
    layers: list | None = None,
):
    """Analytic capacitance references via power_electronics_mcp.modules.layout.capref .
    kind 'sphere' (a_m -> C = 4 pi eps0 a), 'coated_sphere' (a_m, b_m, eps_r -> concentric
    shell), 'love_disks' (r_m, d_m, n -> two coaxial disks, Love integral; the kernel is
    sharply peaked for small kappa = d/R so n must resolve it - n >= ~40/kappa is ENFORCED
    and unresolvable geometries (need > 4000) are rejected),
    'layered_plate' (area_m2, layers [{t_m, eps_r}] -> exact series EPS0*A/sum(t/e)). All
    values in F (SI). These are analytic references for the field solvers (fastcap_capacitance,
    elmer electrostatics)."""
    from power_electronics_mcp.modules.layout.capref import (
        coated_sphere,
        love_disks,
        sphere,
    )
    from power_electronics_mcp.modules.layout.capref import layered_plate as lp_cap

    def _num(v, what, required=True):
        if v is None:
            if required:
                raise RunnerError(f"{what} is required for kind {kind!r}")
            return None
        try:
            f = float(v)
        except (TypeError, ValueError) as e:
            raise RunnerError(f"{what} must be a number, got {v!r}") from e
        if not np.isfinite(f):
            raise RunnerError(f"{what} must be finite, got {v!r}")
        return f

    if kind == "sphere":
        a = _num(a_m, "a_m")
        if a <= 0:
            raise RunnerError("a_m must be > 0")
        return {"ok": True, "C_f": float(sphere(a))}
    if kind == "coated_sphere":
        a, b = _num(a_m, "a_m"), _num(b_m, "b_m")
        er = _num(eps_r, "eps_r")
        if a <= 0 or b < a:
            raise RunnerError("coated_sphere needs 0 < a_m <= b_m")
        if er <= 1:
            raise RunnerError("eps_r must be > 1")
        return {"ok": True, "C_f": float(coated_sphere(a, b, er))}
    if kind == "love_disks":
        R, d = _num(r_m, "r_m"), _num(d_m, "d_m")
        ni = int(_num(n, "n"))
        if R <= 0 or d <= 0:
            raise RunnerError("r_m and d_m must be > 0")
        if not (4 <= ni <= 4000):
            raise RunnerError("n must be in [4, 4000]")
        kappa = d / R
        need = 40.0 / kappa
        if need > 4000:
            raise RunnerError(
                f"kappa = d/R = {kappa:g} is so small the Love kernel needs "
                f"n >= {need:.0f} (> 4000) - not resolvable with the supported n"
            )
        if ni < int(np.ceil(need)):
            raise RunnerError(
                f"kappa = d/R = {kappa:g} needs n >= {int(np.ceil(need)):d} to resolve "
                f"the Love kernel (got {ni})"
            )
        c = float(love_disks(R, d, ni))
        if not np.isfinite(c) or c <= 0:
            raise RunnerError(
                "love_disks returned a non-positive or non-finite capacitance"
            )
        return {"ok": True, "C_f": c}
    if kind == "layered_plate":
        area = _num(area_m2, "area_m2")
        if area <= 0:
            raise RunnerError("area_m2 must be > 0")
        if not layers:
            raise RunnerError("layers must be a non-empty list of {t_m, eps_r}")
        lay = []
        for i, x in enumerate(layers):
            t = _num(x.get("t_m"), f"layers {i} t_m")
            er = _num(x.get("eps_r"), f"layers {i} eps_r")
            if t <= 0 or er <= 1:
                raise RunnerError(f"layers {i}: t_m > 0 and eps_r > 1 required")
            lay.append((t, er))
        return {"ok": True, "C_f": float(lp_cap(area, lay))}
    raise RunnerError(
        f"kind must be one of sphere/coated_sphere/love_disks/layered_plate, got {kind!r}"
    )
