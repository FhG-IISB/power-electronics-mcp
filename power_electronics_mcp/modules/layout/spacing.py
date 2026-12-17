"""PCB electrical spacing (conductor ↔ conductor / plated hole) after IPC-2221 Table 6-1 — design-rule helper for layout generators.

B1 = internal conductors (any elevation), B2 = external uncoated (sea level … 3050 m), B4 = external with permanent polymer coating,
A6 = external component lead/termination with conformal coating. Values in mm; above 500 V: value(500 V) + per-volt increment × (V − 500).
Voltage = peak working voltage between the two conductors (DC or AC peak; for a half-bridge use the highest V_DS that can occur,
conservatively the device rating). Status: values from secondary sources (Siemens EDA blog 2025-04, JLCPCB/Altium calculators, all
quoting Table 6-1; the Siemens text notes the numbers are identical in IPC-2221B/C) — NOT checked against the standard text.
IPC-2221 is a generic design standard; product safety standards (IEC 60664-1, IEC 61800-5-1, IEC 62368-1) can require more and
distinguish clearance / creepage / solid insulation (inner layers of a laminate = solid insulation, no creepage path)."""

from __future__ import annotations

import bisect

# upper voltage limits of the table rows (V) and the spacing per class (mm); last entry = 500 V row
_V = [15, 30, 50, 100, 150, 170, 250, 300, 500]
_TAB = {  # only B1 so far (500 V row and per-volt increment confirmed by a worked example in the Siemens source; lower rows: calculators)
    "B1": ([0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.25], 0.0025),
}  # TODO B2/B4/A6 (outer layers) only after checking against a primary copy of Table 6-1


def ipc2221(v: float, cls: str = "B1") -> float:
    """Minimum spacing in mm for peak voltage v (V) and IPC-2221 class (so far only B1 = internal conductors)."""
    rows, per_v = _TAB[cls]
    v = abs(float(v))
    if v > 500:
        return rows[-1] + per_v * (v - 500)
    return rows[bisect.bisect_left(_V, v)]


# ---------------------------------------------------------------------------------------------------------------------------------
# Rule check on box geometry (layout generators with axis-aligned solids)
# rules = {"outer": float | callable(V) -> mm, "inner": float | callable(V) -> mm}
#   lab default (user practice): outer = the drain–source pad gap of the power-transistor footprint; inner = ipc2221(V, "B1").
#   Standard-based designs (IEC 60664-1 / 61800-5-1 / 62477-1 …: pollution degree, material group, overvoltage category, altitude,
#   insulation type) need the NORMATIVE TABLES FROM THE USER (licensed copies; not reproduced in the KB) → pass them as callables.
# volts = {(net_a, net_b): peak V}; pairs not listed use volts["*"]; pairs with 0 V or listed as low-voltage are skipped.
def box_gap(a, b) -> float:
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0.0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0.0)
    return (dx * dx + dy * dy) ** 0.5


def check(
    solids,
    layers: dict,
    outer: set,
    volts: dict,
    rules: dict,
    skip=lambda s: False,
    exempt=lambda a, b: False,
) -> list:
    """layers: {name: (z0, z1)}; outer: names of outer layers. Returns violations [(layer, net_a, net_b, gap, required, a.name, b.name)].
    exempt(a, b): pairs allowed below the rule (e.g. the two terminals of one component, whose footprint sets its own spacing)."""
    out = []
    for L, (z0, z1) in layers.items():
        S = [
            s
            for s in solids
            if s.net and s.z0 >= z0 - 1e-9 and s.z1 <= z1 + 1e-9 and not skip(s)
        ]
        rule = rules["outer" if L in outer else "inner"]
        for i, a in enumerate(S):
            for b in S[i + 1 :]:
                if a.net == b.net:
                    continue
                v = volts.get(
                    (a.net, b.net), volts.get((b.net, a.net), volts.get("*", 0.0))
                )
                if not v or exempt(a, b):
                    continue
                req = rule(v) if callable(rule) else float(rule)
                g = box_gap(a, b)
                if g < req - 1e-9:
                    out.append(
                        (L, a.net, b.net, round(g, 3), round(req, 3), a.name, b.name)
                    )
    return out
