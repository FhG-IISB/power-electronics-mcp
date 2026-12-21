"""OpenMagnetics (PyOpenMagnetics 1.7.41, MIT code / Apache-2.0 data) wrapper: build and wind a two-winding transformer (any shape/bobbin), read back the turn
envelopes (→ identical geometry for Elmer), leakage inductance, custom litz.
Recipe: bobbin as dict with windingWindows[0].sectionsOrientation = overlapping|contiguous
(do NOT set sectionsAlignment → EngineError 'stoi'). set_intersection_insulation has NO effect (P–S gap stays 0.03 mm) → the P–S distance
(layer spacer, chamber wall) is set by shifting the S turns in the wound JSON (shift()); OM leakage follows the turn coordinates."""

from __future__ import annotations

import copy
import functools

try:
    import PyOpenMagnetics as PyOM
except ImportError as e:  # pragma: no cover - only when the optional extra is missing
    raise ImportError(
        "the OpenMagnetics backend needs PyOpenMagnetics - "
        "pip install power-electronics-mcp[openmagnetics]"
    ) from e

from .axi2d import Rect

T_INS = {"layer": (0.05e-3, 2), "chamber": (1.0e-3, 1)}  # 2 × 0.05 mm tape / 1 mm wall


SHAPE, BOBBIN = "PQ 50/50", "Bobbin PQ 50/50"


@functools.lru_cache(maxsize=1)
def _db():
    PyOM.load_databases({})
    return True


def _load(bobbin=None):
    """bobbin: OM name, or a bobbin dict (e.g. from bobbin_window()) → deep copy."""
    _db()
    if isinstance(bobbin, dict):
        return copy.deepcopy(bobbin)
    return PyOM.find_bobbin_by_name(bobbin or BOBBIN)


def bobbin_window(name: str, r0: float, r1: float, height: float) -> dict:
    """OM bobbin with the winding window set to the vendor drawing (r0…r1 radial, height centred on z = 0), e.g. TDK coil former
    B65884E for PQ 40/40: OM's 'Bobbin PQ 40/40' is generic (height 26.8 vs 25.4 mm drawn)."""
    b = copy.deepcopy(_load(name))
    ww = b["processedDescription"]["windingWindows"][0]
    ww["width"], ww["height"], ww["coordinates"] = (
        r1 - r0,
        height,
        [0.5 * (r0 + r1), 0.0] + list(ww["coordinates"][2:]),
    )
    ww["area"] = (r1 - r0) * height
    b["name"] = f"{name} (window {r0 * 1e3:g}-{r1 * 1e3:g} x {height * 1e3:g} mm)"
    return b


def with_pitch(wire, factor: float) -> dict:
    """Wire dict with the outer diameter scaled by `factor` → OM places turns at pitch = factor × Ø (winding tolerance, bulge).
    Use the returned wire ONLY for winding/placement; losses with the true bundle (bare Ø, strands)."""
    _db()
    w = copy.deepcopy(PyOM.find_wire_by_name(wire) if isinstance(wire, str) else wire)
    od = w["outerDiameter"]
    w["outerDiameter"] = {
        "nominal": factor
        * (
            od["nominal"]
            if isinstance(od, dict) and od.get("nominal")
            else od.get("maximum")
            if isinstance(od, dict)
            else od
        )
    }
    if factor != 1.0:
        w["name"] = f"{w['name']} pitch {factor:g}"
    return w


def layers(mag: dict) -> dict[str, int]:
    """Number of distinct radial (layer) or axial (chamber) turn rows per winding, from the turn coordinates."""
    out = {}
    for t in mag["coil"]["turnsDescription"]:
        out.setdefault(t["winding"], set()).add(round(t["coordinates"][0] * 1e5))
    return {k: len(v) for k, v in out.items()}


def core(material="N97", shape=None):
    _db()
    return PyOM.calculate_core_data(
        {
            "functionalDescription": {
                "name": "core",
                "type": "two-piece set",
                "shape": shape or SHAPE,
                "material": material,
                "gapping": [],
                "numberStacks": 1,
            }
        },
        False,
    )


def custom_litz(d_s: float, n: int, base: str | None = None) -> dict:
    """Litz with any strand count (outer Ø from OM's served-litz IEC formula; matches the catalogue within 2 %)."""
    import copy

    _db()
    base = base or next(
        w["name"]
        for w in PyOM.get_wires()
        if w.get("type") == "litz"
        and w["name"].endswith(f"x{d_s * 1e3:g} - Grade 1 - Single Served")
    )
    w = copy.deepcopy(PyOM.find_wire_by_name(base))
    w["name"] = f"Litz {n}x{d_s * 1e3:g} custom"
    w["numberConductors"] = n
    w["outerDiameter"] = {
        "nominal": PyOM.get_wire_outer_diameter_served_litz(d_s, n, 1, 1, "IEC 60317")
    }
    return w


def build(
    N: int,
    wire,
    arrangement: str,
    material="N97",
    Ns: int | None = None,
    d_ps: float | None = None,
    shape: str | None = None,
    bobbin: str | None = None,
) -> dict:
    """arrangement: 'layer' (P inside, S outside) or 'chamber' (two sections along z); d_ps overrides the P–S insulation thickness."""
    bob = copy.deepcopy(_load(bobbin))
    bob["processedDescription"]["windingWindows"][0]["sectionsOrientation"] = (
        "overlapping" if arrangement == "layer" else "contiguous"
    )
    coil = {
        "bobbin": bob,
        "functionalDescription": [
            {
                "name": "P",
                "numberTurns": N,
                "numberParallels": 1,
                "isolationSide": "primary",
                "wire": wire,
            },
            {
                "name": "S",
                "numberTurns": Ns or N,
                "numberParallels": 1,
                "isolationSide": "secondary",
                "wire": wire,
            },
        ],
    }
    wound = PyOM.wind(coil, 1, [0.5, 0.5], [0, 1], [])
    mag = {"core": core(material, shape), "coil": wound}
    gap0 = gap(mag, arrangement)
    want = (T_INS[arrangement][0] * T_INS[arrangement][1]) if d_ps is None else d_ps
    if arrangement == "layer":
        shift(mag, "S", dr=want - gap0)
    else:  # chamber: move S away from P along z
        e = envelopes(mag)
        sgn = 1.0 if e["S"].z0 >= e["P"].z1 - 1e-9 else -1.0
        shift(mag, "S", dz=sgn * (want - gap0))
    return mag


def gap(mag: dict, arrangement: str) -> float:
    e = envelopes(mag)
    if arrangement == "layer":
        return e["S"].r0 - e["P"].r1
    return max(e["S"].z0 - e["P"].z1, e["P"].z0 - e["S"].z1)


def shift(mag: dict, winding: str, dr: float = 0.0, dz: float = 0.0) -> dict:
    """Move all turns (and their layer/section records) of one winding in the wound coil JSON."""
    c = mag["coil"]
    for t in c.get("turnsDescription") or []:
        if t["winding"] == winding:
            t["coordinates"][0] += dr
            t["coordinates"][1] += dz
    for key in ("layersDescription", "sectionsDescription"):
        for t in c.get(key) or []:
            if t.get("name", "").startswith(winding + " "):
                t["coordinates"][0] += dr
                t["coordinates"][1] += dz
    return mag


def envelopes(mag: dict) -> dict[str, Rect]:
    """Bounding rectangle of the turns (outer diameter) of each winding, in (r, z) metres."""
    out = {}
    for t in mag["coil"]["turnsDescription"]:
        w = t["winding"]
        (x, y) = t["coordinates"][:2]
        dx, dy = t["dimensions"][:2]
        r = out.get(w)
        e = (x - dx / 2, x + dx / 2, y - dy / 2, y + dy / 2)
        out[w] = (
            e
            if r is None
            else (min(r[0], e[0]), max(r[1], e[1]), min(r[2], e[2]), max(r[3], e[3]))
        )
    return {k: Rect(*v) for k, v in out.items()}


def fits(mag: dict) -> bool:
    """All turns inside the bobbin winding window."""
    ww = mag["coil"]["bobbin"]["processedDescription"]["windingWindows"][0]
    x0 = ww["coordinates"][0] - ww["width"] / 2
    x1 = x0 + ww["width"]
    h = ww["height"] / 2
    return all(
        x0 - 1e-6 <= v.r0
        and v.r1 <= x1 + 1e-6
        and -h - 1e-6 <= v.z0
        and v.z1 <= h + 1e-6
        for v in envelopes(mag).values()
    )


def leakage(mag: dict, f: float) -> float:
    """Leakage inductance seen from P with S shorted (OpenMagnetics, energy method) [H]."""
    r = PyOM.calculate_leakage_inductance(mag, f, 0)
    return r["leakageInductancePerWinding"][1]["nominal"]
