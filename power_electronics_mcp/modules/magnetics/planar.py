"""Sole geometry source for the planar matrix transformer (spec §6).

Parametric E+PLT core (centre leg c × depth dd, outer legs c/2, plate c/2, window width w per side,
window height h) and PCB layer stack (layer sequence with copper thickness, turns per layer, insulation distances).
Coordinates: x across the centre leg (window width), y = core depth, z = stack height; origin at the core centre, bottom.
All dimensions in metres. Consumers: CAD (build123d, `to_solids`), FEM (FEMMT/gmsh), KiCad (kiutils).
"""

from __future__ import annotations

import dataclasses as dc

# PCB stack defaults (Würth/Eurocircuits rules; override per project)
D_INS_MIN = 0.2e-3  # m, min P-S insulation (prepreg)
MARGIN_W = 0.6e-3  # m, copper edge to PCB edge + gap to core, per side
CLR_H = 0.25e-3  # m, stack to core clearance (top/bottom)
SPACING = {
    18e-6: 0.10e-3,
    35e-6: 0.15e-3,
    70e-6: 0.20e-3,
    105e-6: 0.25e-3,
    140e-6: 0.30e-3,
    210e-6: 0.40e-3,
}  # trace gap per Cu thickness


@dc.dataclass
class Core:
    c: float  # centre-leg width (x)
    dd: float  # core depth (y)
    w: float  # window width per side (x)
    h: float  # window height (z, E half)

    @property
    def wall(self):
        return self.c / 2

    @property
    def X(self):
        return 2 * self.c + 2 * self.w

    @property
    def H(self):
        return self.h + 2 * self.wall

    @property
    def Ae(self):
        return self.c * self.dd


@dc.dataclass
class Layer:
    winding: str  # "P" or "S"
    t_cu: float
    turns: int
    z0: float  # bottom edge of the copper


@dc.dataclass
class Stack:
    layers: list[Layer]
    w_eff: float  # copper width in the window
    spacing: float  # conductor spacing
    margin: float  # copper edge → PCB edge margin
    overhang: float  # winding head outside the core in y (per side)

    @property
    def height(self):
        top = max(l.z0 + l.t_cu for l in self.layers)
        return top + 0.1e-3


@dc.dataclass
class Trafo:
    N: int
    core: Core
    stack: Stack
    pitch: float  # centre-to-centre distance of the cores in x

    def module_bbox(self):
        y = self.core.dd + 2 * (self.stack.w_eff + self.stack.margin) + 6e-3
        return (self.core.X, y, self.core.H)


def from_row(r) -> Trafo:
    """Transformer from a sweep result row (pandas Series / dict)."""
    Lp, G, Np, tcu = int(r["Lp"]), int(r["G"]), int(r["Np"]), float(r["tcu"])
    tpl = Np // Lp
    # layer sequence per interleaving
    if G == 2 * Lp - 1:
        seq = ["P", "S"] * Lp
    elif G == 2:
        seq = ["S"] * (Lp // 2) + ["P"] * Lp + ["S"] * (Lp - Lp // 2)
    else:
        seq = ["P"] * Lp + ["S"] * Lp
    z = CLR_H + 0.1e-3
    layers = []
    for k, wdg in enumerate(seq):
        layers.append(Layer(wdg, tcu, tpl if wdg == "P" else 1, z))
        if k < len(seq) - 1:
            z += tcu + (float(r["d_ins"]) if seq[k + 1] != wdg else D_INS_MIN)
    weff = float(r["weff"])
    st = Stack(layers, weff, SPACING[tcu], MARGIN_W, 3e-3)
    h = z + tcu + 0.1e-3 + CLR_H
    core = Core(float(r["c"]), float(r["dd"]), weff + 2 * MARGIN_W, h)
    return Trafo(int(r["N"]), core, st, core.X + 2e-3)


def to_solids(tr: Trafo, explode=0.0):
    """build123d solids: core halves (E + PLT) and copper windings per layer, for all N cores.
    Returns: list (name, solid, colour)."""
    from build123d import Box, Pos

    mm = 1e3
    out = []
    co = tr.core
    for k in range(tr.N):
        x0 = (k - (tr.N - 1) / 2) * tr.pitch * mm
        # E core at the bottom (plate + legs), PLT on top
        base = Pos(x0, 0, co.wall * mm / 2) * Box(co.X * mm, co.dd * mm, co.wall * mm)
        legs = [
            Pos(x0, 0, (co.wall + co.h / 2) * mm)
            * Box(co.c * mm, co.dd * mm, co.h * mm)
        ]
        for sgn in (-1, 1):
            xo = x0 + sgn * (co.c / 2 + co.w + co.wall / 2) * mm
            legs.append(
                Pos(xo, 0, (co.wall + co.h / 2) * mm)
                * Box(co.wall * mm, co.dd * mm, co.h * mm)
            )
        E = base
        for l in legs:
            E = E + l
        plt = Pos(x0, 0, (co.wall + co.h + co.wall / 2 + explode) * mm) * Box(
            co.X * mm, co.dd * mm, co.wall * mm
        )
        out += [(f"E{k}", E, "core"), (f"PLT{k}", plt, "core")]
        # windings: rectangular rings around the centre leg
        st = tr.stack
        for li, ly in enumerate(tr.stack.layers):
            zc = (co.wall + ly.z0 + ly.t_cu / 2) * mm
            n_t = ly.turns
            wt = (st.w_eff - (n_t - 1) * st.spacing) / n_t
            for t in range(n_t):
                gap_in = st.margin + t * (wt + st.spacing)
                ix = co.c + 2 * gap_in
                iy = co.dd + 2 * gap_in
                ox = ix + 2 * wt
                oy = iy + 2 * wt
                ring = Pos(x0, 0, zc) * Box(ox * mm, oy * mm, ly.t_cu * mm) - Pos(
                    x0, 0, zc
                ) * Box(ix * mm, iy * mm, ly.t_cu * mm * 1.5)
                out.append(
                    (
                        f"L{li}{ly.winding}t{t}_k{k}",
                        ring,
                        "P" if ly.winding == "P" else "S",
                    )
                )
    return out
