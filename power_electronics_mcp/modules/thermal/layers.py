"""1D layer elements for PCB/TIM stacks: via-field effective conductivity, solder with voids, TIM bond line + contacts.
Each returns quantities usable as spreading.Layer / Contact (via field verified vs Elmer)."""

from __future__ import annotations

import math

from power_electronics_mcp.engine.thermal.backends.spreading import Contact, Layer

K = {
    "cu": 385.0,
    "fr4": 0.3,
    "fr4_xy": 0.8,
    "air": 0.026,
    "sac305": 58.0,
    "al": 200.0,
    "al_cast": 130.0,
}


def via_field_k(
    pitch, d_drill, t_plate, k_cu=K["cu"], k_fill=K["air"], k_board=K["fr4"]
):
    """Effective through-plane k of a square via array (area-weighted parallel conduction, barrel + fill + board)."""
    A = pitch * pitch
    ro, ri = d_drill / 2 + t_plate, d_drill / 2
    Ab, Ah = math.pi * (ro * ro - ri * ri), math.pi * ri * ri
    return (k_cu * Ab + k_fill * Ah + k_board * (A - Ab - Ah)) / A


def pcb_layer(
    t, cu_fraction=0.0, via=None, k_board=K["fr4"], k_board_xy=K["fr4_xy"], name=""
):
    """Homogenised PCB sub-layer: copper fill fraction (in-plane parallel, through-plane series is the planes' job)
    and an optional via field dict(pitch, d_drill, t_plate) raising k_z. Returns an orthotropic Layer."""
    kz = (
        via_field_k(via["pitch"], via["d_drill"], via["t_plate"], k_board=k_board)
        if via
        else k_board
    )
    kxy = cu_fraction * K["cu"] + (1 - cu_fraction) * k_board_xy
    return Layer(t, kz, kxy, name)


def solder(t=100e-6, void=0.0, k=K["sac305"], name="solder"):
    """Solder joint with void fraction (area loss, voids treated as insulating columns → k_eff = k(1−void))."""
    return Layer(t, k * (1 - void), k * (1 - void), name)


def tim(blt, k, r_contact=0.0, name="tim"):
    """TIM: bond line blt (m), bulk k, total contact resistance r_contact (m² K/W, both faces). Returns [Layer, Contact]."""
    out = [Layer(blt, k, k, name)]
    if r_contact > 0:
        out.append(Contact(r_contact, name + "_contact"))
    return out
