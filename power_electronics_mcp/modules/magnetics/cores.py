"""Drawing-based core geometry. Top-view outlines in the first quadrant (x ≥ 0, y ≥ 0; core mirror-symmetric
to x = 0 and y = 0), z = centre-post axis, z = 0 mating plane, one half occupies 0 ≤ z ≤ B. Units: metres.

PQ cores: data YAML extracted from the vendor drawing (magnetics/cores/pq/<part>_<vendor>.yaml). Values the drawing does not
dimension (e.g. TDK PQ: slanted plate edges) are taken from the drawing scale and flagged `unclear` in the YAML — keep that caveat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from matplotlib.path import Path as MPath


def _arc(r, a0, a1, n):
    a = np.linspace(a0, a1, n)
    return np.c_[r * np.cos(a), r * np.sin(a)]


@dataclass
class Outline:
    """Closed Q1 polygon; `phys[i]` = True if edge i (pts[i] → pts[i+1]) is a physical surface (False: symmetry axis)."""

    pts: np.ndarray
    phys: np.ndarray

    def inside(self, x, y):
        return MPath(self.pts).contains_points(np.c_[x, y], radius=1e-12)

    def area_q1(self):
        x, y = self.pts[:, 0], self.pts[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def project(self, x, y):
        """Closest point on the physical edges; returns (xp, yp, distance)."""
        P = np.c_[x, y]
        A = self.pts[:-1][self.phys]
        B = self.pts[1:][self.phys]
        d = B - A
        L2 = np.maximum(np.sum(d * d, axis=1), 1e-30)
        t = np.clip(((P[:, None, :] - A[None]) * d[None]).sum(-1) / L2[None], 0, 1)
        Q = A[None] + t[..., None] * d[None]
        dist = np.linalg.norm(Q - P[:, None, :], axis=-1)
        k = np.argmin(dist, axis=1)
        q = Q[np.arange(len(P)), k]
        return q[:, 0], q[:, 1], dist[np.arange(len(P)), k]


@dataclass
class PQCore:
    name: str
    A: float
    C: float
    E: float
    F: float
    B: float
    D: float  # drawing letters (TDK), metres; B, D = one half
    x_tip: float
    plate_knee: tuple
    plate_neck: tuple  # scaled from drawing (unclear in the YAML)
    A_e: float
    l_e: float
    V_e: float
    A_min: float
    mass: float
    source: str

    @classmethod
    def from_yaml(cls, path):
        y = yaml.safe_load(open(path))
        dim = (
            {
                d["id"] if isinstance(d, dict) and "id" in d else None: d
                for d in y.get("dimensions", [])
            }
            if isinstance(y.get("dimensions"), list)
            else {}
        )
        mm = 1e-3
        seg = {s["n"]: s for s in y["outline_top_view"]["back_plate"]["segments_q1"]}
        ep = y["effective_parameters"]
        # every size from the YAML (previously the 50/50 numbers were hard-coded here → a new core loaded 50/50 geometry silently)
        dd = y["derived_dimensions"]
        nom = {k: float(dim[k]["nominal"]) for k in ("A", "C", "E", "F")}
        xt = dd["x_tip"]
        x_tip = float(xt.get("value_used", xt.get("value_scaled", xt.get("value_min"))))
        return cls(
            name=y.get("name", Path(path).stem),
            A=nom["A"] * mm,
            C=nom["C"] * mm,
            E=nom["E"] * mm,
            F=nom["F"] * mm,
            B=float(dd["B"]["value"]) * mm,
            D=float(dd["D"]["value"]) * mm,
            x_tip=x_tip * mm,
            plate_knee=tuple(np.array(seg[4]["to"]) * mm),
            plate_neck=tuple(np.array(seg[5]["to"]) * mm),
            A_e=ep["A_e"]["value"] * mm**2,
            l_e=ep["l_e"]["value"] * mm,
            V_e=ep["V_e"]["value"] * mm**3,
            A_min=ep["A_min"]["value"] * mm**2,
            mass=ep["mass_approx"]["value"] * 1e-3,
            source=str(path),
        )

    # --- derived ---
    @property
    def r_post(self):
        return self.F / 2

    @property
    def r_leg(self):
        return self.E / 2

    @property
    def y_t(self):
        return float(np.sqrt(self.r_leg**2 - self.x_tip**2))

    @property
    def r_corner(self):
        return float(np.hypot(self.A / 2, self.C / 2))

    def leg(self, n_arc=181):
        a0 = np.arctan2(self.y_t, self.x_tip)
        arc = _arc(self.r_leg, a0, 0.0, n_arc)  # from the tip down to the x axis
        pts = np.vstack(
            [
                [self.r_leg, 0],
                [self.A / 2, 0],
                [self.A / 2, self.C / 2],
                [self.x_tip, self.C / 2],
                [self.x_tip, self.y_t],
                arc[1:],
            ]
        )
        phys = np.ones(len(pts) - 1, bool)
        phys[0] = False  # y = 0 edge = symmetry
        return Outline(pts, phys)

    def plate(self, n_arc=91, flush=True):
        """Back plate: rectangle minus the window-side cut-out (→ knee → neck → post circle).
        flush=True (default): the slanted edge runs from the leg-tip corner (x_tip, C/2) to the knee, i.e. it ends flush with the outer leg
        as on real PQ cores. flush=False: literal drawing reading (edge starts at (x_tip, y_t), short x = x_tip step)."""
        nx, ny = self.plate_neck
        a_neck = np.arctan2(ny, nx)  # neck end snapped to the post circle (YAML U1)
        arc = _arc(self.r_post, a_neck, np.pi / 2, n_arc)
        tip = (
            [[self.x_tip, self.C / 2]]
            if flush
            else [[self.x_tip, self.C / 2], [self.x_tip, self.y_t]]
        )
        pts = np.vstack(
            [
                [0, 0],
                [self.A / 2, 0],
                [self.A / 2, self.C / 2],
                *tip,
                list(self.plate_knee),
                arc,
                [0, 0],
            ]
        )
        phys = np.ones(len(pts) - 1, bool)
        phys[0] = False
        phys[-1] = False
        return Outline(pts, phys)

    def volume_set(self):
        t = self.B - self.D
        return 2 * (
            4 * self.plate().area_q1() * t
            + np.pi * self.r_post**2 * self.D
            + 2 * 2 * self.leg().area_q1() * self.D
        )

    def report(self, density=4850.0):
        """Checks against datasheet values (density N97 ≈ 4850 kg/m³)."""
        legs = 4 * self.leg().area_q1()
        return dict(
            A_post_mm2=np.pi * self.r_post**2 * 1e6,
            A_min_mm2=self.A_min * 1e6,
            A_legs_mm2=legs * 1e6,
            A_plate_mm2=4 * self.plate().area_q1() * 1e6,
            V_set_mm3=self.volume_set() * 1e9,
            V_e_mm3=self.V_e * 1e9,
            mass_g=self.volume_set() * density * 1e3,
            mass_datasheet_g=self.mass * 1e3,
        )
