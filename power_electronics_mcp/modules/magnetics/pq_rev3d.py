"""Body-fitted 3D revolved-prism model of a PQ core — drawing-true outline with SMOOTH surfaces (no staircase), builder for standard cores.
Generalised from a pot-core FEM builder to the full-height quarter model (|z|, asymmetric windings) and to the
power_electronics_mcp.modules.magnetics.rev3d.RevModel hooks.

Use (no decisions needed by the caller):
    from power_electronics_mcp.modules.magnetics.rev3d import for_core
    m = for_core(PQCore.from_yaml(...), {"P": [Disk…], "S": [Disk…]}, mu_r=2300)      # → PQRevModel
    m.run(d, {"P": N}) / m.run_cases(d, {...})                                          # as RevModel

Method: the plate zone (D ≤ |z| ≤ B, r ≥ r_post) and the outer-leg zone (|z| < D, r ≥ r_leg) are meshed structured (transfinite,
spacing hz) so every node row has the same radial columns. Per ray φ_j the radius is mapped piecewise linearly with fixed column knots:
column k_out → outer face min(A/2/cosφ, C/2/sinφ) (leg rows, φ ≤ φ_tip) or plate outline (outer face / flush cut-out edge); the leg inner
arc (r_leg) is circular anyway. Blend zones below the plate (tz1, above the windings) and above it (tz2) take up the different maps of leg
and plate rows. Prisms are then labelled core/air from their NEW centroids. Rays at the outline vertices (corner, leg tip, knee, neck) and
denser around the neck. Checks (raise): every wedge has positive corner Jacobians; reported: core volume vs PQCore.volume_set().
Not represented: leg-tip face x = x_tip between the tip ray and the neck (assigned by centroid, < 0.5 % volume).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from power_electronics_mcp.engine.magnetics.backends.axi2d import Disk, Rect
from power_electronics_mcp.modules.magnetics.rev3d import RevModel, _shapes

STRUCT = ("pz", "lz", "tz1", "tz2")


@dataclass
class PQRevModel(RevModel):
    core: object = None
    hz: float = 0.4e-3
    z_t1: float = 0.0
    dz_t2: float = 3.0e-3
    k_out: float = 0.0
    rz: float = 0.0
    neck_step_deg: float = 2.5
    max_compress: float = 3.0  # cap of the column compression inside the plate outline (neck: 12.8× → ill-conditioned)
    plate_knots: str = "cap"  # "moving" = only as many columns as fit go into the plate sliver (tip compression kept),
    # the rest into the cut-out air → outline fitted up to the neck; "cap" = whole column range → KP, capped

    # ---------- zones: post core, structured plate/leg zones, blend zones ----------
    def _zones(self):
        c = self.core
        B, D = c.B, c.D
        return [
            ("post", Rect(0, c.r_post, -B, B)),
            ("pz", Rect(c.r_post, self.rz, D, B)),
            ("pz", Rect(c.r_post, self.rz, -B, -D)),
            ("lz", Rect(c.r_leg, self.rz, -D, D)),
            ("tz1", Rect(c.r_post, c.r_leg, self.z_t1, D)),
            ("tz1", Rect(c.r_post, c.r_leg, -D, -self.z_t1)),
            ("tz2", Rect(c.r_post, self.rz, B, B + self.dz_t2)),
            ("tz2", Rect(c.r_post, self.rz, -B - self.dz_t2, -B)),
        ]

    def _structure(self, gmsh, groups):
        """Transfinite plate/leg/blend zones; interval counts balanced on opposite sides (sides split by neighbouring zones)."""
        surfs = [t for zn in STRUCT for t in groups.get(zn, [])]
        side = {}
        n = {}
        for sf in surfs:
            x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(2, sf)
            tol = 1e-9
            sd = {"b": [], "t": [], "l": [], "r": []}
            for _, cv in gmsh.model.getBoundary([(2, sf)], oriented=False):
                a0, b0, _, a1, b1, _ = gmsh.model.getBoundingBox(1, cv)
                L = max(a1 - a0, b1 - b0)
                n.setdefault(cv, max(1, int(round(L / self.hz))))
                if (b1 - b0) < (
                    a1 - a0
                ):  # horizontal (gmsh pads bounding boxes by ~1e-7)
                    sd["b" if abs(b0 - y0) < 1e-6 else "t"].append((cv, L))
                else:
                    sd["l" if abs(a0 - x0) < 1e-6 else "r"].append((cv, L))
            assert all(sd.values()), (
                f"structured zone {sf} bbox {(x0, y0, x1, y1)}: side missing {sd}"
            )
            side[sf] = sd
        for _ in range(20):  # balance opposite sides (shared curves → iterate)
            changed = False
            for sf, sd in side.items():
                for a, b in (("b", "t"), ("l", "r")):
                    na, nb = sum(n[c] for c, _ in sd[a]), sum(n[c] for c, _ in sd[b])
                    if na != nb:
                        small = sd[a] if na < nb else sd[b]
                        cv = max(small, key=lambda x: x[1])[0]
                        n[cv] += abs(na - nb)
                        changed = True
            if not changed:
                break
        else:
            raise RuntimeError("transfinite interval counts could not be balanced")
        for cv, k in n.items():
            gmsh.model.mesh.setTransfiniteCurve(cv, k + 1)
        for sf in surfs:
            pts = [
                p
                for _, p in gmsh.model.getBoundary(
                    [(2, sf)], combined=False, oriented=False, recursive=True
                )
            ]
            xy = {p: gmsh.model.getValue(0, p, [])[:2] for p in set(pts)}
            xs = [v[0] for v in xy.values()]
            ys = [v[1] for v in xy.values()]
            corners = [
                min(xy, key=lambda p: (xy[p][0] - X) ** 2 + (xy[p][1] - Y) ** 2)
                for X, Y in (
                    (min(xs), min(ys)),
                    (max(xs), min(ys)),
                    (max(xs), max(ys)),
                    (min(xs), max(ys)),
                )
            ]
            gmsh.model.mesh.setTransfiniteSurface(sf, cornerTags=corners)

    def _phi(self):
        """Uniform layers plus rays at the outline vertices (corner, leg tip, knee, neck) and denser rays around the neck."""
        c = self.core
        feat = [
            math.atan2(c.C / 2, c.A / 2),
            math.atan2(c.C / 2, c.x_tip),
            math.atan2(c.plate_knee[1], c.plate_knee[0]),
            math.atan2(c.plate_neck[1], c.plate_neck[0]),
        ]
        nk = math.degrees(feat[3])
        fine = np.radians(
            np.arange(
                max(nk - 10.0, 1.0), min(nk + 12.5, 87.5) + 1e-9, self.neck_step_deg
            )
        )
        phi = np.unique(
            np.concatenate([np.linspace(0, np.pi / 2, self.nphi + 1), feat, fine])
        )
        keep = np.r_[True, np.diff(phi) > np.radians(0.3)]
        keep[-1] = True
        phi = phi[keep]
        if phi[-2] > np.pi / 2 - 0.25 * np.pi / 2 / self.nphi:
            phi = np.delete(phi, -2)
        return phi

    def relabel(self, names, rc, zc, phi, axisym=False):
        out = names.copy()
        out[names == "post"] = "core"
        for zn in ("tz1", "tz2"):
            out[names == zn] = "air"
        x, y = rc * np.cos(phi), rc * np.sin(phi)
        for zn, ol in (("pz", self._plate), ("lz", self._leg)):
            m = names == zn
            if m.any():
                out[m] = (
                    "core" if axisym else np.where(ol.inside(x[m], y[m]), "core", "air")
                )
        return out

    # ---------- radial remap (body-fitted outline) ----------
    def _bow_crossing(self, ph):
        c = self.core
        pts = [(c.x_tip, c.C / 2), c.plate_knee, c.plate_neck]  # flush cut-out
        d = np.array([np.cos(ph), np.sin(ph)])
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            e = np.array([x2 - x1, y2 - y1])
            M = np.array([d, -e]).T
            if abs(np.linalg.det(M)) < 1e-15:
                continue
            rr, tt = np.linalg.solve(M, [x1, y1])
            if rr > 0 and -1e-9 <= tt <= 1 + 1e-9:
                return float(rr)
        return None

    def _after_write(self, mdir: Path, msh: Path, phi) -> dict:
        import meshio

        c = self.core
        m = meshio.read(msh)
        P2 = m.points[:, :2]
        np_ = len(P2)
        D, Bz, Rz, Z1, K_OUT, tol = c.D, c.B, self.rz, self.z_t1, self.k_out, 1e-9
        r2, az = P2[:, 0], np.abs(P2[:, 1])
        inr = (r2 > c.r_post - tol) & (r2 < Rz + tol)
        plate_n = (az > D - tol) & (az < Bz + tol) & inr
        leg_n = (az < D - tol) & (r2 > c.r_leg - tol) & (r2 < Rz + tol)
        t2_n = (az > Bz + tol) & (az < Bz + self.dz_t2 + tol) & inr
        up_n = plate_n | t2_n
        band_n = (az > Z1 - tol) & (az < D - tol) & inr
        low_n = leg_n & (az < Z1 - tol)
        wb = np.clip((az - Z1) / (D - Z1), 0, 1)
        wt = np.where(t2_n, (Bz + self.dz_t2 - az) / self.dz_t2, 1.0)
        ph_tip = math.atan2(c.C / 2, c.x_tip)
        ph_neck = math.atan2(c.plate_neck[1], c.plate_neck[0])
        N = np.loadtxt(mdir / "mesh.nodes")
        ids = N[:, 0].astype(int)
        X = np.zeros((ids.max() + 1, 3))
        X[ids] = N[:, 2:]
        dmax, moved, relax = 0.0, 0, np.radians(10.0)
        K0 = c.C / 2 / math.sin(ph_tip)
        for j, ph in enumerate(phi):
            if ph <= ph_tip + 1e-12:
                KL = min(
                    c.A / 2 / math.cos(ph),
                    c.C / 2 / math.sin(ph) if ph > 1e-12 else 1e9,
                )
                KP = KL
                c22 = c.r_leg
            else:
                KL = K0 + (K_OUT - K0) * min(
                    1.0, (ph - ph_tip) / relax
                )  # leg rows without leg → relax
                if ph <= ph_neck + 1e-12:
                    KP = self._bow_crossing(ph)
                else:
                    b0 = self._bow_crossing(ph_neck)
                    KP = b0 + (K_OUT - b0) * (ph - ph_neck) / (np.pi / 2 - ph_neck)
                c22 = c.r_post + (KP - c.r_post) * (c.r_leg - c.r_post) / (
                    K0 - c.r_post
                )
            Lo, Ln = [c.r_post, c.r_leg, K_OUT, Rz], [c.r_post, c.r_leg, KL, Rz]
            if self.plate_knots == "moving" and ph > ph_tip + 1e-12:
                # the tip map T (old [r_post, r_leg, K_OUT] → new [r_post, r_leg, K0]) scaled by
                # lam = (KP − r_post)/(K0 − r_post): old r_post + lam (x − r_post) → new r_post + lam (T(x) − r_post). Only the columns up to
                # o = r_post + lam (K_OUT − r_post) go into the plate sliver (compression = tip value), the rest fill the cut-out air [KP, KL].
                # Floor: ≥ 2 columns in the sliver; beyond max_compress extra compression the centroid relabel takes over (very neck end).
                lam = (KP - c.r_post) / (K0 - c.r_post)
                lam_o = min(max(lam, 2 * self.hz / (K_OUT - c.r_post)), 1.0)
                KPm = c.r_post + max(lam, lam_o / self.max_compress) * (K0 - c.r_post)
                a_o = c.r_post + lam_o * (c.r_leg - c.r_post)
                o = c.r_post + lam_o * (K_OUT - c.r_post)
                a_n = c.r_post + (a_o - c.r_post) * (KPm - c.r_post) / (
                    lam_o * (K0 - c.r_post)
                )
                Mo = [c.r_post, a_o, min(o, K_OUT - 1e-12), K_OUT, Rz]
                Mn = [c.r_post, a_n, KPm, max(KL, KPm + 1e-12), Rz]
            else:
                KP = max(
                    KP, c.r_post + (K_OUT - c.r_post) / self.max_compress
                )  # near the neck the outline is left to the centroid relabel
                c22 = max(c22, c.r_post + (c.r_leg - c.r_post) / self.max_compress)
                Mo, Mn = [c.r_post, c.r_leg, K_OUT, Rz], [c.r_post, c22, KP, Rz]
            gid0 = 1 + j * np_
            for mask, kind in ((up_n, "up"), (band_n, "band"), (low_n, "low")):
                idx = np.where(mask)[0]
                rL = np.interp(r2[idx], Lo, Ln)
                rM = np.interp(r2[idx], Mo, Mn)
                rn = (
                    r2[idx] + wt[idx] * (rM - r2[idx])
                    if kind == "up"
                    else (1 - wb[idx]) * rL + wb[idx] * rM
                    if kind == "band"
                    else rL
                )
                dd = np.abs(rn - r2[idx])
                dmax = max(dmax, float(dd.max(initial=0)))
                moved += int(np.sum(dd > 1e-12))
                X[idx + gid0, 0] = rn * np.cos(ph)
                X[idx + gid0, 1] = rn * np.sin(ph)
        np.savetxt(
            mdir / "mesh.nodes",
            np.c_[ids, -np.ones(len(ids), int), X[ids]],
            fmt="%d %d %.15g %.15g %.15g",
        )
        lines = [
            l for l in (mdir / "mesh.elements").read_text().split("\n") if l.strip()
        ]
        is_w = np.array([l.split()[2] == "706" for l in lines])
        E = np.array(
            [list(map(int, l.split())) for l, w in zip(lines, is_w) if w],
            dtype=np.int64,
        )
        C = E[:, 3:9]
        names, cur = {}, None
        for line in (mdir / "mesh.names").read_text().splitlines():
            if line.startswith("!"):
                cur = "b" if "bodies" in line else "x"
            elif line.startswith("$") and cur == "b":
                k, v = line[1:].split("=")
                names[k.strip()] = int(v)
        cen = X[C].mean(1)
        rc = np.hypot(cen[:, 0], cen[:, 1])
        zc = np.abs(cen[:, 2])
        zP = (zc > D) & (zc < Bz) & (rc > c.r_post) & (rc < Rz)
        zL = (zc < D) & (rc > c.r_leg) & (rc < Rz)
        body = E[:, 1].copy()
        body[zP] = np.where(
            self._plate.inside(cen[zP, 0], cen[zP, 1]), names["core"], names["air"]
        )
        body[zL] = np.where(
            self._leg.inside(cen[zL, 0], cen[zL, 1]), names["core"], names["air"]
        )
        changed = int(np.sum(body != E[:, 1]))
        E[:, 1] = body
        wl = iter(" ".join(map(str, r)) for r in E)
        (mdir / "mesh.elements").write_text(
            "\n".join(next(wl) if w else l for l, w in zip(lines, is_w)) + "\n"
        )
        q = [X[C[:, i]] for i in range(6)]
        tv = lambda p1, p2, p3, p4: (
            np.einsum("ij,ij->i", p2 - p1, np.cross(p3 - p1, p4 - p1)) / 6
        )
        v = (
            tv(q[0], q[1], q[2], q[3])
            + tv(q[1], q[2], q[3], q[4])
            + tv(q[2], q[3], q[4], q[5])
        )
        jac = lambda a, b, cc, h: np.einsum("ij,ij->i", b - a, np.cross(cc - a, h - a))
        J = np.stack(
            [
                jac(q[0], q[1], q[2], q[3]),
                jac(q[1], q[2], q[0], q[4]),
                jac(q[2], q[0], q[1], q[5]),
                jac(q[3], q[5], q[4], q[0]),
                jac(q[4], q[3], q[5], q[1]),
                jac(q[5], q[4], q[3], q[2]),
            ],
            axis=1,
        )
        J = J * np.sign(np.median(J[:, 0]))
        Jn = J / np.max(np.abs(J), axis=1, keepdims=True)
        bad = int(np.sum(np.min(J, axis=1) <= 0))
        if bad:
            np.save(mdir / "remap_bad.npy", cen[np.min(J, axis=1) <= 0])
            raise RuntimeError(f"PQ remap: {bad} inverted prisms (see remap_bad.npy)")
        edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
        Lmax = np.max([np.linalg.norm(q[a] - q[b], axis=1) for a, b in edges], axis=0)
        Qs = np.abs(v) / Lmax**3
        q3 = float(
            np.quantile(Qs, 1e-3)
        )  # shape quality V/L³; staircase PQ mesh ≈ 4e-3, 8e-5 stalled BiCGStabl
        if q3 < 2e-4:
            import warnings

            warnings.warn(
                f"PQ remap: poor prisms (V/L³ 0.1 % quantile {q3:.1e} < 2e-4) — expect stalling solver"
            )
        Vc = float(
            4 * np.sum(np.abs(v)[body == names["core"]])
        )  # quarter model, full height; axis cells are post (core) → add below
        return dict(
            remapped_nodes=moved,
            max_move_mm=dmax * 1e3,
            relabelled_prisms=changed,
            min_corner_jac_ratio=float(np.min(Jn)),
            quality_q1e3=q3,
            V_core_wedges=Vc,
            V_core_geo=float(c.volume_set()),
        )


def pq_model(
    core,
    conductors,
    mu_r,
    fine=3,
    nphi=30,
    hz=None,
    h_cond=None,
    h_air=8e-3,
    R_air=None,
    tol=1e-6,
    meta=None,
) -> PQRevModel:
    # tol 1e-6: BiCGStabl stagnates at ~4e-7 on the body-fitted mesh (1e-6 vs 3e-7 checked; here F-L stagnation 4e-7 after 800 It.)
    """All mesh decisions for a PQ core from the core and the conductors: hz = 1.2 mm/fine (structured zones), k_out on the grid,
    blend zone tz1 between the conductor tops and the window top (asserted), conductor size d/4/fine (BP mesh-sizing, V7)."""
    hz = hz or 1.2e-3 / fine
    shapes = [x for v in conductors.values() for x in _shapes(v)]
    ztop = max(
        (abs(x.z) + x.radius) if isinstance(x, Disk) else max(abs(x.z0), abs(x.z1))
        for x in shapes
    )
    rmax = max((x.r + x.radius) if isinstance(x, Disk) else x.r1 for x in shapes)
    assert rmax < core.r_leg - 1e-5, (
        f"conductors reach r = {rmax * 1e3:.2f} mm ≥ outer leg {core.r_leg * 1e3:.2f} mm"
    )
    k = min(4, int((core.D - ztop - 0.15e-3) // hz))
    assert k >= 1, (
        f"no room for the blend zone above the conductors (top {ztop * 1e3:.2f} mm, window {core.D * 1e3:.2f} mm, hz {hz * 1e3:.2f} mm)"
    )
    rz = core.r_leg + math.ceil((core.r_corner + 1.5e-3 - core.r_leg) / hz) * hz
    k_out = core.r_leg + round(4.8e-3 / hz) * hz
    d = min(
        (2 * x.radius) if isinstance(x, Disk) else min(x.r1 - x.r0, x.z1 - x.z0)
        for x in shapes
    )
    m = PQRevModel(
        post=Rect(0, core.r_post, -core.B, core.B),
        plate_zones=[],
        leg_zone=Rect(core.r_leg, rz, -core.D, core.D),
        conductors=conductors,
        mu_r=mu_r,
        plate_inside=None,
        leg_inside=None,
        nphi=nphi,
        R_air=R_air,
        h_core=hz,
        h_cond=h_cond or d / 4 / fine,
        h_air=h_air / fine,
        tol=tol,
        meta=dict(meta or {}, builder="pq_rev3d"),
        core=core,
        hz=hz,
        z_t1=core.D - k * hz,
        k_out=k_out,
        rz=rz,
    )
    m._plate, m._leg = core.plate(), core.leg()
    return m


def viewer_geom(
    core, conductors, region_of: dict, air: int, core_region: int = 0
) -> dict:
    """Exact material description for the viewer's section planes (FORMAT.md 'geom', mm, Q1 + |z| symmetry of the core):
    conductors as revolved disks/rects (r, z), core = post ∪ plate outline (D ≤ |z| ≤ B) ∪ leg outline (|z| < D)."""
    disks, rects = [], []
    for name, v in conductors.items():
        for x in _shapes(v):
            if isinstance(x, Disk):
                disks.append([x.r * 1e3, x.z * 1e3, x.radius * 1e3, region_of[name]])
            else:
                rects.append(
                    [x.r0 * 1e3, x.r1 * 1e3, x.z0 * 1e3, x.z1 * 1e3, region_of[name]]
                )
    pts = lambda ol: [round(float(v) * 1e3, 5) for p in ol.pts for v in p]
    mm = 1e3
    return dict(
        disks=disks,
        rects=rects,
        air=air,
        outlines=dict(plate=pts(core.plate()), leg=pts(core.leg())),
        zones=[
            dict(
                r0=0,
                r1=core.r_post * mm,
                az0=0,
                az1=core.B * mm,
                outline=None,
                region=core_region,
            ),
            dict(
                r0=0,
                r1=1e9,
                az0=core.D * mm,
                az1=core.B * mm,
                outline="plate",
                region=core_region,
            ),
            dict(
                r0=0, r1=1e9, az0=0, az1=core.D * mm, outline="leg", region=core_region
            ),
        ],
    )
