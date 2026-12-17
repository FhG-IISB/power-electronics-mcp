"""2.5D finite-volume thermal network on a structured grid — rasterised from the SAME power_electronics_mcp.modules.layout.stackmesh Box list as the Elmer model.
One node per (x cell, y cell, z layer); grid lines at every box edge (snapped), x/y refined to ≤ h_max, z only at box
levels (thick layers split to ≤ dz_max). Conductances: harmonic series of half cells (orthotropic k per body); Robin faces include the half
cell; heat input as uniform flux on faces; h may be a number or a table [(T °C, h)] (Picard iteration on the face cell temperature).
No fitted parameters — a coarse FV model, typically 1e4–1e5 nodes, 0.1–2 s per solve.

    g = Grid(boxes, domain, k={"fr4": (0.8, 0.8, 0.3), "cu": 385, ...}, holes=("air",), h_max=1.0)
    g.flux(body="tab_hs", side="zmax", P=15.0)                       # W spread over the exposed +z faces of that body
    g.robin(bodies=["al"], sides=["zmin"], h=table, T_ext=40.0, name="base")
    g.robin(bodies="*", sides=["hole"], h=htop, T_ext=40.0, name="top")   # all faces towards removed cells
    r = g.solve()             # r.T (°C per node), r.face_mean("flux:tab_hs"), r.probe((x, y, z)), r.Q["base"] (W out)
Units: coordinates mm (as stackmesh), k W/(m K), h W/(m² K), °C, W.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SIDES = {
    "xmin": (0, -1),
    "xmax": (0, 1),
    "ymin": (1, -1),
    "ymax": (1, 1),
    "zmin": (2, -1),
    "zmax": (2, 1),
}


def _lines(vals, lo, hi, hmax, tol=1e-6):
    v = np.unique(np.clip(np.r_[lo, hi, vals], lo, hi))
    v = v[np.r_[True, np.diff(v) > tol]]
    out = [v[0]]
    for a, b in zip(v[:-1], v[1:]):
        n = max(1, int(np.ceil((b - a) / hmax - 1e-9)))
        out += list(np.linspace(a, b, n + 1)[1:])
    return np.array(out)


@dataclass
class _Face:
    name: str
    cells: np.ndarray  # node index
    area: np.ndarray  # m²
    g_half: (
        np.ndarray
    )  # half-cell conductance cell centre → face, W/K per face (k·A/(d/2))
    kind: str  # "flux" | "robin"
    value: object  # flux W/m² | h (number or table)
    T_ext: float = 0.0


class Grid:
    def __init__(
        self,
        boxes,
        domain,
        k: dict,
        holes=("air",),
        background="air",
        h_max=1.0,
        dz_max=1.0,
    ):
        X0, X1, Y0, Y1, Z0, Z1 = domain
        self.x = _lines([v for b in boxes for v in (b.x0, b.x1)], X0, X1, h_max)
        self.y = _lines([v for b in boxes for v in (b.y0, b.y1)], Y0, Y1, h_max)
        zv = [v for b in boxes for v in (b.z0, b.z1)]
        zv += [
            v
            for b in boxes
            if getattr(b, "nz", None)
            for v in np.linspace(b.z0, b.z1, b.nz + 1)
        ]  # honour Box.nz (stackmesh)
        self.z = _lines(zv, Z0, Z1, dz_max)
        nx, ny, nz = len(self.x) - 1, len(self.y) - 1, len(self.z) - 1
        names = [background] + sorted({b.name for b in boxes} - {background})
        self.names = names
        body = np.zeros((nx, ny, nz), dtype=np.int32)
        xc, yc, zc = (
            (self.x[1:] + self.x[:-1]) / 2,
            (self.y[1:] + self.y[:-1]) / 2,
            (self.z[1:] + self.z[:-1]) / 2,
        )
        for b in boxes:  # priority = list order (last wins), as stackmesh
            ix = np.nonzero((xc > b.x0) & (xc < b.x1))[0]
            iy = np.nonzero((yc > b.y0) & (yc < b.y1))[0]
            iz = np.nonzero((zc > b.z0) & (zc < b.z1))[0]
            if len(ix) and len(iy) and len(iz):
                body[ix[0] : ix[-1] + 1, iy[0] : iy[-1] + 1, iz[0] : iz[-1] + 1] = (
                    names.index(b.name)
                )
        self.body = body
        hole_ids = [names.index(h) for h in holes if h in names]
        active = ~np.isin(body, hole_ids)
        self.idx = -np.ones(body.shape, dtype=np.int64)
        self.idx[active] = np.arange(active.sum())
        self.n = int(active.sum())
        K = np.zeros((len(names), 3))
        for i, nm in enumerate(names):
            if i in hole_ids:
                continue
            if nm not in k:
                raise ValueError(f"no conductivity for body '{nm}'")
            kk = k[nm]
            K[i] = (kk, kk, kk) if np.isscalar(kk) else kk
        self.k = K[body]  # (nx, ny, nz, 3)
        self.d = [
            np.diff(self.x) * 1e-3,
            np.diff(self.y) * 1e-3,
            np.diff(self.z) * 1e-3,
        ]
        self.faces: list[_Face] = []
        self._build_internal()

    # ---- geometry helpers
    def _dims(self, ax):
        d = self.d
        A = [
            d[1][None, :, None] * d[2][None, None, :],
            d[0][:, None, None] * d[2][None, None, :],
            d[0][:, None, None] * d[1][None, :, None],
        ][ax]
        L = [d[0][:, None, None], d[1][None, :, None], d[2][None, None, :]][ax]
        return np.broadcast_to(A, self.body.shape), np.broadcast_to(L, self.body.shape)

    def _build_internal(self):
        rows, cols, vals = [], [], []
        for ax in range(3):
            A, L = self._dims(ax)
            g_half = self.k[..., ax] * A / (L / 2)
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1)
            sl1[ax] = slice(1, None)
            i0, i1 = self.idx[tuple(sl0)], self.idx[tuple(sl1)]
            g0, g1 = g_half[tuple(sl0)], g_half[tuple(sl1)]
            m = (i0 >= 0) & (i1 >= 0)
            G = 1.0 / (1.0 / g0[m] + 1.0 / g1[m])
            rows += [i0[m], i1[m]]
            cols += [i1[m], i0[m]]
            vals += [-G, -G]
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        Aoff = sp.coo_matrix((v, (r, c)), shape=(self.n, self.n)).tocsr()
        self.A0 = Aoff - sp.diags(np.asarray(Aoff.sum(axis=1)).ravel())

    def _faces(self, bodies, sides):
        """Exposed faces of cells of `bodies` ('*' = all) on `sides` (xmin…zmax = towards the domain boundary or a hole in that
        direction; 'hole' = towards removed cells in any direction, not domain boundary)."""
        sel = (
            np.ones(self.body.shape, bool)
            if bodies == "*"
            else np.isin(self.body, [self.names.index(b) for b in bodies])
        )
        sel &= self.idx >= 0
        cells, areas, gh = [], [], []
        todo = []
        for s in sides:
            if s == "hole":
                todo += [(ax, dr, True) for ax in range(3) for dr in (-1, 1)]
            else:
                ax, dr = SIDES[s]
                todo.append((ax, dr, False))
        for ax, dr, hole_only in todo:
            A, L = self._dims(ax)
            nb = np.full(self.body.shape, -2, dtype=np.int64)  # −2 = domain boundary
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if dr > 0:
                src[ax] = slice(1, None)
                dst[ax] = slice(0, -1)
            else:
                src[ax] = slice(0, -1)
                dst[ax] = slice(1, None)
            nb[tuple(dst)] = self.idx[tuple(src)]
            exposed = (nb == -1) if hole_only else (nb < 0)
            m = sel & exposed
            cells.append(self.idx[m])
            areas.append(A[m])
            gh.append(self.k[..., ax][m] * A[m] / (L[m] / 2))
        return np.concatenate(cells), np.concatenate(areas), np.concatenate(gh)

    def flux(self, body, side, P, name=None):
        c, a, g = self._faces([body], [side])
        if len(c) == 0:
            raise ValueError(f"no exposed {side} faces of {body}")
        self.faces.append(_Face(name or f"flux:{body}", c, a, g, "flux", P / a.sum()))

    def source(self, body, P):
        """Volumetric heat P (W) spread uniformly over all active cells of `body` (by volume)."""
        m = (self.body == self.names.index(body)) & (self.idx >= 0)
        if not m.any():
            raise ValueError(f"no cells of body {body}")
        V = (
            self.d[0][:, None, None]
            * self.d[1][None, :, None]
            * self.d[2][None, None, :]
        )
        V = np.broadcast_to(V, self.body.shape)[m]
        self.faces.append(
            _Face(f"src:{body}", self.idx[m], V, np.ones_like(V), "volume", P / V.sum())
        )
        return float(V.sum())

    def robin(self, bodies, sides, h, T_ext, name):
        c, a, g = self._faces(bodies, sides)
        if len(c) == 0:
            raise ValueError(f"no faces for robin '{name}'")
        self.faces.append(_Face(name, c, a, g, "robin", h, T_ext))

    def solve(self, tol=1e-4, maxit=60, T0=None, refactor_every=6):
        """Picard on h(T) with ONE sparse LU (symmetric MMD ordering) reused: Robin conductances g(T) are split into a frozen g0 on the
        matrix diagonal and a deferred correction (g0 − g(T_n))(T_n − T_ext) on the right-hand side; refactor every `refactor_every`
        iterations with the current g (keeps the contraction strong when h changes a lot)."""
        n = self.n
        T = np.full(n, (T0 if T0 is not None else 50.0))
        b0 = np.zeros(n)
        for f in self.faces:
            if f.kind in ("flux", "volume"):
                np.add.at(
                    b0, f.cells, f.value * f.area
                )  # volume: f.area holds the cell volume, value W/m³
        rob = [f for f in self.faces if f.kind == "robin"]

        def g_of(f, TT):
            h = _h_of(f.value, TT[f.cells])
            return 1.0 / (1.0 / f.g_half + 1.0 / np.maximum(h * f.area, 1e-30))

        lu, g0 = None, None
        for it in range(maxit):
            g = [g_of(f, T) for f in rob]
            if lu is None or (it % refactor_every == 0 and it > 0):
                g0 = g
                diag = np.zeros(n)
                for f, gg in zip(rob, g0):
                    np.add.at(diag, f.cells, gg)
                lu = spla.splu(
                    (self.A0 + sp.diags(diag)).tocsc(), permc_spec="MMD_AT_PLUS_A"
                )
            b = b0.copy()
            for f, gg, gz in zip(rob, g, g0):
                np.add.at(b, f.cells, gz * f.T_ext + (gz - gg) * (T[f.cells] - f.T_ext))
            Tn = lu.solve(b)
            dT = np.max(np.abs(Tn - T))
            T = Tn
            if dT < tol:
                break
        self.factor_count = it // refactor_every + 1
        return _Result(self, T, it + 1)

    def step_response(
        self,
        rho_c: dict,
        t_end=1e4,
        t_first=1e-5,
        per_decade=24,
        T_init=None,
        probes=(),
        face_means=(),
        snapshots=(),
    ):
        """Transient response to the flux/volume sources switched on at t = 0 (implicit Euler, log-spaced steps).
        Implicit Euler is first order: ≥ 24 steps/decade (6/decade gave −11 % on a rising coupling term).
        Validity: t ≫ ρc·dz²/k of the heated layer (one-node-per-layer lumping; split thin source layers with Box.nz).
        Robin faces must have SCALAR h (linear Z_th; freeze h(T) at the operating point beforehand). rho_c: body → J/(m³ K).
        Returns dict t (s), and per requested face mean / probe the temperature rise above T_init (default T_ext of the first Robin);
        snapshots = times (s) → out["snap_t"], out["snap_T"] (full node temperature vectors at the first step ≥ each time; for animations)."""
        n = self.n
        rob = [f for f in self.faces if f.kind == "robin"]
        if any(not np.isscalar(f.value) for f in rob):
            raise ValueError(
                "step_response needs scalar h on all Robin faces (linearise first)"
            )
        Vc = np.broadcast_to(
            self.d[0][:, None, None]
            * self.d[1][None, :, None]
            * self.d[2][None, None, :],
            self.body.shape,
        )
        rc = np.zeros(len(self.names))
        for i, nm in enumerate(self.names):
            rc[i] = rho_c.get(nm, 0.0)
        Cvec = (rc[self.body] * Vc)[
            self.idx >= 0
        ]  # node numbers were assigned in C order over active cells
        if np.any(Cvec <= 0):
            raise ValueError("rho_c missing for some active bodies")
        diag = np.zeros(n)
        bR = np.zeros(n)
        b0 = np.zeros(n)
        for f in self.faces:
            if f.kind == "robin":
                gg = 1.0 / (1.0 / f.g_half + 1.0 / np.maximum(f.value * f.area, 1e-30))
                np.add.at(diag, f.cells, gg)
                np.add.at(bR, f.cells, gg * f.T_ext)
            elif f.kind in ("flux", "volume"):
                np.add.at(b0, f.cells, f.value * f.area)
        T0 = rob[0].T_ext if T_init is None else T_init
        G = (self.A0 + sp.diags(diag)).tocsc()
        tgrid = np.r_[
            0.0,
            np.logspace(
                np.log10(t_first),
                np.log10(t_end),
                int(per_decade * np.log10(t_end / t_first)) + 1,
            ),
        ]
        T = np.full(n, T0)
        out = {"t": [0.0]} | {
            k: [0.0] for k in (*face_means, *(f"p{i}" for i in range(len(probes))))
        }
        snaps = sorted(snapshots)
        st, sT = [], []
        lu, dt_last = None, None
        for k in range(1, len(tgrid)):
            dt = tgrid[k] - tgrid[k - 1]
            if lu is None or abs(dt / dt_last - 1) > 1e-9:
                lu = spla.splu(
                    (G + sp.diags(Cvec / dt)).tocsc(), permc_spec="MMD_AT_PLUS_A"
                )
                dt_last = dt
            T = lu.solve(Cvec / dt * T + bR + b0)
            r = _Result.__new__(_Result)
            r.g, r.T = self, T
            out["t"].append(tgrid[k])
            while snaps and tgrid[k] >= snaps[0] * (1 - 1e-9):
                snaps.pop(0)
                st.append(tgrid[k])
                sT.append(T.copy())
            for fm in face_means:
                out[fm].append(r.face_mean(fm) - T0)
            for i, pp in enumerate(probes):
                out[f"p{i}"].append(r.probe(pp) - T0)
        res = {k: np.asarray(v) for k, v in out.items()}
        if snapshots:
            res["snap_t"], res["snap_T"] = np.asarray(st), sT
        return res


def _h_of(h, T):
    if np.isscalar(h):
        return np.full_like(T, float(h))
    tab = np.asarray(h, float)
    return np.interp(T, tab[:, 0], tab[:, 1])


class _Result:
    def __init__(self, g: Grid, T, iters):
        self.g, self.T, self.iters = g, T, iters
        self.Q = {}
        for f in g.faces:
            if f.kind == "robin":
                h = _h_of(f.value, T[f.cells])
                gg = 1.0 / (1.0 / f.g_half + 1.0 / np.maximum(h * f.area, 1e-30))
                self.Q[f.name] = float(np.sum(gg * (T[f.cells] - f.T_ext)))

    def face_mean(self, name):
        """Area-weighted mean SURFACE temperature of a face set (cell centre + half-cell drop for flux faces)."""
        f = [f for f in self.g.faces if f.name == name][0]
        Ts = self.T[f.cells] + (
            f.value * f.area / f.g_half if f.kind == "flux" else 0.0
        )
        return float(np.sum(Ts * f.area) / f.area.sum())

    def probe(self, p, below=True):
        g = self.g
        e = -1e-9 if below else 1e-9
        i = np.clip(np.searchsorted(g.x, p[0]) - 1, 0, len(g.x) - 2)
        j = np.clip(np.searchsorted(g.y, p[1]) - 1, 0, len(g.y) - 2)
        kz = np.clip(np.searchsorted(g.z, p[2] + e) - 1, 0, len(g.z) - 2)
        n = g.idx[i, j, kz]
        if n < 0:
            raise ValueError(f"probe {p} in a removed cell")
        return float(self.T[n])
