"""FFT-accelerated voxel PEEC solver — port impedance Z(f), element currents, from a Voxels model (spec §3).
Purpose: L(f), R(f) and current distribution of PCB/package conductors (magnetoquasistatic, no capacitance, no magnetic materials)
Tools: numpy, scipy (fft, sparse LU, GMRES), mpmath via power_electronics_mcp.modules.layout.partial, power_electronics_mcp.modules.common.sysguard (CPU/RAM ≤ 90 %)
Limits: one element per voxel level in z (no skin across a layer); staircase ≤ h/2; one port; uniform current per element

Discretisation: nodes = conductor voxels (port electrodes merged to supernodes a, b). Elements between centres of face-adjacent
conductor voxels: x/y (length h, cross section h × t_k, at level k), z (length zc_k+1 − zc_k, cross section h², between k and k+1).
R = two half voxels in series. L: partial inductances of the element bars (uniform current), exact Hoer–Love in the near zone,
filament formula + Gauss–Legendre over the cross sections beyond (kernels.py).
MNA:  [R + jωL  −Aᵀ] [I] = [0]    A: node × element incidence (+1 start node, −1 end node); s = +1 A into node a; node b grounded,
      [A        0  ] [φ]   [s]    one grounded node per floating conductor.  Z = φ_a − φ_b.
L·I: per orientation and level pair (k, k') the mutual inductance depends only on the xy index offset and is EVEN in (di, dj)
→ real kernel spectra on a (Px × Py) zero-padded grid (Px ≥ 2nx − 1), K(k', k) = K(k, k').
Solve: GMRES (restarted) with block preconditioner P = [R + jωL_self, −Aᵀ; A, 0] → Schur complement A·diag(Zd)⁻¹·Aᵀ (sparse LU)."""

from __future__ import annotations

import time

import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp
import scipy.sparse.linalg as spl

try:
    from .kernels import bar_exact, bar_far
except ImportError:
    from kernels import bar_exact, bar_far

ORI = ("x", "y", "z")


def _say(verbose, msg):
    if verbose:
        print(f"[peec {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class PEEC:
    def __init__(
        self, vox, near_fac=2.0, guard=None, verbose=True, spec_dtype=np.float64
    ):
        t0 = time.time()
        self.v = vox
        self.verbose = verbose
        self.guard = guard
        self.near_fac = near_fac
        nk, nx, ny = vox.shape
        self.nk, self.nx, self.ny = nk, nx, ny
        cond = vox.sigma > 0
        self.cond = cond
        self.tk = np.diff(vox.zl)
        self.zc = (vox.zl[:-1] + vox.zl[1:]) / 2
        # ---- nodes, port supernodes merged
        pa, pb = vox.port_a & cond, vox.port_b & cond
        if not pa.any() or not pb.any():
            raise ValueError("port electrodes empty")
        nid = -np.ones(vox.shape, np.int64)
        sh = [m & cond for m in vox.shorts]
        special = pa | pb
        for m in sh:
            if (m & special).any():
                raise ValueError(
                    "short masks must not overlap port electrodes or each other"
                )
            special = special | m
        idx = np.flatnonzero(cond & ~special)
        nid.flat[idx] = np.arange(len(idx))
        na = len(idx)
        nid[pa] = na
        nid[pb] = na + 1
        for q, m in enumerate(sh):
            nid[m] = na + 2 + q
        self.nid, self.n_nodes, self.node_a, self.node_b = (
            nid,
            na + 2 + len(sh),
            na,
            na + 1,
        )
        # ---- elements per orientation
        h, s = vox.h, vox.sigma
        tk = self.tk
        rs = np.where(cond, 1.0 / np.where(cond, s, 1.0), 0.0)
        masks = {
            "x": cond[:, :-1, :] & cond[:, 1:, :],
            "y": cond[:, :, :-1] & cond[:, :, 1:],
            "z": cond[:-1] & cond[1:],
        }
        Rg = {
            "x": (h / 2) * (rs[:, :-1, :] + rs[:, 1:, :]) / (h * tk[:, None, None]),
            "y": (h / 2) * (rs[:, :, :-1] + rs[:, :, 1:]) / (h * tk[:, None, None]),
            "z": (
                (tk[:-1, None, None] / 2) * rs[:-1] + (tk[1:, None, None] / 2) * rs[1:]
            )
            / (h * h),
        }
        self.el = {}
        off = 0
        rows, cols, vals = [], [], []
        for o in ORI:
            m = masks[o]
            pos = np.argwhere(m)  # sorted by (k, i, j)
            k, i, j = pos.T if len(pos) else (np.zeros(0, int),) * 3
            k2, i2, j2 = k + (o == "z"), i + (o == "x"), j + (o == "y")
            a, b = nid[k, i, j], nid[k2, i2, j2]
            n = len(k)
            e = dict(pos=pos, k=k, i=i, j=j, R=Rg[o][m], off=off, n=n)
            keep = a != b  # both ends in one supernode → shorted, no KCL entry
            rows += [a[keep], b[keep]]
            cols += [off + np.flatnonzero(keep)] * 2
            vals += [np.ones(keep.sum()), -np.ones(keep.sum())]
            e["levels"] = np.unique(k)
            e["sel"] = {int(kk): np.flatnonzero(k == kk) for kk in e["levels"]}
            self.el[o] = e
            off += n
        self.n_el = off
        A = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n_nodes, self.n_el),
        )
        # ---- grounding: node b + one node per floating component
        from scipy.sparse.csgraph import connected_components

        adj = (abs(A) @ abs(A).T).tocsr()
        ncomp, lab = connected_components(adj, directed=False)
        if lab[self.node_a] != lab[self.node_b]:
            raise ValueError(
                "port electrodes a and b are not connected through the conductor"
            )
        ground = {self.node_b}
        for c in range(ncomp):
            if c != lab[self.node_b]:
                ground.add(int(np.flatnonzero(lab == c)[0]))
        self.ground = sorted(ground)
        self.ncomp = ncomp
        self.keep_nodes = np.setdiff1d(np.arange(self.n_nodes), self.ground)
        self.A_full = A
        self.A = A[self.keep_nodes].tocsr()
        self.R = np.concatenate([self.el[o]["R"] for o in ORI])
        self.Px, self.Py = (
            sfft.next_fast_len(2 * nx - 1),
            sfft.next_fast_len(2 * ny - 1),
        )
        _say(
            verbose,
            f"grid {nx}×{ny}×{nk} (h {h * 1e3:.3g} mm), nodes {self.n_nodes}, elements x/y/z "
            f"{[self.el[o]['n'] for o in ORI]}, components {ncomp}, FFT {self.Px}×{self.Py}, setup {time.time() - t0:.1f} s",
        )
        self.spec_dtype = spec_dtype
        self._build_kernels()

    # ------------------------------------------------------------------ geometry of element bars
    def bar(self, o, k):
        """(size (lu, la, lb), min corner along the current u, along b) of an element at level k (z: between k and k+1)."""
        h, zl, zc = self.v.h, self.v.zl, self.zc
        if o == "z":
            return (zc[k + 1] - zc[k], h, h), zc[k]
        return (h, h, self.tk[k]), zl[k]

    def _offsets(self, o, k1, k2, DI, DJ):
        """Offset of bar 2 (level k2, index offset DI, DJ) relative to bar 1 (level k1), in the bar frame (du, da, db)."""
        h = self.v.h
        s1, z1 = self.bar(o, k1)
        s2, z2 = self.bar(o, k2)
        if o == "x":
            return s1, s2, (DI * h, DJ * h, np.full(DI.shape, z2 - z1))
        if o == "y":
            return s1, s2, (DJ * h, DI * h, np.full(DI.shape, z2 - z1))
        return s1, s2, (np.full(DI.shape, z2 - z1), DI * h, DJ * h)

    def kernel_quadrant(self, o, k1, k2, nqx, nqy):
        """M(di, dj) for di in [0, nqx), dj in [0, nqy) between level-k1 and level-k2 elements of orientation o."""
        DI, DJ = np.meshgrid(np.arange(nqx), np.arange(nqy), indexing="ij")
        s1, s2, off = self._offsets(o, k1, k2, DI, DJ)
        dim = max(max(s1), max(s2))
        cu = off[0] + (s2[0] - s1[0]) / 2
        ca = off[1] + (s2[1] - s1[1]) / 2
        cb = off[2] + (s2[2] - s1[2]) / 2
        r = np.sqrt(cu**2 + ca**2 + cb**2)
        q = dim / np.maximum(r, 1e-30)
        K = np.zeros(DI.shape)
        exact = r < self.near_fac * dim
        for m, n in (
            (~exact & (q < 0.02), 1),
            (~exact & (q >= 0.02) & (q < 0.1), 2),
            (~exact & (q >= 0.1), 4),
        ):
            if m.any():
                K[m] = bar_far(s1, s2, tuple(a[m] for a in off), n)
        for a, b in zip(*np.nonzero(exact)):
            key = (
                tuple(np.round(s1, 13)),
                tuple(np.round(s2, 13)),
                tuple(np.round([off[0][a, b], off[1][a, b], off[2][a, b]], 13)),
            )
            v = self._exact_cache.get(key)
            if v is None:
                v = bar_exact(s1, s2, (off[0][a, b], off[1][a, b], off[2][a, b]))
                self._exact_cache[key] = v
            K[a, b] = v
        self._n_exact += int(exact.sum())
        return K

    def _full_grid(self, Kq):
        """Even extension of a quadrant onto the Px × Py circular grid."""
        nqx, nqy = Kq.shape
        Px, Py = self.Px, self.Py
        G = np.zeros((Px, Py))
        G[:nqx, :nqy] = Kq
        G[Px - nqx + 1 :, :nqy] = Kq[1:][::-1]
        G[:nqx, Py - nqy + 1 :] = Kq[:, 1:][:, ::-1]
        G[Px - nqx + 1 :, Py - nqy + 1 :] = Kq[1:, 1:][::-1, ::-1]
        return G

    def _build_kernels(self):
        t0 = time.time()
        self.kh = {}
        self.kq = {}
        self._exact_cache = {}
        self._n_exact = 0
        nx, ny = self.nx, self.ny
        for o in ORI:
            ks = [int(k) for k in self.el[o]["levels"]]
            self.kh[o] = {}
            for a_, k1 in enumerate(ks):
                for k2 in ks[a_:]:
                    if self.guard:
                        self.guard.check(
                            need_bytes=self.Px * self.Py * 16,
                            label=f"kernel {o}{k1},{k2}",
                        )
                    Kq = self.kernel_quadrant(o, k1, k2, nx, ny)
                    self.kq[(o, k1, k2)] = Kq
                    S = sfft.fft2(self._full_grid(Kq), workers=self._w())
                    self.kh[o][(k1, k2)] = S.real.astype(self.spec_dtype)
        # self inductance per element (diagonal) = kernel at offset 0 of its own level pair
        self.lself = np.concatenate(
            [
                np.array([self.kq[(o, int(k), int(k))][0, 0] for k in self.el[o]["k"]])
                if self.el[o]["n"]
                else np.zeros(0)
                for o in ORI
            ]
        )
        npair = sum(len(v) for v in self.kh.values())
        _say(
            self.verbose,
            f"kernels: {npair} level pairs, {self._n_exact} exact offsets ({len(self._exact_cache)} distinct), "
            f"spectra {npair * self.Px * self.Py * np.dtype(self.spec_dtype).itemsize / 2**20:.0f} MB, {time.time() - t0:.1f} s",
        )

    def _w(self):
        return self.guard.threads if self.guard else 1

    def _K(self, o, k1, k2):
        return self.kh[o][(k1, k2)] if k1 <= k2 else self.kh[o][(k2, k1)]

    # ------------------------------------------------------------------ operators
    def Lmul(self, I):
        out = np.zeros(self.n_el, complex)
        Px, Py = self.Px, self.Py
        w = self._w()
        for o in ORI:
            e = self.el[o]
            if not e["n"]:
                continue
            seg = I[e["off"] : e["off"] + e["n"]]
            F = {}
            for k, sel in e["sel"].items():
                g = np.zeros((Px, Py), complex)
                g[e["i"][sel], e["j"][sel]] = seg[sel]
                F[k] = sfft.fft2(g, workers=w)
            for k, sel in e["sel"].items():
                acc = np.zeros((Px, Py), complex)
                for kp in e["sel"]:
                    acc += self._K(o, k, kp) * F[kp]
                g = sfft.ifft2(acc, workers=w)
                out[e["off"] + sel] = g[e["i"][sel], e["j"][sel]]
        return out

    def prepare_batched(self):
        """Batched matvec: per orientation the full symmetric level-pair matrix of spectra Kt (X, nl, nl) float32
        (memory 4·X·Σ nl² B, ≈ 2× the spectra) → one stacked matmul over all X = Px·Py frequency points instead of nl² elementwise
        numpy products (those run on one thread). Call once after construction; Lmul then dispatches to Lmul_batched."""
        X = self.Px * self.Py
        self.kb = {}
        for o in ORI:
            e = self.el[o]
            if not e["n"]:
                continue
            ks = [int(k) for k in e["levels"]]
            nl = len(ks)
            li = {k: n for n, k in enumerate(ks)}
            if self.guard:
                self.guard.check(
                    need_bytes=4 * X * nl * nl, label=f"batched spectra {o}"
                )
            Kt = np.empty((X, nl, nl), np.float32)
            for a, k1 in enumerate(ks):
                for b in range(a, nl):
                    s = np.asarray(self._K(o, k1, ks[b]), np.float32).ravel()
                    Kt[:, a, b] = s
                    Kt[:, b, a] = s
            lev = np.array([li[int(k)] for k in e["k"]])
            flat = e["i"] * self.Py + e["j"]
            self.kb[o] = dict(Kt=Kt, nl=nl, idx=lev * X + flat)
        self.Lmul = self.Lmul_batched

    def Lmul_batched(self, I):
        out = np.zeros(self.n_el, complex)
        Px, Py = self.Px, self.Py
        X = Px * Py
        w = self._w()
        for o, q in self.kb.items():
            e = self.el[o]
            nl = q["nl"]
            G = np.zeros(nl * X, np.complex64)
            G[q["idx"]] = I[e["off"] : e["off"] + e["n"]]
            F = sfft.fft2(G.reshape(nl, Px, Py), workers=w).reshape(nl, X)
            Fr = np.empty((X, nl, 2), np.float32)
            Fr[..., 0] = F.real.T
            Fr[..., 1] = F.imag.T
            A = np.matmul(q["Kt"], Fr)  # (X, nl, 2)
            g = sfft.ifft2(
                (A[..., 0] + 1j * A[..., 1]).T.reshape(nl, Px, Py), workers=w
            ).reshape(-1)
            out[e["off"] : e["off"] + e["n"]] = g[q["idx"]]
        return out

    def L_dense(self):
        """Dense partial-inductance matrix from the same kernels (small models only; check of the FFT path)."""
        L = np.zeros((self.n_el, self.n_el))
        for o in ORI:
            e = self.el[o]
            o0 = e["off"]
            for p in range(e["n"]):
                k1, i1, j1 = e["k"][p], e["i"][p], e["j"][p]
                for q in range(e["n"]):
                    k2, i2, j2 = e["k"][q], e["i"][q], e["j"][q]
                    kk = (int(min(k1, k2)), int(max(k1, k2)))
                    L[o0 + p, o0 + q] = self.kq[(o, *kk)][abs(i2 - i1), abs(j2 - j1)]
        return L

    # ------------------------------------------------------------------ solve
    def rhs(self):
        s = np.zeros(self.n_nodes, complex)
        s[self.node_a] = 1.0
        return np.concatenate([np.zeros(self.n_el, complex), s[self.keep_nodes]])

    def _result(self, f, x, extra):
        w = 2 * np.pi * f
        I = x[: self.n_el]
        ph = np.zeros(self.n_nodes, complex)
        ph[self.keep_nodes] = x[self.n_el :]
        Z = ph[self.node_a] - ph[self.node_b]
        kcl = self.A_full @ I
        kcl[self.node_a] -= 1.0
        kcl[self.node_b] += 1.0
        # floating ground nodes carry no external current either: KCL residual over all nodes must vanish
        return dict(
            f=f,
            Z=Z,
            R=Z.real,
            L=Z.imag / w,
            I=I,
            phi=ph,
            kcl_max=float(np.abs(kcl).max()),
            **extra,
        )

    def solve_dense(self, f):
        """Direct dense solve (small models): reference for the iterative path."""
        w = 2 * np.pi * f
        A = self.A.toarray()
        ne = self.n_el
        Zm = np.diag(self.R) + 1j * w * self.L_dense()
        M = np.block([[Zm, -A.T], [A, np.zeros((A.shape[0], A.shape[0]))]])
        x = np.linalg.solve(M, self.rhs())
        return self._result(f, x, dict(method="dense"))

    def mem_estimate(self, restart):
        n = self.n_el + len(self.keep_nodes)
        return int(restart * n * 16 * 1.1 + 8 * n * 16)

    def peak_estimate(self, restart=60, batched=False):
        """Planning value for the peak RSS of a run (bytes): 2 × (spectra + GMRES memory) (+ 2 × spectra for batched Kt) — measured
        values: dz 0.25 2.5 GB, dz 0.1 7.8 GB, z_split 8.7 GB, h 0.05 11–13 GB (the plain spectra + mem_estimate were ×2 too low)."""
        spec = (
            sum(a.nbytes for o in self.kh for a in self.kh[o].values())
            if getattr(self, "kh", None)
            else 0
        )
        return int(
            2 * (spec + self.mem_estimate(restart)) + (2 * spec if batched else 0)
        )

    def solve(self, f, tol=1e-8, restart=100, maxiter=3000, x0=None):
        """Iterative solve (GMRES + Schur-complement preconditioner). tol: relative preconditioned residual."""
        w = 2 * np.pi * f
        ne = self.n_el
        nn = len(self.keep_nodes)
        A = self.A
        if self.guard:
            self.guard.check(
                need_bytes=self.mem_estimate(restart), label=f"solve f={f:g}"
            )
        Rf = self.R + (
            self.zextra(f) if getattr(self, "zextra", None) is not None else 0
        )  # surface-impedance correction
        Zd = Rf + 1j * w * self.lself
        t0 = time.time()
        S = (A @ sp.diags(1 / Zd) @ A.T).tocsc()
        lu = spl.splu(S)
        t_lu = time.time() - t0

        def mv(x):
            I, ph = x[:ne], x[ne:]
            return np.concatenate([Rf * I + 1j * w * self.Lmul(I) - A.T @ ph, A @ I])

        def pre(y):
            r1, r2 = y[:ne], y[ne:]
            ph = lu.solve(r2 - A @ (r1 / Zd))
            return np.concatenate([(r1 + A.T @ ph) / Zd, ph])

        N = ne + nn
        Op = spl.LinearOperator((N, N), mv, dtype=complex)
        M = spl.LinearOperator((N, N), pre, dtype=complex)
        b = self.rhs()
        it = [0]

        def cb(r):
            it[0] += 1
            if self.guard and it[0] % 5 == 0:
                self.guard.check(label=f"gmres f={f:g} it {it[0]}")

        if x0 is None:
            x0 = pre(b)
        t0 = time.time()
        x, info = spl.gmres(
            Op,
            b,
            x0=x0,
            M=M,
            rtol=tol,
            atol=0.0,
            restart=restart,
            maxiter=maxiter,
            callback=cb,
            callback_type="pr_norm",
        )
        t_s = time.time() - t0
        r = self._result(
            f, x, dict(method="gmres", iters=it[0], info=info, t_lu=t_lu, t_solve=t_s)
        )
        _say(
            self.verbose,
            f"f={f:g}: GMRES {it[0]} it (info {info}), LU {t_lu:.1f} s, solve {t_s:.1f} s, "
            f"L={r['L'] * 1e9:.5g} nH R={r['R'] * 1e3:.5g} mΩ, KCL {r['kcl_max']:.1e}",
        )
        return r
