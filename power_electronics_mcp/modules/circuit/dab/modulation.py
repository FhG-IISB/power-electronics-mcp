"""Level-1 DAB modulation analysis — normalised, ideal, VECTORISED over any number of operating points (dab-modulation 2026-11).

Same angle convention as power_electronics_mcp.modules.circuit.dab.analytic (θ = ωt):
  primary  v1 = +V1 on [α1/2, π−α1/2], 0, −V1 on [π+α1/2, 2π−α1/2], 0      (α = inner phase shift = zero-voltage width)
  secondary v2 the same with α2, shifted by φ (φ > 0: power primary → secondary). Current i in L_σ, primary-referred.
Normalisation: V1 = 1, n·V2 = d·V1, base power P_b = V1²/(8 f L) (= SPS maximum at d = 1), base current I_b = V1/(8 f L).
  → SPS: P/P_b = 4 d φ(π−φ)/π², P_max = d (any modulation; reached with SPS at φ = π/2).
Families (constraints on α1, α2): SPS α1=α2=0 · EPS1 α2=0 (inner shift primary) · EPS2 α1=0 · DPS α1=α2 · TPS free.

Outputs per point (all in base units): P, Irms, Ipk, backflow power per side, input/output DC-side current rms and capacitor rms,
leg switching currents in the ZVS direction (8 edges, positive = ZVS direction; level-1 ZVS = current ≥ threshold q),
core-loss index (iGSE shape factor of the magnetising voltage vs. a square wave), winding index with a harmonic weight.
Level-1 limits: no dead time, no C_oss, no losses, no magnetising current — ZVS only as a current/charge margin.
"""

from __future__ import annotations

import numpy as np

TWO_PI = 2 * np.pi
K = np.pi / 4  # raw units (V1=1, ωL=1) → base units: X_base = X_raw / K
EDGES = ("Ar", "Af", "Br", "Bf", "Cr", "Cf", "Dr", "Df")
NEED = np.array(
    [-1, +1, +1, -1, +1, -1, -1, +1], float
)  # current sign for ZVS per edge (analytic.switching_currents)
FAMILIES = ("SPS", "EPS1", "EPS2", "DPS", "TPS")


def family_angles(fam, x):
    """Map free parameters x (…, k) of a family to (α1, α2, φ). SPS: [φ]; EPS1: [α1, φ]; EPS2: [α2, φ]; DPS: [α, φ]; TPS: [α1, α2, φ]."""
    x = np.asarray(x, float)
    z = np.zeros(x.shape[:-1])
    if fam == "SPS":
        return z, z, x[..., 0]
    if fam == "EPS1":
        return x[..., 0], z, x[..., 1]
    if fam == "EPS2":
        return z, x[..., 0], x[..., 1]
    if fam == "DPS":
        return x[..., 0], x[..., 0], x[..., 1]
    if fam == "TPS":
        return x[..., 0], x[..., 1], x[..., 2]
    raise ValueError(fam)


def events(a1, a2, phi):
    """Edge angles (N, 8) in EDGES order, wrapped to [0, 2π)."""
    ev = np.stack(
        [
            a1 / 2,
            np.pi + a1 / 2,
            np.pi - a1 / 2,
            TWO_PI - a1 / 2,
            a2 / 2 + phi,
            np.pi + a2 / 2 + phi,
            np.pi - a2 / 2 + phi,
            TWO_PI - a2 / 2 + phi,
        ],
        axis=-1,
    )
    return np.mod(ev, TWO_PI)


def _on(r, f, m):
    return np.where(r <= f, (m >= r) & (m < f), (m >= r) | (m < f)).astype(float)


def _negpart_integral(a, b, dth):
    """∫ max(0, −x) over a segment where x runs linearly a → b over length dth."""
    both_neg = (a <= 0) & (b <= 0)
    out = np.where(both_neg, -(a + b) / 2 * dth, 0.0)
    cross = (a < 0) != (b < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        neg_end = np.where(a < 0, a, b)
        frac = np.where(cross, np.abs(neg_end) / np.abs(b - a), 0.0)
    return out + np.where(cross & ~both_neg, -neg_end * frac * dth / 2, 0.0)


def _seg_rms2(a, b, dth):
    return dth * (a * a + a * b + b * b) / 3


def evaluate(
    d, a1, a2, phi, q=None, core_alpha=1.4, core_beta=2.6, full=False, only_P=False
):
    """Vectorised evaluation. Inputs broadcast together. Returns dict of arrays (shape of the broadcast).
    q: optional ZVS current threshold (base units) → 'zvs_n' (edges meeting it) and 'zvs_all'."""
    d, a1, a2, phi = np.broadcast_arrays(
        *(np.asarray(v, float) for v in (d, a1, a2, phi))
    )
    shape = d.shape
    d, a1, a2, phi = (v.reshape(-1) for v in (d, a1, a2, phi))
    N = d.size
    ev = events(a1, a2, phi)  # (N, 8)
    pts = np.concatenate([np.zeros((N, 1)), ev], axis=1)  # (N, 9)
    order = np.argsort(pts, axis=1, kind="stable")
    bps = np.take_along_axis(pts, order, axis=1)
    bps = np.concatenate([bps, np.full((N, 1), TWO_PI)], axis=1)  # (N, 10)
    dth = np.diff(bps, axis=1)  # (N, 9)
    mid = 0.5 * (bps[:, :-1] + bps[:, 1:])
    s = [
        _on(ev[:, 2 * k : 2 * k + 1], ev[:, 2 * k + 1 : 2 * k + 2], mid)
        for k in range(4)
    ]
    s1 = s[0] - s[1]
    s2 = s[2] - s[3]
    v1 = s1
    v2 = s2 * d[:, None]
    slope = v1 - v2
    cum = np.concatenate(
        [np.zeros((N, 1)), np.cumsum(slope * dth, axis=1)], axis=1
    )  # (N, 10)
    k = np.clip((bps <= np.pi).sum(axis=1) - 1, 0, 8)
    rows = np.arange(N)
    ipi = cum[rows, k] + slope[rows, k] * (np.pi - bps[rows, k])
    i = cum - 0.5 * ipi[:, None]
    a, b = i[:, :-1], i[:, 1:]
    if only_P:  # fast path for the φ solver
        return {
            "P": (np.sum(v1 * 0.5 * (a + b) * dth, axis=1) / TWO_PI / K).reshape(shape)
        }
    irms = np.sqrt(np.sum(_seg_rms2(a, b, dth), axis=1) / TWO_PI)
    iavg = 0.5 * (a + b)
    p1 = np.sum(v1 * iavg * dth, axis=1) / TWO_PI
    p2 = np.sum(v2 * iavg * dth, axis=1) / TWO_PI
    ipk = np.max(np.abs(i), axis=1)
    back1 = np.sum(np.abs(v1) * _negpart_integral(s1 * a, s1 * b, dth), axis=1) / TWO_PI
    back2 = (
        np.sum(np.abs(v2) * _negpart_integral(s2 * a, s2 * b, dth), axis=1) / TWO_PI
    )  # secondary receives +v2·i
    # DC-side currents: primary bridge input i_in = s1·i, secondary output (primary-referred) i_out = s2·i
    iin_rms = np.sqrt(np.sum(_seg_rms2(s1 * a, s1 * b, dth), axis=1) / TWO_PI)
    iout_rms = np.sqrt(np.sum(_seg_rms2(s2 * a, s2 * b, dth), axis=1) / TWO_PI)
    iin_avg = np.sum(s1 * iavg * dth, axis=1) / TWO_PI
    iout_avg = np.sum(s2 * iavg * dth, axis=1) / TWO_PI
    # switching currents: value at the breakpoint of each event
    rank = np.argsort(order, axis=1)  # position of pts[j] in sorted bps
    i_ev = np.take_along_axis(i[:, :9], rank[:, 1:], axis=1)  # (N, 8)
    i_zvs = i_ev * NEED
    # core: magnetising voltage with L_σ split equally → v_m = (v1 + v2)/2; flux by integration (piecewise linear)
    vm = 0.5 * (v1 + v2)
    lam = np.concatenate([np.zeros((N, 1)), np.cumsum(vm * dth, axis=1)], axis=1)
    dlam = lam.max(axis=1) - lam.min(axis=1)
    m_abs = np.sum(np.abs(vm) ** core_alpha * dth, axis=1) / TWO_PI
    vm_ref = 0.5 * (1 + d)  # square wave of the same amplitude (SPS, φ = 0)
    core_ref = vm_ref**core_alpha * (vm_ref * np.pi) ** (core_beta - core_alpha)
    core_idx = m_abs * dlam ** (core_beta - core_alpha) / core_ref
    out = {
        "P": p1 / K,
        "P2": p2 / K,
        "Irms": irms / K,
        "Ipk": ipk / K,
        "back1": back1 / K,
        "back2": back2 / K,
        "Iin_rms": iin_rms / K,
        "Iout_rms": iout_rms / K,
        "Iin_avg": iin_avg / K,
        "Iout_avg": iout_avg / K,
        "Icin_rms": np.sqrt(np.maximum(iin_rms**2 - iin_avg**2, 0)) / K,
        "Icout_rms": np.sqrt(np.maximum(iout_rms**2 - iout_avg**2, 0)) / K,
        "i_zvs": i_zvs / K,
        "dlam": dlam,
        "core_idx": core_idx,
    }
    if q is not None:
        ok = out["i_zvs"] >= q
        out["zvs_n"] = ok.sum(axis=1)
        out["zvs_all"] = ok.all(axis=1)
        out["zvs_min"] = out["i_zvs"].min(axis=1)
    res = {}
    for key, v in out.items():
        res[key] = v.reshape(shape + v.shape[1:]) if v.ndim > 1 else v.reshape(shape)
    if full:
        res["theta"], res["i"] = (
            bps.reshape(shape + (10,)),
            (i / K).reshape(shape + (10,)),
        )
        res["v1"], res["v2"] = v1.reshape(shape + (9,)), v2.reshape(shape + (9,))
    return res


def sample(d, a1, a2, phi, n=1024):
    """Uniformly sampled current (base units) and bridge voltages for one point → spectra, plots."""
    r = evaluate(d, a1, a2, phi, full=True)
    th = np.linspace(0, TWO_PI, n, endpoint=False)
    i = np.interp(th, r["theta"], r["i"])
    seg = np.clip(np.searchsorted(r["theta"], th, side="right") - 1, 0, 8)
    return th, i, r["v1"][seg], r["v2"][seg]


def harmonics(d, a1, a2, phi, nh=50, n=4096):
    """Amplitudes |I_h| (base units) of odd harmonics h = 1, 3, … (2nh−1) of the L_σ current."""
    _, i, _, _ = sample(d, a1, a2, phi, n)
    c = np.fft.rfft(i) / n * 2
    h = np.arange(1, 2 * nh, 2)
    return h, np.abs(c[h])


def winding_index(d, a1, a2, phi, weight, nh=50):
    """Σ (I_h²/2)·w(h) / Irms²(SPS, d, P) is left to the caller; here: Σ (I_h²/2)·w(h) with w(h) = R_ac(h·f)/R_ac(f)."""
    h, A = harmonics(d, a1, a2, phi, nh)
    return float(np.sum(A**2 / 2 * weight(h)))


def sps_phi(d, P):
    """Closed-form SPS phase for P (base units), lower branch; NaN when P > d."""
    d, P = np.broadcast_arrays(np.asarray(d, float), np.asarray(P, float))
    disc = 1 - np.abs(P) / d
    phi = np.pi / 2 * (1 - np.sqrt(np.maximum(disc, 0)))
    return np.where(disc >= 0, np.sign(P) * phi, np.nan)


# ----------------------------------------------------------------------------------------------------------------------------
# Optimiser: grid over the inner shifts with φ solved exactly for the target power (both branches of P(φ)), then SLSQP polish.
# ----------------------------------------------------------------------------------------------------------------------------
NDOF = {"SPS": 0, "EPS1": 1, "EPS2": 1, "DPS": 1, "TPS": 2}
OBJECTIVES = ("Irms", "Ipk", "zvs", "Icout", "back")


def alpha_grid(fam, step_deg=2.0, amax=np.pi):
    """(M, k) grid of the family's inner shifts (k = NDOF)."""
    a = np.deg2rad(np.arange(0.0, np.rad2deg(amax) + 1e-9, step_deg))
    k = NDOF[fam]
    if k == 0:
        return np.zeros((1, 0))
    if k == 1:
        return a[:, None]
    A1, A2 = np.meshgrid(a, a, indexing="ij")
    return np.stack([A1.ravel(), A2.ravel()], axis=1)


def _angles(fam, xa, phi):
    xa = np.asarray(xa, float)
    if fam == "SPS":
        z = np.zeros_like(phi)
        return z, z, phi
    if fam == "EPS1":
        return xa[..., 0], np.zeros_like(phi), phi
    if fam == "EPS2":
        return np.zeros_like(phi), xa[..., 0], phi
    if fam == "DPS":
        return xa[..., 0], xa[..., 0], phi
    return xa[..., 0], xa[..., 1], phi


def _solve_phi(d, fam, xa, targets, nphi=91, refine=4):
    """For each α row and target: φ on the lower and the upper branch of P(φ) ∈ [0, π]. Returns phi (2, M, T) (NaN = not reachable)."""
    M_, T = xa.shape[0], len(targets)
    ph = np.linspace(0, np.pi, nphi)
    a1, a2, _ = _angles(fam, xa[:, None, :], np.zeros((M_, nphi)))
    Pt = evaluate(d, a1 + 0 * ph, a2 + 0 * ph, ph[None, :] + 0 * a1, only_P=True)[
        "P"
    ]  # (M, nphi)
    kpk = np.argmax(Pt, axis=1)
    out = np.full((2, M_, T), np.nan)
    tg = np.asarray(targets, float)
    idx = np.arange(nphi)[None, :]
    for br in (0, 1):
        if (
            br == 0
        ):  # lower branch: 0 … φ_peak, values beyond the peak frozen at the peak
            seg = np.where(idx <= kpk[:, None], Pt, Pt[np.arange(M_), kpk][:, None])
            phs = np.broadcast_to(ph, seg.shape)
        else:  # upper branch: π … φ_peak (reversed), values beyond frozen
            rev = Pt[:, ::-1]
            kr = nphi - 1 - kpk
            seg = np.where(idx <= kr[:, None], rev, Pt[np.arange(M_), kpk][:, None])
            phs = np.broadcast_to(ph[::-1], seg.shape)
        env = np.maximum.accumulate(seg, axis=1)  # (M, nphi)
        reach = env[:, :, None] >= tg[None, None, :]  # (M, nphi, T)
        j = np.argmax(reach, axis=1)  # first index reaching the target
        ok = reach.any(axis=1) & (j > 0)
        jj = np.clip(j, 1, nphi - 1)
        rows = np.arange(M_)[:, None]
        p0, p1 = env[rows, jj - 1], env[rows, jj]
        f0, f1 = phs[rows, jj - 1], phs[rows, jj]
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(p1 > p0, (tg[None, :] - p0) / (p1 - p0), 0.0)
        out[br] = np.where(ok, f0 + w * (f1 - f0), np.nan)
    # secant refinement on the exact model
    for _ in range(refine):
        a1, a2, _ = _angles(fam, xa[None, :, None, :], np.zeros_like(out))
        a1 = np.broadcast_to(a1, out.shape)
        a2 = np.broadcast_to(a2, out.shape)
        p = evaluate(d, a1, a2, np.nan_to_num(out), only_P=True)["P"]
        h = 1e-4
        p2 = evaluate(d, a1, a2, np.nan_to_num(out) + h, only_P=True)["P"]
        with np.errstate(divide="ignore", invalid="ignore"):
            step = (tg - p) / ((p2 - p) / h)
        out = np.where(np.isfinite(step) & (np.abs(step) < 0.05), out + step, out)
    return out


def _objective_value(r, objective, q):
    if objective == "zvs":  # maximise ZVS edges, then minimise Irms
        return -r["zvs_n"] + r["Irms"] / 1e3
    if objective == "Icout":
        return r["Icout_rms"]
    if objective == "back":
        return r["back1"] + r["back2"]
    return r[objective]


def _polish(d, fam, objective, q, P_t, x0, keep, ptol):
    """SLSQP from one start. Ipk in epigraph form (min s, s ≥ |i| at all breakpoints). Returns (angles, J) or None."""
    from scipy.optimize import minimize

    k = NDOF[fam] + 1

    def ang(x):
        return family_angles(fam, np.asarray(x[:k])[None, :])

    def ev(x, **kw):
        return evaluate(d, *ang(x), q=q, **kw)

    cons = [
        {
            "type": "eq",
            "fun": lambda x: float(np.ravel(ev(x, only_P=True)["P"])[0] - P_t),
        }
    ]
    if keep is not None and keep.any():
        cons.append(
            {"type": "ineq", "fun": lambda x: np.ravel(ev(x)["i_zvs"])[keep] - q}
        )
    bounds = [(0, np.pi)] * k
    if objective == "Ipk":
        x0 = list(x0) + [float(np.ravel(ev(np.asarray(x0))["Ipk"])[0])]
        bounds = bounds + [(0, None)]
        cons.append(
            {
                "type": "ineq",
                "fun": lambda x: x[k] - np.abs(np.ravel(ev(x, full=True)["i"])),
            }
        )
        fobj = lambda x: x[k]
    else:
        fobj = lambda x: float(
            np.ravel(
                ev(x)["Irms"]
                if objective == "zvs"
                else _objective_value(ev(x), objective, q)
            )[0]
        )
    try:
        sol = minimize(
            fobj,
            np.asarray(x0, float),
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 300, "ftol": 1e-11},
        )
    except Exception:
        return None
    b1, b2, p_ = (float(np.ravel(v)[0]) for v in ang(sol.x))
    rr = evaluate(d, b1, b2, p_, q=q)
    feas = abs(float(rr["P"]) - P_t) <= ptol * max(d, 1.0)
    if keep is not None and keep.any():
        feas &= bool(np.all(np.asarray(rr["i_zvs"])[keep] >= q - 1e-9))
    return ((b1, b2, p_), float(_objective_value(rr, objective, q))) if feas else None


def optimise(
    d,
    targets,
    fam,
    objective="Irms",
    q=0.0,
    step_deg=2.0,
    polish=True,
    ptol=1e-4,
    starts=20,
):
    """Best modulation of family `fam` for each target power (base units, > 0) at voltage ratio d.
    Grid (step_deg) with φ solved on both branches → SLSQP polish from the `starts` best grid points (multi-start; V3 —
    6 starts missed the ZVS-constrained optimum by 3 % at d 0.6, p 0.4 (narrow feasible region) → 20).
    Returns dict of arrays (T,): a1, a2, phi, ok and all evaluate() metrics at the optimum."""
    tg = np.asarray(targets, float)
    T = len(tg)
    xa = alpha_grid(fam, step_deg)
    phi = _solve_phi(d, fam, xa, tg)  # (2, M, T)
    a1, a2, _ = _angles(fam, xa[None, :, None, :], phi)
    a1 = np.broadcast_to(a1, phi.shape)
    a2 = np.broadcast_to(a2, phi.shape)
    r = evaluate(d, a1, a2, np.nan_to_num(phi), q=q)
    valid = (
        np.isfinite(phi) & (np.abs(r["P"] - tg) <= ptol * max(d, 1.0)) & (r["P"] > 0)
    )
    J = np.where(valid, _objective_value(r, objective, q), np.inf).reshape(
        -1, T
    )  # (2M, T)
    A1a, A2a, PHa = (x.reshape(-1, T) for x in (a1, a2, phi))
    best = np.argmin(J, axis=0)
    cols = np.arange(T)
    ok = np.isfinite(J[best, cols])
    A1, A2, PH = A1a[best, cols].copy(), A2a[best, cols].copy(), PHa[best, cols].copy()
    Jb = J[best, cols].copy()
    if polish and NDOF[fam] > 0:
        nst = min(starts, J.shape[0])
        cand = np.argsort(J, axis=0)[:nst]  # (starts, T)
        for t in np.nonzero(ok)[0]:
            for c in cand[:, t]:
                if not np.isfinite(J[c, t]):
                    break
                x0 = {
                    "EPS1": [A1a[c, t]],
                    "EPS2": [A2a[c, t]],
                    "DPS": [A1a[c, t]],
                    "TPS": [A1a[c, t], A2a[c, t]],
                }[fam] + [PHa[c, t]]
                keep = None
                if objective == "zvs":
                    keep = np.asarray(
                        evaluate(d, A1a[c, t], A2a[c, t], PHa[c, t], q=q)["i_zvs"] >= q
                    )
                    if keep.sum() < -np.floor(
                        Jb[t]
                    ):  # start has fewer ZVS edges than the best
                        continue
                res = _polish(d, fam, objective, q, tg[t], x0, keep, ptol)
                if res is not None and res[1] < Jb[t] - 1e-12:
                    (A1[t], A2[t], PH[t]), Jb[t] = res
    res = evaluate(d, A1, A2, np.nan_to_num(PH), q=q)
    res.update(
        a1=A1,
        a2=A2,
        phi=PH,
        ok=ok & (np.abs(res["P"] - tg) <= 10 * ptol * max(d, 1.0)),
        target=tg,
    )
    return res
