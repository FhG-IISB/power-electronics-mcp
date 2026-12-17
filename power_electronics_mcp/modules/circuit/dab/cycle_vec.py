"""Vectorised periodic DAB model with transitions (level 2 of dab-modulation 2026-11) — many operating points at once.

Same physics and gate-window convention as power_electronics_mcp.modules.circuit.dab.cycle (verified ±10 % vs SPICE), but
  - event stepping: while every leg is clamped (switch on or diode) the current is linear → jump to the next gate event
    (or to a current zero crossing that releases a diode clamp); small steps only while a node floats;
  - node dynamics in the charge domain: q = k·(Q_oss(v) − Q_oss(V − v)) (exact for nonlinear C_oss, no C(v) stiffness);
  - periodic steady state by half-wave symmetry: start at an instant where all legs are switch-clamped, secant on i(t0)
    so that i(t0 + T/2) = −i(t0)  (no DC-offset decay needed, exact for R = 0);
  - per gate event it records the current at turn-off commands (i_off, in the ZVS direction of the outgoing switch) and the
    residual voltage / current at turn-on commands (v_r relative to the side voltage) → switching losses by any loss law
    afterwards (power_electronics_mcp.modules.circuit.devices.swloss LUT or the intrinsic 2k·E_oss(v_r) + ½·v_r·|i|·t_ov).
Gate windows (as power_electronics_mcp.modules.circuit.dab.cycle): upper switch on [t_r + dead + t_on, t_f + t_off), lower switch on [t_f + dead + t_on, t_r + T + t_off),
t_r, t_f from power_electronics_mcp.modules.circuit.dab.analytic.bridge_events (ideal edges). t_off = turn-off delay (command → node moves), t_on = delay to conduction.
Units SI. Node-current signs (current from the transformer into the node): A −i, B +i, C +n·i, D −n·i.
"""

from __future__ import annotations

import numpy as np

from .analytic import bridge_events

LEGS = ("A", "B", "C", "D")
SGN = np.array([-1.0, 1.0, 1.0, -1.0])  # × n for C, D
UP, LO, FLOAT, DUP, DLO = 0, 1, 2, 3, 4  # leg modes


class _Side:
    """Charge-domain node model of one bridge side: q(v) = k·(Q(v) − Q(V − v)), table inversion."""

    def __init__(self, dev, k, V, npts=2001):
        v = np.linspace(0.0, V, npts)
        Q = np.asarray(dev.coss.Q(v), float)
        Qr = np.asarray(dev.coss.Q(V - v), float)
        self.v, self.q = v, k * (Q - Qr)
        self.V, self.k, self.dev = V, k, dev
        self.Eoss_k = lambda x: (
            k * np.asarray(dev.coss.E(np.clip(x, 0, V)), float).reshape(np.shape(x))
        )

    def v_of(self, q):
        return np.interp(q, self.q, self.v)

    def q_of(self, v):
        return np.interp(v, self.v, self.q)


def _edges(a1, a2, phi, T):
    """Ideal rise/fall times (N, 4) per leg."""
    ev = bridge_events(a1, a2, phi)
    tr = (
        np.stack([np.mod(ev[l][0], 2 * np.pi) for l in LEGS], axis=-1) / (2 * np.pi) * T
    )
    tf = (
        np.stack([np.mod(ev[l][1], 2 * np.pi) for l in LEGS], axis=-1) / (2 * np.pi) * T
    )
    return tr, tf


def simulate(
    V1,
    V2,
    n,
    L,
    f,
    a1,
    a2,
    phi,
    dev_hv,
    dev_lv,
    kh,
    kl,
    dead,
    R=0.0,
    t_off=(8e-9, 19e-9),
    t_on=5e-9,
    vsd=(3.0, 2.0),
    ron=None,
    dt_float=0.1e-9,
    n_iter=6,
    tol_i=1e-4,
    max_steps=200000,
):
    """Vectorised over a1, a2, phi (broadcast, N points). dead: scalar or (hv, lv) tuple of dead times (s).
    vsd: per side either V_SD (V) or (V0, r_D) with V_SD = V0 + r_D·|i| (fit the vendor 3rd-quadrant curve at the gate-off voltage).
    Returns dict of arrays: P_in, P_out, Irms, Ipk, P_diode, P_cond, P_R, i_off (N, 8), v_r (N, 8), i_on (N, 8), conv."""
    a1, a2, phi = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(x, float)) for x in (a1, a2, phi))
    )
    N = a1.size
    a1, a2, phi = a1.ravel(), a2.ravel(), phi.ravel()
    T = 1.0 / f
    sides = [_Side(dev_hv, kh, V1), _Side(dev_lv, kl, V2)]
    Vs = np.array([V1, V1, V2, V2])
    sidx = np.array([0, 0, 1, 1])
    sg = SGN * np.array([1, 1, n, n])
    dd = (dead, dead) if np.isscalar(dead) else dead
    dl = np.array([dd[0], dd[0], dd[1], dd[1]])
    toff = np.array([t_off[0], t_off[0], t_off[1], t_off[1]])
    ron = ron if ron is not None else (dev_hv.r25 * 1.3, dev_lv.r25 * 1.3)
    r_eff = (
        2 * ron[0] / kh,
        2 * ron[1] / kl * n * n,
    )  # conduction: two switches per bridge (primary-referred)
    tr, tf = _edges(a1, a2, phi, T)  # (N, 4)
    # 16 gate events per period: (time, leg, new command) — command: UP, LO or FLOAT (off)
    ev_t = np.concatenate(
        [tf + toff, tf + dl + t_on, tr + toff, tr + dl + t_on], axis=1
    )  # up off, lo on, lo off, up on
    ev_leg = np.tile(np.arange(4), 4)[None, :].repeat(N, 0)
    ev_cmd = np.repeat(np.array([FLOAT, LO, FLOAT, UP]), 4)[None, :].repeat(N, 0)
    ev_t = np.mod(ev_t, T)
    o = np.argsort(ev_t, axis=1)
    ev_t, ev_leg, ev_cmd = (np.take_along_axis(x, o, 1) for x in (ev_t, ev_leg, ev_cmd))
    # start instant: middle of the largest gap between a FLOAT command and the following ON command windows → all legs switch-clamped
    floating = np.zeros((N, 16), bool)  # is any leg floating just after event k?
    cmd_after = np.zeros((N, 16, 4), int)
    cmd = _cmd_at(
        ev_t[:, -1:] * 0 - 1e-15 + 0.0, ev_t, ev_leg, ev_cmd
    )  # command state at t = 0−
    state = cmd.copy()
    for k in range(16):
        state[np.arange(N), ev_leg[:, k]] = ev_cmd[:, k]
        cmd_after[:, k] = state
        floating[:, k] = (state == FLOAT).any(axis=1)
    gaps = np.diff(
        np.concatenate([ev_t, ev_t[:, :1] + T], axis=1), axis=1
    )  # gap after event k
    gaps = np.where(floating, -1.0, gaps)
    kst = np.argmax(gaps, axis=1)
    t0 = ev_t[np.arange(N), kst] + 0.5 * gaps[np.arange(N), kst]
    cmd0 = cmd_after[np.arange(N), kst]  # (N, 4), all UP/LO
    # initial current guess from the ideal piecewise-linear waveform at t0
    from .analytic import waveform

    i0 = np.array(
        [
            np.interp(
                np.mod(t0[j] / T * 2 * np.pi, 2 * np.pi),
                *(_wf_ti(waveform(V1, V2, n, L, f, a1[j], a2[j], phi[j]))),
            )
            for j in range(N)
        ]
    )
    first = np.searchsorted_idx = (np.arange(16)[None, :] > kst[:, None]).argmax(axis=1)
    first = np.where((np.arange(16)[None, :] > kst[:, None]).any(axis=1), first, 0)
    run = lambda i_init, half, rec: _run(
        i_init,
        t0,
        cmd0,
        first,
        ev_t,
        ev_leg,
        ev_cmd,
        T,
        half,
        sides,
        Vs,
        sidx,
        sg,
        n,
        L,
        R,
        vsd,
        r_eff,
        dt_float,
        max_steps,
        rec,
    )
    # secant on i0: g(i0) = i(t0 + T/2) + i0
    x0 = i0
    g0 = run(x0, True, False)["i_end"] + x0
    x1 = x0 + np.maximum(1e-3 * np.abs(x0), 1e-3)
    conv = np.zeros(N, bool)
    for _ in range(n_iter):
        g1 = run(x1, True, False)["i_end"] + x1
        den = g1 - g0
        x2 = np.where(
            np.abs(den) > 1e-15, x1 - g1 * (x1 - x0) / np.where(den == 0, 1, den), x1
        )
        x0, g0, x1 = x1, g1, x2
        conv = np.abs(g1) <= tol_i * np.maximum(np.abs(x1), 1.0)
        if conv.all():
            break
    out = run(x1, False, True)
    out["conv"] = conv
    out["t0"] = t0
    return out


def _wf_ti(wf):
    return wf["theta"], wf["i"]


def _cmd_at(t, ev_t, ev_leg, ev_cmd):
    """Command state per leg at time t (N, 1) within [0, T): last event before t per leg (cyclic)."""
    N = ev_t.shape[0]
    st = np.full((N, 4), -1)
    # cyclic: process the events twice, the second pass only those before t
    for k in range(16):
        st[np.arange(N), ev_leg[:, k]] = ev_cmd[:, k]
    for k in range(16):
        m = ev_t[:, k] <= t[:, 0]
        st[np.arange(N)[m], ev_leg[m, k]] = ev_cmd[m, k]
    return st


def _run(
    i_init,
    t0,
    cmd0,
    first,
    ev_t,
    ev_leg,
    ev_cmd,
    T,
    half,
    sides,
    Vs,
    sidx,
    sg,
    n,
    L,
    R,
    vsd,
    r_eff,
    dtf,
    max_steps,
    rec,
):
    N = t0.size
    rows = np.arange(N)
    t_end = t0 + (0.5 * T if half else T)
    t = t0.copy()
    i = i_init.astype(float).copy()
    mode = cmd0.copy()
    v = np.where(mode == UP, Vs[None, :], 0.0)
    k = first.copy()
    wrap = np.where(ev_t[rows, first] < np.mod(t0, T), T, 0.0) + (t0 // T) * T
    E_in = np.zeros(N)
    E_out = np.zeros(N)
    E_i2 = np.zeros(N)
    E_d = np.zeros(N)
    ipk = np.abs(i)
    n_ev = np.zeros(N, int)
    i_off = np.full((N, 16), np.nan)
    v_r = np.full((N, 16), np.nan)
    i_on = np.full((N, 16), np.nan)
    leg_of = np.full((N, 16), -1)
    cmd_of = np.full((N, 16), -1)
    v0 = [x[0] if np.ndim(x) else x for x in vsd]
    rd = [x[1] if np.ndim(x) else 0.0 for x in vsd]  # V_SD = V0 + r_D·|i| per side
    vsd_l = np.array([v0[0], v0[0], v0[1], v0[1]])
    rd_l = np.array([rd[0], rd[0], rd[1], rd[1]])
    for _ in range(max_steps):
        act = t < t_end - 1e-15
        if not act.any():
            break
        u = v[:, 0] - v[:, 1]
        w = v[:, 2] - v[:, 3]
        s = (u - n * w - R * i) / L
        flt = (mode == FLOAT).any(axis=1)
        dio = ((mode == DUP) | (mode == DLO)).any(axis=1)
        t_next = ev_t[rows, k] + wrap
        dt = np.minimum(t_next, t_end) - t
        # diode release at a current zero crossing (linear segment)
        with np.errstate(divide="ignore", invalid="ignore"):
            tz = np.where(
                dio & (s != 0) & (-i / s > 1e-13), -i / s * (1 + 1e-9) + 1e-13, np.inf
            )
        dt = np.minimum(dt, tz)
        dt = np.where(flt, np.minimum(dt, dtf), dt)
        dt = np.where(act, np.maximum(dt, 0.0), 0.0)
        # advance: midpoint for floating nodes (charge domain), exact-linear current otherwise
        inode = sg[None, :] * i[:, None]
        if flt.any():
            vm = v.copy()
            im = i + 0.5 * dt * s
            fl = mode == FLOAT
            for lg in range(4):
                m = fl[:, lg]
                if m.any():
                    sd = sides[sidx[lg]]
                    vm[m, lg] = sd.v_of(sd.q_of(v[m, lg]) + 0.5 * dt[m] * inode[m, lg])
            um = vm[:, 0] - vm[:, 1]
            wm = vm[:, 2] - vm[:, 3]
            sm = (um - n * wm - R * im) / L
            im = i + 0.5 * dt * sm
            for lg in range(4):
                m = fl[:, lg]
                if m.any():
                    sd = sides[sidx[lg]]
                    v[m, lg] = sd.v_of(sd.q_of(v[m, lg]) + dt[m] * sg[lg] * im[m])
            inew = i + dt * sm
            uu, ww = 0.5 * (u + um), 0.5 * (w + wm)
        else:
            inew = i + dt * s
            im = 0.5 * (i + inew)
            uu, ww = u, w
        E_in += uu * im * dt
        E_out += n * ww * im * dt
        E_i2 += (i * i + i * inew + inew * inew) / 3 * dt
        dmask = (mode == DUP) | (mode == DLO)
        ia = np.abs(sg[None, :] * im[:, None])
        E_d += (dmask * (vsd_l[None, :] + rd_l[None, :] * ia) * ia).sum(axis=1) * dt
        i = inew
        t = t + dt
        ipk = np.maximum(ipk, np.abs(i))
        inode = sg[None, :] * i[:, None]
        # clamps of floating legs, releases of diode legs
        up_hit = (mode == FLOAT) & (v >= Vs[None, :])
        lo_hit = (mode == FLOAT) & (v <= 0.0)
        v = np.where(up_hit, Vs[None, :], np.where(lo_hit, 0.0, v))
        mode = np.where(up_hit, DUP, np.where(lo_hit, DLO, mode))
        rel = ((mode == DUP) & (inode < 0)) | ((mode == DLO) & (inode > 0))
        mode = np.where(rel, FLOAT, mode)
        # gate events reached
        hit = act & (t >= t_next - 1e-15)
        if hit.any():
            r_ = rows[hit]
            lg = ev_leg[r_, k[hit]]
            cm = ev_cmd[r_, k[hit]]
            idx = n_ev[hit] % 16
            leg_of[r_, idx] = lg
            cmd_of[r_, idx] = cm
            iv = sg[lg] * i[r_]
            on = cm != FLOAT
            tgt = np.where(cm == UP, Vs[lg], 0.0)
            vr = np.abs(tgt - v[r_, lg]) / Vs[lg]
            v_r[r_[on], idx[on]] = vr[on]
            i_on[r_[on], idx[on]] = iv[on]
            off = ~on
            i_off[r_[off], idx[off]] = iv[off]
            newmode = np.where(on, cm, FLOAT)
            # an off command at a rail with current pushing beyond it → diode clamp at once
            vv = v[r_, lg]
            newmode = np.where(off & (vv >= Vs[lg]) & (iv > 0), DUP, newmode)
            newmode = np.where(off & (vv <= 0) & (iv < 0), DLO, newmode)
            mode[r_, lg] = newmode
            v[r_[on], lg[on]] = tgt[on]
            n_ev[hit] += 1
            knew = k[hit] + 1
            wrap[hit] += np.where(knew >= 16, T, 0.0)
            k[hit] = knew % 16
    else:
        raise RuntimeError("cycle_vec: max_steps reached")
    Tw = t_end - t0
    out = {"i_end": i}
    if rec:
        out.update(
            P_in=E_in / Tw,
            P_out=E_out / Tw,
            Irms=np.sqrt(E_i2 / Tw),
            Ipk=ipk,
            P_diode=E_d / Tw,
            P_cond=r_eff[0] * E_i2 / Tw + r_eff[1] * E_i2 / Tw,
            P_R=R * E_i2 / Tw,
            i_off=i_off,
            v_r=v_r,
            i_on=i_on,
            leg=leg_of,
            cmd=cmd_of,
        )
    return out


def hard_loss_intrinsic(res, sides_info, f, t_ov=5e-9):
    """Turn-on loss with the intrinsic law of power_electronics_mcp.modules.circuit.dab.cycle: 2k·E_oss(v_r·V) + ½·v_r·V·|i|·t_ov per turn-on event → W.
    sides_info: [(dev_hv, kh, V1), (dev_lv, kl, V2)]."""
    P = np.zeros(res["v_r"].shape[0])
    for lg in range(4):
        dev, k, V = sides_info[0 if lg < 2 else 1]
        m = (res["leg"] == lg) & np.isfinite(res["v_r"])
        vr = np.where(m, res["v_r"], 0.0) * V
        e = (
            2 * k * np.asarray(dev.coss.E(vr.ravel()), float).reshape(vr.shape)
            + 0.5 * vr * np.abs(np.nan_to_num(res["i_on"])) * t_ov
        )
        P += np.where(m, e, 0.0).sum(axis=1) * f
    return P
