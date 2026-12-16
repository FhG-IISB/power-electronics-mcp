"""DAB (SPS, n = 1) in ngspice with in-model power control, DC-bias (flux balance) loop and the transformer as R_ac ladders + L_σ + L_m
Purpose: closed-loop DAB operating points (φ set by an XSPICE/B-source controller on the mean output current) with winding loss, core-loss
  input (magnetising voltage) and a ZVS check; FAST mode (switch="smooth") for design loops, vendor CoolSiC models for switching detail.
Tools: ngspice 47, Infineon CoolSiC G2 vendor lib (patched) or the smooth switch, lepy.magnetics.rac_ladder.
Verified: fast mode (switch="smooth", edge=2e-9, ic_mag, tau_ctrl=10, dc_loop, reltol=1e-4, 100 periods):
  1–3 s per point, P per period ±0.06 %, mean(i1) 0.01 A, P_out = P_set ±0.02 %, P/I_rms/φ ±0.05 % vs reltol 1e-4/T/1000/150 periods;
  vendor model with the same settings 600–1100 s, P per period ±1.5…5.7 % after 100 periods, P_out within 0.3 % of the fast model.
  Earlier: fixed φ vs analytic SPS P 5997/6000 W.
Runtime: fast 1–3 s per point (500–700 steps/period); vendor ≈ 6 s per period (≈ 2000 steps/period, 70 % within ±100 ns of the edges).
Limits: ideal n = 1 coupling (E/F), magnetising current in L_m only, no layout/loop L; fast mode: switch losses = conduction + C_oss
  charge only (partial/hard switching → double-pulse LUT), linear C_oss (charge-equivalent at 400 V); vendor mode not in steady
  state within 100 periods; for winding loss prefer FFT(i)·R(f).

Netlist: bridges 2 × 4 switches; gate windows as smooth tanh functions of time and the controlled phase V(phi) (secondary), vendor mode via
adc/dac bridges and −3/+18 V gate drive. Controller: integrator on the low-passed output current, gain from the
design (tau_ctrl) stored in the capacitor (a large B-source gain broke the initial timepoint). DC loop: P controller on the low-passed L_m
current → duty asymmetry of leg a of BOTH bridges (same sense: moves only mean(v_m), not the voltage across L_σ). Start: uic with analytic
initial currents (ic_mag: L_m at −ΔI_m/2), ramped sources (2 µs; this ramp is what leaves an i_m offset → dc_loop), gear.
Results (Python, last n_avg periods, trapezoid over non-uniform t): P1, P2, I_rms, winding loss Σ v_k²/R_k, rest = switch losses (with
reservation), magnetising voltage for the core loss; ZVS by the standard evaluation lepy.devices.zvs (residual v_ds at the command, dead-time margin,
class zvs/partial/hard, capacitive turn-on loss estimate; guard 0 for vendor models, 2.5·edge for the smooth switch).
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lepy import paths


def _ngspice() -> str:
    base = os.environ.get("LEPY_NGSPICE_PREFIX", "")
    if base:
        for cand in (Path(base) / "bin" / "ngspice", Path(base) / "ngspice"):
            if cand.is_file():
                return str(cand)
    return "ngspice"


from lepy.magnetics.rac_ladder import Ladder

LIB = (
    paths.kb_root()
    / "components/semis/_vendor_libs/infineon_coolsic_650v_g2/patched/coolsic_g2_650v_ngspice.lib"
)
DEV = "IMT65R020M2H_L1"
FAST = {
    "switch": "smooth",
    "edge": 2e-9,
    "ic_mag": True,
    "tau_ctrl": 10.0,
    "dc_loop": True,
    "reltol": 1e-4,
}  # fast-mode preset: Case(**…, **FAST, n_per=100)
V = 400.0


@dataclass
class Case:
    f: float
    L_sigma: float  # total series inductance (P + S referred), H
    L_m: float  # magnetising inductance, H
    ladP: Ladder
    ladS: Ladder
    I_set: float  # set value of the mean output current, A (P = V·I_set)
    phi0: float  # initial / feed-forward phase, rad
    t_dead: float = 50e-9
    n_per: int = 120
    n_avg: int = 4
    reltol: float = 1e-3  # convergence study 2026-11-21: 1e-3 leaves a random DC offset in L_σ (volt-second error per period)
    maxstep_div: int = 400  # max step = T / maxstep_div
    ic_mag: bool = False  # True: L_m starts at its steady-state value −ΔI_m/2 (τ = L_m/R ≈ 4000 periods otherwise)
    dc_loop: bool = False  # True: DC-bias (flux balance) loop: P on the low-passed L_m current → duty asymmetry of leg a of BOTH bridges
    tau_dc: float = 20.0  #   closed-loop time constant [periods]; same-sense asymmetry on both bridges moves only mean(v_m), not v_Lσ
    tau_dcf: float = 5.0  #   measuring low-pass of i_m [periods]
    tau_ctrl: float = 0.0  # > 0: integrator gain from the design, closed-loop time constant tau_ctrl periods (0: fixed Ki)
    edge: float = 10e-9  # gate-window edge width; smooth switch: 2 ns so that the ZVS probe (1e-4 conductance) sits at the dead-time end
    switch: str = "vendor"  # "ideal": S switch R_on + linear C_oss (charge-equivalent at 400 V) + SiC body diode — no ps edge steps
    r_on: float = 0.024  #   IMT65R020M2H: 18 mΩ at 25 °C (Kelvin) × 1.3 at T_j ≈ 100 °C
    c_oss: float = (
        271e-12  #   Q_oss(400 V) = 108 nC from the vendor model → Co(tr) = 271 pF
    )
    Ki: float = 200.0  # integrator gain rad/(A·s) (recipe value for 500 kHz; scaled with f below)


def _ladder(name, a, b, lad: Ladder, i0):
    """Series R0 + L_main + Σ (R_k ∥ L_k); returns lines and list of (resistor, node_a, node_b, R)."""
    L, res = [], []
    n = f"{name}_0"
    L.append(f"R{name}0 {a} {n} {lad.R0:.6g}")
    res.append((f"R{name}0", a, n, lad.R0))
    prev = n
    for k, (Rk, Lk) in enumerate(zip(lad.Rk, lad.Lk)):
        if Rk <= 0:
            continue
        nx = f"{name}_{k + 1}"
        L += [
            f"R{name}{k + 1} {prev} {nx} {Rk:.6g}",
            f"L{name}{k + 1} {prev} {nx} {Lk:.6g} ic={i0:.6g}",
        ]
        res.append((f"R{name}{k + 1}", prev, nx, Rk))
        prev = nx
    L.append(f"L{name}m {prev} {b} {lad.L_main:.6g} ic={i0:.6g}")
    return L, res


def netlist(c: Case, tag: str) -> tuple[str, list]:
    T = 1 / c.f
    td = c.t_dead * c.f  # dead time in periods
    h = 0.25 - td / 2  # half width of a conduction window (periods)
    Ipk = (
        V * c.phi0 / (2 * math.pi * c.f * c.L_sigma)
    )  # analytic peak current; primary current at θ = 0 is −Ipk
    i0 = -Ipk
    W = 0.014 * (c.f / 500e3) * (c.edge / 10e-9)  # tanh width: edge ≈ c.edge at any f
    Ki = c.Ki * (c.f / 500e3)
    if c.tau_ctrl > 0:  # dI_out/dφ of SPS at φ0 → Ki for τ = tau_ctrl·T
        Ki = 1 / (
            c.tau_ctrl
            * T
            * V
            * (math.pi - 2 * c.phi0)
            / (2 * math.pi**2 * c.f * c.L_sigma)
        )
    im0 = -V * (math.pi - c.phi0) / (4 * math.pi * c.f * c.L_m) if c.ic_mag else 0.0
    L = [
        f"* DAB {tag} f={c.f:.0f} Lσ={c.L_sigma * 1e6:.3f}u Lm={c.L_m * 1e6:.1f}u Iset={c.I_set:.3f}",
        f".include {LIB}",
        "V1 p1 0 PWL(0 0 2u 400)",
        "V2 p2 g2 PWL(0 0 2u 400)",
        "Rg2 g2 0 1e6",
        "Cg2 g2 0 1p",
    ]
    # bridges: leg nodes a1,b1 (primary), a2,b2 (secondary)
    sw = []
    for br, (pp, gg) in ((1, ("p1", "0")), (2, ("p2", "g2"))):
        for leg, mid in (("a", f"a{br}"), ("b", f"b{br}")):
            sw += [(f"{leg}{br}H", pp, mid), (f"{leg}{br}L", mid, gg)]
    centers = {
        "a1H": 0.25,
        "a1L": 0.75,
        "b1H": 0.75,
        "b1L": 0.25,
        "a2H": 0.25,
        "a2L": 0.75,
        "b2H": 0.75,
        "b2L": 0.25,
    }
    for nm, d, s in sw:
        sec = nm[1] == "2"
        ph = "(V(phi))" if sec else "0"
        dsg = (
            ("+V(dcor)" if nm[2] == "H" else "-V(dcor)")
            if (c.dc_loop and nm[0] == "a")
            else ""
        )  # widen aH, narrow aL
        if c.switch == "ideal":
            L += [
                f"S{nm} {d} {s} c{nm} 0 SWI",
                f"Co{nm} {d} {s} {c.c_oss:.4g}",
                f"Db{nm} {s} {d} DSIC",
            ]
        elif (
            c.switch == "smooth"
        ):  # conductance follows the smooth gate window w ∈ [−0.5, 0.5] directly (no digital bridges, no threshold jitter)
            L += [
                f"G{nm} {d} {s} cur={{V({d},{s})*(1e-7+{1 / c.r_on:.6g}*(V(w{nm})+0.5))}}",
                f"Co{nm} {d} {s} {c.c_oss:.4g}",
                f"Db{nm} {s} {d} DSIC",
                f"Bc{nm} c{nm} 0 V={{5*(V(w{nm})+0.5)}}",
            ]
        else:
            L += [
                f"X{nm} {d} g{nm} {s} k{nm} {DEV}",
                f"Rk{nm} k{nm} {s} 1m",
                f"Bg{nm} gd{nm} k{nm} V={{-3+4.2*V(c{nm})}}",
                f"Rg{nm} gd{nm} g{nm} 2",
            ]
        L += [
            f"Bw{nm} w{nm} 0 V={{0.5*(1+tanh((cos(6.283185307*(time*{c.f:.6g}-{centers[nm]})-{ph})-cos(6.283185307*({h:.6g}{dsg})))/{W:.4g}))-0.5}}"
        ]
        if c.switch != "smooth":
            L += [f"Aad{nm} [w{nm}] [dg{nm}] adcb", f"Ada{nm} [dg{nm}] [c{nm}] dacb"]
    if c.switch in ("ideal", "smooth"):
        L[1] = "* ideal switches (no vendor lib)"
        L += [
            f".model SWI SW(VT=2.5 VH=0.5 RON={c.r_on:g} ROFF=1e7)",
            ".model DSIC D(IS=1e-15 N=3 RS=0.02)",
        ]
    L += [
        ".model adcb adc_bridge(in_low=-1e-3 in_high=1e-3)",
        ".model dacb dac_bridge(out_low=0 out_high=5 t_rise=10n t_fall=10n)",
    ]
    # transformer: a1 → ladder P → Lσ/2 inside ladder L_main → m ; Lm m–b1 ; secondary E/F
    # primary: a1 → Vtp (sense, bridge current) → ladder P → m; Lmag m–b1; secondary loop a2 → ladder S → xs → Vts → ms → Es(+v_m) → b2;
    # Fp reflects the secondary current into the primary node m (ideal n = 1: power v_m·i balanced)
    lp, resP = _ladder("P", "a1x", "m", c.ladP, i0 + im0)
    ls, resS = _ladder("S", "a2", "xs", c.ladS, i0)
    L += (
        ["Vtp a1 a1x 0"]
        + lp
        + [
            "Vtm m mm 0",
            f"Lmag mm b1 {c.L_m:.6g} ic={im0:.6g}",
            "Vts xs ms 0",
            "Es ms b2 m b1 1",
            "Fp b1 m Vts 1",
        ]
        + ls
    )  # F delivers what E absorbs
    # controller (mean output current into V2: current through V2 from p2 side)
    if c.dc_loop:  # P loop (no stationary accuracy needed: the model has no real asymmetry). d [periods] widens aH/narrows aL
        Kp = c.L_m / (
            2 * V * c.tau_dc * T
        )  # by d per edge → mean(v_m) = 2·d·V → di_m/dt = −2·V·Kp·i_m/L_m, τ = tau_dc·T
        L += [
            "Fdc 0 imf Vtm 1",
            "Rimf imf 0 1",
            f"Cimf imf 0 {c.tau_dcf * T:.6g}",
            f"Bdc dcor 0 V={{max(-0.02,min(0.02,-{Kp:.6g}*V(imf)))}}",
        ]
    else:
        L += ["Vdc dcor 0 0"]
    L += [
        "Fim 0 iav V2 1",
        "Riav iav 0 1",
        "Ciav iav 0 10u",
        f"Bint 0 xi I={{{c.I_set:.6g}-V(iav)}}",
        f"Cint xi 0 {1 / Ki:.6g} ic=0",  # gain in C (= 1/Ki): a large B gain broke the initial timepoint
        f"Bphi phi 0 V={{max(0.02,min(1.5,{c.phi0:.6g}+V(xi)))}}",
        f".options method=gear maxord=2 reltol={c.reltol:g} abstol=1e-8 vntol=1e-4 gmin=1e-10 rshunt=1e10 itl4=200",
        f".tran 1n {c.n_per * T:.6g} {(c.n_per - c.n_avg) * T:.6g} {T / c.maxstep_div:.4g} uic",
        ".control",
        "set ngbehavior=psa",
        "run",
        f"wrdata {tag}.dat v(a1,b1) v(a2,b2) i(Vtp) i(Vts) v(m,b1) v(phi) v(iav) i(V1) i(V2) "
        + " ".join(f"v({a},{b})" for _, a, b, _ in resP + resS)
        + " "
        + " ".join(f"v({d})" if s == "0" else f"v({d},{s})" for nm, d, s in sw)
        + " "
        + " ".join(f"v(c{nm})" for nm, _, _ in sw)
        + " v(dcor) i(Vtm)",
        "quit",
        ".endc",
        ".end",
    ]
    return "\n".join(L) + "\n", {"resP": resP, "resS": resS, "sw": sw}


def run(c: Case, workdir: Path, tag: str, timeout=3600) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    txt, meta = netlist(c, tag)
    (workdir / f"{tag}.cir").write_text(txt)
    (workdir / ".spiceinit").write_text("set ngbehavior=psa\n")
    dat = workdir / f"{tag}.dat"
    if dat.exists():
        dat.unlink()
    try:
        r = subprocess.run(
            [_ngspice(), "-b", f"{tag}.cir"],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"timeout after {timeout} s (light load: slow partial-ZVS transitions with the vendor model?)",
        }
    (workdir / f"{tag}.log").write_text(r.stdout + r.stderr)
    if not dat.exists() or "too small" in (r.stdout + r.stderr):
        return {"ok": False, "error": (r.stdout + r.stderr)[-400:]}
    A = np.loadtxt(dat)
    t = A[:, 0]
    cols = A[:, 1::2]  # wrdata writes (t, value) pairs
    names = (
        ["v1", "v2", "i1", "i2", "vm", "phi", "iav", "iV1", "iV2"]
        + [x[0] for x in meta["resP"] + meta["resS"]]
        + [f"vds_{nm}" for nm, _, _ in meta["sw"]]
        + [f"c_{nm}" for nm, _, _ in meta["sw"]]
        + ["dcor", "im"]
    )
    D = {n: cols[:, k] for k, n in enumerate(names)}
    span = t[-1] - t[0]
    avg = lambda y: (
        np.trapezoid(y, t) / span if hasattr(np, "trapezoid") else np.trapz(y, t) / span
    )
    P1 = avg(D["v1"] * D["i1"])
    P2 = -avg(D["v2"] * D["i2"])  # P2 > 0: power delivered into the secondary bridge
    Pw = sum(avg(D[nm] ** 2) / R for nm, _, _, R in meta["resP"] + meta["resS"])
    # standard ZVS evaluation (lepy.devices.zvs): command = c_<sw> (0…5 V, 2.5 V = nominal instant), complement = other switch of the leg;
    # guard: vendor 0 (gate delay), smooth 2.5·edge (conductance ≈ 2e-5 of full there; earlier the switch discharges C_oss itself)
    from lepy.devices import zvs as Z

    sws = {
        nm: {
            "vds": D[f"vds_{nm}"],
            "cmd": D[f"c_{nm}"],
            "lo": 0.0,
            "hi": 5.0,
            "compl": nm[:2] + ("L" if nm[2] == "H" else "H"),
        }
        for nm, _, _ in meta["sw"]
    }
    ev = Z.evaluate(
        t, sws, V, guard=2.5 * c.edge if c.switch == "smooth" else 0.0, c_oss=c.c_oss
    )
    zs = Z.summary(ev, duration=span)
    zvs = {nm: w["v_res_max"] for nm, w in zs.get("per_switch", {}).items()}
    P_in = -avg(V * D["iV1"])
    P_out = avg(V * D["iV2"])  # source powers (after the 2 µs ramp)
    return {
        "ok": True,
        "P_in": P_in,
        "P_out": P_out,
        "P1": P1,
        "P2": P2,
        "P_wdg": Pw,
        "P_sw": P_in - P_out - Pw,
        "P_sw_prim": P_in - P1,
        "P_sw_sec": P2 - P_out,
        "I_rms": math.sqrt(avg(D["i1"] ** 2)),
        "phi": float(np.mean(D["phi"])),
        "I_out": float(np.mean(D["iav"])),
        "v_res_max": zs.get("v_res_max", float("nan")),
        "zvs": zvs,
        "zvs_class": zs.get("cls"),
        "zvs_margin_ns": zs.get("margin_min", float("nan")) * 1e9,
        "P_on_cap": zs.get("P_on_cap"),
        "t": t,
        "vm": D["vm"],
        "im_dc": avg(D["im"]),
        "dcor_ns": float(np.mean(D["dcor"])) / c.f * 1e9,
    }
