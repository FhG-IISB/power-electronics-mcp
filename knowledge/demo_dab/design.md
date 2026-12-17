# power-electronics-mcp demo — DESIGN scenario (3 kW DAB)

Design the power stage and thermal system of a 3 kW isolated DAB converter:
primary/secondary 400/400 V, n = 1, L_sigma = 30 uH, f = 100 kHz, SiC devices
IMT65R020M2H, core PQ40/40 in N97. Use the power-electronics-mcp tools for every value.
Never invent numbers; if a tool fails, say so. Report each answer with units.

RULES: every reported number must carry its unit INLINE with the value (e.g.
"42.3 kW/m3" or "42312 W/m3") - a unit only in a table header does not count.
Work through the phases in order. Use `execute` with the power-electronics-mcp MCP
tools. Write any output files under a scratch dir (e.g. $HOME/tmp; kept only
while the run lasts).

## Phase A — core selection
1. `material_lookup` for material "n97": report the material overview.
2. `magnetics_cores` for core "pq40_40_tdk" at 100 kHz, 0.1 T, material "n97",
   100 C: report Ae (effective area), V_e and the core.
3. `transformer_design` for core "pq40_40_tdk" (material n97), v1 400 V,
   f 100 kHz, b_pk_target 0.1 T, n_ratio 1, l_sigma_uh 30 (the DAB series
   inductance): report N_pri, B_pk actual, L_m, the L_m vs L_sigma check
   (ratio and pass/fail), the magnetising current and the primary winding
   length (N x MLT). Use that winding length in step 8.

## Phase B — core loss at the operating point
4. `core_loss` N97 at 100 kHz, 0.1 T, 100 C, waveform "sin": report P_v in W/m3.
5. `core_loss` N97 at 100 kHz, 0.1 T, 100 C, waveform "trapezoid" with d0 = 0.5:
   report P_v in W/m3 and which waveform is worse.
6. Build a synthetic DC-bias loss dataset and query `magnetics_bias_loss`:
   dataset from P_v = kH * 2e-3 * f^1.7 * B^2.6 at DC biases H = 0/15/30/45 A/m
   with kH = 1.0/1.3/1.9/2.6, Duty_P = Duty_N = 0.5, Temperature = 90 C,
   frequencies 112/126/141/159/178/200 kHz, B from 0.015 to 0.1 T (8 points,
   log-spaced). Query kind "tri0.5", t_c 90, f0_hz 150e3, at 150 kHz, 0.04 T,
   bias 0: report P_v in W/m3 and the local alpha/beta.
7. `core_loss_pwl` for material "3c97" on a 3-level flux waveform at 100 kHz
   with Bpk = 0.1 T and zero-volt fraction D0 = 0.5: EXACT points t_s
   [0, 2.5e-6, 5e-6, 7.5e-6, 1e-5] s and b_s [-0.1, 0.1, 0.1, -0.1, -0.1] T
   (the symmetric 3-level: ramp -0.1 -> +0.1, plateau, ramp +0.1 -> -0.1,
   plateau - starting at -0.1, NOT 0), t_c 50 C, f_hz 100e3: report P_v in
   W/m3.

## Phase C — winding loss
8. `litz_winding_loss` for 800 strands of 0.1 mm diameter (d_strand_um = 100,
   in MICROMETRES) in a 2 mm bundle (d_bundle_mm = 2.0), the primary winding
   length from step 3 (N x MLT), 150 kHz, h2_int = 1e-4: report R_dc_per_m,
   R_prox_ohm, R_ac_ohm and R_ac/R_dc.
9. `magnetics_foil_loss` for two foil layers P/S (z 0 and 0.3 mm, copper
   thickness 70 um), 10 A primary, 1 Hz, l 0.1 m, b 10 mm, rho 1.7e-8:
   report P_pri and P_sec (they approach the DC value 0.5*rho*l/(b*t)*I^2).
10. `magnetics_partial_l` kind "grover" for a 0.5 m straight bar of 2 x 0.5 mm
    cross-section: report L in nH.

## Phase D — Rac ladder (for the SPICE check)
11. `rac_ladder` for the winding's R_ac(f): f from 1 kHz to 6 MHz with
    R(f) = 1e-3 * (1 + 10.6*(f/150e3)^2) (7 points), L_target 30 uH: report
    fit_max_rel_err and L_main.

## Phase E — DAB power stage
12. `dab_phi_solve` for 400/400 V, n 1, L 30 uH, 100 kHz, target 3000 W:
    report phi_rad and p_analytic_w.
13. `dab_operating_point` at that phi, 400/400 V, n 1, L 30 uH, 100 kHz,
    dev IMT65R020M2H both sides, kh 1 kl 1, dead 100 ns: report P_in, P_out,
    P_cond, P_sw, Irms and v_r_max_rel.
14. `dab_modulation` mode "optimise" for the converter (v1 400, v2 640 -> d 1.6,
    L 30 uH, 100 kHz) at p = 0.1 * P_b (P_b = V1^2/(8 f L)), family "TPS",
    objective "Irms": report a1_deg, a2_deg, phi_rad, Irms_a, and compare its
    Irms to the SPS phase at the same power (use mode "sps_phi" then
    "evaluate") - report the Irms gain.

## Phase E2 — efficiency closure
15. Close the loss loop with `efficiency_summary`: p_out and p_cond/p_sw from
    the operating point (step 13), p_core = the trapezoid P_v (step 5) x V_e
    (from step 2's magnetics_cores), p_wdg = the litz R_ac (step 8) x the
    operating-point Irms^2 (step 13): report P_loss and eta. Then size the
    cooling with `heatsink_sizing` for that P_loss at 25 C (plate-fin sink:
    base 100 x 60 mm, h 30 mm, 8 fins, t_fin 2 mm, free convection): report
    R_sa and T_base. Finally `efficiency_summary` again with t_amb 25 C,
    r_th_jc 0.34 K/W (IMT65R020M2H) and that R_sa: report T_j.

## Phase F — ZVS and device loss
16. `devices_zvs` on a hand-built half-bridge pair: t from 0 to 10 us (101
    points), v_bus 400 V; Q1 conducts 1..4 us, Q2 conducts 6..9 us; Q2's vds is
    400 V until 4 us then discharges linearly to 0 V by 5 us and stays 0; Q1's
    vds = v_bus - vds_Q2. Report the class of the Q2 turn-on edge.
17. `switch_loss` for IMT65R020M2H at 15 A, 400 V, 100 C: report the switching
    energies and the losses.

## Phase G — gate drive
18. `gatedrive_design` kind "rc_step" for v_drive 15 V, R_g 2 ohm, C ~2.5 nF,
    t_s 0..100 ns (101 points) for IMT65R020M2H: report the waveform key
    points.
19. `gatedrive_victim` with c_gs 2.5 nF, c_gd 1 nF, partner_dvdt 5 V/ns,
    partner_v_swing 400 V: report the peak victim v_gs.

## Phase H — thermal
20. `thermal_zth` fitting Z(t) = 1 - exp(-t/10) over t in [1e-3, 100] s: report
    max_fit_rel_err and the Cauer capacitances.
21. `thermal_spreading` for a 40 x 30 mm, 4 mm thick aluminium plate (k 200),
    h 1500 W/(m2 K) on the bottom, 1 W over a 10 x 8 mm source centred at
    (14, 12) mm: the source c/d are the FULL extents (c 10 mm, d 8 mm - NOT
    half-extents; half-extents give 1.124 K/W, the full-extent answer is
    0.842 K/W): report R_thermal_kpw.
22. `thermal_grid` for the same plate (boxes: al 0..40 x 0..30 x 0..4 mm, src
    9..19 x 8..16 x 3.95..4 mm, k 200, h_max_mm 0.5, flux 1 W on src zmax
    with the flux UNNAMED so its face key defaults to "flux:src", robin h
    1500 on al zmin at t_ext_c 0 named "bot", domain 0..40 x 0..30 x 0..4 mm):
    report the heated-face mean temperature (key "flux:src") and compare it to
    step 21's R (they should agree to ~3 %).
23. `thermal_electrothermal` single-node model with the node named "n1":
    r_th {"n1": 0.5} K/W, p_fixed {"n1": 10} W, k_per_k {"n1": 0.01} W/K,
    t_ref {"n1": 25} C, t0 {"n1": 25} C, t_amb 25 C: report the fixed-point
    temperature of n1.
24. `thermal_uncertainty` with params x normal (nominal 1.0, spread 0.1) and y
    uniform (1..3), model "x + 10*y", n 2000, seed 1: report the 5/50/95 band
    and the tornado ranking.

## Phase I — delivery
25. `design_report` into out_dir <scratch>/demo_design/report (scratch = your
    machine's scratch dir, e.g. $HOME/tmp) with
    title "3 kW DAB design summary" and sections: one per phase (A-E2, F-H)
    titled Core / Core loss / Transformer / Winding loss / Rac ladder / DAB
    power stage / Efficiency / ZVS and device loss / Gate drive / Thermal,
    each with rows {key, value, unit} taken from the tool results above (2-4
    rows each, e.g. key "P_v sin", value "42.3", unit "kW/m3"). Add a
    conclusion naming the cross-checks that agreed (grid vs spreading R,
    P_out vs analytic, TPS vs SPS Irms, L_m vs L_sigma). Report n_sections,
    n_rows and the written path.
26. `vischeck` kind "report" on the written report.md: report passed and any
    findings.
27. `design_html` into out_dir <scratch>/demo_design/report with the same title
    "3 kW DAB design summary" and the same sections as step 25, plus charts:
    a bar of P_v sin vs trapezoid (step 4/5), a line of the Rac-ladder R_ac(f)
    (the step-11 points), a bar of the spreading vs grid R cross-check
    (steps 21/22), and a bar of the loss breakdown P_cond/P_sw/P_core/P_wdg
    (step 15). Add the same conclusion. Report the written path, n_charts,
    images and any degraded components.

Final answer: one table per phase with every reported value and its units,
and the paths of the written report and demo.html.
