# pe-design-mcp demo — 3 kW DAB: design and verification

Design and verify a 3 kW isolated DAB converter in one run:
primary/secondary 400/400 V, n = 1, L_sigma = 30 uH, f = 100 kHz, SiC devices
IMT65R020M2H, core PQ40/40 in N97. Use the pe-design-mcp tools for every value.
Never invent numbers; if a tool fails, say so. Report each answer with units.

RULES: every reported number must carry its unit INLINE with the value (e.g.
"42.3 kW/m3" or "42312 W/m3") - a unit only in a table header does not count.
Work through the steps in order. Use `execute` with the pe-design-mcp MCP
tools. Write any output files under a scratch dir (e.g. $HOME/tmp; kept only
while the run lasts). Use the shell ONLY for a step that explicitly says so;
every other value and file comes from a pe-design-mcp tool.

Part 1 is the DESIGN (core, losses, power stage, gate drive, thermal);
Part 2 is the VERIFICATION (field solvers, SPICE, layout, delivery). The run
ends with ONE demo.html dashboard that shows BOTH parts - every table, the
charts, the PCB render and the |B| field render.

## Part 1 — Design

### Phase A — core selection
1. `material_lookup` for material "n97": report the material overview.
2. `magnetics_cores` for core "pq40_40_tdk" at 100 kHz, 0.1 T, material "n97",
   100 C: report Ae (effective area) and the core.

### Phase B — core loss at the operating point
3. `core_loss` N97 at 100 kHz, 0.1 T, 100 C, waveform "sin": report P_v in W/m3.
4. `core_loss` N97 at 100 kHz, 0.1 T, 100 C, waveform "trapezoid" with d0 = 0.5:
   report P_v in W/m3 and which waveform is worse.
5. Build a synthetic DC-bias loss dataset and query `magnetics_bias_loss`:
   dataset from P_v = kH * 2e-3 * f^1.7 * B^2.6 at DC biases H = 0/15/30/45 A/m
   with kH = 1.0/1.3/1.9/2.6, Duty_P = Duty_N = 0.5, Temperature = 90 C,
   frequencies 112/126/141/159/178/200 kHz, B from 0.015 to 0.1 T (8 points,
   log-spaced). Query kind "tri0.5", t_c 90, f0_hz 150e3, at 150 kHz, 0.04 T,
   bias 0: report P_v in W/m3 and the local alpha/beta.
6. `core_loss_pwl` for material "3c97" on a 3-level flux waveform at 100 kHz
   with Bpk = 0.1 T and zero-volt fraction D0 = 0.5: EXACT points t_s
   [0, 2.5e-6, 5e-6, 7.5e-6, 1e-5] s and b_s [-0.1, 0.1, 0.1, -0.1, -0.1] T
   (the symmetric 3-level: ramp -0.1 -> +0.1, plateau, ramp +0.1 -> -0.1,
   plateau - starting at -0.1, NOT 0), t_c 50 C, f_hz 100e3: report P_v in
   W/m3.

### Phase C — winding loss
7. `litz_winding_loss` for 800 strands of 0.1 mm diameter (d_strand_um = 100,
   in MICROMETRES) in a 2 mm bundle, 2 m winding length, 150 kHz, h2_int =
   1e-4: report R_dc_per_m, R_prox_ohm, R_ac_ohm and R_ac/R_dc.
8. `magnetics_foil_loss` for two foil layers P/S (z 0 and 0.3 mm, copper
   thickness 70 um), 10 A primary, 1 Hz, l 0.1 m, b 10 mm, rho 1.7e-8:
   report P_pri and P_sec (they approach the DC value 0.5*rho*l/(b*t)*I^2).
9. `magnetics_partial_l` kind "grover" for a 0.5 m straight bar of 2 x 0.5 mm
   cross-section: report L in nH.

### Phase D — Rac ladder (for the SPICE check)
10. `rac_ladder` for the winding's R_ac(f): f from 1 kHz to 6 MHz with
    R(f) = 1e-3 * (1 + 10.6*(f/150e3)^2) (7 points), L_target 30 uH: report
    fit_max_rel_err and L_main.

### Phase E — DAB power stage
11. `dab_phi_solve` for 400/400 V, n 1, L 30 uH, 100 kHz, target 3000 W:
    report phi_rad and p_analytic_w.
12. `dab_operating_point` at that phi, 400/400 V, n 1, L 30 uH, 100 kHz,
    dev IMT65R020M2H both sides, kh 1 kl 1, dead 100 ns: report P_in, P_out,
    P_cond, P_sw and v_r_max_rel.
13. `dab_modulation` mode "optimise" for the converter (v1 400, v2 640 -> d 1.6,
    L 30 uH, 100 kHz) at p = 0.1 * P_b (P_b = V1^2/(8 f L)), family "TPS",
    objective "Irms": report a1_deg, a2_deg, phi_rad, Irms_a, and compare its
    Irms to the SPS phase at the same power (use mode "sps_phi" then
    "evaluate") - report the Irms gain.

### Phase F — ZVS and device loss
14. `devices_zvs` on a hand-built half-bridge pair: t from 0 to 10 us (101
    points), v_bus 400 V; Q1 conducts 1..4 us, Q2 conducts 6..9 us; Q2's vds is
    400 V until 4 us then discharges linearly to 0 V by 5 us and stays 0; Q1's
    vds = v_bus - vds_Q2. Report the class of the Q2 turn-on edge.
15. `switch_loss` for IMT65R020M2H at 15 A, 400 V, 100 C: report the switching
    energies and the losses.

### Phase G — gate drive
16. `gatedrive_design` kind "rc_step" for v_drive 15 V, R_g 2 ohm, C ~2.5 nF,
    t_s 0..100 ns (101 points) for IMT65R020M2H: report the waveform key
    points.
17. `gatedrive_victim` with c_gs 2.5 nF, c_gd 1 nF, partner_dvdt 5 V/ns,
    partner_v_swing 400 V: report the peak victim v_gs.

### Phase H — thermal
18. `thermal_zth` fitting Z(t) = 1 - exp(-t/10) over t in [1e-3, 100] s: report
    max_fit_rel_err and the Cauer capacitances.
19. `thermal_spreading` for a 40 x 30 mm, 4 mm thick aluminium plate (k 200),
    h 1500 W/(m2 K) on the bottom, 1 W over a 10 x 8 mm source centred at
    (14, 12) mm: the source c/d are the FULL extents (c 10 mm, d 8 mm - NOT
    half-extents; half-extents give 1.124 K/W, the full-extent answer is
    0.842 K/W): report R_thermal_kpw.
20. `thermal_grid` for the same plate (boxes: al 0..40 x 0..30 x 0..4 mm, src
    9..19 x 8..16 x 3.95..4 mm, k 200, h_max_mm 0.5, flux 1 W on src zmax
    with the flux UNNAMED so its face key defaults to "flux:src", robin h
    1500 on al zmin at t_ext_c 0 named "bot", domain 0..40 x 0..30 x 0..4 mm):
    report the heated-face mean temperature (key "flux:src") and compare it to
    step 19's R (they should agree to ~3 %).
21. `thermal_electrothermal` single-node model with the node named "n1":
    r_th {"n1": 0.5} K/W, p_fixed {"n1": 10} W, k_per_k {"n1": 0.01} W/K,
    t_ref {"n1": 25} C, t0 {"n1": 25} C, t_amb 25 C: report the fixed-point
    temperature of n1.
22. `thermal_uncertainty` with params x normal (nominal 1.0, spread 0.1) and y
    uniform (1..3), model "x + 10*y", n 2000, seed 1: report the 5/50/95 band
    and the tornado ranking.

### Phase I — design report
23. `design_report` into out_dir <scratch>/demo_design/report (scratch = your
    machine's scratch dir, e.g. $HOME/tmp) with
    title "3 kW DAB design summary" and sections: one per phase (A-H) titled
    Core / Core loss / Winding loss / Rac ladder / DAB power stage / ZVS and
    device loss / Gate drive / Thermal, each with rows {key, value, unit} taken
    from the tool results above (2-4 rows each, e.g. key "P_v sin",
    value "42.3", unit "kW/m3"). Add a conclusion naming the cross-checks that
    agreed (grid vs spreading R, P_out vs analytic, TPS vs SPS Irms). Report
    n_sections, n_rows and the written path.
24. `vischeck` kind "report" on the written report.md: report passed and any
    findings.

## Part 2 — Verification

### Phase A — field solvers and parasitics
25. `elmer_magnetics` axisym for core "pq40_40_tdk", mu_r 1500, one 5-turn
    winding passed as `conductors` = r-z meridian disks around r 12..16 mm at
    z 6 mm (radius 0.2 mm, metres), cases {"sc": {"p": 1.0}}, axisym True,
    out_dir <scratch>/demo_verify/elmer (persists the run for the field
    render): report L = 2W/I^2 in uH.
26. `fasthenry_parasitics` for a simple commutation loop: sigma 5.8e7 S/m
    (copper), frequencies [100e3], two straight segments (n1 p1, n2 p2; and
    n2 p2, n3 p3) forming a 10 mm x 5 mm loop, w 1 mm, h 35 um, nodes at the
    corners (metres), port (p1, p3): report R_ohm and L_H.
27. `peec_parasitics` for a straight copper bar (magnetostatic PEEC): a
    10 mm long, 1 x 1 mm cross-section bar (box x0 0, x1 1e-3, y0 0, y1 1e-3,
    z0 0, z1 10e-3, sigma 5.8e7), f 1 kHz, h_mm 0.25, port_axis "z", port_gap
    = a mid-slot across the cross-section leaving a 0.5 mm bridge (name "gap",
    x0 0, x1 1e-3, y0 0, y1 0.5e-3, z0 4.7e-3, z1 5.3e-3, sigma 0): report R
    and L (R should track the DC resistance l/(sigma*w*t) = 1.72e-4 ohm and L
    should be a few nH).
28. `fastcap_capacitance` for two parallel plates 10 x 10 mm at 1 mm in air:
    report C (compare to the analytic parallel-plate value eps0*A/d).
29. `capacitance_reference` kind "love_disks" for two coaxial disks of radius
    10 mm at 1 mm (n 400): report C in F.

### Phase B — SPICE verification
30. `rac_ladder` for R_ac(f) = 1e-3*(1 + 10.6*(f/150e3)^2) over f 1 kHz..6 MHz,
    L_target 30 uH: report fit_max_rel_err. Then `ngspice_dab_sps` at 400/400 V,
    n 1, 100 kHz, L 30 uH, p_nom 2000 W WITH the Rac ladder (pass the fitted
    R/L): report P_out, winding_model and P_wdg.

### Phase C — thermal FEM
31. `elmer_thermal` for a 20 x 20 x 1 mm copper block (k 385 W/(m K)), a top
    face flux of 2500 W/m2 on "zmax:cu", a bottom robin h 50 W/(m2 K) at
    0 C on "zmin:cu", probe at (10, 10, 0.5) mm: report the probe temperature
    in C (steady state q/h = 50 K, copper drop ~0.007 K).

### Phase D — layout and compliance
32. `layout_drc` for a small board: parts a (2..7, 2..5, 0..1 mm) and b
    (9..14, 2..5, 0..1 mm) on a 20 x 10 mm board, clearance 0.5 mm: report
    passed and any violations (the parts are 2 mm apart and inside the edges,
    so the layout must pass).
33. `layout_creepage` mode "ipc2221" for a peak voltage of 600 V: report
    min_spacing_mm.
34. `kicad_planar_winding` for a planar winding (12 turns, inner radius 3 mm,
    outer 8 mm, conductor width 0.4 mm, 1.6 mm FR4): write to an out_dir under
    <scratch> and report the DRC result.

### Phase E — datasheet digitising
35. `datasheet_curves` on the COMMITTED demo asset at
    <repo>/scripts/demo/assets/curve.svg (a small stroke plot: a path element
    `<path d="M10,200 L100,110 L190,20" fill="none" stroke="black"
    stroke-width="2"/>` in a 200x220 viewBox; <repo> = the pe-design-mcp
    checkout root, resolve its absolute path from your cwd). Do NOT create
    your own SVG and do NOT use the shell for this step. Report the digitised
    stroke points (expect three points).

### Phase F — verification report and final dashboard
36. `viz_report` with rows of the key design values (phase, quantity, value,
    unit) and columns [phase, quantity, value, unit], title "3 kW DAB design
    summary", writing to an out_dir under <scratch>: report
    n_rows and the written file.
37. `design_report` into <scratch>/demo_verify/report (scratch = your
    machine's scratch dir, e.g. $HOME/tmp) with title
    "3 kW DAB verification summary" and sections: Field solvers and parasitics
    (L elmer, R/L fasthenry, R/L peec, C fastcap, C love_disks), SPICE
    verification (fit_max_rel_err, P_out, P_wdg), Thermal FEM (probe T),
    Layout and compliance (DRC passed, creepage min_spacing_mm, kicad DRC),
    each with rows {key, value, unit} taken from the tool results (values with
    units, e.g. key "L", value "4.45", unit "uH"). Add a conclusion naming the
    cross-checks that agreed (elmer L vs analytic, peec R vs DC resistance,
    ngspice P_out vs p_nom). design_report writes report.md itself - do NOT
    create report.md with the shell. Then `vischeck` kind "report" on the
    written report.md: report passed and any findings.
38. `design_html` into <scratch>/demo_verify/report with title
    "3 kW DAB design & verification summary" and sections: the DESIGN sections
    from step 23 followed by the VERIFICATION sections from step 37 (one
    section per phase, all of them). charts: a bar of P_v sin vs trapezoid
    (step 3/4), a line of the Rac-ladder R_ac(f) (the step-10 points), a bar
    of the spreading vs grid R cross-check (steps 19/20), a bar of peec R vs
    the DC resistance (step 27), and a bar of ngspice P_out vs p_nom
    (step 30). pcb_path = the planar_winding.kicad_pcb from step 34;
    field_dirs = [<scratch>/demo_verify/elmer] (the elmer run from step 25).
    Add a conclusion naming the cross-checks that agreed. Report the written
    path, n_sections, n_charts, images and any degraded components.

Final answer: one table per phase (Part 1 and Part 2) with every reported
value and its units, and the paths of the files written (both report.md
files, the single demo.html, the kicad pcb and the LE-Atlas bundle).
