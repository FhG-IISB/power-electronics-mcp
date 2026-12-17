# power-electronics-mcp demo — VERIFY scenario (3 kW DAB)

Verify the 3 kW DAB converter design (400/400 V, n = 1, L_sigma = 30 uH,
100 kHz, SiC IMT65R020M2H, PQ40/40 N97) with field solvers, SPICE, layout
checks and the delivery tools. Use the power-electronics-mcp tools for every value.
Never invent numbers; if a tool fails, say so. Report each answer with units.
Write any output files under a scratch dir (e.g. $HOME/tmp; kept only while
the run lasts). Use the shell ONLY for a step that explicitly says so; every
other value and file comes from a power-electronics-mcp tool.

## Phase A — field solvers and parasitics
1. `elmer_magnetics` axisym for core "pq40_40_tdk", mu_r 1500, the DESIGNED
   primary winding: the 5 r-z meridian disks around r 12..16 mm at z 6 mm
   (radius 0.2 mm, metres) are ONE winding region carrying the designed
   N = 53 turns at 1 A - pass cases {"sc": {"p": 53.0}} (the case value is the
   winding's total amp-turns). out_dir <scratch>/demo_verify/elmer (persists
   the run for the field render). The tool reports L_H = 2W/(N*I)^2, i.e. the
   PER-TURN^2 inductance (A_L): report it as A_L in uH/turn^2, the stored
   energy W, and the total magnetising inductance L_m = A_L * N^2. Cross-check
   A_L against the datasheet value 4500 nH/turn^2 (they should agree to ~10 %)
   and L_m against the design value N^2 * A_L = 12.6 mH - both must be far
   above L_sigma = 30 uH.
2. `fasthenry_parasitics` for a simple commutation loop: sigma 5.8e7 S/m
   (copper), frequencies [100e3], two straight segments (n1 p1, n2 p2; and
   n2 p2, n3 p3) forming a 10 mm x 5 mm loop, w 1 mm, h 35 um, nodes at the
   corners (metres), port (p1, p3): report R_ohm and L_H.
3. `peec_parasitics` for a straight copper bar (magnetostatic PEEC): a
   10 mm long, 1 x 1 mm cross-section bar (box x0 0, x1 1e-3, y0 0, y1 1e-3,
   z0 0, z1 10e-3, sigma 5.8e7), f 1 kHz, h_mm 0.25, port_axis "z", port_gap
   = a mid-slot across the cross-section leaving a 0.5 mm bridge (name "gap",
   x0 0, x1 1e-3, y0 0, y1 0.5e-3, z0 4.7e-3, z1 5.3e-3, sigma 0): report R
   and L (R should track the DC resistance l/(sigma*w*t) = 1.72e-4 ohm and L
   should be a few nH).
4. `fastcap_capacitance` for two parallel plates 10 x 10 mm at 1 mm in air:
   report C (compare to the analytic parallel-plate value eps0*A/d).
5. `capacitance_reference` kind "love_disks" for two coaxial disks of radius
   10 mm at 1 mm (n 400): report C in F.

## Phase B — SPICE verification
6. `rac_ladder` for R_ac(f) = 1e-3*(1 + 10.6*(f/150e3)^2) over f 1 kHz..6 MHz,
   L_target 30 uH: report fit_max_rel_err. Then `ngspice_dab_sps` at 400/400 V,
   n 1, 100 kHz, L 30 uH, p_nom 3000 W (the DESIGN point) WITH the Rac ladder
   (pass the fitted R/L): report P_out, winding_model and P_wdg.

## Phase C — thermal FEM
7. `elmer_thermal` for a 20 x 20 x 1 mm copper block (k 385 W/(m K)), a top
   face flux of 2500 W/m2 on "zmax:cu", a bottom robin h 50 W/(m2 K) at
   0 C on "zmin:cu", probe at (10, 10, 0.5) mm: report the probe temperature
   in C (steady state q/h = 50 K, copper drop ~0.007 K).

## Phase D — layout and compliance
8. `layout_drc` for a small board: parts a (2..7, 2..5, 0..1 mm) and b
   (9..14, 2..5, 0..1 mm) on a 20 x 10 mm board, clearance 0.5 mm: report
   passed and any violations (the parts are 2 mm apart and inside the edges,
   so the layout must pass).
9. `layout_creepage` mode "ipc2221" for a peak voltage of 600 V: report
   min_spacing_mm.
10. `kicad_planar_winding` for a planar winding (12 turns, inner radius 3 mm,
    outer 8 mm, conductor width 0.4 mm, 1.6 mm FR4): write to an out_dir under
    <scratch> and report the DRC result.
## Phase E — datasheet digitising
11. `datasheet_curves` on the COMMITTED demo asset at
    <repo>/knowledge/demo_dab/assets/curve.svg (a small stroke plot: a path element
    `<path d="M10,200 L100,110 L190,20" fill="none" stroke="black"
    stroke-width="2"/>` in a 200x220 viewBox; <repo> = the power-electronics-mcp
    checkout root, resolve its absolute path from your cwd). Do NOT create
    your own SVG and do NOT use the shell for this step. Report the digitised
    stroke points (expect three points).

## Phase F — delivery
12. `viz_report` with rows of the key design values (phase, quantity, value,
    unit) and columns [phase, quantity, value, unit], title "3 kW DAB design
    summary", writing to an out_dir under <scratch>: report
    n_rows and the written file.
13. `design_report` into <scratch>/demo_verify/report (scratch = your
    machine's scratch dir, e.g. $HOME/tmp) with title
    "3 kW DAB verification summary" and sections: Field solvers and parasitics
    (L elmer, R/L fasthenry, R/L peec, C fastcap, C love_disks), SPICE
    verification (fit_max_rel_err, P_out, P_wdg), Thermal FEM (probe T),
    Layout and compliance (DRC passed, creepage min_spacing_mm, kicad DRC),
    each with rows {key, value, unit} taken from the tool results (values with
    units, e.g. key "L", value "4.45", unit "uH"). Add a conclusion naming the
    cross-checks that agreed (elmer A_L vs datasheet A_L and L_m vs the design
    L_m, peec R vs DC resistance, ngspice P_out vs p_nom) and noting that the
    fasthenry/peec/fastcap/planar-winding steps are tool SANITY checks on toy
    geometries, not verification of the converter design. design_report writes
    report.md itself - do NOT create report.md with the shell. Then `vischeck`
    kind "report" on the written report.md: report passed and any findings.
14. `design_html` into <scratch>/demo_verify/report with the same title and
    sections as step 13, plus charts: a bar of peec R vs the DC resistance
    (step 3), a bar of ngspice P_out vs p_nom (step 6), and a line of the
    Rac-ladder R_ac(f) (the step-6 points). pcb_path = the
    planar_winding.kicad_pcb from step 10; field_dirs = [<scratch>/
    demo_verify/elmer] (the elmer run from step 1). Report the written path,
    n_charts, images and any degraded components.

Final answer: one table per phase with every reported value and its units,
and the paths of the files written.
