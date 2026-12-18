"""Canonical MCP tool descriptions.

Single source of truth for what every tool does, harvested from the
domain tool wrappers in engine/<domain>/tools.py. server.py attaches
these to the MCP tool schema; tests/test_tools.py asserts the registry
cannot drift from ALL_TOOLS. The wrappers keep their docstrings as code
docs - this file is the MCP-surface description of record.
"""

TOOL_DESCRIPTIONS: dict[str, str] = {
    "capacitance_reference": (
        "Analytic capacitance references via power_electronics_mcp.modules.layout.capref ."
        ""
        "    kind 'sphere' (a_m), 'coated_sphere' (a_m, b_m, eps_r), 'love_disks' (r_m, d_m, n - Love"
        "    integral, n >= ~40/kappa with kappa = d/R ENFORCED, unresolvable geometries rejected),"
        "    'layered_plate' (area_m2, layers [{t_m, eps_r}] - exact series EPS0*A/sum(t/e)). Values"
        "    in F (SI); analytic references for fastcap_capacitance / elmer electrostatics."
    ),
    "core_loss": (
        "Ferrite core specific loss P_v [W/m3] at f, B_peak, T."
        ""
        "    waveform 'sin' uses the datasheet P_V(f) curves (CurveModel) when available, else the band Steinmetz fit;"
        "    waveform 'trapezoid' is for DAB-style three-level flux and needs d0 (zero-volt fraction of the period)."
        "    Model choice is decided inside the tool and reported in 'fit' ('curve' | 'band' | 'local-steinmetz')."
        ""
        "    Verified at 100 kHz / 0.1 T / 100 C (2026-12 pilot): N97 sin 42.3 kW/m3, N97 trap(D0=0.5) 58.2, 3C97 sin 54.7."
        "    N97 beats 3C97 on both waveforms (-23 % sin, -17 % trap); the trapezoid penalises both (trap/sin ~1.38 N97)."
        ""
        "    Known limits :"
        "    - Band/curve fits carry a ~20 % interpolation reserve between datasheet frequencies; above the highest"
        "      datasheet frequency it is extrapolation (risk). Valid f/B ranges differ per material."
        "    - The trapezoid branch evaluates local alpha at f_eq = f/(1-d0) - this is required; evaluating at the data"
        "      boundary underestimates alpha ~2x and can flip material rankings."
        "    - No DC bias, no saturation: loss density only."
    ),
    "core_loss_pwl": (
        "iGSE core loss from an arbitrary piecewise-linear flux waveform via power_electronics_mcp.modules.magnetics.coreloss ."
        ""
        "    material: KB material fitted to a Steinmetz model; t_s/b_s: one period of the flux"
        "    waveform (s / T, strictly increasing t, signed B - peak is max|B|); f_hz optional"
        "    (default from the period). Returns P_v (W/m3) and the fitted model parameters (k, alpha,"
        "    beta, ct, ki) plus the valid f/B/T ranges - queries outside them raise (never silent"
        "    extrapolation). The iGSE reduces to the Steinmetz value on a sine and to the closed-form"
        "    3-level value on a trapezoid flux (standard identities, verified in tests)."
    ),
    "dab_design_space": (
        "DAB design-space exploration via power_electronics_mcp.modules.circuit.dab.design (L1Table + best_per_family."
        ""
        "    design: the reference-design dict - keys n, L, f (SI), core {material, ref}, winding,"
        "    dev_hv/dev_lv (device names with a KB swloss LUT), kh, kl, Tj, P_nom. l1_table: path to a"
        "    level-1 sweep .npz (keys d, p_rel, fam, a1, a2, phi, ok) - caller-supplied; an empty"
        "    neighborhood falls back to SPS (best_per_family's own fallback, reported per family)."
        "    points: [{v1_v, v2_v, p_w}] operating points. Returns per point the family optima"
        "    (a1/a2/phi rad, P_loss, P_out, hard/partial-ZVS edge counts, Irms/Ipk) and d/p_rel;"
        "    infeasible points (p_rel >= 0.995) are marked, not failed. Every value validated before any"
        "    solver call; a bad L1 path, design or point raises."
    ),
    "dab_l1_table": (
        "Build the level-1 DAB modulation sweep (L1 table) as an .npz for dab_design_space."
        ""
        "    design: reference-design dict (needs n, L, f, V1, and V2 or V2_range; V1_range optional -"
        "    the d grid spans n*V2/V1 over the ranges). Runs the ideal level-1 optimiser (power_electronics_mcp.modules.circuit.dab."
        "    modulation.optimise, no losses) over a d x p_rel grid for each family/objective and writes"
        "    the combined npz (keys d, p_rel, fam, a1, a2, phi, ok) into the caller-supplied out_dir"
        "    (absolute, OUTSIDE the knowledge base - refused otherwise). Feeds dab_design_space's"
        "    l1_table argument; a real table unlocks the non-SPS families (an all-infeasible sweep"
        "    raises, never writes a stub). This is a BATCH build (about a minute for the default grid;"
        "    polish=False solves the angle grid without the SLSQP polish - the table is a candidate"
        "    source and best_per_family re-evaluates each candidate with the full loss model, so the"
        "    grid-quantised angles are acceptable; pass polish=True / step_deg < 2 for a finer table)."
    ),
    "dab_modulation": (
        "Level-1 DAB modulation analysis via power_electronics_mcp.modules.circuit.dab.modulation ."
        ""
        "    Converter point (v1_v, v2_v, n, l_uh, f_hz); normalised d = n*V2/V1, P_b = V1^2/(8 f L),"
        "    I_b = V1/(8 f L). mode 'evaluate': a1_deg/a2_deg (deg)/phi_rad (scalars or broadcastable"
        "    lists) -> P_w, P2_w, Irms_a, Ipk_a, backflow, DC-side and capacitor rms and per-edge ZVS"
        "    switching currents in ACTUAL side units (secondary-side quantities x n), dlam_wb, core_idx"
        "    (zvs_n/zvs_all/zvs_min_a against a physical q_a; waveforms with full). mode 'harmonics':"
        "    odd current harmonics h and i_h_a. mode 'sps_phi': p_target_w > 0 -> SPS phase (lower"
        "    branch; raises beyond d*P_b). mode 'optimise': p_target_w > 0, family (SPS/EPS1/EPS2/DPS/"
        "    TPS), objective (Irms/Ipk/back/back1/back2/Iin_rms/Iout_rms/Icin_rms/Icout/zvs) ->"
        "    optimised angles + metrics at the target power (multi-start grid + SLSQP polish)."
    ),
    "dab_operating_point": (
        "DAB operating point via power_electronics_mcp.modules.circuit.dab.cycle_vec: P_in/out, Irms, Ipk, conduction + LUT switching losses, per-edge ZVS residuals."
        ""
        "    v_r_max_rel is the largest per-edge residual voltage relative to the leg voltage; ZVS holds when it is"
        "    small (verified boundary: <= ~0.05, i.e. 5 % residual). n_hard / n_partial count hard / partial-ZVS edges."
        ""
        "    Accuracy :"
        "    - cycle_vec is validated +/-10 % vs SPICE (P and I_rms); vs the ideal analytic waveform it deviates"
        "      1.1-3.1 % at ZVS points because dead time is included - budget comparisons to >= 5 %."
        "    - No magnetising branch and no core loss: add those separately for full-loss totals."
        "    - The dead-band trap: when the phase shift is comparable to dead + t_off + t_on (e.g. phi < ~4.5 deg at"
        "      100 kHz / 100 ns dead), P_out pins at a floor independent of phi and single-edge ZVS analysis is"
        "      invalid - use this periodic model in that region."
        "    - ZVS load limit (400 V/48 V SPS): HV loses ZVS far above LV; LV keeps ZVS to ~1/4 of the HV boundary load."
    ),
    "dab_phi_solve": (
        "Inverse DAB design: phase shift phi needed for a target power (analytic waveform model)."
        ""
        "    Uses power_electronics_mcp.modules.circuit.dab.analytic.solve_phi (bracketed on the unimodal P(phi) curve of the piecewise-linear"
        "    waveform model, which includes the inner angles alpha1/alpha2). The reported p_analytic_w is the power"
        "    of that same waveform at the solved phi - consistent with the solver, not the ideal SPS closed form."
        "    The model ignores dead time, R and losses - expect +-3 % deviation vs the loss-inclusive cycle_vec"
        "    model (budget >= 5 % when dead time is a large fraction of the phase shift). If the target power is"
        "    above the converter maximum for this L, the tool returns an error ('not reachable'). Use"
        "    dab_operating_point when you need losses, Irms or the ZVS check."
    ),
    "datasheet_curves": (
        "Digitise curves from a datasheet SVG via power_electronics_mcp.modules.datasheet.svgcurves ."
        ""
        "    svg_path: the caller's .svg file (strokes with fill=none + stroke-width are read). Returns"
        "    the digitised strokes (points in page coords) + attributes, ready to map to physical axes"
        "    (log_axis on f, linear on B) and feed core_loss curve data."
    ),
    "design_html": (
        "Write ONE self-contained interactive demo.html into out_dir (write-gated)."
        ""
        "    sections: [{heading, rows: [{key, value, unit}]}] - the per-phase value tables (same shape"
        "    as design_report). charts: [{kind 'line'|'bar'|'scatter', title, x, y, x_label?, y_label?}]"
        "    rendered to inline PNGs. pcb_path: a .kicad_pcb rendered via kicad-cli pcb render."
        "    field_dirs: elmer_magnetics out_dirs -> |B| field render via pyvista. The page is fully"
        "    self-contained (base64 images, inline CSS/JS, no external assets - works offline). Every"
        "    optional render degrades independently: a failure is reported in 'degraded' and shown as a"
        "    placeholder, never breaks the page. Writes ONLY demo.html into the caller-supplied out_dir"
        "    (absolute, OUTSIDE the knowledge base - refused otherwise, symlink refused)."
    ),
    "design_report": (
        "Write a human-readable markdown design report into out_dir ."
        ""
        "    sections: [{heading, rows: [{key, value, unit}]}] - one ## section per entry, each row a"
        "    table line (Quantity | Value | Unit); conclusion: optional closing paragraph. Writes ONE"
        "    report.md into the caller-supplied out_dir (absolute, OUTSIDE the knowledge base -"
        "    refused otherwise; nothing is written anywhere else, a pre-existing symlink at the path is"
        "    refused). No simulation happens here - feed it tool results. Returns the written path and"
        "    the section/row counts. The report passes the vischeck 'report' checker."
    ),
    "devices_zvs": (
        "ZVS evaluation of bridge-converter switches via power_electronics_mcp.modules.circuit.devices.zvs ."
        ""
        "    t_s: common time axis (s). switches: {name: {vds (V), cmd (logic 0/1), compl=<complementary"
        "    switch name>, lo=0, hi=1}} on t_s; v_bus (V). For every turn-on command (rising crossing at"
        "    0.5*(lo+hi)) returns v_res (|v_ds| at the last sample before t_on - guard), the commutation"
        "    margin (dead-time reserve; None when never finished / outside the window), the class"
        "    (zvs/partial/hard by v_res vs tol/0.5 of V_bus) and the capacitive turn-on energy"
        "    (C_oss * v_res^2). Plus a worst-case summary with P_on_cap over the window."
    ),
    "efficiency_summary": (
        "Sum a converter loss breakdown into input power and efficiency, plus (optionally) junction temperature."
        ""
        "    P_loss = P_cond + P_sw + P_core + P_wdg; eta = P_out / (P_out + P_loss). With t_amb_c, r_th_jc_kw and"
        "    r_sa_kw ALL given: T_j = T_amb + P_loss * (R_th_jc + R_sa) (get R_sa from heatsink_sizing). Pass all"
        "    three thermal parameters or none; a partial set raises."
    ),
    "elmer_magnetics": (
        "FEM magnetostatics of a bundled PQ core via power_electronics_mcp.modules.solvers.elmer ."
        ""
        "    core: bundled PQ core name (pq40_40_tdk, pq50_50_tdk); mu_r: relative permeability of the"
        "    core (> 1). conductors: winding regions in the r-z meridian in METRES - each"
        "    {winding, shape: 'rect'|'disk', ...} with rect (r0, r1, z0, z1) or disk (r, z, radius) fields"
        "    (windings are homogeneous/litz regions, magnetoquasistatic, no eddy currents). cases:"
        "    {case_name: {winding: amp_turns}} - one mesh with superposable per-winding fields. axisym=True"
        "    runs the verified 2D axisymmetric surrogate (AxiModel), False the 3D revolve (for_core) which"
        "    additionally auto-runs the power-electronics-mcp magcheck physics gates (energy, core coherence, J-fix leakage)"
        "    and fails loudly if a gate is violated. Returns per-case stored energy W and, for single-winding"
        "    cases, L = 2W/I^2. out_dir (optional): a write-gated directory OUTSIDE the KB to persist the"
        "    run (mesh m/, summaries, VTU) - the input for viz_publish kind 'rev3d'. Requires ElmerSolver"
        "    (PEM_ELMER_PREFIX or PATH), the gmsh python module and meshio - otherwise a clear error,"
        "    never a fake L."
    ),
    "elmer_thermal": (
        "Steady-state thermal FEM via power_electronics_mcp.modules.solvers.elmer (Elmer HeatSolver on a stackmesh mesh)."
        ""
        "    Bodies are [{name, x0, x1, y0, y1, z0, z1}] in MILLIMETRES (matching Elmer's Coordinate"
        "    Scaling = 0.001); k_wmk = body name -> conductivity (W/mK); sources_w = body name -> volumetric"
        "    heat source (W/m3); bcs = [{name, targets, flux_w_m2 | h_wm2k, t_ext_c}] (targets are stackmesh"
        "    boundary names like 'zmax:cu'); probes_mm = list of (x, y, z) mm. Every numeric value and name is"
        "    validated before any solver call - a bad value raises, nothing reaches the SIF unvalidated."
        "    Elmer heat is the reference model (thermal.cell-models: <= 5 % vs the 2.5D network); returns probe"
        "    temperatures and boundary mean temperatures. Requires the Elmer toolchain (ElmerSolver) AND gmsh on"
        "    PATH - without them the tool returns a clear error, never a fake temperature."
    ),
    "fastcap_capacitance": (
        "Capacitance matrix via FastCap2 boundary elements (power_electronics_mcp.modules.layout.fastcap, card )."
        ""
        "    conductors: [{name, shape, ...}] in METRES - shape 'sphere' (radius_m, level 2-4), 'disk'"
        "    (radius_m, z_m) or 'box' (x0, y0, z0, dx, dy, dz); each name becomes a row/column of the"
        "    returned Maxwell capacitance matrix C_farad (F). dielectrics: optional piecewise-constant"
        "    regions [{name, panels, eps_ref, eps_other, ref}] - leave empty for free space. The"
        "    two-terminal C of an isolated pair is (C11*C22 - C12^2)/(C11 + C22 + 2*C12). Requires the"
        "    fastcap binary on PATH (build per kb/tools/fastcap/build.sh) - otherwise a clear error,"
        "    never a fake C. Verified reference (card): isolated sphere C = 4*pi*eps0*a within ~1 %."
    ),
    "fasthenry_parasitics": (
        "Loop R/L of conductor filaments via FastHenry 3.0.1 (power_electronics_mcp.modules.layout.fasthenry, card )."
        ""
        "    sigma in S/m; freqs_hz one or more frequencies (power-electronics-mcp writes ONE .freq line - FastHenry"
        "    silently keeps only the last of several). segments: [{n1, n2, w_m, h_m}] in METRES between"
        "    node names; nodes: [{name, x, y, z}] in METRES define the segment endpoints; ports:"
        "    [{n1, n2}] the measured terminals (default: the first segment). Returns per-frequency"
        "    R_ohm and L_H. Requires the fasthenry binary on PATH (build per kb/tools/fasthenry/card.md)"
        "    - otherwise a clear error, never a fake R/L. Verified (card): straight bar R tracks DC;"
        "    L within a few % of the Grover-class estimate."
    ),
    "gatedrive_design": (
        "Analytic gate-drive waveforms (power_electronics_mcp.modules.circuit.gatedrive.analytic, card )."
        ""
        "    kind 'rc_step': t_s [s], v_drive_v, r_ohm, c_f -> v_gate(t) and tau = R*C."
        "    kind 'divider': c_gd_f, c_gs_f, dv_v -> the capacitive-divider gate shift for a dv/dt on the drain."
        "    kind 'miller_ramp': t_s [s], r_ohm, c_gd_f, c_gs_f, dv_dt_vps, t_plateau_s -> v_GS during the Miller"
        "    plateau (gate loop R only, L = 0)."
        "    Caveats : analytic only - no parasitics, no GIT gate diode; use the RC"
        "    interface for CoolGaN GITs (a voltage source overloads the gate); negative V_GS raises V_SD in dead"
        "    time. Params depend on the kind - pass only the ones the kind needs; missing or invalid params raise."
    ),
    "gatedrive_victim": (
        "Victim gate-loop crosstalk via power_electronics_mcp.modules.circuit.gatedrive ."
        ""
        "    Simulates the OFF gate of a half-bridge during the partner's switching edge (dv/dt drain"
        "    swing via partner_dvdt_vps / partner_v_swing_v, optional di/dt component; edge 'turn_on' ="
        "    rising drain - the classic victim re-turn-on crosstalk, 'turn_off' = falling)."
        "    GateLoop params: c_gs_f, c_gd_f, r_gint_ohm, r_off_ohm, l_g_h / l_cs_h, v_off_v, and the"
        "    Miller clamp r_clamp_ohm / i_clamp_a (a clamp must lower the peak). Returns the internal"
        "    v_gs peak/valley (channel-relevant) - the crosstalk that can re-turn-on the victim."
        "    Pure Python (no Elmer)."
    ),
    "heatsink_sizing": (
        "Plate-fin heat-sink base temperature and R_sa for a dissipated power (power_electronics_mcp.modules.thermal.convection)."
        ""
        "    Correlations are NOT accurate to +/-25 % across profiles - carry the result as a band, never a single"
        "    number :"
        "    - forced air 1-2 m/s: Teertstra (fully ducted, no bypass) is optimistic vs catalog -> model h too high;"
        "      expected h_scale band 0.55...1.10 at 1-2 m/s."
        "    - free convection: Bar-Cohen treats the gap as a closed channel -> pessimistic for short open fins"
        "      (real R up to ~40-60 % lower than the model at low H/S)."
        "    - R_sa rises with |T_base - T_amb| (radiation term, eps); rankings between designs are robust, absolute"
        "      temperatures are not. fins gap is returned so you can sanity-check manufacturability."
    ),
    "kicad_planar_winding": (
        "Generate a planar-winding PCB via kiutils ."
        ""
        "    Writes ONE file, planar_winding.kicad_pcb, into the caller-supplied out_dir (absolute, OUTSIDE the"
        "    knowledge base - refused otherwise; nothing is written anywhere else). A simple spiral of n_turns"
        "    turns (track_w_mm wide, spacing_mm apart, inner/outer radius mm) on F.Cu with a B.Cu return."
        "    Caveats : KiCad's y axis points DOWN - footprint coordinates taken into a"
        "    right-handed model mirror the part; empty tstamps cause errors (uuids are generated here);"
        "    copper-to-edge rule ~0.25 mm. DRC via kicad-cli runs when it is on PATH (drc.violations),"
        "    otherwise generation-only with an explicit 'kicad-cli not on PATH' note - never a fake DRC pass."
    ),
    "layout_creepage": (
        "PCB electrical spacing via power_electronics_mcp.modules.layout.spacing (IPC-2221 Table 6-1, cards layout-creepage)."
        ""
        "    mode 'ipc2221': min spacing in mm for peak working voltage v_v (V, abs applied), cls 'B1'"
        "    (only internal conductors implemented). Above 500 V: +0.0025 mm/V. mode 'check': box-geometry"
        "    rule check - solids [{name, x0..z1, net}] mm, layers {name: (z0, z1)}, outer layer names,"
        "    volts [{net_a, net_b, v}] + optional volts_default_v (0 = skip), rules {outer: mm, inner: mm}"
        "    NUMERIC (power-electronics-mcp's callable form is for user-licensed IEC tables and cannot cross MCP). Returns"
        "    violations [{layer, net_a, net_b, gap_mm, required_mm, name_a, name_b}]."
    ),
    "layout_drc": (
        "Layout design-rule check via power_electronics_mcp.modules.layout.drc ."
        ""
        "    placed_parts: [{key/label, x0, y0, z0, x1, y1, z1}] mm (3D axis-aligned boxes); board:"
        "    (bx0, bx1, by0, by1) mm outline. Checks DRC-4:COLLISION (3D body overlaps beyond"
        "    clearance_mm) and DRC-4:EDGE (parts within edge_part_min_mm of the board edge). Returns"
        "    violations with rule ids; a clean layout passes. Pure Python."
    ),
    "litz_winding_loss": (
        "Strand-level litz AC resistance ."
        ""
        "    R_ac = R_skin_per_m * length_m + R_prox_ohm. Skin is per metre (Albach: lam * ideal + (1-lam) *"
        "    solid-equivalent); proximity is whole-winding and needs h2_int = integral of |H_hat/I_hat|^2 over the"
        "    WINDING VOLUME from a 1 A magnetostatic FEM with homogenised winding current - pass it to include"
        "    proximity (R_prox_ohm, not per metre); without it R_prox_ohm is None (honest absence). Proximity"
        "    dominates at switching frequencies (card: ~98 % of R_ac - R_dc at 150 kHz for 0.1 mm strands)."
        "    Valid while strand diameter d_s <= ~2 skin depths (delta); d_s_over_delta is returned so you can check."
        "    lam = Albach skin interpolation factor, typical 0.7-0.9 for real litz (measurable), must be in [0,1]."
        "    DC resistance is exact (sigma at 100 C)."
    ),
    "magnetics_bias_loss": (
        "Bias-aware ferrite core loss via power_electronics_mcp.modules.magnetics.magnet_model ."
        ""
        "    rows: one dict per measured point - columns Frequency [Hz], Flux_Density [T] (AC peak),"
        "    DC_Bias [A/m], Duty_P/Duty_N, Temperature [degC], Power_Loss [W/m3]. kind: 'sine' selects"
        "    rows with Duty_P == -1; 'tri<D>' selects the duty pair Duty_P = D, Duty_N = 1-D. f0_hz the"
        "    reference frequency band centre. Queries at f_hz / b_pk_t / h_am return P_v interpolated"
        "    log-linearly in DC bias H (beyond the last level: linear extrapolation of ln P). Returns"
        "    P_v per query point, the local Steinmetz exponents at the LOWEST bias level, and a"
        "    coverage report (points outside the measured B range / above the highest bias level -"
        "    extrapolated). f/B/P must be > 0; biases_am strictly ascending when given; a dataset with"
        "    <12 rows per bias level raises."
    ),
    "magnetics_cores": (
        "Core geometry (PQ) from the bundled data (power_electronics_mcp.modules.magnetics.cores.PQCore.from_yaml)."
        ""
        "    Returns the effective parameters (A_e, l_e, V_e, A_min, mass) straight from the KB YAMLs"
        "    (pq40_40_tdk, pq50_50_tdk). When f_hz and b_pk_t are given, also returns core_loss_W ="
        "    P_v(material, f, B, T) * V_e - the lumped estimate: card  warns the"
        "    lumped 'B in the centre leg x V_e' overestimates up to x2.7 vs element-wise FEM for linear"
        "    cores (use that when winding/leakage flux matters). No DC bias. Unknown core names raise."
    ),
    "magnetics_foil_loss": (
        "Foil/parallel-layer AC resistance via power_electronics_mcp.modules.magnetics.parallel_layers ."
        ""
        "    layers: [{winding ('P'/'S'), z (m), t (m copper thickness)}]; i_p_a primary current (A peak),"
        "    f_hz, l_m/b_m foil length/width (m), rho (Ohm m). mode 'free': secondary layers share one"
        "    current group, else each its own. Returns per-layer currents (A) and losses (W, peak-phasor"
        "    P = 0.5*R*|I|^2), the P/S split and the short-circuit L (H); at low f losses approach the"
        "    DC value 0.5*rho*l/(b*t)*I^2."
    ),
    "magnetics_partial_l": (
        "Exact partial inductances of rectangular bars via power_electronics_mcp.modules.layout.partial (Hoer & Love 1965)."
        ""
        "    Axis-aligned bars with current along +z: {x, y, z} minimum corner, {wx, wy} cross-section,"
        "    l length (m). kind 'self' (bar), 'mutual' (bar_a, bar_b), 'filament' (l_m, d_m), 'grover'"
        "    (l_m, w_m, t_m - long bar, l >> w + t), 'loop' (l_m, w_m, t_m, gap_m, stacked). All values"
        "    in H (SI); the Hoer-Love 64-term sum runs in mpmath (40 digits) against float64"
        "    cancellation. Complements fasthenry/peec with an instant analytic path."
    ),
    "magnetics_planar": (
        "Planar transformer geometry from a sweep row via power_electronics_mcp.modules.magnetics.planar ."
        ""
        "    row: {Lp (layer pairs), G (interleaving 1/2/2*Lp-1), Np (primary turns), tcu (m),"
        "    d_ins (m, optional), weff, c, dd (m), N (total turns)}. Returns the layer sequence,"
        "    per-layer stack, core Ae and the module bounding box - the geometry for CAD/LE-Atlas."
    ),
    "material_lookup": (
        "Bundled ferrite material metadata (manufacturer, composition, source). Use to confirm a material name"
        "    exists and which manufacturer/datasheet it comes from before running core_loss."
    ),
    "ngspice_dab_sps": (
        "DAB SPS point in ngspice via the verified recipe template (fast smooth-switch model, 1-3 s/point)."
        ""
        "    Uses the recipe's FAST preset (reltol 1e-4, 100 periods, dc_loop, ic_mag): P_out tracks P_set to"
        "    ~0.02 %, P per period ~0.06 % - do not loosen reltol (1e-3 leaves a random DC offset in L_sigma)."
        "    Transformer: series L_sigma + magnetising L_m (10x L_sigma) on the primary, ideal secondary (n = n_turns)."
        "    By default there is NO Rac ladder -> winding AC loss is not modelled. Pass rac_f_hz/rac_r_ohm (R_ac(f)"
        "    points, e.g. from the rac_ladder tool's input) to replace the primary winding with a fitted Rac ladder"
        "    (winding_model: 'rac-ladder'); results carry the winding loss then. Requires ngspice 47 on PATH."
    ),
    "ngspice_converter_transient": (
        "Run a short fixed buck or boost transient in ngspice. Provide positive VIN, L (H), C (F), load (ohms),"
        " switching frequency (Hz), duty (0..1), periods (1..100), and points per period (20..2000)."
        " Returns time_s, v_out_v, v_switch_v, i_inductor_a and elapsed seconds. The circuit uses a voltage-controlled"
        " switch and a 0.7 V piecewise-linear diode; compare against other solvers only with matched models and initial conditions."
        " Requires ngspice on PATH or PEM_NGSPICE_PREFIX. No arbitrary netlist execution."
    ),
    "peec_parasitics": (
        "Layout parasitic R/L via power-electronics-mcp FFT-PEEC (magnetostatic."
        ""
        "    Give conductor boxes as [{name, x0, x1, y0, y1, z0, z1, sigma}] (metres, sigma S/m, 0 = void) and a"
        "    frequency. port_gap is REQUIRED: a thin insulating slot (box + port_axis x/y/z) that leaves the"
        "    conductor connected around it - a full cut is rejected. Returns port R and L, the KCL residual"
        "    (must be tiny) and mem_est_gb so you can see the cost before refining h/dz."
        "    Caveats : magnetoquasistatic - no capacitance; thick bodies are under-resolved when"
        "    h/skin-depth > 1 (skin loss underestimated); cost scales steeply with finer h (10-80 s, up to ~2.5 GB"
        "    at dz 0.25, ~40 s/GB) - solves above the timeout_s cost budget are rejected up front, and a"
        "    non-converged GMRES (info != 0) is an error, never a success. For small models the dense solve is"
        "    the reference."
    ),
    "rac_ladder": (
        "Fit R_ac(f) to a passive Foster RL ladder ."
        ""
        "    Uses power_electronics_mcp.modules.magnetics.rac_ladder.fit_ladder (NNLS, R_k >= 0, tau log-spaced 1 kHz-200 MHz, 20 sections"
        "    default - the card's verified recipe). Give R_ac(f) points (R0 = DC resistance = first point), a target"
        "    low-frequency inductance L_target, and the number of ladder sections. The ladder reproduces the winding"
        "    AC resistance in the time domain (loss = sum v_R^2/R); winding loss from the ladder vs harmonic sum"
        "    agrees to <= 0.3 %. Feed the result into ngspice_dab_sps via rac_f_hz/rac_r_ohm to include winding loss"
        "    in the DAB sim. Raises if L_target is too small for the fitted low-frequency inductance (increase it or"
        "    reduce n_sec)."
    ),
    "switch_loss": (
        "Hard-switching turn-on/turn-off energies from the bundled double-pulse LUT (power_electronics_mcp.modules.circuit.devices.swloss)."
        ""
        "    The LUT conditions are fixed and returned in 'conditions': same-type MOSFET half-bridge (body-diode"
        "    partner, no external diode), vgs_on 18 V / vgs_off -3 V, Rg 1.8 ohm, t_dead 100 ns, L_loop 5 nH."
        ""
        "    Use and caveats :"
        "    - Switching-loss results depend on the commutation partner - these numbers are only valid for the same"
        "      partner type (same-type body diode); never transfer them to another partner (SiC SBD, synchronous,"
        "      GaN). Datasheet curves have the same restriction."
        "    - Hard / partially hard switching is extremely layout-sensitive; simulated losses carry a reservation,"
        "      and paralleled devices need a switch-cell simulation before k > 1 designs are trusted."
        "    - E_off here is the channel current-scaled value; T dependence enters through the LUT temperature axis."
    ),
    "thermal_electrothermal": (
        "Electro-thermal fixed point via power_electronics_mcp.modules.thermal.electrothermal.loop (cell-thermal stage 5)."
        ""
        "    Per-node model: T = t_amb_c + r_th_kw*P and P = p_fixed_w + k_per_k*(T - t_ref_c) - the"
        "    linear T-dependent loss captures SiC R_DS(on) rising with temperature. t0_c: starting"
        "    temperatures; tol/max_pass/relax control the successive-substitution convergence. Thermal"
        "    RUN-AWAY is a RESULT (converged False with a reason), never an error. Returns converged,"
        "    reason, final T and P per node, and pass count."
    ),
    "thermal_grid": (
        "2.5D finite-volume thermal network via power_electronics_mcp.modules.thermal.grid ."
        ""
        "    COORDINATES IN mm (stackmesh convention - unlike most other tools). boxes [{name, x0..z1,"
        "    nz?}] (several boxes may share a name; nz integer >= 1), domain [X0..Z1] mm, k {name:"
        "    W/(m K) | (kx, ky, kz)} (hole bodies need no k), holes (default ['air'] = removed"
        "    background; [] only when 'air' has a k). BCs: flux [{body, side (xmin..zmax), p_w, name?}]"
        "    - face names globally unique, source [{body, p_w}], robin [{bodies: [names] | '*', sides"
        "    (incl. 'hole'), h scalar or strictly-increasing [[t_c, h]], t_ext_c, name}]. Returns the"
        "    mean surface temperature of every flux face, heat out per robin face (q_w), probe"
        "    temperatures, node count, iterations and the convergence flag (True only on an early"
        "    tolerance exit; == maxit means the full budget was used - power-electronics-mcp does not expose the"
        "    stopping condition). face_means gives power-electronics-mcp's face_mean: surface for flux faces, cell-center"
        "    for robin faces."
    ),
    "thermal_spreading": (
        "Layered-plate spreading resistance via power_electronics_mcp.modules.thermal.spreading ."
        ""
        "    a_m/b_m plate size (m); h_bottom bottom film coefficient (W/(m2 K), > 0). stack top -> bottom:"
        "    {kind: layer, t_m, k, k_xy?}, {kind: contact, r_m2k_w}, {kind: solder, t_m?, void?},"
        "    {kind: tim, blt_m, k, r_contact_m2k_w?}, {kind: pcb, t_m, cu_fraction?, via?{pitch, d_drill,"
        "    t_plate}, k_board?, k_board_xy?}. sources/targets [{xc, yc, c, d}] (m) must lie inside the"
        "    plate, targets default = sources. Returns the R matrix (K/W), the single-source R_1d/R_s"
        "    breakdown (sums exactly to the self resistance), the via-field effective k on a via_k query,"
        "    and the convergence status. converged: term-doubling until relative change < rtol."
    ),
    "thermal_uncertainty": (
        "LHS uncertainty propagation via power_electronics_mcp.modules.thermal.uncertainty ."
        ""
        "    params: [{name, nominal, dist ('fixed'/'normal'/'lognormal'/'uniform'/'triangular'), spread,"
        "    lo?, hi?}]. model: a LINEAR COMBINATION of the parameter names, e.g. 'x + 10*y' (the power-electronics-mcp"
        "    API needs a Python callable which cannot cross MCP; coefficients and +/- only). Evaluates the"
        "    model over n LHS samples at the given seed and returns the requested percentiles plus a"
        "    one-at-a-time tornado (q=0.05/0.95 points, others at nominal, sorted by |swing|); fixed"
        "    params stay at nominal in the tornado."
    ),
    "thermal_zth": (
        "Transient thermal impedance Z_th(t): Foster fit + Foster-to-Cauer conversion ."
        ""
        "    Fit Z(t) = sum R_i (1 - exp(-t/tau_i)) with up to n_max terms (NNLS + refinement, <= 2 % fit error for"
        "    t >= 1 ms - verified V6.2), then convert to the chainable Cauer ladder (R_k series, C_k to reference)."
        "    The Cauer ladder can be CHAINED (e.g. datasheet Z_jc + cell Z_ca); Foster terms only sum when the"
        "    downstream impedance is ideal (heat sink at fixed T). Feed it a Z_th(t) curve from a measurement, a grid"
        "    step response, or a datasheet. Raises on degenerate input (t <= 0, z <= 0, n_max < 1)."
    ),
    "transformer_design": (
        "Transformer turns, flux and magnetising inductance for a full-bridge winding on a bundled PQ core."
        ""
        "    N_pri = V1 / (4 * B_pk * A_e * f) for the symmetric +-V1 square wave (B swings -B_pk..+B_pk per half"
        "    period); B_pk reported for the rounded turn count. L_m = N^2 * A_L (ungapped A_L from the core YAML,"
        "    e.g. N97 4500 nH). Mean turn length MLT = pi * (post diameter + build); winding length = N * MLT."
        "    l_sigma_uh (e.g. the DAB series inductance) -> L_m/L_sigma and whether L_m >> L_sigma (>= 5x). Raises"
        "    when the core/material is unknown or B_pk is unreachable on the core."
    ),
    "vischeck": (
        "Text checks of generated artifacts via power_electronics_mcp.modules.qa.vischeck - answer overlaps / cut off /"
        "    collisions / missing / scale? as text instead of looking at pictures."
        ""
        "    kind 'boxes': boxes {name: (x0,y0,z0,x1,y1,z1)} inside a container (one box or {name: box})"
        "    - pure numpy, GEOM-ENVELOPE findings. kind 'report': target = markdown file path"
        "    (REP-PLACEHOLDER, REP-LIST-NOBLANK, raw math...). kind 'mesh': target = a vtu/vtk mesh with"
        "    optional expect_cell_types / expect_volume / volume_rtol / expect_genus (needs pyvista,"
        "    else degrades). kind 'atlas' needs playwright - degrades with a clear error when the dep is"
        "    missing, never a fake pass. Returns {ok, passed, result, findings: [{rule_id, level, msg,"
        "    where}], stats}; 'allow' tolerates listed rule ids."
    ),
    "viz_publish": (
        "LE-Atlas browser data set from a persisted elmer_magnetics 3D run (power_electronics_mcp.modules.delivery.viz.rev3d_export.export)."
        ""
        "    run_dir: the directory elmer_magnetics wrote with its out_dir (mesh m/, per-case"
        "    res_<case>_*_t0001.vtu, mesh.names). windings: [{name, stem (result case, lower case), body"
        "    (Elmer body e.g. c_p), n (turns)}] - the export verifies all cases share ONE mesh. ops:"
        "    [{key, label, t_s (one period), i (currents per winding), v (voltages)}] - every op must"
        "    follow the FEM equivalent circuit (esb_check <= esb_tol, otherwise an error, never a silent"
        "    publish). Writes the LE-Atlas data set into out_dir (write-gated, OUTSIDE the KB) and"
        "    returns the written files. Requires pyvista; degrades with a clear error when absent."
    ),
    "viz_report": (
        "Design sweep report via power_electronics_mcp.modules.delivery.viz.sweep.write_sweep ."
        ""
        "    Give a list of result rows [{col1: v, col2: v, ...}] and the columns to include"
        "    (numeric or string-valued). A column is numeric when EVERY value is a number;"
        "    otherwise the whole column is exported as categorical strings - a mixed 'value'"
        '    column like [3044, "PQ 40/40"] is fine. The tool writes ONE report file into the'
        "    caller-supplied out_dir (absolute, OUTSIDE the knowledge base - refused otherwise;"
        "    nothing is written anywhere else). No simulation happens here - feed it tool"
        "    results (e.g. a frequency sweep of core_loss) to summarize."
        "    Raises when columns are missing from the rows."
    ),
}
