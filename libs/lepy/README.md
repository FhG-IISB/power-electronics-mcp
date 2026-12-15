---
id: tool.lepy
title: lepy — shared Python package (device models, SPICE variants, DAB analytics, core loss incl. element-wise iGSE, litz R_ac, R_ac ladder, datasheet vector curves)
type: tool
tags: [python, library, lepy, shared-code]
status: verified
source: dab5k src/dab (2026-11), tests (13 passing incl. 2026-11_potcore-loss modules)
scope: "shared Python: elmer wrapper+sifcheck, axi2d FEM, litz R_ac, core loss (iGSE, MagNet, materials overview), DAB models, devices, viewer data"
strengths: "tested, verified building blocks"
weaknesses: "change only with test"
use_when: "import first before writing own code (see CODE_INDEX.md)"
---
**Install in a project:** `uv add --editable ./kb/lib/lepy` (uses the project's KB working copy; archived with the project).
Data paths resolve to the KB via `lepy.paths` (env `LEPY_KB` overrides).

| module | content |
|---|---|
| `lepy.devices.model` | `build(part)` → Device (C_oss/Q_oss/E_oss model, R_on(T), diode fit), SPICE subckt writer |
| `lepy.devices.spice_variants` | `lib_robust`, `lib_scaled(part, dir, k)`, `vendor_scaled(part, dir, k)` |
| `lepy.dab.analytic` | `waveform`, `metrics`, `bridge_events` — piecewise-linear TPS solution |
| `lepy.dab.zvs` | per-edge transition initial-value problem |
| `lepy.dab.cycle` | periodic time-domain DAB with transitions (`simulate`) |
| `lepy.magnetics.coreloss` | Steinmetz / band-Steinmetz fits, iGSE |
| `lepy.magnetics.parallel_layers` | 1D multi-winding layer model (free vs imposed), lookup table |
| `lepy.magnetics.planar` | Core/Stack/Layer dataclasses, `from_row`, build123d solids |
| `lepy.magnetics.litz` | round wire skin/proximity (exact Bessel), litz R_ac (strand Bessel + ∫|H|² at 1 A), Albach real litz λ_s |
| `lepy.magnetics.coreloss_map` | element-wise core loss for linear cores B = b·i(t): `CurveModel` (datasheet curves), `igse_local`, `fit_local` |
| `lepy.magnetics.rac_ladder` | R_ac(f) → Foster RL ladder for SPICE (NNLS, passive), `Ladder.Z/R/L` |
| `lepy.datasheet.svgcurves` | read vector curves from a datasheet page (`pdftocairo -svg`), log-axis calibration |
| `lepy.gatedrive` | gate-loop coupling: `analytic` closed forms (RC, divider, Miller ramp, RLC ramp, common-source L, CM C–R–L), `victim.simulate` (off-device gate ODE: nonlinear C_GD, R_G,int, L_G, L_cs, V_off, Miller clamp, RC coupling, GaN gate diode), `edges` (partner turn-on/off ramps incl. −V_SD start) |
| `lepy.layout` | layout parasitics: `partial` (Hoer–Love exact bar L/M), `fasthenry` (writer/runner/Zc parser), `fastcap` (panels, runner, C matrix), `capref` (exact C references), `stackmesh` (layered prism mesh → Elmer, boundaries per side/body) |
| `lepy.layout.peec` | FFT-PEEC for switch cells (fft-peec 2026-11, card tool.peec): `solver` (PEEC: MNA + GMRES/Schur-LU, FFT matvec loop or `prepare_batched`), `voxel` (boxes → voxels, dz_max, z_split), `kernels` (Hoer–Love), `fields` (layer J, via currents, switchcell reader), `atlas` (LE-Atlas set), `gpu` (torch matvec, le-gpurun cage only), `surfimp` (NOT verified body-skin correction), `testgeoms` (analytic test geometries) |
| `lepy.layout.elmercap` | one-run Elmer capacitance matrix (conductors as stackmesh holes, partial→Maxwell; cell-thermal V0.7 vs FastCap ≤ 0.7 %) |
| `lepy.thermal` | thermal networks (cell-thermal 2026-11): `spreading` (Muzychka N-layer flux channel, R matrix), `convection` (air(T), plate-fin h(T) natural/forced, radiation), `layers` (via field k, solder voids, TIM), `grid` (2.5D FV network from stackmesh boxes, h(T), volume sources, step response), `elmerheat` (Elmer heat SIF + transient), `electrothermal` (loss↔T loop, runaway check), `zth` (Foster fit, Foster→Cauer), `uncertainty` (LHS, bands, tornado) |
| `lepy.viz.viewer_data` | data files for the offline browser model viewer (tool.model-viewer) |
| `lepy.devices.zvs` | standard ZVS evaluation for bridge converters: residual v_ds at the turn-on command, dead-time margin, class, C_oss/Q_oss turn-on energy (tool.ngspice.steady-state-fast) |
| `lepy.viz.sweep` | LE-Atlas sweep data sets (ECharts parallel coordinates) + exact selection round trip `read_selection` (tool.model-viewer.sweep-tools) |
| `lepy.viz.headless` | headless Firefox (Marionette) for tests of offline HTML pages (Atlas, reports) |
| `lepy.vischeck` | text checks instead of looking at self-made pictures: `fig` (matplotlib layout), `report` (Markdown + PDF), `geom` (assemblies, meshes, scene boxes), `atlas` (LE-Atlas headless), `sheet` (one standard picture), stamps + CLI `python -m lepy.vischeck` (tool.vischeck) |
| `lepy.magnetics.axi2d` | generic 2D axisymmetric Elmer magnetostatics (Rect/Disk conductors, several load cases → W, ∫B², ∫H² per region, core quadrature points) |
| `lepy.magnetics.rev3d` | 3D magnetostatics on a revolved prism mesh (quarter model, full height), outline per prism (e.g. PQ plate/leg), WhitneyAV via lepy.elmer; L, ∫H² per conductor, core quadrature (V7: −0.4 % vs 2D P2; needs h ≈ d/12) |
| `lepy.magnetics.openmagnetics` | OpenMagnetics wrapper: wind a 2-winding transformer in a real bobbin (layer/chamber), P–S distance by turn shift, envelopes, fits, leakage, custom litz |
| `lepy.dab.sps` | DAB SPS n = 1: power, peak/RMS current, harmonics, core flux, `WindingR` (field-method R(f) × spectrum), OM core loss of the three-level voltage |
| `lepy.magnetics.materials` | `sources(mat)`, `overview()` — which core-loss data exist per ferrite (datasheet points, vector curves, MagNet, OpenMagnetics) |
| `lepy.elmer` | `solve`, `convert_mesh`, `partition` (selectable `elmer_prefix`/`LEPY_ELMER_PREFIX`, workspace lock `.agents/state/elmer.lock`, log + convergence scan), `sifcheck` (capability-aware MUMPS/UMFPACK/Hypre, AMS/harmonic/jfix rules), `magcheck` (automatic physics gates: flux coherence, Ampère loops, `jfix` core leakage, energy, μr sweep; raises `ElmerPhysicsError`) — tool.elmer |
| `lepy.verify` | `record(...)` verification protocol writer (writes to `./verification`) |

**Rules:** change only with a test (`uv run --with pytest pytest kb/lib/lepy/tests`); no backward compatibility needed (projects archive their copy).
Comments partly German (origin dab5k) — translate when touching a module.
