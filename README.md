# pe-design-mcp

MCP server for power-electronics design with a local LLM: **typed tools over the verified
[lepy](https://gitlab.internal/lepy) library**. No shell, no arbitrary code, no file writes by the
agent — the trust boundary is the tool definitions.

## Safety model

- Every tool is a **fixed lepy entry point** with validated data parameters only. There is no
  script-path, command-string or freeform-code parameter anywhere.
- The agent cannot execute arbitrary Python, cannot write files, and has no shell access. If a
  capability is missing, it is added as a new typed tool — never as a backdoor.
- The one solver subprocess (ngspice, via the `ngspice_dab_sps` tool) runs the verified recipe, which
  invokes ngspice with a fixed argv list in a private temp directory with a timeout — never a
  caller-supplied command or netlist, and no output files reach the KB.
- **Hardening knobs (all off by default; defaults change nothing):**
  - `--audit-log PATH` / `PE_DESIGN_MCP_AUDIT` — append one JSON line per tool call (name, args,
    result, timestamp) including error paths, for accountability.
  - `--mem-limit GB` / `PE_DESIGN_MCP_MEM_LIMIT` — soft `RLIMIT_AS` on the server process, so a
    misbehaving prompt cannot exhaust host memory. The cap is inherited by the ngspice child, so it
    must cover both. Caps below current usage are rejected.
  - `PE_DESIGN_MCP_SANDBOX=1` — runs the ngspice subprocess under `bwrap` (read-only root, private
    `/tmp`, only the temp workdir writable). If `bwrap` is missing it degrades to the unsandboxed
    path with a warning — never a hard failure.
- **Write boundary (v3):** two tools (`kicad_planar_winding`, `viz_report`) are allowed to write
  files, but ONLY into a caller-supplied `out_dir` that is absolute and outside the knowledge base
  (refused otherwise) — the KB stays clean for `check_kb`. Nothing else writes anywhere.
- **Threat model:** the LLM is treated as a remote, possibly malicious caller. Everything it can
  trigger must be safe even then.

## Tools

| Tool | What it does |
|---|---|
| `core_loss` | Ferrite P_v [W/m³] — sine (datasheet curve model) or DAB trapezoid (local Steinmetz at f_eq), verified against the 2026-12 pilot |
| `material_lookup` | Bundled ferrite material metadata |
| `dab_operating_point` | DAB point via `lepy.dab.cycle_vec`: powers, Irms, ZVS residuals, LUT switching losses |
| `dab_phi_solve` | Inverse DAB design: phase shift for a target power (waveform model, includes inner angles) |
| `litz_winding_loss` | Strand-level litz R_ac per metre — Albach skin + proximity (needs the field integral h2_int) |
| `rac_ladder` | Fit R_ac(f) to a passive Foster RL ladder (card recipe: 1 kHz–200 MHz, ≤1.1 %) |
| `magnetics_cores` | PQ core geometry (A_e, l_e, V_e, mass) from the bundled YAMLs + P_v × V_e loss scaling |
| `peec_parasitics` | Layout parasitic R/L via lepy FFT-PEEC (magnetostatic; KCL convergence check, mem estimate) |
| `gatedrive_design` | Analytic gate-drive waveforms — RC step, capacitive divider, Miller ramp (card semi.git-gate-drive) |
| `heatsink_sizing` | Plate-fin heat-sink base temperature and R_sa (`lepy.thermal.convection`) |
| `switch_loss` | Hard-switching E_on/E_off from the bundled DPT LUT |
| `thermal_zth` | Transient thermal impedance — Foster fit + Cauer conversion (card V6.2) |
| `elmer_thermal` | Steady-state thermal FEM via lepy.elmer (needs Elmer + gmsh installed; clear error otherwise) |
| `kicad_planar_winding` | Planar-winding PCB via kiutils — writes one `.kicad_pcb` into the caller-supplied `out_dir` (write-gated) |
| `viz_report` | Design sweep report via lepy.viz — writes one report file into the caller-supplied `out_dir` (write-gated) |
| `ngspice_dab_sps` | DAB SPS point in ngspice via the verified recipe template (smooth-switch fast model); optional Rac ladder for winding loss |

## Usage

```bash
pip install -e .
pe-design-mcp --kb /path/to/le-kb     # stdio MCP server
```

The KB is resolved via `--kb`, else `$LEPY_KB`. Configure the server in your MCP client
(OpenCode, Claude Desktop, ...); run it with a local model of your choice. See the Safety model
section for the optional audit-log, memory-limit and sandbox knobs.

## Verification

`pytest` — known-answer tests against verified archive values (2026-12 pilot core loss,
dab-modulation cycle_vec, cell-thermal V0.8 heatsink + zth, mag.rac-ladder / mag.litz-albach,
fft-peec straight-bar R, pq40 D-012 ngspice DAB, bundled PQ core YAMLs), plus audit-log / rlimit /
sandbox / write-boundary unit tests.

`python scripts/acceptance/checker.py` — end-to-end acceptance: runs the DAB design scenario
headless through a local LLM, verifies every expected pe-design-mcp tool was called with in-bounds
args and that the model reported the correct numbers (recorded report: `scripts/acceptance/runs/`).

## Status

v3: 16 tools, all with known-answer tests; hardening (audit log, memory rlimit, optional sandbox);
end-to-end acceptance passing (2026-12-10, 7/7 tools); Batch B tools write-gated to a caller
`out_dir` outside the KB. Elmer and kicad-cli are optional runtime deps (clear degrade without them).
Internal GitLab first; planned open-source. Roadmap: LLC tank design, user-datasheet import,
CI + license.
