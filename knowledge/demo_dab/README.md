# power-electronics-mcp demo — run the full toolset end to end

One demo scenario (**`demo.md`**) exercises the 43 power-electronics-mcp tools in a
coherent 3 kW DAB converter design (400/400 V, n=1, L_sigma 30 uH, 100 kHz,
SiC IMT65R020M2H, PQ40/40 N97), in two parts:

- **Part 1 — design** (steps 1–26): magnetics, DAB power stage, gate drive,
  thermal, design delivery (material/core, transformer design N/L_m/MLT, core
  loss incl. DC bias and iGSE, litz/foil/planar winding, Rac ladder, phase
  solve, operating point, modulation optimisation, efficiency closure +
  heat-sink sizing, ZVS, switch loss, gate drive design + victim, Zth,
  spreading, grid, electro-thermal, uncertainty, report + vischeck).
- **Part 2 — verification** (steps 27–40): field solvers, SPICE, layout,
  verification delivery (elmer magnetics of the designed winding, fasthenry,
  peec, fastcap, capacitance reference, ngspice at the design point with the
  Rac ladder, elmer thermal, layout DRC + creepage, kicad planar winding,
  datasheet curve digitising, LE-Atlas bundle + report + ONE final HTML
  dashboard with BOTH parts' tables/charts plus the PCB render and |B| field
  render).

The two halves also exist separately as **`design.md`** and **`verify.md`** —
they are the source of the recorded fixtures (see Replayable below).

The demo runs through **opencode with only the typed power-electronics-mcp MCP tools**
(no arbitrary shell).

## Interactive (recommended for a first look)

```bash
cd ~/projects/active/power-electronics-mcp
opencode
```

then paste the content of `knowledge/demo_dab/demo.md` as the first message. Watch
the agent call the tools phase by phase. The scenario tells it to report every
value with units, so the transcript itself is the demo, and it ends by writing
the single `demo.html` dashboard with both parts' results.

## What a run produces

The combined demo writes two report dirs — `<scratch>/demo_design/report/` and
`<scratch>/demo_verify/report/` — plus the KiCad PCB and the LE-Atlas bundle:

1. **The transcript** — the per-phase tables in the chat are the full design
   record (every value with units, cross-checks called out).
2. **`report.md`** (one per part) — written by the `design_report` tool.
   A single `# title`, one `## section` per phase with `Quantity | Value |
   Unit` tables and a conclusion naming the cross-checks. Open it in any
   Markdown viewer (VS Code, GitLab, `glow`). It is deterministic:
   `design_report` formats it, so quality does not depend on the model's
   markdown. `vischeck` (kind `report`) verifies it in the same run.
3. **`demo.html`** (ONE, the showcase) — written by the final `design_html`
   call into `<scratch>/demo_verify/report/`. A single self-contained
   interactive page (inline CSS/JS, images embedded as base64, no external
   assets — works offline from `file://`) showing BOTH parts: every per-phase
   table, all the charts, the KiCad PCB 3D render and the elmer |B| field
   render. Copy it to your machine and open it in any browser. Each optional
   render degrades independently (a missing kicad-cli/elmer run shows a
   placeholder, reported in the tool's `degraded` list).
4. **`planar_winding.kicad_pcb`** (+ `drc.json`) — the planar-winding board
   from the verify part, openable in KiCad.
5. **The LE-Atlas bundle** — `viz_report` writes
   `sweep_report_<n>.js` (`window.registerSweep({...})`) for the browser
   viewer at the LE-Atlas model viewer (`GUIDE.md` inside). It is a
   parallel-coordinates dataset of your rows, not a human-readable report; use
   it when you want to browse/interact with the numbers, not to read them.
   Loading it is manual: serve the model viewer, point it at the run dir (see
   the viewer's `GUIDE.md`), or open the `.js` in a JS context that defines
   `window.registerSweep`. The `viz_publish` variant (3D field data in the
   same viewer) is the visual companion for elmer runs.

### The L1 table (design-space exploration)

`dab_design_space` explores the full DAB modulation design space (all families,
detailed loss model) but needs a **level-1 sweep** (the "L1 table") as its
candidate source. Build it once per converter with `dab_l1_table` (write-gated,
~1 min for the default grid — a batch build, reuse the npz), then pass the
returned path to `dab_design_space`. Without a real table the exploration
silently degrades to the SPS fallback.

### The datasheet digitising workflow

`datasheet_curves` turns a plotted curve from a vendor PDF/SVG into points
that the analysis tools can consume. Workflow: export the plot as SVG (e.g.
`<path d="M10,200 L100,110 L190,20" fill="none" stroke="black"
stroke-width="2"/>`), point `datasheet_curves` at it, then feed the digitised
points into `core_loss` / `magnetics_bias_loss` as measured data instead of
the built-in fit. The verify scenario demos the digitising half; a real
datasheet replaces the placeholder path.

## Replayable (fixture + checker, the "did it pass?" proof)

Each scenario has an expectations file with per-tool bounds and a fixture
recorded from a live run. The checker replays the recorded tool calls through
the local `Tools` instance and verifies every bound plus the numbers the model
reported:

```bash
# check the recorded fixtures (fast - replays the tool calls)
LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps \
  .venv/bin/python scripts/acceptance/checker.py \
    --scenario knowledge/demo_dab/design.md \
    --expectations knowledge/demo_dab/design_expectations.json \
    --fixture knowledge/demo_dab/runs/design_fixture.ndjson --check-fixture

LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps \
  .venv/bin/python scripts/acceptance/checker.py \
    --scenario knowledge/demo_dab/verify.md \
    --expectations knowledge/demo_dab/verify_expectations.json \
    --fixture knowledge/demo_dab/runs/verify_fixture.ndjson --check-fixture
```

Exit 0 = every expected tool was called with in-bounds args, its replayed
result matches the known answers (cross-checks included: `thermal_grid` R vs
`thermal_spreading` R, `dab_operating_point` P_out vs `dab_phi_solve`,
`ngspice_dab_sps` P_out vs the analytic value, peec R vs DC resistance), and
the model reported each number.

Replay is self-contained: the checker materializes the fixture's recorded
file writes before replay (curve.svg, report.md, ...), and tool-written
outputs (the report from `design_report`) are recreated by the replayed call
itself. Only the write-gated `out_dir` arguments are recorded absolute scratch
paths - a fixture replay writes its demo artifacts there, so it needs a
writable scratch dir (any machine works, the path just has to exist; on a
fresh machine re-record or point the scenario's `<scratch>` at a writable
dir).

### Where runs land: `PE_MCP_RUNS_DIR`

The checker writes the live run stream to `latest.ndjson` next to the fixture
(default: `knowledge/demo_dab/runs/latest.ndjson`). To put live runs **and**
fixtures in a separate directory (e.g. outside the repo), set `PE_MCP_RUNS_DIR`
in an `.env` file at the repo root (opencode loads it automatically) or export
it:

```bash
# .env at the repo root
export PE_MCP_RUNS_DIR=/path/outside/repo/demo-runs
```

When set, the default `--fixture` becomes `$PE_MCP_RUNS_DIR/design_fixture.ndjson`
and `latest.ndjson` is written there too (the directory is created on demand).
An explicit `--fixture` always wins over the env var. See also
`.env.example` at the repo root.

### Regenerate a fixture (after a scenario/expectation change)

```bash
# 1. live opencode run (takes ~15-25 min); capture the raw stream
LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps \
  .venv/bin/python scripts/acceptance/checker.py \
    --scenario knowledge/demo_dab/design.md \
    --expectations knowledge/demo_dab/design_expectations.json \
    --fixture knowledge/demo_dab/runs/design_fixture.ndjson
#    (live mode runs `opencode run --auto` and writes knowledge/demo_dab/runs/latest.ndjson)
# 2. promote: minify (drop shell/KB-read noise) + redact the home path
.venv/bin/python scripts/acceptance/promote_fixture.py \
  knowledge/demo_dab/runs/latest.ndjson knowledge/demo_dab/runs/design_fixture.ndjson
```

Then re-run the `--check-fixture` command to confirm the new fixture passes.

## Known limits

- The heavy binary steps (elmer 3D for `viz_publish`, fasthenry, fastcap,
  ngspice, kicad) take minutes; the replayable checker re-runs them through
  `Tools`, so a fixture check is as slow as the slowest step.
- `viz_publish` (LE-Atlas browser data from a 3D elmer run) is intentionally
  NOT in the auto-verified fixture: its esb gate requires an operating point
  built from the run's own inductance matrix, which a live agent cannot derive
  reliably. To demo it, follow the recipe in
  `tests/test_tools.py::test_viz_publish_from_elmer_run` interactively.
