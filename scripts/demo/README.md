# pe-design-mcp demo — run the full toolset end to end

Two self-checking demo scenarios exercise the 38 pe-design-mcp tools in a
coherent 3 kW DAB converter design (400/400 V, n=1, L_sigma 30 uH, 100 kHz,
SiC IMT65R020M2H, PQ40/40 N97):

- **`design.md`** — magnetics, DAB power stage, gate drive, thermal
  (material/core, core loss incl. DC bias and iGSE, litz/foil/planar winding,
  Rac ladder, phase solve, operating point, modulation optimisation, ZVS,
  switch loss, gate drive design + victim, Zth, spreading, grid, electro-
  thermal, uncertainty).
- **`verify.md`** — field solvers, SPICE, layout, delivery
  (elmer magnetics, fasthenry, peec, fastcap, capacitance reference, ngspice
  with the Rac ladder, elmer thermal, layout DRC + creepage, kicad planar
  winding, datasheet curve digitising, viz report + check).

Both run through **opencode with only the typed pe-design-mcp MCP tools** (no
arbitrary shell except the two file-prep steps the scenarios call out: the
level-1 design table and the SVG/report files, which must be created as data).

## Interactive (recommended for a first look)

```bash
cd ~/projects/active/pe-design-mcp
opencode
```

then paste the content of `scripts/demo/design.md` (or `verify.md`) as the
first message. Watch the agent call the tools phase by phase. The scenario
tells it to report every value with units, so the transcript itself is the
demo. Run `verify.md` afterwards for the field/layout/delivery half.

## Replayable (fixture + checker, the "did it pass?" proof)

Each scenario has an expectations file with per-tool bounds and a fixture
recorded from a live run. The checker replays the recorded tool calls through
the local `Tools` instance and verifies every bound plus the numbers the model
reported:

```bash
# check the recorded fixtures (fast - replays the tool calls)
LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps \
  .venv/bin/python scripts/acceptance/checker.py \
    --scenario scripts/demo/design.md \
    --expectations scripts/demo/design_expectations.json \
    --fixture scripts/demo/runs/design_fixture.ndjson --check-fixture

LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps \
  .venv/bin/python scripts/acceptance/checker.py \
    --scenario scripts/demo/verify.md \
    --expectations scripts/demo/verify_expectations.json \
    --fixture scripts/demo/runs/verify_fixture.ndjson --check-fixture
```

Exit 0 = every expected tool was called with in-bounds args, its replayed
result matches the known answers (cross-checks included: `thermal_grid` R vs
`thermal_spreading` R, `dab_operating_point` P_out vs `dab_phi_solve`,
`ngspice_dab_sps` P_out vs the analytic value, peec R vs DC resistance), and
the model reported each number.

### Regenerate a fixture (after a scenario/expectation change)

```bash
# live opencode run (takes ~15-25 min); writes latest.ndjson, then promote it
LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps \
  .venv/bin/python scripts/acceptance/checker.py \
    --scenario scripts/demo/design.md \
    --expectations scripts/demo/design_expectations.json \
    --fixture scripts/demo/runs/design_fixture.ndjson
cp scripts/acceptance/runs/latest.ndjson scripts/demo/runs/design_fixture.ndjson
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
