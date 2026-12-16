# power-electronics-mcp

MCP server for power-electronics design with a local LLM: **typed tools over the
[lepy](libs/lepy/) library**. No shell, no arbitrary code — the trust boundary is the
tool definitions.

```bash
pip install power-electronics-mcp          # core; heavy capability in extras: power-electronics-mcp[full]
```

The wheel bundles the lepy library and the seed knowledge base, so a plain install is
self-contained; external solver binaries (elmer, ngspice, kicad-cli) are optional and
tools degrade with a clear error when missing.

## What's in the box

- **43 typed MCP tools** (magnetics, core loss, transformer design, DAB power stage, gate drive, thermal,
  field solvers via Elmer, SPICE via ngspice, layout DRC/creepage, KiCad, PEEC/FastHenry/
  FastCap parasitics, datasheet digitising, reports). External solver binaries are found
  via a `LEPY_<NAME>_PREFIX` variable or `PATH`, and are optional - a missing one degrades
  that step with a clear error (see [Installation](docs/getting-started/installation.md)).
- **lepy** at `libs/lepy/` — the power-electronics library, canonical in this
  repository.
- **`data/`** — a redistributable seed knowledge base (ferrite materials, PQ cores, the
  IMT65R020M2H switch data, the ngspice DAB recipe): everything the demo and the test
  suite touch. Point `LEPY_KB` at your own KB to use a bigger dataset.
- **One self-checking demo scenario** (`scripts/demo/demo.md`, design +
  verification in a single run) — run the full toolset end to end through
  opencode, or replay the recorded fixtures (see `scripts/demo/README.md`).

## Quickstart

```bash
uv sync --dev                # or: python scripts/setup.py (syncs + writes opencode.json)
python scripts/setup.py --no-sync
python scripts/check_env.py  # probes elmer/ngspice/kicad-cli/fasthenry/fastcap/gmsh
opencode                     # the power-electronics-mcp server is wired up in opencode.json
```

`setup.py` writes `opencode.json` (gitignored; template in `opencode.json.example`) with
auto-detected paths: the repo venv, the bundled `data/` as the knowledge base, and the
Elmer prefix if an install is found.

Start the server standalone with:

```bash
.venv/bin/python -m power_electronics_mcp.cli --kb data      # stdio MCP server
```

The knowledge base resolves from `--kb`, else `$LEPY_KB`, else the bundled `data/`.

## Layout

```
src/power_electronics_mcp/     the MCP server (tools, runner, audit, hardening)
libs/lepy/             the lepy library (canonical source in this repository)
data/                  seed knowledge base (rebuild with scripts/package_data.py)
scripts/setup.py       venv sync + opencode.json generation
scripts/check_env.py   external-solver probe
scripts/acceptance/    fixture replay + live-scenario checker
scripts/demo/          the demo scenario (demo.md) + expectations + fixtures
```

## Safety model

- Every tool is a **fixed lepy entry point** with validated data parameters only. There
  is no script-path, command-string or freeform-code parameter anywhere.
- The agent cannot execute arbitrary Python and has no shell access; the only subprocess
  (ngspice, via `ngspice_dab_sps`) runs a verified recipe with a fixed argv list in a
  private temp dir with a timeout.
- **Write boundary:** five tools (`kicad_planar_winding`, `viz_report`, `design_report`,
  `viz_publish`, `elmer_magnetics`) write files, but ONLY into a caller-supplied
  `out_dir` that is absolute and outside the knowledge base (refused otherwise). Nothing
  else writes anywhere.
- **Hardening knobs (all off by default):** `--audit-log` / `PE_DESIGN_MCP_AUDIT`
  (one JSON line per tool call), `--mem-limit` / `PE_DESIGN_MCP_MEM_LIMIT` (soft
  `RLIMIT_AS`, inherited by the ngspice child), `PE_DESIGN_MCP_SANDBOX=1` (ngspice under
  `bwrap` when available).
- **Threat model:** the LLM is treated as a remote, possibly malicious caller.

## External solvers

The tools degrade honestly (clear `ok: false` + reason) when a solver is missing:

| Solver | Used by | Install hint |
|---|---|---|
| Elmer FEM | `elmer_magnetics`, `elmer_thermal`, `viz_publish` | set `LEPY_ELMER_PREFIX` to an elmer-mumps install |
| ngspice | `ngspice_dab_sps` | on `PATH` (or `/opt/ngspice47/bin`) |
| kicad-cli | `kicad_planar_winding` | on `PATH` (or `~/bin/kicad-cli`) |
| fasthenry2 / fastcap2 | parasitics tools | on `PATH` |
| gmsh | elmer mesh | pip dependency |

`python scripts/check_env.py` probes all of them and prints a table.

## Verification

```bash
ruff check src/ tests/ scripts/
pytest tests/ -k 'not slow'          # fast suite (no LEPY_KB needed; uses data/)
LEPY_ELMER_PREFIX=... PE_MCP_SLOW=1 pytest tests/   # + slow field-solver tests
```

The demo scenarios replay green against the bundled seed:

```bash
LEPY_ELMER_PREFIX=... python scripts/acceptance/checker.py \
  --scenario scripts/demo/design.md \
  --expectations scripts/demo/design_expectations.json \
  --fixture scripts/demo/runs/design_fixture.ndjson --check-fixture
```

## Data and licensing

`data/` holds manufacturer facts (ferrite material curves, core geometries, the
IMT65R020M2H switch data and its DPT switching-loss table, the verified ngspice DAB
recipe) — see `NOTICE` for provenance. Vendor datasheet *documents* are not bundled;
tools that need them (`datasheet_curves` on PDFs) degrade until you provide a KB with
blobs.

## Status

43 tools with known-answer tests, write-gated outputs, hardening knobs, and two
self-checking demo scenarios (design 22/22, verify 14/14). Open-sourced from the
internal le-kb workbench; the full knowledge base stays internal.
