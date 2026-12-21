# power-electronics-mcp

MCP server for power-electronics design with a (local) LLM: **typed tools over the
engine physics library**. No shell, no arbitrary code.

```bash
pip install power-electronics-mcp          # core; heavy capability in extras: power-electronics-mcp[full]
```

The wheel bundles the physics library and the seed knowledge base, so a plain install is
self-contained; external solver binaries (elmer, ngspice, kicad-cli) are optional and
tools degrade with a clear error when missing.

## What's in the box

- **44 typed MCP tools** (magnetics, core loss, transformer design, DAB power stage, gate drive, thermal,
  field solvers via Elmer, SPICE via ngspice, layout DRC/creepage, KiCad, PEEC/FastHenry/
  FastCap parasitics, datasheet digitising, reports). External solver binaries are found
  via a `PEM_<NAME>_PREFIX` variable or `PATH`, and are optional - a missing one degrades
  that step with a clear error (see [Installation](docs/getting-started/installation.md)).
- **engine** at `power_electronics_mcp/engine/` — the physics library, vendored
  inside the package (canonical source in this repository). The
  analytical magnetics/layout/thermal modules live under the domain backends.
- **`data/`** — a redistributable seed knowledge base (ferrite materials, PQ cores, the
  IMT65R020M2H switch data, the ngspice DAB recipe): everything the demo and the test
  suite touch. Point `PEM_DATA` (legacy `PEM_KB`) at a bigger data root, or add a
  knowledge root via `--kb`/`PEM_KNOWLEDGE`, to use a larger dataset.
- **One self-checking demo scenario** (`knowledge/demo_dab/demo.md`, design +
  verification in a single run) - run it with the `demo` agent (shell hard-denied,
  MCP tools only) through opencode, or replay the recorded fixtures (see
  `knowledge/demo_dab/README.md`).

## Quickstart

```bash
uv sync --dev                # or: python scripts/setup.py (syncs + writes opencode.json)
python scripts/setup.py --no-sync
python scripts/check_env.py  # probes elmer/ngspice/kicad-cli/fasthenry/fastcap/gmsh
opencode                     # pick the `demo` agent, then paste knowledge/demo_dab/demo.md
```

`setup.py` writes `opencode.json` (gitignored; template in `opencode.json.example`) with
auto-detected paths: the repo venv, the `data/` root, the `knowledge/` root, and the
Elmer prefix if an install is found. The server takes **two roots**: `--data <dir>`
(the tool-facing data: materials, cores, semiconductors) and `--kb <dir>` (the knowledge
root: demo orchestration + recipes).

Start the server standalone with:

```bash
.venv/bin/python -m power_electronics_mcp.cli --data data --kb knowledge   # stdio MCP server
```

The data root resolves from `--data`, else `$PEM_DATA`, else `$PEM_KB`, else the
bundled `data/`; the knowledge root from `--kb`, else `$PEM_KNOWLEDGE`, else
`<data>/../knowledge`.

## Use with any MCP client

It is a **standard stdio MCP server** — usable from VS Code, Claude Desktop,
Cursor, or any MCP host, not just opencode:

```bash
pip install "power-electronics-mcp[full]"
power-electronics-mcp --data /path/to/data --kb /path/to/knowledge
```

See [Use with any MCP client](docs/getting-started/mcp-clients.md) for the
VS Code / Claude Desktop / in-process wiring and the full env-var contract.

## Layout

```
power_electronics_mcp/    the package (repo root, no src/ layer)
  core/          generic infra: backend registry/availability, results schema,
                 jobs, guarded process runner, hardening, audit
  engine/        the tool layer the agent calls: one folder per domain,
                 <domain>/tools.py (MCP tool surface + TOOLS registry) +
                 <domain>/backends/ (solver adapters & analytical routes)
  modules/       the in-house physics/knowledge library
  tool_descriptions.py  all MCP tool descriptions in one place
knowledge/       the demo/skills orchestration (scenario + fixtures + recipes)
data/            seed knowledge base (rebuild with scripts/package_data.py)
scripts/setup.py       venv sync + opencode.json generation
scripts/check_env.py   external-solver probe
scripts/acceptance/    fixture replay + live-scenario checker
```

## Safety model

- Every tool is a **fixed library entry point** with validated data parameters only. There
  is no script-path, command-string or freeform-code parameter anywhere.
- The demo runs under a dedicated `demo` agent whose permissions **hard-deny the shell**
  and scope `read`/`glob` to the repo's demo paths (nothing outside the repo is
  accessible) - opencode permission enforcement, not a prompt instruction. The MCP
  tools themselves accept validated data parameters only, and external solvers run via
  subprocess with fixed argv lists, timeouts and write-gated temp dirs: ngspice (a
  verified recipe), kicad-cli (DRC + PCB render), elmer (ElmerSolver), fasthenry and
  fastcap.
- **Write boundary:** seven tools (`kicad_planar_winding`, `viz_report`, `design_report`,
  `design_html`, `dab_l1_table`, `viz_publish`, `elmer_magnetics`) write files, but ONLY
  into a caller-supplied `out_dir` that is absolute and outside the knowledge base
  (refused otherwise). Nothing else writes anywhere.
- **Hardening knobs (all off by default):** `--audit-log` / `PE_DESIGN_MCP_AUDIT`
  (one JSON line per tool call), `--mem-limit` / `PE_DESIGN_MCP_MEM_LIMIT` (soft
  `RLIMIT_AS`, inherited by the ngspice child), `PE_DESIGN_MCP_SANDBOX=1` (ngspice under
  `bwrap` when available).

## External solvers

The tools degrade honestly (clear `ok: false` + reason) when a solver is missing:

| Solver | Used by | How the tool finds it |
|---|---|---|
| Elmer FEM (ElmerSolver) | `elmer_magnetics`, `elmer_thermal`, `viz_publish`, field render | `PEM_ELMER_PREFIX` or `PATH` |
| ngspice | `ngspice_dab_sps`, `ngspice_converter_transient` (buck/boost) | `PEM_NGSPICE_PREFIX` or `PATH` |
| kicad-cli | `kicad_planar_winding` DRC + PCB render | `PEM_KICAD_CLI_PREFIX` or `PATH` |
| fasthenry | `fasthenry_parasitics` | `PEM_FASTHENRY_PREFIX` or `PATH` |
| fastcap | `fastcap_capacitance` | `PEM_FASTCAP_PREFIX` or `PATH` |
| gmsh, meshio | elmer mesh | pip (the `[field]` extra) |

`python scripts/check_env.py` probes all of them and prints a table.

For short buck/boost waveforms, `ngspice_converter_transient` accepts a topology (`buck` or
`boost`), input voltage, inductance (H), capacitance (F), load resistance (ohms), switching
frequency (Hz), duty, number of periods, and points per period. It returns `time_s`,
`v_out_v`, `v_switch_v`, `i_inductor_a`, and elapsed `seconds`. The circuit is a fixed
voltage-controlled switch and 0.7 V piecewise-linear diode; arbitrary netlists cannot be
submitted through this tool. For example, from Python:

```python
from pathlib import Path
from power_electronics_mcp.server import Tools

result = Tools(Path("data")).ngspice_converter_transient(
    "buck", 24.0, 50e-6, 20e-6, 10.0, 100e3, 0.5, periods=8
)
```

SpicePilot's separate `scripts/compare_converter_transients.py` plots this fixed circuit
against its JAX engine and records backend status/timing. The existing MCP LTspice backend
remains unimplemented; this tool does not silently substitute ngspice for it.

### Installing the external solvers (user-space, no sudo)

All solvers are optional and can be installed **without root** into your home
directory (verified end-to-end on Rocky Linux 8.10 / glibc 2.28): ngspice comes
from conda-forge, Elmer FEM is built from source with CMake, FastHenry/FastCap
are small K&R C builds, and `kicad-cli` runs from an Apptainer container behind
a wrapper. Everything lands under `$PEM_ROOT` (default `$HOME/pem-solvers`, ~6 GB)
and is found via the `PEM_*_PREFIX` variables or `PATH` — no system packages.

```bash
# one-shot: miniforge env with compilers + ngspice + apptainer
mamba create -y -p "$HOME/pem-solvers/env" -c conda-forge \
    python=3.11 pip git make cmake compilers openblas ngspice libglu apptainer

# then: pip install -e ".[full]"        (gmsh/meshio/kiutils/pyvista/...)
# then: build Elmer (serial, -DWITH_MPI=FALSE) and FastHenry/FastCap from source
# then: apptainer pull $PEM_ROOT/images/kicad.sif docker://kicad/kicad:9.0

# finish: point PEM_*_PREFIX at the installs and re-run check_env.py
PEM_ELMER_PREFIX=$HOME/pem-solvers/elmer \
PEM_NGSPICE_PREFIX=$HOME/pem-solvers/env \
PEM_KICAD_CLI_PREFIX=$HOME/pem-solvers \
PEM_FASTHENRY_PREFIX=$HOME/pem-solvers \
PEM_FASTCAP_PREFIX=$HOME/pem-solvers \
  python scripts/check_env.py
```

Every step — the conda env, each source build with the exact flags, the two
flags needed for FastCap on modern glibc, the Apptainer wrapper, and the
`.env` / `opencode.json` wiring — is in
**docs/development/toolchain.md** (a complete copy-paste guide). The tools
degrade cleanly (`ok: false` with a reason) for anything left missing.

## Verification

```bash
ruff check .
pytest tests/ -k 'not slow'          # fast suite (no PEM_DATA/PEM_KB needed; uses data/)
PEM_ELMER_PREFIX=... PE_MCP_SLOW=1 pytest tests/   # + slow field-solver tests
```

The demo scenarios replay green against the bundled seed:

```bash
PEM_ELMER_PREFIX=... python scripts/acceptance/checker.py \
  --scenario knowledge/demo_dab/design.md \
  --expectations knowledge/demo_dab/design_expectations.json \
  --fixture knowledge/demo_dab/runs/design_fixture.ndjson --check-fixture
```

## Knowledge and licensing

`data/` holds manufacturer facts (ferrite material curves, core geometries, the
IMT65R020M2H switch data and its DPT switching-loss table, the verified ngspice DAB
recipe) — see `NOTICE` for provenance. Vendor datasheet *documents* are not bundled;
tools that need them (`datasheet_curves` on PDFs) degrade until you provide a KB with
blobs.

## Status

44 tools with known-answer tests, write-gated outputs, hardening knobs, and two
self-checking demo scenarios (design 27/27, verify 15/15). The public wheel
ships with the seed knowledge base; a fuller knowledge base (datasheets,
additional cores/materials) can be provided via `--data`/`$PEM_DATA`, plus a
knowledge root via `--kb`/`$PEM_KNOWLEDGE`.
