# Installation

## 1. Install the package

```bash
pip install power-electronics-mcp        # once published to PyPI
# or from a checkout:  pip install -e ".[full]"   (see §4)
```

The core install brings the MCP server, the engine physics library and the seed knowledge base
(materials, cores, devices). Optional Python capability lives in extras:

```bash
pip install power-electronics-mcp[full]      # everything Python-side
pip install power-electronics-mcp[field]     # elmer FEM meshing (gmsh, meshio)
pip install power-electronics-mcp[kicad]     # KiCad board generation (kiutils)
pip install power-electronics-mcp[render]    # 3D field renders in demo.html (pyvista)
pip install power-electronics-mcp[datasheet] # PDF datasheet digitising (pdfplumber, tables)
```

A tool that needs a missing extra returns `ok: false` naming the extra - it never
crashes the server.

## 2. External solver binaries (optional)

The FEM / SPICE / layout steps call external binaries that are **not pip-installable**.
**None of them are required**: a missing binary makes only that step degrade (a clear
`ok: false` or a placeholder in the dashboard) - the design half of the demo and every
analytic tool work without any of them.

### How the tools find a binary: a `LEPY_<NAME>_PREFIX` variable or `PATH`

Every solver is located the same way: if the `LEPY_<NAME>_PREFIX` environment variable
is set, the tool looks for the binary at `<prefix>/bin/<name>` and then `<prefix>/<name>`;
otherwise it searches `PATH`. So a solver is installed when **either** works:

```bash
# option A - put the binary's directory on PATH (see below), e.g. after apt/conda installs
command -v ngspice        # -> /usr/bin/ngspice   (found = installed)

# option B - point the prefix variable at an install that is not on PATH
export LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps    # -> $HOME/opt/elmer-mumps/bin/ElmerSolver
```

| Solver | Used by | Prefix variable | Typical install |
|--------|---------|-----------------|-----------------|
| elmer (ElmerSolver) | `elmer_magnetics`, `elmer_thermal`, field render | `LEPY_ELMER_PREFIX` | `conda install -c conda-forge elmerfem`, or build |
| ngspice | `ngspice_dab_sps` | `LEPY_NGSPICE_PREFIX` | `sudo apt install ngspice` (or conda-forge) |
| kicad-cli | `kicad_planar_winding` DRC + PCB render | `LEPY_KICAD_CLI_PREFIX` | ships with KiCad: `sudo apt install kicad` (or official installer) |
| fasthenry | `fasthenry_parasitics` | `LEPY_FASTHENRY_PREFIX` | build the FastHenry 3.0.1 sources |
| fastcap | `fastcap_capacitance` | `LEPY_FASTCAP_PREFIX` | build the FastCap 3.0.1 sources |

### What "on PATH" means

`PATH` is a colon-separated list of directories your shell searches whenever you (or a
tool) run an executable by name:

```bash
echo $PATH                 # e.g. /home/you/bin:/usr/local/bin:/usr/bin:/bin
export PATH=$HOME/bin:$PATH   # add a directory for this shell session
# persist it: append that line to ~/.bashrc, then open a new shell
command -v ngspice         # prints the path if the directory holds it, nothing if not
```

A solver "on PATH" simply means the directory containing its binary is in that list
(which `apt`/`conda` installs do automatically). The prefix variables exist so you
never have to edit PATH for installs that live elsewhere (e.g. a hand-built elmer or
FastHenry in `~/opt/...`).

### Check what you have

```bash
.venv/bin/python scripts/check_env.py      # prints every solver + python module
.venv/bin/python scripts/check_env.py --json
```

## 3. What the demo needs (layers)

1. **The package + Python deps** (§1) - the engine.
2. **An LLM + an MCP client** (e.g. opencode) - the driver; the demo is an agent
   session that follows `knowledge/demo_dab/demo.md`.
3. **The solvers above** - only for the complete verification half; everything else
   degrades honestly without them.

## 4. Development checkout

```bash
git clone <this repo> && cd power-electronics-mcp
uv sync                                # or: python -m venv .venv && .venv/bin/pip install -e ".[full]" ruff pytest
source .venv/bin/activate
python scripts/setup.py                # writes opencode.json (auto-detects elmer prefix)
.venv/bin/python scripts/check_env.py
```
