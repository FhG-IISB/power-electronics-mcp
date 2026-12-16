# Installation

## From PyPI

```bash
pip install power-electronics-mcp
```

The core install brings the MCP server, the lepy library and the seed knowledge base
(materials, cores, devices). Optional capability lives in extras - install what you need:

```bash
pip install power-electronics-mcp[full]      # everything Python-side
pip install power-electronics-mcp[field]     # elmer FEM meshing (gmsh, meshio)
pip install power-electronics-mcp[kicad]     # KiCad board generation (kiutils)
pip install power-electronics-mcp[render]    # 3D field renders in demo.html (pyvista)
pip install power-electronics-mcp[datasheet] # PDF datasheet digitising (pdfplumber, tables)
```

A tool that needs a missing extra returns `ok: false` with a message naming the extra -
it never crashes the server.

## External solver binaries

The FEM / SPICE / layout steps call external binaries that are **not pip-installable**:

| Solver      | Used by                          | Detection                          |
|-------------|----------------------------------|------------------------------------|
| elmer-mumps | `elmer_magnetics`, `elmer_thermal` | `LEPY_ELMER_PREFIX` or `PATH`      |
| ngspice     | `ngspice_dab_sps`                | `PATH`                             |
| kicad-cli   | `kicad_planar_winding` DRC/render| `PATH`                             |
| fasthenry / fastcap | parasitics tools         | `PATH`                             |

`scripts/check_env.py` probes what is available. Without a binary the corresponding tool
degrades with a clear error.

## Development checkout

```bash
git clone <this repo> && cd power-electronics-mcp
uv sync                     # or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
source .venv/bin/activate
.venv/bin/python scripts/check_env.py
```
