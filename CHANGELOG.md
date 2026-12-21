# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-21

### Changed

- **Naming**: the knowledge library is now `power_electronics_mcp/modules/` (per
  `engine` → `domains` → `modules`); the agent-callable tool layer stays
  `power_electronics_mcp/engine/`. All tool descriptions now live in ONE canonical
  place: `power_electronics_mcp/tool_descriptions.py` (attached to the MCP schema by
  `server.py`; `tests/test_tools.py` asserts the registry cannot drift from
  `ALL_TOOLS`).
- **Engine restructure**: the vendored physics library was renamed to the in-package
  `power_electronics_mcp/engine/` and reorganized (`circuit/` = dab/gatedrive/devices,
  `solvers/elmer/`, `qa/` = vischeck+verify, `delivery/` = viz+datasheet,
  `common/` = paths+sysguard). The analytical magnetics/layout/thermal modules
  physically moved into the domain backends (e.g. iGSE/litz/ladder →
  `domains/magnetics/backends/`, partial inductance → `hoer_love.py`, spreading/Zth →
  `domains/thermal/backends/`); `femm` and `ltspice` backends added as honest
  not-implemented stubs. Imports change from the old library-rooted modules to
  `power_electronics_mcp.engine` / the new backend homes.

### Added

- MCP server (`power-electronics-mcp`) with typed tools over the verified engine
  library: core
  loss (sine / trapezoid / DC-bias / iGSE), transformer design (turns, L_m, MLT),
  winding loss (litz / foil / partial-L), DAB power stage (phase solve, operating
  point, modulation), efficiency closure + heat-sink sizing, ZVS and switch loss,
  gate drive (design + victim), thermal (Zth / spreading / grid / electro-thermal /
  uncertainty), field solvers (elmer magnetics / thermal), parasitics (fasthenry /
  peec / fastcap), SPICE (ngspice DAB), layout (DRC / creepage / kicad planar
  winding), datasheet digitising, and delivery (design_report / design_html /
  viz_report).
- Self-checking demo scenario (`knowledge/demo_dab/demo.md`, design + verification in one
  run) with recorded fixtures and an acceptance checker that replays them.
- Packaging: PyPI-ready metadata (EPL-2.0), lean core dependencies + extras
  (field / kicad / render / datasheet / openmagnetics), the physics library and the seed knowledge base bundled in
  the wheel.
- `openmagnetics` extra (lazy, declared): PyOpenMagnetics is now an optional dependency
  with a guarded import - `dab/sps.py` and the OpenMagnetics backend import cleanly
  without it.

### Changed

- Tools modularized: the 43 MCP tools moved out of the monolithic `server.py` into a
  per-domain `tools/` package (`magnetics`, `circuit`, `thermal`, `fields`, `layout`,
  `delivery`). Each module keeps its implementations (a `Tools` mixin) and MCP wrappers
  (a `TOOLS` registry) together, so adding/removing a tool touches one file; `server.py`
  is now a thin composition (`class Tools(<mixins>)` + `build_server()` registering all
  `TOOLS`). Tool names, signatures, defaults and descriptions are unchanged, and the
  acceptance fixtures still replay bit-identically.

<!--
Release procedure:
1. Move the entries above under a new "## [x.y.z] - YYYY-MM-DD" header.
2. Bump `version` in pyproject.toml (and `__version__` in the package's __init__.py).
3. Commit, tag `vx.y.z`, push the tag - on GitHub the publish-pypi workflow verifies
   tag == version, builds, and publishes to PyPI via trusted publishing.
-->
