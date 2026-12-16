# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- MCP server (`power-electronics-mcp`) with typed tools over the verified lepy library: core
  loss (sine / trapezoid / DC-bias / iGSE), transformer design (turns, L_m, MLT),
  winding loss (litz / foil / partial-L), DAB power stage (phase solve, operating
  point, modulation), efficiency closure + heat-sink sizing, ZVS and switch loss,
  gate drive (design + victim), thermal (Zth / spreading / grid / electro-thermal /
  uncertainty), field solvers (elmer magnetics / thermal), parasitics (fasthenry /
  peec / fastcap), SPICE (ngspice DAB), layout (DRC / creepage / kicad planar
  winding), datasheet digitising, and delivery (design_report / design_html /
  viz_report).
- Self-checking demo scenario (`scripts/demo/demo.md`, design + verification in one
  run) with recorded fixtures and an acceptance checker that replays them.
- Packaging: PyPI-ready metadata (EPL-2.0), lean core dependencies + extras
  (field / kicad / render / datasheet), lepy and the seed knowledge base bundled in
  the wheel.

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
