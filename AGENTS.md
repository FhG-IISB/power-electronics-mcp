# AGENTS.md — power-electronics-mcp

Orientation for humans and AI agents working in this repo - tracked on purpose, so every
clone gets the same map. The normative conventions live in the tracked docs:
`docs/development/layout.md`, `docs/development/testing.md`, `CONTRIBUTING.md`, and the
comments in `pyproject.toml`; this file is the quick map plus the house rules that are
not docs material.

## What this repo is

An MCP server for power-electronics design: a (possibly local) LLM drives **typed tools** (no shell,
no arbitrary code) that are built on the verified `modules` knowledge library (the custom in-house
physics, formerly vendored as its own library). `power_electronics_mcp/modules/` is the canonical knowledge library
(no re-vendor script - whatever ships here is the true physics); `power_electronics_mcp/engine/`
is the tool layer the agent calls (standalone, self-contained tools that may build on the
`modules` modules but don't have to); `data/` is the seed knowledge base (materials, cores,
devices, the ngspice recipe). The wheel bundles all of it and `data/`, so `pip install
power-electronics-mcp` works standalone; heavy solver binaries (elmer, ngspice, kicad-cli) are
external and tools degrade with a clear error when missing.

The public home is `FhG-IISB/power-electronics-mcp` on GitHub (metadata, docs and
citation point there).

## Environment

- uv: `uv sync` reproduces `uv.lock` (dev group: gmsh/meshio/
  kiutils, pytest, ruff, build, twine, mkdocs, pre-commit). Without uv:
  `python -m venv .venv && .venv/bin/pip install -e ".[full]" ruff pytest`.
- The MCP server is configured for opencode via `opencode.json` (generated; the example
  is committed). Scripts: `scripts/setup.py`, `scripts/check_env.py`,
  `scripts/acceptance/checker.py` + `promote_fixture.py`, `knowledge/demo_dab/`.
- House rules: CPU-only work pins `CUDA_VISIBLE_DEVICES` on every launch; scratch stays
  in a tmp area outside the repo; ask before pushing anywhere.

## Layout rules

Canonical map: `docs/development/layout.md` - repository AND package, one line per
folder.

- `power_electronics_mcp/` = the package, at repo root (no `src/` layer).
  - `core/` = generic infra, domain-independent: `backend.py` (ToolSpec registry for
    every external binary + `run_tool()` spawn path), `results.py` (result dict schema +
    SolverError taxonomy), `jobs.py` (long-run submit/status/result), `runner.py`
    (guarded subprocess), `hardening.py` (RLIMIT/bwrap), `audit.py`, `_base.py`
    (shared `_logged`, write-gating).
  - `tool_descriptions.py` = THE canonical MCP tool descriptions (one dict mapping
    every tool name to what it does; server.py attaches these to the MCP schema;
    tests/test_tools.py asserts the registry cannot drift from ALL_TOOLS).
  - `engine/` = the agent-callable tool layer: one folder per
    domain, each `<domain>/tools.py` is a standalone MCP tool module (thin `@_logged`
    mixin, wrappers, TOOLS registry) + `<domain>/backends/` with the concrete routes
    behind the tools: solver adapters (elmer.py, ngspice.py, kicad...), analytical
    facades (analytical.py) and the analytical physics moved out of the knowledge
    library (coreloss.py, litz.py, rac_ladder.py, hoer_love.py, spreading.py,
    zth.py, peec/) or future stubs (femm.py, ltspice.py).
  - `modules/` = the custom in-house knowledge/physics library (formerly a separate vendored library, then
    `engine/`, then `domains/`; imported as `power_electronics_mcp.modules`).
    Self-contained, verified building blocks: `magnetics/ layout/ thermal/` (analytical
    modules physically moved into the engine backends), `circuit/` (dab, gatedrive,
    devices), `solvers/elmer/`, `qa/` (vischeck, verify), `delivery/` (viz, datasheet),
    `common/` (paths, sysguard). May build on engine backends where moved code lives,
    but does not have to.
- `data/` = the seed KB, resolved via `$PEM_KB` or the bundled `data/` inside the wheel.
- `scripts/` = repo maintenance (`acceptance/` checker + fixture promote, `demo/` demo
  scenario, `codemod/` layout restructure scripts, `setup.py`, `check_env.py`).
- `tests/` flat: `test_tools.py` (known-answer tool tests), `test_checker.py` (acceptance
  parser/matcher tests).

## Commands & gates

- Fast gate: `.venv/bin/ruff format . && .venv/bin/ruff check . && .venv/bin/python -m
  pytest tests/ -q -k "not slow"`.
- Slow suite (field solvers): `PEM_ELMER_PREFIX=... PE_MCP_SLOW=1 .venv/bin/python -m
  pytest tests/ -q`.
- Demo fixtures replay: the two `checker.py --check-fixture` commands in CONTRIBUTING.md.
- Docs: `.venv/bin/python -m mkdocs build --strict` must pass with zero warnings.

## Release flow

1. Bump `version` in `pyproject.toml` and `__version__` in `power_electronics_mcp/__init__.py`.
2. CHANGELOG: move `[Unreleased]` under `## [x.y.z] - YYYY-MM-DD`.
3. `git tag vx.y.z && git push && git push --tags` - on GitHub the tag triggers the
   publish-pypi workflow, which verifies tag == version, builds, and publishes via
   PyPI trusted publishing.
4. The PyPI trusted publisher must match owner/repo + workflow + environment; renaming
   any of them means changing the PyPI side in the same breath.

## License - REVISIT BEFORE THE FIRST PUBLIC RELEASE

EPL-2.0 is the house default, kept "for now" - a placeholder decision, not a considered
one for this project. Before the first public release, decide the license deliberately.
If it changes, change all three together: `LICENSE` (full text), `pyproject.toml`
(`license =` SPDX expression, PEP 639 - never duplicated as a classifier), and
`CITATION.cff` (`license:`).

## Git discipline

- Commit style: `type(scope): subject` - e.g. `feat(fem): ...`, `fix(tutorial): ...`,
  `docs: ...`, `test: ...`, `refactor(layout): ...`.
- Commit locally; ask before adding a remote or pushing anywhere.
