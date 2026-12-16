# AGENTS.md — power-electronics-mcp

Orientation for humans and AI agents working in this repo - tracked on purpose, so every
clone gets the same map. The normative conventions live in the tracked docs:
`docs/development/layout.md`, `docs/development/testing.md`, `CONTRIBUTING.md`, and the
comments in `pyproject.toml`; this file is the quick map plus the house rules that are
not docs material.

## What this repo is

An MCP server for power-electronics design: a local LLM drives **typed tools** (no shell,
no arbitrary code) over the verified `lepy` library. `libs/lepy/` is the canonical lepy
(no re-vendor script - whatever ships here is the true lepy); `data/` is the seed
knowledge base (materials, cores, devices, the ngspice recipe). The wheel bundles both
lepy and `data/`, so `pip install power-electronics-mcp` works standalone; heavy solver binaries
(elmer, ngspice, kicad-cli) are external and tools degrade with a clear error when
missing.

The public home is `FhG-IISB/power-electronics-mcp` on GitHub (metadata, docs and
citation point there). Development currently happens on the internal GitLab; when the
project moves to GitHub, port `.gitlab-ci.yml` to the house GitHub workflows (ci,
nightly, docs-pages, publish-pypi - see the project-template reference) in the same
commit as the move.

## Environment

- uv: `uv sync` reproduces `uv.lock` (dev group: lepy from `libs/lepy`, gmsh/meshio/
  kiutils, pytest, ruff, build, twine, mkdocs, pre-commit). Without uv:
  `python -m venv .venv && .venv/bin/pip install -e ".[full]" ruff pytest`.
- The MCP server is configured for opencode via `opencode.json` (generated; the example
  is committed). Scripts: `scripts/setup.py`, `scripts/check_env.py`,
  `scripts/acceptance/checker.py` + `promote_fixture.py`, `scripts/demo/`.
- House rules: CPU-only work pins `CUDA_VISIBLE_DEVICES` on every launch; scratch stays
  in a tmp area outside the repo; ask before pushing anywhere.

## Layout rules

Canonical map: `docs/development/layout.md` - repository AND package, one line per
folder.

- `src/power_electronics_mcp/` = the package; `server.py` holds the `Tools` class (implementations)
  and `build_server()` (the MCP `@tool` wrappers). `runner.py`, `hardening.py`,
  `audit.py` support it.
- `libs/lepy/` = the vendored library (its own `pyproject.toml`; imported as `lepy`).
- `data/` = the seed KB, resolved via `$LEPY_KB` or the bundled `data/` inside the wheel.
- `scripts/` = repo maintenance (`acceptance/` checker + fixture promote, `demo/` demo
  scenario, `setup.py`, `check_env.py`).
- `tests/` flat: `test_tools.py` (known-answer tool tests), `test_checker.py` (acceptance
  parser/matcher tests).

## Commands & gates

- Fast gate: `.venv/bin/ruff format . && .venv/bin/ruff check . && .venv/bin/python -m
  pytest tests/ -q -k "not slow"`.
- Slow suite (field solvers): `LEPY_ELMER_PREFIX=... PE_MCP_SLOW=1 .venv/bin/python -m
  pytest tests/ -q`.
- Demo fixtures replay: the two `checker.py --check-fixture` commands in CONTRIBUTING.md.
- Docs: `.venv/bin/python -m mkdocs build --strict` must pass with zero warnings.

## Release flow

1. Bump `version` in `pyproject.toml` and `__version__` in `src/power_electronics_mcp/__init__.py`.
2. CHANGELOG: move `[Unreleased]` under `## [x.y.z] - YYYY-MM-DD`.
3. `git tag vx.y.z && git push && git push --tags` -> the tag pipeline verifies
   tag == version, builds, and publishes via PyPI trusted publishing (see
   `.gitlab-ci.yml`).
4. The PyPI trusted publisher must match owner/repo + job + environment; renaming any of
   them means changing the PyPI side in the same breath.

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
