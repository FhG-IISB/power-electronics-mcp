# Contributing

Thank you for your interest in contributing! This document outlines the development
workflow and quality standards.

## Environment setup

The project manages its environment with [uv](https://docs.astral.sh/uv/). Install it
once, then clone and sync from the committed lock file:

```bash
uv sync      # creates .venv with the dev group from uv.lock
source .venv/bin/activate
```

Without uv, a plain virtualenv works - the editable install pulls lepy from inside the
package (`power_electronics_mcp/lepy`, shipped with the wheel) and the extras from PyPI:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[full]" ruff pytest
```

The heavy field-solver binaries (elmer, ngspice, kicad-cli) are NOT pip-installable and
are not required for the fast suite - tools that need them degrade with a clear error.
`scripts/check_env.py` probes what is available.

## Pre-commit hooks (recommended)

Install the git hooks once per checkout. They run `ruff format`, `ruff check --fix`
and a handful of housekeeping checks (trailing whitespace, large files, YAML/TOML
validity) on every commit:

```bash
.venv/bin/pre-commit install
```

If a hook modifies a file, the commit is aborted - re-stage and commit again. To run
all hooks over the whole repo: `.venv/bin/pre-commit run --all-files`.

## Pre-PR checklist

```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/python -m pytest tests/ -q -k "not slow"          # fast suite
.venv/bin/python -m mkdocs build --strict                   # docs build warning-free
# the recorded demo fixtures must still replay green:
LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps .venv/bin/python scripts/acceptance/checker.py \
  --scenario knowledge/demo_dab/design.md --expectations knowledge/demo_dab/design_expectations.json \
  --fixture knowledge/demo_dab/runs/design_fixture.ndjson --check-fixture
LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps .venv/bin/python scripts/acceptance/checker.py \
  --scenario knowledge/demo_dab/verify.md --expectations knowledge/demo_dab/verify_expectations.json \
  --fixture knowledge/demo_dab/runs/verify_fixture.ndjson --check-fixture
```

## Development workflow

1. **Create a feature branch** from `main`, with a descriptive name.
2. **Implement** following the conventions in `docs/development/` (layout, testing).
3. **Run the checks** above; all must pass.
4. **Commit** with a `type(scope): subject` message (e.g. `feat(fem): ...`,
   `docs(tutorial): ...`).
5. **Open an MR**; run the checks in the Pre-PR checklist before pushing - CI runs on
   GitHub after the repo moves (the house workflows), until then the local gates are
   the gate.
6. Every behavior change gets a test; the suite runs on CPU.

## Release

Follow the release procedure in `CHANGELOG.md`; on GitHub the tag-push workflow builds
the wheel and publishes to PyPI via trusted publishing.
