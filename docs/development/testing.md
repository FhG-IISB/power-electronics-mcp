# Testing

## Layers

- **`tests/test_tools.py`** - known-answer tests for every tool, pinned to verified
  archive values (core loss pilots, the cycle_vec DAB model, the ngspice reference,
  elmer/peec/fastcap results). This is the contract: a behavior change gets a test here.
- **`tests/test_checker.py`** - unit tests for the acceptance NDJSON parser, the
  arg/text matchers, and the fixture-replay logic.
- **`tests/test_runner.py`** (if present) - runner/hardening behavior.

## Running

```bash
.venv/bin/python -m pytest tests/ -q -k "not slow"      # fast gate (CI)
LEPY_ELMER_PREFIX=$HOME/opt/elmer-mumps PE_MCP_SLOW=1 \
  .venv/bin/python -m pytest tests/ -q                   # + slow field-solver tests
```

Slow tests (3D elmer solves, ~minutes) are skipped unless `PE_MCP_SLOW=1` is set; they
are never part of the MR gate. The `slow` marker is registered in `pyproject.toml`.

## The demo fixture gate

The demo scenario's recorded tool calls (fixtures) are replayed deterministically through
the local `Tools` instance and checked against per-tool expectations - see the
[Quickstart](../getting-started/quickstart.md). The checker tolerates the model's
trial-and-error within a live run (it picks the first recorded attempt whose replayed
result satisfies the expectations) and parses human formatting (SI prefixes,
split-cell scientific notation).

Regenerating a fixture after a scenario/expectation change: run the live opencode
scenario (writes `latest.ndjson`), then promote it with
`scripts/acceptance/promote_fixture.py` (minify + redact) - see
`knowledge/demo_dab/README.md`.
