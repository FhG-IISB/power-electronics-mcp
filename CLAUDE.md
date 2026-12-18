# CLAUDE.md

Orientation for Claude Code (and other LLM tool agents) working in this
repository. `AGENTS.md` and the tracked docs (`docs/development/layout.md`,
`docs/development/testing.md`, `CONTRIBUTING.md`) are the normative map; this
file is the quick start plus the conventions that matter on every edit.

## What this repo is

An MCP server for power-electronics design: typed tools (no shell, no arbitrary
code) over a verified in-house physics library. Three layers:

- `power_electronics_mcp/modules/` — the canonical knowledge/physics library.
- `power_electronics_mcp/engine/` — the agent-callable tool layer:
  `<domain>/tools.py` (thin `@_logged` mixins + MCP wrappers) +
  `<domain>/backends/` (solver adapters + analytical routes).
- `power_electronics_mcp/tool_descriptions.py` — THE single source of tool
  descriptions (server.py attaches them; `tests/test_tools.py` asserts the
  registry cannot drift from `ALL_TOOLS`).
- `data/` — seed knowledge base (materials, cores, devices, ngspice recipe).
- `knowledge/demo_dab/` — the self-checking demo scenario + recipes + fixtures.

External solver binaries (elmer, ngspice, kicad-cli, fasthenry, fastcap) are
**optional**: a missing one makes only that step degrade (`ok: false` with a
reason). They are declared in ONE registry: `core/backend.py` (ToolSpec +
`run_tool()`).

## Environment

- Repo venv: `.venv/` (uv-managed). Fresh: `uv sync --dev`, or
  `python -m venv .venv && .venv/bin/pip install -e ".[full]" ruff pytest`.
- Solvers (user-space, no sudo) live in `~/pem-solvers/`; activate with
  `source ~/pem-solvers/env.sh`. Full build guide:
  `docs/development/toolchain.md`. Probe with
  `.venv/bin/python scripts/check_env.py`.
- The server resolves data via `--data` / `$PEM_DATA` and knowledge via
  `--kb` / `$PEM_KNOWLEDGE`; solver binaries via `PEM_<NAME>_PREFIX` or `PATH`.
- Scratch stays OUTSIDE the repo (e.g. `$HOME/tmp`) — never write demo or
  run artifacts into the checkout.

## Commands

```bash
.venv/bin/python -m pytest tests/ -q -k "not slow"        # fast gate (CI)
PEM_ELMER_PREFIX=... PE_MCP_SLOW=1 .venv/bin/python -m pytest tests/ -q   # + slow field tests
.venv/bin/ruff check .
.venv/bin/python scripts/setup.py --no-sync               # regenerate opencode.json
.venv/bin/python scripts/check_env.py                     # solver + module probe
# demo (deterministic, no LLM): drive Tools(kb=data, knowledge=knowledge) per
# knowledge/demo_dab/{design,verify}.md, or replay a fixture:
.venv/bin/python scripts/acceptance/checker.py --scenario knowledge/demo_dab/design.md \
  --expectations knowledge/demo_dab/design_expectations.json \
  --fixture knowledge/demo_dab/runs/design_fixture.ndjson --check-fixture
```

## Rules that matter

1. **Never invent a number.** If a solver is missing or a tool fails, say so —
   do not fabricate a value to make the narrative work.
2. **Tool descriptions live in ONE place** (`tool_descriptions.py`); the tool
   registry in `engine/*/tools.py` (`TOOLS`/`ALL_TOOLS`). Changing a tool name,
   signature or description without the registry/tests breaks CI.
3. **Write boundary.** Seven tools write files, and ONLY into a caller-supplied
   absolute `out_dir` outside the knowledge base. Never add a write path
   outside that gating (`core/_base.py: _require_out_dir / _safe_dest`).
4. **External solvers are found via `core/backend.run_tool()`** — it resolves
   the binary and prepends it to argv. Do not re-implement binary lookup in
   backends.
5. **House rules**: CPU-only work pins `CUDA_VISIBLE_DEVICES`; scratch in a tmp
   area outside the repo; ask before pushing anywhere; keep EPL-2.0 licensing
   and provenance intact (`NOTICE`, `CITATION.cff`).

## Workflows

- Schedule: `scripts/check_env.py` first when a solver-backed test acts up.
- Editing physics: find the module under `modules/`, its tool wrapper under
  `engine/<domain>/tools.py`, and the known-answer test in `tests/test_tools.py`
  — the test is the contract; a behavior change gets one.
- Demo/acceptance: fixtures (`knowledge/demo_dab/runs/*.ndjson`) are recorded
  from live runs; promote new ones with `scripts/acceptance/promote_fixture.py`
  when expectations change.
