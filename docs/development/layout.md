# Layout

Two levels, one rule each: a folder appears when the content outgrows the file or files
inside it, and a folder's name says what it holds. One line per entry below.

## Repository

```
<root>/
  pyproject.toml      # ALL project config: packaging, ruff, pytest markers, uv sources
  mkdocs.yml          # docs site config
  README.md           # front door: what it is, quickstart, conventions summary
  AGENTS.md           # agent orientation - quick map; normative rules in docs/development/
  power_electronics_mcp/  # the package, at repo root (no src/ layer) - see below
  data/               # the seed knowledge base: magnetics/ (cores, materials) and
                      # semiconductors/ (devices) - the pure data
  knowledge/          # the orchestration/skills dir: demo_dab/ (scenario + fixtures)
                      # and its recipes/ - workflows AND additional scripts
  tests/              # flat: test_<file>.py per area; fixtures live in knowledge/demo_dab/runs/
  docs/               # the mkdocs site - fixed sections, see below
  scripts/            # repo maintenance: acceptance/ (checker + promote), setup, check_env, codemod/
```

- **docs/ sections are fixed** - one per reader question: `getting-started/` (install,
  first success), `guide/` (how to extend), `reference/` (API), `development/` (the
  conventions themselves). A new page goes in the section that answers the reader's
  question; `mkdocs.yml` nav updates in the same commit.
- **One concept per folder at every level.** Lowercase names: hyphens in docs paths,
  underscores in Python.

## The `power_electronics_mcp` package

```
power_electronics_mcp/
  __init__.py   __version__ + one-line summary
  server.py     composed Tools class + build_server()/serve()
  cli.py        power-electronics-mcp --data <dir> --kb <dir> (stdio MCP transport)
  tool_descriptions.py  THE canonical MCP tool descriptions (single dict, name -> what
                         the tool does; server.py attaches to the MCP schema; a test
                         asserts it cannot drift from ALL_TOOLS)
  py.typed      ships with the wheel
  core/         generic infra, domain-independent
    backend.py    ToolSpec + REGISTRY of every external binary (name, binaries, prefix
                  env, timeout, sandbox/guard flags, python-module deps); availability();
                  run_tool() - the canonical spawn path
    results.py    shared result schema {"ok", "error", "diagnostics"} + SolverError taxonomy
                  (MissingTool / ToolTimeout / ToolFailed / ConvergenceError / PhysicsError)
    jobs.py       submit/status/result for long-running tool calls (worker threads)
    runner.py     guarded subprocess runner + _resolve_bin (learner of the prefix env vars)
    hardening.py  RLIMIT_AS + ngspice bwrap sandbox shim
    audit.py      per-call audit log
    _base.py      shared tool-surface helpers (_logged, _require_out_dir, _safe_dest, ...)
  engine/         the agent-callable tool layer (formerly domains/): one folder per
                  domain; each <domain>/tools.py is a STANDALONE MCP tool module (thin
                  @_logged methods, wrappers, TOOLS registry) + backends/ with the
                  concrete routes behind the tools
    magnetics/    tools.py + backends/{analytical.py, elmer.py, axi2d.py,
                  openmagnetics.py, coreloss.py, litz.py, rac_ladder.py, femm.py(stub)}
    spice/        tools.py + backends/{ngspice.py, ltspice.py(stub)}
    circuit/      tools.py + backends/analytical.py (DAB/gatedrive/devices facade)
    thermal/      tools.py + backends/{analytical.py, elmer.py, spreading.py, zth.py}
    layout/       tools.py + backends/{capref.py, hoer_love.py, fasthenry.py,
                  fastcap.py, peec/}  (fasthenry/fastcap/peec = physics + run_ adapter)
    delivery/     tools.py + backends/pyvista.py (calls modules/delivery directly)
  modules/        the custom in-house knowledge/physics library (formerly a separate vendored library, then
                  engine/, then domains/; verified, never re-vendored, excluded from ruff)
    magnetics/    cores, materials, core loss map, magnet model; analytical spin-off
                  moved to the engine backends (axi2d, coreloss, litz, rac_ladder,
                  openmagnetics)
    layout/       drc, spacing, stackmesh, elmercap; partial/fasthenry/fastcap/peec
                  moved to the engine backends (hoer_love.py, fasthenry.py, ...)
    thermal/      elmerheat, grid, electrothermal, convection, uncertainty, layers;
                  spreading/zth moved to the engine backends (analytical route)
    circuit/      dab/, gatedrive/, devices/ (DAB analytics, device models, loss LUTs)
    solvers/      elmer/ (runner, sifcheck, magcheck physics gates)
    qa/           vischeck/ + verify.py (text checks of generated artifacts)
    delivery/     viz/ + datasheet/ (LE-Atlas data sets, SVG datasheet digitising)
    common/       paths.py (data/knowledge root resolution) + sysguard.py (resource guard)
```

- Engine tools are standalone and callable by the agent; they may build on the
  `modules/` knowledge modules (or on `engine` backends that physically hold moved
  analytical code) but do not have to.

- Tool descriptions live in ONE place: `power_electronics_mcp/tool_descriptions.py`.
  Every registered tool must be present (tests/test_tools.py enforces it).

- The MCP tool list is the public API: every `Tools.<name>` method has a matching wrapper
  in the same domain module's `TOOLS` registry; `build_server()` registers all of them
  from the composed `Tools` class, so the list cannot drift - the acceptance checker
  enumerates it.
- Backend policy lives in `core/backend.py` (the `ToolSpec` declares binaries, prefix
  env, sandbox and guard flags once); process code never re-discovers binaries or spawns
  ad-hoc - `core/backend.run_tool()` is the single spawn path.
- Heavy optional imports stay inside methods (lazy), never at module top - a lean core
  install must import cleanly (enforced by a blocked-import test).
- `power_electronics_mcp/engine/` is canonical: it is edited in place here, never
  re-vendored from elsewhere. The analytical modules of `magnetics`/`layout`/`thermal`
  physically live in the domain backends (verified code; excluded from ruff).
- `data/` resolves via `$PEM_DATA` (legacy `$PEM_KB`) or the bundled
  `power_electronics_mcp/data` inside the
  wheel.

### Keeping this page true

Every layout decision lands here as one line, before or with the code - the page is the
map new contributors read first. When a module moves, move its line.
