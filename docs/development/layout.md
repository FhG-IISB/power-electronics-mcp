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
  src/power_electronics_mcp/  # the package - see below
  libs/lepy/          # the vendored lepy library (its own pyproject; imported as `lepy`)
  data/               # the seed knowledge base (materials, cores, devices, recipes)
  tests/              # flat: test_<file>.py per area; fixtures live in scripts/demo/runs/
  docs/               # the mkdocs site - fixed sections, see below
  scripts/            # repo maintenance: acceptance/ (checker + promote), demo/, setup, check_env
```

- **docs/ sections are fixed** - one per reader question: `getting-started/` (install,
  first success), `guide/` (how to extend), `reference/` (API), `development/` (the
  conventions themselves). A new page goes in the section that answers the reader's
  question; `mkdocs.yml` nav updates in the same commit.
- **One concept per folder at every level.** Lowercase names: hyphens in docs paths,
  underscores in Python.

## The `power_electronics_mcp` package

```
src/power_electronics_mcp/
  __init__.py   __version__ + one-line summary
  server.py     composed Tools class + build_server()/serve()
  tools/        per-domain modules: mixin implementations + MCP wrappers + TOOLS registry
    _base.py      shared helpers (_logged, _np, _require_out_dir, ...)
    magnetics.py  material/cores/core-loss/winding/transformer (MagneticsTools)
    circuit.py    DAB power stage + gate drive (CircuitTools)
    thermal.py    thermal (ThermalTools)
    fields.py     elmer/fasthenry/fastcap/ngspice + viz (FieldsTools)
    layout.py     DRC/creepage/planar winding (LayoutTools)
    delivery.py   reports/dashboard/datasheet (DeliveryTools)
  runner.py     RunnerError + subprocess runner helpers
  hardening.py  RLIMIT / bwrap sandbox knobs
  audit.py      per-call audit log
  cli.py        power-electronics-mcp --kb <dir> (stdio MCP transport)
  py.typed      ships with the wheel
```

### Rules

- The MCP tool list is the public API: every `Tools.<name>` method has a matching wrapper
  in the same domain module's `TOOLS` registry; `build_server()` registers all of them
  from the composed `Tools` class, so the list cannot drift - the acceptance checker
  enumerates it.
- Heavy optional imports stay inside methods (lazy), never at module top - a lean core
  install must import cleanly (enforced by a blocked-import test).
- `libs/lepy/` is canonical: it is edited in place here, never re-vendored from
  elsewhere.
- `data/` resolves via `$LEPY_KB` or the bundled `power_electronics_mcp/data` inside the wheel.

### Keeping this page true

Every layout decision lands here as one line, before or with the code - the page is the
map new contributors read first. When a module moves, move its line.
