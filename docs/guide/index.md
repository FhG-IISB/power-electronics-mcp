# Guide: how to extend the toolset

## The tool pattern

Every tool is a typed MCP tool. Adding one is a fixed four-step pattern:

1. A `Tools.<name>` method in `src/power_electronics_mcp/server.py` that wraps a lepy entry
   point: validate the inputs (raise `RunnerError` with a clear message), document the
   caveats in the docstring, and return plain values.
2. A `@tool` wrapper in `build_server()` that delegates to the method and converts
   `RunnerError` into `{"ok": false, "error": ...}`.
3. A known-answer test in `tests/test_tools.py` pinned to a verified value.
4. Heavy or optional dependencies are imported lazily inside the method and declared as
   an [extra](../getting-started/installation.md); a missing one surfaces as a
   `RunnerError` naming the extra (handled centrally in `_logged`).

## Extending the knowledge base

`data/` is the seed KB: `components/magnetics/cores/pq/*.yaml` (core geometry),
`components/magnetics/materials/*` (ferrite data), `components/semis/*` (device data +
switching-loss LUTs), `recipes/` (the verified ngspice DAB recipe). Tools resolve the KB
via `$LEPY_KB` or the bundled `data/` inside the wheel. Add a component by adding its
YAML and a known-answer test.

## Honest degradation

- Missing external binary (elmer/ngspice/kicad-cli/fasthenry/fastcap): the tool returns
  `ok: false` with "not installed (set ...)" - never a fabricated result.
- Missing Python extra: a `RunnerError` naming `pip install power-electronics-mcp[<extra>]`.
- Missing KB entry (e.g. a material not in `data/`): a clear "not found" error.

Never add a silent fallback: if a case cannot occur, remove it; if a value is wrong,
fail loudly.
