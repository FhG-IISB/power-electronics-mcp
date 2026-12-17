# Guide: how to extend the toolset

## The tool pattern

Every tool is a typed MCP tool. Adding one is a fixed four-step pattern:

1. A `Tools.<name>` method in `power_electronics_mcp/engine/<domain>/tools.py` — the
   mixin class for that domain (e.g. `MagneticsTools` in `engine/magnetics/tools.py`) —
   that wraps an engine entry point: validate the inputs (raise `RunnerError` with a clear
   message), document the caveats in the docstring, and return plain values. The MCP
   description the agent sees comes from `power_electronics_mcp/tool_descriptions.py`
   (one place for all descriptions). Tools that shell out or pick a computation route
   keep the route code in `engine/<domain>/backends/` (analytical facades and solver
   adapters); `core/backend.py` declares every external tool as a `ToolSpec`;
   `core/results.py` maps failures to the dict convention.
2. A wrapper in the same module (first parameter `t`, delegates to `t.<name>`, converts
   `RunnerError` into `{"ok": false, "error": ...}`), added to the module's `TOOLS`
   registry; `build_server()` registers every domain's `TOOLS` automatically.
3. A known-answer test in `tests/test_tools.py` pinned to a verified value.
4. Heavy or optional dependencies are imported lazily inside the method and declared as
   an [extra](../getting-started/installation.md); a missing one surfaces as a
   `RunnerError` naming the extra (handled centrally in `_logged`).

## Extending the knowledge base

`data/` is the seed KB: `magnetics/cores/pq/*.yaml` (core geometry),
`magnetics/materials/*` (ferrite data), `semiconductors/*` (device data +
switching-loss LUTs). Tools resolve the data root via `$PEM_DATA` (legacy `$PEM_KB`)
 or the bundled `data/` inside
the wheel. Add a component by adding its
YAML and a known-answer test.

## Honest degradation

- Missing external binary (elmer/ngspice/kicad-cli/fasthenry/fastcap): the tool returns
  `ok: false` with "not installed (set ...)" - never a fabricated result.
- Missing Python extra: a `RunnerError` naming `pip install power-electronics-mcp[<extra>]`.
- Missing KB entry (e.g. a material not in `data/`): a clear "not found" error.

Never add a silent fallback: if a case cannot occur, remove it; if a value is wrong,
fail loudly.
