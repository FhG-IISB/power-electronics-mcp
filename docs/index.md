# power-electronics-mcp

An MCP server for power-electronics design. A local LLM drives **43 typed tools** over
the package's engine library (the verified physics core, formerly `lepy`) - no shell, no
arbitrary code, honest degradation when a solver is missing.

The headline capability is a **self-checking demo**: one scenario designs and verifies a
3 kW isolated DAB converter (core selection, transformer design, core and winding loss,
power stage, gate drive, thermal, efficiency closure, then field solvers, SPICE, layout
and compliance) and ends with a single interactive `demo.html` dashboard showing both
halves - every table, the charts, the KiCad PCB render and the elmer |B| field render.
Recorded fixtures and an acceptance checker prove the demo still passes after changes.

## What you get

- **Typed tools, verified answers** - every value comes from a tool with known-answer
  tests pinned to verified archive values; tools never fabricate results.
- **Honest degrade** - a missing elmer/ngspice/kicad-cli binary returns `ok: false` with
  a reason, never a fake number.
- **Self-contained wheel** - `pip install power-electronics-mcp` ships the lepy library and the
  seed knowledge base (materials, cores, devices) inside the wheel; heavy optional
  capability lives in extras (`field`, `kicad`, `render`, `datasheet`).

See [Installation](getting-started/installation.md) to set up, the
[Quickstart](getting-started/quickstart.md) to run the demo, and the
[Guide](guide/index.md) to extend the toolset.
