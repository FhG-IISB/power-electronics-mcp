---
name: power-electronics-design
description: >
  Design power-electronics hardware with the power-electronics-mcp package (the
  `power-electronics-mcp` MCP server / `power_electronics_mcp` Python tools).
  Use whenever the task involves magnetics design (inductors, transformers, core
  selection, core loss), a DAB (dual-active-bridge) power stage, SPICE simulation
  or switching losses, thermal design/sinks, layout DRC or creepage, PEEC /
  FastHenry / FastCap parasitics, KiCad planar windings, or verifying a design.
  The tool surface is the 40+ typed MCP tools (magnetics_*, circuit_*, thermal_*,
  layout_*, delivery_*, elmer_*, ngspice_*, ...); the underlying `Tools` class
  from `power_electronics_mcp.server` is importable directly when no MCP server
  is available. Tools are data-parameter-only — there is no shell, no arbitrary
  code execution. Each tool degrades with a clear `ok: false` + reason when an
  external solver (Elmer, ngspice, kicad-cli, fasthenry, fastcap) is missing.
---

# Power-electronics design with power-electronics-mcp

This skill is the pattern for every power-electronics design task. **Read this
file first**, then use the typed tools. The canonical tool contract lives in the
package itself (`power_electronics_mcp.tool_descriptions`); when in doubt about
units or parameters, call the tool — its own description is the source of truth.

## How the tools are organized

| Domain | Tool prefix | Examples |
|---|---|---|
| Magnetics | `magnetics_` | `magnetics_cores`, `magnetics_material`, `transformer_design`, `core_loss_*` |
| Circuit / DAB | `dab_`, `circuit_` | `dab_design_space`, `circuit_*` |
| Thermal | `thermal_` | `thermal_grid`, `thermal_layers`, `elmer_thermal` |
| Layout | `layout_` | `kicad_planar_winding`, layout DRC / creepage |
| Parasitics | `fasthenry_`, `fastcap_` | `fasthenry_parasitics`, `fastcap_capacitance` |
| SPICE | `ngspice_` | `ngspice_dab_sps` |
| Delivery | `viz_`, `design_` | `viz_report`, `design_report`, `design_html` |

## Working pattern

1. **Understand the target first.** Get the specs: power level, input/output
   voltage, frequency, temperature, loss budget, form factor, targets.
2. **Query the knowledge base before inventing numbers.** The `data/` root ships
   verifiable seed facts: ferrite material curves, PQ core geometries, the
   IMT65R020M2H switch data + DPT switching-loss table, a verified ngspice DAB
   recipe. Use the tools to read them (e.g. `magnetics_cores`, `magnetics_material`).
3. **Design the magnetic.** Use `transformer_design` / the magnetics tools: pick
   a core, compute turns / air gap / winding, then close the loop on core loss
   and copper loss (rac / litz). Check the result satisfies the loss budget.
4. **Verify with simulation when available.** The DAB tools + `ngspice_dab_sps`
   run a verified SPICE recipe; `elmer_magnetics` runs a 2D FEM field solve.
   A missing solver degrades with a clear error — report it, do not fake results.
5. **Deliver in the expected artifact.** Use the delivery tools to produce
   `viz_report` / `design_report` (deterministic markdown) or `design_html`
   (one self-contained dashboard).

## Rules

- **Units are explicit.** Every quantity has units in its parameter name
  (`v..._v`, `..._w`, `..._hz`, `..._c`). Pass values in those units, exactly.
- **Data-only parameters.** There is no path, command-string or freeform-code
  parameter anywhere. `out_dir` (used by ~7 write tools) must be an absolute
  path outside the knowledge base — the tools refuse anything else.
- **Report solver degradation honestly.** If an external solver is missing, the
  tool returns `ok: false` with a reason. Never invent a field/SPICE result;
  either run a fallback handled by the tool or say the step cannot run here.
- **Cross-check.** Battery data, loss tables and expectations come from verified
  archives (tests reference them). If your computed number disagrees with a
  recorded reference, flag the discrepancy instead of silently proceeding.
- **Prefer a KB with more data.** The bundled seed `data/` has verified basics;
  a fuller knowledge base (via `--kb`/`PEM_KNOWLEDGE` or a larger `--data`
  root) enables datasheet-touching tools (`datasheet_curves` on PDFs) that
  otherwise degrade.

## Entry points

- MCP: the `power-electronics-mcp` server over stdio (`power-electronics-mcp
  --data <dir> --kb <dir>`); the agent sees 40+ typed tools. Every tool also
  accepts `run_on="server"` to execute on a configured remote endpoint instead
  of locally (`--server-url` / `PEM_SERVER_URL`; default from `PEM_RUN_DEFAULT`)
  — use it for heavy solver steps where the server has the solvers and a bigger
  KB.
- Direct Python when no MCP host is available:

  ```python
  from power_electronics_mcp.server import Tools

  t = Tools("data")  # data root; knowledge defaults to <data>/../knowledge
  print(t.magnetics_cores("pq40_40_tdk", 100e3, 0.1))
  ```

- The repo ships a self-checking demo scenario (`knowledge/demo_dab/`) that
  designs + verifies a 3 kW DAB end-to-end — a good template for a full flow.
