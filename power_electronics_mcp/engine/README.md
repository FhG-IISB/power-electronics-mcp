# Tool modules

The 43 MCP tools are split into two layers:

- **engine/ = the backbone**: general-purpose, converter-agnostic tools. Stable, reusable
  across projects; grows only when a genuinely general capability is added.
- **modules/ = the customized workflows**: converter-specific logic (e.g. the DAB power
  stage) that the user base extends over time. These build on the engine backbone and
  the modules physics library.

Each `engine/<domain>/tools.py` holds the tool surface for its domain: the thin
`@_logged` methods on its mixin class (e.g. `MagneticsTools`) and the MCP wrapper
functions registered in its `TOOLS` list. Implementations that drive an external
solver or an analytical route live in `engine/<domain>/backends/`. `server.py`
composes all mixins into `Tools` and registers every `TOOLS` registry via
`build_server()`; the agent-facing descriptions come from
`power_electronics_mcp/tool_descriptions.py` (single place).

| Module | Tools | Notes |
|---|---|---|
| `magnetics/` (12) | `material_lookup`, `magnetics_cores`, `transformer_design`, `core_loss`, `core_loss_pwl`, `magnetics_bias_loss`, `litz_winding_loss`, `magnetics_foil_loss`, `magnetics_partial_l`, `rac_ladder`, `magnetics_planar`, `elmer_magnetics` | the design core: materials, core geometry, loss models, winding loss, FEM magnetics. Backends: `analytical.py` (iGSE/litz/ladder facade over `coreloss.py`, `litz.py`, `rac_ladder.py`), `axi2d.py`, `openmagnetics.py`, `elmer.py`, `femm.py` (stub) |
| `circuit/` (6) | `efficiency_summary`, `heatsink_sizing`, `devices_zvs`, `switch_loss`, `gatedrive_design`, `gatedrive_victim` | the general converter building blocks: loss closure + efficiency, heatsink, ZVS, device switching loss, gate drive (backbone). The DAB-specific tools moved to `modules/circuit/tools.py` |
| `thermal/` (6) | `thermal_zth`, `thermal_spreading`, `thermal_grid`, `thermal_electrothermal`, `thermal_uncertainty`, `elmer_thermal` | junction temperature and cooling. Backends: `analytical.py` (facade over `spreading.py`, `zth.py`), `elmer.py` |
| `layout/` (7) | `layout_drc`, `layout_creepage`, `kicad_planar_winding`, `fasthenry_parasitics`, `peec_parasitics`, `fastcap_capacitance`, `capacitance_reference` | KiCad PCB layout + compliance checks and parasitic extraction. Backends: `hoer_love.py` (exact partial inductance), `fasthenry.py`, `fastcap.py`, `peec/` (FFT-PEEC solver), `capref.py` (adapter) - each merged physics + run_ adapter |
| `spice/` (0 registered; ngspice execution backend) | - | the general SPICE runner home. The ngspice binary execution lives in `backends/ngspice.py`; the DAB recipe driver lives in `modules/circuit/tools.py`, `ltspice.py` (stub) |
| `delivery/` (6) | `design_report`, `vischeck`, `design_html`, `viz_report`, `datasheet_curves`, `viz_publish` | reports, the interactive dashboard, datasheet digitising, LE-Atlas publish (`backends/pyvista.py`; calls `modules/delivery/viz` + `modules/delivery/datasheet` directly) |

Adding a tool: one thin method on the domain mixin + one wrapper in the same folder's
`tools.py` `TOOLS` list, and one entry in `power_electronics_mcp/tool_descriptions.py`
(the descriptions all live there); put the computation/process route in
`engine/<domain>/backends/` and declare any external binary once in `core/backend.py`.
Physics lives in `modules/`; analytical modules that belong to one domain physically
live in its backends (verified code, excluded from ruff). Removing one: delete from
that one folder. `core/_base.py` holds the shared helpers (`_logged`, `_np`, `_arr`,
`_require_out_dir`, `_safe_dest`, `_missing_extra_message`,
`_patch_signal_for_worker_threads`).
