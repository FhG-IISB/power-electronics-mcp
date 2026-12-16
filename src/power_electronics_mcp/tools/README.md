# Tool modules

The 43 MCP tools live in per-domain modules under `src/power_electronics_mcp/tools/`.
Each module holds both layers of its tools together: the implementation methods on its
mixin class (e.g. `MagneticsTools`) and the MCP wrapper functions registered in its
`TOOLS` list. `server.py` composes all mixins into `Tools` and registers every `TOOLS`
registry via `build_server()`.

| Module | Tools | Notes |
|---|---|---|
| `magnetics.py` (11) | `material_lookup`, `magnetics_cores`, `transformer_design`, `core_loss`, `core_loss_pwl`, `magnetics_bias_loss`, `litz_winding_loss`, `magnetics_foil_loss`, `magnetics_partial_l`, `rac_ladder`, `magnetics_planar` | the design core: materials, core geometry, loss models, winding loss |
| `circuit.py` (11) | `dab_phi_solve`, `dab_operating_point`, `dab_modulation`, `dab_design_space`, `dab_l1_table`, `efficiency_summary`, `heatsink_sizing`, `devices_zvs`, `switch_loss`, `gatedrive_design`, `gatedrive_victim` | DAB power stage, loss + efficiency, heatsink, gate drive |
| `thermal.py` (5) | `thermal_zth`, `thermal_spreading`, `thermal_grid`, `thermal_electrothermal`, `thermal_uncertainty` | junction temperature and cooling |
| `fields.py` (8) | `elmer_magnetics`, `elmer_thermal`, `fasthenry_parasitics`, `peec_parasitics`, `fastcap_capacitance`, `capacitance_reference`, `ngspice_dab_sps`, `viz_publish` | field solvers + SPICE; the solver-heavy ones need `LEPY_<NAME>_PREFIX` or PATH |
| `layout.py` (3) | `layout_drc`, `layout_creepage`, `kicad_planar_winding` | KiCad PCB layout + compliance checks (extra `kicad`, `kicad-cli` on PATH) |
| `delivery.py` (5) | `design_report`, `vischeck`, `design_html`, `viz_report`, `datasheet_curves` | reports, the interactive dashboard, datasheet digitising (extra `datasheet`) |

Adding a tool: one method on the domain mixin + one wrapper in the same module's
`TOOLS` list. Removing one: delete both from that one file. `_base.py` holds the shared
helpers (`_logged`, `_np`, `_arr`, `_require_out_dir`, `_safe_dest`,
`_missing_extra_message`, `_patch_signal_for_worker_threads`).
