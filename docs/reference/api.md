# API reference

The MCP server exposes **43 typed tools**, grouped by domain. All results are `dict`s;
a failure returns `{"ok": false, "error": "..."}` with the reason. Tools with optional
dependencies name the extra in the error when it is missing.

## Materials and cores

`material_lookup` · `magnetics_cores` · `transformer_design`

## Core loss

`core_loss` (sine / trapezoid) · `core_loss_pwl` (iGSE) · `magnetics_bias_loss` (DC bias)

## Winding loss and parasitics

`litz_winding_loss` · `magnetics_foil_loss` · `magnetics_partial_l` · `rac_ladder` ·
`magnetics_planar`

## DAB power stage

`dab_phi_solve` · `dab_operating_point` · `dab_modulation` · `dab_design_space` ·
`dab_l1_table` · `efficiency_summary` · `heatsink_sizing`

## Devices and gate drive

`devices_zvs` · `switch_loss` · `gatedrive_design` · `gatedrive_victim`

## Thermal

`thermal_zth` · `thermal_spreading` · `thermal_grid` · `thermal_electrothermal` ·
`thermal_uncertainty`

## Field solvers and parasitics (extra: `field`)

`elmer_magnetics` · `elmer_thermal` · `fasthenry_parasitics` · `peec_parasitics` ·
`fastcap_capacitance` · `capacitance_reference`

## SPICE (external ngspice)

`ngspice_dab_sps`

## Layout and compliance

`layout_drc` · `layout_creepage` · `kicad_planar_winding` (extra: `kicad`)

## Datasheet digitising (extra: `datasheet`)

`datasheet_curves`

## Delivery

`design_report` · `vischeck` · `design_html` (extra: `render`) · `viz_report` ·
`viz_publish`
