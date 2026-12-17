---
id: comp.semi.IMT65R020M2H
title: "IMT65R020M2H — Infineon SiC MOSFET 650 V, 20.00 mΩ typ"
type: component
tags: [SiC-MOSFET, HV, Infineon, semiconductor]
status: verified
source: 2026-11, data from datasheet (see data.yaml `source`)
---
**Key data (typ, 25 °C unless noted):** V_DS,max 650 V · R_DS(on) 20.00 mΩ (max 24.00) · V_th 4.5 V · Q_g 57.0 nC · Q_oss_typ_400V 108.0 nC · package PG-HSOF-8 (TOLL), Kelvin source · cooling bottomside

**Files:** `data.yaml` (digitized curves: C_oss/Q_oss/E_oss, R_on(T), 3rd quadrant) · `models/own.lib` (own behavioural model, ngspice) · `verification.md` · `img/`

**Models:**
- own: `models/own.lib` — fitted to datasheet (Q_oss/E_oss/R_on(T) ±5 %); no saturation, no V_GS dependence; use for ZVS/charge questions or when vendor model fails. Load via `power_electronics_mcp.modules.circuit.devices.model.build('IMT65R020M2H')`, scaled k-parallel variant `power_electronics_mcp.modules.circuit.devices.spice_variants.lib_scaled`.
- vendor: Infineon CoolSiC 650 V G2 library (subckt) — ngspice after syntax patch (arctan→atan); Q_oss transients aborted early (pre-uic)

**Datasheets / documents:**
- infineon-imt65r020m2h-datasheet-en.pdf (1.4 MB) — Infineon IMT65R020M2H datasheet, Rev 2.1

**Notes:** Local file (loaded via WebFetch; curl hit an AWS-WAF challenge). The requested types IMT65R022M2H/033M2H/048M2H do not exist; TOLL-G2 series 20/40/50 mOhm chosen (030M2H: 404). Q_rr not specified; Q_fr (forward recovery, incl. Q_oss) given instead. R_th_ja not specified. No package parasitics given. Capacitances measured at f = 250 kHz.

**Switching-loss curves (vector):** `switching.yaml` — E_on/E_off/E_tot vs I_D (Diagram 19) and vs R_G (Diagram 18), Table 6 at T_j 25 °C; no E(T) in the datasheet.

**Gate (2026-11-23):** datasheet has NO V_th(T) diagram (only 25 °C 3.5/4.5/5.6 V at I_D 9.5 mA, tested after +20 V pulse) → V_th,min(T) = 3.5 V + model shift: 2.53 V @150 °C, 2.47 V @175 °C (L3 model: 4.70 → 3.72/3.67 V). Vendor model C_rss +15 % @50 V, +30 % @5–10 V vs DS curve (V1.1), C_iss ≤ 1.6 %. Package L in the model: Lg 4.26, Ls 1.39, Lssk 2.28 nH, each ∥ 1 Ω. Internal R_G 2.50 Ω. Crosstalk: 0 V off fails ≥ 10 V/ns; −3 V recommended.

**Switching-loss LUT (2026-11):** `swloss_lut.json` in this folder — `power_electronics_mcp.modules.circuit.devices.swloss.SwLoss("IMT65R020M2H")`: E_off,ch, E_on,tot over (V, I, T_j)
+ partial-ZVS factor c_p(v_r); vendor L1 model, V_GS +18/−3 V, R_G 1.8/1.8 Ω, L_loop 5 nH, t_dead 100 ns; vs datasheet E_on +53…98 %, E_off +2…32 %. Interpolation ≤ 5 % (PASS); treat absolute values with a hard-switching reserve.
