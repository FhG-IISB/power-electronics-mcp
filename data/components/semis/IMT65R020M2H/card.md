---
id: comp.semi.IMT65R020M2H
title: "IMT65R020M2H — Infineon SiC-MOSFET 650 V, 20.00 mΩ typ"
type: component
tags: [SiC-MOSFET, HV, Infineon, semiconductor]
status: verified
source: dab5k (2026-11), data from datasheet (see data.yaml `source`)
---
**Key data (typ, 25 °C unless noted):** V_DS,max 650 V · R_DS(on) 20.00 mΩ (max 24.00) · V_th 4.5 V · Q_g 57.0 nC · Q_oss_typ_400V 108.0 nC · package PG-HSOF-8 (TOLL), Kelvin-Source · cooling bottomside

**Files:** `data.yaml` (digitized curves: C_oss/Q_oss/E_oss, R_on(T), 3rd quadrant; schema `components/SCHEMA_de.md`) · `models/own.lib` (own behavioural model, ngspice) · `verification.md` · `img/`

**Models:**
- own: `models/own.lib` — fitted to datasheet (Q_oss/E_oss/R_on(T) ±5 %); no saturation, no V_GS dependence; use for ZVS/charge questions or when vendor model fails. Load via `lepy.devices.model.build('IMT65R020M2H')`, scaled k-parallel variant `lepy.devices.spice_variants.lib_scaled`.
- vendor: `components/semis/_vendor_libs/infineon_coolsic_650v_g2/` — subckt see library — ngspice after syntax patch (arctan→atan); Q_oss transients aborted early (pre-uic)

**Datasheets / documents (blob store, `le-kb-blobs/`):**
- `blob:7f2e1a6e74fb` infineon-imt65r020m2h-datasheet-en.pdf (1.4 MB) — `vendor/raw/infineon/IMT65R020M2H/infineon-imt65r020m2h-datasheet-en.pdf`

**Notes:** Lokale Datei: vendor/raw/infineon/IMT65R020M2H/infineon-imt65r020m2h-datasheet-en.pdf (per WebFetch geladen; curl bekam AWS-WAF-Challenge). Die gewuenschten Typen IMT65R022M2H/033M2H/048M2H existieren nicht; TOLL-G2-Reihe 20/40/50 mOhm gewaehlt (030M2H: 404). Q_rr nicht angegeben, stattdessen Q_fr (forward recovery, inkl. Q_oss). R_th_ja nicht angegeben. Keine Gehaeuse-Parasitics angegeben. Kapazi

**Switching-loss curves (vector, cell-thermal):** `switching.yaml` — E_on/E_off/E_tot vs I_D (Diagram 19) and vs R_G (Diagram 18), Table 6 at T_j 25 °C; no E(T) in the datasheet.

**Gate (gate-drive 2026-11-23):** datasheet has NO V_th(T) diagram (only 25 °C 3.5/4.5/5.6 V at I_D 9.5 mA, tested after +20 V pulse) → V_th,min(T) = 3.5 V + model shift: 2.53 V @150 °C, 2.47 V @175 °C (L3 model: 4.70 → 3.72/3.67 V). Vendor model C_rss +15 % @50 V, +30 % @5–10 V vs DS curve (V1.1), C_iss ≤ 1.6 %. Package L in the model: Lg 4.26, Ls 1.39, Lssk 2.28 nH, each ∥ 1 Ω. Internal R_G 2.50 Ω. Crosstalk: semi.parasitic-turn-on (0 V off fails ≥ 10 V/ns; −3 V recommended).

**Switching-loss LUT (dab-modulation 2026-11):** `swloss_lut.json` in this folder — `lepy.devices.swloss.SwLoss("IMT65R020M2H")`: E_off,ch, E_on,tot over (V, I, T_j)
+ partial-ZVS factor c_p(v_r); vendor L1 model, V_GS +18/−3 V, R_G 1.8/1.8 Ω, L_loop 5 nH, t_dead 100 ns; vs datasheet E_on +53…98 %, E_off +2…32 %. V6 PASS (interpolation ≤ 5 %); absolute values under semi.hard-switching-reservation.
