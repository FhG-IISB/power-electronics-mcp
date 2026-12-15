---
id: comp.material.n87
title: "Ferrite N87 — TDK/EPCOS SIFERRIT; datasheet curves (vector) + MagNet measured database"
type: material
tags: [ferrite, MnZn, core-loss, n87, magnet, dc-bias]
status: verified
source: 2026-11_potcore-loss D-005 (verification datasheet_n87_vector_curves, magnet_n87_tri_surface_leave_out)
---
**Datasheet:** EPCOS N87 09/06 (distributor copy, TDK site blocks downloads) `blob:3faa313b25c4`. μi 2200, B_s 490/390 mT (25/100 °C),
table P_V (100 °C): 57 kW/m³ (25 kHz, 200 mT), 375 (100 kHz, 200 mT), 390 (300 kHz, 100 mT), 215 (500 kHz, 50 mT).
**Files:** `pv_f_vector.csv` (P_V(f), 25/100 °C, 25/50/100/200 mT, from vector paths, −3.1…+6.6 % vs table; +6.6 % at the 25 kHz curve start),
`pv_T_100k_vector.csv` (P_V(T) at 100 kHz, 25…200 mT; factor P(90 °C)/P(100 °C) = 1.08/1.09/1.02/0.98 at 25/50/100/200 mT).
**MagNet:** `blob:263c0087f6f4` (N87_database.h5, 142 871 points; triangle D = 0.5 near 150 kHz/90 °C: 162/153/126/91 points at
H_DC = 0/15/30/45 A/m, none at 60). Model: `lepy.magnetics.magnet_model.MagnetModel` (fit B̂ ≤ 120 mT: leave-out ≤ 4.4 %).
**Compared at 150 kHz, 90 °C (pot-core inductor):** MagNet sine ≈ datasheet +9 %; see mag.magnet-vs-datasheet.
**See:** mag.magnet-vs-datasheet, comp.material.n97, method.datasheet-vector-curves
