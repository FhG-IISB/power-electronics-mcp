---
id: comp.cores.pq
title: PQ cores true to the vendor drawing — TDK PQ 50/50 and PQ 40/40 (YAML + lepy.magnetics.cores.PQCore)
type: component
tags: [core, pq-core, geometry, tdk, ferrite, n97, library, drawing]
status: verified
source: "verified by pq40-leakage-xfmr V1/V2 (loader test per YAML, A_L 3D +5.2/+3.1 % explained, OM effective parameters identical); 2026-11_potcore-loss D-019, TDK PQ 50/50 drawing FPK0480-T (10/22); pq40-leakage-xfmr D-003, TDK PQ 40/40 drawing FPK0478-H, coil former FPK0430-S-E"
---
**Datasheets:** TDK PQ 50/50 `blob:ffabe881d0ff`; TDK PQ 40/40 core B65883A + coil former B65884E `blob:193212d638f9`; Ferroxcube PQ50/50 `blob:2cd7eeb556b9`, PQ40/40 `blob:5b573316a2f9` (Ferroxcube: dimension table only, drawing is an image, coil former only an ordering code; sizes differ from TDK: 50/50 A 51 vs 50, 40/40 A 41.5 vs 40.5).
**New core (pq40-leakage-xfmr):** `datasheet-extractor` with the 50/50 YAML as template (+ loader path in the prompt) → `name:` + `derived_dimensions.x_tip.value_used`; TDK prints all drawing labels as image (pdftotext only finds effective parameters/A_L) → re-read the escalated digits on a render. `PQCore.from_yaml` reads every size from the YAML (the 50/50 numbers were hard-coded until 2026-11-21); `tests/test_cores.py` checks every `pq*_tdk.yaml`.
**PQ 40/40 TDK** `pq40_40_tdk.yaml`: A 40.5, C 28, E 37, F ø14.9, G ≥ 28 (x_tip 14.0 used: drawing scale 13.6 lies below the printed min), 2B 39.8, 2D 29.5; A_e 189, A_min 174 (= post 174.4), l_e 93, V_e 17580, N97 A_L 4500 nH (μ_e 1755). Coil former: tube ø17.5 outer, winding height 25.4, A_N 309 (TDK counts the flared flange corners; axisymmetric winding depth to the leg arc ≈ 9.75 mm). Mass from contour 100 g vs ≈ 90 g (+11 %; 50/50 +8 %): undimensioned roundings → use datasheet V_e for losses.
**Data:** `pq50_50_tdk.yaml` — every printed dimension (A 50, C 32, E 44, G ≥ 31.5, F ø20, 2B 50, 2D 36.1) with tolerance and meaning,
outline construction in Q1 (plate with window cut-out, legs with arc R = E/2 and leg tip x = G/2), effective parameters, A_L table.
TDK does **not** dimension the slanted window cut-out of the plate → scaled from the drawing (±0.2 mm, `unclear: true`).
**Code:** `lepy.magnetics.cores.PQCore.from_yaml(...)` → `plate()`, `leg()` (Outline: inside, project, area_q1), `report()`.
**Checks:** post 314.2 mm² = A_min 314; legs 327 mm²; mass with ρ 4.85 g/cm³ 204 g vs "≈ 190 g" (+7 %, cut-out probably larger;
IEC 63093-13 would settle it). Vendor STEP (user library, `blob:6bca77dd7c70`) fuses core and coil former → not usable as reference.
**FEM (use this, no own mesh decisions):** `lepy.magnetics.rev3d.for_core(PQCore.from_yaml(...), conductors, mu_r)` → body-fitted revolved prisms with the drawing outline (smooth surfaces, core volume −0.26 %, pq-leakage-xfmr D-013); viewer geometry `lepy.magnetics.pq_rev3d.viewer_geom`. Neck of the plate cut-out lies 0.28 mm from the post → mesh compression capped (B-010). Origin: archive/2026-11_potcore-loss fem3d/pq3d.py.
**See:** method.new-standard-core (checklist for the next size), method.standard-part-geometry, mag.revolved-prism-relabel
