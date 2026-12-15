---
id: comp.material.n97
title: "Ferrite N97 — TDK; datasheet vector curves P_V(f) at 25/100 °C (verified, CurveModel), 4 table points, μ_i(T) and μ_a(B̂) curves; no MagNet data"
type: material
tags: [ferrite, MnZn, core-loss, n97]
status: verified
source: dab5k (2026-11); potcore-loss D-002 (curves from vector paths, verification datasheet_n97_vector_curves)
---
**Files:** `data.yaml` (table points, μ, B_sat, H_c, ρ — all confirmed on the datasheet p.2), **`mu_i_T.csv`** (μ_i(T) −40…234 °C from vector paths, ±30; μ_i 2295 at 25 °C, **4060 at 100 °C**, peak 4845 at 217 °C), **`mu_a_B.csv`** (μ_a(B̂) 100–421 mT at 25/100 °C, f < 10 kHz, ±60; ≈ 5600 at 100 °C, 100–250 mT), **`pv_f_vector.csv`** (T_C, B_T, f_Hz, Pv_W_m3: datasheet P_V(f) curves at 25/100 °C for
12.5/25/50/100/200/300 mT, read from the PDF's vector paths, −1…−3.4 % vs. the table values).  
**Use:** `CurveModel(f, B, Pv)` in `lepy.magnetics.coreloss_map` (local α, β per amplitude); at 150 kHz/100 °C β rises 2.41 → 2.76 (25 → 200 mT)
→ a single Steinmetz fit errs up to 17 %.  

**Usage:** `from lepy.magnetics.coreloss import ...` loads `data.yaml` by material name ('n97').
**Known limits:** see knowledge card `mag.coreloss-interpolation` (leave-one-frequency-out error up to ≈20 % → ×1.2 reserve); data ends at the highest datasheet frequency — extrapolation is a risk.

**Datasheets (blob store):**
- `blob:84aabe612584` pdf-n97.pdf (0.4 MB) — `vendor/incoming/pdf-n97.pdf`
