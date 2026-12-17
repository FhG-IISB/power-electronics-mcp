---
id: comp.material.pc95
title: "Ferrite PC95 — TDK Corporation (PCxx ferrite line, Japan); sold via product.tdk.com"
type: material
tags: [ferrite, MnZn, core-loss, pc95]
status: draft
source: 2026-11, datasheet points in data.yaml
---
**Files:** `data.yaml` (datasheet loss points P_v(f, B̂, T), μ, B_sat; schema in file)  

**Usage:** `from power_electronics_mcp.modules.magnetics.coreloss import ...` loads `data.yaml` by material name ('pc95').
**Known limits:** leave-one-frequency-out error up to ≈20 % → ×1.2 reserve; data ends at the highest datasheet frequency — extrapolation is a risk.
