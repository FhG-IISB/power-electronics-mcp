---
id: comp.material.n49
title: "Ferrite N49 — TDK high-frequency ferrite; 3 datasheet points 300–1000 kHz (draft) + MagNet measured triangle/sine data (MagnetModel)"
type: material
tags: [ferrite, MnZn, core-loss, n49]
status: draft
source: 2026-11, datasheet points in data.yaml
---
**Files:** `data.yaml` (datasheet loss points P_v(f, B̂, T), μ, B_sat; schema in file)  

**Usage:** `from power_electronics_mcp.modules.magnetics.coreloss import ...` loads `data.yaml` by material name ('n49').
**Known limits:** leave-one-frequency-out error up to ≈20 % → ×1.2 reserve; data ends at the highest datasheet frequency — extrapolation is a risk.
