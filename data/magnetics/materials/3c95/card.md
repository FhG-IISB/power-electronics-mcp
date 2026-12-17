---
id: comp.material.3c95
title: "Ferrite 3C95 — Ferroxcube"
type: material
tags: [ferrite, MnZn, core-loss, 3c95]
status: verified
source: 2026-11, datasheet points in data.yaml
---
**Files:** `data.yaml` (datasheet loss points P_v(f, B̂, T), μ, B_sat; schema in file) · `steinmetz_fit.json` (band-wise Steinmetz fit, used by `power_electronics_mcp.modules.magnetics.coreloss`) · `verification.md`

**Usage:** `from power_electronics_mcp.modules.magnetics.coreloss import ...` loads `data.yaml` by material name ('3c95').
**Known limits:** leave-one-frequency-out error up to ≈20 % → ×1.2 reserve; data ends at the highest datasheet frequency — extrapolation is a risk.

**Datasheets:**
- 3c95.pdf (0.1 MB) — Ferroxcube 3C95 data sheet
