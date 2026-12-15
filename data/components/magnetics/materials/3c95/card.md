---
id: comp.material.3c95
title: "Ferrite 3C95 — Ferroxcube"
type: material
tags: [ferrite, MnZn, core-loss, 3c95]
status: verified
source: dab5k (2026-11), datasheet points in data.yaml
---
**Files:** `data.yaml` (datasheet loss points P_v(f, B̂, T), μ, B_sat; schema in file) · `steinmetz_fit.json` (band-wise Steinmetz fit, used by `lepy.magnetics.coreloss`) · `verification.md`

**Usage:** `from lepy.magnetics.coreloss import ...` loads `data.yaml` by material name ('3c95').
**Known limits:** see knowledge card `mag.coreloss-interpolation` (leave-one-frequency-out error up to ≈20 % → ×1.2 reserve); data ends at the highest datasheet frequency — extrapolation is a risk.

**Datasheets (blob store):**
- `blob:21dd5bfbd540` 3c95.pdf (0.1 MB) — `vendor/raw/ferroxcube/mds_3c95/3c95.pdf`
