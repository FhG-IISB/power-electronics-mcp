---
id: comp.material.3c97
title: "Ferrite 3C97 — Ferroxcube"
type: material
tags: [ferrite, MnZn, core-loss, 3c97]
status: verified
source: dab5k (2026-11), datasheet points in data.yaml
---
**Files:** `data.yaml` (datasheet loss points P_v(f, B̂, T), μ, B_sat; schema in file) · `steinmetz_fit.json` (band-wise Steinmetz fit, used by `lepy.magnetics.coreloss`) · `verification.md`

**Usage:** `from lepy.magnetics.coreloss import ...` loads `data.yaml` by material name ('3c97').
**Known limits:** see knowledge card `mag.coreloss-interpolation` (leave-one-frequency-out error up to ≈20 % → ×1.2 reserve); data ends at the highest datasheet frequency — extrapolation is a risk.

**Datasheets (blob store):**
- `blob:cd881725c42a` 3c97.pdf (0.3 MB) — `vendor/raw/ferroxcube/mds_3c97/3c97.pdf`
