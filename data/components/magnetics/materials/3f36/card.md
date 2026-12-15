---
id: comp.material.3f36
title: "Ferrite 3F36 — Ferroxcube"
type: material
tags: [ferrite, MnZn, core-loss, 3f36]
status: draft
source: dab5k (2026-11), datasheet points in data.yaml
---
**Files:** `data.yaml` (datasheet loss points P_v(f, B̂, T), μ, B_sat; schema in file)  

**Usage:** `from lepy.magnetics.coreloss import ...` loads `data.yaml` by material name ('3f36').
**Known limits:** see knowledge card `mag.coreloss-interpolation` (leave-one-frequency-out error up to ≈20 % → ×1.2 reserve); data ends at the highest datasheet frequency — extrapolation is a risk.

**Datasheets (blob store):**
- `blob:a377ddcfe833` 3f36.pdf (0.1 MB) — `vendor/raw/ferroxcube/mds_3f36/3f36.pdf`
