---
name: power-electronics-kb
description: >
  Configure, locate and extend the power-electronics-mcp knowledge base. Use
  whenever the task mentions the KB, the data root, the knowledge root, seed data,
  PEM_DATA / PEM_KB / PEM_KNOWLEDGE, --data / --kb flags, adding a material,
  core, semiconductor, switching-loss table, datasheet blob, recipe, or scenario,
  or when a tool errors because data blobs are missing.
---

# Knowledge base layout for power-electronics-mcp

The server resolves **two independent roots** — keep them straight:

| Flag | Env var | What lives there |
|---|---|---|
| `--data <dir>` | `PEM_DATA` (legacy alias `PEM_KB`) | **data root**: tool-facing facts — ferrite material curves, PQ core geometries, semiconductors (e.g. `semiconductors/mosfets/<part>/` with `data.yaml`, switching tables, `models/own.lib`), `magnetics/materials/`, blobs |
| `--kb <dir>` | `PEM_KNOWLEDGE` | **knowledge root**: demo orchestration + recipes + scenarios (`demo_dab/`, `recipes/`) |

## Resolution order (when a flag is omitted)

- **data root**: `$PEM_DATA` → `$PEM_KB` (legacy) → bundled `power_electronics_mcp/data` (in the wheel) → repo checkout `<root>/data`.
- **knowledge root**: `$PEM_KNOWLEDGE` → `<data>/../knowledge` (repo layout).

## Verified seed (bundled, redistributable)

The wheel bundles the seed `data/`: ferrite materials (3C95, 3C97, 3F36, N49,
N87, N97, PC95), PQ cores (PQ40/40, PQ50/50), and the IMT65R020M2H MOSFET with
its DPT switching-loss table + SPICE model. See `NOTICE` for provenance.

## What is NOT bundled

Vendor datasheet *documents* (PDFs) are not in the wheel. Tools that read them
(`datasheet_curves` etc.) degrade with a clear error until you provide a KB with
blobs. Point `PEM_BLOBS` (default `<data>/../power-electronics-mcp-blobs`) at a
blob store of `sha256/<hex>` files if you have one.

## Extending the KB

- **Add a material / core / part**: drop the files into the data root under
  `magnetics/materials/<name>/`, `magnetics/cores/...`, `semiconductors/<cat>/<part>/`.
  Keep the YAML schema used by the seed entries (copy an existing `card.md` +
  `data.yaml` pair as a template).
- **Rebuild the bundled seed**: `scripts/package_data.py` copies a source KB
  (set `PEM_SRC_KB` or `--src`) into `data/`.
- **Add demo recipes/scenarios**: put them under the knowledge root
  (`<kb>/demo_dab/...`); the ngspice DAB tool loads its recipe from there.

## Gotchas

- Writing tools refuse an `out_dir` inside the knowledge base (the base is
  read-only input; a caller-supplied absolute out dir outside it is required).
- The internal repo keeps a larger private KB; only the *seed* is public.
  Never commit datasheet PDFs or licensing-restricted blobs into the public
  repo's `data/`.
- After changing the KB, the running MCP server must be restarted to re-resolve
  roots (they are resolved at process start).
