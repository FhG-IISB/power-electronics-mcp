"""Which core-loss data exist for a ferrite? One call lists every source in the KB (MagNet was overlooked initially).

    from power_electronics_mcp.modules.magnetics.materials import sources, overview
    sources("N49")   → {'datasheet_points': {...}, 'vector_curves': [...], 'magnet': 'blob:…', 'openmagnetics': True}
Quality order for DAB/triangular flux: MagNet triangle (measured, ≤ 90 °C, ≤ ~500 kHz) > datasheet vector curves + iGSE >
datasheet points (data.yaml, often few) > OpenMagnetics (broad, conservative: B̂ at 400 mW/cm³ 20–35 % below MagNet).
"""

from __future__ import annotations

import os
from pathlib import Path

from power_electronics_mcp.modules.common import paths

MAGNET_MATERIALS = [
    "N87",
    "N49",
    "3C90",
    "3C94",
    "3F4",
    "N27",
    "N30",
    "3E6",
    "77",
    "78",
]  # github.com/PrincetonUniversity/magnet (MIT)


def magnet_blob(name: str) -> str | None:
    man = (
        Path(os.environ.get("PEM_BLOBS", paths.kb_root().parent / "power-electronics-mcp-blobs"))
        / "MANIFEST.tsv"
    )
    if man.exists():
        for line in man.read_text().splitlines():
            c = line.split("\t")
            if len(c) > 4 and c[4].upper() == f"{name.upper()}_DATABASE.H5":
                return "blob:" + c[0][:12]
    st = paths.kb_root() / "_new_blobs" / "STAGED.tsv"
    if st.exists():
        for line in st.read_text().splitlines():
            c = line.split("\t")
            if len(c) > 4 and c[4].upper() == f"{name.upper()}_DATABASE.H5":
                return "staged:" + c[0][:12]
    return None


def sources(name: str) -> dict:
    out = {}
    d = paths.material(name)
    if (d / "data.yaml").exists():
        try:
            from power_electronics_mcp.engine.magnetics.backends.coreloss import (
                load_points,
            )

            p, _ = load_points(name.lower())
            out["datasheet_points"] = dict(
                n=len(p),
                f_kHz=sorted({int(x / 1e3) for x in p[:, 0]}),
                B_mT=(float(p[:, 1].min() * 1e3), float(p[:, 1].max() * 1e3)),
                T_C=sorted({int(x) for x in p[:, 2]}),
            )
        except Exception as e:
            out["datasheet_points"] = f"error {e}"
    vec = sorted(x.name for x in d.glob("*vector*.csv")) if d.exists() else []
    if vec:
        out["vector_curves"] = vec + ["→ power_electronics_mcp.modules.magnetics.coreloss_map.CurveModel"]
    if name.upper() in [m.upper() for m in MAGNET_MATERIALS]:
        out["magnet"] = (
            magnet_blob(name) or "not downloaded"
        ) + " → power_electronics_mcp.modules.magnetics.magnet_model.MagnetModel"
    try:
        import PyOpenMagnetics as PyOM

        PyOM.load_databases({})
        out["openmagnetics"] = name in set(PyOM.get_core_material_names())
    except Exception:
        out["openmagnetics"] = "PyOpenMagnetics not installed - pip install power-electronics-mcp[openmagnetics]"
    return out


def overview(names=None) -> str:
    names = names or sorted(
        {
            p.name.upper()
            for p in (paths.kb_root() / "magnetics/materials").iterdir()
            if p.is_dir()
        }
        | set(MAGNET_MATERIALS)
    )
    rows = [
        "| material | datasheet points | vector curves | MagNet | OpenMagnetics |",
        "|---|---|---|---|---|",
    ]
    for n in names:
        s = sources(n)
        dp = s.get("datasheet_points")
        dps = (
            f"{dp['n']} pts, {dp['f_kHz'][0]}–{dp['f_kHz'][-1]} kHz"
            if isinstance(dp, dict) and dp["n"]
            else "–"
        )
        rows.append(
            f"| {n} | {dps} | {'✓' if 'vector_curves' in s else '–'} | {s.get('magnet', '–').split(' ')[0]} | {s.get('openmagnetics')} |"
        )
    return "\n".join(rows)
