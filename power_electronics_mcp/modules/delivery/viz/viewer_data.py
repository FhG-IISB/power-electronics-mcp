"""Data files for LE-Atlas, the browser result viewer (the model viewer tool directory's index.html), format v2.

Windings: name, N, conductor, homogeneous (True → excitation may be switched off in the viewer).
Model: regions (kind core | winding | air; cores merged, every winding separate, air regions separate), windings, operating points.
Region fields per surface vertex: type 'anim' with by_w {winding: magnitude per A} (B in mT/A, J in A/mm² per A; the viewer derives
H = B/(μ0 μr)), or 'static' (data, or by_op per operating point). Operating point: T, t, windings [{i, v, i_tex, v_tex}], source.
Arrays base64 (float32 fields/positions, uint32 indices, float64 waveforms); positions in mm. Labels as TeX (KaTeX in the viewer).
Several windings: magnitudes cannot be superposed exactly → format 3: type 'vec' with vec_by_w {winding: (n, 3) field per A} (exact
superposition, transformers) and an optional model grid (grid(): regular 3D sample grid, int16, for the section plane).
Format-2 data stays readable by the viewer.
"""

import base64
import json
from pathlib import Path

import numpy as np

FORMAT = 3


def b64(a, dtype):
    return base64.b64encode(
        np.ascontiguousarray(np.asarray(a), dtype=dtype).tobytes()
    ).decode()


def surface(ug, scalars):
    """Outer surface of a region: triangles + unique polygon edges + point fields.
    Points are merged first (MPI partition interfaces and cut-away copies duplicate nodes → otherwise spurious internal faces)."""
    ug = ug.clean(tolerance=1e-9)
    s = ug.extract_surface(algorithm="dataset_surface")
    faces = s.faces
    edges = set()
    tris = []
    k = 0
    while k < len(faces):
        n = faces[k]
        ids = faces[k + 1 : k + 1 + n]
        k += n + 1
        for a in range(n):
            e = (ids[a], ids[(a + 1) % n])
            edges.add((min(e), max(e)))
        for a in range(1, n - 1):
            tris.append((ids[0], ids[a], ids[a + 1]))
    f = {sc: np.asarray(s.point_data[sc], float) for sc in scalars}
    return dict(
        pos=b64(s.points * 1e3, np.float32),
        tri=b64(np.array(tris).reshape(-1, 3), np.uint32),
        edges=b64(np.array(sorted(edges)).reshape(-1, 2), np.uint32),
        n_vert=int(s.n_points),
    ), f


def region(
    name,
    kind,
    ug,
    mu_r,
    fields,
    scalars,
    color,
    visible=True,
    opacity=1.0,
    winding=None,
    note="",
):
    """fields: list of dicts (key, name, tex, unit_tex, unit, type 'anim'|'static'|'vec', src or src_by_w {k: name} or src_by_op or
    src_vec_by_w {k: name of an (n, 3) point array}, clim, log, note). type 'vec' (format 3): field vector per A of winding k → the viewer
    superposes B = Σ b_k i_k(t) as vectors (exact for several windings, e.g. transformers)."""
    mesh, arr = surface(ug, scalars)
    out = []
    for f in fields:
        d = {
            k: f[k]
            for k in (
                "key",
                "name",
                "tex",
                "unit_tex",
                "unit",
                "type",
                "clim",
                "log",
                "note",
            )
            if k in f
        }
        if "src_vec_by_w" in f:
            for w, s_ in f["src_vec_by_w"].items():
                assert arr[s_].ndim == 2 and arr[s_].shape[1] == 3, (
                    f"{s_}: vector field (n, 3) expected"
                )
            d["vec_by_w"] = {
                str(w): b64(arr[s_], np.float32) for w, s_ in f["src_vec_by_w"].items()
            }
        elif "src_by_w" in f:
            d["by_w"] = {
                str(w): b64(arr[s], np.float32) for w, s in f["src_by_w"].items()
            }
        elif "src_by_op" in f:
            d["by_op"] = {
                op: b64(arr[s], np.float32) for op, s in f["src_by_op"].items()
            }
        else:
            d["data"] = b64(arr[f["src"]], np.float32)
        out.append(d)
    return dict(
        name=name,
        kind=kind,
        mu_r=mu_r,
        color=color,
        visible=visible,
        opacity=opacity,
        winding=winding,
        note=note,
        mesh=mesh,
        fields=out,
    )


F_B = dict(
    key="B",
    name="flux density B",
    tex="B",
    unit_tex=r"\mathrm{mT}",
    unit="mT",
    type="anim",
)
F_J = dict(
    key="J",
    name="current density J",
    tex="J",
    unit_tex=r"\mathrm{A/mm^2}",
    unit="A/mm²",
    type="anim",
)


def grid(
    ug,
    vec_by_w,
    region_of_cell,
    regions,
    bounds,
    h,
    key="B",
    unit_tex=r"\mathrm{mT}",
    fac=1.0,
):
    """Regular 3D sample grid of per-winding vector fields for the viewer's section plane (format 3).
    ug: volume mesh with point vector arrays vec_by_w {k: name} (field per A) and cell array region_of_cell (int: index into regions,
    −1 = not shown); regions: [dict(name, mu_r)]; bounds (x0, x1, y0, y1, z0, z1) in m; h in m. Values ×fac, stored as int16 with one
    scale per winding (relative resolution 3e-5 of the max). The region per sample is the containing cell's (no interpolation across
    material interfaces); samples outside the mesh get region 255."""
    import pyvista as pv

    x0, x1, y0, y1, z0, z1 = bounds
    n = [int(round((b - a) / h)) + 1 for a, b in ((x0, x1), (y0, y1), (z0, z1))]
    img = pv.ImageData(dimensions=n, spacing=(h, h, h), origin=(x0, y0, z0))
    src = ug.copy()
    src.cell_data["_rid"] = np.asarray(region_of_cell, np.float32)
    keep = list(vec_by_w.values())
    for k in list(src.point_data.keys()):
        if k not in keep:
            del src.point_data[k]
    for k in list(src.cell_data.keys()):
        if k != "_rid":
            del src.cell_data[k]
    smp = img.sample(src)
    valid = np.asarray(smp.point_data["vtkValidPointMask"]).astype(bool)
    rid = np.where(valid, np.rint(np.asarray(smp.point_data["_rid"])), 255).astype(
        np.int16
    )
    rid = np.where((rid < 0) | (rid > 254), 255, rid).astype(np.uint8)
    out = dict(
        key=key,
        unit_tex=unit_tex,
        o=[x0 * 1e3, y0 * 1e3, z0 * 1e3],
        h=h * 1e3,
        n=n,
        rid=b64(rid, np.uint8),
        regions=regions,
        vec_by_w={},
    )
    for w, name in vec_by_w.items():
        v = np.asarray(smp.point_data[name], float) * fac
        v[~valid] = 0.0
        sc = float(np.abs(v).max()) / 32767 or 1.0
        out["vec_by_w"][str(w)] = dict(scale=sc, data=b64(np.rint(v / sc), np.int16))
    return out  # point order: x fastest, then y, then z (VTK ImageData)


def write_model(
    out_dir,
    mid,
    title,
    desc,
    regions,
    windings,
    ops,
    grid=None,
    facts=None,
    date=None,
    kind="magnetics",
    geom=None,
):
    """One data set of the module 'magnetics' → <out_dir>/<mid>.js; returns its catalog entry (pass the entries to publish()).
    facts: [(label, value text)] shown on the landing-page card (e.g. [("P", "6.38 kW"), ("f", "300 kHz")])."""
    js = (
        "window.registerModel("
        + json.dumps(
            dict(
                format=FORMAT,
                id=mid,
                title=title,
                description=desc,
                regions=regions,
                windings=windings,
                ops=ops,
                grid=grid,
                geom=geom,
            ),
            ensure_ascii=False,
        )
        + ");\n"
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)  # first data set of a fresh view
    (Path(out_dir) / f"{mid}.js").write_text(js)
    e = dict(
        kind=kind,
        id=mid,
        title=title,
        description=desc,
        file=f"{mid}.js",
        size_MB=round(len(js) / 1e6, 2),
    )
    if facts:
        e["facts"] = [[str(a), str(b)] for a, b in facts]
    if date:
        e["date"] = date
    return e


# --- waveforms -----------------------------------------------------------------------------------------------------
def op_entry(label, T, t, i_list, v_list, source, i_tex, v_tex):
    return dict(
        label=label,
        T=float(T),
        t=b64(t, np.float64),
        source=source,
        windings=[
            dict(i=b64(i, np.float64), v=b64(v, np.float64), i_tex=it, v_tex=vt)
            for i, v, it, vt in zip(i_list, v_list, i_tex, v_tex)
        ],
    )


def write_catalog(out_dir, entries, title="", project="", description=""):
    """Landing-page catalog app/data/catalog.js: project header + one card per entry (entries from write_model or other modules)."""
    kinds = {e.get("kind", "magnetics") for e in entries}
    ids = [(e.get("kind", "magnetics"), e["id"]) for e in entries]
    assert len(ids) == len(set(ids)), "duplicate entry ids"
    cat = dict(
        title=title,
        project=project,
        description=description,
        kinds=sorted(kinds),
        entries=entries,
    )
    (Path(out_dir) / "catalog.js").write_text(
        "window.CATALOG = " + json.dumps(cat, ensure_ascii=False, indent=1) + ";\n"
    )


def write_manifest(out_dir, entries):
    """Legacy (format 2 projects): catalog without project header."""
    write_catalog(out_dir, entries)


def publish(
    view_dir,
    entries,
    title="",
    project="",
    description="",
    bundle=True,
    check=True,
    allow=(),
):
    """THE entry point for projects: install the viewer framework into view_dir (index.html + app/{lib,modules}), write the
    catalog for the data files already written to view_dir/app/data (write_model …), build LE-Atlas.html (single file for
    Flatpak/Snap browsers). Projects never edit viewer HTML/JS — see the model viewer tool directory's FORMAT.md.
    check: power_electronics_mcp.modules.qa.vischeck.atlas on the landing page and every entry (headless Firefox; DOM overlaps/cut-offs, colour bars, page errors,
    build3D scene vs layer stack) → stamp view/index.html.vischeck.json; errors raise (VischeckError), allow=["ATLAS-…"] accepts one
    finding deliberately. Read the printed findings instead of taking screenshots; WebGL effects still need the user's eye."""
    view_dir = Path(view_dir)
    data = view_dir / "app/data"
    data.mkdir(parents=True, exist_ok=True)
    for e in entries:
        assert (data / e["file"]).exists(), f"data file missing: {e['file']}"
    write_catalog(data, entries, title, project, description)
    install_viewer(view_dir)
    size = write_bundle(view_dir) if bundle else None
    if check:
        from power_electronics_mcp.modules.qa.vischeck import atlas

        atlas.check_publish(view_dir, allow)
    return size


def install_viewer(view_dir, app="app"):
    """Copy the viewer framework into a project: view/index.html + view/<app>/{lib,modules}. The template references lib/… and
    modules/… relative to itself (runs in place in the model viewer tool directory); projects keep them under <app>/ → references rewritten
    (each asserted)."""
    import re
    import shutil

    from power_electronics_mcp.modules.common import paths

    view_dir = Path(view_dir)
    src = paths.kb_root() / "tools/model_viewer"
    html = (src / "index.html").read_text()
    refs = re.findall(r'(?:src|href)="((?:lib|modules)/[^"]+)"', html)
    assert any(r.endswith("three.min.js") for r in refs) and any(
        r.startswith("modules/") for r in refs
    ), refs
    for r in set(refs):
        assert (src / r).exists(), f"template references missing file {r}"
        html = html.replace(f'"{r}"', f'"{app}/{r}"')
    assert not re.search(r'(?:src|href)="(?:lib|modules)/', html), (
        "unhandled template reference"
    )
    view_dir.mkdir(parents=True, exist_ok=True)
    (view_dir / "index.html").write_text(html)
    for sub in ("lib", "modules"):
        if (view_dir / app / sub).exists():
            shutil.rmtree(view_dir / app / sub)
        shutil.copytree(src / sub, view_dir / app / sub)
    return view_dir / "index.html"


def write_bundle(
    view_dir, index_name="index.html", out_name="LE-Atlas.html", app="app"
):
    """Single self-contained HTML: every <script src="app/…">, the KaTeX CSS (woff2 fonts as data URIs) and all data files of the
    catalog inline. For browsers that may only read the opened file (Flatpak/Snap via document portal)."""
    import re

    view_dir = Path(view_dir)
    app_dir = view_dir / app
    html = (view_dir / index_name).read_text()
    css = (app_dir / "lib/katex/katex.min.css").read_text()
    css = re.sub(
        r',url\(fonts/[^)]+\.(?:woff|ttf)\) format\("(?:woff|truetype)"\)', "", css
    )  # keep woff2 only
    css = re.sub(
        r"url\(fonts/([^)]+\.woff2)\)",
        lambda m: (
            "url(data:font/woff2;base64,"
            + base64.b64encode(
                (app_dir / "lib/katex/fonts" / m.group(1)).read_bytes()
            ).decode()
            + ")"
        ),
        css,
    )
    html = re.sub(
        rf'<link rel="stylesheet" href="{app}/lib/katex/katex.min.css"[^>]*>',
        lambda m: "<style>" + css + "</style>",
        html,
    )
    cat_js = (app_dir / "data/catalog.js").read_text()
    cat = json.loads(cat_js.split("=", 1)[1].rstrip().rstrip(";"))

    def inline(m):
        name = m.group(1)
        if name == f"{app}/data/catalog.js":
            parts = [
                "<script>window.__PRELOADED = []; window.registerModel = m => window.__PRELOADED.push(m);"
                " window.__PRESWEEPS = []; window.registerSweep = s => window.__PRESWEEPS.push(s);"
                " window.__PRESWCELLS = []; window.registerSwitchcell = c => window.__PRESWCELLS.push(c);"
                " window.__PRETHCELLS = []; window.registerThermal = c => window.__PRETHCELLS.push(c);</script>",
                "<script>" + cat_js + "</script>",
            ]
            for e in cat["entries"]:
                parts.append(
                    "<script>"
                    + (app_dir / "data" / e["file"])
                    .read_text()
                    .replace("</script", "<\\/script")
                    + "</script>"
                )
            return "\n".join(parts)
        return (
            "<script>"
            + (view_dir / name).read_text().replace("</script", "<\\/script")
            + "</script>"
        )

    html = re.sub(rf'<script src="({app}/[^"]+)"[^>]*></script>', inline, html)
    assert not re.search(r'(src|href)="(app/)?(lib|modules|data)/', html), (
        "unresolved side file (index.html not installed via install_viewer?)"
    )
    html = re.sub(
        r"<title>([^<]*)</title>",
        lambda m: f"<title>{m.group(1)} (complete)</title>",
        html,
        count=1,
    )
    out = view_dir / out_name
    out.write_text(html)
    return out.stat().st_size / 1e6
