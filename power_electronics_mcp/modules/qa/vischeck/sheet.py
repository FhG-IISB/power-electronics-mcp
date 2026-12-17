"""vischeck.sheet — the ONE standard picture of a geometry/mesh, rendered only after the vischeck geometry checks passed.
Fixed views (iso, top, front, side), parallel projection, camera fitted per view,
all cell types, no depth peeling, contrast-checked palette, legend + size text; self-check of every view (empty / tiny) as TEXT.
Use:
  rep = vg.check_assembly(parts); vs.sheet(parts, "fig/assembly_sheet.png", check=rep, title="F4")   # refuses if rep has errors
  vs.sheet({"core": grid_core, "winding": grid_w}, "fig/mesh_sheet.png", check=vg.check_mesh(grid, expect_genus=0))
Look at the picture at most ONCE, after this printed PASS; the numbers you need are in the check reports, not in the picture.
"""

import numpy as np

from . import rules as R
from .core import Finding, Report, finish, write_stamp

VIEWS = {
    "iso": ((1, -1, 0.8), (0, 0, 1)),
    "top": ((0, 0, 1), (0, 1, 0)),
    "front": ((0, -1, 0), (0, 0, 1)),
    "side": ((1, 0, 0), (0, 0, 1)),
}


def _lum(hexcol):
    from matplotlib.colors import to_rgb

    c = np.array(to_rgb(hexcol))
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _items(items):
    """→ list of (name, pyvista dataset, colour or None)."""
    import pyvista as pv

    from .geom import to_polydata

    if isinstance(items, dict):
        items = list(items.items())
    if isinstance(items, pv.DataSet):
        items = [("mesh", items)]
    out = []
    for it in items:
        name, obj = it[0], it[1]
        col = (
            it[2]
            if len(it) > 2 and isinstance(it[2], str) and it[2].startswith("#")
            else None
        )
        ds = obj if isinstance(obj, pv.DataSet) else to_polydata(obj)
        out.append((str(name), ds, col))
    return out


def sheet(
    items,
    path,
    check=None,
    title="",
    views=("iso", "top", "front", "side"),
    size=(1600, 1200),
    group_sep="~",
    force=False,
):
    """Render the standard picture → Report (also written as stamp next to `path`). Raises in error mode if `check` has errors."""
    import pyvista as pv

    S = R.SHEET
    rep = Report("sheet", str(path))
    if check is None:
        rep.add(
            "SHEET-UNCHECKED",
            "no geometry check given — run vischeck.geom first and pass check=report",
        )
    elif check.errors and not force:
        rep.add(
            "SHEET-BLOCKED",
            f"{len(check.errors)} geometry error(s): {', '.join(check.ids())} — the picture would only show them",
        )
        return finish(rep)
    it = _items(items)
    groups = []
    for n, _, _ in it:
        g = n.split(group_sep)[0]
        if g not in groups:
            groups.append(g)
    pal = S["palette"]
    colour = {g: pal[k % len(pal)] for k, g in enumerate(groups)}
    for n, _, c in it:
        if c:
            colour[n.split(group_sep)[0]] = c
    for g, c in colour.items():
        if contrast(c, S["background"]) < S["contrast_min"]:
            rep.add(
                "SHEET-CONTRAST",
                f"colour {c} of '{g}' has contrast {contrast(c, S['background']):.2f} < {S['contrast_min']} to the background",
                g,
            )
    nv = len(views)
    shape = (1, nv) if nv <= 2 else (2, (nv + 1) // 2)
    pl = pv.Plotter(off_screen=True, shape=shape, window_size=size, border=False)
    allb = np.array([ds.bounds for _, ds, _ in it], float)
    bmin, bmax = allb[:, 0::2].min(0), allb[:, 1::2].max(0)
    for k, v in enumerate(views):
        pl.subplot(k // shape[1], k % shape[1])
        pl.set_background(S["background"])
        for n, ds, _ in it:
            g = n.split(group_sep)[0]
            surf = (
                ds.extract_surface(algorithm="dataset_surface")
                if not isinstance(ds, pv.PolyData)
                else ds
            )
            pl.add_mesh(
                surf,
                color=colour[g],
                show_edges=False,
                smooth_shading=False,
                ambient=0.35,
                diffuse=0.7,
                specular=0.0,
            )
        d, up = VIEWS[v]
        c = (bmin + bmax) / 2
        pl.camera_position = [
            tuple(c + np.array(d, float) * np.linalg.norm(bmax - bmin) * 3),
            tuple(c),
            up,
        ]
        pl.enable_parallel_projection()
        pl.reset_camera()
        pl.add_text(
            f"{v}   Δx {bmax[0] - bmin[0]:.2f}  Δy {bmax[1] - bmin[1]:.2f}  Δz {bmax[2] - bmin[2]:.2f} mm",
            font_size=9,
            color="#0b0b0b",
        )
        if k == 0:
            pl.add_legend(
                [[g, colour[g]] for g in groups[:14]],
                bcolor=None,
                face="rectangle",
                size=(0.28, min(0.05 * len(groups[:14]), 0.6)),
            )
            if title:
                pl.add_text(title, position="upper_edge", font_size=11, color="#0b0b0b")
    img = pl.screenshot(str(path), return_img=True, transparent_background=False)
    pl.close()
    # self-check per view (as text)
    from matplotlib.colors import to_rgb

    bg = (np.array(to_rgb(S["background"])) * 255).astype(int)
    H, W = img.shape[:2]
    h, w = H // shape[0], W // shape[1]
    stats = {}
    for k, v in enumerate(views):
        tile = img[
            (k // shape[1]) * h : (k // shape[1] + 1) * h,
            (k % shape[1]) * w : (k % shape[1] + 1) * w,
            :3,
        ].astype(int)
        core = tile[
            int(0.08 * h) : int(0.92 * h), int(0.04 * w) : int(0.96 * w)
        ]  # skip the text rows/legend margin
        fg = np.abs(core - bg).sum(-1) > 30
        frac = float(fg.mean())
        if fg.any():
            ys, xs = np.nonzero(fg)
            fill = (np.ptp(ys) + 1) * (np.ptp(xs) + 1) / fg.size
        else:
            fill = 0.0
        stats[v] = dict(foreground=round(frac, 4), fill=round(float(fill), 3))
        if frac < S["empty_frac"]:
            rep.add(
                "SHEET-EMPTY",
                f"view '{v}' shows {frac * 100:.2f} % non-background pixels"
                + (
                    " — flat object seen edge-on: use views=('top', 'iso')"
                    if min(bmax - bmin) < 1e-6 * max(bmax - bmin)
                    else ""
                ),
                v,
            )
        elif fill < S["tiny_frac"]:
            rep.add(
                "SHEET-TINY",
                f"view '{v}': object spans only {fill * 100:.1f} % of the view",
                v,
            )
    rep.stats = dict(
        views=stats,
        parts=len(it),
        groups=len(groups),
        check=(check.result if check is not None else None),
    )
    if check is not None:
        rep.findings += [
            Finding(f.id, f.msg, f.where, level="info") for f in check.findings
        ]
    write_stamp(path, rep)
    return finish(rep)
