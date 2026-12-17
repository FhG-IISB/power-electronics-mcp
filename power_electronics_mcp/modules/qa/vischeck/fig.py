"""vischeck.fig — layout check of a matplotlib Figure as TEXT (replaces looking at the saved PNG).
Rule IDs/thresholds: power_electronics_mcp.modules.qa.vischeck.rules.
Use:
  from power_electronics_mcp.modules.qa.vischeck import fig as vf
  vf.savefig(fig, "out.png", allow=["FIG-TEXT-DATA"])   # check → raise on error (VISCHECK=error) → save → stamp out.png.vischeck.json
  rep = vf.check(fig); print(rep.text())                # check only
  python -m power_electronics_mcp.modules.qa.vischeck run make_figs.py [args]       # run ANY figure script, check every savefig, exit 1 on errors
Works on the drawn Figure (renderer extents), so it sees what the PNG shows: rotated texts are rotated rectangles,
log scales and twin axes are handled. Not covered: meaning of the content (stale titles, wrong data) and colour-map choices.
"""

import re
import time

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_hex, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from . import rules as R
from .core import Finding, Report, finish, write_stamp

_ORIG_SAVEFIG = Figure.savefig
_COLLECT = None  # list → collect mode of `run` (no raise, reports gathered)


# ---------- geometry helpers (display px) ----------
def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip(subject, clipper):
    """Sutherland–Hodgman: convex `clipper` (CCW or CW) clips polygon `subject`."""

    def inside(p, a, b, s):
        return (
            s * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= -1e-9
        )

    s = 1.0 if _signed(clipper) > 0 else -1.0
    out = list(subject)
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if not inp:
            break
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            pin, qin = inside(p, a, b, s), inside(q, a, b, s)
            if pin:
                out.append(p)
            if pin != qin:
                d = np.subtract(q, p)
                e = np.subtract(b, a)
                den = d[0] * e[1] - d[1] * e[0]
                if abs(den) > 1e-12:
                    t = ((a[0] - p[0]) * e[1] - (a[1] - p[1]) * e[0]) / den
                    out.append(np.add(p, t * d))
    return np.array(out) if len(out) >= 3 else None


def _signed(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _inter_area(p, q):
    if (
        p[:, 0].max() <= q[:, 0].min()
        or q[:, 0].max() <= p[:, 0].min()
        or p[:, 1].max() <= q[:, 1].min()
        or q[:, 1].max() <= p[:, 1].min()
    ):
        return 0.0
    c = _clip(p, q)
    return 0.0 if c is None else _area(c)


def _points_in(poly, pts, margin):
    """Count points inside convex poly shrunk by `margin` px (points ON the border do not count)."""
    if len(pts) == 0:
        return 0
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    m = (
        (pts[:, 0] > x0 + margin)
        & (pts[:, 0] < x1 - margin)
        & (pts[:, 1] > y0 + margin)
        & (pts[:, 1] < y1 - margin)
    )
    if not m.any():
        return 0
    cand = pts[m]
    s = 1.0 if _signed(poly) > 0 else -1.0
    ok = np.ones(len(cand), bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        L = np.hypot(*e) or 1.0
        cross = s * (e[0] * (cand[:, 1] - a[1]) - e[1] * (cand[:, 0] - a[0])) / L
        ok &= cross > margin
    return int(ok.sum())


# ---------- ink masks (what is actually painted) ----------
def _ink(artist, fig, draw=None):
    """Boolean mask (rows = display y from the bottom) of the pixels `artist` paints when drawn alone."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.text import Text

    W, H = int(np.ceil(fig.bbox.width)), int(np.ceil(fig.bbox.height))
    ra = RendererAgg(W, H, fig.dpi)
    try:
        (draw or (Text.draw if isinstance(artist, Text) else type(artist).draw))(
            artist, ra
        )
    except Exception:
        return None
    a = np.asarray(ra.buffer_rgba())[..., 3]
    return a[::-1] > R.FIG["ink_alpha"]


def _dilate(m, r):
    if r <= 0:
        return m
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def _mask_hits(mask, pts):
    if mask is None or not len(pts):
        return 0
    ij = np.round(pts).astype(int)
    ok = (
        (ij[:, 0] >= 0)
        & (ij[:, 0] < mask.shape[1])
        & (ij[:, 1] >= 0)
        & (ij[:, 1] < mask.shape[0])
    )
    ij = ij[ok]
    return int(mask[ij[:, 1], ij[:, 0]].sum())


# ---------- collection of texts ----------
class _T:
    __slots__ = ("artist", "ax", "poly", "role", "s", "where")

    def __init__(self, artist, role, ax, poly, s, where):
        self.artist, self.role, self.ax, self.poly, self.s, self.where = (
            artist,
            role,
            ax,
            poly,
            s,
            where,
        )


def _visible(a):
    if not a.get_visible():
        return False
    al = a.get_alpha()
    return al is None or al > 0


def _text_poly(t, r):
    bb = t.get_window_extent(renderer=r)
    if bb.width <= 0 or bb.height <= 0:
        return None
    rot = t.get_rotation() % 180.0
    if min(rot, abs(rot - 90.0), 180 - rot) < 0.5:
        return _rect(bb.x0, bb.y0, bb.x1, bb.y1)
    # rotated text: AABB centre = rectangle centre; size from the unrotated extent
    cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    t.set_rotation(0.0)
    b0 = t.get_window_extent(renderer=r)
    t.set_rotation(rot)
    w, h = b0.width / 2, b0.height / 2
    a = np.deg2rad(rot)
    c, s = np.cos(a), np.sin(a)
    loc = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
    return loc @ np.array([[c, s], [-s, c]]) + [cx, cy]


def _name(ax, i):
    t = ax.get_title() or ax.get_title(loc="left") or ax.get_ylabel() or ""
    return f"ax{i}" + (f"[{t[:28]}]" if t else "")


def _ticks_in_view(axis):
    lo, hi = sorted(axis.get_view_interval())
    span = (hi - lo) or 1.0
    out = []
    for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
        loc = tick.get_loc()
        if (
            loc is None
            or not (lo - 1e-9 * span <= loc <= hi + 1e-9 * span)
            or not tick.get_visible()
        ):
            continue
        for lab in (tick.label1, tick.label2):
            if _visible(lab) and lab.get_text().strip():
                out.append(lab)
    return out


def _collect_texts(fig, r, axnames):
    items = []

    def add(t, role, ax, where):
        if t is None or not _visible(t) or not t.get_text().strip():
            return
        p = _text_poly(t, r)
        if p is not None:
            items.append(_T(t, role, ax, p, t.get_text(), where))

    for t in fig.texts:
        add(t, "figtext", None, "figure")
    for lg in getattr(fig, "legends", []):
        for t in lg.get_texts():
            add(t, "legend", None, "figure legend")
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        an = axnames[ax]
        for t in (
            ax.title,
            getattr(ax, "_left_title", None),
            getattr(ax, "_right_title", None),
        ):
            add(t, "title", ax, an)
        if ax.name != "3d":
            for axis, nm in ((ax.xaxis, "x"), (ax.yaxis, "y")):
                if not axis.get_visible():
                    continue
                add(axis.label, "label", ax, f"{an} {nm}label")
                add(axis.offsetText, "label", ax, f"{an} {nm}offset")
                for lab in _ticks_in_view(axis):
                    add(lab, "tick", ax, f"{an} {nm}tick")
        for t in ax.texts:
            if t.get_clip_on() and t.get_clip_box() is not None:
                cb = t.get_clip_box()
                bb = t.get_window_extent(renderer=r)
                if not cb.overlaps(bb):
                    continue
            add(t, "annot" if hasattr(t, "arrow_patch") else "text", ax, an)
        lg = ax.get_legend()
        if lg is not None and _visible(lg):
            for t in lg.get_texts():
                add(t, "legend", ax, f"{an} legend")
            add(lg.get_title(), "legend", ax, f"{an} legend")
    return items


# ---------- data samples ----------
def _resample(xy, step):
    if len(xy) < 2:
        return xy
    out = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        d = np.hypot(*(b - a))
        if not np.isfinite(d):
            continue
        n = max(1, int(d / step))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(out)


def _data_points(ax, r, exclude=()):
    """Display-px samples of everything drawn as data in ax (lines, markers, scatter, line collections, bars, arrows)."""
    step = R.FIG["sample_px"]
    pts = []
    clip = ax.bbox
    for ln in ax.lines:
        if not _visible(ln) or ln in exclude:
            continue
        xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        xy = xy[np.all(np.isfinite(xy), axis=1)] if len(xy) else xy
        if ln.get_linestyle() not in ("None", "none", "", " "):
            xy = _resample(xy, step)
        pts.append(xy)
    for c in ax.collections:
        if not _visible(c) or c in exclude:
            continue
        if isinstance(c, PathCollection):
            off = c.get_offsets()
            if len(off):
                pts.append(c.get_offset_transform().transform(np.asarray(off, float)))
        elif isinstance(c, LineCollection):
            tr = c.get_transform()
            for seg in c.get_segments():
                if len(seg):
                    pts.append(_resample(tr.transform(np.asarray(seg, float)), step))
    for p in ax.patches:
        if not _visible(p) or p in exclude:
            continue
        if isinstance(p, FancyArrowPatch):
            pts.append(_arrow_points(p, step))
        elif isinstance(p, Rectangle) and _is_bar(ax, p):
            bb = p.get_window_extent(renderer=r)
            gx = np.arange(bb.x0, bb.x1 + 1e-9, max(step, 3.0))
            gy = np.arange(bb.y0, bb.y1 + 1e-9, max(step, 3.0))
            if len(gx) and len(gy):
                X, Y = np.meshgrid(gx, gy)
                pts.append(np.c_[X.ravel(), Y.ravel()])
    if not pts:
        return np.zeros((0, 2))
    P = (
        np.vstack([p for p in pts if len(p)])
        if any(len(p) for p in pts)
        else np.zeros((0, 2))
    )
    if len(P):
        P = P[
            (P[:, 0] >= clip.x0)
            & (P[:, 0] <= clip.x1)
            & (P[:, 1] >= clip.y0)
            & (P[:, 1] <= clip.y1)
        ]
    return P


def _arrow_points(p, step):
    try:
        paths, _ = p._get_path_in_displaycoord()
        paths = paths if isinstance(paths, (list, tuple)) else [paths]
        v = np.vstack([q.vertices for q in paths])
    except Exception:
        return np.zeros((0, 2))
    return _resample(v[np.all(np.isfinite(v), axis=1)], step)


def _is_bar(ax, p):
    from matplotlib.container import BarContainer

    return any(isinstance(c, BarContainer) and p in c.patches for c in ax.containers)


# ---------- rules ----------
_ESC = re.compile(r"\\[nt]")
_PH = re.compile(r"\{\{[^{}]*\}\}|\{[A-Za-z_][\w.\[\]'\"]*(?:![rsa])?(?::[^{}]*)?\}")
_MATH = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")
_DEC0 = re.compile(r"^[−\-]?\d+[.,]0+$")


def _same_box(a, b, tol=1.0):
    return all(abs(u - v) <= tol for u, v in zip(a.bbox.extents, b.bbox.extents))


def _is_tight(kw):
    b = kw.get("bbox_inches", mpl.rcParams.get("savefig.bbox"))
    return b == "tight"


def check(fig, tight=None, name=""):
    """Check a Figure → Report (not raised). tight=None: from rcParams savefig.bbox."""
    t0 = time.perf_counter()
    rep = Report("fig", name or (fig.get_label() or "figure"))
    fig.draw_without_rendering()
    r = fig._get_renderer()
    axes = [a for a in fig.axes if a.get_visible()]
    axnames = {a: _name(a, i) for i, a in enumerate(fig.axes)}
    texts = _collect_texts(fig, r, axnames)
    P = R.FIG
    _cache = {}

    def ink(artist):
        k = id(artist)
        if k not in _cache:
            _cache[k] = _ink(artist, fig)
        return _cache[k]

    if tight is None:
        tight = mpl.rcParams.get("savefig.bbox") == "tight"

    # FIG-LITERAL
    for t in texts:
        plain = _MATH.sub("", t.s)
        m = _ESC.search(plain) or _PH.search(plain)
        if m:
            rep.add("FIG-LITERAL", f"'{t.s[:60]}' contains '{m.group(0)}'", t.where)

    # FIG-TEXT-OVERLAP
    for i in range(len(texts)):
        a = texts[i]
        aa = _area(a.poly)
        for j in range(i + 1, len(texts)):
            b = texts[j]
            if a.artist is b.artist:
                continue
            ia = _inter_area(a.poly, b.poly)
            if ia >= P["overlap_px2"] and ia >= P["overlap_frac"] * min(
                aa, _area(b.poly)
            ):
                ma, mb = ink(a.artist), ink(b.artist)
                where = a.where if a.where == b.where else f"{a.where} / {b.where}"
                if ma is None or mb is None:
                    rep.add(
                        "FIG-TEXT-OVERLAP",
                        f"'{a.s[:40]}' ({a.role}) × '{b.s[:40]}' ({b.role}), boxes {ia:.0f} px²",
                        where,
                    )
                    continue
                n = int((_dilate(ma, P["ink_gap_px"]) & mb).sum())
                if n >= P["ink_px"]:
                    rep.add(
                        "FIG-TEXT-OVERLAP",
                        f"'{a.s[:40]}' ({a.role}) × '{b.s[:40]}' ({b.role}), {n} ink px touch",
                        where,
                    )
                else:
                    rep.findings.append(
                        Finding(
                            "FIG-TEXT-OVERLAP",
                            f"boxes overlap {ia:.0f} px², glyphs apart: '{a.s[:30]}' × '{b.s[:30]}'",
                            where,
                            level="info",
                        )
                    )

    # FIG-TEXT-OUTSIDE
    if not tight:
        W, H = fig.bbox.width, fig.bbox.height
        for t in texts:
            x0, y0 = t.poly.min(0)
            x1, y1 = t.poly.max(0)
            over = max(-x0, -y0, x1 - W, y1 - H)
            if over > 1.0:
                rep.add(
                    "FIG-TEXT-OUTSIDE",
                    f"'{t.s[:50]}' ({t.role}) {over:.0f} px beyond the canvas",
                    t.where,
                )

    # FIG-TEXT-CROSS (text/legend of one axes or of the figure in another axes' plot area)
    boxes = [(t.poly, t.ax, t.s, t.role, t.where) for t in texts if t.role != "legend"]
    legends = [
        (ax.get_legend(), ax)
        for ax in axes
        if ax.get_legend() is not None and _visible(ax.get_legend())
    ]
    legends += [(lg, None) for lg in getattr(fig, "legends", []) if _visible(lg)]
    for lg, ax in legends:
        bb = lg.get_window_extent(renderer=r)
        boxes.append(
            (
                _rect(bb.x0, bb.y0, bb.x1, bb.y1),
                ax,
                "legend",
                "legend",
                (axnames[ax] if ax else "figure") + " legend",
            )
        )
    for poly, owner, s, role, where in boxes:
        for b in axes:
            if (
                b is owner
                or not b.axison
                or (owner is not None and _same_box(owner, b))
            ):
                continue
            bb = b.bbox
            ia = _inter_area(poly, _rect(bb.x0, bb.y0, bb.x1, bb.y1))
            if ia >= P["overlap_px2"] and ia >= P["overlap_frac"] * _area(poly):
                rep.add(
                    "FIG-TEXT-CROSS",
                    f"'{s[:40]}' ({role}) reaches {ia:.0f} px² into {axnames[b]}",
                    where,
                )

    # FIG-TEXT-PATCH
    for t in texts:
        if t.role not in ("text", "annot") or t.ax is None:
            continue
        c = t.poly.mean(0)
        best = None
        for p in t.ax.patches:
            if (
                not _visible(p)
                or not isinstance(p, (Rectangle, FancyBboxPatch))
                or _is_bar(t.ax, p)
            ):
                continue
            bb = p.get_window_extent(renderer=r)
            axb = t.ax.bbox
            if (
                bb.width >= 0.98 * axb.width or bb.height >= 0.98 * axb.height
            ):  # axvspan/axhspan/background, not a text box
                continue
            if (
                bb.x0 <= c[0] <= bb.x1
                and bb.y0 <= c[1] <= bb.y1
                and (best is None or bb.width * bb.height < best.width * best.height)
            ):
                best = bb
        if best is not None:
            x0, y0 = t.poly.min(0)
            x1, y1 = t.poly.max(0)
            m = ink(
                t.artist
            )  # glyph extent, not the layout box (which carries leading/descender space)
            if m is not None and m.any():
                ys, xs = np.nonzero(m)
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            over = max(best.x0 - x0, best.y0 - y0, x1 - best.x1, y1 - best.y1)
            if over > P["patch_tol_px"]:
                rep.add(
                    "FIG-TEXT-PATCH",
                    f"'{t.s[:50]}' spills {over:.0f} px over its box",
                    t.where,
                )

    # FIG-TEXT-DATA and FIG-LEGEND-DATA
    data, arrows = {}, {}
    for ax in axes:
        data[ax] = _data_points(ax, r)
        for t in ax.texts:  # annotation arrows are data for every OTHER text
            ap = getattr(t, "arrow_patch", None)
            if ap is not None and _visible(t):
                arrows[(ax, t)] = _arrow_points(ap, P["sample_px"])
    for t in texts:
        if t.role not in ("text", "annot", "figtext"):
            continue
        for ax in axes:
            if (
                t.role != "figtext"
                and ax is not t.ax
                and not (t.ax is not None and _same_box(ax, t.ax))
            ):
                continue
            arr = [
                v
                for (a_, tt), v in arrows.items()
                if a_ is ax and tt is not t.artist and len(v)
            ]
            pts = np.vstack([data[ax]] + arr) if arr else data[ax]
            n = _points_in(t.poly, pts, P["data_px"])
            if n >= P["data_hits"]:
                m = ink(t.artist)
                n = _mask_hits(_dilate(m, P["ink_gap_px"]), pts) if m is not None else n
            if n >= P["data_hits"]:
                rep.add(
                    "FIG-TEXT-DATA", f"'{t.s[:40]}' lies on data ({n} samples)", t.where
                )
                break
    for lg, owner in legends:
        bb = lg.get_window_extent(renderer=r)
        poly = _rect(bb.x0, bb.y0, bb.x1, bb.y1)
        n = sum(_points_in(poly, data[ax], P["data_px"]) for ax in axes)
        if n >= P["data_hits"]:
            from matplotlib.legend import Legend

            m = _ink(lg, fig, Legend.draw)
            if m is not None:
                m = _dilate(m, P["ink_gap_px"])
                n = sum(_mask_hits(m, data[ax]) for ax in axes)
        if n >= P["data_hits"]:
            rep.add(
                "FIG-LEGEND-DATA",
                f"legend box covers data ({n} samples)",
                (axnames[owner] if owner else "figure") + " legend",
            )

    # FIG-DATA-CLIPPED (y out of view while x is in view; bars beyond the limits)
    for ax in axes:
        if ax.name == "3d":
            continue
        xl = sorted(ax.get_xlim())
        yl = sorted(ax.get_ylim())
        tx = R.FIG["clip_tol"] * ((xl[1] - xl[0]) or 1)
        ty = R.FIG["clip_tol"] * ((yl[1] - yl[0]) or 1)
        nout, ntot = 0, 0
        for ln in ax.lines:
            if not _visible(ln) or ln.get_transform() != ax.transData:
                continue
            xy = np.asarray(ln.get_xydata(), float)
            if not len(xy):
                continue
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            inx = (xy[:, 0] >= xl[0] - tx) & (xy[:, 0] <= xl[1] + tx)
            outy = (xy[:, 1] < yl[0] - ty) | (xy[:, 1] > yl[1] + ty)
            nout += int((inx & outy).sum())
            ntot += int(inx.sum())
        nbar = 0
        from matplotlib.container import BarContainer

        for c in ax.containers:
            if isinstance(c, BarContainer):
                for p in c.patches:
                    if not _visible(p):
                        continue
                    # only the VALUE end counts (a bar base below the view is a zoomed baseline, not a cut-off bar)
                    if c.orientation == "vertical":
                        end = p.get_y() + p.get_height()
                        x0, x1 = sorted((p.get_x(), p.get_x() + p.get_width()))
                        if (
                            (end > yl[1] + ty or end < yl[0] - ty)
                            and x1 > xl[0]
                            and x0 < xl[1]
                        ):
                            nbar += 1
                    else:
                        end = p.get_x() + p.get_width()
                        y0, y1 = sorted((p.get_y(), p.get_y() + p.get_height()))
                        if (
                            (end > xl[1] + tx or end < xl[0] - tx)
                            and y1 > yl[0]
                            and y0 < yl[1]
                        ):
                            nbar += 1
        if nbar:
            rep.add(
                "FIG-DATA-CLIPPED", f"{nbar} bar(s) cut by the axis limits", axnames[ax]
            )
        if ntot and nout / ntot > R.FIG["clip_frac"] and nout:
            rep.add(
                "FIG-DATA-CLIPPED",
                f"{nout} of {ntot} line points (x in view) lie outside the y limits",
                axnames[ax],
            )

    # FIG-DUP-COLOR / FIG-DUP-STYLE (per plot area = axes + twins)
    groups, seen = [], set()
    for ax in axes:
        if ax in seen:
            continue
        g = [b for b in axes if b is ax or _same_box(ax, b)]
        seen.update(g)
        groups.append(g)
    for g in groups:
        ent = []
        for ax in g:
            hs, ls = ax.get_legend_handles_labels()
            for h, lab in zip(hs, ls):
                st = _style(h)
                if st and lab and not lab.startswith("_"):
                    ent.append((lab, st, ax))
        for i in range(len(ent)):
            for j in range(i + 1, len(ent)):
                (la, sa, xa), (lb, sb, xb) = ent[i], ent[j]
                if la == lb or sa[0] != sb[0]:
                    continue
                if sa == sb:
                    rep.add(
                        "FIG-DUP-STYLE",
                        f"'{la}' and '{lb}' look identical ({sa[0]}, {sa[1]}, {sa[2]})",
                        axnames[g[0]],
                    )
                elif _achromatic(sa[0]):
                    continue
                elif (
                    xa is not xb
                ):  # same colour for two DIFFERENT quantities (twin y axes) → confusing
                    rep.add(
                        "FIG-DUP-COLOR",
                        f"'{la}' and '{lb}' share colour {sa[0]} on different y axes",
                        axnames[g[0]],
                    )
                else:  # same quantity, colour = object, style = source: a common, intended pattern
                    rep.findings.append(
                        Finding(
                            "FIG-DUP-COLOR",
                            f"'{la}' and '{lb}' share colour {sa[0]} (styles differ)",
                            axnames[g[0]],
                            level="info",
                        )
                    )

    # FIG-EMPTY-AXES
    for ax in axes:
        if (
            not ax.axison
            or hasattr(ax, "_colorbar")
            or getattr(ax, "_colorbar_info", None)
        ):
            continue
        if not (
            ax.lines
            or ax.collections
            or ax.patches
            or ax.images
            or ax.texts
            or ax.tables
            or ax.artists
        ):
            rep.add("FIG-EMPTY-AXES", "axes has no content", axnames[ax])

    # FIG-TICK-FORMAT
    for ax in axes:
        if ax.name == "3d":
            continue
        for axis, nm in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            labs = [
                lab.get_text().strip()
                for lab in _ticks_in_view(axis)
                if lab in axis.get_majorticklabels()
            ]
            if len(labs) >= 2 and all(_DEC0.match(s) for s in labs):
                rep.add(
                    "FIG-TICK-FORMAT",
                    f"tick labels {labs[:4]} … all end in a zero decimal",
                    f"{axnames[ax]} {nm}",
                )

    fonts = [t.artist.get_fontsize() for t in texts]
    rep.stats = dict(
        texts=len(texts),
        axes=len(axes),
        seconds=round(time.perf_counter() - t0, 3),
        tight=bool(tight),
        min_font_pt=round(min(fonts), 2)
        if fonts
        else None,  # read by vischeck.report (effective size in the PDF)
        fig_in=[round(fig.get_figwidth(), 3), round(fig.get_figheight(), 3)],
    )
    return rep


def _style(h):
    try:
        if hasattr(h, "get_linestyle") and hasattr(h, "get_marker"):  # Line2D
            return (to_hex(h.get_color()), str(h.get_linestyle()), str(h.get_marker()))
        if hasattr(h, "patches") and h.patches:  # BarContainer
            p = h.patches[0]
            return (to_hex(p.get_facecolor()), "bar", str(p.get_hatch()))
        if hasattr(h, "get_facecolor"):
            fc = h.get_facecolor()
            ec = h.get_edgecolor() if hasattr(h, "get_edgecolor") else []
            fc = fc[0] if np.ndim(fc) == 2 and len(fc) else fc
            ec = ec[0] if np.ndim(ec) == 2 and len(ec) else ec
            shape = ""
            if hasattr(h, "get_paths") and h.get_paths():
                v = np.round(h.get_paths()[0].vertices, 2)
                shape = f"{len(v)}:{hash(v.tobytes()) & 0xFFFF:x}"
            col = (
                to_hex(fc)
                if len(np.atleast_1d(fc)) and to_rgba(fc)[3] > 0
                else to_hex(ec)
                if len(np.atleast_1d(ec))
                else "none"
            )
            return (
                col,
                f"{type(h).__name__}/{'filled' if to_rgba(fc)[3] > 0 else 'hollow'}",
                shape,
            )
    except Exception:
        return None
    return None


def _achromatic(hexcol):
    r_, g_, b_, _ = to_rgba(hexcol)
    return max(r_, g_, b_) - min(r_, g_, b_) < 0.08


# ---------- saving ----------
def savefig(fig, fname, *args, allow=(), **kw):
    """Check, then save (error mode raises BEFORE saving), then write the stamp next to the file."""
    rep = check(fig, tight=_is_tight(kw), name=str(fname))
    if _COLLECT is not None:
        rep.apply_allow(allow)
        _COLLECT.append(rep)
        if rep.result != "pass":
            print(rep.text())
    else:
        from .core import mode

        if mode() == "off":
            return _ORIG_SAVEFIG(fig, fname, *args, **kw)
        finish(rep, allow, quiet=True)
    out = _ORIG_SAVEFIG(fig, fname, *args, **kw)
    if isinstance(fname, (str,)) or hasattr(fname, "__fspath__"):
        write_stamp(fname, rep)
    return out


def _patched(self, fname, *args, vischeck_allow=(), **kw):
    return savefig(self, fname, *args, allow=vischeck_allow, **kw)


def install():
    """Route every Figure.savefig / plt.savefig through the check (used by `python -m power_electronics_mcp.modules.qa.vischeck run`)."""
    Figure.savefig = _patched


def uninstall():
    Figure.savefig = _ORIG_SAVEFIG
