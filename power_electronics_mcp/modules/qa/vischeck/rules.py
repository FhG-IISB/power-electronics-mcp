"""vischeck rules — the ONLY place for check IDs, default levels and thresholds (spec §6).
Levels: "error" aborts (raise in strict mode), "warn" is printed, "info" is only recorded. Change a threshold here, with a test.
"""

RULES = {
    # --- fig: matplotlib figures (checked on the drawn Figure, not on the PNG) ---
    "FIG-TEXT-OVERLAP": (
        "error",
        "two texts overlap (titles, labels, tick labels, annotations, legend entries)",
    ),
    "FIG-TEXT-OUTSIDE": (
        "error",
        "text extends beyond the saved canvas (cut off; savefig without bbox='tight')",
    ),
    "FIG-TEXT-CROSS": (
        "error",
        "text of one axes reaches into another axes' plot area",
    ),
    "FIG-TEXT-PATCH": (
        "error",
        "text placed inside a box/patch spills over its border",
    ),
    "FIG-TEXT-DATA": (
        "warn",
        "free text/annotation lies on plotted data (lines, markers, bars, arrows)",
    ),
    "FIG-LEGEND-DATA": ("warn", "legend box covers plotted data"),
    "FIG-DATA-CLIPPED": (
        "warn",
        "data lies outside the axis limits (bars/lines cut off)",
    ),
    "FIG-DUP-COLOR": (
        "warn",
        "two differently labelled series share a colour on different y axes of one plot (info if same axis, styles differ)",
    ),
    "FIG-DUP-STYLE": (
        "error",
        "two differently labelled series are indistinguishable (same colour, line style and marker)",
    ),
    "FIG-EMPTY-AXES": ("error", "visible axes without any content"),
    "FIG-LITERAL": (
        "error",
        "text shows a literal escape or unformatted placeholder (\\n, {x:.2f}, {{...}})",
    ),
    "FIG-TICK-FORMAT": (
        "warn",
        "all tick labels of an axis carry a useless decimal (1,0 2,0 …)",
    ),
    # --- report: Markdown source + built PDF (md_report.py) ---
    "REP-LIST-NOBLANK": (
        "error",
        "list starts directly after a text line → pandoc renders it as running text",
    ),
    "REP-PLACEHOLDER": (
        "error",
        "unfilled placeholder in the report ({{X}}, {X}, {x:.2f})",
    ),
    "REP-IMG-MISSING": ("error", "referenced image file does not exist"),
    "REP-RAW-MATH": (
        "error",
        "LaTeX math reaches the PDF as raw text (WeasyPrint renders no math; use .eq text or an image)",
    ),
    "REP-OVERFLOW": ("error", "text, table or image runs beyond the page margin"),
    "REP-FIG-SMALLFONT": (
        "error",
        "figure text appears too small in the PDF (smallest font × scaling)",
    ),
    "REP-FIG-FAIL": (
        "error",
        "a referenced figure failed its vischeck (stamp result fail)",
    ),
    "REP-FIG-UNCHECKED": (
        "warn",
        "a referenced figure has no valid vischeck stamp (missing or stale)",
    ),
    "REP-HEADING-ORDER": ("warn", "numbered headings out of order or duplicated"),
    "REP-EMPTY-PAGE": ("warn", "page without content (apart from header/footer)"),
    "REP-PDF-UNCHECKED": (
        "warn",
        "PDF not checked (pdfplumber missing) — Markdown checks only",
    ),
    # --- geom: CAD assemblies (build123d), FEM meshes (pyvista), scene boxes (LE-Atlas dumps, layer stacks) ---
    "GEOM-INVALID": (
        "error",
        "a part is not a valid solid (OCC check failed or volume ≤ 0)",
    ),
    "GEOM-COLLIDE": (
        "error",
        "two parts interpenetrate (intersection volume above tolerance)",
    ),
    "GEOM-CLEARANCE": ("error", "two parts are closer than the required clearance"),
    "GEOM-ENVELOPE": ("error", "a part leaves its envelope / housing / layer stack"),
    "GEOM-FLOATING": ("warn", "a part touches no other part (misplaced or floating)"),
    "MESH-CELLTYPES": (
        "error",
        "expected cell types missing (e.g. axis tets/pyramids dropped from a revolved prism mesh)",
    ),
    "MESH-INVERTED": ("error", "cells with non-positive volume / negative Jacobian"),
    "MESH-VOLUME": ("error", "body volume differs from the expected value"),
    "MESH-OPEN": ("error", "body surface is not closed (boundary edges)"),
    "MESH-GENUS": (
        "error",
        "body topology differs from the expected one (genus: 0 = solid, 1 = one through-hole …)",
    ),
    "MESH-CONTOUR": (
        "error",
        "body surface deviates from the reference contour beyond tolerance",
    ),
    # --- sheet: the ONE standard picture (rendered only after the checks passed) ---
    "SHEET-UNCHECKED": (
        "warn",
        "picture rendered without a passed geometry check (pass check=…)",
    ),
    "SHEET-BLOCKED": (
        "error",
        "the geometry check has errors — fix them before rendering a picture",
    ),
    "SHEET-EMPTY": (
        "error",
        "a view shows (almost) nothing — camera/clipping/visibility problem",
    ),
    "SHEET-TINY": ("warn", "the object fills only a small part of a view"),
    "SHEET-CONTRAST": (
        "warn",
        "a part colour is hardly distinguishable from the background",
    ),
    # --- atlas: LE-Atlas / offline HTML pages in headless Firefox (DOM, ECharts texts, 2D canvases, build3D scene graph) ---
    "ATLAS-JS-ERROR": (
        "error",
        "the page reports an error (LE-Atlas #loading 'Error …' / missing side file)",
    ),
    "ATLAS-OVERLAP": ("error", "visible texts overlap (one covers the other)"),
    "ATLAS-CLIPPED": (
        "error",
        "a text/button is cut off by its container (overflow hidden) or the window",
    ),
    "ATLAS-TRUNCATED": (
        "warn",
        "text shortened by the layout (ellipsis / nowrap overflow)",
    ),
    "ATLAS-COLORBAR": ("error", "a colour bar shows fewer than two tick values"),
    "ATLAS-NUMFMT": (
        "warn",
        "all numbers of a group carry a useless decimal (1,0 2,0 …)",
    ),
    "ATLAS-UNIFORM": (
        "warn",
        "a 2D map is (almost) one colour — scale dominated by outliers or empty",
    ),
    "ATLAS-SCENE-NAN": ("error", "3D scene object with NaN/Inf coordinates"),
    "ATLAS-SCENE-STACK": ("error", "3D object (via/copper) leaves the layer stack"),
    "ATLAS-SCENE-OUTLIER": (
        "warn",
        "3D object far outside the extent of all other objects",
    ),
    "ATLAS-SCENE-OFFCENTER": (
        "warn",
        "3D model not centred at the origin in x/y (pie/quadrant cuts through the middle)",
    ),
    "ATLAS-UNCHECKED": (
        "warn",
        "page could not be checked (no Firefox/marionette, timeout)",
    ),
}

ATLAS = dict(
    window=(1400, 900),  # headless window size (px)
    overlap_px2=6.0,  # text rectangles intersecting by more than this are candidates (confirmed by elementFromPoint)
    overlap_share=0.25,  # … and by ≥ this share of the smaller text in BOTH directions (line boxes touching by 1–2 px are not overlaps)
    canvas_ink=0.05,  # chart texts overlap only if EACH alone inks ≥ this share of their common rectangle (zrender redraw)
    clip_px=1.5,  # protrusion beyond a hidden-overflow container that counts as cut off
    uniform_frac=0.97,  # ATLAS-UNIFORM: share of painted pixels within one colour bin
    uniform_cover=0.3,  # … only for canvases painted over ≥ this share of their area (maps, not sparse overlays)
    stack_tol=1e-3,  # ATLAS-SCENE-STACK tolerance (float32 coordinates differ by ~1e-7 from float64)
    outlier_frac=0.25,  # ATLAS-SCENE-OUTLIER: beyond the others' extent by this fraction of the scene size
    center_frac=0.01,  # ATLAS-SCENE-OFFCENTER: |x/y centre| above this fraction of the x/y extent
    colorbar_sel=".cbar, .scbar, [data-colorbar]",
    timeout_s=60,
)

SHEET = dict(
    empty_frac=0.005,  # SHEET-EMPTY below this fraction of non-background pixels in a view
    tiny_frac=0.08,  # SHEET-TINY: object bounding rectangle below this fraction of the view area
    contrast_min=1.6,  # WCAG contrast ratio part colour : background
    background="#f4f4f2",
    palette=(
        "#2a78d6",
        "#eb6834",
        "#1baf7a",
        "#eda100",
        "#e87ba4",
        "#008300",
        "#6250d6",
        "#e34948",
        "#52514e",
        "#8a6d3b",
        "#0e8a9a",
        "#9b4dca",
    ),
)

GEOM = dict(
    collide_mm3=1e-3,  # intersection volumes below this are contacts, not collisions
    touch_mm=1e-3,  # distance below which two parts count as touching (GEOM-FLOATING)
    envelope_tol_mm=1e-3,  # allowed protrusion out of an envelope
    group_sep="~",  # 'core~Eb' and 'core~PLT' belong to part 'core' → no collision check between them
    volume_rtol=1e-3,  # MESH-VOLUME relative tolerance (default)
    tess_tol_mm=0.02,  # tessellation of build123d shapes for distances to meshes
)

REPORT = dict(
    margin_mm=(
        16.0,
        14.0,
        16.0,
        14.0,
    ),  # top, right, bottom, left — md_report.py CSS @page margins
    overflow_tol_mm=1.5,  # allowed protrusion into the margin
    font_error_pt=6.0,  # REP-FIG-SMALLFONT error below this effective size (common print minimum)
    font_warn_pt=6.5,  # … warn below this
    scale_warn=0.6,  # without a stamp (min font unknown): warn when a figure is shown at < 60 % of its size
)

FIG = dict(
    overlap_px2=4.0,  # minimum intersection area in px² (at save dpi) to count as overlap
    overlap_frac=0.04,  # … and minimum fraction of the smaller text's area
    data_px=1.5,  # data sample points within this many px inside a text box count as hits
    data_hits=3,  # FIG-TEXT-DATA / FIG-LEGEND-DATA need at least this many sampled data points inside
    clip_frac=0.0,  # FIG-DATA-CLIPPED: fraction of finite data points outside view limits that triggers (0 → any)
    clip_tol=1e-9,  # relative tolerance on the view limits
    patch_tol_px=2.0,  # FIG-TEXT-PATCH: allowed glyph spill-over in px (1 px = rounding of the ink extent)
    sample_px=2.0,  # data line resampling step in px
    ink_alpha=40,  # alpha (0..255) above which a pixel counts as painted
    ink_gap_px=1,  # glyphs closer than this (px) count as touching
    ink_px=3,  # FIG-TEXT-OVERLAP needs at least this many touching ink pixels (else info "boxes only")
)


def level(rule_id):
    return RULES[rule_id][0]


def describe(rule_id):
    return RULES[rule_id][1]
