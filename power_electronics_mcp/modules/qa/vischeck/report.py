"""vischeck.report — check a Markdown report and its built PDF as TEXT (replaces rendering PDF pages to look at them).
Use:
  from power_electronics_mcp.modules.qa.vischeck import report as vr
  rep = vr.check("reports/report_out.md", "reports/report_out.pdf"); print(rep.text())
  python -m power_electronics_mcp.modules.qa.vischeck report reports/report_out.md [--pdf reports/report_out.pdf] [--allow ID,…]
the report builder tool runs it after every build (stamp <pdf>.vischeck.json; error → exit 1).
Markdown: lists without blank line, unfilled placeholders, missing images, raw LaTeX math, heading numbering, figure stamps.
PDF (pdfplumber): overflow beyond the margins, raw math/placeholders in the rendered text, empty pages, effective figure font size
(smallest font from the figure's vischeck stamp × the scaling in the PDF).
"""

import re
from pathlib import Path

from . import rules as R
from .core import Report, finish, read_stamp, write_stamp

MM = 72 / 25.4
_FENCE = re.compile(r"^\s*(```|~~~)")
_LIST = re.compile(r"^\s{0,3}(?:[-*+]|\d+[.)])\s+\S")
_HEAD = re.compile(r"^(#{1,6})\s+(\d+(?:\.\d+)*)[.\s]")
_IMG = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_CODE = re.compile(r"`[^`\n]*`")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_MATH_MD = re.compile(r"(?<![\\$\w])\$(?!\s)([^$\n]*?)(?<!\s)\$(?!\w)")
# pandoc's default HTML math ("plain") converts simple TeX (Greek, sub/superscripts, \cdot, \mathrm) to text; these stay RAW in the PDF
# (pandoc via pypandoc_binary + WeasyPrint):
_NOCONV = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|begin|left|right|overline|underline|underbrace|overbrace|binom|stackrel|cases)\b"
)
_PH = re.compile(
    r"\{\{[^{}\n]{1,60}\}\}|(?<![{$\\])\{[A-Z][A-Z0-9_]{2,}\}(?!\})|(?<![{$\\\w])\{[a-z_][a-z0-9_]*(?::[^{}=\n]*)?\}(?!\})"
)
_MATH_PDF = re.compile(
    r"\$\\[A-Za-z]+|\\\(|\\\)|\\(?:frac|dfrac|sqrt|begin|left|right|overline|mathrm|text|cdot|Delta|alpha|mu|Omega)\b"
)


def _lines_outside_code(text):
    """(lineno, line) outside fenced code blocks, with inline code and HTML comments blanked."""
    text = _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    out, fence = [], False
    for i, ln in enumerate(text.split("\n"), 1):
        if _FENCE.match(ln):
            fence = not fence
            continue
        if not fence:
            out.append((i, _CODE.sub(lambda m: " " * len(m.group(0)), ln)))
    return out


def check_markdown(md, rep=None):
    md = Path(md)
    rep = rep or Report("report", str(md))
    lines = _lines_outside_code(md.read_text())
    prev = ""
    for i, ln in lines:
        if (
            _LIST.match(ln)
            and prev.strip()
            and not _LIST.match(prev)
            and not prev.startswith((" ", "\t", "|", "#", ":::", ">"))
            and not prev.rstrip().endswith("\\")
        ):
            rep.add(
                "REP-LIST-NOBLANK",
                f"list item '{ln.strip()[:50]}' follows text line '{prev.strip()[:40]}' — insert a blank line",
                f"{md.name}:{i}",
            )
        prev = ln
    for i, ln in lines:
        for m in _PH.finditer(ln):
            rep.add(
                "REP-PLACEHOLDER",
                f"'{m.group(0)}' in '{ln.strip()[:60]}'",
                f"{md.name}:{i}",
            )
        for m in _MATH_MD.finditer(ln):
            c = _NOCONV.search(m.group(1))
            if c:
                rep.add(
                    "REP-RAW-MATH",
                    f"'${m.group(1)[:40]}$' — '{c.group(0)}' is not converted by pandoc, it reaches the PDF as raw TeX "
                    f"(write a/b, √(…) as text, or an image)",
                    f"{md.name}:{i}",
                )
    # headings
    last = {}
    for i, ln in lines:
        m = _HEAD.match(ln)
        if not m:
            continue
        num = tuple(int(x) for x in m.group(2).split("."))
        parent, k = num[:-1], num[-1]
        key = (len(num), parent)
        if key in last and k <= last[key]:
            rep.add(
                "REP-HEADING-ORDER",
                f"'{ln.strip()[:50]}' after number {'.'.join(map(str, parent + (last[key],)))}",
                f"{md.name}:{i}",
            )
        last[key] = k
        for d in [d for d in last if d[0] > len(num)]:
            del last[d]
    # images and their stamps
    for i, ln in lines:
        for m in _IMG.finditer(ln):
            src = m.group(1)
            if re.match(r"^(https?:|data:)", src):
                continue
            p = (md.parent / src).resolve()
            if not p.exists():
                rep.add(
                    "REP-IMG-MISSING",
                    f"'{src}' not found (relative to {md.parent.name}/)",
                    f"{md.name}:{i}",
                )
                continue
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg"):
                st, d = read_stamp(p)
                if st == "fail":
                    rep.add(
                        "REP-FIG-FAIL",
                        f"'{src}' failed {d.get('tool')}: {', '.join(sorted({f['id'] for f in d.get('findings', []) if f['level'] == 'error' and not f['allowed']}))}",
                        f"{md.name}:{i}",
                    )
                elif st in ("missing", "stale"):
                    rep.add(
                        "REP-FIG-UNCHECKED",
                        f"'{src}' has {'no' if st == 'missing' else 'a stale'} vischeck stamp — save it via figstyle.save / vischeck",
                        f"{md.name}:{i}",
                    )
    return rep


def _png_info(p):
    try:
        from PIL import Image

        with Image.open(p) as im:
            dpi = im.info.get("dpi", (96, 96))[0] or 96
            return im.size, float(dpi)
    except Exception:
        return None, None


def check_pdf(pdf, md=None, rep=None):
    pdf = Path(pdf)
    rep = rep or Report("report", str(pdf))
    try:
        import pdfplumber
    except ImportError:
        rep.add(
            "REP-PDF-UNCHECKED",
            "pip/uv package pdfplumber missing (power-electronics-mcp dependency) — run uv sync",
            pdf.name,
        )
        return rep
    P = R.REPORT
    mt, mr, mb, ml = (v * MM for v in P["margin_mm"])
    tol = P["overflow_tol_mm"] * MM
    figs = []
    if md is not None:
        md = Path(md)
        for _, ln in _lines_outside_code(md.read_text()):
            for m in _IMG.finditer(ln):
                p = (md.parent / m.group(1)).resolve()
                if p.exists() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    size, dpi = _png_info(p)
                    st, d = read_stamp(p)
                    figs.append(
                        dict(
                            src=m.group(1),
                            size=size,
                            dpi=dpi,
                            min_font=(d or {}).get("stats", {}).get("min_font_pt")
                            if st in ("valid", "fail")
                            else None,
                        )
                    )
    with pdfplumber.open(str(pdf)) as doc:
        rep.stats["pages"] = len(doc.pages)
        for pno, page in enumerate(doc.pages, 1):
            W, H = page.width, page.height
            body = [
                c
                for c in page.chars
                if mt - tol < c["top"] and c["bottom"] < H - mb + tol
            ]
            # overflow (body text and images; the footer lives in the bottom margin)
            over = [c for c in body if c["x1"] > W - mr + tol or c["x0"] < ml - tol]
            if over:
                txt = "".join(c["text"] for c in over[:30])
                rep.add(
                    "REP-OVERFLOW",
                    f"{len(over)} characters beyond the side margin, e.g. '{txt[:40]}' (x up to {max(c['x1'] for c in over) / MM:.0f} mm of {W / MM:.0f})",
                    f"page {pno}",
                )
            for im in page.images:
                if im["x1"] > W - mr + tol or im["x0"] < ml - tol:
                    rep.add(
                        "REP-OVERFLOW",
                        f"image {im['srcsize']} px spans x {im['x0'] / MM:.0f}–{im['x1'] / MM:.0f} mm (page {W / MM:.0f} mm)",
                        f"page {pno}",
                    )
            text = page.extract_text() or ""
            for m in _MATH_PDF.finditer(text):
                ctx = text[max(0, m.start() - 20) : m.end() + 20].replace("\n", " ")
                rep.add(
                    "REP-RAW-MATH",
                    f"raw LaTeX '{m.group(0)}' in the PDF text: '…{ctx}…'",
                    f"page {pno}",
                )
                break
            for m in _PH.finditer(text):
                rep.add(
                    "REP-PLACEHOLDER", f"'{m.group(0)}' in the PDF text", f"page {pno}"
                )

            def _white(
                q,
            ):  # the body background WeasyPrint paints on every page is not content
                c = q.get("non_stroking_color")
                return (
                    not q.get("stroke")
                    and isinstance(c, (tuple, list))
                    and len(c) in (1, 3)
                    and min(c) >= 0.98
                )

            big = [
                q
                for q in page.rects + page.curves
                if (q["x1"] - q["x0"]) * (q["bottom"] - q["top"]) > (10 * MM) ** 2
                and not _white(q)
            ]
            if not body and not page.images and not big:
                rep.add("REP-EMPTY-PAGE", "no content", f"page {pno}")
            # effective figure font size
            for im in page.images:
                sw, sh = im["srcsize"]
                hit = [
                    f
                    for f in figs
                    if f["size"] and tuple(f["size"]) == (int(sw), int(sh))
                ]
                if not hit:
                    continue
                f = hit[0]
                scale = (im["x1"] - im["x0"]) / (sw / f["dpi"] * 72)
                if f["min_font"]:
                    eff = f["min_font"] * scale
                    if eff < P["font_error_pt"]:
                        rep.add(
                            "REP-FIG-SMALLFONT",
                            f"'{f['src']}' shown at {scale:.2f}× → smallest text {eff:.1f} pt (< {P['font_error_pt']} pt); "
                            f"make the figure narrower (figsize) or split it",
                            f"page {pno}",
                        )
                    elif eff < P["font_warn_pt"]:
                        from .core import Finding

                        rep.findings.append(
                            Finding(
                                "REP-FIG-SMALLFONT",
                                f"'{f['src']}' smallest text {eff:.1f} pt at {scale:.2f}×",
                                f"page {pno}",
                                level="warn",
                            )
                        )
                elif scale < P["scale_warn"]:
                    from .core import Finding

                    rep.findings.append(
                        Finding(
                            "REP-FIG-SMALLFONT",
                            f"'{f['src']}' shown at {scale:.2f}× of its size (no stamp: smallest font unknown)",
                            f"page {pno}",
                            level="warn",
                        )
                    )
    return rep


def check(md=None, pdf=None, name=None):
    rep = Report("report", name or str(pdf or md))
    if md:
        check_markdown(md, rep)
    if pdf:
        check_pdf(pdf, md, rep)
    return rep


def check_build(md, pdf=None, allow=()):
    """For md_report.py: check, stamp the PDF (or the md), raise VischeckError on errors (error mode)."""
    rep = check(md, pdf)
    rep.apply_allow(allow)
    write_stamp(pdf or md, rep)
    return finish(rep, allow)


def add_cli(sub):
    p = sub.add_parser("report", help="check a Markdown report (+ its PDF)")
    p.add_argument("md")
    p.add_argument("--pdf")
    p.add_argument("--allow", default="")

    def run(a):
        rep = check(a.md, a.pdf)
        rep.apply_allow([x for x in a.allow.split(",") if x])
        print(rep.text())
        return 1 if rep.errors else 0

    p.set_defaults(func=run)
