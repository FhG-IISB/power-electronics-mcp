"delivery tools: implementations (Tools mixin) + MCP wrappers."

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from power_electronics_mcp.core._base import _logged, _require_out_dir, _safe_dest
from power_electronics_mcp.core.backend import (
    availability as _tool_available,
)
from power_electronics_mcp.core.backend import (
    run_tool as _run_tool,
)
from power_electronics_mcp.core.results import SolverError
from power_electronics_mcp.core.runner import RunnerError


class DeliveryTools:
    @_logged
    def viz_publish(
        self,
        out_dir: str,
        run_dir: str,
        mid: str,
        title: str,
        description: str,
        windings: list[dict],
        ops: list[dict],
        core_mu_r: float = 2300.0,
        core_body: str = "core",
        facts: list | None = None,
        esb_tol: float = 0.05,
    ):
        """viz_publish - thin mixin; implementation in backends/pyvista.py."""
        from power_electronics_mcp.engine.delivery.backends.pyvista import (
            run_viz_publish,
        )

        return run_viz_publish(
            self,
            out_dir,
            run_dir,
            mid,
            title,
            description,
            windings,
            ops,
            core_mu_r,
            core_body,
            facts,
            esb_tol,
        )

    @_logged
    def design_report(
        self,
        out_dir: str,
        title: str,
        sections: list[dict],
        conclusion: str | None = None,
    ):
        """Write a human-readable markdown design report into out_dir .

        sections: [{heading, rows: [{key, value, unit}]}] - one ## section per entry, each row a
        table line (Quantity | Value | Unit); conclusion: optional closing paragraph. Writes ONE
        report.md into the caller-supplied out_dir (absolute, OUTSIDE the knowledge base -
        refused otherwise; nothing is written anywhere else, a pre-existing symlink at the path is
        refused). No simulation happens here - feed it tool results. Returns the written path and
        the section/row counts. The report passes the vischeck 'report' checker."""
        import tempfile

        if not isinstance(title, str) or not title.strip():
            raise RunnerError("title must be a non-empty string")
        if not sections:
            raise RunnerError("sections must be a non-empty list of {heading, rows}")
        lines = [f"# {title.strip()}", ""]
        n_rows = 0
        for i, sec in enumerate(sections):
            heading = sec.get("heading")
            rows = sec.get("rows")
            if not isinstance(heading, str) or not heading.strip():
                raise RunnerError(f"sections {i}: heading must be a non-empty string")
            if not isinstance(rows, list) or not rows:
                raise RunnerError(f"sections {i}: rows must be a non-empty list")
            for j, row in enumerate(rows):
                for k in ("key", "value", "unit"):
                    if k not in row:
                        raise RunnerError(f"sections {i} row {j}: missing {k!r}")
                    if not isinstance(row[k], (str, int, float)) or isinstance(
                        row[k], bool
                    ):
                        raise RunnerError(
                            f"sections {i} row {j}: {k} must be a string or number"
                        )
            lines += [f"## {heading.strip()}", ""]
            lines += ["| Quantity | Value | Unit |", "|---|---|---|"]
            for row in rows:
                cells = [
                    str(row[k]).replace("|", "\\|").replace("\n", " ").strip()
                    for k in ("key", "value", "unit")
                ]
                lines.append(f"| {cells[0]} | {cells[1]} | {cells[2]} |")
            lines += ["", ""]
            n_rows += len(rows)
        if conclusion is not None:
            if not isinstance(conclusion, str) or not conclusion.strip():
                raise RunnerError("conclusion must be a non-empty string")
            lines.append(conclusion.strip())
            lines.append("")
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        dest = _safe_dest(out, "report.md")
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp = Path(td) / "report.md"
            tmp.write_text("\n".join(lines), encoding="utf-8")
            os.replace(tmp, dest)
        return {
            "ok": True,
            "path": str(dest),
            "n_sections": len(sections),
            "n_rows": n_rows,
        }

    @_logged
    def vischeck(
        self,
        kind: str,
        target: str | None = None,
        boxes: dict | None = None,
        container: dict | list | None = None,
        tol: float | None = None,
        expect_cell_types: list[str] | None = None,
        expect_volume: float | dict | None = None,
        volume_rtol: float | None = None,
        expect_genus: int | dict | None = None,
        allow: list[str] | None = None,
    ):
        """Text checks of generated artifacts via power_electronics_mcp.modules.qa.vischeck - answer overlaps/cut-off/collisions as text.

        kind 'boxes': boxes {name: (x0,y0,z0,x1,y1,z1)} inside a container box (pure numpy).
        kind 'report': target = a markdown file path (placeholders, list formatting, raw math...).
        kind 'mesh': target = a mesh file (vtu/vtk/...), with expect_cell_types / expect_volume /
        volume_rtol / expect_genus (pyvista + meshio).
        kind 'atlas': target = a view directory (needs playwright, degrades when absent).
        Returns {ok, passed, result, findings: [{id, level, msg, where}], stats}; errors vs warnings
        follow vischeck's rule table (REP-*/GEOM-*/MESH-*/ATLAS-*). allow: rule ids to tolerate."""
        import importlib.util as _ilu

        if kind not in ("boxes", "report", "mesh", "atlas"):
            raise RunnerError(
                f"kind must be one of boxes/report/mesh/atlas, got {kind!r}"
            )
        allow_l = list(allow) if allow else []
        rep = None
        if kind == "boxes":
            from power_electronics_mcp.modules.qa.vischeck.geom import check_boxes

            if not boxes:
                raise RunnerError("kind 'boxes' needs a non-empty 'boxes' dict")
            if container is None:
                raise RunnerError(
                    "kind 'boxes' needs 'container' (one box or {name: box})"
                )
            rep = check_boxes(boxes, container, tol)
        elif kind == "report":
            from power_electronics_mcp.modules.qa.vischeck.core import Report as _R
            from power_electronics_mcp.modules.qa.vischeck.report import check_markdown

            if not target:
                raise RunnerError("kind 'report' needs 'target' (a markdown file path)")
            md = Path(target)
            if not md.is_file():
                raise RunnerError(f"report target not found: {target}")
            rep = _R("report", str(md))
            check_markdown(md, rep)
        elif kind == "mesh":
            from power_electronics_mcp.modules.qa.vischeck.geom import check_mesh

            if not target:
                raise RunnerError("kind 'mesh' needs 'target' (a mesh file path)")
            if _ilu.find_spec("pyvista") is None:
                return {
                    "ok": False,
                    "error": "pyvista not installed - the mesh kind needs it (pip install pyvista)",
                }
            rep = check_mesh(
                Path(target),
                expect_cell_types=list(expect_cell_types)
                if expect_cell_types
                else None,
                expect_volume=expect_volume,
                volume_rtol=volume_rtol,
                expect_genus=expect_genus,
            )
        else:  # atlas
            if _ilu.find_spec("playwright") is None:
                return {
                    "ok": False,
                    "error": "playwright not installed - the atlas kind needs a browser check (pip install playwright)",
                }
            from power_electronics_mcp.modules.qa.vischeck.atlas import check_publish

            if not target:
                raise RunnerError("kind 'atlas' needs 'target' (a view directory)")
            rep = check_publish(Path(target), allow=tuple(allow_l))
        rep.apply_allow(allow_l)
        findings = [
            {
                "rule_id": f.id,
                "level": f.level,
                "msg": f.msg,
                "where": f.where,
            }
            for f in rep.findings
        ]
        return {
            "ok": True,
            "passed": rep.result == "pass",
            "result": rep.result,
            "findings": findings,
            "stats": rep.stats,
        }

    @_logged
    def design_html(
        self,
        out_dir: str,
        title: str,
        sections: list[dict],
        charts: list[dict] | None = None,
        pcb_path: str | None = None,
        field_dirs: list[str] | None = None,
        conclusion: str | None = None,
    ):
        """Write ONE self-contained interactive demo.html into out_dir (write-gated).

        sections: [{heading, rows: [{key, value, unit}]}] - the per-phase value tables (same shape
        as design_report). charts: [{kind 'line'|'bar'|'scatter', title, x, y, x_label?, y_label?}]
        rendered to inline PNGs. pcb_path: a .kicad_pcb rendered via kicad-cli pcb render.
        field_dirs: elmer_magnetics out_dirs -> |B| field render via pyvista. The page is fully
        self-contained (base64 images, inline CSS/JS, no external assets - works offline). Every
        optional render degrades independently: a failure is reported in 'degraded' and shown as a
        placeholder, never breaks the page. Writes ONLY demo.html into the caller-supplied out_dir
        (absolute, OUTSIDE the knowledge base - refused otherwise, symlink refused)."""
        import tempfile

        if not isinstance(title, str) or not title.strip():
            raise RunnerError("title must be a non-empty string")
        if not sections:
            raise RunnerError("sections must be a non-empty list of {heading, rows}")
        for i, sec in enumerate(sections):
            heading = sec.get("heading")
            rows_ = sec.get("rows")
            if not isinstance(heading, str) or not heading.strip():
                raise RunnerError(f"sections {i}: heading must be a non-empty string")
            if not isinstance(rows_, list) or not rows_:
                raise RunnerError(f"sections {i}: rows must be a non-empty list")
            for j, row in enumerate(rows_):
                for k in ("key", "value", "unit"):
                    if k not in row:
                        raise RunnerError(f"sections {i} row {j}: missing {k!r}")
                    if not isinstance(row[k], (str, int, float)) or isinstance(
                        row[k], bool
                    ):
                        raise RunnerError(
                            f"sections {i} row {j}: {k} must be a string or number"
                        )
        charts = charts or []
        for i, c in enumerate(charts):
            if not isinstance(c, dict) or c.get("kind") not in (
                "line",
                "bar",
                "scatter",
            ):
                raise RunnerError(f"charts {i}: kind must be line/bar/scatter")
            for k in ("title", "x", "y"):
                if k not in c:
                    raise RunnerError(f"charts {i}: missing {k!r}")
            if not isinstance(c["title"], str) or not c["title"].strip():
                raise RunnerError(f"charts {i}: title must be a non-empty string")
            x, y = c["x"], c["y"]
            ya = np.asarray(y, float)
            if len(x) != len(ya) or len(x) < 2:
                raise RunnerError(
                    f"charts {i}: x and y must be equal-length arrays of >= 2 points"
                )
            if not np.all(np.isfinite(ya)):
                raise RunnerError(f"charts {i}: y must be finite numbers")
            if c["kind"] in ("line", "scatter"):
                xa = np.asarray(x, float)
                if len(xa) != len(ya) or not np.all(np.isfinite(xa)):
                    raise RunnerError(f"charts {i}: x must be finite numbers")
        if pcb_path is not None and not isinstance(pcb_path, str):
            raise RunnerError("pcb_path must be a string path or None")
        if field_dirs is not None and (
            not isinstance(field_dirs, list)
            or not all(isinstance(d, str) for d in field_dirs)
        ):
            raise RunnerError("field_dirs must be a list of string paths or None")
        if conclusion is not None and (
            not isinstance(conclusion, str) or not conclusion.strip()
        ):
            raise RunnerError("conclusion must be a non-empty string")

        degraded: list[str] = []
        chart_imgs = []
        for c in charts:
            try:
                chart_imgs.append((self._design_html_chart_png(c), c["title"]))
            except Exception:  # noqa: BLE001 - render failures degrade, never break the page
                degraded.append(f"chart:{c['title']}")
        pcb_img = None
        if pcb_path is not None:
            try:
                pcb_img = self._design_html_pcb_png(pcb_path)
            except Exception:  # noqa: BLE001
                degraded.append("pcb")
        field_imgs = []
        for d in field_dirs or []:
            try:
                field_imgs.append(self._design_html_field_png(d))
            except Exception:  # noqa: BLE001
                degraded.append("fields")

        html = self._design_html_build(
            title, sections, conclusion, chart_imgs, pcb_img, field_imgs
        )
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        dest = _safe_dest(out, "demo.html")
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp = Path(td) / "demo.html"
            tmp.write_text(html, encoding="utf-8")
            os.replace(tmp, dest)
        return {
            "ok": True,
            "path": str(dest),
            "n_sections": len(sections),
            "n_rows": sum(len(s["rows"]) for s in sections),
            "n_charts": len(chart_imgs),
            "images": {"pcb": pcb_img is not None, "fields": len(field_imgs)},
            "degraded": degraded,
        }

    @_logged
    def viz_report(
        self,
        out_dir: str,
        rows: list[dict],
        columns: list[str],
        title: str,
        sweep_id: str | None = None,
    ):
        """Design sweep report via power_electronics_mcp.modules.delivery.viz.sweep.write_sweep; writes only into out_dir.

        Give a list of result rows [{col1: v, col2: v, ...}] and the columns to include.
        A column is numeric when EVERY value is a number; otherwise the whole column is
        exported as categorical strings (a mixed 'value' column like [3044, "PQ 40/40"]
        is fine - it becomes a category axis)."""
        import re as _re
        import tempfile

        import pandas as pd

        from power_electronics_mcp.modules.delivery.viz.sweep import Col, write_sweep

        if not rows or not columns:
            raise RunnerError("rows and columns must be non-empty")
        for i, row in enumerate(rows):
            missing = [c for c in columns if c not in row or row[c] is None]
            if missing:
                raise RunnerError(
                    f"row {i} is missing columns {missing} - every row needs every column"
                )
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        sid = sweep_id or f"report_{len(rows)}"
        if not _re.fullmatch(r"[A-Za-z0-9_-]+", sid):
            raise RunnerError(f"sweep_id must match [A-Za-z0-9_-]+, got {sid!r}")
        dest = _safe_dest(out, f"sweep_{sid}.js")
        # write into a fresh temp dir inside out_dir, then atomically replace dest:
        # the write never follows a symlink (os.replace replaces the link itself), and _safe_dest
        # already refused any symlink in the chain
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp_out = Path(td)
            df = pd.DataFrame(rows)
            if "key" not in df.columns:
                df.insert(0, "key", [str(i) for i in range(len(df))])
            cols = []
            for c in columns:
                vals = df[c]
                is_num = all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    for v in vals
                )
                if is_num:
                    cols.append(Col(key=c, label=c, kind="num"))
                else:
                    df[c] = vals.astype(str)
                    cols.append(Col(key=c, label=c, kind="cat"))
            entry = write_sweep(tmp_out, df, cols, sweep_id=sid, title=title)
            os.replace(tmp_out / entry["file"], dest)
        return {
            "ok": True,
            "report_js": str(dest),
            "n_rows": int(entry["n"]),
        }

    @_logged
    def datasheet_curves(self, svg_path: str):
        """Digitise curves from a datasheet SVG via power_electronics_mcp.modules.datasheet.svgcurves .

        svg_path: the caller's SVG file (strokes with fill=none and a stroke-width are read).
        Returns the digitised strokes (points in page coords) plus stroke attributes, so you can
        map them to physical axes (log_axis on f, linear on B) and feed core_loss curve data."""
        from power_electronics_mcp.modules.delivery.datasheet.svgcurves import strokes

        svg = Path(svg_path)
        if svg.suffix.lower() != ".svg" or not svg.is_file():
            raise RunnerError(
                f"svg_path must be an existing .svg file, got {svg_path!r}"
            )
        st = strokes(str(svg))
        return {
            "ok": True,
            "strokes": [
                {
                    "pts": [[float(x), float(y)] for x, y in s.pts],
                    "width": float(s.width),
                    "dashed": bool(s.dashed),
                }
                for s in st
            ],
        }

    def _design_html_build(
        self, title, sections, conclusion, chart_imgs, pcb_img, field_imgs
    ) -> str:
        import html as _html

        rows = [
            "<!doctype html>",
            "<html lang='en'>",
            "<head>",
            "<meta charset='utf-8'>",
        ]
        rows += [
            "<meta name='viewport' content='width=device-width, initial-scale=1'>",
            f"<title>{_html.escape(title)}</title>",
            "<style>",
            "*{box-sizing:border-box;margin:0;padding:0}",
            "body{font-family:system-ui,Segoe UI,Roboto,sans-serif;background:#f6f7f9;color:#1c2330;line-height:1.5}",
            "header{background:#14213d;color:#fff;padding:28px 40px}",
            "header h1{font-size:24px;font-weight:650}",
            "header p{color:#c9d4e8;margin-top:6px;max-width:880px}",
            "main{max-width:1080px;margin:0 auto;padding:24px 40px 60px}",
            "section{margin-top:22px}",
            "h2{font-size:15px;text-transform:uppercase;letter-spacing:.06em;color:#14213d;margin-bottom:10px}",
            "table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e2e6ee;border-radius:8px;overflow:hidden}",
            "th,td{padding:9px 14px;text-align:left;border-bottom:1px solid #eef1f6;font-size:14px}",
            "th{background:#f0f3f9;color:#4a5568;font-weight:600}",
            "td:last-child{color:#5b6b82}",
            ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}",
            "figure{background:#fff;border:1px solid #e2e6ee;border-radius:8px;overflow:hidden}",
            "figure img{width:100%;display:block;cursor:zoom-in}",
            "figcaption{padding:8px 12px;font-size:13px;color:#4a5568}",
            ".nope{padding:40px;text-align:center;color:#8a94a6;background:#fff;border:1px dashed #d5dbe5;border-radius:8px}",
            "footer{color:#8a94a6;font-size:12px;text-align:center;padding:18px}",
            "#lb{display:none;position:fixed;inset:0;background:rgba(12,16,26,.86);z-index:10;cursor:zoom-out}",
            "#lb img{max-width:92vw;max-height:92vh;margin:4vh auto;display:block}",
            "</style>",
            "</head>",
            "<body>",
            "<header>",
            f"<h1>{_html.escape(title)}</h1>",
            (
                f"<p>Generated by power-electronics-mcp ({len(sections)} phases, "
                f"{sum(len(s['rows']) for s in sections)} values)</p>"
            ),
            "</header>",
            "<main>",
        ]
        for sec in sections:
            rows.append("<section>")
            rows.append(f"<h2>{_html.escape(sec['heading'])}</h2>")
            rows.append("<table><tr><th>Quantity</th><th>Value</th><th>Unit</th></tr>")
            for r_ in sec["rows"]:
                cells = [_html.escape(str(r_[k])) for k in ("key", "value", "unit")]
                rows.append(
                    f"<tr><td>{cells[0]}</td><td>{cells[1]}</td><td>{cells[2]}</td></tr>"
                )
            rows.append("</table></section>")
        if chart_imgs:
            rows.append("<section><h2>Charts</h2><div class='grid'>")
            for i, (b64, label) in enumerate(chart_imgs):
                rows.append(
                    f"<figure><img src='data:image/png;base64,{b64}' alt='{_html.escape(label)}' "
                    f"onclick='zoom(this)'><figcaption>{_html.escape(label)}</figcaption></figure>"
                )
            rows.append("</div></section>")
        if pcb_img or field_imgs:
            rows.append("<section><h2>Renders</h2><div class='grid'>")
            if pcb_img:
                rows.append(
                    "<figure><img src='data:image/png;base64,"
                    + pcb_img
                    + "' alt='PCB' onclick='zoom(this)'><figcaption>PCB layout (KiCad render)</figcaption></figure>"
                )
            else:
                rows.append("<div class='nope'>PCB render unavailable</div>")
            for b64 in field_imgs:
                rows.append(
                    "<figure><img src='data:image/png;base64,"
                    + b64
                    + "' alt='field' onclick='zoom(this)'><figcaption>Magnetic flux density |B| (Elmer)</figcaption></figure>"
                )
            rows.append("</div></section>")
        if conclusion:
            rows.append(
                f"<section><h2>Conclusion</h2><p>{_html.escape(conclusion)}</p></section>"
            )
        rows += [
            "</main>",
            "<footer>power-electronics-mcp &middot; design_html &middot; self-contained (no external assets)</footer>",
            "<div id='lb' onclick='zoomOut()'><img id='lbimg'></div>",
            "<script>",
            (
                "function zoom(i){var l=document.getElementById('lb'),m=document.getElementById('lbimg');"
                "m.src=i.src;l.style.display='block'}"
            ),
            "function zoomOut(){document.getElementById('lb').style.display='none'}",
            "</script>",
            "</body>",
            "</html>",
        ]
        return "\n".join(rows)

    def _design_html_chart_png(self, c: dict) -> str:
        import base64
        import io

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        kind, title = c["kind"], c["title"]
        x, y = c["x"], c["y"]
        fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=110)
        if kind == "bar":
            ax.bar([str(v) for v in x], list(y))
        elif kind == "scatter":
            ax.scatter(list(x), list(y), s=14)
        else:
            ax.plot(list(x), list(y))
        ax.set_title(title, fontsize=10)
        if c.get("x_label"):
            ax.set_xlabel(c["x_label"])
        if c.get("y_label"):
            ax.set_ylabel(c["y_label"])
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()

    def _design_html_field_png(self, run_dir: str) -> str:
        import base64
        import glob
        import tempfile

        import pyvista as pv

        files = sorted(glob.glob(str(Path(run_dir) / "m" / "*_t0001.vtu")))
        if not files:
            raise RunnerError(f"no elmer result vtu in {run_dir}")
        g = pv.read(files[0]).linear_copy()
        keys = list(g.point_data)
        bkey = [k for k in keys if "magnetic flux density e" in k.lower()]
        if bkey:
            mag = np.linalg.norm(np.asarray(g.point_data[bkey[0]]), axis=1) * 1e3
        elif "potential" in keys:
            a = np.asarray(g.point_data["potential"], float)
            d = g.compute_derivative(scalars="potential", gradient=True).point_data[
                "gradient"
            ]
            r = np.asarray(g.points)[:, 0]
            br = -d[:, 1]
            bz = d[:, 0] + np.divide(a, r, out=np.zeros_like(a), where=np.abs(r) > 1e-9)
            mag = np.hypot(br, bz) * 1e3
        else:
            raise RunnerError("no magnetic flux density or potential in the result")
        g.point_data["|B| mT"] = mag
        pl = pv.Plotter(off_screen=True, window_size=[720, 560])
        pl.add_mesh(
            g,
            scalars="|B| mT",
            cmap="plasma",
            show_scalar_bar=True,
            scalar_bar_args={"title": "|B| (mT per A)"},
        )
        pl.camera_position = "iso"
        with tempfile.TemporaryDirectory() as td:
            shot = Path(td) / "field.png"
            pl.screenshot(str(shot))
            pl.close()
            return base64.b64encode(shot.read_bytes()).decode()

    def _design_html_pcb_png(self, pcb: str) -> str:
        import base64
        import tempfile

        if not Path(pcb).is_file():
            raise RunnerError(f"pcb file not found: {pcb}")
        if not _tool_available("kicad-cli"):
            raise RunnerError(
                "kicad-cli not found (set PEM_KICAD_CLI_PREFIX or put kicad-cli on PATH)"
            )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pcb.png"
            try:
                r = _run_tool(
                    "kicad-cli",
                    [
                        "pcb",
                        "render",
                        "--side",
                        "top",
                        "--quality",
                        "high",
                        "--background",
                        "opaque",
                        "-o",
                        str(out),
                        pcb,
                    ],
                    cwd=out.parent,
                    timeout=90,
                )
            except SolverError as e:
                raise RunnerError(f"kicad-cli pcb render failed: {e}") from e
            if not r.ok or not out.is_file():
                raise RunnerError(f"kicad-cli pcb render failed: {r.stderr[-200:]}")
            return base64.b64encode(out.read_bytes()).decode()


def design_report(
    t,
    out_dir: str,
    title: str,
    sections: list[dict],
    conclusion: str | None = None,
) -> dict[str, Any]:
    """Write a human-readable markdown design report into out_dir .

    sections: [{heading, rows: [{key, value, unit}]}] - one ## section per entry, each row a
    table line (Quantity | Value | Unit); conclusion: optional closing paragraph. Writes ONE
    report.md into the caller-supplied out_dir (absolute, OUTSIDE the knowledge base -
    refused otherwise; nothing is written anywhere else, a pre-existing symlink at the path is
    refused). No simulation happens here - feed it tool results. Returns the written path and
    the section/row counts. The report passes the vischeck 'report' checker."""
    try:
        return t.design_report(out_dir, title, sections, conclusion)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def vischeck(
    t,
    kind: str,
    target: str | None = None,
    boxes: dict | None = None,
    container: dict | list | None = None,
    tol: float | None = None,
    expect_cell_types: list[str] | None = None,
    expect_volume: float | dict | None = None,
    volume_rtol: float | None = None,
    expect_genus: int | dict | None = None,
    allow: list[str] | None = None,
) -> dict[str, Any]:
    """Text checks of generated artifacts via power_electronics_mcp.modules.qa.vischeck - answer overlaps / cut off /
    collisions / missing / scale? as text instead of looking at pictures.

    kind 'boxes': boxes {name: (x0,y0,z0,x1,y1,z1)} inside a container (one box or {name: box})
    - pure numpy, GEOM-ENVELOPE findings. kind 'report': target = markdown file path
    (REP-PLACEHOLDER, REP-LIST-NOBLANK, raw math...). kind 'mesh': target = a vtu/vtk mesh with
    optional expect_cell_types / expect_volume / volume_rtol / expect_genus (needs pyvista,
    else degrades). kind 'atlas' needs playwright - degrades with a clear error when the dep is
    missing, never a fake pass. Returns {ok, passed, result, findings: [{rule_id, level, msg,
    where}], stats}; 'allow' tolerates listed rule ids."""
    try:
        return t.vischeck(
            kind,
            target,
            boxes,
            container,
            tol,
            expect_cell_types,
            expect_volume,
            volume_rtol,
            expect_genus,
            allow,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def design_html(
    t,
    out_dir: str,
    title: str,
    sections: list[dict],
    charts: list[dict] | None = None,
    pcb_path: str | None = None,
    field_dirs: list[str] | None = None,
    conclusion: str | None = None,
) -> dict[str, Any]:
    """Write ONE self-contained interactive demo.html into out_dir (write-gated).

    sections: [{heading, rows: [{key, value, unit}]}] - the per-phase value tables (same shape
    as design_report). charts: [{kind 'line'|'bar'|'scatter', title, x, y, x_label?, y_label?}]
    rendered to inline PNGs. pcb_path: a .kicad_pcb rendered via kicad-cli pcb render.
    field_dirs: elmer_magnetics out_dirs -> |B| field render via pyvista. The page is fully
    self-contained (base64 images, inline CSS/JS, no external assets - works offline). Every
    optional render degrades independently: a failure is reported in 'degraded' and shown as a
    placeholder, never breaks the page. Writes ONLY demo.html into the caller-supplied out_dir
    (absolute, OUTSIDE the knowledge base - refused otherwise, symlink refused)."""
    try:
        return t.design_html(
            out_dir,
            title,
            sections,
            charts,
            pcb_path,
            field_dirs,
            conclusion,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def viz_report(
    t,
    out_dir: str,
    rows: list[dict],
    columns: list[str],
    title: str,
    sweep_id: str | None = None,
) -> dict[str, Any]:
    """Design sweep report via power_electronics_mcp.modules.delivery.viz.sweep.write_sweep .

    Give a list of result rows [{col1: v, col2: v, ...}] and the columns to include
    (numeric or string-valued). A column is numeric when EVERY value is a number;
    otherwise the whole column is exported as categorical strings - a mixed 'value'
    column like [3044, "PQ 40/40"] is fine. The tool writes ONE report file into the
    caller-supplied out_dir (absolute, OUTSIDE the knowledge base - refused otherwise;
    nothing is written anywhere else). No simulation happens here - feed it tool
    results (e.g. a frequency sweep of core_loss) to summarize.
    Raises when columns are missing from the rows."""
    try:
        return t.viz_report(out_dir, rows, columns, title, sweep_id)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def datasheet_curves(t, svg_path: str) -> dict[str, Any]:
    """Digitise curves from a datasheet SVG via power_electronics_mcp.modules.datasheet.svgcurves .

    svg_path: the caller's .svg file (strokes with fill=none + stroke-width are read). Returns
    the digitised strokes (points in page coords) + attributes, ready to map to physical axes
    (log_axis on f, linear on B) and feed core_loss curve data."""
    try:
        return t.datasheet_curves(svg_path)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def viz_publish(
    t,
    out_dir: str,
    run_dir: str,
    mid: str,
    title: str,
    description: str,
    windings: list[dict],
    ops: list[dict],
    core_mu_r: float = 2300.0,
    core_body: str = "core",
    facts: list | None = None,
    esb_tol: float = 0.05,
) -> dict[str, Any]:
    """LE-Atlas browser data set from a persisted elmer_magnetics 3D run (power_electronics_mcp.modules.delivery.viz.rev3d_export.export).

    run_dir: the directory elmer_magnetics wrote with its out_dir (mesh m/, per-case
    res_<case>_*_t0001.vtu, mesh.names). windings: [{name, stem (result case, lower case), body
    (Elmer body e.g. c_p), n (turns)}] - the export verifies all cases share ONE mesh. ops:
    [{key, label, t_s (one period), i (currents per winding), v (voltages)}] - every op must
    follow the FEM equivalent circuit (esb_check <= esb_tol, otherwise an error, never a silent
    publish). Writes the LE-Atlas data set into out_dir (write-gated, OUTSIDE the KB) and
    returns the written files. Requires pyvista; degrades with a clear error when absent."""
    try:
        return t.viz_publish(
            out_dir,
            run_dir,
            mid,
            title,
            description,
            windings,
            ops,
            core_mu_r,
            core_body,
            facts,
            esb_tol,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


TOOLS = [
    design_report,
    vischeck,
    design_html,
    viz_report,
    datasheet_curves,
    viz_publish,
]
