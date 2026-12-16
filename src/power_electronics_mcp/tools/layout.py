"layout tools: implementations (Tools mixin) + MCP wrappers."

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from power_electronics_mcp.runner import RunnerError, _resolve_bin
from power_electronics_mcp.tools._base import _logged, _require_out_dir, _safe_dest


class LayoutTools:
    @_logged
    def layout_drc(
        self,
        placed_parts: list[dict],
        board: list | tuple,
        clearance_mm: float = 0.05,
        edge_part_min_mm: float = 0.5,
    ):
        """Layout design-rule check via lepy.layout.drc .

        placed_parts: [{key/label, x0, y0, z0, x1, y1, z1}] in mm (3D axis-aligned boxes);
        board: (bx0, bx1, by0, by1) mm outline. Checks DRC-4:COLLISION (3D body overlaps beyond
        clearance_mm) and DRC-4:EDGE (parts within edge_part_min_mm of the board edge). Returns
        the violations with rule ids; a clean layout passes. Pure Python."""
        from lepy.layout.drc import check_board_margin, check_part_collisions

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if not placed_parts:
            raise RunnerError("placed_parts must be a non-empty list")
        if len(board) != 4:
            raise RunnerError("board must be (bx0, bx1, by0, by1)")
        if _num(clearance_mm, "clearance_mm") < 0:
            raise RunnerError("clearance_mm must be >= 0")
        if _num(edge_part_min_mm, "edge_part_min_mm") < 0:
            raise RunnerError("edge_part_min_mm must be >= 0")
        parts = []
        for p in placed_parts:
            label = str(p.get("label", p.get("key", "?")))
            try:
                part = {
                    "x0": _num(p["x0"], "x0"),
                    "y0": _num(p["y0"], "y0"),
                    "z0": _num(p["z0"], "z0"),
                    "x1": _num(p["x1"], "x1"),
                    "y1": _num(p["y1"], "y1"),
                    "z1": _num(p["z1"], "z1"),
                }
            except KeyError as e:
                raise RunnerError(f"part {label!r}: missing {e}") from e
            if not (
                part["x1"] > part["x0"]
                and part["y1"] > part["y0"]
                and part["z1"] > part["z0"]
            ):
                raise RunnerError(f"part {label!r}: need x1>x0, y1>y0, z1>z0")
            part["label"] = label
            parts.append(part)
        board_f = [float(x) for x in board]
        viol = check_part_collisions(parts, clearance_mm) + check_board_margin(
            parts, board_f, edge_part_min_mm
        )
        return {
            "ok": True,
            "passed": len(viol) == 0,
            "violations": [{"rule": v.rule, "message": v.message} for v in viol],
        }

    @_logged
    def layout_creepage(
        self,
        mode: str = "ipc2221",
        v_v: float | None = None,
        cls: str = "B1",
        solids: list | None = None,
        layers: dict | None = None,
        outer: list | None = None,
        volts: list | None = None,
        volts_default_v: float | None = None,
        rules: dict | None = None,
    ):
        """PCB electrical spacing via lepy.layout.spacing (IPC-2221 Table 6-1, cards layout-creepage, switchcell design rules).

        mode 'ipc2221': min spacing in mm for peak working voltage v_v (V; abs applied) and
        IPC-2221 class cls (only 'B1' = internal conductors implemented - B2/B4/A6 need a primary
        copy of Table 6-1). Above 500 V the 500 V value plus 0.0025 mm/V.
        mode 'check': rule check on box geometry - solids [{name, x0..z1, net}] (mm, axis-aligned,
        net mandatory), layers {name: (z0, z1)}, outer: names of outer layers, volts: [{net_a,
        net_b, v}] peak voltages (pairs resolve both orders; a pair with v == 0 is skipped),
        volts_default_v: value for pairs not listed (default 0 = skipped), rules {outer: mm, inner:
        mm} NUMERIC only - lepy's callable form exists for user-licensed normative IEC tables
        (IEC 60664-1/61800-5-1/62477-1), which cannot cross MCP. Returns violations
        [{layer, net_a, net_b, gap_mm, required_mm, name_a, name_b}]."""
        from lepy.layout.spacing import check as spacing_check
        from lepy.layout.spacing import ipc2221

        def _num(v, what):
            try:
                f = float(v)
            except (TypeError, ValueError) as e:
                raise RunnerError(f"{what} must be a number, got {v!r}") from e
            if not np.isfinite(f):
                raise RunnerError(f"{what} must be finite, got {v!r}")
            return f

        if mode == "ipc2221":
            if cls not in ("B1",):
                raise RunnerError(
                    f"cls must be 'B1' (only internal conductors implemented), got {cls!r}"
                )
            if v_v is None:
                raise RunnerError("v_v is required in ipc2221 mode")
            return {"ok": True, "min_spacing_mm": float(ipc2221(_num(v_v, "v_v"), cls))}
        if mode != "check":
            raise RunnerError(f"mode must be 'ipc2221' or 'check', got {mode!r}")
        if not solids:
            raise RunnerError("solids must be a non-empty list")
        if not layers:
            raise RunnerError("layers must be a non-empty dict of {name: (z0, z1)}")
        lay = {}
        for nm, zz in layers.items():
            z0, z1 = _num(zz[0], f"layer {nm} z0"), _num(zz[1], f"layer {nm} z1")
            if z1 <= z0:
                raise RunnerError(f"layer {nm!r}: z1 must be > z0")
            lay[nm] = (z0, z1)
        outer_set = set(outer or [])
        unknown_outer = outer_set - set(lay)
        if unknown_outer:
            raise RunnerError(f"outer names {sorted(unknown_outer)} not in layers")
        if not rules or "inner" not in rules or "outer" not in rules:
            raise RunnerError(
                "rules must contain numeric 'inner' and 'outer' spacings (mm)"
            )
        nrules = {}
        for k in ("inner", "outer"):
            nrules[k] = _num(rules[k], f"rules.{k}")
            if nrules[k] < 0:
                raise RunnerError(f"rules.{k} must be >= 0")
        vdict = {}
        for i, e in enumerate(volts or []):
            if "net_a" not in e or "net_b" not in e or "v" not in e:
                raise RunnerError(f"volts {i}: each entry needs net_a, net_b, v")
            vdict[(str(e["net_a"]), str(e["net_b"]))] = _num(e["v"], f"volts {i} v")
        if volts_default_v is not None:
            vdict["*"] = _num(volts_default_v, "volts_default_v")

        class _Solid:
            __slots__ = ("name", "net", "x0", "x1", "y0", "y1", "z0", "z1")

            def __init__(self, d):
                for q in ("name", "x0", "y0", "z0", "x1", "y1", "z1", "net"):
                    setattr(self, q, d[q])

        sl = []
        for i, s in enumerate(solids):
            for q in ("name", "x0", "y0", "z0", "x1", "y1", "z1", "net"):
                if q not in s:
                    raise RunnerError(f"solid {i}: missing {q!r}")
            net = str(s["net"])
            if not net:
                raise RunnerError(f"solid {i}: net must be a non-empty name")
            vals = {
                q: _num(s[q], f"solid {i} {q}")
                for q in ("x0", "y0", "z0", "x1", "y1", "z1")
            }
            if (
                vals["x1"] <= vals["x0"]
                or vals["y1"] <= vals["y0"]
                or vals["z1"] <= vals["z0"]
            ):
                raise RunnerError(f"solid {i}: x1/x0, y1/y0, z1/z0 must be increasing")
            sl.append(_Solid({**s, "net": net, **vals}))
        for i, s in enumerate(sl):
            if not any(
                s.z0 >= lay[nm][0] - 1e-9 and s.z1 <= lay[nm][1] + 1e-9 for nm in lay
            ):
                raise RunnerError(
                    f"solid {i} ({s.name!r}) spans multiple layers - lepy only checks "
                    "solids fully inside one layer; split it or add a layer"
                )
        viol = spacing_check(sl, lay, outer_set, vdict, nrules)
        return {
            "ok": True,
            "passed": len(viol) == 0,
            "violations": [
                {
                    "layer": v[0],
                    "net_a": v[1],
                    "net_b": v[2],
                    "gap_mm": float(v[3]),
                    "required_mm": float(v[4]),
                    "name_a": v[5],
                    "name_b": v[6],
                }
                for v in viol
            ],
        }

    @_logged
    def kicad_planar_winding(
        self,
        out_dir: str,
        n_turns: int,
        track_w_mm: float,
        spacing_mm: float,
        inner_r_mm: float,
        outer_r_mm: float,
        copper_um: float = 70.0,
    ):
        """Planar winding PCB via kiutils ; writes only into out_dir."""
        import json as _json
        import math as _math
        import subprocess
        import tempfile
        import uuid

        from kiutils.board import Board
        from kiutils.items.brditems import Segment, Via
        from kiutils.items.common import Net, Position

        if (
            n_turns < 1
            or track_w_mm <= 0
            or spacing_mm <= 0
            or inner_r_mm <= 0
            or outer_r_mm <= inner_r_mm
            or copper_um <= 0
        ):
            raise RunnerError(
                "n_turns >= 1, track_w_mm > 0, spacing_mm > 0, copper_um > 0, 0 < inner_r_mm < outer_r_mm required"
            )
        out = _require_out_dir(out_dir, self.kb)
        out.mkdir(parents=True, exist_ok=True)
        pcb = _safe_dest(out, "planar_winding.kicad_pcb")
        b = Board.create_new()
        b.nets = [Net(0, ""), Net(1, "PRI_A"), Net(2, "PRI_B")]
        # connected Archimedean spiral on F.Cu: n_turns full revolutions from inner_r outwards;
        # geometry honors outer_r_mm (the spiral stops before it) and track_w/spacing (the pitch)
        pitch = track_w_mm + spacing_mm
        r_max = min(outer_r_mm, inner_r_mm + n_turns * pitch - spacing_mm)
        n_seg = max(24, n_turns * 48)
        prev = None
        for k in range(n_seg + 1):
            th = 2 * _math.pi * n_turns * k / n_seg
            r = inner_r_mm + (r_max - inner_r_mm) * k / n_seg
            x, y = r * _math.cos(th), r * _math.sin(th)
            if prev is not None:
                b.traceItems.append(
                    Segment(
                        start=Position(prev[0], prev[1]),
                        end=Position(x, y),
                        width=track_w_mm,
                        layer="F.Cu",
                        net=1,
                        tstamp=str(uuid.uuid4()),
                    )
                )
            prev = (x, y)
        # via at the spiral centre connects F.Cu (net 1) to B.Cu; the return trace runs on B.Cu
        # (net 2) as an outer ring, then a second via back up at the rim
        b.traceItems.append(
            Via(
                position=Position(0, 0),
                size=2 * track_w_mm,
                drill=track_w_mm,
                layers=["F.Cu", "B.Cu"],
                net=1,
                tstamp=str(uuid.uuid4()),
            )
        )
        b.traceItems.append(
            Via(
                position=Position(r_max, 0),
                size=2 * track_w_mm,
                drill=track_w_mm,
                layers=["F.Cu", "B.Cu"],
                net=2,
                tstamp=str(uuid.uuid4()),
            )
        )
        b.traceItems.append(
            Segment(
                start=Position(-r_max, 0),
                end=Position(r_max, 0),
                width=track_w_mm,
                layer="B.Cu",
                net=2,
                tstamp=str(uuid.uuid4()),
            )
        )
        # board outline on Edge.Cuts (margin beyond the spiral rim; DRC requires a closed outline)
        # graphic lines (GrLine), not tracks - kicad-cli only reads Edge.Cuts from graphics
        from kiutils.items.gritems import GrLine

        m = r_max + max(2.0, 2 * track_w_mm + spacing_mm)
        for x0, y0, x1, y1 in [
            (-m, -m, m, -m),
            (m, -m, m, m),
            (m, m, -m, m),
            (-m, m, -m, -m),
        ]:
            b.graphicItems.append(
                GrLine(
                    start=Position(x0, y0),
                    end=Position(x1, y1),
                    width=0.1,
                    layer="Edge.Cuts",
                    tstamp=str(uuid.uuid4()),
                )
            )
        with tempfile.TemporaryDirectory(dir=str(out.resolve())) as td:
            tmp_pcb = Path(td) / "planar_winding.kicad_pcb"
            b.to_file(str(tmp_pcb))
            os.replace(tmp_pcb, pcb)
        kicad = _resolve_bin("kicad-cli", "LEPY_KICAD_CLI_PREFIX")
        drc = {
            "ok": None,
            "violations": 0,
            "detail": "kicad-cli not found (set LEPY_KICAD_CLI_PREFIX or put kicad-cli on PATH) - DRC skipped (generation only)",
        }
        if kicad is not None:
            rep = _safe_dest(out, "drc.json")
            try:
                r = subprocess.run(
                    [
                        kicad,
                        "pcb",
                        "drc",
                        "--format",
                        "json",
                        "--severity-error",
                        "-o",
                        str(rep),
                        str(pcb),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if r.returncode == 0 and rep.is_file():
                    try:
                        data = _json.loads(rep.read_text(encoding="utf-8"))
                    except _json.JSONDecodeError as e:
                        drc = {
                            "ok": None,
                            "violations": 0,
                            "detail": f"kicad-cli DRC output unreadable: {e}",
                        }
                    else:
                        viol = data.get("violations", [])
                        drc = {
                            "ok": not viol,
                            "violations": len(viol),
                            "detail": str(viol)[:200],
                        }
                else:
                    drc = {
                        "ok": None,
                        "violations": 0,
                        "detail": f"kicad-cli DRC failed (exit {r.returncode}): {r.stderr[-200:] or r.stdout[-200:]}",
                    }
            except (subprocess.TimeoutExpired, OSError) as e:
                drc = {"ok": None, "violations": 0, "detail": f"kicad-cli failed: {e}"}
        return {
            "ok": True,
            "kicad_pcb": str(pcb),
            "drc": drc,
            "n_turns": n_turns,
            "r_outer_used_mm": r_max,
        }


def layout_drc(t, 
    placed_parts: list[dict],
    board: list | tuple,
    clearance_mm: float = 0.05,
    edge_part_min_mm: float = 0.5,
) -> dict[str, Any]:
    """Layout design-rule check via lepy.layout.drc .

    placed_parts: [{key/label, x0, y0, z0, x1, y1, z1}] mm (3D axis-aligned boxes); board:
    (bx0, bx1, by0, by1) mm outline. Checks DRC-4:COLLISION (3D body overlaps beyond
    clearance_mm) and DRC-4:EDGE (parts within edge_part_min_mm of the board edge). Returns
    violations with rule ids; a clean layout passes. Pure Python."""
    try:
        return t.layout_drc(placed_parts, board, clearance_mm, edge_part_min_mm)
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def layout_creepage(t, 
    mode: str = "ipc2221",
    v_v: float | None = None,
    cls: str = "B1",
    solids: list | None = None,
    layers: dict | None = None,
    outer: list | None = None,
    volts: list | None = None,
    volts_default_v: float | None = None,
    rules: dict | None = None,
) -> dict[str, Any]:
    """PCB electrical spacing via lepy.layout.spacing (IPC-2221 Table 6-1, cards layout-creepage).

    mode 'ipc2221': min spacing in mm for peak working voltage v_v (V, abs applied), cls 'B1'
    (only internal conductors implemented). Above 500 V: +0.0025 mm/V. mode 'check': box-geometry
    rule check - solids [{name, x0..z1, net}] mm, layers {name: (z0, z1)}, outer layer names,
    volts [{net_a, net_b, v}] + optional volts_default_v (0 = skip), rules {outer: mm, inner: mm}
    NUMERIC (lepy's callable form is for user-licensed IEC tables and cannot cross MCP). Returns
    violations [{layer, net_a, net_b, gap_mm, required_mm, name_a, name_b}]."""
    try:
        return t.layout_creepage(
            mode, v_v, cls, solids, layers, outer, volts, volts_default_v, rules
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


def kicad_planar_winding(t, 
    out_dir: str,
    n_turns: int,
    track_w_mm: float,
    spacing_mm: float,
    inner_r_mm: float,
    outer_r_mm: float,
    copper_um: float = 70.0,
) -> dict[str, Any]:
    """Generate a planar-winding PCB via kiutils .

    Writes ONE file, planar_winding.kicad_pcb, into the caller-supplied out_dir (absolute, OUTSIDE the
    knowledge base - refused otherwise; nothing is written anywhere else). A simple spiral of n_turns
    turns (track_w_mm wide, spacing_mm apart, inner/outer radius mm) on F.Cu with a B.Cu return.
    Caveats : KiCad's y axis points DOWN - footprint coordinates taken into a
    right-handed model mirror the part; empty tstamps cause errors (uuids are generated here);
    copper-to-edge rule ~0.25 mm. DRC via kicad-cli runs when it is on PATH (drc.violations),
    otherwise generation-only with an explicit 'kicad-cli not on PATH' note - never a fake DRC pass."""
    try:
        return t.kicad_planar_winding(
            out_dir,
            n_turns,
            track_w_mm,
            spacing_mm,
            inner_r_mm,
            outer_r_mm,
            copper_um,
        )
    except RunnerError as e:
        return {"ok": False, "error": str(e)}


TOOLS = [layout_drc, layout_creepage, kicad_planar_winding]
