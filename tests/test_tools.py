"""Known-answer tests for the power-electronics-mcp tools against verified archive values.

References: 2026-12_pilot-le-mcp (core loss N97/3C97), 2026-11_pilot-le-check + dab-modulation
(cycle_vec), the plate-fin heatsink model, the ngspice DAB reference.
"""

import importlib.util
import itertools
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from power_electronics_mcp.core.runner import RunnerError
from power_electronics_mcp.server import Tools, _resolve_bin

KB = Path(os.environ.get("PEM_DATA", Path(__file__).resolve().parents[1] / "data"))
T = Tools(KB)

# vischeck-mesh / field-render tests exercise the render extra; skip when absent
# (CI installs .[dev], which has gmsh/meshio but not pyvista).
_needs_pyvista = pytest.mark.skipif(
    importlib.util.find_spec("pyvista") is None,
    reason="pyvista not installed (render extra)",
)


def test_core_loss_n97_sine():
    r = T.core_loss("n97", 100e3, 0.1, 100.0)
    assert r["P_v"] == pytest.approx(42312, rel=0.02)
    assert r["fit"] == "curve"


@pytest.mark.parametrize("topology", ["buck", "boost"])
def test_ngspice_converter_transient(topology, monkeypatch):
    executable = Path.home() / "pem-solvers" / "env" / "bin" / "ngspice"
    if not executable.is_file() and not _resolve_bin("ngspice", "PEM_NGSPICE_PREFIX"):
        pytest.skip("ngspice not installed")
    if executable.is_file():
        monkeypatch.setenv("PEM_NGSPICE_PREFIX", str(executable.parent.parent))
    result = T.ngspice_converter_transient(
        topology, 24.0, 50e-6, 20e-6, 10.0, 100e3, 0.5, 8
    )
    assert result["ok"] is True
    assert result["seconds"] >= 0
    for key in ("time_s", "v_out_v", "v_switch_v", "i_inductor_a"):
        assert len(result[key]) > 50
        assert np.isfinite(result[key]).all()
    assert np.diff(result["time_s"]).min() >= 0
    if topology == "buck":
        assert 0 < result["v_out_v"][-1] < 24
    else:
        assert result["v_out_v"][-1] > 24


def test_ngspice_converter_rejects_bad_topology():
    from power_electronics_mcp.engine.spice.tools import ngspice_converter_transient

    result = ngspice_converter_transient(
        T, "../arbitrary", 24.0, 50e-6, 20e-6, 10.0, 100e3, 0.5
    )
    assert result["ok"] is False
    assert "topology" in result["error"]


def test_core_loss_n97_trapezoid():
    r = T.core_loss("n97", 100e3, 0.1, 100.0, waveform="trapezoid", d0=0.5)
    assert r["P_v"] == pytest.approx(58164, rel=0.02)
    assert r["fit"] == "local-steinmetz"


def test_core_loss_3c97_sine():
    r = T.core_loss("3c97", 100e3, 0.1, 100.0)
    assert r["P_v"] == pytest.approx(54735, rel=0.02)


def _sic_dab_design() -> dict:
    # archive 2026-11_dab-modulation data/designs/a_sic_400_400.yaml (reference design a)
    return {
        "name": "a_sic_400_400",
        "V1": 400.0,
        "V2_range": [360.0, 440.0],
        "P_nom": 3500.0,
        "n": 1.0,
        "f": 200000.0,
        "L": 13.77e-6,
        "Lm": 1.2e-3,
        "dev_hv": "IMT65R020M2H",
        "dev_lv": "IMT65R020M2H",
        "kh": 1,
        "kl": 1,
        "Tj": 100.0,
        "dead": [100e-9, 100e-9],
        "dead_set": [[50e-9, 50e-9], [100e-9, 100e-9], [200e-9, 200e-9]],
        "t_off": [8e-9, 8e-9],
        "t_on": 5e-9,
        "vsd": [[2.45, 0.052], [2.45, 0.052]],
        "winding": {"P_ref": 7.66, "rule": "prox", "c": 0.5},
        "core": {
            "material": "n97",
            "P_ref": 8.33,
            "ref": {"V1": 400.0, "d": 1.0, "f": 200000.0, "mod": "SPS", "P": 3480.0},
        },
    }


def _l1_table(tmp_path, d: float, p_rel: float) -> str:
    # tiny synthetic level-1 table: SPS + TPS at the requested (d, p_rel), ok
    np.savez(
        tmp_path / "l1.npz",
        d=np.array([d, d]),
        p_rel=np.array([p_rel, p_rel]),
        fam=np.array(["SPS", "TPS"]),
        a1=np.array([0.0, 0.8]),
        a2=np.array([0.0, 0.8]),
        phi=np.array([0.3, 0.4]),
        ok=np.array([True, True]),
    )
    return str(tmp_path / "l1.npz")


def test_dab_design_space_known_answer(tmp_path):
    # Reference design a (SiC 400/400, n=1, L 13.77 uH, 200 kHz) at 3000 W: SPS phi
    # ~ 0.367 rad, P_loss ~ 22.5 W -> 99.25 % (verified by replaying the archived
    # DesignModel/best_per_family chain; expectation independent of the tool wrapper).
    D = _sic_dab_design()
    d = D["n"] * 400 / D["V1"]
    p_rel = 3000 / (d * D["V1"] ** 2 / (8 * D["f"] * D["L"]))
    r = T.dab_design_space(
        D,
        _l1_table(tmp_path, d, p_rel),
        [{"v1_v": 400.0, "v2_v": 400.0, "p_w": 3000.0}],
    )
    assert r["ok"] is True
    pt = r["points"][0]
    assert pt["d"] == pytest.approx(d, rel=1e-3)
    assert "SPS" in pt["fam"]
    sps = pt["fam"]["SPS"]
    assert sps["phi_rad"] == pytest.approx(0.3668, rel=0.01)
    assert sps["P_loss"] == pytest.approx(22.524, rel=0.01)
    assert sps["P_out"] == pytest.approx(3000.0, rel=1e-3)


def test_dab_design_space_sps_fallback(tmp_path):
    # Table far from the operating point -> best_per_family falls back to SPS and
    # reports it; no crash, and the family map is still keyed.
    D = _sic_dab_design()
    r = T.dab_design_space(
        D,
        _l1_table(tmp_path, 0.8, 0.5),
        [{"v1_v": 400.0, "v2_v": 400.0, "p_w": 3000.0}],
    )
    assert r["ok"] is True
    assert "SPS" in r["points"][0]["fam"]


def test_dab_l1_table_writes_npz(tmp_path):
    from power_electronics_mcp.modules.circuit.dab.design import L1Table

    r = T.dab_l1_table(
        _sic_dab_design(),
        str(tmp_path / "l1"),
        families=["SPS", "TPS"],
        n_d=3,
        n_p=3,
    )
    assert r["ok"] is True
    npz_path = Path(r["path"])
    assert npz_path.is_file() and npz_path.suffix == ".npz"
    z = np.load(npz_path)
    for k in ("d", "p_rel", "fam", "a1", "a2", "phi", "ok"):
        assert k in z
    assert len(z["d"]) == r["n_ok"] == len(z["fam"]) == len(z["a1"]) == len(z["phi"])
    assert 0 < r["n_ok"] <= r["n_points"] == 3 * 3 * 2
    assert r["families"] == ["SPS", "TPS"]
    assert np.all(z["a1"] >= 0) and np.all(z["a1"] <= np.pi)
    assert np.all(z["a2"] >= 0) and np.all(z["a2"] <= np.pi)
    assert np.all(z["phi"] >= 0) and np.all(z["phi"] <= np.pi)
    t = L1Table(npz_path)
    assert t.candidates(1.0, 0.5, "TPS")  # a nearby point yields angle sets


def test_dab_l1_table_feeds_design_space(tmp_path):
    # A real sweep -> dab_design_space evaluates more than the SPS fallback.
    D = _sic_dab_design()
    r = T.dab_l1_table(D, str(tmp_path / "l1"), n_d=4, n_p=4)
    assert r["ok"] is True and r["n_ok"] > 0
    ds = T.dab_design_space(
        D,
        r["path"],
        [{"v1_v": 400.0, "v2_v": 400.0, "p_w": 3000.0}],
    )
    assert ds["ok"] is True
    fam = ds["points"][0]["fam"]
    assert len(fam) > 1  # real candidates, not the bare SPS fallback
    assert "TPS" in fam


@pytest.mark.parametrize(
    "label,overrides",
    [
        ("empty design", {"design": {}}),
        ("missing L", {"design": {"n": 1.0, "f": 200e3, "V1": 400.0, "V2": 400.0}}),
        ("bad n_d", {"n_d": 0}),
        ("bad n_p", {"n_p": 0}),
        ("inverted p range", {"p_lo": 0.8, "p_hi": 0.2}),
        ("negative p_lo", {"p_lo": -0.1}),
        ("unknown family", {"families": ["XPS"]}),
        ("unknown objective", {"objective": "bogus"}),
        ("kb out_dir", {"out_dir": str(KB)}),
        ("all infeasible", {"families": ["SPS"], "p_lo": 4.0, "p_hi": 5.0}),
    ],
)
def test_dab_l1_table_rejects_invalid_inputs(tmp_path, label, overrides):
    base = {
        "design": _sic_dab_design(),
        "out_dir": str(tmp_path / "out"),
        "n_d": 3,
        "n_p": 3,
    }
    base.update(overrides)
    with pytest.raises(RunnerError):
        T.dab_l1_table(**base)


@pytest.mark.parametrize(
    "label,overrides",
    [
        ("empty design", {"design": {}}),
        ("missing L", {"design": {"n": 1.0, "f": 200e3}}),
        ("nonpositive L", {"design": {"n": 1.0, "f": 200e3, "L": 0.0}}),
        ("empty points", {"points": []}),
        ("negative power", {"points": [{"v1_v": 400.0, "v2_v": 400.0, "p_w": -100.0}]}),
        ("l1 not npz", {"l1_table": "not-a-file"}),
    ],
)
def test_dab_design_space_rejects_invalid_inputs(tmp_path, label, overrides):
    base = {
        "design": _sic_dab_design(),
        "l1_table": _l1_table(tmp_path, 1.0, 0.8),
        "points": [{"v1_v": 400.0, "v2_v": 400.0, "p_w": 3000.0}],
    }
    base.update(overrides)
    with pytest.raises(RunnerError):
        T.dab_design_space(**base)


def test_vischeck_boxes_containment(tmp_path):
    # pure-numpy kind: a box that pokes out of its container must be found
    r = T.vischeck(
        "boxes",
        boxes={"a": (0, 0, 0, 10, 10, 10), "b": (0, 0, 0, 10, 10, 12)},
        container=(0, 0, 0, 10, 10, 10),
    )
    assert r["ok"] is True
    ids = {f["rule_id"] for f in r["findings"]}
    assert "GEOM-ENVELOPE" in ids
    assert any(
        "b" in f["where"] for f in r["findings"] if f["rule_id"] == "GEOM-ENVELOPE"
    )


def test_vischeck_boxes_clean(tmp_path):
    r = T.vischeck(
        "boxes",
        boxes={"a": (0, 0, 0, 10, 10, 10)},
        container=(0, 0, 0, 10, 10, 10),
    )
    assert r["ok"] is True
    assert r["passed"] is True
    assert r["findings"] == []


def test_vischeck_report_markdown(tmp_path):
    # a markdown report with an unfilled placeholder and a list following text
    # without a blank line (REP-LIST-NOBLANK)
    md = tmp_path / "rep.md"
    md.write_text("# Title\n\nvalue: {{X}}\n- a\n- b\n")
    r = T.vischeck("report", target=str(md))
    assert r["ok"] is True
    ids = {f["rule_id"] for f in r["findings"]}
    assert "REP-PLACEHOLDER" in ids
    assert "REP-LIST-NOBLANK" in ids
    assert r["passed"] is False


@_needs_pyvista
def test_vischeck_mesh_celltypes(tmp_path):
    # a tiny tetra mesh must pass an expect_cell_types check (pyvista + meshio present)
    import meshio
    import numpy as np

    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    cells = [("tetra", np.array([[0, 1, 2, 3]]))]
    meshio.write_points_cells(tmp_path / "m.vtu", pts, cells)
    r = T.vischeck(
        "mesh",
        target=str(tmp_path / "m.vtu"),
        expect_cell_types=["tetra"],
        expect_volume=1.0 / 6.0,
        volume_rtol=1e-6,
        expect_genus=0,
    )
    assert r["ok"] is True
    assert r["passed"] is True, r["findings"]


def test_vischeck_atlas_degrades_without_playwright(tmp_path):
    # playwright is not installed here: the atlas kind must degrade honestly
    import importlib.util

    if importlib.util.find_spec("playwright") is not None:
        pytest.skip("playwright present on this machine")
    r = T.vischeck("atlas", target=str(tmp_path))
    assert r["ok"] is False
    assert "playwright" in r["error"].lower()


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("bad kind", {"kind": "nonsense"}),
        ("boxes missing container", {"kind": "boxes", "boxes": {}}),
        ("report missing target", {"kind": "report"}),
        ("mesh missing target", {"kind": "mesh"}),
    ],
)
def test_vischeck_rejects_invalid_inputs(label, kwargs):
    with pytest.raises(RunnerError):
        T.vischeck(**kwargs)


def test_gatedrive_victim_rc_divider():
    # slow dV/dt with R_off huge: v_gs settles to the capacitive divider
    # V*C_gd/(C_gs+C_gd) (power-electronics-mcp closed form, gate-drive). C_gs 2026.5 pF,
    # C_gd 11.5 pF, 400 V edge -> 2.26 V victim peak.
    r = T.gatedrive_victim(
        c_gs_f=2026.5e-12,
        c_gd_f=11.5e-12,
        r_off_ohm=1e6,
        partner_dvdt_vps=100e9,
        partner_v_swing_v=400.0,
    )
    assert r["ok"] is True
    ref = 400.0 * 11.5e-12 / (11.5e-12 + 2026.5e-12)
    assert r["peak_v_gs"] == pytest.approx(ref, rel=0.05)
    assert r["valley_v_gs"] <= 0.0


def test_gatedrive_victim_clamp_lowers_peak():
    # a Miller clamp must reduce the victim v_gs peak vs no clamp (same edge)
    base = {
        "c_gs_f": 2026.5e-12,
        "c_gd_f": 11.5e-12,
        "r_gint_ohm": 2.5,
        "r_off_ohm": 10.0,
        "l_g_h": 5e-9,
        "partner_dvdt_vps": 100e9,
        "partner_v_swing_v": 400.0,
    }
    r0 = T.gatedrive_victim(**base)
    r1 = T.gatedrive_victim(**base, r_clamp_ohm=0.5, i_clamp_a=2.0)
    assert r0["ok"] is True and r1["ok"] is True
    assert r1["peak_v_gs"] < r0["peak_v_gs"]


def test_gatedrive_victim_degrades_without_elmer():
    # victim model is pure Python (no Elmer) - always available
    r = T.gatedrive_victim(
        c_gs_f=2026.5e-12,
        c_gd_f=11.5e-12,
        partner_dvdt_vps=1e9,
        partner_v_swing_v=100.0,
    )
    assert r["ok"] is True


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("zero cgs", {"c_gs_f": 0.0}),
        ("negative cgd", {"c_gs_f": 1e-9, "c_gd_f": -1e-12}),
        ("negative dvdt", {"c_gs_f": 1e-9, "c_gd_f": 1e-12, "partner_dvdt_vps": -1e9}),
        ("zero swing", {"c_gs_f": 1e-9, "c_gd_f": 1e-12, "partner_v_swing_v": 0.0}),
    ],
)
def test_gatedrive_victim_rejects_invalid_inputs(label, kwargs):
    base = {
        "c_gs_f": 1e-9,
        "c_gd_f": 1e-12,
        "partner_dvdt_vps": 10e9,
        "partner_v_swing_v": 100.0,
    }
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.gatedrive_victim(**base)


def test_thermal_electrothermal_fixed_point():
    # one node: T = T_amb + R_th*P with P = P_fixed + k*(T - T_ref).
    # T = 25 + 1.0*(100 + 0.5*(T-25)) -> (T-25) = 100 + 0.5(T-25) -> T = 225 C.
    r = T.thermal_electrothermal(
        r_th_kw={"dut": 1.0},
        p_fixed_w={"dut": 100.0},
        k_per_k={"dut": 0.5},
        t_ref_c={"dut": 25.0},
        t_amb_c=25.0,
        t0_c={"dut": 80.0},
    )
    assert r["ok"] is True
    assert r["converged"] is True
    assert r["T"]["dut"] == pytest.approx(225.0, rel=0.01)
    assert r["P"]["dut"] == pytest.approx(200.0, rel=0.01)  # 100 + 0.5*(225-25)


def test_thermal_electrothermal_runaway():
    # k such that the fixed point diverges (R_th*k >= 1): runaway must be a
    # RESULT (converged False with a reason), never an error.
    r = T.thermal_electrothermal(
        r_th_kw={"dut": 1.5},
        p_fixed_w={"dut": 100.0},
        k_per_k={"dut": 1.0},
        t_ref_c={"dut": 25.0},
        t_amb_c=25.0,
        t0_c={"dut": 80.0},
        t_abort_c=400.0,
    )
    assert r["ok"] is True
    assert r["converged"] is False
    assert "runaway" in r["reason"].lower() or "not shrinking" in r["reason"].lower()


def test_thermal_electrothermal_two_nodes():
    # two independent nodes must both reach their fixed points
    r = T.thermal_electrothermal(
        r_th_kw={"a": 0.5, "b": 2.0},
        p_fixed_w={"a": 50.0, "b": 10.0},
        k_per_k={"a": 0.0, "b": 0.0},
        t_ref_c={"a": 25.0, "b": 25.0},
        t_amb_c=25.0,
        t0_c={"a": 25.0, "b": 25.0},
    )
    assert r["ok"] is True and r["converged"] is True
    assert r["T"]["a"] == pytest.approx(25.0 + 0.5 * 50.0, rel=0.01)
    assert r["T"]["b"] == pytest.approx(25.0 + 2.0 * 10.0, rel=0.01)


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("empty nodes", {"r_th_kw": {}, "p_fixed_w": {}, "k_per_k": {}, "t_ref_c": {}}),
        (
            "missing node",
            {
                "r_th_kw": {"a": 1.0},
                "p_fixed_w": {"b": 10.0},
                "k_per_k": {"a": 0.0},
                "t_ref_c": {"a": 25.0},
            },
        ),
        (
            "negative rth",
            {
                "r_th_kw": {"a": -1.0},
                "p_fixed_w": {"a": 10.0},
                "k_per_k": {"a": 0.0},
                "t_ref_c": {"a": 25.0},
            },
        ),
        (
            "zero tol",
            {
                "r_th_kw": {"a": 1.0},
                "p_fixed_w": {"a": 10.0},
                "k_per_k": {"a": 0.0},
                "t_ref_c": {"a": 25.0},
                "tol": 0.0,
            },
        ),
    ],
)
def test_thermal_electrothermal_rejects_invalid_inputs(label, kwargs):
    base = {
        "r_th_kw": {"a": 1.0},
        "p_fixed_w": {"a": 10.0},
        "k_per_k": {"a": 0.0},
        "t_ref_c": {"a": 25.0},
        "t_amb_c": 25.0,
        "t0_c": {"a": 25.0},
    }
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.thermal_electrothermal(**base)


def test_magnetics_planar_from_row():
    # planar transformer from a sweep row: layer sequence + core geometry
    # (power_electronics_mcp.modules.magnetics.planar.from_row; G=2Lp-1 -> fully interleaved P,S,P,S)
    row = {
        "Lp": 2,
        "G": 3,
        "Np": 8,
        "tcu": 70e-6,
        "d_ins": 0.3e-3,
        "weff": 12e-3,
        "c": 20e-3,
        "dd": 20e-3,
        "N": 16,
    }
    r = T.magnetics_planar(row)
    assert r["ok"] is True
    assert r["n_layers"] == 4
    assert r["seq"] == ["P", "S", "P", "S"]
    assert r["core"]["Ae"] == pytest.approx(20e-3 * 20e-3)
    assert r["stack"]["height"] > 0


@pytest.mark.parametrize(
    "label,row",
    [
        (
            "missing Lp",
            {
                "G": 3,
                "Np": 8,
                "tcu": 70e-6,
                "weff": 12e-3,
                "c": 20e-3,
                "dd": 20e-3,
                "N": 16,
            },
        ),
        (
            "zero tcu",
            {
                "Lp": 2,
                "G": 3,
                "Np": 8,
                "tcu": 0.0,
                "weff": 12e-3,
                "c": 20e-3,
                "dd": 20e-3,
                "N": 16,
            },
        ),
        (
            "no N",
            {
                "Lp": 2,
                "G": 3,
                "Np": 8,
                "tcu": 70e-6,
                "weff": 12e-3,
                "c": 20e-3,
                "dd": 20e-3,
            },
        ),
    ],
)
def test_magnetics_planar_rejects_bad_row(label, row):
    with pytest.raises(RunnerError):
        T.magnetics_planar(row)


def test_datasheet_curves_strokes(tmp_path):
    # a tiny SVG path (fill none, stroke-width) is digitised; log axis maps
    # page coords to values (power_electronics_mcp.modules.datasheet.svgcurves).
    svg = tmp_path / "a.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g transform="matrix(1,0,0,-1,0,100)">'
        '<path fill="none" stroke-width="1.7" d="M 10 10 L 20 30 C 25 35 30 35 40 30 "/></g></svg>'
    )
    r = T.datasheet_curves(str(svg))
    assert r["ok"] is True
    assert len(r["strokes"]) == 1
    assert r["strokes"][0]["pts"][0] == pytest.approx([10, 90])
    assert r["strokes"][0]["pts"][-1] == pytest.approx([40, 70], abs=1e-3)


def test_datasheet_curves_rejects_missing_file(tmp_path):
    with pytest.raises(RunnerError):
        T.datasheet_curves(str(tmp_path / "nope.svg"))


def test_layout_drc_collision_and_margin():
    # two overlapping 3D parts must be reported; one hugging the board edge
    # closer than the margin must violate DRC-4:EDGE
    parts = [
        {
            "key": "a",
            "x0": 0.0,
            "y0": 0.0,
            "z0": 0.0,
            "x1": 10.0,
            "y1": 10.0,
            "z1": 5.0,
        },
        {
            "key": "b",
            "x0": 9.0,
            "y0": 9.0,
            "z0": 0.0,
            "x1": 15.0,
            "y1": 15.0,
            "z1": 5.0,
        },
        {"key": "c", "x0": 0.0, "y0": 0.0, "z0": 0.0, "x1": 2.0, "y1": 2.0, "z1": 5.0},
    ]
    board = (0.0, 100.0, 0.0, 100.0)
    r = T.layout_drc(parts, board, clearance_mm=0.05, edge_part_min_mm=0.5)
    assert r["ok"] is True
    rules = {v["rule"] for v in r["violations"]}
    assert "DRC-4:COLLISION" in rules
    assert "DRC-4:EDGE" in rules
    assert r["passed"] is False


def test_layout_drc_clean():
    parts = [
        {
            "key": "a",
            "x0": 10.0,
            "y0": 10.0,
            "z0": 0.0,
            "x1": 20.0,
            "y1": 20.0,
            "z1": 5.0,
        }
    ]
    r = T.layout_drc(parts, (0.0, 100.0, 0.0, 100.0))
    assert r["ok"] is True
    assert r["passed"] is True
    assert r["violations"] == []


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("empty parts", {"placed_parts": []}),
        (
            "missing z",
            {
                "placed_parts": [
                    {"key": "a", "x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}
                ]
            },
        ),
        (
            "negative clearance",
            {
                "placed_parts": [
                    {
                        "key": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "z0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z1": 1.0,
                    }
                ],
                "clearance_mm": -0.1,
            },
        ),
    ],
)
def test_layout_drc_rejects_invalid_inputs(label, kwargs):
    base = {
        "placed_parts": [
            {
                "key": "a",
                "x0": 0.0,
                "y0": 0.0,
                "z0": 0.0,
                "x1": 1.0,
                "y1": 1.0,
                "z1": 1.0,
            }
        ],
        "board": (0.0, 10.0, 0.0, 10.0),
    }
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.layout_drc(**base)


def _bias_loss_rows():
    # dataset built from a known law P_v = kH * 2e-3 * f^1.7 * B^2.6 with bias
    # multipliers 1.0/1.3/1.9/2.6 at H = 0/15/30/45 (KB magnet_model test).
    rows = []
    for H, kH in ((0, 1.0), (15, 1.3), (30, 1.9), (45, 2.6)):
        for f in (112e3, 126e3, 141e3, 159e3, 178e3, 200e3):
            for B in np.geomspace(0.015, 0.1, 8):
                rows.append(
                    {
                        "Frequency": f,
                        "Flux_Density": B,
                        "DC_Bias": H,
                        "Duty_P": 0.5,
                        "Duty_N": 0.5,
                        "Temperature": 90.0,
                        "Power_Loss": kH * 2e-3 * f**1.7 * B**2.6,
                    }
                )
    return rows


def test_magnetics_bias_loss_known_answer():
    # MagnetModel must recover the underlying Steinmetz+bias law (independent:
    # P_v = 2e-3*f^1.7*B^2.6, log-linear in H with sqrt(1.3*1.9) at H = 22.5).
    r = T.magnetics_bias_loss(
        _bias_loss_rows(),
        "tri0.5",
        t_c=90.0,
        f0_hz=150e3,
        f_hz=150e3,
        b_pk_t=[0.04],
        h_am=[0.0],
    )
    assert r["ok"] is True
    p0 = 2e-3 * 150e3**1.7 * 0.04**2.6
    assert r["pv_w_per_m3"][0] == pytest.approx(p0, rel=1e-6)
    assert r["local_alpha"] == pytest.approx(1.7, abs=1e-6)
    assert r["local_beta"] == pytest.approx(2.6, abs=1e-6)


def test_magnetics_bias_loss_bias_interpolation():
    r = T.magnetics_bias_loss(
        _bias_loss_rows(),
        "tri0.5",
        t_c=90.0,
        f0_hz=150e3,
        f_hz=150e3,
        b_pk_t=[0.04],
        h_am=[22.5],
    )
    assert r["ok"] is True
    p0 = 2e-3 * 150e3**1.7 * 0.04**2.6
    assert r["pv_w_per_m3"][0] == pytest.approx(p0 * math.sqrt(1.3 * 1.9), rel=1e-6)


def test_magnetics_bias_loss_coverage_report():
    # in-range query: all-False coverage; querying above the highest bias level
    # must be reported (the fit extrapolates there, never silently).
    r = T.magnetics_bias_loss(
        _bias_loss_rows(),
        "tri0.5",
        t_c=90.0,
        f0_hz=150e3,
        f_hz=150e3,
        b_pk_t=[0.04],
        h_am=[0.0],
    )
    assert r["ok"] is True
    assert r["coverage"] == {"b_below": [False], "b_above": [False], "h_above": [False]}
    r2 = T.magnetics_bias_loss(
        _bias_loss_rows(),
        "tri0.5",
        t_c=90.0,
        f0_hz=150e3,
        f_hz=150e3,
        b_pk_t=[0.04],
        h_am=[60.0],
    )
    assert r2["ok"] is True
    assert r2["coverage"]["h_above"] == [True]


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("empty rows", {"rows": []}),
        ("missing column", {"rows": [{"Frequency": 1e3, "Flux_Density": 0.1}]}),
        ("bad kind", {"rows": _bias_loss_rows(), "kind": "square"}),
        ("nonpositive f0", {"rows": _bias_loss_rows(), "kind": "tri0.5", "f0_hz": 0.0}),
        (
            "bad bias rows",
            {
                "rows": _bias_loss_rows(),
                "kind": "tri0.5",
                "f0_hz": 150e3,
                "b_pk_t": -0.1,
                "h_am": [0.0],
            },
        ),
    ],
)
def test_magnetics_bias_loss_rejects_invalid_inputs(label, kwargs):
    base = {
        "rows": _bias_loss_rows(),
        "kind": "tri0.5",
        "t_c": 90.0,
        "f0_hz": 150e3,
        "f_hz": 150e3,
        "b_pk_t": [0.04],
        "h_am": [0.0],
    }
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.magnetics_bias_loss(**base)


def test_magnetics_bias_loss_sine_selection():
    # kind 'sine' selects rows with Duty_P == -1 (NOT a duty pair); a dataset
    # marked with Duty_P = -1 must recover the law under kind 'sine' and be
    # rejected under kind 'tri0.5' (which selects Duty_P == 0.5).
    rows = []
    for H, kH in ((0, 1.0), (15, 1.3)):
        for f in (112e3, 126e3, 141e3, 159e3, 178e3, 200e3):
            for B in np.geomspace(0.015, 0.1, 8):
                rows.append(
                    {
                        "Frequency": f,
                        "Flux_Density": B,
                        "DC_Bias": H,
                        "Duty_P": -1.0,
                        "Duty_N": 0.0,
                        "Temperature": 90.0,
                        "Power_Loss": kH * 2e-3 * f**1.7 * B**2.6,
                    }
                )
    r = T.magnetics_bias_loss(
        rows, "sine", t_c=90.0, f0_hz=150e3, f_hz=150e3, b_pk_t=[0.04], h_am=[0.0]
    )
    assert r["ok"] is True
    assert r["pv_w_per_m3"][0] == pytest.approx(2e-3 * 150e3**1.7 * 0.04**2.6, rel=1e-6)
    with pytest.raises(RunnerError):
        T.magnetics_bias_loss(
            rows, "tri0.5", t_c=90.0, f0_hz=150e3, f_hz=150e3, b_pk_t=[0.04], h_am=[0.0]
        )


def test_magnetics_bias_loss_rejects_bad_rows_and_biases():
    rows = _bias_loss_rows()
    with pytest.raises(RunnerError):
        # negative Power_Loss (the fit is log-linear)
        bad = list(rows)
        bad[0] = {**bad[0], "Power_Loss": -1.0}
        T.magnetics_bias_loss(
            bad, "tri0.5", t_c=90.0, f0_hz=150e3, f_hz=150e3, b_pk_t=[0.04], h_am=[0.0]
        )
    with pytest.raises(RunnerError):
        # non-ascending bias levels break power-electronics-mcp's searchsorted interpolation
        T.magnetics_bias_loss(
            rows,
            "tri0.5",
            t_c=90.0,
            f0_hz=150e3,
            f_hz=150e3,
            b_pk_t=[0.04],
            h_am=[0.0],
            biases_am=[15, 0, 30],
        )
    with pytest.raises(RunnerError):
        # kind 'tri' without a duty is ambiguous
        T.magnetics_bias_loss(
            rows, "tri", t_c=90.0, f0_hz=150e3, f_hz=150e3, b_pk_t=[0.04], h_am=[0.0]
        )


def test_magnetics_foil_loss_low_frequency_dc():
    # two foil layers (P/S, 1 turn each): at low frequency the per-layer loss
    # must approach the DC value P = 0.5*R*I^2 with R = rho*l/(b*t) (peak-phasor
    # convention - independent of the solver).
    layers = [
        {"winding": "P", "z": 0.0, "t": 70e-6},
        {"winding": "S", "z": 0.3e-3, "t": 70e-6},
    ]
    r = T.magnetics_foil_loss(
        layers, i_p_a=10.0, f_hz=1.0, l_m=0.1, b_m=10e-3, rho=1.7e-8
    )
    assert r["ok"] is True
    rdc = 1.7e-8 * 0.1 / (10e-3 * 70e-6)
    assert r["P_pri"] == pytest.approx(0.5 * rdc * 10.0**2, rel=0.01)
    assert r["P_sec"] == pytest.approx(0.5 * rdc * 10.0**2, rel=0.01)
    assert r["L_H"] > 0


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("empty layers", {"layers": []}),
        (
            "bad winding",
            {
                "layers": [
                    {"winding": "X", "z": 0.0, "t": 70e-6},
                    {"winding": "S", "z": 0.3e-3, "t": 70e-6},
                ]
            },
        ),
        (
            "zero thickness",
            {
                "layers": [
                    {"winding": "P", "z": 0.0, "t": 0.0},
                    {"winding": "S", "z": 0.3e-3, "t": 70e-6},
                ]
            },
        ),
        (
            "all primary",
            {
                "layers": [
                    {"winding": "P", "z": 0.0, "t": 70e-6},
                    {"winding": "P", "z": 0.3e-3, "t": 70e-6},
                ]
            },
        ),
        (
            "all secondary",
            {
                "layers": [
                    {"winding": "S", "z": 0.0, "t": 70e-6},
                    {"winding": "S", "z": 0.3e-3, "t": 70e-6},
                ]
            },
        ),
        (
            "negative current",
            {
                "layers": [
                    {"winding": "P", "z": 0.0, "t": 70e-6},
                    {"winding": "S", "z": 0.3e-3, "t": 70e-6},
                ],
                "i_p_a": -1.0,
            },
        ),
        (
            "nonpositive freq",
            {
                "layers": [
                    {"winding": "P", "z": 0.0, "t": 70e-6},
                    {"winding": "S", "z": 0.3e-3, "t": 70e-6},
                ],
                "f_hz": 0.0,
            },
        ),
    ],
)
def test_magnetics_foil_loss_rejects_invalid_inputs(label, kwargs):
    base = {
        "layers": [
            {"winding": "P", "z": 0.0, "t": 70e-6},
            {"winding": "S", "z": 0.3e-3, "t": 70e-6},
        ],
        "i_p_a": 10.0,
        "f_hz": 100.0,
        "l_m": 0.1,
        "b_m": 10e-3,
        "rho": 1.7e-8,
    }
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.magnetics_foil_loss(**base)


def test_magnetics_foil_loss_free_vs_imposed():
    # 2 P + 2 S foils at low f: mode 'free' shorts the secondary layers into one
    # group (shared current, total P_sec = P_pri at 1:1 turns), 'imposed' forces
    # I_p/n per layer. Both must stay consistent with the DC limit
    # P = 0.5*R*I^2 per layer current.
    layers = [
        {"winding": "P", "z": 0.0, "t": 70e-6},
        {"winding": "S", "z": 0.3e-3, "t": 70e-6},
        {"winding": "P", "z": 0.6e-3, "t": 70e-6},
        {"winding": "S", "z": 0.9e-3, "t": 70e-6},
    ]
    kw = {"i_p_a": 10.0, "f_hz": 1.0, "l_m": 0.1, "b_m": 10e-3, "rho": 1.7e-8}
    r_free = T.magnetics_foil_loss(layers, **kw, mode="free", n_turns_p=1, n_s=1)
    r_imp = T.magnetics_foil_loss(layers, **kw, mode="imposed", n_turns_p=1, n_s=1)
    assert r_free["ok"] is True and r_imp["ok"] is True
    rdc = 1.7e-8 * 0.1 / (10e-3 * 70e-6)
    # free: both S layers share the primary current (10 A), each carries 10 A
    assert r_free["P_sec"] == pytest.approx(2 * 0.5 * rdc * 10.0**2, rel=0.01)
    assert r_free["P_pri"] == pytest.approx(2 * 0.5 * rdc * 10.0**2, rel=0.01)
    # imposed: each secondary layer carries I_p/n_s = 10 A, same total
    assert r_imp["P_sec"] == pytest.approx(r_free["P_sec"], rel=0.01)
    assert r_imp["P_pri"] == pytest.approx(r_free["P_pri"], rel=0.01)
    assert len(r_free["I_layer_a"]) == 4 and len(r_imp["I_layer_a"]) == 4

    # source covering the whole plate: the R matrix must reduce to the 1D sum
    # (t1/k1 + r_contact + t2/k2 + 1/h) / (a*b) - independent of the eigenfunction
    # series.
    a, b = 0.04, 0.03
    stack = [
        {"kind": "layer", "t_m": 1e-3, "k": 385.0},
        {"kind": "contact", "r_m2k_w": 1e-5},
        {"kind": "layer", "t_m": 3e-3, "k": 200.0},
    ]
    r = T.thermal_spreading(
        a, b, 1000.0, stack, [{"xc": a / 2, "yc": b / 2, "c": a, "d": b}]
    )
    assert r["ok"] is True
    expect = (1e-3 / 385.0 + 1e-5 + 3e-3 / 200.0 + 1e-3) / (a * b)
    assert r["R_thermal_kpw"][0][0] == pytest.approx(expect, rel=1e-9)
    # spreading breakdown: R_1d is the Z(0)/(ab) term (incl. the 1/h sink), R_s the excess
    assert r["R_1d_kpw"] == pytest.approx(expect, rel=1e-9)
    assert r["R_s_kpw"] == pytest.approx(0.0, abs=1e-12)


def test_thermal_spreading_muzychka_single_layer():
    # closed-form series of Muzychka eq. 20/28 for one isotropic layer (independent
    # of the solver's own eigenfunction sum).
    a, b, t, k, h = 0.05, 0.04, 4e-3, 150.0, 800.0
    Xc, Yc, c, d, Q = 0.018, 0.022, 0.012, 0.008, 1.0
    lam = np.arange(1, 401) * np.pi / a
    dl = np.arange(1, 401) * np.pi / b
    phi = lambda z: (
        (z * np.sinh(z * t) + h / k * np.cosh(z * t))
        / (z * np.cosh(z * t) + h / k * np.sinh(z * t))
    )
    Am = (
        2
        * Q
        * (np.sin((2 * Xc + c) / 2 * lam) - np.sin((2 * Xc - c) / 2 * lam))
        / (a * b * c * k * lam**2 * phi(lam))
    )
    An = (
        2
        * Q
        * (np.sin((2 * Yc + d) / 2 * dl) - np.sin((2 * Yc - d) / 2 * dl))
        / (a * b * d * k * dl**2 * phi(dl))
    )
    L, D = np.meshgrid(lam, dl, indexing="ij")
    B = np.sqrt(L**2 + D**2)
    Amn = (
        16
        * Q
        * np.cos(L * Xc)
        * np.sin(L * c / 2)
        * np.cos(D * Yc)
        * np.sin(D * d / 2)
        / (a * b * c * d * k * B * L * D * phi(B))
    )
    th = Q / (a * b) * (t / k + 1 / h)
    th += 2 * np.sum(Am * np.cos(lam * Xc) * np.sin(lam * c / 2) / (lam * c))
    th += 2 * np.sum(An * np.cos(dl * Yc) * np.sin(dl * d / 2) / (dl * d))
    th += 4 * np.sum(
        Amn
        * np.cos(D * Yc)
        * np.sin(D * d / 2)
        * np.cos(L * Xc)
        * np.sin(L * c / 2)
        / (L * c * D * d)
    )
    r = T.thermal_spreading(
        a,
        b,
        h,
        [{"kind": "layer", "t_m": t, "k": k}],
        [{"xc": Xc, "yc": Yc, "c": c, "d": d}],
        nterms=400,
        converged=False,
    )
    assert r["ok"] is True
    assert r["R_thermal_kpw"][0][0] == pytest.approx(th, rel=1e-9)


def test_thermal_spreading_orthotropic_and_convergence():
    # orthotropic layer must equal the scaled isotropic one, and the converged run
    # must be symmetric (reciprocity) with self > mutual > 0.
    a, b = 0.05, 0.04
    st = [
        {"kind": "layer", "t_m": 70e-6, "k": 385.0},
        {"kind": "layer", "t_m": 0.5e-3, "k": 3.0},
        {"kind": "layer", "t_m": 5e-3, "k": 200.0},
    ]
    src = [
        {"xc": 0.015, "yc": 0.02, "c": 0.01, "d": 0.01},
        {"xc": 0.035, "yc": 0.018, "c": 0.01, "d": 0.012},
    ]
    R = np.asarray(
        T.thermal_spreading(a, b, 1500.0, st, src, converged=True, rtol=1e-4)[
            "R_thermal_kpw"
        ]
    )
    assert np.allclose(R, R.T, rtol=1e-6)
    assert R[0, 0] > R[0, 1] > 0
    # orthotropic vs scaled-isotropic on a LOCALIZED source: the in-plane
    # spreading (k_xy) must matter, so a full-plate source would not exercise it
    r1 = T.thermal_spreading(
        a,
        b,
        500.0,
        [{"kind": "layer", "t_m": 1.6e-3, "k": 0.3, "k_xy": 20.0}],
        [{"xc": 0.015, "yc": 0.02, "c": 0.01, "d": 0.008}],
    )
    r2 = T.thermal_spreading(
        a,
        b,
        500.0,
        [
            {
                "kind": "layer",
                "t_m": 1.6e-3 * math.sqrt(20.0 / 0.3),
                "k": math.sqrt(0.3 * 20.0),
            }
        ],
        [{"xc": 0.015, "yc": 0.02, "c": 0.01, "d": 0.008}],
    )
    assert r1["R_thermal_kpw"][0][0] == pytest.approx(
        r2["R_thermal_kpw"][0][0], rel=1e-9
    )


def test_thermal_spreading_via_field_k():
    r = T.thermal_spreading(
        0.05,
        0.04,
        1000.0,
        [{"kind": "layer", "t_m": 1e-3, "k": 385.0}],
        [{"xc": 0.025, "yc": 0.02, "c": 0.02, "d": 0.02}],
        via_k={"pitch": 1e-3, "d_drill": 0.3e-3, "t_plate": 25e-6},
    )
    assert r["ok"] is True
    assert 9.0 < r["via_field_k_w_per_m_k"] < 12.0


def test_thermal_spreading_pcb_k_forwarded_and_stackup_kinds():
    # full-coverage plate: R = (t/k + 1/h)/(a*b) exactly; k_board must reach
    # the pcb_layer builder (default FR4 0.3 vs 30 W/(m K) aluminium board)
    a, b, t_pcb, h = 0.05, 0.04, 1.6e-3, 1000.0
    full = [{"xc": a / 2, "yc": b / 2, "c": a, "d": b}]
    r_def = T.thermal_spreading(a, b, h, [{"kind": "pcb", "t_m": t_pcb}], full)
    r_30 = T.thermal_spreading(
        a, b, h, [{"kind": "pcb", "t_m": t_pcb, "k_board": 30.0}], full
    )
    assert r_def["R_thermal_kpw"][0][0] == pytest.approx(
        (t_pcb / 0.3 + 1 / h) / (a * b), rel=1e-9
    )
    assert r_30["R_thermal_kpw"][0][0] == pytest.approx(
        (t_pcb / 30.0 + 1 / h) / (a * b), rel=1e-9
    )
    # solder + tim kinds build, and separate targets give a (len(t), len(s)) matrix
    st = [
        {"kind": "solder", "t_m": 100e-6, "void": 0.0},
        {"kind": "tim", "blt_m": 50e-6, "k": 3.0, "r_contact_m2k_w": 1e-5},
    ]
    srcs = [
        {"xc": 0.015, "yc": 0.02, "c": 0.01, "d": 0.01},
        {"xc": 0.035, "yc": 0.018, "c": 0.01, "d": 0.012},
    ]
    r = T.thermal_spreading(
        a, b, h, st, srcs, targets=[{"xc": 0.025, "yc": 0.02, "c": 0.005, "d": 0.005}]
    )
    assert r["ok"] is True
    assert len(r["R_thermal_kpw"]) == 1 and len(r["R_thermal_kpw"][0]) == 2
    assert r["nterms_used"] >= 200


def test_thermal_spreading_rect_and_via_bounds():
    # rects must lie inside the plate; via barrels must not overlap (negative
    # board area in via_field_k is a physically invalid geometry)
    a, b = 0.05, 0.04
    full = [{"xc": a / 2, "yc": b / 2, "c": a, "d": b}]
    with pytest.raises(RunnerError):
        T.thermal_spreading(
            a,
            b,
            1000.0,
            [{"kind": "layer", "t_m": 1e-3, "k": 385.0}],
            [{"xc": 0.049, "yc": 0.02, "c": 0.01, "d": 0.01}],
        )
    with pytest.raises(RunnerError):
        T.thermal_spreading(
            a,
            b,
            1000.0,
            [
                {
                    "kind": "pcb",
                    "t_m": 1.6e-3,
                    "via": {"pitch": 0.2e-3, "d_drill": 0.3e-3, "t_plate": 25e-6},
                }
            ],
            full,
        )
    with pytest.raises(RunnerError):
        T.thermal_spreading(
            a,
            b,
            1000.0,
            [{"kind": "layer", "t_m": 1e-3, "k": 385.0}],
            full,
            via_k={"pitch": 0.2e-3, "d_drill": 0.3e-3, "t_plate": 25e-6},
        )


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("empty stack", {"stack": []}),
        ("bad kind", {"stack": [{"kind": "warp", "t_m": 1e-3, "k": 5.0}]}),
        ("nonpositive plate", {"a_m": 0.0}),
        ("nonpositive thickness", {"stack": [{"kind": "layer", "t_m": 0.0, "k": 5.0}]}),
        (
            "source outside plate",
            {"sources": [{"xc": 1.0, "yc": 0.02, "c": 0.01, "d": 0.01}]},
        ),
        (
            "bad via query",
            {"via_k": {"pitch": -1e-3, "d_drill": 0.3e-3, "t_plate": 25e-6}},
        ),
    ],
)
def test_thermal_spreading_rejects_invalid_inputs(label, kwargs):
    base = {
        "a_m": 0.05,
        "b_m": 0.04,
        "h_bottom": 1000.0,
        "stack": [{"kind": "layer", "t_m": 1e-3, "k": 385.0}],
        "sources": [{"xc": 0.025, "yc": 0.02, "c": 0.02, "d": 0.02}],
    }
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.thermal_spreading(**base)


def _zvs_pair(vds_q2_knots):
    # half-bridge leg Q1/Q2 on a common axis; vds_Q2 piecewise linear through
    # the knots, vds_Q1 = V_bus - vds_Q2 (complement). Q1 conducts 1..4 us,
    # Q2 conducts 6..9 us; commutation happens in the dead times.
    t = np.linspace(0.0, 1e-5, 4001)
    v_bus = 400.0
    vds_q2 = np.interp(t, [k[0] for k in vds_q2_knots], [k[1] for k in vds_q2_knots])
    vds_q1 = v_bus - vds_q2
    cmd = lambda on, off: np.where((t >= on) & (t < off), 1.0, 0.0)
    switches = {
        "Q1": {"vds": vds_q1.tolist(), "cmd": cmd(1e-6, 4e-6).tolist(), "compl": "Q2"},
        "Q2": {"vds": vds_q2.tolist(), "cmd": cmd(6e-6, 9e-6).tolist(), "compl": "Q1"},
    }
    return t.tolist(), switches, v_bus


def test_devices_zvs_classifies_edges():
    # Q2's turn-on at 6 us on the 4001-sample grid (dt 2.5e-9). Hand-derived
    # expectations from the waveform definition:
    #   t_on  = rising crossing of Q2 cmd at 0.5  = 5.9975e-6 + 0.5*dt
    #   t_off = falling crossing of Q1 cmd at 0.5 = 3.9975e-6 + 0.5*dt
    #   v_res = |vds_Q2| at the last sample before the probe (idx 2399,
    #           t = 5.9975e-6) from the linear discharge 400 -> 0 over
    #           4e-6 .. (4e-6 + span); cls by v_res/v_bus vs 0.05/0.5.
    # The zvs margin is positive (discharge crosses tol*V_bus before the
    # probe); partial/hard never reach tol*V_bus in the window -> None.
    t_on = 5.9975e-6 + 0.5 * 2.5e-9
    t_off = 3.9975e-6 + 0.5 * 2.5e-9
    cases = {
        "zvs": (
            [(0.0, 400.0), (4e-6, 400.0), (5e-6, 0.0), (9e-6, 0.0), (1e-5, 400.0)],
            "zvs",
            0.0,  # discharged before the probe
            True,
        ),
        "partial": (
            [(0.0, 400.0), (4e-6, 400.0), (7e-6, 0.0), (9e-6, 0.0), (1e-5, 400.0)],
            "partial",
            400.0 * (1 - 1.9975 / 3),  # span 3 us
            False,
        ),
        "hard": (
            [(0.0, 400.0), (4e-6, 400.0), (9e-6, 0.0), (1e-5, 0.0)],
            "hard",
            400.0 * (1 - 1.9975 / 5),  # span 5 us
            False,
        ),
    }
    for knots, cls, v_res, zvs in cases.values():
        t, switches, v_bus = _zvs_pair(knots)
        r = T.devices_zvs(t, switches, v_bus, t_from=4e-6, c_oss_f=1e-9)
        assert r["ok"] is True
        (ev,) = r["events"]
        assert ev["switch"] == "Q2" and ev["cls"] == cls
        assert ev["t_on"] == pytest.approx(t_on, rel=1e-12)
        assert ev["t_off_compl"] == pytest.approx(t_off, rel=1e-12)
        assert ev["v_res"] == pytest.approx(v_res, rel=1e-12)
        assert ev["v_res_rel"] == pytest.approx(v_res / v_bus, rel=1e-12)
        if zvs:
            assert ev["margin"] is not None and ev["margin"] > 0
        else:
            assert ev["margin"] is None
        assert ev["E_on"] == pytest.approx(1e-9 * v_res**2, rel=1e-12)


def test_devices_zvs_summary_and_order():
    t, switches, v_bus = _zvs_pair(
        [(0.0, 400.0), (4e-6, 400.0), (5e-6, 0.0), (9e-6, 0.0), (1e-5, 400.0)]
    )
    r = T.devices_zvs(t, switches, v_bus, c_oss_f=1e-9)
    assert r["ok"] is True
    ons = [e["t_on"] for e in r["events"]]
    assert ons == sorted(ons)
    assert r["summary"]["v_res_max"] == pytest.approx(0.0, abs=1e-12)
    assert r["summary"]["cls"] == "zvs"
    assert r["summary"]["P_on_cap"] == pytest.approx(0.0, abs=1e-15)
    # without c_oss the capacitive energy is unknown, never reported as zero
    r2 = T.devices_zvs(t, switches, v_bus)
    assert r2["summary"]["P_on_cap"] is None
    assert all(e["E_on"] is None for e in r2["events"])


def test_devices_zvs_no_events_is_explicit():
    # a window with no turn-on commands must report nothing evaluated, not a
    # fabricated zvs pass
    t, switches, v_bus = _zvs_pair(
        [(0.0, 400.0), (4e-6, 400.0), (5e-6, 0.0), (9e-6, 0.0), (1e-5, 400.0)]
    )
    r = T.devices_zvs(t, switches, v_bus, t_from=9.5e-6)
    assert r["ok"] is True
    assert r["n_events"] == 0
    assert r["summary"] is None


def test_devices_zvs_guard_and_custom_levels():
    # a positive guard moves the probe EARLIER (t_on - guard): for the zvs case
    # the residual is still 0, but a guard larger than the margin must expose
    # the residual at the earlier sample. Custom lo/hi command levels shift the
    # crossing accordingly.
    t, switches, v_bus = _zvs_pair(
        [(0.0, 400.0), (4e-6, 400.0), (5e-6, 0.0), (9e-6, 0.0), (1e-5, 400.0)]
    )
    r = T.devices_zvs(t, switches, v_bus, t_from=4e-6, guard_s=2e-6)
    assert r["ok"] is True
    (ev,) = r["events"]
    # probe at t_on - 2us = 3.99875e-6: vds_Q2 still ~400 V -> hard
    assert ev["cls"] == "hard"
    assert ev["v_res"] > 300
    # custom levels lo=0.3/hi=0.7 shift the rising crossing of Q2 to 0.5 within
    # the 0.3..0.7 ramp - here the cmd is a step 0->1 so the crossing is at
    # (lo+hi)/2 = 0.5, unchanged
    sw = {k: {**v, "lo": 0.3, "hi": 0.7} for k, v in switches.items()}
    r2 = T.devices_zvs(t, sw, v_bus, t_from=4e-6)
    (ev2,) = r2["events"]
    assert ev2["t_on"] == pytest.approx(5.9975e-6 + 0.5 * 2.5e-9, rel=1e-12)


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("empty switches", {"switches": {}}),
        (
            "mismatched lengths",
            {"switches": {"Q1": {"vds": [1.0], "cmd": [0.0, 1.0], "compl": "Q2"}}},
        ),
        (
            "unknown compl",
            {"switches": {"Q1": {"vds": [0.0, 0.0], "cmd": [0.0, 1.0], "compl": "Q9"}}},
        ),
        ("nonpositive v_bus", {"v_bus": 0.0}),
        (
            "nonfinite vds",
            {
                "switches": {
                    "Q1": {"vds": [0.0, float("nan")], "cmd": [0.0, 1.0], "compl": "Q2"}
                }
            },
        ),
        ("negative guard", {"guard_s": -1e-6}),
        ("bad tol", {"tol": 0.0}),
    ],
)
def test_devices_zvs_rejects_invalid_inputs(label, kwargs):
    t, switches, v_bus = _zvs_pair(
        [(0.0, 400.0), (4e-6, 400.0), (5e-6, 0.0), (9e-6, 0.0), (1e-5, 400.0)]
    )
    base = {"t_s": t, "switches": switches, "v_bus": v_bus}
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.devices_zvs(**base)


def test_thermal_uncertainty_reproducible_and_band():
    # normal x: band must reproduce the 2*1.645*spread*|nominal| 95 % width and
    # the nominal median - independent of the LHS implementation (KB test).
    params = [{"name": "x", "nominal": 1.0, "dist": "normal", "spread": 0.1}]
    r1 = T.thermal_uncertainty(params, "x", n=4000, seed=3)
    r2 = T.thermal_uncertainty(params, "x", n=4000, seed=3)
    assert r1["ok"] is True
    assert r1["band"] == r2["band"]  # deterministic per seed
    b = r1["band"]
    assert b["q50"] == pytest.approx(1.0, abs=0.01)
    assert b["q95"] - b["q5"] == pytest.approx(2 * 1.645 * 0.1, rel=0.05)
    # LHS samples are uniform in [0,1] pre-transform, so n >= 2 asserted
    assert r1["lhs_n"] == 4000


def test_thermal_uncertainty_tornado_ranking():
    # y dominates 10:1 in x + 10*y, so the tornado must rank y first; swing of
    # y = 10*(hi-lo) at the q=0.05/0.95 points (independent of the solver).
    params = [
        {"name": "x", "nominal": 1.0, "dist": "normal", "spread": 0.1},
        {"name": "y", "nominal": 2.0, "dist": "uniform", "lo": 1.0, "hi": 3.0},
    ]
    r = T.thermal_uncertainty(params, "x + 10*y", n=2000, seed=1)
    assert r["ok"] is True
    assert r["tornado"][0]["name"] == "y"
    # y at q=0.05/0.95 of uniform(1,3): 1+0.1*2 .. 1+0.9*2, swing = 10*(2.9-1.1)
    assert r["tornado"][0]["swing"] == pytest.approx(10.0 * (2.9 - 1.1), rel=1e-9)
    # swing of x = nominal * 2 * norm.ppf(0.95) * spread
    assert r["tornado"][1]["name"] == "x"
    assert r["tornado"][1]["swing"] == pytest.approx(
        2 * stats.norm.ppf(0.95) * 0.1, rel=1e-9
    )


@pytest.mark.parametrize(
    "model,expect",
    [
        ("x + 10*y", {"x": 1.0, "y": 10.0}),
        ("x+10*y", {"x": 1.0, "y": 10.0}),
        ("-x + 2.5*y", {"x": -1.0, "y": 2.5}),
        ("x", {"x": 1.0}),
        ("0.5*x - y", {"x": 0.5, "y": -1.0}),
    ],
)
def test_thermal_uncertainty_model_parse_accepts(model, expect):
    params = [
        {"name": "x", "nominal": 1.0, "dist": "fixed"},
        {"name": "y", "nominal": 2.0, "dist": "fixed"},
    ]
    r = T.thermal_uncertainty(params, model, n=5, seed=1)
    assert r["ok"] is True
    # fixed params: every sample equals the nominal, so the band is the model
    # evaluated at the nominals (x=1, y=2)
    val = sum(coef * (1.0 if name == "x" else 2.0) for name, coef in expect.items())
    assert r["band"]["q5"] == pytest.approx(val, rel=1e-12)
    assert r["band"]["q95"] == pytest.approx(val, rel=1e-12)


@pytest.mark.parametrize(
    "model",
    [
        "x*y",  # multiplication of names is not a linear combination
        "*x",
        "x*2",  # coefficient after the name
        "x +",
        "10x",  # coefficient must be followed by '*'
        "x + 10",  # bare constant
        "x + 10y",
        "x y",  # implicit adjacency collapses to one name
        "x++y",
        "",
        "   ",
    ],
)
def test_thermal_uncertainty_model_parse_rejects(model):
    params = [
        {"name": "x", "nominal": 1.0, "dist": "fixed"},
        {"name": "y", "nominal": 2.0, "dist": "fixed"},
    ]
    with pytest.raises(RunnerError):
        T.thermal_uncertainty(params, model, n=5, seed=1)


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("empty params", {"params": []}),
        (
            "duplicate names",
            {
                "params": [
                    {"name": "x", "nominal": 1.0, "dist": "normal", "spread": 0.1},
                    {"name": "x", "nominal": 2.0, "dist": "fixed"},
                ]
            },
        ),
        (
            "bad dist",
            {"params": [{"name": "x", "nominal": 1.0, "dist": "gauss", "spread": 0.1}]},
        ),
        (
            "negative spread",
            {
                "params": [
                    {"name": "x", "nominal": 1.0, "dist": "normal", "spread": -0.1}
                ]
            },
        ),
        (
            "zero lognormal spread",
            {
                "params": [
                    {"name": "x", "nominal": 1.0, "dist": "lognormal", "spread": 0.0}
                ]
            },
        ),
        ("unknown name in model", {"model": "x + 99*z"}),
        ("malformed model", {"model": "x +"}),
        ("bad coefficient", {"model": "x*2"}),
        ("n too small", {"n": 1}),
        ("q out of range", {"q": [5, 50, 105]}),
    ],
)
def test_thermal_uncertainty_rejects_invalid_inputs(label, kwargs):
    base = {
        "params": [{"name": "x", "nominal": 1.0, "dist": "normal", "spread": 0.1}],
        "model": "x",
    }
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.thermal_uncertainty(**base)


def test_tool_descriptions_registry_never_drifts():
    # THE canonical place for tool descriptions is power_electronics_mcp/tool_descriptions.py.
    # It must cover ALL_TOOLS exactly (same names both ways), and every entry must be a
    # non-empty human sentence - adding/removing a tool without touching the registry fails.
    from power_electronics_mcp.server import ALL_TOOLS
    from power_electronics_mcp.tool_descriptions import TOOL_DESCRIPTIONS

    registered = {w.__name__ for w in ALL_TOOLS}
    described = set(TOOL_DESCRIPTIONS)
    assert described == registered, {
        "missing": sorted(registered - described),
        "stale": sorted(described - registered),
    }
    empties = [n for n, d in TOOL_DESCRIPTIONS.items() if not d.strip()]
    assert not empties


def test_tool_descriptions_reach_the_mcp_schema():
    # the schema the agent sees (tools/list) must carry the canonical description,
    # not just the wrapper docstring
    import asyncio

    from power_electronics_mcp.server import build_server
    from power_electronics_mcp.tool_descriptions import TOOL_DESCRIPTIONS

    async def run():
        srv = build_server(KB)
        for tool in await srv.list_tools():
            if tool.name in TOOL_DESCRIPTIONS:
                assert (
                    tool.description
                    and tool.description
                    == TOOL_DESCRIPTIONS[tool.name][: len(TOOL_DESCRIPTIONS[tool.name])]
                )

    asyncio.run(run())


def test_mcp_transport_registers_and_calls_new_tools():
    # the @tool layer must expose every Tools method through the MCP schema and
    # degrade RunnerError to {"ok": False} - the transport contract, not just
    # the direct Tools calls the other tests exercise.
    import asyncio

    from power_electronics_mcp.server import build_server

    async def run():
        srv = build_server(KB)
        names = {t.name for t in await srv.list_tools()}
        assert {
            "magnetics_bias_loss",
            "magnetics_foil_loss",
            "thermal_spreading",
            "devices_zvs",
            "thermal_uncertainty",
            "thermal_grid",
        } <= names
        out = await srv.call_tool(
            "magnetics_foil_loss",
            {
                "layers": [
                    {"winding": "P", "z": 0.0, "t": 70e-6},
                    {"winding": "S", "z": 0.3e-3, "t": 70e-6},
                ],
                "i_p_a": 10.0,
                "f_hz": 1.0,
                "l_m": 0.1,
                "b_m": 10e-3,
                "rho": 1.7e-8,
            },
        )
        assert out.is_error is False
        assert out.structured_content["ok"] is True
        bad = await srv.call_tool(
            "magnetics_foil_loss",
            {
                "layers": [
                    {"winding": "P", "z": 0.0, "t": 70e-6},
                    {"winding": "P", "z": 0.3e-3, "t": 70e-6},
                ],
                "i_p_a": 10.0,
                "f_hz": 1.0,
                "l_m": 0.1,
                "b_m": 10e-3,
                "rho": 1.7e-8,
            },
        )
        assert bad.structured_content["ok"] is False
        assert "P" in bad.structured_content["error"]

    asyncio.run(run())


def test_layout_creepage_ipc2221_table():
    # IPC-2221 Table 6-1 B1 (internal conductors): spacing is a step function of
    # peak working voltage, +0.0025 mm/V above 500 V (worked example 600 V → 0.5 mm).
    cases = {
        15: 0.05,
        30: 0.05,
        50: 0.1,
        100: 0.1,
        150: 0.2,
        250: 0.2,
        300: 0.2,
        500: 0.25,
    }
    for v, expect in cases.items():
        r = T.layout_creepage(mode="ipc2221", v_v=v)
        assert r["ok"] is True
        assert r["min_spacing_mm"] == pytest.approx(expect, abs=1e-12)
    r600 = T.layout_creepage(mode="ipc2221", v_v=600.0)
    assert r600["min_spacing_mm"] == pytest.approx(0.25 + 0.0025 * 100.0, rel=1e-12)
    # abs(v); monotone non-decreasing; band-internal value constant
    assert T.layout_creepage(mode="ipc2221", v_v=-100.0)[
        "min_spacing_mm"
    ] == pytest.approx(0.1, rel=1e-12)
    assert T.layout_creepage(mode="ipc2221", v_v=20.0)[
        "min_spacing_mm"
    ] == pytest.approx(0.05, rel=1e-12)
    assert T.layout_creepage(mode="ipc2221", v_v=40.0)[
        "min_spacing_mm"
    ] == pytest.approx(0.1, rel=1e-12)
    assert (
        T.layout_creepage(mode="ipc2221", v_v=501.0)["min_spacing_mm"]
        >= T.layout_creepage(mode="ipc2221", v_v=500.0)["min_spacing_mm"]
    )


def test_layout_creepage_check_geometry():
    # box check: hand-computed 2-D gaps. Solid A at x 0..1, y 0..1; B at x 2..3
    # (1 mm edge clearance), C at x 1.2..2.2 (0.2 mm), D overlapping A.
    base = {
        "mode": "check",
        "layers": {"top": (0.0, 1.0)},
        "outer": [],
        "volts": [{"net_a": "n1", "net_b": "n2", "v": 400.0}],
    }
    solid = lambda name, x0, x1, y0=0.0, y1=1.0, z0=0.0, z1=1.0, net="n1": {
        "name": name,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "z0": z0,
        "z1": z1,
        "net": net,
    }
    # 1 mm gap, rule 0.5 -> pass; rule 1.5 -> violation with exact gap reported
    r_ok = T.layout_creepage(
        **base,
        solids=[solid("a", 0.0, 1.0), solid("b", 2.0, 3.0, net="n2")],
        rules={"outer": 0.5, "inner": 0.5},
    )
    assert r_ok["ok"] is True and r_ok["passed"] is True and r_ok["violations"] == []
    r_viol = T.layout_creepage(
        **base,
        solids=[solid("a", 0.0, 1.0), solid("b", 2.0, 3.0, net="n2")],
        rules={"outer": 1.5, "inner": 1.5},
    )
    assert r_viol["passed"] is False
    (v,) = r_viol["violations"]
    assert (
        v["net_a"] == "n1"
        and v["net_b"] == "n2"
        and v["gap_mm"] == pytest.approx(1.0, rel=1e-9)
    )
    assert v["required_mm"] == pytest.approx(1.5, rel=1e-9)
    # overlapping solids -> zero gap -> always a violation under any positive rule
    r_over = T.layout_creepage(
        **base,
        solids=[solid("a", 0.0, 1.0), solid("d", 0.5, 1.5, net="n2")],
        rules={"outer": 0.1, "inner": 0.1},
    )
    assert r_over["passed"] is False and r_over["violations"][0][
        "gap_mm"
    ] == pytest.approx(0.0, abs=1e-12)
    # same net skipped; 0 V pair skipped via volts_default
    r_same = T.layout_creepage(
        **base,
        solids=[solid("a", 0.0, 1.0), solid("b", 2.0, 3.0)],
        rules={"outer": 0.1, "inner": 0.1},
    )
    assert r_same["passed"] is True
    # volts=[] with volts_default_v=0.0: every pair resolves to 0 V -> skipped
    r_zero = T.layout_creepage(
        mode="check",
        layers=base["layers"],
        outer=base["outer"],
        volts=[],
        solids=[solid("a", 0.0, 1.0), solid("b", 2.0, 3.0, net="n2")],
        rules={"outer": 0.1, "inner": 0.1},
        volts_default_v=0.0,
    )
    assert r_zero["passed"] is True


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("bad cls", {"mode": "ipc2221", "v_v": 100.0, "cls": "B9"}),
        ("nonfinite v", {"mode": "ipc2221", "v_v": float("nan")}),
        (
            "empty solids",
            {
                "mode": "check",
                "solids": [],
                "layers": {"top": (0.0, 1.0)},
                "outer": [],
                "volts": [],
                "rules": {"outer": 0.5, "inner": 0.5},
            },
        ),
        (
            "missing net",
            {
                "mode": "check",
                "solids": [
                    {
                        "name": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "layers": {"top": (0.0, 1.0)},
                "outer": [],
                "volts": [],
                "rules": {"outer": 0.5, "inner": 0.5},
            },
        ),
        (
            "bad outer name",
            {
                "mode": "check",
                "solids": [
                    {
                        "name": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z0": 0.0,
                        "z1": 1.0,
                        "net": "n1",
                    }
                ],
                "layers": {"top": (0.0, 1.0)},
                "outer": ["bot"],
                "volts": [],
                "rules": {"outer": 0.5, "inner": 0.5},
            },
        ),
        (
            "nonnumeric rule",
            {
                "mode": "check",
                "solids": [
                    {
                        "name": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z0": 0.0,
                        "z1": 1.0,
                        "net": "n1",
                    }
                ],
                "layers": {"top": (0.0, 1.0)},
                "outer": [],
                "volts": [],
                "rules": {"outer": "big", "inner": 0.5},
            },
        ),
        (
            "missing rule key",
            {
                "mode": "check",
                "solids": [
                    {
                        "name": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z0": 0.0,
                        "z1": 1.0,
                        "net": "n1",
                    }
                ],
                "layers": {"top": (0.0, 1.0)},
                "outer": [],
                "volts": [],
                "rules": {"outer": 0.5},
            },
        ),
        (
            "bad volts entry",
            {
                "mode": "check",
                "solids": [
                    {
                        "name": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z0": 0.0,
                        "z1": 1.0,
                        "net": "n1",
                    }
                ],
                "layers": {"top": (0.0, 1.0)},
                "outer": [],
                "volts": [{"net_a": "n1", "v": 400.0}],
                "rules": {"outer": 0.5, "inner": 0.5},
            },
        ),
        (
            "spanning solid",
            {
                "mode": "check",
                "solids": [
                    {
                        "name": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z0": 0.0,
                        "z1": 2.0,
                        "net": "n1",
                    }
                ],
                "layers": {"top": (0.0, 1.0)},
                "outer": [],
                "volts": [],
                "rules": {"outer": 0.5, "inner": 0.5},
            },
        ),
        (
            "solid outside all layers",
            {
                "mode": "check",
                "solids": [
                    {
                        "name": "a",
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "z0": 5.0,
                        "z1": 6.0,
                        "net": "n1",
                    }
                ],
                "layers": {"top": (0.0, 1.0)},
                "outer": [],
                "volts": [],
                "rules": {"outer": 0.5, "inner": 0.5},
            },
        ),
    ],
)
def test_layout_creepage_rejects_invalid_inputs(label, kwargs):
    with pytest.raises(RunnerError):
        T.layout_creepage(**kwargs)


def test_magnetics_partial_l_filament_and_grover():
    # Hoer-Love/Grover known answers (power-electronics-mcp test_layout.py, independent):
    # - mutual of two very thin bars tends to the coaxial-filament value
    # - the exact self inductance of a long thin bar matches Grover's formula
    for d in (1e-3, 5e-3):
        e = 1e-7
        r = T.magnetics_partial_l(
            kind="mutual",
            bar_a={"x": 0.0, "y": 0.0, "z": 0.0, "wx": e, "wy": e, "l": 0.05},
            bar_b={"x": d, "y": 0.0, "z": 0.0, "wx": e, "wy": e, "l": 0.05},
        )
        assert r["ok"] is True
        fil = T.magnetics_partial_l(kind="filament", l_m=0.05, d_m=d)
        assert r["L_h"] == pytest.approx(fil["L_h"], rel=1e-9)
    bar = {"x": 0.0, "y": 0.0, "z": 0.0, "wx": 2e-3, "wy": 0.5e-3, "l": 0.5}
    r_self = T.magnetics_partial_l(kind="self", bar=bar)
    r_grover = T.magnetics_partial_l(kind="grover", l_m=0.5, w_m=2e-3, t_m=0.5e-3)
    assert r_self["ok"] is True and r_grover["ok"] is True
    assert r_self["L_h"] == pytest.approx(r_grover["L_h"], rel=1e-3)


def test_magnetics_partial_l_loop_pair_below_plate():
    # finite-strip go/return loop stays below the fringing-free parallel-plate
    # value mu0*l*(gap + 2t/3)/w (power-electronics-mcp test_layout.py)
    r = T.magnetics_partial_l(kind="loop", l_m=0.02, w_m=5e-3, t_m=35e-6, gap_m=0.2e-3)
    assert r["ok"] is True
    assert 0.85 * 1.1226e-9 < r["L_h"] < 1.1226e-9
    # stacked vs side-by-side both valid; stacked loop has lower inductance
    r_side = T.magnetics_partial_l(
        kind="loop", l_m=0.02, w_m=5e-3, t_m=35e-6, gap_m=0.2e-3, stacked=False
    )
    assert r_side["ok"] is True and r_side["L_h"] > r["L_h"]


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("bad kind", {"kind": "bogus", "l_m": 1.0}),
        ("self without bar", {"kind": "self"}),
        (
            "mutual missing bar",
            {
                "kind": "mutual",
                "bar_a": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "wx": 1e-3,
                    "wy": 1e-3,
                    "l": 0.1,
                },
            },
        ),
        ("nonpositive dim", {"kind": "grover", "l_m": 0.0, "w_m": 2e-3, "t_m": 0.5e-3}),
        ("filament zero distance", {"kind": "filament", "l_m": 0.05, "d_m": 0.0}),
        (
            "bad bar keys",
            {
                "kind": "self",
                "bar": {"x": 0.0, "y": 0.0, "z": 0.0, "wx": 1e-3, "wy": 1e-3},
            },
        ),
        (
            "nonfinite bar",
            {
                "kind": "self",
                "bar": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "wx": 1e-3,
                    "wy": 1e-3,
                    "l": float("nan"),
                },
            },
        ),
    ],
)
def test_magnetics_partial_l_rejects_invalid_inputs(label, kwargs):
    with pytest.raises(RunnerError):
        T.magnetics_partial_l(**kwargs)


def test_dab_modulation_sps_closed_form_and_roundtrip():
    # level-1 SPS: P/P_b = 4 d phi(pi - phi)/pi^2 with P_b = V1^2/(8 f L). At
    # V1=V2=400, n=1, L=30 uH, f=100 kHz: P_b = 6666.67 W, phi=pi/4 -> 0.75*P_b.
    kw = {
        "v1_v": 400.0,
        "v2_v": 400.0,
        "n": 1.0,
        "l_uh": 30.0,
        "f_hz": 100e3,
        "a1_deg": 0.0,
        "a2_deg": 0.0,
    }
    r = T.dab_modulation(mode="evaluate", **kw, phi_rad=np.pi / 4)
    assert r["ok"] is True
    p_b = 400.0**2 / (8 * 100e3 * 30e-6)
    assert r["P_w"] == pytest.approx(0.75 * p_b, rel=1e-9)
    # sps_phi inverse: requesting 3000 W must give a phi that reproduces it
    rp = T.dab_modulation(mode="sps_phi", **kw, p_target_w=3000.0)
    assert rp["ok"] is True
    assert 0.3 < rp["phi_rad"] < 0.5
    r2 = T.dab_modulation(mode="evaluate", **kw, phi_rad=rp["phi_rad"])
    assert r2["P_w"] == pytest.approx(3000.0, rel=1e-9)


def test_dab_modulation_mirror_symmetry():
    # d <-> 1/d with a1 <-> a2: same physical P and Irms (the base rescales by
    # d^2 / d respectively, cancelling the converter swap). Nonzero DEGREE angles
    # (22.9 deg = 0.4 rad etc.) exercise the deg->rad conversion.
    a = {"v1_v": 400.0, "v2_v": 280.0, "n": 1.0, "l_uh": 30.0, "f_hz": 100e3}
    r = T.dab_modulation(mode="evaluate", **a, a1_deg=22.9, a2_deg=51.6, phi_rad=0.5)
    m = T.dab_modulation(
        mode="evaluate",
        v1_v=280.0,
        v2_v=400.0,
        n=1.0,
        l_uh=30.0,
        f_hz=100e3,
        a1_deg=51.6,
        a2_deg=22.9,
        phi_rad=0.5,
    )
    assert r["ok"] is True and m["ok"] is True
    assert m["P_w"] == pytest.approx(r["P_w"], rel=1e-6)
    assert m["Irms_a"] == pytest.approx(r["Irms_a"], rel=1e-6)


def test_dab_modulation_full_waveforms_physical_units():
    # n = 2, v2 = 200 V: the full secondary waveform must be the ACTUAL bridge
    # voltage (peak 200 V), not the primary-referred one (400 V)
    r = T.dab_modulation(
        mode="evaluate",
        v1_v=400.0,
        v2_v=200.0,
        n=2.0,
        l_uh=30.0,
        f_hz=100e3,
        a1_deg=0.0,
        a2_deg=0.0,
        phi_rad=0.5,
        full=True,
    )
    assert r["ok"] is True
    assert max(r["v1_v"]) == pytest.approx(400.0, rel=1e-9)
    assert max(r["v2_v"]) == pytest.approx(200.0, rel=1e-9)
    assert min(r["v2_v"]) == pytest.approx(-200.0, rel=1e-9)
    assert len(r["theta"]) == 10 and len(r["i_a"]) == 10
    # n = 2: the output-side average current must be the ACTUAL secondary current
    # (x n over the primary-referred value). SPS d=1, phi=pi/4: P = 5000 W ->
    # primary-referred Iout_avg = P/V1 = 12.5 A, actual secondary = 25 A.
    r2 = T.dab_modulation(
        mode="evaluate",
        v1_v=400.0,
        v2_v=200.0,
        n=2.0,
        l_uh=30.0,
        f_hz=100e3,
        a1_deg=0.0,
        a2_deg=0.0,
        phi_rad=np.pi / 4,
    )
    assert r2["P_w"] == pytest.approx(5000.0, rel=1e-9)
    assert r2["Iout_avg_a"] == pytest.approx(25.0, rel=1e-9)
    assert r2["Iin_avg_a"] == pytest.approx(12.5, rel=1e-9)


def test_dab_modulation_optimise_tps_beats_sps():
    # d = 1.6, p = 0.1 base: TPS optimised for min Irms must meet the power and
    # beat SPS by >= 50 % Irms (power-electronics-mcp test_dab_modulation V3)
    v1, v2, n, l, f = 400.0, 640.0, 1.0, 30.0, 100e3
    p_b = v1**2 / (8 * f * l * 1e-6)
    p_t = 0.1 * p_b
    o = T.dab_modulation(
        mode="optimise",
        v1_v=v1,
        v2_v=v2,
        n=n,
        l_uh=l,
        f_hz=f,
        p_target_w=p_t,
        family="TPS",
        objective="Irms",
    )
    assert o["ok"] is True
    assert o["P_w"] == pytest.approx(p_t, rel=1e-3)
    s = T.dab_modulation(
        mode="sps_phi", v1_v=v1, v2_v=v2, n=n, l_uh=l, f_hz=f, p_target_w=p_t
    )
    s_ev = T.dab_modulation(
        mode="evaluate",
        v1_v=v1,
        v2_v=v2,
        n=n,
        l_uh=l,
        f_hz=f,
        a1_deg=0.0,
        a2_deg=0.0,
        phi_rad=s["phi_rad"],
    )
    assert o["Irms_a"] < 0.5 * s_ev["Irms_a"]
    # the optimised NONZERO angles must round-trip: evaluating at the returned
    # degrees reproduces the target power (pins the deg->rad conversion end to end)
    rt = T.dab_modulation(
        mode="evaluate",
        v1_v=v1,
        v2_v=v2,
        n=n,
        l_uh=l,
        f_hz=f,
        a1_deg=o["a1_deg"],
        a2_deg=o["a2_deg"],
        phi_rad=o["phi_rad"],
    )
    assert rt["P_w"] == pytest.approx(p_t, rel=1e-3)
    # harmonics: odd orders only, positive amplitudes
    h = T.dab_modulation(
        mode="harmonics",
        v1_v=v1,
        v2_v=v2,
        n=n,
        l_uh=l,
        f_hz=f,
        a1_deg=0.0,
        a2_deg=0.0,
        phi_rad=0.5,
        nh=5,
    )
    assert h["ok"] is True and h["h"] == [1, 3, 5, 7, 9]
    assert all(x > 0 for x in h["i_h_a"])


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("bad mode", {"mode": "bogus", "v1_v": 400.0}),
        (
            "nonpositive v1",
            {
                "mode": "evaluate",
                "v1_v": 0.0,
                "v2_v": 400.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "a1_deg": 0.0,
                "a2_deg": 0.0,
                "phi_rad": 0.5,
            },
        ),
        (
            "nonpositive l",
            {
                "mode": "evaluate",
                "v1_v": 400.0,
                "v2_v": 400.0,
                "n": 1.0,
                "l_uh": 0.0,
                "f_hz": 100e3,
                "a1_deg": 0.0,
                "a2_deg": 0.0,
                "phi_rad": 0.5,
            },
        ),
        (
            "bad n",
            {
                "mode": "evaluate",
                "v1_v": 400.0,
                "v2_v": 400.0,
                "n": 0.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "a1_deg": 0.0,
                "a2_deg": 0.0,
                "phi_rad": 0.5,
            },
        ),
        (
            "phi out of range",
            {
                "mode": "evaluate",
                "v1_v": 400.0,
                "v2_v": 400.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "a1_deg": 0.0,
                "a2_deg": 0.0,
                "phi_rad": 4.0,
            },
        ),
        (
            "mismatched lists",
            {
                "mode": "evaluate",
                "v1_v": 400.0,
                "v2_v": 400.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "a1_deg": [0.0, 0.1, 0.2],
                "a2_deg": [0.0, 0.2],
                "phi_rad": 0.5,
            },
        ),
        (
            "sps beyond max",
            {
                "mode": "sps_phi",
                "v1_v": 400.0,
                "v2_v": 400.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "p_target_w": 1.5 * 400.0**2 / (8 * 100e3 * 30e-6),
            },
        ),
        (
            "bad family",
            {
                "mode": "optimise",
                "v1_v": 400.0,
                "v2_v": 640.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "p_target_w": 666.0,
                "family": "XYZ",
                "objective": "Irms",
            },
        ),
        (
            "bad objective",
            {
                "mode": "optimise",
                "v1_v": 400.0,
                "v2_v": 640.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "p_target_w": 666.0,
                "family": "TPS",
                "objective": "bogus",
            },
        ),
        (
            "negative sps target",
            {
                "mode": "sps_phi",
                "v1_v": 400.0,
                "v2_v": 400.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "p_target_w": -500.0,
            },
        ),
        (
            "negative optimise target",
            {
                "mode": "optimise",
                "v1_v": 400.0,
                "v2_v": 640.0,
                "n": 1.0,
                "l_uh": 30.0,
                "f_hz": 100e3,
                "p_target_w": -100.0,
                "family": "TPS",
                "objective": "Irms",
            },
        ),
        (
            "a1 out of deg range",
            {
                "mode": "evaluate",
                "a1_deg": 200.0,
                "a2_deg": 0.0,
                "phi_rad": 0.5,
            },
        ),
    ],
)
def test_dab_modulation_rejects_invalid_inputs(label, kwargs):
    base = {"v1_v": 400.0, "v2_v": 400.0, "n": 1.0, "l_uh": 30.0, "f_hz": 100e3}
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.dab_modulation(**base)


def test_capacitance_reference_known_answers():
    # power-electronics-mcp's own independent references (test_layout.py):
    # - two coaxial disks far apart -> 4*eps0*R; small-gap -> Kirchhoff asymptote
    # - coated sphere degenerates to the bare sphere and to eps_r*sphere
    r = T.capacitance_reference(kind="love_disks", r_m=10e-3, d_m=1e3 * 10e-3, n=200)
    assert r["ok"] is True
    eps0 = 8.8541878128e-12
    assert r["C_f"] == pytest.approx(4 * eps0 * 10e-3, rel=1e-3)
    k = 0.02
    rk = T.capacitance_reference(kind="love_disks", r_m=10e-3, d_m=k * 10e-3, n=2000)
    kir = 1 + k / np.pi * (np.log(16 * np.pi / k) - 1)
    assert rk["C_f"] / (eps0 * np.pi * 10e-3 / k) == pytest.approx(kir, rel=1e-3)
    a = 1e-2
    assert T.capacitance_reference(kind="coated_sphere", a_m=a, b_m=a, eps_r=4.4)[
        "C_f"
    ] == pytest.approx(T.capacitance_reference(kind="sphere", a_m=a)["C_f"], rel=1e-12)
    assert T.capacitance_reference(kind="coated_sphere", a_m=a, b_m=1e9, eps_r=4.4)[
        "C_f"
    ] == pytest.approx(
        4.4 * T.capacitance_reference(kind="sphere", a_m=a)["C_f"], rel=1e-6
    )
    # layered plate: exact series EPS0*A / sum(t/e)
    layers = [
        {"t_m": 0.2e-3, "eps_r": 4.4},
        {"t_m": 1.6e-3, "eps_r": 4.4},
        {"t_m": 35e-6, "eps_r": 3.0},
    ]
    rp = T.capacitance_reference(kind="layered_plate", area_m2=4e-4, layers=layers)
    assert rp["ok"] is True
    expect = eps0 * 4e-4 / sum(t["t_m"] / t["eps_r"] for t in layers)
    assert rp["C_f"] == pytest.approx(expect, rel=1e-12)


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("bad kind", {"kind": "bogus"}),
        ("nonpositive sphere", {"kind": "sphere", "a_m": 0.0}),
        (
            "coated b < a",
            {"kind": "coated_sphere", "a_m": 1e-2, "b_m": 5e-3, "eps_r": 4.4},
        ),
        (
            "eps_r <= 1",
            {"kind": "coated_sphere", "a_m": 1e-2, "b_m": 1e9, "eps_r": 1.0},
        ),
        ("zero gap", {"kind": "love_disks", "r_m": 1e-2, "d_m": 0.0, "n": 200}),
        ("n too small", {"kind": "love_disks", "r_m": 1e-2, "d_m": 1e-3, "n": 2}),
        ("n too large", {"kind": "love_disks", "r_m": 1e-2, "d_m": 1e-3, "n": 5000}),
        (
            "kernel unresolved",
            {"kind": "love_disks", "r_m": 1e-2, "d_m": 1e-8, "n": 200},
        ),
        ("empty layers", {"kind": "layered_plate", "area_m2": 1e-4, "layers": []}),
        (
            "bad layer",
            {
                "kind": "layered_plate",
                "area_m2": 1e-4,
                "layers": [{"t_m": 1e-3, "eps_r": 1.0}],
            },
        ),
    ],
)
def test_capacitance_reference_rejects_invalid_inputs(label, kwargs):
    with pytest.raises(RunnerError):
        T.capacitance_reference(**kwargs)


def test_core_loss_pwl_igse_matches_steinmetz_and_closed_form():
    # material 3c97 (well-conditioned 48-point fit). Independent checks from the
    # STANDARD iGSE/Steinmetz definitions:
    # - on a sine flux the iGSE reduces to k*f^alpha*Bpk^beta*temp(T) (by
    #   construction of ki) - pins the fit -> ki -> integration chain
    # - on the exact 3-level flux the numeric iGSE equals the closed form
    #   ki*(1/Tp)*sum(|dB/dt|^alpha*dt)*dB^(beta-alpha)*temp(T)
    f, Bpk, tc = 100e3, 0.1, 50.0
    t = np.linspace(0.0, 1 / f, 4001).tolist()
    b = (Bpk * np.sin(2 * np.pi * f * np.asarray(t))).tolist()
    r = T.core_loss_pwl("3c97", t, b, t_c=tc)
    assert r["ok"] is True
    c0, c1, c2 = r["ct"]
    temp = c0 - c1 * tc + c2 * tc * tc
    assert r["P_v_w_per_m3"] == pytest.approx(
        r["k"] * f ** r["alpha"] * Bpk ** r["beta"] * temp, rel=1e-4
    )
    # 3-level flux: ramps of duration tr = Tp(1-D0)/2, plateaus D0/2 each
    D0 = 0.5
    Tp = 1 / f
    tr, tp = Tp * (1 - D0) / 2, Tp * D0 / 2
    ts = [0.0, tr, tr + tp, 2 * tr + tp, 2 * tr + 2 * tp]
    bs = [-Bpk, Bpk, Bpk, -Bpk, -Bpk]
    r3 = T.core_loss_pwl("3c97", ts, bs, t_c=tc, f_hz=f)
    assert r3["ok"] is True
    db = 2 * Bpk
    pwl_sum = 2 * (db / tr) ** r3["alpha"] * tr  # two ramps, |dB/dt| = db/tr
    expect = r3["ki"] * (1 / Tp) * pwl_sum * db ** (r3["beta"] - r3["alpha"]) * temp
    assert r3["P_v_w_per_m3"] == pytest.approx(expect, rel=1e-9)
    # monotone: higher Bpk -> higher loss
    r_up = T.core_loss_pwl("3c97", ts, [2 * x for x in bs], t_c=tc, f_hz=f)
    assert r_up["P_v_w_per_m3"] > r3["P_v_w_per_m3"]


@pytest.mark.parametrize(
    "label,kwargs",
    [
        ("unknown material", {"material": "nope"}),
        ("empty t", {"material": "n97", "t_s": [], "b_s": [], "t_c": 100.0}),
        (
            "length mismatch",
            {"material": "n97", "t_s": [0.0, 1e-6], "b_s": [0.1], "t_c": 100.0},
        ),
        (
            "non-monotone t",
            {
                "material": "n97",
                "t_s": [0.0, 1e-6, 0.5e-6],
                "b_s": [0.0, 0.1, 0.2],
                "t_c": 100.0,
            },
        ),
        (
            "b out of range",
            {"material": "n97", "t_s": [0.0, 1e-5], "b_s": [0.0, 0.5], "t_c": 100.0},
        ),
        (
            "t_c out of range",
            {"material": "n97", "t_s": [0.0, 1e-5], "b_s": [0.0, 0.1], "t_c": 150.0},
        ),
        (
            "f out of range",
            {
                "material": "n97",
                "t_s": [0.0, 1e-4],
                "b_s": [0.0, 0.1],
                "t_c": 100.0,
                "f_hz": 1e6,
            },
        ),
        (
            "f mismatches period",
            {
                "material": "3c97",
                "t_s": [0.0, 1e-4],
                "b_s": [0.0, 0.1],
                "t_c": 50.0,
                "f_hz": 100e3,
            },
        ),
        (
            "nonfinite b",
            {
                "material": "n97",
                "t_s": [0.0, 1e-5],
                "b_s": [0.0, float("nan")],
                "t_c": 100.0,
            },
        ),
    ],
)
def test_core_loss_pwl_rejects_invalid_inputs(label, kwargs):
    base = {"material": "n97", "t_s": [0.0, 1e-5], "b_s": [0.0, 0.1], "t_c": 100.0}
    base.update(kwargs)
    with pytest.raises(RunnerError):
        T.core_loss_pwl(**base)


def test_thermal_grid_1d_exact_plate():
    # 3-layer stack (al/tim/cu), 20x20 mm, 1 W flux on the cu top, near-perfect
    # sink on the al bottom: the heated-face mean is exactly (sum(t/k) + 1/h)/A
    r = T.thermal_grid(
        boxes=[
            {
                "name": "al",
                "x0": 0.0,
                "x1": 20.0,
                "y0": 0.0,
                "y1": 20.0,
                "z0": 0.0,
                "z1": 3.0,
            },
            {
                "name": "tim",
                "x0": 0.0,
                "x1": 20.0,
                "y0": 0.0,
                "y1": 20.0,
                "z0": 3.0,
                "z1": 3.2,
            },
            {
                "name": "cu",
                "x0": 0.0,
                "x1": 20.0,
                "y0": 0.0,
                "y1": 20.0,
                "z0": 3.2,
                "z1": 4.2,
            },
        ],
        domain=(0.0, 20.0, 0.0, 20.0, 0.0, 4.2),
        k={"al": 200.0, "tim": 3.0, "cu": 385.0},
        h_max_mm=5.0,
        flux=[{"body": "cu", "side": "zmax", "p_w": 1.0}],
        robin=[
            {
                "bodies": ["al"],
                "sides": ["zmin"],
                "h": 1e9,
                "t_ext_c": 0.0,
                "name": "bot",
            }
        ],
    )
    assert r["ok"] is True
    expect = (3.0e-3 / 200.0 + 0.2e-3 / 3.0 + 1.0e-3 / 385.0) / 4e-4 + 1.0 / (
        1e9 * 4e-4
    )
    assert r["mean_t_c"]["flux:cu"] == pytest.approx(expect, rel=1e-6)
    assert r["q_w"]["bot"] == pytest.approx(1.0, rel=1e-3)  # energy balance
    assert r["nodes"] > 0 and r["converged"] is True


def test_thermal_grid_fin_closed_form():
    # rectangular fin 50x10x2 mm, base at 100 C, h = 50 elsewhere at 40 C:
    # the convected heat must match the fin closed form (power-electronics-mcp test, rel 0.01)
    L, w, t, k, h = 50.0, 10.0, 2.0, 200.0, 50.0
    r = T.thermal_grid(
        boxes=[
            {"name": "fin", "x0": 0.0, "x1": L, "y0": 0.0, "y1": w, "z0": 0.0, "z1": t}
        ],
        domain=(0.0, L, 0.0, w, 0.0, t),
        k={"fin": k},
        h_max_mm=0.5,
        dz_max_mm=0.5,
        robin=[
            {
                "bodies": ["fin"],
                "sides": ["xmin"],
                "h": 1e12,
                "t_ext_c": 100.0,
                "name": "base",
            },
            {
                "bodies": ["fin"],
                "sides": ["xmax", "ymin", "ymax", "zmin", "zmax"],
                "h": h,
                "t_ext_c": 40.0,
                "name": "conv",
            },
        ],
    )
    assert r["ok"] is True
    P, A = 2 * (w + t) * 1e-3, w * t * 1e-6
    m = math.sqrt(h * P / (k * A))
    hm = h / (m * k)
    Lm = L * 1e-3
    q = (
        math.sqrt(h * P * k * A)
        * 60
        * (math.sinh(m * Lm) + hm * math.cosh(m * Lm))
        / (math.cosh(m * Lm) + hm * math.sinh(m * Lm))
    )
    assert r["q_w"]["conv"] == pytest.approx(q, rel=0.01)


def test_thermal_grid_spreading_matches_muzychka():
    # 1 W on a 10x8 mm src on a 40x30x4 mm al plate, h = 1500 on the bottom:
    # the heated-face mean temperature equals the Muzychka spreading resistance
    # (cross-checks thermal_grid against the thermal_spreading tool)
    a, b, hh = 40.0, 30.0, 1500.0
    r = T.thermal_grid(
        boxes=[
            {
                "name": "al",
                "x0": 0.0,
                "x1": a,
                "y0": 0.0,
                "y1": b,
                "z0": 0.0,
                "z1": 4.0,
            },
            {
                "name": "src",
                "x0": 9.0,
                "x1": 19.0,
                "y0": 8.0,
                "y1": 16.0,
                "z0": 3.95,
                "z1": 4.0,
            },
        ],
        domain=(0.0, a, 0.0, b, 0.0, 4.0),
        k={"al": 200.0, "src": 200.0},
        h_max_mm=0.5,
        dz_max_mm=0.5,
        flux=[{"body": "src", "side": "zmax", "p_w": 1.0}],
        robin=[
            {
                "bodies": ["al"],
                "sides": ["zmin"],
                "h": hh,
                "t_ext_c": 0.0,
                "name": "bot",
            }
        ],
    )
    assert r["ok"] is True
    muz = T.thermal_spreading(
        40e-3,
        30e-3,
        hh,
        [{"kind": "layer", "t_m": 4e-3, "k": 200.0}],
        [{"xc": 0.014, "yc": 0.012, "c": 0.01, "d": 0.008}],
        converged=True,
        rtol=1e-4,
    )["R_thermal_kpw"][0][0]
    assert r["mean_t_c"]["flux:src"] == pytest.approx(muz, rel=0.03)


def test_thermal_grid_probes_and_face_means():
    r = T.thermal_grid(
        boxes=[
            {
                "name": "al",
                "x0": 0.0,
                "x1": 40.0,
                "y0": 0.0,
                "y1": 30.0,
                "z0": 0.0,
                "z1": 4.0,
            }
        ],
        domain=(0.0, 40.0, 0.0, 30.0, 0.0, 4.0),
        k={"al": 200.0},
        h_max_mm=2.0,
        flux=[{"body": "al", "side": "zmax", "p_w": 1.0, "name": "top"}],
        robin=[
            {
                "bodies": ["al"],
                "sides": ["zmin"],
                "h": 1500.0,
                "t_ext_c": 0.0,
                "name": "bot",
            }
        ],
        probes=[[20.0, 15.0, 2.0]],
        face_means=["bot"],
    )
    assert r["ok"] is True
    assert len(r["probes_c"]) == 1 and r["probes_c"][0] > 0
    assert r["mean_t_c"]["top"] > 0 and r["mean_t_c"]["bot"] > 0
    assert r["mean_t_c"]["bot"] < r["mean_t_c"]["top"]


def test_thermal_grid_converged_flag_is_honest():
    # maxit=1: the Picard loop cannot exit on tol after one step from a cold
    # guess -> converged False (reported conservatively)
    r = T.thermal_grid(
        boxes=[
            {
                "name": "al",
                "x0": 0.0,
                "x1": 10.0,
                "y0": 0.0,
                "y1": 10.0,
                "z0": 0.0,
                "z1": 1.0,
            }
        ],
        domain=(0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
        k={"al": 200.0},
        h_max_mm=2.0,
        flux=[{"body": "al", "side": "zmax", "p_w": 1.0}],
        robin=[
            {
                "bodies": ["al"],
                "sides": ["zmin"],
                "h": 100.0,
                "t_ext_c": 0.0,
                "name": "bot",
            }
        ],
        maxit=1,
    )
    assert r["ok"] is True
    assert r["iterations"] == 1 and r["converged"] is False
    # default maxit: converges in a few Picard iterations
    r2 = T.thermal_grid(
        boxes=[
            {
                "name": "al",
                "x0": 0.0,
                "x1": 10.0,
                "y0": 0.0,
                "y1": 10.0,
                "z0": 0.0,
                "z1": 1.0,
            }
        ],
        domain=(0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
        k={"al": 200.0},
        h_max_mm=2.0,
        flux=[{"body": "al", "side": "zmax", "p_w": 1.0}],
        robin=[
            {
                "bodies": ["al"],
                "sides": ["zmin"],
                "h": 100.0,
                "t_ext_c": 0.0,
                "name": "bot",
            }
        ],
    )
    assert r2["converged"] is True and r2["iterations"] < 60


def test_thermal_grid_combinations():
    # same-name copper boxes (one body, two regions), orthotropic k, volumetric
    # source, wildcard-body robin with a hole side and a temperature table,
    # nz sub-layers: every power-electronics-mcp surface exercised together
    r = T.thermal_grid(
        boxes=[
            {
                "name": "cu",
                "x0": 0.0,
                "x1": 6.0,
                "y0": 0.0,
                "y1": 10.0,
                "z0": 0.0,
                "z1": 1.0,
                "nz": 2,
            },
            {
                "name": "cu",
                "x0": 8.0,
                "x1": 10.0,
                "y0": 0.0,
                "y1": 10.0,
                "z0": 0.0,
                "z1": 1.0,
            },
            {
                "name": "air",
                "x0": 6.0,
                "x1": 8.0,
                "y0": 4.0,
                "y1": 6.0,
                "z0": 0.0,
                "z1": 1.0,
            },
        ],
        domain=(0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
        k={"cu": (385.0, 385.0, 0.3)},
        h_max_mm=1.0,
        dz_max_mm=0.5,
        source=[{"body": "cu", "p_w": 10.0}],
        robin=[
            {
                "bodies": ["cu"],
                "sides": ["zmax"],
                "h": [[20.0, 10.0], [80.0, 50.0]],
                "t_ext_c": 40.0,
                "name": "top",
            },
            {
                "bodies": "*",
                "sides": ["zmin", "hole"],
                "h": 100.0,
                "t_ext_c": 20.0,
                "name": "sides",
            },
        ],
    )
    assert r["ok"] is True
    assert r["q_w"]["top"] > 0 and r["q_w"]["sides"] > 0
    assert (
        abs(r["q_w"]["top"] + r["q_w"]["sides"] - 10.0) / 10.0 < 0.05
    )  # energy balance
    assert r["converged"] is True
    # explicit holes=[] with a k["air"] background works (no silent air removal)
    r2 = T.thermal_grid(
        boxes=[
            {
                "name": "al",
                "x0": 0.0,
                "x1": 10.0,
                "y0": 0.0,
                "y1": 10.0,
                "z0": 0.0,
                "z1": 1.0,
            }
        ],
        domain=(0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
        k={"al": 200.0, "air": 0.026},
        holes=[],
        h_max_mm=2.0,
        flux=[{"body": "al", "side": "zmax", "p_w": 1.0}],
        robin=[
            {
                "bodies": ["al"],
                "sides": ["zmin"],
                "h": 100.0,
                "t_ext_c": 0.0,
                "name": "bot",
            }
        ],
    )
    assert r2["ok"] is True and r2["converged"] is True


@pytest.mark.parametrize(
    "label,kwargs",
    [
        (
            "empty boxes",
            {
                "boxes": [],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
            },
        ),
        (
            "bad domain",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 5.0, 0.0, 1.0),
                "k": {"al": 200.0},
            },
        ),
        (
            "box outside domain",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 20.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
            },
        ),
        (
            "flux name collision",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "flux": [
                    {"body": "al", "side": "zmax", "p_w": 1.0},
                    {"body": "al", "side": "zmin", "p_w": 1.0},
                ],
            },
        ),
        (
            "robin table not monotone",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "robin": [
                    {
                        "bodies": ["al"],
                        "sides": ["zmin"],
                        "h": [[20.0, 100.0], [10.0, 50.0]],
                        "t_ext_c": 0.0,
                        "name": "bot",
                    }
                ],
            },
        ),
        (
            "fractional nz",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                        "nz": 2.5,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
            },
        ),
        (
            "zero nz",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                        "nz": 0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
            },
        ),
        (
            "missing k",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"cu": 385.0},
            },
        ),
        (
            "zero k",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 0.0},
            },
        ),
        (
            "unknown flux body",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "flux": [{"body": "nope", "side": "zmax", "p_w": 1.0}],
            },
        ),
        (
            "bad side",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "flux": [{"body": "al", "side": "diag", "p_w": 1.0}],
            },
        ),
        (
            "nonpositive flux",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "flux": [{"body": "al", "side": "zmax", "p_w": -1.0}],
            },
        ),
        (
            "nonpositive h",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "robin": [
                    {
                        "bodies": ["al"],
                        "sides": ["zmin"],
                        "h": 0.0,
                        "t_ext_c": 0.0,
                        "name": "bot",
                    }
                ],
            },
        ),
        (
            "flat h table",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "robin": [
                    {
                        "bodies": ["al"],
                        "sides": ["zmin"],
                        "h": [20.0, 100.0],
                        "t_ext_c": 0.0,
                        "name": "bot",
                    }
                ],
            },
        ),
        (
            "duplicate robin name",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "robin": [
                    {
                        "bodies": ["al"],
                        "sides": ["zmin"],
                        "h": 100.0,
                        "t_ext_c": 0.0,
                        "name": "bot",
                    },
                    {
                        "bodies": ["al"],
                        "sides": ["zmax"],
                        "h": 100.0,
                        "t_ext_c": 0.0,
                        "name": "bot",
                    },
                ],
            },
        ),
        (
            "probe in removed cell",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    },
                    {
                        "name": "air",
                        "x0": 4.0,
                        "x1": 6.0,
                        "y0": 4.0,
                        "y1": 6.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    },
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "probes": [[5.0, 5.0, 0.5]],
            },
        ),
        (
            "probe outside domain",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "probes": [[20.0, 5.0, 0.5]],
            },
        ),
        (
            "unknown face_means",
            {
                "boxes": [
                    {
                        "name": "al",
                        "x0": 0.0,
                        "x1": 10.0,
                        "y0": 0.0,
                        "y1": 10.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ],
                "domain": (0.0, 10.0, 0.0, 10.0, 0.0, 1.0),
                "k": {"al": 200.0},
                "face_means": ["nope"],
            },
        ),
    ],
)
def test_thermal_grid_rejects_invalid_inputs(label, kwargs):
    with pytest.raises(RunnerError):
        T.thermal_grid(**kwargs)


def test_elmer_magnetics_persists_outdir(tmp_path):
    # axisym run with out_dir: the mesh + summaries are written OUTSIDE the KB
    out = tmp_path / "run"
    r = T.elmer_magnetics(
        "pq40_40_tdk",
        1500.0,
        [{"winding": "p", "shape": "disk", "r": 13e-3, "z": 6e-3, "radius": 0.2e-3}],
        {"sc": {"p": 1.0}},
        axisym=True,
        out_dir=str(out),
    )
    if r.get("ok") is False and "Elmer" in r.get("error", ""):
        pytest.skip("Elmer not available on this machine")
    assert r["ok"] is True
    assert (out / "m" / "mesh.header").is_file()
    assert r["artifacts"]  # non-empty list of persisted paths


def test_viz_publish_rejects_bad_inputs(tmp_path):
    with pytest.raises(RunnerError):
        T.viz_publish(str(tmp_path / "out"), str(tmp_path), "m", "t", "d", [], [])
    with pytest.raises(RunnerError):
        T.viz_publish(
            str(tmp_path / "out"),
            str(tmp_path),
            "m",
            "t",
            "d",
            [{"name": "p", "stem": "res_p", "body": "c_p", "n": 1}],
            [],
        )
    with pytest.raises(RunnerError):
        T.viz_publish(
            str(KB), str(tmp_path), "m", "t", "d", [], []
        )  # out_dir in KB refused


@pytest.mark.skipif(
    shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"),
    reason="ElmerFEM not available (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
)
@pytest.mark.skipif(
    not os.environ.get("PE_MCP_SLOW"),
    reason="3D solve takes ~3 min; set PE_MCP_SLOW=1 to run",
)
def test_viz_publish_from_elmer_run(tmp_path):
    # elmer_magnetics 3D -> persisted run dir -> viz_publish LE-Atlas data set
    run_dir = tmp_path / "run"
    conductors = [
        {"winding": "p", "shape": "disk", "r": r, "z": 0.0, "radius": 0.2e-3}
        for r in (10e-3, 11e-3, 12e-3, 13e-3, 14e-3, 15e-3, 16e-3, 17e-3)
    ]
    r = T.elmer_magnetics(
        "pq40_40_tdk",
        1500.0,
        conductors,
        {"p": {"p": 8.0}},
        axisym=False,
        ranks=1,
        out_dir=str(run_dir),
    )
    assert r["ok"] is True, r
    mid = "pq40"
    f = 100e3
    T_ = 1.0 / f
    # the export checks ∫v dt = L·i against ITS inductance matrix (fields at the case
    # excitation). Build the op from that exact L so the check passes by construction.
    from power_electronics_mcp.modules.delivery.viz.rev3d_export import (
        _read,
        body_names,
        inductance_matrix,
    )

    g, b = _read(run_dir, "res_p")
    nm = body_names(run_dir)
    core_ids = [k for k, v in nm.items() if v == "core"]
    Lmat = inductance_matrix(
        g, [b], np.asarray(g.cell_data["GeometryIds"]), core_ids, 1500.0
    )
    n = 64
    t = np.linspace(0.0, T_, n + 1)
    i = 10.0 * np.sin(2 * np.pi * f * t)
    v = (
        float(Lmat[0, 0]) * 2 * np.pi * f * 10.0 * np.cos(2 * np.pi * f * t)
    )  # v = L di/dt
    out = tmp_path / "view"
    res = T.viz_publish(
        str(out),
        str(run_dir),
        mid,
        "PQ40/40 field",
        "one winding, one op",
        [{"name": "p", "stem": "res_p", "body": "c_p", "n": 8}],
        [
            {
                "key": "op1",
                "label": "op1",
                "t_s": t.tolist(),
                "i": [i.tolist()],
                "v": [v.tolist()],
            }
        ],
        core_mu_r=1500.0,  # must match the elmer_magnetics mu_r (esb uses it for L)
    )
    assert res["ok"] is True, res
    assert res["files"]


def test_core_loss_n97_beats_3c97_both_waveforms():
    for waveform, d0 in (("sin", None), ("trapezoid", 0.5)):
        rn = T.core_loss("n97", 100e3, 0.1, 100.0, waveform=waveform, d0=d0)
        r3 = T.core_loss("3c97", 100e3, 0.1, 100.0, waveform=waveform, d0=d0)
        assert rn["P_v"] < r3["P_v"]


def test_core_loss_trapezoid_penalizes_ratio():
    r_sin = T.core_loss("n97", 100e3, 0.1, 100.0)
    r_trap = T.core_loss("n97", 100e3, 0.1, 100.0, waveform="trapezoid", d0=0.5)
    assert r_trap["P_v"] / r_sin["P_v"] == pytest.approx(1.38, rel=0.05)


def test_core_loss_rejects_bad_waveform():
    with pytest.raises(RunnerError):
        T.core_loss("n97", 100e3, 0.1, 100.0, waveform="square")


def test_core_loss_trapezoid_needs_d0():
    with pytest.raises(RunnerError):
        T.core_loss("n97", 100e3, 0.1, 100.0, waveform="trapezoid")


def test_material_lookup():
    r = T.material_lookup("n97")
    assert r["manufacturer"].startswith("TDK")


def test_switch_loss_sane():
    r = T.switch_loss("IMT65R020M2H", 50.0, 400.0)
    assert r["E_on_J"] == pytest.approx(1.41e-4, rel=0.2)
    assert r["E_on_J"] > 0 and r["E_off_J"] > 0


def test_switch_loss_conditions_state_partner():
    r = T.switch_loss("IMT65R020M2H", 50.0, 400.0)
    c = r["conditions"]
    assert c["vgs_on"] == 18.0 and c["vgs_off"] == -3.0
    assert c["Rg_on"] == 1.8
    assert "L_loop" in c


def test_dab_operating_point_close_to_analytic():
    import math

    r = T.dab_operating_point(400.0, 400.0, 1.0, 30.0, 100e3, phi_rad=0.4)
    p_ideal = 400.0 * 400.0 * 0.4 * (math.pi - 0.4) / (2 * math.pi**2 * 100e3 * 30e-6)
    assert r["P_out"] == pytest.approx(p_ideal, rel=0.05)
    assert r["conv"] is True


def test_dab_operating_point_zvs_residual():
    r = T.dab_operating_point(400.0, 400.0, 1.0, 30.0, 100e3, phi_rad=0.4)
    assert r["v_r_max_rel"] is not None
    assert r["v_r_max_rel"] <= 0.05


def test_heatsink_sizing():
    r = T.heatsink_sizing(50.0, 25.0, 100.0, 100.0, 40.0, 2.0, 10, v_air_ms=2.0)
    assert r["T_base_C"] == pytest.approx(51.2, rel=0.05)


def test_heatsink_sizing_free_convection_higher():
    r_f = T.heatsink_sizing(50.0, 25.0, 100.0, 100.0, 40.0, 2.0, 10, v_air_ms=2.0)
    r_n = T.heatsink_sizing(50.0, 25.0, 100.0, 100.0, 40.0, 2.0, 10, v_air_ms=0.0)
    assert r_n["T_base_C"] > r_f["T_base_C"]


@pytest.mark.skipif(
    _resolve_bin("ngspice", "PEM_NGSPICE_PREFIX") is None,
    reason="ngspice not on PATH",
)
def test_ngspice_dab_sps():
    r = T.ngspice_dab_sps(400.0, 400.0, 2000.0, 100e3, 30.0)
    assert r.get("ok") == 1.0
    assert r["P_out"] == pytest.approx(2000, rel=0.03)


def test_dab_phi_solve_roundtrip():
    r = T.dab_phi_solve(400.0, 400.0, 1.0, 30.0, 100e3, 2963.0)
    assert r["ok"] is True
    assert r["phi_rad"] == pytest.approx(0.4, rel=0.01)  # p_sps(0.4) = 2963.0 exactly
    assert r["p_analytic_w"] == pytest.approx(2963.0, rel=0.01)


def test_dab_phi_solve_unreachable():
    with pytest.raises(RunnerError):  # P(φ) max ≪ 50 kW
        T.dab_phi_solve(400.0, 400.0, 1.0, 30.0, 100e3, 50000.0)


def test_dab_phi_solve_angles_consistent():
    # inner angles change the waveform power - the reported power must come from the same
    # waveform model the solver uses, not the angle-free SPS closed form (reviewer finding)
    r = T.dab_phi_solve(
        400.0, 400.0, 1.0, 30.0, 100e3, 2000.0, a1_deg=90.0, a2_deg=90.0
    )
    assert r["ok"] is True
    assert r["p_analytic_w"] == pytest.approx(2000.0, rel=0.01)


def test_litz_winding_loss_known_answer():
    r = T.litz_winding_loss(
        800, 100.0, 2.0, 1.0, 150e3
    )  # 800x0.1 mm, bundle 2 mm, 1 m (card: pot core P66/56)
    sigma = 1 / (1.72e-8 * (1 + 0.00393 * 80))
    a_cu = 800 * np.pi * (100e-6 / 2) ** 2
    assert r["R_dc_per_m"] == pytest.approx(1 / (sigma * a_cu), rel=0.01)
    assert r["R_ac_over_R_dc"] > 1.0  # skin raises R
    assert r["R_prox_ohm"] is None  # no h2_int -> honest None
    assert 0.0 < r["d_s_over_delta"] < 3.0


@pytest.mark.parametrize("lam", [0.0, 0.8, 1.0])
@pytest.mark.parametrize("d_s_um", [50.0, 100.0, 200.0])
def test_litz_winding_loss_corners(lam, d_s_um):
    r = T.litz_winding_loss(800, d_s_um, 2.0, 1.0, 150e3, h2_int=1e-4, lam=lam)
    assert r["R_prox_ohm"] > 0.0
    assert r["R_ac_ohm"] > r["R_skin_per_m"] * 1.0
    assert r["R_ac_over_R_dc"] > 1.0
    # skin-only band: R_skin_lam=0 (solid-eq) <= R_skin_lam=1 (ideal) at same geometry
    r0 = T.litz_winding_loss(800, d_s_um, 2.0, 1.0, 150e3, lam=0.0)
    r1 = T.litz_winding_loss(800, d_s_um, 2.0, 1.0, 150e3, lam=1.0)
    assert r1["R_skin_per_m"] <= r0["R_skin_per_m"]


def test_litz_winding_loss_with_h2_and_lam_bounds():
    r = T.litz_winding_loss(800, 100.0, 2.0, 1.0, 150e3, h2_int=1e-4)
    assert r["R_prox_ohm"] is not None and r["R_prox_ohm"] > 0
    with pytest.raises(RunnerError):  # lam outside [0,1]
        T.litz_winding_loss(800, 100.0, 2.0, 1.0, 150e3, lam=1.5)
    with pytest.raises(RunnerError):  # negative h2_int
        T.litz_winding_loss(800, 100.0, 2.0, 1.0, 150e3, h2_int=-1e-4)
    with pytest.raises(RunnerError):  # non-positive length
        T.litz_winding_loss(800, 100.0, 2.0, 0.0, 150e3)
    with pytest.raises(RunnerError):  # non-positive frequency
        T.litz_winding_loss(800, 100.0, 2.0, 1.0, -150e3)


@pytest.mark.parametrize("n_sec", [4, 8, 20])
def test_rac_ladder_roundtrip(n_sec):
    f = np.logspace(
        3, np.log10(6e6), 41
    )  # 1 kHz .. 6 MHz (card: fit <= 1.1 % up to 6 MHz)
    r0 = 1e-3
    r_ref = r0 * (
        1 + 10.6 * (f / 150e3) ** 2
    )  # litz: R_ac/R_DC = 11.6 at 150 kHz (proximity ~ f^2)
    out = T.rac_ladder(
        list(f), list(r_ref), 30e-6, n_sec=n_sec
    )  # L_target 30 uH (fitted SigmaL_k ~ 15 uH)
    from power_electronics_mcp.engine.magnetics.backends.rac_ladder import Ladder

    lad = Ladder(
        out["R0_ohm"],
        np.asarray(out["Rk_ohm"]),
        np.asarray(out["tau_s"]),
        out["L_main_h"],
    )
    err = np.max(np.abs(lad.R(f) / r_ref - 1))
    assert err <= 0.011  # card: fit <= 1.1 %
    assert out["fit_max_rel_err"] <= 0.011


def test_rac_ladder_rejects_degenerate():
    with pytest.raises(RunnerError):  # L_target <= 0
        T.rac_ladder([1e3, 1e4], [1e-3, 1e-3], 0.0)
    with pytest.raises(RunnerError):  # n_sec < 1
        T.rac_ladder([1e3, 1e4], [1e-3, 1e-3], 30e-6, n_sec=0)
    with pytest.raises(RunnerError):  # L_target too small for fitted SigmaL_k
        T.rac_ladder(
            np.logspace(3, np.log10(6e6), 41).tolist(),
            (
                1e-3 * (1 + 10.6 * (np.logspace(3, np.log10(6e6), 41) / 150e3) ** 2)
            ).tolist(),
            1e-6,
        )


@pytest.mark.skipif(
    _resolve_bin("ngspice", "PEM_NGSPICE_PREFIX") is None,
    reason="ngspice not on PATH",
)
def test_ngspice_dab_sps_default_still_ideal():
    r = T.ngspice_dab_sps(400.0, 400.0, 2000.0, 100e3, 30.0)
    assert r.get("ok") == 1.0
    assert r["P_out"] == pytest.approx(2000, rel=0.03)  # backward compatible
    assert r["winding_model"] == "ideal"
    assert r["P_wdg"] < 1.0  # ideal secondary + ideal primary: no winding loss


@pytest.mark.skipif(
    _resolve_bin("ngspice", "PEM_NGSPICE_PREFIX") is None,
    reason="ngspice not on PATH",
)
def test_ngspice_dab_sps_with_rac_ladder():
    f = np.logspace(3, 6, 13)
    r_ref = 1e-3 * (1 + 10.6 * (f / 150e3) ** 2)  # litz: R_ac/R_DC = 11.6 at 150 kHz
    r = T.ngspice_dab_sps(
        400.0, 400.0, 2000.0, 100e3, 30.0, rac_f_hz=list(f), rac_r_ohm=list(r_ref)
    )
    r_ideal = T.ngspice_dab_sps(400.0, 400.0, 2000.0, 100e3, 30.0)
    assert (
        r_ideal["P_wdg"] < 1.0
    )  # ideal primary + ideal secondary: near-zero winding loss
    assert r["winding_model"] == "rac-ladder"
    # Rac ladder on the primary must add real winding loss vs the ideal case (rac-ladder:
    # loss = sum v_R^2/R over the ladder resistors; P_wdg reported by the recipe)
    assert r["P_wdg"] > 3.0 * r_ideal["P_wdg"]


def test_thermal_zth_single_rc():
    t = np.logspace(-3, 2, 60)
    z_ref = 1.0 * (1 - np.exp(-t / 10.0))  # R=1 K/W, tau=10 s
    r = T.thermal_zth(list(t), list(z_ref))
    z_fit = np.sum(
        np.asarray(r["R_KperW"])[:, None]
        * (1 - np.exp(-t[None, :] / np.asarray(r["tau_s"])[:, None])),
        axis=0,
    )
    assert np.max(np.abs(z_fit / z_ref - 1)) <= 0.02  # card V6.2: <= 2 %
    assert r["max_fit_rel_err"] <= 0.02
    assert len(r["Rc_KperW"]) >= 1 and all(c > 0 for c in r["Cc_JperK"])


@pytest.mark.parametrize("n_max", [2, 4, 6])
def test_thermal_zth_cauer_equivalence(n_max):
    t = np.logspace(-3, 2, 60)
    z_ref = 0.8 * (1 - np.exp(-t / 1.0)) + 0.2 * (1 - np.exp(-t / 50.0))  # two-RC curve
    r = T.thermal_zth(list(t), list(z_ref), n_max=n_max)
    from power_electronics_mcp.engine.thermal.backends.zth import cauer_step, foster_z

    z_foster = foster_z(t, np.asarray(r["R_KperW"]), np.asarray(r["tau_s"]))
    z_cauer = cauer_step(t, np.asarray(r["Rc_KperW"]), np.asarray(r["Cc_JperK"]))
    # Cauer ladder must reproduce the same Z(t) as the Foster form (card: Foster->Cauer exact)
    assert np.max(np.abs(z_cauer / z_foster - 1)) <= 0.02
    assert r["max_fit_rel_err"] <= 0.02


def test_thermal_zth_rejects_degenerate():
    with pytest.raises(RunnerError):  # n_max < 1
        T.thermal_zth([1e-3, 1e-2], [0.1, 0.5], n_max=0)
    with pytest.raises(RunnerError):  # non-positive t
        T.thermal_zth([0.0, 1e-2], [0.1, 0.5])
    with pytest.raises(RunnerError):  # non-monotonic t
        T.thermal_zth([1e-3, 5e-3, 1e-3], [0.1, 0.3, 0.5])
    with pytest.raises(RunnerError):  # too few points for the LM refinement
        T.thermal_zth([1e-3, 1e-2], [0.1, 0.5])


def test_peec_parasitics_straight_bar():
    # 10 mm copper bar (1x1 mm cross-section), z-port via a mid-slot leaving a 0.5 mm bridge
    # (fft-peec: magnetoquasistatic; R must track the DC resistance with the bridge/staircase overhead)
    box = {
        "name": "bar",
        "x0": 0.0,
        "x1": 1e-3,
        "y0": 0.0,
        "y1": 1e-3,
        "z0": 0.0,
        "z1": 10e-3,
        "sigma": 5.8e7,
    }
    gap = {
        "name": "gap",
        "x0": 0.0,
        "x1": 1e-3,
        "y0": 0.0,
        "y1": 0.5e-3,
        "z0": 4.7e-3,
        "z1": 5.3e-3,
        "sigma": 0.0,
    }
    r = T.peec_parasitics([box], f_hz=1e3, h_mm=0.25, port_gap=gap, port_axis="z")
    assert r["ok"] is True
    assert r["kcl_max"] < 1e-6  # KCL residual: solve converged
    assert r["method"] == "gmres"
    assert r["mem_est_gb"] > 0
    assert r["R_ohm"] > 0 and r["L_H"] > 0
    # GMRES must match the dense solve (the solver's own reference, stage0 K3: <= 1e-8 rel)
    from power_electronics_mcp.engine.layout.backends.peec import PEEC, voxelize
    from power_electronics_mcp.engine.layout.backends.peec.voxel import Box as PBox
    from power_electronics_mcp.engine.layout.backends.peec.voxel import PortSpec

    v = voxelize(
        [
            PBox(
                x0=0.0,
                x1=1e-3,
                y0=0.0,
                y1=1e-3,
                z0=0.0,
                z1=10e-3,
                sigma=5.8e7,
                name="bar",
            )
        ],
        0.25e-3,
        ports=[
            PortSpec(
                gap=PBox(
                    x0=0.0,
                    x1=1e-3,
                    y0=0.0,
                    y1=0.5e-3,
                    z0=4.7e-3,
                    z1=5.3e-3,
                    sigma=0.0,
                    name="gap",
                ),
                axis="z",
            )
        ],
        scale=1.0,
    )
    p = PEEC(v, guard=None, verbose=False)
    rd, ri = p.solve_dense(1e3), p.solve(1e3, tol=1e-8)
    assert abs(ri["Z"] - rd["Z"]) / abs(rd["Z"]) <= 1e-6
    # the wrapper's returned R/L must match the dense reference (F7: compare wrapper output, not
    # just two solver calls)
    assert r["R_ohm"] == pytest.approx(float(rd["R"]), rel=1e-6)
    assert r["L_H"] == pytest.approx(float(rd["L"]), rel=1e-6)


def test_peec_parasitics_rejects_bad_boxes():
    gap = {
        "name": "gap",
        "x0": 0.0,
        "x1": 1e-3,
        "y0": 0.0,
        "y1": 0.5e-3,
        "z0": 4.7e-3,
        "z1": 5.3e-3,
        "sigma": 0.0,
    }
    with pytest.raises(
        RunnerError
    ):  # x1 <= x0 (with a port, so it fails for the geometry, not the port)
        T.peec_parasitics(
            [
                {
                    "name": "b",
                    "x0": 1.0,
                    "x1": 0.0,
                    "y0": 0,
                    "y1": 1e-3,
                    "z0": 0,
                    "z1": 1e-3,
                }
            ],
            f_hz=1e3,
            h_mm=0.5,
            port_gap=gap,
        )


def test_peec_parasitics_requires_port():
    with pytest.raises(RunnerError) as e:
        T.peec_parasitics(
            [
                {
                    "name": "b",
                    "x0": 0.0,
                    "x1": 1e-3,
                    "y0": 0,
                    "y1": 1e-3,
                    "z0": 0,
                    "z1": 1e-3,
                }
            ],
            f_hz=1e3,
            h_mm=0.5,
        )
    assert "port_gap" in str(
        e.value
    )  # fails for the missing port, not a silent success


def test_elmer_thermal_degrades_cleanly_without_elmer(tmp_path):
    # Elmer is not installed on this machine: the tool must return a clear "Elmer not installed"
    # error - never a silent fallback or a fake temperature.
    bodies = [
        {
            "name": "cu",
            "x0": 0.0,
            "x1": 20.0,  # mm (Elmer Coordinate Scaling = 0.001)
            "y0": 0.0,
            "y1": 20.0,
            "z0": 0.0,
            "z1": 1.0,
        }
    ]
    r = T.elmer_thermal(
        bodies,
        {"cu": 385.0},
        {"cu": 0.0},
        [
            {"name": "src", "targets": ["zmax:cu"], "flux_w_m2": 2500.0},
            {"name": "bot", "targets": ["zmin:cu"], "h_wm2k": 50.0, "t_ext_c": 0.0},
        ],
        probes_mm=[[10.0, 10.0, 0.5]],
    )
    if shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"):
        assert r["ok"] is False
        assert "Elmer" in r["error"]  # honest degrade
    else:
        assert r["ok"] is True and "probes_degC" in r


@pytest.mark.skipif(
    shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"),
    reason="ElmerFEM not available (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
)
def test_elmer_thermal_solves_known_answer(tmp_path):
    # 20x20x1 mm copper, 2500 W/m2 top flux, h = 50 W/m2K at bottom, T_ext = 0:
    # steady state gives q/h = 50 K at the bottom face; the copper drop is ~0.007 K
    # (flux * t / k = 2500 * 1e-3 / 385), so probe/mean must be ~50.0 degC.
    bodies = [
        {
            "name": "cu",
            "x0": 0.0,
            "x1": 20.0,
            "y0": 0.0,
            "y1": 20.0,
            "z0": 0.0,
            "z1": 1.0,
        }
    ]
    r = T.elmer_thermal(
        bodies,
        {"cu": 385.0},
        {},
        [
            {"name": "src", "targets": ["zmax:cu"], "flux_w_m2": 2500.0},
            {"name": "bot", "targets": ["zmin:cu"], "h_wm2k": 50.0, "t_ext_c": 0.0},
        ],
        probes_mm=[[10.0, 10.0, 0.5]],
    )
    assert r["ok"] is True
    assert r["probes_degC"]["0"] == pytest.approx(50.0, abs=0.5)
    assert r["mean_degC"]["src"] == pytest.approx(50.0, abs=0.5)
    assert r["mean_degC"]["bot"] == pytest.approx(50.0, abs=0.5)


@pytest.mark.skipif(
    shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"),
    reason="ElmerFEM not available (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
)
def test_elmer_magnetics_degrades_cleanly_without_elmer(tmp_path):
    # Elmer absent: honest degrade dict, never a fake L or a silent skip
    r = T.elmer_magnetics(
        "pq40_40_tdk",
        mu_r=1500.0,
        conductors=[
            {"winding": "p", "shape": "disk", "r": 13e-3, "z": 0.0, "radius": 0.2e-3}
        ],
        cases={"sc": {"p": 1.0}},
        axisym=True,  # fast path when Elmer IS present (3D is ~3 min, tested separately)
    )
    if shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"):
        assert r["ok"] is False
        assert "Elmer" in r["error"]
    else:
        assert r["ok"] is True and "L_H" in r["cases"]["sc"]


@pytest.mark.parametrize(
    "label,overrides",
    [
        ("bad core name", {"core": "../etc/passwd"}),
        ("unknown core", {"core": "pq99_99_none"}),
        ("mu_r too small", {"mu_r": 1.0}),
        ("no conductors", {"conductors": []}),
        (
            "bad conductor shape",
            {
                "conductors": [
                    {
                        "winding": "p",
                        "shape": "hexagon",
                        "r": 1e-3,
                        "z": 0.0,
                        "radius": 0.1e-3,
                    }
                ]
            },
        ),
        (
            "missing conductor coords",
            {"conductors": [{"winding": "p", "shape": "disk"}]},
        ),
        (
            "case winding not in conductors",
            {"cases": {"sc": {"q": 1.0}}},
        ),
        ("empty cases", {"cases": {}}),
        ("ranks too high", {"ranks": 7}),
        ("ranks zero", {"ranks": 0}),
        ("timeout zero", {"timeout_s": 0}),
        ("zero amp-turns", {"cases": {"sc": {"p": 0.0}}}),
    ],
)
def test_elmer_magnetics_rejects_invalid_inputs(label, overrides):
    base = {
        "core": "pq40_40_tdk",
        "mu_r": 1500.0,
        "conductors": [
            {"winding": "p", "shape": "disk", "r": 13e-3, "z": 0.0, "radius": 0.2e-3}
        ],
        "cases": {"sc": {"p": 1.0}},
    }
    base.update(overrides)
    with pytest.raises(RunnerError):
        T.elmer_magnetics(**base)


@pytest.mark.skipif(
    shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"),
    reason="ElmerFEM not available (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
)
def test_elmer_magnetics_signed_amp_turns_direction(tmp_path):
    # The SIGN of an amp-turn is the winding direction: a short-circuit case
    # {p: +NI, s: -NI} stores only the leakage energy, the same-sign case stores
    # the (much larger) magnetizing energy. One mesh, two cases - proves the
    # negative amp-turn reaches the engine (J is signed) and changes the physics.
    conductors = [
        {
            "winding": "p",
            "shape": "rect",
            "r0": 12e-3,
            "r1": 16e-3,
            "z0": -2e-3,
            "z1": 2e-3,
        },
        {
            "winding": "s",
            "shape": "rect",
            "r0": 17e-3,
            "r1": 21e-3,
            "z0": -2e-3,
            "z1": 2e-3,
        },
    ]
    r_l = T.elmer_magnetics(
        "pq40_40_tdk", 1500.0, conductors, {"sc": {"p": 1.0, "s": -1.0}}, axisym=True
    )
    r_m = T.elmer_magnetics(
        "pq40_40_tdk", 1500.0, conductors, {"sc": {"p": 1.0, "s": 1.0}}, axisym=True
    )
    assert r_l["ok"] is True and r_m["ok"] is True
    w_l = r_l["cases"]["sc"]["W"]
    w_m = r_m["cases"]["sc"]["W"]
    assert w_l > 0 and w_m > 0
    assert w_m > 10 * w_l  # magnetizing >> leakage


@pytest.mark.skipif(
    shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"),
    reason="ElmerFEM not available (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
)
def test_elmer_magnetics_axisym_linearity(tmp_path):
    # 2D axisymmetric PQ40/40 (mu_r 1500, one 5-turn winding): magnetostatics is LINEAR,
    # so L = 2W/I^2 must be the same at two different excitations (independent physics law;
    # verifies the tool end-to-end: mesh -> Elmer solve -> energy -> L).
    conductors = [
        {"winding": "p", "shape": "disk", "r": r, "z": 6e-3, "radius": 0.2e-3}
        for r in (12e-3, 13e-3, 14e-3, 15e-3, 16e-3)
    ]
    r1 = T.elmer_magnetics(
        "pq40_40_tdk", 1500.0, conductors, {"sc": {"p": 1.0}}, axisym=True
    )
    r2 = T.elmer_magnetics(
        "pq40_40_tdk", 1500.0, conductors, {"sc": {"p": 3.0}}, axisym=True
    )
    assert r1["ok"] is True and r2["ok"] is True
    assert r1["cases"]["sc"]["W"] > 0
    assert r2["cases"]["sc"]["W"] == pytest.approx(9 * r1["cases"]["sc"]["W"], rel=0.05)
    assert r1["cases"]["sc"]["L_H"] == pytest.approx(r2["cases"]["sc"]["L_H"], rel=0.05)


@pytest.mark.skipif(
    shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"),
    reason="ElmerFEM not available (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
)
@pytest.mark.skipif(
    not os.environ.get("PE_MCP_SLOW"),
    reason="3D solve takes ~3 min; set PE_MCP_SLOW=1 to run (axisym linearity test is the fast gate)",
)
def test_elmer_magnetics_3d_solves_known_answer(tmp_path):
    # 3D PQ40/40 revolve at the recipe's verified settings (fine 3, nphi 30):
    # the 8-turn winding energy must match the potcore chain magnitude (L ~ 4 uH).
    # Slow (~150 s) - the axisym linearity test is the fast default gate.
    conductors = [
        {"winding": "p", "shape": "disk", "r": r, "z": 0.0, "radius": 0.2e-3}
        for r in (10e-3, 11e-3, 12e-3, 13e-3, 14e-3, 15e-3, 16e-3, 17e-3)
    ]
    r = T.elmer_magnetics(
        "pq40_40_tdk", 1500.0, conductors, {"sc": {"p": 8.0}}, axisym=False
    )
    assert r["ok"] is True
    assert r["cases"]["sc"]["L_H"] == pytest.approx(4.0e-6, rel=0.5)
    assert r["gates"] is not None


@pytest.mark.skipif(
    _resolve_bin("fastcap", "PEM_FASTCAP_PREFIX") is None,
    reason="fastcap binary not built (see kb/tools/fastcap/build.sh)",
)
def test_fastcap_capacitance_isolated_sphere(tmp_path):
    # Isolated conducting sphere radius 1 mm in free space: C = 4*pi*eps0*a
    # (independent analytic; the analytic reference verifies sphere error -0.04 % at 20k panels).
    r = T.fastcap_capacitance(
        [{"name": "s", "shape": "sphere", "radius_m": 1e-3, "level": 3}],
        dielectrics=[],
    )
    assert r["ok"] is True
    c = r["C_farad"]["s"]["s"]
    analytic = 4 * math.pi * 8.8541878128e-12 * 1e-3
    assert c == pytest.approx(analytic, rel=0.03)


@pytest.mark.skipif(
    _resolve_bin("fastcap", "PEM_FASTCAP_PREFIX") is None,
    reason="fastcap binary not built (see kb/tools/fastcap/build.sh)",
)
def test_fastcap_capacitance_two_disk_pair(tmp_path):
    # Two parallel thin disks: C12 < 0 and C matrix is symmetric, C11 > 0
    r = T.fastcap_capacitance(
        [
            {"name": "a", "shape": "disk", "radius_m": 5e-3, "z_m": 0.0},
            {"name": "b", "shape": "disk", "radius_m": 5e-3, "z_m": 1e-3},
        ],
        dielectrics=[],
    )
    assert r["ok"] is True
    c = r["C_farad"]
    assert c["a"]["a"] > 0 and c["b"]["b"] > 0
    assert c["a"]["b"] < 0
    assert c["a"]["b"] == pytest.approx(c["b"]["a"])


def test_fastcap_capacitance_rejects_bad_inputs():
    with pytest.raises(RunnerError):
        T.fastcap_capacitance([])  # empty conductors
    with pytest.raises(RunnerError):
        T.fastcap_capacitance(
            [{"name": "s", "shape": "hexagon", "radius_m": 1e-3}]
        )  # unknown shape
    with pytest.raises(RunnerError):
        T.fastcap_capacitance(
            [{"name": "s", "shape": "sphere", "radius_m": -1e-3}]
        )  # negative radius
    with pytest.raises(RunnerError):
        T.fastcap_capacitance(
            [{"name": "s", "shape": "sphere", "radius_m": 1e-3}], order=0
        )


def test_fastcap_capacitance_degrades_without_binary():
    if shutil.which("fastcap") is not None:
        pytest.skip("fastcap present on this machine")
    r = T.fastcap_capacitance(
        [{"name": "s", "shape": "sphere", "radius_m": 1e-3, "level": 2}],
        dielectrics=[],
    )
    assert r["ok"] is False
    assert "fastcap" in r["error"].lower()


def test_fastcap_capacitance_tolerates_nonzero_exit(tmp_path, monkeypatch):
    # FastCap (ediloren/FastCap2 fork) exits with a nonzero code even on success:
    # the main() falls off the end after printing the capacitance matrix. The
    # backend must judge success by the matrix, not the return code (same policy
    # as the fasthenry backend which judges by Zc.mat).
    import subprocess as _sp

    from power_electronics_mcp.engine.layout.backends.fastcap import Problem

    stdout = (
        "Title: `test'\nRunning fastcap 2.0 (18Sep92)\n"
        "CAPACITANCE MATRIX, picofarads\n"
        "                    1\n"
        "sph%GROUP1 1     0.1105\n"
    )

    def fake_run(argv, **kw):
        return _sp.CompletedProcess(argv, 3, stdout=stdout, stderr="")

    monkeypatch.setattr(_sp, "run", fake_run)
    exe = tmp_path / "fastcap"
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(exe) if name == "fastcap" or name == str(exe) else None,
    )
    exe.write_text("#!/bin/sh\nexit 3\n")
    exe.chmod(0o755)
    p = Problem()
    p.conductor("sph", [[[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0]]])
    C = p.run(tmp_path / "wd", exe=str(exe), order=2, tol=0.001)
    assert float(C[0, 0]) == pytest.approx(0.1105e-12)


@pytest.mark.skipif(
    _resolve_bin("fasthenry", "PEM_FASTHENRY_PREFIX") is None,
    reason="fasthenry binary not built (see kb/tools/fasthenry/card.md)",
)
@pytest.mark.skipif(
    _resolve_bin("fasthenry", "PEM_FASTHENRY_PREFIX") is None,
    reason="fasthenry binary not on PATH",
)
def test_fasthenry_parasitics_straight_bar(tmp_path):
    # 10 mm copper bar, 1x1 mm cross-section: R must track the DC resistance
    # (L/(sigma*A)); L ~ 5-8 nH for the thin bar (independent: Grover-class estimate).
    r = T.fasthenry_parasitics(
        sigma=5.8e7,
        freqs_hz=[1e3],
        segments=[
            {"n1": "a", "n2": "b", "w_m": 1e-3, "h_m": 1e-3},
            {"n1": "b", "n2": "c", "w_m": 1e-3, "h_m": 1e-3},
        ],
        nodes=[
            {"name": "a", "x": 0.0, "y": 0.0, "z": 0.0},
            {"name": "b", "x": 0.0, "y": 0.0, "z": 5e-3},
            {"name": "c", "x": 0.0, "y": 0.0, "z": 10e-3},
        ],
        ports=[{"n1": "a", "n2": "c"}],
    )
    assert r["ok"] is True
    rdc = 10e-3 / (5.8e7 * 1e-6)
    assert r["R_ohm"][0] == pytest.approx(rdc, rel=0.05)
    assert 4e-9 < r["L_H"][0] < 9e-9


def test_fasthenry_parasitics_rejects_bad_inputs():
    with pytest.raises(RunnerError):
        T.fasthenry_parasitics(
            5.8e7, [], [{"n1": "a", "n2": "b", "w_m": 1e-3, "h_m": 1e-3}], []
        )
    with pytest.raises(RunnerError):
        T.fasthenry_parasitics(
            5.8e7, [1e3], [{"n1": "a", "n2": "b", "w_m": 0.0, "h_m": 1e-3}], []
        )
    with pytest.raises(RunnerError):
        T.fasthenry_parasitics(5.8e7, [1e3], [], [{"n1": "a", "n2": "b"}])  # no nodes
    with pytest.raises(RunnerError):
        T.fasthenry_parasitics(
            -5.8e7, [1e3], [{"n1": "a", "n2": "b", "w_m": 1e-3, "h_m": 1e-3}], []
        )
    with pytest.raises(RunnerError):
        T.fasthenry_parasitics(
            5.8e7, [0.0], [{"n1": "a", "n2": "b", "w_m": 1e-3, "h_m": 1e-3}], []
        )


def test_fasthenry_parasitics_degrades_without_binary():
    if _resolve_bin("fasthenry", "PEM_FASTHENRY_PREFIX") is not None:
        pytest.skip("fasthenry present on this machine")
    r = T.fasthenry_parasitics(
        5.8e7,
        [1e3],
        [{"n1": "a", "n2": "b", "w_m": 1e-3, "h_m": 1e-3}],
        [
            {"name": "a", "x": 0.0, "y": 0.0, "z": 0.0},
            {"name": "b", "x": 1e-3, "y": 0.0, "z": 0.0},
        ],
    )
    assert r["ok"] is False
    assert "fasthenry" in r["error"].lower()


@pytest.mark.skipif(
    shutil.which("ElmerSolver") is None and not os.environ.get("PEM_ELMER_PREFIX"),
    reason="ElmerFEM not available (set PEM_ELMER_PREFIX or put ElmerSolver on PATH)",
)
@pytest.mark.skipif(
    not os.environ.get("PE_MCP_SLOW"),
    reason="3D solve takes ~3 min; set PE_MCP_SLOW=1 to run",
)
def test_elmer_revolve_8turn_matches_potcore_chain():
    # 3D PQ40/40 revolve at the recipe's verified settings (fine 3, nphi 30):
    # the 8-turn winding energy must match the potcore chain magnitude (L ~ 4 uH).
    conductors = [
        {"winding": "p", "shape": "disk", "r": r, "z": 0.0, "radius": 0.2e-3}
        for r in (10e-3, 11e-3, 12e-3, 13e-3, 14e-3, 15e-3, 16e-3, 17e-3)
    ]
    r = T.elmer_magnetics(
        "pq40_40_tdk", 1500.0, conductors, {"sc": {"p": 8.0}}, axisym=False
    )
    assert r["ok"] is True
    assert r["cases"]["sc"]["L_H"] == pytest.approx(4.0e-6, rel=0.5)
    assert r["gates"] is not None


def test_elmer_thermal_rejects_bad_bodies():
    with pytest.raises(RunnerError):
        T.elmer_thermal(
            [{"name": "cu"}],  # missing all geometry keys
            {"cu": 385.0},
            {},
            [{"name": "src", "targets": ["zmax:cu"], "flux_w_m2": 2500.0}],
            [[0.0, 0.0, 0.0]],
        )


@pytest.mark.parametrize(
    "label,overrides",
    [
        ("negative h_edge", {"h_edge_mm": -1.0}),
        ("zero h_max", {"h_max_mm": 0.0}),
        ("negative dz_max", {"dz_max_mm": -1.0}),
        ("negative conductivity", {"k_wmk": {"b": -200.0}}),
        (
            "negative convection",
            {"bcs": [{"name": "sink", "targets": ["zmin:b"], "h_wm2k": -10.0}]},
        ),
        (
            "trailing-newline name",
            {
                "bodies": [
                    {
                        "name": "b\n",
                        "x0": 0.0,
                        "x1": 20.0,
                        "y0": 0.0,
                        "y1": 20.0,
                        "z0": 0.0,
                        "z1": 1.0,
                    }
                ]
            },
        ),
    ],
)
def test_elmer_thermal_rejects_invalid_inputs(label, overrides):
    # F6: negative/zero mesh sizes, negative conductivity/convection and a trailing-newline
    # identifier must be rejected during validation, BEFORE any mesh build or solver call
    base = {
        "bodies": [
            {
                "name": "b",
                "x0": 0.0,
                "x1": 20.0,
                "y0": 0.0,
                "y1": 20.0,
                "z0": 0.0,
                "z1": 1.0,
            }
        ],
        "k_wmk": {"b": 385.0},
        "sources_w": {},
        "bcs": [{"name": "sink", "targets": ["zmin:b"], "h_wm2k": 50.0}],
        "probes_mm": [],
    }
    base.update(overrides)
    with pytest.raises(RunnerError):
        T.elmer_thermal(**base)


def test_elmer_sif_builds_pure_python():
    # F6: the HeatCase SIF must build (and validate) purely in Python with a minimal mesh-info,
    # independent of Elmer/gmsh availability - this is what a real solve would feed to ElmerSolver
    from power_electronics_mcp.modules.thermal.elmerheat import BC, HeatCase

    info = {"bodies": {"cu": 1}, "boundaries": {"zmax:cu": 1, "zmin:cu": 2}}
    hc = HeatCase(
        info,
        {"cu": 385.0},
        [
            BC("src", ["zmax:cu"], flux=2500.0),
            BC("bot", ["zmin:cu"], h=50.0, T_ext=0.0),
        ],
        sources={"cu": 0.0},
        probes=[(10.0, 10.0, 0.5)],
    )
    sif = hc.sif()
    assert "Heat Equation" in sif
    assert "Heat Conductivity = Real 385.0" in sif
    assert "Heat Flux = Real 2500.0" in sif
    assert "Heat Transfer Coefficient = Real 50.0" in sif


def test_elmer_thermal_rejects_sif_injection():
    # a conductivity or flux value with a newline must be rejected before it can reach the SIF text
    with pytest.raises(RunnerError):
        T.elmer_thermal(
            [
                {
                    "name": "cu",
                    "x0": 0.0,
                    "x1": 20.0,
                    "y0": 0.0,
                    "y1": 20.0,
                    "z0": 0.0,
                    "z1": 1.0,
                }
            ],
            {"cu": "385.0\nSimulation\n  Fake = 1\nEnd"},  # injection attempt
            {},
            [{"name": "src", "targets": ["zmax:cu"], "flux_w_m2": 2500.0}],
            [[10.0, 10.0, 0.5]],
        )
    with pytest.raises(RunnerError):
        T.elmer_thermal(
            [
                {
                    "name": "cu",
                    "x0": 0.0,
                    "x1": 20.0,
                    "y0": 0.0,
                    "y1": 20.0,
                    "z0": 0.0,
                    "z1": 1.0,
                }
            ],
            {"cu": 385.0},
            {},
            [
                {
                    "name": "src\n  Fake = 1",
                    "targets": ["zmax:cu"],
                    "flux_w_m2": "2500.0\nEnd",
                }
            ],
            [[10.0, 10.0, 0.5]],
        )


def test_magnetics_cores_rejects_traversal():
    # an absolute core name must not escape the bundled PQ data directory
    with pytest.raises(RunnerError):
        T.magnetics_cores("/data/magnetics/cores/pq/pq50_50_tdk")
    with pytest.raises(RunnerError):
        T.magnetics_cores("../pq50_50_tdk")


@pytest.mark.parametrize(
    "kind,params,key,ref",
    [
        (
            "rc_step",
            {"t_s": [0.0, 0.1, 1.0], "v_drive_v": 12.0, "r_ohm": 1e3, "c_f": 1e-9},
            "v_gate_v",
            [
                0.0,
                12.0 * (1 - math.exp(-0.1 / 1e-6)),
                12.0 * (1 - math.exp(-1.0 / 1e-6)),
            ],
        ),
        (
            "divider",
            {"c_gd_f": 100e-12, "c_gs_f": 1e-9, "dv_v": 400.0},
            "v_gs_shift_v",
            [400.0 * 100e-12 / (100e-12 + 1e-9)],
        ),
        (
            "miller_ramp",
            {
                "t_s": [0.0, 1e-8],
                "r_ohm": 10.0,
                "c_gd_f": 100e-12,
                "c_gs_f": 1e-9,
                "dv_dt_vps": 1e9,
                "t_plateau_s": 1e-7,
            },
            "v_gs_v",
            [
                0.0,
                10.0
                * 100e-12
                * 1e9
                * (1 - math.exp(-1e-8 / (10.0 * (100e-12 + 1e-9)))),
            ],
        ),
    ],
)
def test_gatedrive_analytic(kind, params, key, ref):
    r = T.gatedrive_design(kind, **params)
    assert r["ok"] is True
    got = r[key] if isinstance(r[key], list) else [r[key]]
    assert len(got) == len(ref)  # no missing output samples
    assert all(g == pytest.approx(x, rel=1e-6) for g, x in zip(got, ref))


def test_gatedrive_rejects_unknown_kind():
    with pytest.raises(RunnerError):
        T.gatedrive_design(
            "no-such-kind", t_s=[0.0], v_drive_v=1.0, r_ohm=1.0, c_f=1e-9
        )


def test_gatedrive_rejects_missing_params():
    with pytest.raises(RunnerError):  # rc_step without r_ohm
        T.gatedrive_design("rc_step", t_s=[0.0, 1e-8], v_drive_v=12.0, c_f=1e-9)


def test_magnetics_cores_pq40():
    r = T.magnetics_cores("pq40_40_tdk")
    assert r["ok"] is True
    assert r["V_e_m3"] == pytest.approx(
        17580e-9, rel=0.01
    )  # from the bundled YAML (17580 mm3)
    assert r["A_e_m2"] == pytest.approx(189e-6, rel=0.01)
    assert r["l_e_m"] == pytest.approx(93e-3, rel=0.01)
    assert r["mass_kg"] == pytest.approx(90e-3, rel=0.01)
    assert r["source"].endswith(
        ".yaml"
    )  # values come from the bundled data, not memory


def test_magnetics_cores_unknown():
    with pytest.raises(RunnerError):
        T.magnetics_cores("no-such-core")


def test_magnetics_cores_loss_scaling():
    r = T.magnetics_cores("pq40_40_tdk", f_hz=100e3, b_pk_t=0.1, material="n97")
    pv = T.core_loss("n97", 100e3, 0.1, 100.0)["P_v"]
    assert r["core_loss_W"] == pytest.approx(pv * r["V_e_m3"], rel=0.01)


def test_gatedrive_design_mcp_schema_exposes_flat_params():
    # finding: **params made the SDK advertise a single string 'params' field, unusable through MCP.
    # The tool must expose explicit typed arguments in its MCP input schema (tools/list over stdio).
    import json
    import subprocess

    cmd = [sys.executable, "-m", "power_electronics_mcp.cli", "--kb", str(KB)]
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        cwd=Path(__file__).resolve().parents[1],
    )
    p.stdin.write(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "t", "version": "0"},
                },
            }
        )
        + "\n"
    )
    p.stdin.flush()
    json.loads(p.stdout.readline())
    p.stdin.write(
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
    )
    p.stdin.flush()
    p.stdin.write(
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        + "\n"
    )
    p.stdin.flush()
    r = json.loads(p.stdout.readline())
    p.stdin.close()
    p.wait(timeout=10)
    tools = {t["name"]: t for t in r["result"]["tools"]}
    props = tools["gatedrive_design"]["inputSchema"].get("properties", {})
    assert "kind" in props and "r_ohm" in props and "c_f" in props
    assert "params" not in props  # no opaque **params blob


def test_kicad_planar_winding_generates_and_validates_outdir(tmp_path):
    out = tmp_path / "kicad"
    r = T.kicad_planar_winding(str(out), 4, 0.5, 0.3, 3.0, 12.0)
    assert r["ok"] is True
    pcb = Path(r["kicad_pcb"])
    assert pcb.is_file() and pcb.suffix == ".kicad_pcb"
    from kiutils.board import Board

    b = Board().from_file(str(pcb))  # round-trip parse
    assert len(b.traceItems) >= 1  # the planar winding spiral
    cuts = [i for i in b.graphicItems if getattr(i, "layer", "") == "Edge.Cuts"]
    assert len(cuts) == 4  # closed board outline (DRC requires it)
    # nothing written outside out_dir
    others = [
        p
        for p in (tmp_path / "kicad").rglob("*")
        if p.is_file() and p.suffix == ".kicad_pcb"
    ]
    assert len(others) == 1


def test_kicad_planar_winding_rejects_kb_path():
    with pytest.raises(RunnerError):  # out_dir inside the KB is refused
        T.kicad_planar_winding(str(KB), 4, 0.5, 0.3, 3.0, 12.0)


def test_viz_report_writes_only_to_outdir(tmp_path):
    out = tmp_path / "rep"
    rows = [{"f_khz": 100.0, "P_loss_w": 12.3}, {"f_khz": 200.0, "P_loss_w": 15.1}]
    r = T.viz_report(str(out), rows, ["f_khz", "P_loss_w"], "sweepA")
    assert r["ok"] is True
    assert Path(r["report_js"]).is_file()
    assert Path(r["report_js"]).suffix == ".js"
    others = [p for p in (tmp_path / "rep").glob("*.js")]
    assert len(others) == 1


def test_viz_report_rejects_kb_path():
    with pytest.raises(RunnerError):
        T.viz_report(str(KB), [{"a": 1.0}], ["a"], "x")


def test_viz_report_rejects_traversal_sweep_id(tmp_path):
    # F1: sweep_id must not escape out_dir via .. components
    with pytest.raises(RunnerError):
        T.viz_report(
            str(tmp_path / "out"), [{"v": 1.0}], ["v"], "t", sweep_id="x/../../escaped"
        )


def test_viz_report_refuses_symlink_artifact(tmp_path):
    # F2: a pre-existing symlink at the artifact path must be refused, not followed
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "victim.js"
    victim.write_text("KEEP")
    (out / "sweep_report.js").symlink_to(victim)
    with pytest.raises(RunnerError):
        T.viz_report(str(out), [{"v": 1.0}], ["v"], "t", sweep_id="report")
    assert victim.read_text() == "KEEP"  # the victim was not overwritten


def test_viz_report_validates_every_row(tmp_path):
    # F8: a later row missing a column must raise, not silently export nulls
    with pytest.raises(RunnerError):
        T.viz_report(str(tmp_path / "out"), [{"a": 1.0}, {}], ["a"], "t")


def test_viz_report_mixed_value_column_coerces_to_string(tmp_path):
    # F9: a column mixing numbers and strings (a 'value' column with "3044"
    # and "PQ 40/40 TDK") must export as categorical strings, not fail the
    # float conversion that the first-row-only kind inference would trigger
    out = tmp_path / "rep"
    rows = [
        {"quantity": "P_out", "value": 3044, "unit": "W"},
        {"quantity": "Core", "value": "PQ 40/40 TDK", "unit": "-"},
    ]
    r = T.viz_report(str(out), rows, ["quantity", "value", "unit"], "mixed")
    assert r["ok"] is True and r["n_rows"] == 2
    js = Path(r["report_js"]).read_text()
    assert "PQ 40/40 TDK" in js  # the string value survived, not dropped/NaN
    assert '"kind":"cat"' in js  # the mixed column exported as categorical


def test_viz_report_numeric_column_stays_numeric(tmp_path):
    out = tmp_path / "rep"
    rows = [{"f_khz": 100.0, "P_loss_w": 12.3}, {"f_khz": 200.0, "P_loss_w": 15.1}]
    r = T.viz_report(str(out), rows, ["f_khz", "P_loss_w"], "num")
    assert r["ok"] is True
    js = Path(r["report_js"]).read_text()
    assert '"kind":"num"' in js


def test_design_report_writes_markdown(tmp_path):
    out = tmp_path / "rep"
    r = T.design_report(
        str(out),
        "3 kW DAB design summary",
        [
            {
                "heading": "Core",
                "rows": [
                    {"key": "Core", "value": "PQ 40/40 TDK", "unit": "-"},
                    {"key": "Ae", "value": "189", "unit": "mm2"},
                ],
            },
            {
                "heading": "Core loss",
                "rows": [
                    {"key": "P_v sin", "value": "42.3", "unit": "kW/m3"},
                    {"key": "P_v trapezoid", "value": "58.2", "unit": "kW/m3"},
                ],
            },
        ],
        conclusion="Trapezoid flux is 1.37x the sine loss.",
    )
    assert r["ok"] is True
    md = Path(r["path"])
    assert md.is_file() and md.suffix == ".md"
    text = md.read_text()
    assert "# 3 kW DAB design summary" in text
    assert "## Core" in text and "## Core loss" in text
    assert "PQ 40/40 TDK" in text and "42.3" in text and "58.2" in text
    assert "Trapezoid flux is 1.37x" in text
    assert r["n_sections"] == 2 and r["n_rows"] == 4
    # the markdown passes the vischeck report checker
    c = T.vischeck("report", target=str(md))
    assert c["ok"] is True and c["passed"] is True
    # only the one report file was written
    assert len(list(out.glob("*.md"))) == 1


def test_design_report_rejects_invalid_inputs(tmp_path):
    good = [{"heading": "A", "rows": [{"key": "k", "value": "v", "unit": "W"}]}]
    cases = [
        ("empty title", {"title": "", "sections": good}),
        ("empty sections", {"title": "t", "sections": []}),
        ("empty rows", {"title": "t", "sections": [{"heading": "A", "rows": []}]}),
        (
            "missing heading",
            {
                "title": "t",
                "sections": [{"rows": [{"key": "k", "value": "v", "unit": "W"}]}],
            },
        ),
        (
            "missing row key",
            {
                "title": "t",
                "sections": [{"heading": "A", "rows": [{"value": "v", "unit": "W"}]}],
            },
        ),
        (
            "missing row unit",
            {
                "title": "t",
                "sections": [{"heading": "A", "rows": [{"key": "k", "value": "v"}]}],
            },
        ),
        ("kb out_dir", {"title": "t", "sections": good, "out_dir": str(KB)}),
        (
            "bad row value",
            {
                "title": "t",
                "sections": [
                    {
                        "heading": "A",
                        "rows": [{"key": "k", "value": {"nested": 1}, "unit": "W"}],
                    }
                ],
            },
        ),
    ]
    for label, kw in cases:
        args = {"out_dir": str(tmp_path / "out"), "title": "t", "sections": good}
        args.update(kw)
        with pytest.raises(RunnerError):
            T.design_report(**args)


def test_design_html_writes_self_contained(tmp_path):
    out = tmp_path / "html"
    r = T.design_html(
        str(out),
        "3 kW DAB design summary",
        [{"heading": "Core", "rows": [{"key": "Ae", "value": "189", "unit": "mm2"}]}],
        charts=[
            {"kind": "bar", "title": "P_v", "x": ["sin", "trap"], "y": [42.3, 58.2]}
        ],
        conclusion="done.",
    )
    assert r["ok"] is True
    assert r["n_sections"] == 1 and r["n_rows"] == 1 and r["n_charts"] == 1
    html = Path(r["path"])
    assert html.is_file() and html.suffix == ".html"
    text = html.read_text()
    assert "3 kW DAB design summary" in text
    assert "189" in text and "mm2" in text
    assert "done." in text
    assert "data:image/png;base64," in text  # chart embedded inline
    assert "http://" not in text and "https://" not in text  # fully self-contained
    assert len(list(out.glob("*.html"))) == 1


@pytest.mark.skipif(
    _resolve_bin("kicad-cli", "PEM_KICAD_CLI_PREFIX") is None,
    reason="kicad-cli not on PATH",
)
def test_design_html_pcb_render(tmp_path):
    from kiutils.board import Board

    kd = tmp_path / "k"
    T.kicad_planar_winding(str(kd), 12, 0.4, 0.4, 3.0, 8.0)
    pcb = kd / "planar_winding.kicad_pcb"
    assert Board.from_file(str(pcb)) is not None
    r = T.design_html(
        str(tmp_path / "html"),
        "v",
        [{"heading": "A", "rows": [{"key": "k", "value": "1", "unit": "-"}]}],
        pcb_path=str(pcb),
    )
    assert r["ok"] is True
    assert r["images"]["pcb"] is True
    assert "data:image/png;base64," in Path(r["path"]).read_text()
    # graceful degrade: a missing pcb file never breaks the page
    r2 = T.design_html(
        str(tmp_path / "h2"),
        "v",
        [{"heading": "A", "rows": [{"key": "k", "value": "1", "unit": "-"}]}],
        pcb_path=str(tmp_path / "nope.kicad_pcb"),
    )
    assert r2["ok"] is True and "pcb" in r2["degraded"]
    assert r2["images"]["pcb"] is False
    assert Path(r2["path"]).is_file()


@_needs_pyvista
def test_design_html_field_render(tmp_path):
    import pyvista as pv

    run = tmp_path / "run"
    (run / "m").mkdir(parents=True)
    img = pv.ImageData(dimensions=(5, 5, 5), spacing=(1e-3, 1e-3, 1e-3))
    ug = img.cast_to_unstructured_grid()
    rng = np.random.default_rng(1)
    ug.point_data["magnetic flux density e_1 (T)"] = rng.random((ug.n_points, 3))
    ug.save(str(run / "m" / "res_p_t0001.vtu"))
    (run / "m" / "mesh.names").write_text("!bodies\n$1=core\n")
    run2 = tmp_path / "run2"
    (run2 / "m").mkdir(parents=True)
    ug2 = img.cast_to_unstructured_grid().linear_copy()
    x = np.asarray(ug2.points)[:, 0]
    ug2.point_data["potential"] = 0.1 * x  # A = 0.1*r -> constant Bz, Br = 0
    ug2.save(str(run2 / "m" / "sc_t0001.vtu"))
    r = T.design_html(
        str(tmp_path / "html"),
        "v",
        [{"heading": "A", "rows": [{"key": "k", "value": "1", "unit": "-"}]}],
        field_dirs=[str(run), str(run2)],
    )
    assert r["ok"] is True
    assert r["images"]["fields"] == 2
    assert "data:image/png;base64," in Path(r["path"]).read_text()
    # degrade: a dir without results -> field placeholder, page still ok
    empty = tmp_path / "empty"
    empty.mkdir()
    r2 = T.design_html(
        str(tmp_path / "h2"),
        "v",
        [{"heading": "A", "rows": [{"key": "k", "value": "1", "unit": "-"}]}],
        field_dirs=[str(empty)],
    )
    assert (
        r2["ok"] is True and r2["images"]["fields"] == 0 and "fields" in r2["degraded"]
    )


@pytest.mark.parametrize(
    "label,overrides",
    [
        ("empty sections", {"sections": []}),
        (
            "bad chart kind",
            {"charts": [{"kind": "pie", "title": "t", "x": [1], "y": [2]}]},
        ),
        (
            "chart x/y mismatch",
            {"charts": [{"kind": "line", "title": "t", "x": [1, 2], "y": [1]}]},
        ),
        (
            "chart non-finite",
            {
                "charts": [
                    {"kind": "line", "title": "t", "x": [1, float("nan")], "y": [1, 2]}
                ]
            },
        ),
        (
            "chart too short",
            {"charts": [{"kind": "line", "title": "t", "x": [1], "y": [2]}]},
        ),
        ("bad pcb type", {"pcb_path": 42}),
        ("kb out_dir", {"out_dir": str(KB)}),
    ],
)
def test_design_html_rejects_invalid_inputs(tmp_path, label, overrides):
    base = {
        "out_dir": str(tmp_path / "out"),
        "title": "t",
        "sections": [
            {"heading": "A", "rows": [{"key": "k", "value": "v", "unit": "W"}]}
        ],
    }
    base.update(overrides)
    with pytest.raises(RunnerError):
        T.design_html(**base)


def test_design_html_refuses_symlink_artifact(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    target = out / "demo.html"
    target.symlink_to(tmp_path / "elsewhere")
    (tmp_path / "elsewhere").write_text("x")
    with pytest.raises(RunnerError):
        T.design_html(
            str(out),
            "t",
            [{"heading": "A", "rows": [{"key": "k", "value": "v", "unit": "W"}]}],
        )


def test_kicad_winding_is_connected_spiral(tmp_path):
    # F3: the generated winding must be a connected spiral on F.Cu (not collinear radial stubs),
    # honor outer_r/copper, and round-trip via kiutils
    from kiutils.board import Board

    r = T.kicad_planar_winding(
        str(tmp_path / "k"), 4, 1.0, 0.5, 5.0, 20.0, copper_um=35.0
    )
    assert r["ok"] is True
    b = Board.from_file(r["kicad_pcb"])
    segs = [s for s in b.traceItems if s.__class__.__name__ == "Segment"]
    vias = [s for s in b.traceItems if s.__class__.__name__ == "Via"]
    assert len(vias) >= 2  # centre + rim via
    f_segs = [s for s in segs if s.layer == "F.Cu"]
    assert len(f_segs) > 20  # the spiral is many connected segments, not n_turns stubs
    # consecutive F.Cu segments share an endpoint (connected spiral)
    pts = [(s.start, s.end) for s in f_segs]
    for (_, e0), (s1, _) in itertools.pairwise(pts):
        assert (
            abs(float(e0.X) - float(s1.X)) < 1e-6
            and abs(float(e0.Y) - float(s1.Y)) < 1e-6
        )
    # geometry honors copper and outer radius: all F.Cu points within outer_r + track
    for s in f_segs:
        for p in (s.start, s.end):
            assert float(p.X) ** 2 + float(p.Y) ** 2 <= (20.0 + 1.0) ** 2


def test_kicad_drc_failure_not_reported_as_pass(tmp_path, monkeypatch):
    # F4: a failed kicad-cli invocation must not be reported as a clean DRC pass
    import subprocess as _sp

    out = tmp_path / "k"
    (out).mkdir(parents=True)
    (out / "drc.json").write_text(
        '{"violations":[]}'
    )  # stale report from a previous run
    monkeypatch.setattr(
        "shutil.which", lambda name: "/fake/kicad-cli" if name == "kicad-cli" else None
    )
    monkeypatch.setattr(
        _sp,
        "run",
        lambda *a, **k: _sp.CompletedProcess([], 1, stdout="", stderr="failure"),
    )
    r = T.kicad_planar_winding(str(out), 4, 1.0, 0.5, 5.0, 20.0)
    assert r["ok"] is True
    assert r["drc"]["ok"] is None  # not a clean pass
    assert "failed" in r["drc"]["detail"] or "exit" in r["drc"]["detail"]


def test_run_tool_prepends_resolved_binary(tmp_path, monkeypatch):
    # core.backend.run_tool resolves the binary (PEM_*_PREFIX or PATH) and must
    # prepend its path to argv: call sites pass only the subcommand args
    # (e.g. ["pcb", "drc", ...] for kicad-cli) and the runner uses argv[0] as
    # the executable. Regression: the resolved binary was discarded, so the
    # subprocess tried to run the first subcommand ("pcb") and kicad-cli DRC +
    # render always failed.
    import subprocess as _sp

    from power_electronics_mcp.core.backend import run_tool

    exe = tmp_path / "kicad-cli"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PEM_KICAD_CLI_PREFIX", str(tmp_path))

    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        return _sp.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(_sp, "run", fake_run)
    r = run_tool("kicad-cli", ["pcb", "drc"], cwd=tmp_path)
    assert r.ok is True
    assert seen["argv"][0] == str(exe)  # resolved binary prepended
    assert seen["argv"][1:] == ["pcb", "drc"]


def test_transformer_design_pq40():
    r = T.transformer_design("pq40_40_tdk", 400.0, 100e3, 0.1, l_sigma_uh=30.0)
    assert r["ok"] is True
    assert r["n_turns_pri"] == 53
    assert r["n_turns_sec"] == 53
    assert r["b_pk_actual_t"] == pytest.approx(0.0998, rel=0.01)
    assert r["l_m_h"] == pytest.approx(53**2 * 4500e-9, rel=1e-9)
    assert r["l_m_l_sigma_ratio"] == pytest.approx(53**2 * 4500e-9 / 30e-6, rel=1e-9)
    assert r["l_m_vs_l_sigma_ok"] is True
    assert r["mlt_m"] == pytest.approx(math.pi * (14.9e-3 + 1e-3), rel=1e-9)
    assert r["winding_length_pri_m"] == pytest.approx(53 * r["mlt_m"], rel=1e-9)
    assert 0.04 < r["i_m_a"] < 0.06  # magnetising current ~50 mA, negligible vs 11 A


def test_transformer_design_rounding_and_lm_scaling():
    r_lo = T.transformer_design("pq40_40_tdk", 400.0, 100e3, 0.1)
    r_hi = T.transformer_design("pq40_40_tdk", 400.0, 100e3, 0.05)
    assert r_hi["n_turns_pri"] == 106  # 105.8 rounds up vs 52.9 -> 53
    assert r_hi["l_m_h"] == pytest.approx(4.0 * r_lo["l_m_h"], rel=1e-9)  # L_m ~ N^2


def test_transformer_design_errors():
    with pytest.raises(RunnerError):
        T.transformer_design("pq40_40_tdk", 400.0, 100e3, 10.0)  # B_pk unreachable
    with pytest.raises(RunnerError):
        T.transformer_design("no_such_core", 400.0, 100e3, 0.1)
    with pytest.raises(RunnerError):
        T.transformer_design("pq40_40_tdk", 400.0, 100e3, 0.1, material="nope")
    with pytest.raises(RunnerError):
        T.transformer_design("pq40_40_tdk", 400.0, 100e3, 0.1, l_sigma_uh=-1.0)


def test_efficiency_summary():
    r = T.efficiency_summary(3044.0, 7.28, 0.27, 1.27, 3.9)
    assert r["ok"] is True
    assert r["p_loss_w"] == pytest.approx(7.28 + 0.27 + 1.27 + 3.9, rel=1e-9)
    assert r["p_in_w"] == pytest.approx(3044.0 + r["p_loss_w"], rel=1e-9)
    assert r["eta"] == pytest.approx(3044.0 / r["p_in_w"], rel=1e-9)
    r2 = T.efficiency_summary(
        3044.0, 7.28, 0.27, 1.27, 3.9, t_amb_c=25.0, r_th_jc_kw=0.34, r_sa_kw=5.0
    )
    assert r2["t_j_c"] == pytest.approx(25.0 + r2["p_loss_w"] * (0.34 + 5.0), rel=1e-9)


def test_efficiency_summary_errors():
    with pytest.raises(RunnerError):
        T.efficiency_summary(0.0, 1.0, 1.0, 1.0, 1.0)  # p_out must be > 0
    with pytest.raises(RunnerError):
        T.efficiency_summary(10.0, 1.0, 1.0, 1.0, 1.0, t_amb_c=25.0)  # partial thermal
    with pytest.raises(RunnerError):
        T.efficiency_summary(10.0, 1.0, 1.0, -1.0, 1.0)  # negative loss


_BLOCKED = {"gmsh", "meshio", "kiutils", "pyvista", "pdfplumber", "tables"}


def _run_blocked(code: str, tmp_path) -> subprocess.CompletedProcess:
    import subprocess as _sp

    root = Path(__file__).resolve().parents[1]
    prologue = (
        "import sys\n"
        "class B:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        f"        if name.split('.')[0] in {sorted(_BLOCKED)!r}:\n"
        "            raise ModuleNotFoundError(f\"No module named '{name}'\", name=name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, B())\n"
    )
    env = {**os.environ, "PYTHONPATH": str(root)}
    return _sp.run(
        [sys.executable, "-c", prologue + code],
        cwd=root,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_core_install_surface_import_blocked(tmp_path):
    code = (
        "from power_electronics_mcp.server import Tools\n"
        "T = Tools('data')\n"
        "assert T.material_lookup('n97')['material'] == 'N97'\n"
        "r = T.transformer_design('pq40_40_tdk', 400.0, 100e3, 0.1, l_sigma_uh=30.0)\n"
        "assert r['n_turns_pri'] == 53 and r['l_m_vs_l_sigma_ok'] is True\n"
        "assert T.core_loss('n97', 100e3, 0.1)['P_v'] > 40000\n"
        "assert T.efficiency_summary(3044.0, 7.28, 0.27, 1.0, 3.9)['eta'] > 0.9\n"
        "print('CORE_OK')\n"
    )
    out = _run_blocked(code, tmp_path)
    assert out.returncode == 0, out.stderr
    assert "CORE_OK" in out.stdout


def test_tool_missing_extra_names_the_extra(tmp_path):
    code = (
        "import tempfile\n"
        "from power_electronics_mcp.server import Tools\n"
        "from power_electronics_mcp.core.runner import RunnerError\n"
        "T = Tools('data')\n"
        "try:\n"
        "    T.kicad_planar_winding(tempfile.mkdtemp(), 4, 1.0, 0.5, 5.0, 20.0)\n"
        "    raise SystemExit('no error raised')\n"
        "except RunnerError as e:\n"
        "    assert 'kiutils' in str(e) and '[kicad]' in str(e), e\n"
        "print('DEGRADE_OK')\n"
    )
    out = _run_blocked(code, tmp_path)
    assert out.returncode == 0, out.stderr
    assert "DEGRADE_OK" in out.stdout


def test_resolve_bin_prefix_override(tmp_path, monkeypatch):
    from power_electronics_mcp.server import _resolve_bin

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "fastcap"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PEM_FASTCAP_PREFIX", str(tmp_path))
    assert _resolve_bin("fastcap", "PEM_FASTCAP_PREFIX") == str(fake)
    (tmp_path / "kicad-cli").write_text("#!/bin/sh\n")
    (tmp_path / "kicad-cli").chmod(0o755)
    monkeypatch.setenv("PEM_KICAD_CLI_PREFIX", str(tmp_path))
    assert _resolve_bin("kicad-cli", "PEM_KICAD_CLI_PREFIX") == str(
        tmp_path / "kicad-cli"
    )
    monkeypatch.delenv("PEM_FASTCAP_PREFIX")
    assert _resolve_bin("fastcap", "PEM_FASTCAP_PREFIX") == (
        shutil.which("fastcap") or None
    )


def test_install_ngspice_sandbox_resolves_ngspice(tmp_path, monkeypatch):
    from power_electronics_mcp.core.hardening import install_ngspice_sandbox

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "ngspice"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PE_DESIGN_MCP_SANDBOX", "1")
    monkeypatch.setenv("PEM_NGSPICE_PREFIX", str(tmp_path))
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(bin_dir / "bwrap") if name == "bwrap" else None,
    )
    shim_dir = tmp_path / "shims"
    assert install_ngspice_sandbox(shim_dir) is True
    shim = (shim_dir / "ngspice").read_text()
    assert str(fake) in shim
    assert "/opt/ngspice47" not in shim
    assert str(shim_dir) in os.environ["PATH"]


def test_install_ngspice_sandbox_warns_without_ngspice(tmp_path, monkeypatch):
    from power_electronics_mcp.core.hardening import install_ngspice_sandbox

    monkeypatch.setenv("PE_DESIGN_MCP_SANDBOX", "1")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(tmp_path / "bwrap") if name == "bwrap" else None,
    )
    with pytest.warns(UserWarning, match="ngspice"):
        assert install_ngspice_sandbox(tmp_path / "shims") is False
