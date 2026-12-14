"""Unit tests for the acceptance NDJSON parser and arg/text matchers.

Fixture: scripts/acceptance/runs/fixture.ndjson (a real headless opencode run of
scripts/acceptance/scenario.md against the local pe-design-mcp server, committed).
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "acceptance"))
import checker

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "acceptance"
    / "runs"
    / "fixture.ndjson"
)
KB = "/user_data/coelho/LE-Workbench/le-kb"


def test_parse_extracts_executed_calls():
    calls, _ = checker.parse_stream(FIXTURE.read_text(), KB)
    names = {c["name"] for c in calls}
    assert {
        "dab_phi_solve",
        "core_loss",
        "litz_winding_loss",
        "rac_ladder",
        "thermal_zth",
        "ngspice_dab_sps",
    } <= names
    phi = next(c for c in calls if c["name"] == "dab_phi_solve")
    assert phi["args"]["p_target_w"] == pytest.approx(3000.0)
    assert phi["result"]["phi_rad"] == pytest.approx(0.40586, rel=0.01)


def test_parse_extracts_final_text():
    _, text = checker.parse_stream(FIXTURE.read_text(), KB)
    assert checker._num_in(
        text, 41000, 43500
    )  # N97 sine core loss (W/m3 or kW/m3 form)
    assert "P_wdg" in text  # winding loss reported


def test_dead_branch_call_not_counted():
    # a call inside an unreachable branch is never in metadata.toolCalls
    stream = (
        '{"type":"tool_use","part":{"tool":"execute","state":{"metadata":{"metadata":'
        '{"toolCalls":[{"tool":"pe-design-mcp.dab_phi_solve","status":"completed",'
        '"input":{"v1_v":400,"v2_v":400,"n":1,"l_uh":30,"f_hz":100000,"p_target_w":3000}}]}}}}}'
    )
    calls, _ = checker.parse_stream(stream, KB)
    assert len(calls) == 1
    assert calls[0]["name"] == "dab_phi_solve"


def test_failed_call_status_excluded():
    stream = (
        '{"type":"tool_use","part":{"tool":"execute","state":{"metadata":{"metadata":'
        '{"toolCalls":[{"tool":"pe-design-mcp.core_loss","status":"error",'
        '"input":{"material":"n97","f_hz":100000,"b_pk_t":0.1}}]}}}}}'
    )
    calls, _ = checker.parse_stream(stream, KB)
    assert calls == []


def test_in_bounds_literal_and_match():
    assert checker._in_bounds("N97", {"match": "n97"}) is True
    assert checker._in_bounds("n98", {"match": "n97"}) is False
    assert checker._in_bounds("sin", {"match": "sin"}) is True
    assert checker._in_bounds("trapezoid", {"match": "sin"}) is False
    assert checker._in_bounds(400.0, {"lo": 380, "hi": 420}) is True
    assert checker._in_bounds("3c97", "n97") is False  # literal equality, not True


def test_num_in_percent_form():
    assert checker._num_in("fit_max_rel_err = 0.080 %", 0, 0.011) is True
    assert (
        checker._num_in("fit_max_rel_err = 1.0", 0, 0.011) is False
    )  # no % -> raw 1.0
    assert checker._num_in("P_v = 42,312 W/m3", 41000, 43500) is True


def test_num_in_table_header_unit_scale():
    # a unit scale declared only in a table header still counts for bare value
    # cells ("42.31" with "P_v [kW/m3]" in the text -> 42310)
    text = "| # | Waveform | P_v [kW/m3] |\n| 3 | sin | **42.31** |\n| 4 | trap | **58.16** |"
    assert checker._num_in(text, 41500, 43100) is True
    assert checker._num_in(text, 56000, 60000) is True
    # without the declared scale the bare number is out of range
    assert checker._num_in("P_v = 42.31", 41500, 43100) is False


def test_num_in_scientific_with_times():
    # "4.231×10⁴ W/m3" - scientific-with-times is parsed as 42310
    text = "P_v = **4.231×10⁴ W/m³** and **5.816×10⁴ W/m³**"
    assert checker._num_in(text, 41500, 43100) is True
    assert checker._num_in(text, 56000, 60000) is True
    assert 4.231e4 in checker.extract_numbers(
        text
    ) and 5.816e4 in checker.extract_numbers(text)


def test_call_matches_complete_spec():
    call = {"args": {"material": "N97", "waveform": "sin", "f_hz": 100000}}
    exp_good = {
        "args": {
            "material": {"match": "n97"},
            "waveform": {"match": "sin"},
            "f_hz": {"lo": 90000, "hi": 110000},
        }
    }
    exp_bad_waveform = {
        "args": {
            "material": {"match": "n97"},
            "waveform": {"match": "trapezoid"},  # mismatched literal
        }
    }
    assert checker._call_matches(exp_good, call) is True
    assert checker._call_matches(exp_bad_waveform, call) is False


def test_check_missing_call_fails():
    exp = [
        {
            "tool": "heatsink_sizing",
            "args": {},
            "expect": {"T_base_C": {"lo": 40, "hi": 60}},
        }
    ]
    calls, text = checker.parse_stream(FIXTURE.read_text(), KB)
    report, code = checker.run_check(exp, calls, text)
    assert code != 0
    assert any("heatsink_sizing" in r for r in report)


def test_check_out_of_tolerance_arg_fails():
    exp = [
        {
            "tool": "dab_phi_solve",
            "args": {"p_target_w": {"lo": 9999, "hi": 10000}},
            "expect": {},
        }
    ]
    calls, text = checker.parse_stream(FIXTURE.read_text(), KB)
    _, code = checker.run_check(exp, calls, text)
    assert code != 0


def test_check_passes_on_known_answers():
    exp = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "acceptance"
            / "expectations.json"
        ).read_text()
    )
    import os
    import shutil

    if shutil.which("ElmerSolver") is None and not os.environ.get("LEPY_ELMER_PREFIX"):
        exp = [e for e in exp if e["tool"] != "elmer_magnetics"]
    calls, text = checker.parse_stream(FIXTURE.read_text(), KB)
    report, code = checker.run_check(exp, calls, text)
    assert code == 0, "\n".join(report)


def test_get_path_nested():
    r = {
        "band": {"q50": 20.99},
        "events": [{"cls": "zvs"}, {"cls": "hard"}],
        "T": {"n1": 30.0},
    }
    assert checker._get_path(r, "band.q50") == 20.99
    assert checker._get_path(r, "events.0.cls") == "zvs"
    assert checker._get_path(r, "events.1.cls") == "hard"
    assert checker._get_path(r, "T.n1") == 30.0
    assert checker._get_path(r, "band.q99") is None
    assert checker._get_path(r, "events.5.cls") is None
    assert checker._get_path(r, "ok") is None


def test_nested_expect_in_run_check():
    exp = [
        {
            "tool": "thermal_uncertainty",
            "args": {"model": {"match": "x + 10*y"}},
            "expect": {"band.q50": {"lo": 15, "hi": 25}},
        }
    ]
    calls = [
        {
            "name": "thermal_uncertainty",
            "args": {"model": "x + 10*y", "n": 2000, "seed": 1},
            "result": {
                "ok": True,
                "band": {"q5": 11.96, "q50": 20.99, "q95": 29.99},
                "tornado": [
                    {"name": "y", "out_at_lo": 10.0, "out_at_hi": 30.0, "swing": 20.0}
                ],
            },
        }
    ]
    report, code = checker.run_check(exp, calls, "q50 = 20.99")
    assert code == 0, "\n".join(report)
    exp_bad = [
        {
            "tool": "thermal_uncertainty",
            "args": {"model": {"match": "x + 10*y"}},
            "expect": {"band.q50": {"lo": 100, "hi": 200}},
        }
    ]
    _, code_bad = checker.run_check(exp_bad, calls, "q50 = 20.99")
    assert code_bad != 0
