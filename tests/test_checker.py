"""Unit tests for the acceptance NDJSON parser and arg/text matchers.

Fixture: scripts/acceptance/runs/fixture.ndjson (one real headless opencode run of
scripts/acceptance/scenario.md against the local pe-design-mcp server).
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


def test_parse_extracts_execute_calls():
    calls, _ = checker.parse_ndjson(FIXTURE)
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


def test_parse_extracts_final_text():
    _, text = checker.parse_ndjson(FIXTURE)
    assert "42,312" in text or "42312" in text
    assert "0.458" in text  # P_wdg reported


def test_js_obj_to_dict():
    assert checker.js_obj_to_dict(
        '{ v1_v:400, n:1, l_uh:30e-6, f_hz:100e3, waveform:"sin" }'
    ) == {"v1_v": 400.0, "n": 1, "l_uh": 3e-05, "f_hz": 100000.0, "waveform": "sin"}


def test_extract_numbers():
    nums = checker.extract_numbers("P_v = 42,312 W/m³, fit 0.080 %, R=1.000 K/W")
    assert 42312.0 in nums
    assert 0.08 in nums


def test_check_missing_call_fails(tmp_path):
    exp = [
        {
            "tool": "heatsink_sizing",
            "args": {},
            "expect": {"T_base_C": {"lo": 40, "hi": 60}},
        }
    ]
    calls, text = checker.parse_ndjson(FIXTURE)
    report, code = checker.run_check(exp, calls, text)
    assert code != 0
    assert any("missing" in r.lower() or "heatsink_sizing" in r for r in report)


def test_check_out_of_tolerance_arg_fails(tmp_path):
    exp = [
        {
            "tool": "dab_phi_solve",
            "args": {"p_target_w": {"lo": 9999, "hi": 10000}},
            "expect": {},
        }
    ]
    calls, text = checker.parse_ndjson(FIXTURE)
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
    calls, text = checker.parse_ndjson(FIXTURE)
    report, code = checker.run_check(exp, calls, text)
    assert code == 0, "\n".join(report)


def test_parse_direct_namespace_form():
    # the live run used tools["pe-design-mcp"].name(...) directly, not the aliased t.name(...)
    stream = (
        '{"type":"tool_use","part":{"tool":"execute","state":{"input":{"code":'
        '"const r = await tools[\\"pe-design-mcp\\"].core_loss({ material:\\"n97\\", f_hz:100e3, '
        'b_pk_t:0.1, t_c:100, waveform:\\"sin\\" });\\nreturn JSON.stringify(r);"}}}}'
    )
    calls, _ = checker.parse_stream(stream)
    assert len(calls) == 1
    assert calls[0]["name"] == "core_loss"
    assert calls[0]["args"]["f_hz"] == pytest.approx(100000.0)
