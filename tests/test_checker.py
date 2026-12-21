"""Unit tests for the acceptance NDJSON parser and arg/text matchers.

Fixture: knowledge/demo_dab/runs/design_fixture.ndjson (a real headless opencode run of
knowledge/demo_dab/design.md against the local power-electronics-mcp server, recorded
and promoted via scripts/acceptance/promote_fixture.py). The fixture-dependent tests
skip when it has not been committed yet.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "acceptance"))
import checker

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "knowledge"
    / "demo_dab"
    / "runs"
    / "design_fixture.ndjson"
)
KB = Path(os.environ.get("PEM_DATA", Path(__file__).resolve().parents[1] / "data"))

# The fixture is a recorded live run, not reproducible in CI; skip rather than crash
# when it is absent (record one and promote it to un-skip).
_needs_fixture = pytest.mark.skipif(
    not FIXTURE.exists(),
    reason="knowledge/demo_dab/runs/design_fixture.ndjson not committed yet - "
    "record an opencode run of design.md and promote it with promote_fixture.py",
)

_CACHE: tuple | None = None


def _parsed():
    global _CACHE
    if _CACHE is None:
        _CACHE = checker.parse_stream(FIXTURE.read_text(), KB)
    return _CACHE


@_needs_fixture
def test_parse_extracts_executed_calls():
    calls, _ = _parsed()
    names = {c["name"] for c in calls}
    assert {
        "dab_phi_solve",
        "core_loss",
        "litz_winding_loss",
        "rac_ladder",
        "thermal_zth",
        "dab_operating_point",
    } <= names
    phi = next(c for c in calls if c["name"] == "dab_phi_solve")
    assert phi["args"]["p_target_w"] == pytest.approx(3000.0)
    assert phi["result"]["phi_rad"] == pytest.approx(0.40586, rel=0.01)


@_needs_fixture
def test_parse_extracts_final_text():
    _, text = _parsed()
    assert checker._num_in(
        text, 41000, 43500
    )  # N97 sine core loss (W/m3 or kW/m3 form)
    assert "trapezoid" in text  # the sine-vs-trapezoid comparison reported


def test_dead_branch_call_not_counted():
    # a call inside an unreachable branch is never in metadata.toolCalls
    stream = (
        '{"type":"tool_use","part":{"tool":"execute","state":{"metadata":{"metadata":'
        '{"toolCalls":[{"tool":"power-electronics-mcp.dab_phi_solve","status":"completed",'
        '"input":{"v1_v":400,"v2_v":400,"n":1,"l_uh":30,"f_hz":100000,"p_target_w":3000}}]}}}}}'
    )
    calls, _ = checker.parse_stream(stream, KB)
    assert len(calls) == 1
    assert calls[0]["name"] == "dab_phi_solve"


def test_failed_call_status_excluded():
    stream = (
        '{"type":"tool_use","part":{"tool":"execute","state":{"metadata":{"metadata":'
        '{"toolCalls":[{"tool":"power-electronics-mcp.core_loss","status":"error",'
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


@_needs_fixture
def test_check_missing_call_fails():
    exp = [
        {
            "tool": "heatsink_sizing",
            "args": {},
            "expect": {"T_base_C": {"lo": 40, "hi": 60}},
        }
    ]
    calls, text = _parsed()
    report, code = checker.run_check(exp, calls, text)
    assert code != 0
    assert any("heatsink_sizing" in r for r in report)


@_needs_fixture
def test_check_out_of_tolerance_arg_fails():
    exp = [
        {
            "tool": "dab_phi_solve",
            "args": {"p_target_w": {"lo": 9999, "hi": 10000}},
            "expect": {},
        }
    ]
    calls, text = _parsed()
    _, code = checker.run_check(exp, calls, text)
    assert code != 0


@_needs_fixture
def test_check_passes_on_known_answers():
    exp = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "knowledge"
            / "demo_dab"
            / "design_expectations.json"
        ).read_text()
    )
    calls, text = _parsed()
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


def test_prep_fixture_files_materializes_referenced_writes(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    target = tmp_path / "scratch" / "curve.svg"
    write_entry = {
        "type": "tool_use",
        "part": {
            "type": "tool",
            "tool": "write",
            "state": {
                "status": "completed",
                "input": {"path": str(target), "content": "<svg/>"},
            },
        },
    }
    tool_entry = {
        "type": "tool_use",
        "part": {
            "state": {
                "metadata": {
                    "metadata": {
                        "toolCalls": [
                            {
                                "tool": "power-electronics-mcp.datasheet_curves",
                                "status": "completed",
                                "input": {"svg_path": str(target)},
                            }
                        ]
                    }
                }
            }
        },
    }
    stream = "\n".join(json.dumps(e) for e in (write_entry, tool_entry)) + "\n"
    checker._prep_fixture_files(stream, kb)
    assert target.read_text() == "<svg/>"


def test_minify_fixture_keeps_calls_text_and_feed_writes():
    svg = str(
        Path(__file__).resolve().parents[1]
        / "knowledge"
        / "demo_dab"
        / "assets"
        / "curve.svg"
    )
    write = {
        "type": "tool_use",
        "part": {
            "type": "tool",
            "tool": "write",
            "state": {
                "status": "completed",
                "input": {"path": svg, "content": "<svg/>"},
            },
        },
    }
    ds = {
        "type": "tool_use",
        "part": {
            "state": {
                "metadata": {
                    "metadata": {
                        "toolCalls": [
                            {
                                "tool": "power-electronics-mcp.datasheet_curves",
                                "status": "completed",
                                "input": {"svg_path": svg},
                            },
                            {
                                "tool": "shell",
                                "status": "completed",
                                "input": {"command": "ls /secret"},
                            },
                        ]
                    }
                }
            }
        },
    }
    stray = {
        "type": "tool_use",
        "part": {
            "state": {
                "metadata": {
                    "metadata": {
                        "toolCalls": [
                            {
                                "tool": "shell",
                                "status": "completed",
                                "input": {"command": "cat /etc/passwd"},
                            },
                        ]
                    }
                }
            }
        },
    }
    text = {"type": "text", "part": {"text": "final answer: 42"}}
    raw = "\n".join(json.dumps(e) for e in (write, ds, stray, text)) + "\n"
    mini = checker._minify_fixture(raw)
    assert "ls /secret" not in mini and "cat /etc/passwd" not in mini
    assert "final answer: 42" in mini
    assert "datasheet_curves" in mini
    assert svg in mini  # the write that feeds a tool call is kept
    calls, text_out = checker.parse_stream(mini, KB)
    assert [c["name"] for c in calls] == ["datasheet_curves"]
    assert "42" in text_out


def test_prep_fixture_files_skips_unreferenced_and_kb_writes(tmp_path):
    kb = tmp_path / "kb"
    (kb / "components").mkdir(parents=True)
    kb_file = kb / "components" / "note.md"
    stray = tmp_path / "stray.txt"
    write = lambda p: {
        "type": "tool_use",
        "part": {
            "type": "tool",
            "tool": "write",
            "state": {"status": "completed", "input": {"path": str(p), "content": "x"}},
        },
    }
    stream = "\n".join(json.dumps(write(p)) for p in (stray, kb_file)) + "\n"
    checker._prep_fixture_files(stream, kb)
    assert not stray.exists()
    assert not kb_file.exists()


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


def test_extract_split_cell_scientific():
    # mantissa and ×10 power in separate table cells + superscript minus
    text = "| 3 | R (peec) | 1.851 | ×10⁻⁴ Ω |"
    nums = checker.extract_numbers(text)
    assert any(abs(n - 1.851e-4) < 1e-9 for n in nums)
    # adjacent superscript-minus form still parses once
    nums2 = checker.extract_numbers("P_v = 4.231×10⁴ W/m³")
    assert nums2.count(42310.0) == 1


def test_get_path_wildcard_flattens_leaves():
    r = {
        "C_farad": {
            "pa": {"pa": 1.3e-12, "pb": -1.1e-12},
            "pb": {"pa": -1.1e-12, "pb": 1.3e-12},
        }
    }
    leaves = checker._get_path(r, "C_farad.*")
    assert 1.3e-12 in leaves and -1.1e-12 in leaves
    assert checker._get_path({"a": 1}, "missing.*") is None
    assert checker._get_path({}, "x.*") is None


def test_run_check_prefers_result_passing_attempt():
    # the model iterated: first attempt wrong units (garbage), second correct
    exp = [
        {
            "tool": "thermal_grid",
            "args": {"flux": "any"},
            "expect": {"mean": {"lo": 0.78, "hi": 0.9}, "converged": True},
        }
    ]
    calls = [
        {
            "name": "thermal_grid",
            "args": {"flux": [{"q": 1}]},
            "result": {"ok": True, "mean": 556132.0, "converged": True},
        },
        {
            "name": "thermal_grid",
            "args": {"flux": [{"q": 1}]},
            "result": {"ok": True, "mean": 0.847, "converged": True},
        },
    ]
    report, code = checker.run_check(exp, calls, "mean 0.847")
    assert code == 0, "\n".join(report)
    # all attempts wrong -> the failure is reported against the first attempt
    calls_bad = [
        dict(c, result={"ok": True, "mean": 1.0, "converged": True}) for c in calls
    ]
    _, code_bad = checker.run_check(exp, calls_bad, "1.0")
    assert code_bad != 0
