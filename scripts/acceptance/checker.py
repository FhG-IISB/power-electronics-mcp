"""Acceptance checker: run the v2 scenario headless, parse the opencode NDJSON stream,
and verify the LLM called every expected pe-design-mcp tool with in-bounds args and
reported the correct numbers.

Usage: python scripts/acceptance/checker.py [--check-fixture]
Exit 0 = all expected calls present, args in tolerance, reported numbers match the known answers.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
from pathlib import Path

TOOLS_NS = 'tools["pe-design-mcp"]'
CALL_RE = re.compile(
    r"(?:tools\[\"pe-design-mcp\"\]|[\w$]+)\s*\.\s*(\w+)\s*\(\s*(\{.*?\})\s*\)",
    re.DOTALL,
)
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")

TOOL_NAMES = {
    "core_loss",
    "material_lookup",
    "dab_operating_point",
    "dab_phi_solve",
    "heatsink_sizing",
    "switch_loss",
    "litz_winding_loss",
    "rac_ladder",
    "thermal_zth",
    "ngspice_dab_sps",
}


def js_obj_to_dict(s: str) -> dict:
    """Parse a JS object literal (unquoted keys) into a Python dict.
    Bare-identifier values (variables) become their name as a string so the rest of the
    object still parses; scalar members (numbers, strings, booleans) come through as values."""
    s = re.sub(r"([{,]\s*)([A-Za-z_$][\w$]*)\s*:", r'\1"\2":', s)
    s = re.sub(r":\s*([A-Za-z_$][\w$]*)\s*([,}])", r':"\1"\2', s)
    try:
        v = ast.literal_eval(s)
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"cannot parse JS object literal: {s!r}: {e}") from e
    return v


def extract_numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in NUMBER_RE.findall(text)]


def _in_bounds(val, spec):
    if isinstance(spec, dict) and "lo" in spec and "hi" in spec:
        return float(val) >= spec["lo"] and float(val) <= spec["hi"]
    return True


def parse_stream(ndjson: str):
    """Return (calls, final_text). Calls come from direct MCP tool_use events and
    from pe-design-mcp invocations inside execute blocks (aliased `t`)."""
    calls: list[dict] = []
    text_parts: list[str] = []
    for line in ndjson.splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d.get("type") == "text":
            txt = d.get("part", {}).get("text", "")
            if txt:
                text_parts.append(txt)
            continue
        if d.get("type") != "tool_use":
            continue
        part = d.get("part", {})
        state = part.get("state", {})
        tool = part.get("tool")
        if tool == "execute":
            code = state.get("input", {}).get("code", "")
            if TOOLS_NS not in code:
                continue
            for cm in CALL_RE.finditer(code):
                name, obj = cm.group(1), cm.group(2)
                if name not in TOOL_NAMES:
                    continue
                try:
                    args = js_obj_to_dict(obj)
                except ValueError:
                    args = {}
                calls.append({"name": name, "args": args})
        elif tool in TOOL_NAMES:
            calls.append({"name": tool, "args": state.get("input", {})})
    return calls, "\n".join(text_parts)


def parse_ndjson(path: Path):
    return parse_stream(path.read_text(encoding="utf-8"))


def _text_contains(text: str, lo: float, hi: float) -> bool:
    for n in extract_numbers(text):
        if lo <= n <= hi:
            return True
        if (
            0.0 < n <= 100.0 and lo <= n / 100.0 <= hi
        ):  # percent-form (fit errors reported as "0.080 %")
            return True
    return False


def run_check(expectations: list[dict], calls: list[dict], final_text: str):
    report: list[str] = []
    code = 0
    for exp in expectations:
        tool = exp["tool"]
        matches = [c for c in calls if c["name"] == tool]
        if not matches:
            report.append(f"FAIL {tool}: tool not called")
            code = 1
            continue
        args_ok = True
        for key, spec in exp.get("args", {}).items():
            vals = [c["args"].get(key) for c in matches]
            if spec == "any":
                if not any(v is not None for v in vals):
                    report.append(f"FAIL {tool}: arg {key} missing")
                    args_ok = False
                continue
            if not any(_in_bounds(v, spec) for v in vals if v is not None):
                report.append(f"FAIL {tool}: arg {key} out of bounds {spec}")
                args_ok = False
                code = 1
        for key, spec in exp.get("expect", {}).items():
            if isinstance(spec, dict) and "lo" in spec and "hi" in spec:
                if not _text_contains(final_text, spec["lo"], spec["hi"]):
                    report.append(
                        f"FAIL {tool}: reported {key} not in [{spec['lo']}, {spec['hi']}]"
                    )
                    code = 1
            elif isinstance(spec, str) and spec not in final_text:
                report.append(f"FAIL {tool}: reported {key} missing string {spec!r}")
                code = 1
        if args_ok and not any(f"FAIL {tool}" in r for r in report):
            report.append(f"PASS {tool}")
    return report, code


def _live_run(scenario: Path, timeout: int = 900):
    cmd = [
        "opencode",
        "run",
        "--auto",
        "--format",
        "json",
        scenario.read_text(encoding="utf-8"),
    ]
    r = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(Path(__file__).resolve().parents[2]),
        env=dict(os.environ),
        check=False,
    )
    return r.stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="checker", description=__doc__)
    ap.add_argument(
        "--expectations",
        type=Path,
        default=Path(__file__).resolve().parent / "expectations.json",
    )
    ap.add_argument(
        "--scenario", type=Path, default=Path(__file__).resolve().parent / "scenario.md"
    )
    ap.add_argument(
        "--check-fixture",
        action="store_true",
        help="check the recorded fixture instead of a live run",
    )
    ap.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).resolve().parent / "runs" / "fixture.ndjson",
    )
    args = ap.parse_args(argv)

    exp = json.loads(args.expectations.read_text(encoding="utf-8"))
    if args.check_fixture:
        ndjson = args.fixture.read_text(encoding="utf-8")
    else:
        ndjson = _live_run(args.scenario)
        (args.fixture.parent / "latest.ndjson").write_text(ndjson, encoding="utf-8")
    calls, text = parse_stream(ndjson)
    report, code = run_check(exp, calls, text)
    print("\n".join(report))
    print(f"exit={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
