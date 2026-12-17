"""Acceptance checker: run the v2 scenario headless, parse the opencode NDJSON stream,
and verify the LLM called every expected power-electronics-mcp tool with in-bounds args, that
the tools' actual results match the known answers, and that the model reported those
values in its final answer.

Source of truth for calls: the executed `metadata.metadata.toolCalls` records in each
`execute` tool_use event (real executed MCP calls with actual args - no source-code
scanning, no dead branches). Results are computed by replaying the recorded args through
the local `Tools` instance (deterministic ground truth).

Usage: python scripts/acceptance/checker.py [--check-fixture]
Exit 0 = every expected call present, args in tolerance, replayed results match the
known answers, and the model's final text reports each expected number.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")
PCT_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?\s*%")
_SCI_RE = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)\s*[×x·]\s*10\s*(?:[eE]\s*)?([+-]?[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+|[+-]?\d+)"
)
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_POW_TOKEN_RE = re.compile(r"[×x·]\s*10\s*([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+|[+-]?\d+)")

# Derive from the Tools methods (the @tool wrappers call t.<name>) so the
# list can never drift again - it silently dropped new tools, hiding real
# acceptance failures (2026-12: elmer_magnetics was called but filtered out).
from power_electronics_mcp.server import Tools as _Tools

TOOL_NAMES = {
    n
    for n in dir(_Tools)
    if not n.startswith("_") and callable(getattr(_Tools, n, None))
}


def extract_numbers(text: str) -> list[float]:
    out = [float(n.replace(",", "")) for n in NUMBER_RE.findall(text)]
    # "4.231×10⁴" / "7.21·10^-3" scientific-with-times forms
    for m in _SCI_RE.finditer(text):
        mant = float(m.group(1).replace(",", ""))
        exp = int(m.group(2).translate(_SUP))
        out.append(mant * 10.0**exp)
    # split-cell scientific ("1.851 | ×10⁻⁴" - mantissa and power in separate
    # table cells): scale the nearest preceding number on the same line
    for m in _POW_TOKEN_RE.finditer(text):
        if m.start() > 0 and text[m.start() - 1] in "0123456789.,":
            continue  # adjacent mantissa, already handled by _SCI_RE
        line = text[text.rfind("\n", 0, m.start()) + 1 : m.start()]
        nums = list(NUMBER_RE.finditer(line))
        if nums:
            mant = float(nums[-1].group(0).replace(",", ""))
            exp = int(m.group(1).translate(_SUP))
            out.append(mant * 10.0**exp)
    return out


_UNIT_PREFIX = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "M": 1e6,
}
_NUM_UNIT_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*([pnumµkM]?)\s*[A-Za-zΩµ°/³]+")


def _num_in(text: str, lo: float, hi: float) -> bool:
    for n in extract_numbers(text):
        if lo <= n <= hi:
            return True
    for m in PCT_RE.finditer(text):  # percent-form numbers ("0.080 %") mean /100
        n = float(m.group(0).replace(",", "").replace("%", "").strip()) / 100.0
        if lo <= n <= hi:
            return True
    for m in _NUM_UNIT_RE.finditer(
        text
    ):  # human units with SI prefix ("7.75 µΩ" -> 7.75e-6)
        n = float(m.group(1).replace(",", ""))
        scale = _UNIT_PREFIX.get(m.group(2), 1.0)
        if lo <= n * scale <= hi:
            return True
    # a unit scale declared elsewhere in the text (e.g. a table header "P_v
    # [kW/m3]" with bare value cells) counts: 42.31 with a k-scale present is
    # 42310. Soft check - the hard bound is the replayed tool result.
    _UNIT_SYM = re.compile(r"[pnumµkM](?:W|Ω|Hz|Ohm|H|A|V|F|s|m|K|T|Pa)\b")
    scales = {_UNIT_PREFIX[m[:1]] for m in _UNIT_SYM.findall(text)}
    for n in extract_numbers(text):
        for s in scales:
            if lo <= n * s <= hi:
                return True
    return False


def _in_bounds(val, spec) -> bool:
    """True when val satisfies the expectation spec (dict lo/hi, dict match, or literal).
    List values (e.g. Cauer Cc_JperK) pass when any element is in bounds."""
    if isinstance(spec, dict) and "lo" in spec and "hi" in spec:
        vals = val if isinstance(val, list) else [val]
        for v in vals:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if spec["lo"] <= f <= spec["hi"]:
                return True
        return False
    if isinstance(spec, dict) and "match" in spec:
        return str(val).lower() == str(spec["match"]).lower()
    if isinstance(spec, bool):
        return bool(val) == spec
    return str(val) == str(spec)


def _call_matches(exp: dict, call: dict) -> bool:
    """One call must satisfy the COMPLETE argument spec (literal equality included)."""
    for key, spec in exp.get("args", {}).items():
        if key not in call.get("args", {}):
            return False
        val = call["args"][key]
        if spec == "any":
            if val is None or (isinstance(val, (list, dict)) and not val):
                return False
        elif not _in_bounds(val, spec):
            return False
    return True


def _walk_paths(node):
    """Recursively collect absolute-path strings from a tool-call input tree."""
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk_paths(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_paths(v)
    elif isinstance(node, str) and node.startswith("/"):
        yield node


def _prep_fixture_files(raw: str, kb: Path) -> None:
    """Materialize the fixture's recorded file writes before replay.

    The live agent creates prep files (curve.svg, report.md, ...) with its own
    write tool; the fixture records those writes with their content. Replay
    re-runs the power-electronics-mcp tools, which need those files - so re-create any
    recorded write whose path a recorded tool call references, and that is not
    inside the KB. Writes only when missing; never touches the KB."""
    referenced = set()
    kb_res = kb.resolve()
    for line in raw.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") != "tool_use":
            continue
        st = d.get("part", {}).get("state", {}) or {}
        calls = (st.get("metadata") or {}).get("metadata", {}).get(
            "toolCalls", []
        ) or []
        for tc in calls:
            if not str(tc.get("tool", "")).startswith("power-electronics-mcp."):
                continue
            referenced.update(_walk_paths(tc.get("input", {})))
    if not referenced:
        return
    for line in raw.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        p = d.get("part", {}) or {}
        if p.get("type") != "tool" or p.get("tool") != "write":
            continue
        st = p.get("state", {}) or {}
        if st.get("status") != "completed":
            continue
        inp = st.get("input", {}) or {}
        path, content = inp.get("path"), inp.get("content")
        if not isinstance(path, str) or not isinstance(content, str):
            continue
        dst = Path(path).resolve()
        if dst.is_relative_to(kb_res) or str(dst) not in referenced:
            continue
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
    assets = Path(__file__).resolve().parents[2] / "knowledge" / "demo_dab" / "assets"
    for p in sorted(referenced):
        if p.startswith(str(kb_res)):
            continue
        dst = Path(p)
        if not dst.exists() and (assets / dst.name).is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(assets / dst.name, dst)


def _minify_fixture(raw: str) -> str:
    """Strip everything replay does not need: keep the assistant text, the
    power-electronics-mcp tool calls, and the file writes that feed a tool call (the
    prep step materialises those). Drops shell commands, KB reads, embedded
    tool-catalog dumps and any other session noise, so a committed fixture
    carries no internal content."""
    referenced: set[str] = set()
    for line in raw.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") != "tool_use":
            continue
        st = d.get("part", {}).get("state", {}) or {}
        calls = (st.get("metadata") or {}).get("metadata", {}).get(
            "toolCalls", []
        ) or []
        for tc in calls:
            if str(tc.get("tool", "")).startswith("power-electronics-mcp."):
                referenced.update(_walk_paths(tc.get("input", {})))
    out: list[str] = []
    for line in raw.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "text":
            txt = d.get("part", {}).get("text", "")
            if txt:
                out.append(json.dumps({"type": "text", "part": {"text": txt}}))
            continue
        if d.get("type") != "tool_use":
            continue
        p = d.get("part", {}) or {}
        if p.get("type") == "tool" and p.get("tool") == "write":
            inp = (p.get("state", {}) or {}).get("input", {}) or {}
            path = inp.get("path")
            if isinstance(path, str) and path in referenced:
                out.append(
                    json.dumps(
                        {
                            "type": "tool_use",
                            "part": {
                                "type": "tool",
                                "tool": "write",
                                "state": {
                                    "status": "completed",
                                    "input": {
                                        "path": path,
                                        "content": inp.get("content"),
                                    },
                                },
                            },
                        }
                    )
                )
            continue
        st = p.get("state", {}) or {}
        calls = (st.get("metadata") or {}).get("metadata", {}).get(
            "toolCalls", []
        ) or []
        keep = [
            tc
            for tc in calls
            if str(tc.get("tool", "")).startswith("power-electronics-mcp.")
            and tc.get("status") == "completed"
        ]
        if keep:
            out.append(
                json.dumps(
                    {
                        "type": "tool_use",
                        "part": {
                            "state": {"metadata": {"metadata": {"toolCalls": keep}}}
                        },
                    }
                )
            )
    return "\n".join(out) + "\n"


def parse_stream(ndjson: str, kb: Path):
    """Return (replays, final_text). replays = list of executed call dicts with
    'result' replayed from Tools for each recorded toolCalls entry."""
    from power_electronics_mcp.server import Tools

    tools = Tools(kb)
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
        state = d.get("part", {}).get("state", {})
        md = state.get("metadata") or {}
        for tc in md.get("metadata", {}).get("toolCalls", []):
            tool = tc.get("tool", "")
            if not tool.startswith("power-electronics-mcp."):
                continue
            name = tool.split(".", 1)[1]
            if name not in TOOL_NAMES or tc.get("status") != "completed":
                continue
            args = tc.get("input", {})
            method = getattr(tools, name, None)
            if method is None:
                continue
            try:
                result = method(**args)
            except Exception as e:  # noqa: BLE001 - replay must capture any tool failure
                result = {"ok": False, "error": str(e)}
            calls.append({"name": name, "args": args, "result": result})
    return calls, "\n".join(text_parts)


def _get_path(result: dict, path: str):
    """Resolve a dotted expectation key (e.g. 'band.q50', 'events.0.cls') through
    nested dicts and lists; None when any segment is missing. A '*' segment
    collects every scalar leaf below it into a list (e.g. 'C_farad.*' -> all
    matrix elements, whatever the port names)."""
    node = result
    for seg in path.split("."):
        if seg == "*":
            leaves: list = []

            def _collect(n, leaves):
                if isinstance(n, dict):
                    for v in n.values():
                        _collect(v, leaves)
                elif isinstance(n, list):
                    for v in n:
                        _collect(v, leaves)
                else:
                    leaves.append(n)

            _collect(node, leaves)
            return leaves if leaves else None
        if isinstance(node, dict) and seg in node:
            node = node[seg]
        elif isinstance(node, list) and seg.lstrip("-").isdigit():
            i = int(seg)
            if -len(node) <= i < len(node):
                node = node[i]
            else:
                return None
        else:
            return None
    return node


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
        if not any(_call_matches(exp, c) for c in matches):
            report.append(
                f"FAIL {tool}: no call satisfies the full argument spec {exp.get('args')}"
            )
            code = 1
            continue
        ok_matches = [
            c
            for c in matches
            if _call_matches(exp, c) and c["result"].get("ok") is not False
        ]

        def _passes(call: dict, exp=exp) -> bool:
            for key, spec in exp.get("expect", {}).items():
                val = _get_path(call["result"], key)
                if val is None and key not in call["result"]:
                    return False
                if not _in_bounds(val, spec):
                    return False
            return True

        # the model iterates while getting a call right (wrong units, wrong
        # schema, ...): prefer the first attempt whose result actually
        # satisfies the expectations over the first attempt in the stream
        call = next((c for c in ok_matches if _passes(c)), None)
        if call is None:
            call = (ok_matches or [c for c in matches if _call_matches(exp, c)])[0]
        for key, spec in exp.get("expect", {}).items():
            val = _get_path(call["result"], key)
            if val is None and key not in call["result"]:
                report.append(f"FAIL {tool}: result missing key {key}")
                code = 1
                continue
            if not _in_bounds(val, spec):
                report.append(f"FAIL {tool}: result {key}={val} outside {spec}")
                code = 1
                continue
            if isinstance(spec, dict) and "lo" in spec and "hi" in spec:
                if not _num_in(final_text, spec["lo"], spec["hi"]):
                    report.append(
                        f"FAIL {tool}: model did not report {key} in [{spec['lo']}, {spec['hi']}]"
                    )
                    code = 1
            elif isinstance(spec, str) and spec not in final_text:
                report.append(f"FAIL {tool}: model did not report string {spec!r}")
                code = 1
        if not any(f"FAIL {tool}" in r for r in report):
            report.append(f"PASS {tool}")
    return report, code


def _live_run(scenario: Path, timeout: int = 1800):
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
    return r


def main(argv: list[str] | None = None) -> int:
    # Where live runs and fixtures land: $PE_MCP_RUNS_DIR overrides the default
    # knowledge/demo_dab/runs/ directory (e.g. set it in .env for the demo).
    runs_dir = (
        Path(os.environ["PE_MCP_RUNS_DIR"]).expanduser()
        if os.environ.get("PE_MCP_RUNS_DIR")
        else None
    )
    default_fixture = (
        runs_dir / "design_fixture.ndjson"
        if runs_dir is not None
        else Path(__file__).resolve().parents[2]
        / "knowledge"
        / "demo_dab"
        / "runs"
        / "design_fixture.ndjson"
    )
    ap = argparse.ArgumentParser(prog="checker", description=__doc__)
    ap.add_argument(
        "--kb",
        type=Path,
        default=Path(
            os.environ.get("PEM_DATA", Path(__file__).resolve().parents[2] / "data")
        ),
    )
    ap.add_argument(
        "--expectations",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "knowledge"
        / "demo_dab"
        / "design_expectations.json",
    )
    ap.add_argument(
        "--scenario",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "knowledge"
        / "demo_dab"
        / "design.md",
    )
    ap.add_argument(
        "--check-fixture",
        action="store_true",
        help="check the recorded fixture instead of a live run",
    )
    ap.add_argument(
        "--fixture",
        type=Path,
        default=default_fixture,
        help=(
            "recorded fixture (default: $PE_MCP_RUNS_DIR/design_fixture.ndjson "
            "when set, else knowledge/demo_dab/runs/design_fixture.ndjson)"
        ),
    )
    args = ap.parse_args(argv)

    exp = json.loads(args.expectations.read_text(encoding="utf-8"))
    if args.check_fixture:
        ndjson = args.fixture.read_text(encoding="utf-8")
        _prep_fixture_files(ndjson, args.kb)
    else:
        r = _live_run(args.scenario)
        if r.returncode != 0:
            print(f"FAIL: opencode run exited {r.returncode}:\n{r.stderr[-800:]}")
            return 1
        ndjson = r.stdout
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        (args.fixture.parent / "latest.ndjson").write_text(ndjson, encoding="utf-8")

    calls, text = parse_stream(ndjson, args.kb)
    if not calls:
        print("FAIL: no power-electronics-mcp tool calls found in the stream")
        return 1
    report, code = run_check(exp, calls, text)
    print("\n".join(report))
    print(f"exit={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
