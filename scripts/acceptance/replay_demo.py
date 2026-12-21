"""Run the recorded demo tool sequence deterministically - NO opencode/LLM needed.

The demo scenarios (knowledge/demo_dab/*.md) are prompts for an LLM, but every
tool call is a deterministic power-electronics-mcp function. This runner replays
the exact tool sequence recorded in a fixture (.ndjson) directly against the
local Tools instance and WRITES the demo artifacts (report.md, demo.html, the
KiCad PCB, the LE-Atlas bundle, ...) into a scratch dir - the same deliverables
an agent run would produce, without any model.

  python scripts/acceptance/replay_demo.py \
      --fixture knowledge/demo_dab/runs/design_fixture.ndjson

Scratch: recorded out_dir/run_dir paths (/tmp/scratch/...) are remapped to a
fresh dir - $PE_MCP_RUNS_DIR/replay/<fixture-name>/ by default, else
knowledge/demo_dab/runs/replay/<fixture-name>/.

Usage notes:
  - solver-backed tools (elmer/fasthenry/fastcap/ngspice/kicad) degrade with a
    clear error when the binary is missing - the replay is still meaningful for
    everything else, and each call's result (incl. ok=False + error) is logged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def load_dotenv(root: Path) -> None:
    """Load <.env> from root into the environment (opencode does this for MCP
    servers; a plain python run must do it itself). Existing env vars win."""
    dotenv = root / ".env"
    if not dotenv.is_file():
        return
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if key and key not in os.environ:
            os.environ[key] = val


from power_electronics_mcp.server import Tools


def extract_calls(fixture: Path) -> list[tuple[str, dict]]:
    """Ordered (tool_name, input) for every power-electronics-mcp.* call."""
    out: list[tuple[str, dict]] = []
    for line in fixture.read_text(encoding="utf-8").splitlines():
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
            name = str(tc.get("tool", ""))
            if name.startswith("power-electronics-mcp."):
                out.append(
                    (
                        name.removeprefix("power-electronics-mcp."),
                        tc.get("input", {}) or {},
                    )
                )
    return out


def remap(inp: dict, scratch: Path, assets: Path) -> dict:
    """Point recorded /tmp/scratch out_dirs at the fresh scratch dir, fix stale
    recorded asset paths (curve.svg) to the real knowledge assets, and normalize
    a few legacy key names the old recorded fixture used (x/y/q -> xc/yc; q is
    not a source param). These are recording-schema fixes, not tool changes."""
    out = dict(inp)
    if "out_dir" in out:
        out["out_dir"] = str(scratch / Path(out["out_dir"]).name)
    if "run_dir" in out:
        out["run_dir"] = str(scratch / Path(out["run_dir"]).name)
    if "svg_path" in out and not Path(out["svg_path"]).is_file():
        candidate = assets / Path(out["svg_path"]).name
        if candidate.is_file():
            out["svg_path"] = str(candidate)
    if "sources" in out and isinstance(out["sources"], list):
        for s in out["sources"]:
            if isinstance(s, dict):
                for legacy, modern in (("x", "xc"), ("y", "yc")):
                    if legacy in s and modern not in s:
                        s[modern] = s.pop(legacy)
                s.pop("q", None)
    for key in ("boxes", "layers", "placed_parts"):
        if key in out and isinstance(out[key], list):
            for entry in out[key]:
                if isinstance(entry, dict):
                    for legacy, modern in (("x", "xc"), ("y", "yc")):
                        if legacy in entry and modern not in entry:
                            entry[modern] = entry.pop(legacy)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="replay_demo", description=__doc__)
    ap.add_argument(
        "--fixture",
        type=Path,
        default=Path("knowledge/demo_dab/runs/design_fixture.ndjson"),
    )
    ap.add_argument(
        "--scratch",
        type=Path,
        default=None,
        help="artifact dir (default: $PE_MCP_RUNS_DIR/replay/<fixture>/ else knowledge/demo_dab/runs/replay/<fixture>/",
    )
    ap.add_argument("--kb", type=Path, default=Path("data"))
    args = ap.parse_args(argv)

    fixture = args.fixture.resolve()
    calls = extract_calls(fixture)
    if not calls:
        print(f"no power-electronics-mcp tool calls in {fixture}")
        return 2

    load_dotenv(Path.cwd())  # honor PE_MCP_RUNS_DIR from .env (and PEM_*)
    runs_dir = Path(os.environ.get("PE_MCP_RUNS_DIR") or "").expanduser()
    scratch = (
        args.scratch
        or Path(runs_dir if runs_dir else Path(fixture).parents[1] / "runs")
        / "replay"
        / fixture.stem
    )
    assets = Path(fixture).parents[1] / "assets"
    scratch.mkdir(parents=True, exist_ok=True)

    t = Tools(args.kb)
    print(f"replaying {len(calls)} tool calls -> scratch {scratch}\n")
    n_pass = n_fail = 0
    for i, (name, raw) in enumerate(calls, 1):
        inp = remap(raw, scratch, assets)
        try:
            fn = getattr(t, name)
            res = fn(**inp)
        except Exception as e:  # noqa: BLE001 - log everything, keep going
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        ok = (
            res.get("ok", res.get("passed", res is not None))
            if isinstance(res, dict)
            else bool(res)
        )
        if ok:
            n_pass += 1
            status = "PASS"
        else:
            n_fail += 1
            status = "FAIL"
        print(f"{i:2d}. {status} {name}")
        if not ok and isinstance(res, dict) and "error" in res:
            print(f"      {str(res['error'])[:160]}")

    # summary json
    (scratch / "replay_summary.json").write_text(
        json.dumps(
            {
                "fixture": str(fixture),
                "calls": len(calls),
                "pass": n_pass,
                "fail": n_fail,
                "scratch": str(scratch),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nartifacts in: {scratch}")
    for p in sorted(scratch.rglob("*")):
        if p.is_file():
            print(f"  - {p.relative_to(scratch)}  ({p.stat().st_size} B)")
    print(f"\n{n_pass} passed, {n_fail} degraded/failed")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
