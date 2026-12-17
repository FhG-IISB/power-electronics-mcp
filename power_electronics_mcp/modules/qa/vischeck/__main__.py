"""CLI of power_electronics_mcp.modules.qa.vischeck — every command prints findings as text and exits 1 on errors.
  python -m power_electronics_mcp.modules.qa.vischeck run <script.py> [args…]   run a figure script; every savefig is checked (stamps written), summary at the end
  python -m power_electronics_mcp.modules.qa.vischeck stamp <file>…             stamp status of outputs (valid / stale / fail / missing)
  python -m power_electronics_mcp.modules.qa.vischeck rules                     list rule IDs, levels, meaning
(report / geom / atlas / sheet sub-commands are added by their modules.)
"""

import argparse
import runpy
import sys
from pathlib import Path


def _run(script, args):
    from . import fig as vf

    vf.install()
    vf._COLLECT = []
    old = sys.argv
    sys.argv = [script] + list(args)
    sys.path.insert(0, str(Path(script).resolve().parent))
    rc = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except (
        Exception
    ):  # the script itself failed: still report the figures checked so far
        import traceback

        traceback.print_exc()
        rc = 2
        print(
            "vischeck run: script raised (exit 2) — figures saved before the error are reported below"
        )
    finally:
        sys.argv = old
        vf.uninstall()
    reps = vf._COLLECT or []
    vf._COLLECT = None
    nfail = sum(r.result == "fail" for r in reps)
    nwarn = sum(r.result == "warn" for r in reps)
    print(
        f"vischeck run: {len(reps)} figure(s) checked — {nfail} fail, {nwarn} warn, {len(reps) - nfail - nwarn} pass"
    )
    for r in reps:
        if r.result != "pass":
            print(f"  {r.result.upper():4s} {r.target}: {', '.join(r.ids())}")
    return 1 if nfail else rc


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m power_electronics_mcp.modules.qa.vischeck",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("stamp")
    p.add_argument("files", nargs="+")
    sub.add_parser("rules")
    _extend(sub)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return _run(a.script, a.args)
    if a.cmd == "stamp":
        from .core import read_stamp

        bad = 0
        for f in a.files:
            st, d = read_stamp(f)
            bad += st != "valid"
            print(
                f"{st:8s} {f}"
                + (f"  ({d['tool']} {d['result']}, {d.get('time', '')})" if d else "")
            )
        return 1 if bad else 0
    if a.cmd == "rules":
        from .rules import RULES

        for k, (lv, txt) in RULES.items():
            print(f"{k:20s} {lv:5s} {txt}")
        return 0
    return a.func(a)


def _extend(sub):
    for mod in ("report", "geom", "atlas", "sheet"):
        try:
            m = __import__(
                f"power_electronics_mcp.modules.qa.vischeck.{mod}", fromlist=["add_cli"]
            )
        except ImportError:
            continue
        if hasattr(m, "add_cli"):
            m.add_cli(sub)


if __name__ == "__main__":
    sys.exit(main())
