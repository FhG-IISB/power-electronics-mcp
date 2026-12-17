"""Uniform verification protocols (spec §1.4).

record(...) writes verification/<tool>_<test>.md and updates
verification/SUMMARY.md (table, one row per tool_test, idempotent).
The tolerance is fixed by the caller BEFORE the run and only checked here.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path

VDIR = Path(os.environ.get("LEPY_VERIF_DIR", Path.cwd() / "verification"))
SUMMARY_JSON = VDIR / "summary.json"


def rel_dev(value: float, ref: float) -> float:
    return (value - ref) / ref


def record(
    tool: str,
    test: str,
    *,
    reference: str,
    tolerance: str,
    quantities: list[dict],
    passed: bool | None = None,
    plot: str | None = None,
    notes: str = "",
    setup: str = "",
) -> bool:
    """quantities: [{name, value, ref, unit, tol_rel}] (tol_rel as a fraction, e.g. 0.03).

    passed=None → automatic from |relative deviation| <= tol_rel of all quantities.
    """
    rows = []
    ok_all = True
    for q in quantities:
        dev = rel_dev(q["value"], q["ref"]) if q["ref"] != 0 else q["value"] - q["ref"]
        ok = abs(dev) <= q["tol_rel"]
        ok_all &= ok
        rows.append(
            (q["name"], q["value"], q["ref"], q.get("unit", ""), dev, q["tol_rel"], ok)
        )
    if passed is None:
        passed = ok_all
    name = f"{tool}_{test}"
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    md = [
        f"# Verification {tool} · {test}",
        "",
        f"**Date:** {now}  ",
        f"**Result:** {'PASSED' if passed else 'FAILED'}",
        "",
        "## Reference",
        reference,
        "",
        "## Tolerance (fixed before the run)",
        tolerance,
        "",
    ]
    if setup:
        md += ["## Setup", setup, ""]
    md += [
        "## Result",
        "",
        "| Quantity | Value | Reference | Unit | Rel. dev. | Tolerance | ok |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, v, r, u, d, t, ok in rows:
        md.append(
            f"| {n} | {v:.6g} | {r:.6g} | {u} | {d * 100:+.3f} % | ±{t * 100:.3g} % | {'✔' if ok else '✘'} |"
        )
    if plot:
        md += ["", "## Plot", f"![{name}]({os.path.relpath(plot, VDIR)})"]
    if notes:
        md += ["", "## Notes", notes]
    (VDIR / f"{name}.md").write_text("\n".join(md) + "\n")

    data = json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}
    worst = max((abs(r[4]) for r in rows), default=0.0)
    data[name] = {
        "tool": tool,
        "test": test,
        "passed": bool(passed),
        "date": now,
        "worst_dev_pct": round(worst * 100, 4),
        "tol": tolerance.splitlines()[0][:80],
        "file": f"{name}.md",
    }
    SUMMARY_JSON.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    write_summary(data)
    return bool(passed)


def write_summary(data: dict | None = None) -> None:
    if data is None:
        data = json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}
    npass = sum(v["passed"] for v in data.values())
    lines = [
        "# Verification – Overview",
        "",
        f"As of: {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} · {npass}/{len(data)} passed",
        "",
        "| Tool | Test | Result | max. dev. | Tolerance | Protocol |",
        "|---|---|---|---|---|---|",
    ]
    for k in sorted(data):
        v = data[k]
        lines.append(
            f"| {v['tool']} | {v['test']} | {'✔ passed' if v['passed'] else '✘ FAILED'} | "
            f"{v['worst_dev_pct']:.3g} % | {v['tol']} | [{v['file']}]({v['file']}) |"
        )
    extra = VDIR / "SUMMARY_notes.md"
    if extra.exists():
        lines += ["", extra.read_text()]
    (VDIR / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def plot_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.grid": True,
            "figure.dpi": 110,
            "savefig.bbox": "tight",
            "lines.linewidth": 2,
        }
    )
    return plt
