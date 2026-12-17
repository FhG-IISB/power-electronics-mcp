"""External-tool registry: ONE place that knows the solvers, their binaries,
their prefix env vars, their python-module deps, and how to run them guarded.

This consolidates the duplicated detection that used to live in fields.py
preflight checks, scripts/check_env.py, hardening.py and the ngspice recipe:
every external program is declared here as a ToolSpec, availability() reports
what is missing, and run_tool() is the canonical spawn path (it reuses
core.runner's guarded subprocess and picks up the bwrap sandbox shim simply
because hardening prepends the sandbox dir to PATH at server start).

The physics itself stays out of this module: backends (domains/*/backends/*)
decide WHAT to compute; core.backend decides HOW a process is run.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from power_electronics_mcp.core.results import MissingTool, ToolFailed, ToolTimeout
from power_electronics_mcp.core.runner import Result, RunnerError, _resolve_bin, run


@dataclass(frozen=True)
class ToolSpec:
    name: str
    binaries: tuple[str, ...]
    prefix_env: str | None
    default_timeout: float = 3600.0
    sandbox: bool = False  # hardened via bwrap shim on PATH (see core.hardening)
    guarded: bool = False  # power_electronics_mcp.modules.common.sysguard pause-on-overload when running
    deps: tuple[str, ...] = ()  # python modules needed before the run (gmsh, meshio...)


REGISTRY: dict[str, ToolSpec] = {
    "elmer": ToolSpec("elmer", ("ElmerSolver",), "PEM_ELMER_PREFIX", guarded=True),
    "elmer_grid": ToolSpec("elmer_grid", ("ElmerGrid",), "PEM_ELMER_PREFIX", 600.0),
    "ngspice": ToolSpec("ngspice", ("ngspice",), "PEM_NGSPICE_PREFIX", sandbox=True),
    "fasthenry": ToolSpec("fasthenry", ("fasthenry",), "PEM_FASTHENRY_PREFIX"),
    "fastcap": ToolSpec("fastcap", ("fastcap",), "PEM_FASTCAP_PREFIX"),
    "kicad-cli": ToolSpec("kicad-cli", ("kicad-cli",), "PEM_KICAD_CLI_PREFIX", 600.0),
    "firefox": ToolSpec("firefox", ("firefox",), None, 120.0),
}


def resolve(spec: ToolSpec | str) -> str | None:
    """Path of the first resolvable binary of a spec, else None (prefix env must
    not be re-checked by callers - this is the single source of truth)."""
    spec = REGISTRY[spec] if isinstance(spec, str) else spec
    for b in spec.binaries:
        p = _resolve_bin(b, spec.prefix_env)
        if p:
            return p
    return None


def missing_python_modules(deps: tuple[str, ...]) -> list[str]:
    return [d for d in deps if importlib.util.find_spec(d) is None]


def availability(spec: ToolSpec | str) -> dict[str, Any]:
    """Availability report in the result-dict convention: {"ok": bool, "bin",
    "missing_modules": [...], "detail": human sentence}. Never raises."""
    spec = REGISTRY[spec] if isinstance(spec, str) else spec
    bin_path = resolve(spec)
    missing = missing_python_modules(spec.deps)
    detail: list[str] = []
    if bin_path is None:
        env_hint = (
            f" (set {spec.prefix_env} or put {spec.binaries[0]} on PATH)"
            if spec.prefix_env
            else ""
        )
        detail.append(f"{spec.name} is not installed{env_hint}")
    if missing:
        detail.append(f"missing python modules: {', '.join(missing)}")
    return {
        "ok": not detail,
        "bin": bin_path,
        "missing_modules": missing,
        "detail": "; ".join(detail) if detail else "ready",
    }


def run_tool(
    spec: ToolSpec | str,
    argv: list[str],
    *,
    cwd: Path,
    timeout: float | None = None,
    env_extra: dict[str, str] | None = None,
) -> Result:
    """Run an external tool from the registry with the core guards. Raises the
    typed SolverError hierarchy instead of returning ad-hoc dicts; physics
    backends catch and map them via core.results.report_error."""
    spec = REGISTRY[spec] if isinstance(spec, str) else spec
    bin_path = resolve(spec)
    if bin_path is None:
        raise MissingTool(
            f"{spec.name} is not installed"
            + (
                f" (set {spec.prefix_env} or put the binary on PATH)"
                if spec.prefix_env
                else ""
            )
        )
    # argv[0] is the resolved binary; the call sites pass the subcommand args
    # without it (e.g. ["pcb", "render", ...]), so prepend bin_path here.
    full_argv = [bin_path, *argv]
    try:
        return run(
            full_argv,
            cwd=cwd,
            timeout=timeout or spec.default_timeout,
            env_extra=env_extra,
        )
    except RunnerError as e:
        msg = str(e)
        diag: dict[str, Any] = {"argv": argv, "tool": spec.name}
        if msg.startswith("timeout after"):
            raise ToolTimeout(msg, diagnostics=diag) from e
        raise ToolFailed(msg, diagnostics=diag) from e
