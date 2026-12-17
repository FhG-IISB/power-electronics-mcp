"""Shared result schema for tools and solver backends (core convention).

Every MCP tool returns a dict with at least {"ok": bool}. Failures carry
"error" (a human sentence); "diagnostics" may add machine-readable detail
(log tails, exit codes, resolved paths). Backends raise the typed SolverError
hierarchy below; the MCP wrapper layer (domains/*/tools.py) maps an exception
to the dict convention via report_error().
"""

from __future__ import annotations

from typing import Any


def ok(**extra: Any) -> dict[str, Any]:
    """Success dict: {"ok": True, **extra}."""
    return {"ok": True, **extra}


def error(msg: str, **extra: Any) -> dict[str, Any]:
    """Failure dict: {"ok": False, "error": msg, **extra}."""
    return {"ok": False, "error": msg, **extra}


def report_error(e: BaseException) -> dict[str, Any]:
    """Map a raised exception (SolverError hierarchy or anything caught) to the
    dict convention, preferring the typed message and keeping any diagnostics."""
    if isinstance(e, SolverError) and e.diagnostics:
        return error(str(e), diagnostics=e.diagnostics)
    return error(str(e))


class SolverError(RuntimeError):
    """Base for solver/process failures. diagnostics is a dict for report_error."""

    def __init__(self, message: str, *, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics


class MissingTool(SolverError):
    """Required external binary or python module is not installed."""


class ToolTimeout(SolverError):
    """The external process exceeded its timeout."""


class ToolFailed(SolverError):
    """The external process ran but failed (nonzero exit, unreadable output)."""


class ConvergenceError(SolverError):
    """The solver ran but did not converge (Elmer 'did not converge', SIF errors...)."""


class PhysicsError(SolverError):
    """The solver converged but the physics gate failed (energy, core coherence...)."""


class SandboxError(SolverError):
    """The tool is configured to run sandboxed but the sandbox could not be set up."""
