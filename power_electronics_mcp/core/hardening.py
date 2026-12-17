"""Process-level hardening: memory rlimit and optional ngspice sandbox (bwrap)."""

from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path

from power_electronics_mcp.core.runner import RunnerError, _resolve_bin

SANDBOX_ENV = "PE_DESIGN_MCP_SANDBOX"


def apply_mem_limit(gb: float | None) -> float | None:
    """Set the soft RLIMIT_AS (address space) to gb gigabytes; return the applied GB or None.

    Rejects caps below the current peak usage (ru_maxrss) and caps above an existing finite
    hard limit (which is preserved, never raised - a non-root process cannot raise it). The
    soft cap is inherited by child processes (e.g. the ngspice subprocess) - the operator's cap
    must cover both. Non-POSIX (no resource module) or gb None/0: disabled, returns None.
    """
    if not gb:
        return None
    try:
        import resource
    except ImportError:
        return None
    soft = int(gb * 1e9)
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # KiB -> bytes
    if soft < usage:
        raise RunnerError(
            f"memory cap {gb} GB ({soft} B) is below the current peak usage ({usage} B)"
        )
    cur_soft, cur_hard = resource.getrlimit(resource.RLIMIT_AS)
    del cur_soft  # only the hard limit matters for the raise-check below
    if cur_hard != resource.RLIM_INFINITY and soft > cur_hard:
        raise RunnerError(
            f"memory cap {gb} GB ({soft} B) exceeds the existing hard limit ({cur_hard} B)"
        )
    resource.setrlimit(resource.RLIMIT_AS, (soft, cur_hard))
    return float(gb)


def install_ngspice_sandbox(prefix: Path) -> bool:
    """When PE_DESIGN_MCP_SANDBOX=1, write a bwrap shim for ngspice into prefix and prepend it
    to PATH. Returns True when the sandbox is active. When enabled but bwrap is missing, warns
    and returns False (degrade, never fail); when disabled, leaves PATH untouched."""
    if os.environ.get(SANDBOX_ENV) != "1":
        return False
    if shutil.which("bwrap") is None:
        warnings.warn(
            "PE_DESIGN_MCP_SANDBOX=1 but bwrap is not on PATH - running ngspice unsandboxed",
            stacklevel=2,
        )
        return False
    ngspice = _resolve_bin("ngspice", "LEPY_NGSPICE_PREFIX")
    if ngspice is None:
        warnings.warn(
            "PE_DESIGN_MCP_SANDBOX=1 but ngspice is not installed (set LEPY_NGSPICE_PREFIX "
            "or put ngspice on PATH) - running ngspice unsandboxed",
            stacklevel=2,
        )
        return False
    prefix.mkdir(parents=True, exist_ok=True)
    shim = prefix / "ngspice"
    shim.write_text(
        "#!/bin/sh\n"
        "d=$(pwd)\n"
        f'exec bwrap --ro-bind / / --tmpfs /tmp --bind "$d" "$d" '
        f'--dev /dev --proc /proc --chdir "$d" {ngspice} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    os.environ["PATH"] = str(prefix) + os.pathsep + os.environ.get("PATH", "")
    return True
