"""MCP server exposing the verified power-electronics-mcp tool library.

Every tool is a fixed power-electronics-mcp entry point with validated data
parameters only: no script path, no shell string, no freeform code. The server
resolves the data root (`--data` / PEM_DATA, legacy PEM_KB) and the knowledge
root (`--kb` / PEM_KNOWLEDGE) and returns structured results inline. Tools can
optionally run on a remote endpoint instead of locally via `run_on="server"`.
"""

from __future__ import annotations

import functools as _ft
import inspect as _inspect
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from power_electronics_mcp.core._base import (
    _missing_extra_message,
    _patch_signal_for_worker_threads,
)
from power_electronics_mcp.core.audit import AuditLog
from power_electronics_mcp.core.hardening import install_ngspice_sandbox
from power_electronics_mcp.core.runner import _resolve_bin
from power_electronics_mcp.engine.circuit.tools import TOOLS as CIRCUIT_TOOLS
from power_electronics_mcp.engine.circuit.tools import CircuitTools
from power_electronics_mcp.engine.delivery.tools import TOOLS as DELIVERY_TOOLS
from power_electronics_mcp.engine.delivery.tools import DeliveryTools
from power_electronics_mcp.engine.layout.tools import TOOLS as LAYOUT_TOOLS
from power_electronics_mcp.engine.layout.tools import LayoutTools
from power_electronics_mcp.engine.magnetics.tools import TOOLS as MAGNETICS_TOOLS
from power_electronics_mcp.engine.magnetics.tools import MagneticsTools
from power_electronics_mcp.engine.spice.tools import TOOLS as SPICE_TOOLS
from power_electronics_mcp.engine.spice.tools import SpiceTools
from power_electronics_mcp.engine.thermal.tools import TOOLS as THERMAL_TOOLS
from power_electronics_mcp.engine.thermal.tools import ThermalTools
from power_electronics_mcp.modules.circuit.tools import DAB_TOOLS, DabTools
from power_electronics_mcp.tool_descriptions import TOOL_DESCRIPTIONS

__all__ = ["Tools", "_resolve_bin", "build_server", "serve"]

ALL_TOOLS = (
    MAGNETICS_TOOLS
    + CIRCUIT_TOOLS
    + THERMAL_TOOLS
    + LAYOUT_TOOLS
    + DELIVERY_TOOLS
    + SPICE_TOOLS
    + DAB_TOOLS
)


@dataclass
class Tools(
    MagneticsTools,
    CircuitTools,
    ThermalTools,
    LayoutTools,
    DeliveryTools,
    SpiceTools,
    DabTools,
):
    # data root (materials/cores/semis) - historically the "kb" argument.
    kb: Path
    audit: AuditLog | None = None
    # knowledge root (demo orchestration + recipes); None -> <data>/../knowledge.
    knowledge: Path | None = None
    # optional remote endpoint for run_on="server" calls.
    remote: Any | None = None

    def __post_init__(self):
        self.kb = Path(self.kb).resolve()
        os.environ["PEM_DATA"] = str(self.kb)
        os.environ["PEM_KB"] = str(self.kb)
        if self.audit is None:
            self.audit = AuditLog(None)
        if self.knowledge is not None:
            self.knowledge = Path(self.knowledge).resolve()
        else:
            from power_electronics_mcp.modules.common import paths

            self.knowledge = paths.knowledge_root()
        os.environ["PEM_KNOWLEDGE"] = str(self.knowledge)
        if self.remote is None:
            from power_electronics_mcp.remote import RemoteRunner

            self.remote = RemoteRunner.from_env()
        install_ngspice_sandbox(Path(__file__).resolve().parent / "sandbox")
        _patch_signal_for_worker_threads()


def _register_tool(server: Any, t: Tools, wrapper: Any) -> None:
    bound = _ft.partial(wrapper, t)

    @_ft.wraps(wrapper)
    def wrapped(*a, _bound=bound, _name=wrapper.__name__, **k):
        run_on = str(
            k.pop("run_on", None) or os.environ.get("PEM_RUN_DEFAULT") or "local"
        )
        if run_on != "local":
            remote = getattr(t, "remote", None)
            if remote is None:
                return {
                    "ok": False,
                    "error": (
                        "run_on='server' but no server is configured "
                        "(set --server-url / PEM_SERVER_URL)"
                    ),
                }
            return remote.run(_name, k)
        try:
            return _bound(*a, **k)
        except ImportError as e:
            return {"ok": False, "error": _missing_extra_message(_name, e)}

    # Expose run_on in the MCP schema: the bound signature (no 'self') plus the
    # execution-location parameter. The explicit dict[str, Any] return
    # annotation keeps the SDK's structured-output contract the tools had before
    # (result dict arrives as structured_content, not wrapped in {"result": ...}).
    _base = _inspect.signature(bound)
    _run_on = _inspect.Parameter(
        "run_on",
        _inspect.Parameter.POSITIONAL_OR_KEYWORD,
        default="local",
        annotation=Literal["local", "server"],
    )
    wrapped.__signature__ = _base.replace(
        parameters=[*_base.parameters.values(), _run_on],
        return_annotation=dict[str, Any],
    )

    # The MCP surface description comes from the canonical registry (one place):
    # tool_descriptions.py. The wrapper docstring stays as code doc.
    if wrapper.__name__ in TOOL_DESCRIPTIONS:
        wrapped.__doc__ = TOOL_DESCRIPTIONS[wrapper.__name__]
    wrapped.__wrapped__ = bound
    server.add_tool(wrapped)


def build_server(
    kb: Path,
    audit: AuditLog | None = None,
    knowledge: Path | None = None,
    remote: Any | None = None,
) -> Any:
    try:
        from mcp.server.mcpserver import MCPServer as ServerClass
    except ImportError:
        from mcp.server.fastmcp import FastMCP as ServerClass

    server = ServerClass("power-electronics-mcp")
    t = Tools(kb, audit=audit, knowledge=knowledge, remote=remote)
    for wrapper in ALL_TOOLS:
        _register_tool(server, t, wrapper)
    return server


def serve(
    kb: Path,
    knowledge: Path | None = None,
    audit: AuditLog | None = None,
    remote: Any | None = None,
) -> None:
    build_server(kb, audit=audit, knowledge=knowledge, remote=remote).run()
