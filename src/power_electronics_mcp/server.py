"""MCP server exposing verified lepy power-electronics tools.

Every tool is a fixed lepy entry point with validated data parameters only: no
script path, no shell string, no freeform code. The server resolves the KB via
LEPY_KB (or the lepy checkout default) and returns structured results inline.
"""

from __future__ import annotations

import functools as _ft
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from power_electronics_mcp.audit import AuditLog
from power_electronics_mcp.hardening import install_ngspice_sandbox
from power_electronics_mcp.runner import _resolve_bin
from power_electronics_mcp.tools._base import (
    _missing_extra_message,
    _patch_signal_for_worker_threads,
)
from power_electronics_mcp.tools.circuit import TOOLS as CIRCUIT_TOOLS
from power_electronics_mcp.tools.circuit import CircuitTools
from power_electronics_mcp.tools.delivery import TOOLS as DELIVERY_TOOLS
from power_electronics_mcp.tools.delivery import DeliveryTools
from power_electronics_mcp.tools.fields import TOOLS as FIELDS_TOOLS
from power_electronics_mcp.tools.fields import FieldsTools
from power_electronics_mcp.tools.layout import TOOLS as LAYOUT_TOOLS
from power_electronics_mcp.tools.layout import LayoutTools
from power_electronics_mcp.tools.magnetics import (
    TOOLS as MAGNETICS_TOOLS,
)
from power_electronics_mcp.tools.magnetics import (
    MagneticsTools,
)
from power_electronics_mcp.tools.thermal import TOOLS as THERMAL_TOOLS
from power_electronics_mcp.tools.thermal import ThermalTools

__all__ = ["Tools", "_resolve_bin", "build_server", "serve"]

ALL_TOOLS = (
    MAGNETICS_TOOLS
    + CIRCUIT_TOOLS
    + THERMAL_TOOLS
    + FIELDS_TOOLS
    + LAYOUT_TOOLS
    + DELIVERY_TOOLS
)


@dataclass
class Tools(
    MagneticsTools, CircuitTools, ThermalTools, FieldsTools, LayoutTools, DeliveryTools
):
    kb: Path
    audit: AuditLog | None = None

    def __post_init__(self):
        self.kb = Path(self.kb)
        os.environ["LEPY_KB"] = str(self.kb)
        if self.audit is None:
            self.audit = AuditLog(None)
        install_ngspice_sandbox(Path(__file__).resolve().parent / "sandbox")
        _patch_signal_for_worker_threads()


def _register_tool(server: Any, t: Tools, wrapper: Any) -> None:
    bound = _ft.partial(wrapper, t)

    @_ft.wraps(wrapper)
    def wrapped(*a, _bound=bound, _name=wrapper.__name__, **k):
        try:
            return _bound(*a, **k)
        except ImportError as e:
            return {"ok": False, "error": _missing_extra_message(_name, e)}

    wrapped.__wrapped__ = bound
    server.add_tool(wrapped)


def build_server(kb: Path, audit: AuditLog | None = None) -> Any:
    try:
        from mcp.server.mcpserver import MCPServer as ServerClass
    except ImportError:
        from mcp.server.fastmcp import FastMCP as ServerClass

    server = ServerClass("power-electronics-mcp")
    t = Tools(kb, audit=audit)
    for wrapper in ALL_TOOLS:
        _register_tool(server, t, wrapper)
    return server


def serve(kb: Path, audit: AuditLog | None = None) -> None:
    build_server(kb, audit=audit).run()
