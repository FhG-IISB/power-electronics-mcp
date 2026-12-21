"""Typed SPICE simulation tools."""

from __future__ import annotations

from typing import Any

from power_electronics_mcp.core._base import _logged
from power_electronics_mcp.core.runner import RunnerError
from power_electronics_mcp.engine.spice.backends.ngspice import (
    run_ngspice_converter_transient,
)


class SpiceTools:
    @_logged
    def ngspice_converter_transient(
        self,
        topology: str,
        vin_v: float,
        inductance_h: float,
        capacitance_f: float,
        load_ohm: float,
        frequency_hz: float,
        duty: float,
        periods: int = 8,
        points_per_period: int = 100,
    ) -> dict[str, Any]:
        return run_ngspice_converter_transient(
            topology,
            vin_v,
            inductance_h,
            capacitance_f,
            load_ohm,
            frequency_hz,
            duty,
            periods,
            points_per_period,
        )


def ngspice_converter_transient(
    t: SpiceTools,
    topology: str,
    vin_v: float,
    inductance_h: float,
    capacitance_f: float,
    load_ohm: float,
    frequency_hz: float,
    duty: float,
    periods: int = 8,
    points_per_period: int = 100,
) -> dict[str, Any]:
    """Simulate a fixed buck or boost circuit with ngspice; return time, voltages and inductor current."""
    try:
        return t.ngspice_converter_transient(
            topology,
            vin_v,
            inductance_h,
            capacitance_f,
            load_ohm,
            frequency_hz,
            duty,
            periods,
            points_per_period,
        )
    except RunnerError as exc:
        return {"ok": False, "error": str(exc)}


TOOLS: list[Any] = [ngspice_converter_transient]
