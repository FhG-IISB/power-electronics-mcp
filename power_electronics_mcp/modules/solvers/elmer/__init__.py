"""power_electronics_mcp.modules.solvers.elmer — run Elmer with mechanised pitfall checks and magnetics physics gates.

Use solve()/convert_mesh() instead of calling ElmerSolver directly.
"""

from .magcheck import (
    AmpereLoop,
    CoreCut,
    ElmerPhysicsError,
    GateResult,
    MagCheckReport,
    auto_core_coherence,
    check_ampere_loops,
    check_energy,
    check_flux_coherence,
    check_jfix_core_leakage,
    check_magnetics_run,
    check_mur_sweep,
    check_solver_log,
    core_mesh_quality,
    find_vtu_files,
    load_elmer_field,
    make_rect_core_loop,
    parse_mesh_names,
    parse_sif_magnetics,
)
from .run import (
    ElmerBusy,
    ElmerRunError,
    SifError,
    convert_mesh,
    elmer_lock,
    partition,
    solve,
)
from .sifcheck import Issue, check, elmer_capabilities, resolve_prefix

__all__ = [
    "AmpereLoop",
    "CoreCut",
    "ElmerBusy",
    "ElmerPhysicsError",
    "ElmerRunError",
    "GateResult",
    "Issue",
    "MagCheckReport",
    "SifError",
    "auto_core_coherence",
    "check",
    "check_ampere_loops",
    "check_energy",
    "check_flux_coherence",
    "check_jfix_core_leakage",
    "check_magnetics_run",
    "check_mur_sweep",
    "check_solver_log",
    "convert_mesh",
    "core_mesh_quality",
    "elmer_capabilities",
    "elmer_lock",
    "find_vtu_files",
    "load_elmer_field",
    "make_rect_core_loop",
    "parse_mesh_names",
    "parse_sif_magnetics",
    "partition",
    "resolve_prefix",
    "solve",
]
