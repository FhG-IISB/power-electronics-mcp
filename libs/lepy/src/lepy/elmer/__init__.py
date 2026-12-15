"""lepy.elmer — run Elmer with mechanised pitfall checks and magnetics physics gates (tool.elmer, B-042).

Use solve()/convert_mesh() instead of calling ElmerSolver directly.
"""
from .sifcheck import check, Issue, elmer_capabilities, resolve_prefix
from .run import solve, convert_mesh, partition, elmer_lock, SifError, ElmerRunError, ElmerBusy
from .magcheck import (
    ElmerPhysicsError, GateResult, MagCheckReport, CoreCut, AmpereLoop,
    check_magnetics_run, check_flux_coherence, auto_core_coherence, check_jfix_core_leakage,
    check_ampere_loops, check_energy, check_mur_sweep, check_solver_log,
    core_mesh_quality, make_rect_core_loop, load_elmer_field, find_vtu_files, parse_mesh_names, parse_sif_magnetics,
)

__all__ = [
    "check", "Issue", "elmer_capabilities", "resolve_prefix",
    "solve", "convert_mesh", "partition", "elmer_lock",
    "SifError", "ElmerRunError", "ElmerBusy",
    "ElmerPhysicsError", "GateResult", "MagCheckReport", "CoreCut", "AmpereLoop",
    "check_magnetics_run", "check_flux_coherence", "auto_core_coherence", "check_jfix_core_leakage",
    "check_ampere_loops", "check_energy", "check_mur_sweep", "check_solver_log",
    "core_mesh_quality", "make_rect_core_loop", "load_elmer_field", "find_vtu_files", "parse_mesh_names", "parse_sif_magnetics",
]
