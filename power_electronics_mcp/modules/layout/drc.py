"""PCB Design Rule Check (DRC) engine for generated power-electronics layouts.

Enforces five hard gates before any FEM/PEEC export or LE-Atlas release:
  1) Technology-tier compliance (PCB technology profiles — default T0_std_4L; no silent 4L->6L/HDI jump)
  2) Component pad & footprint integrity (never silently trim/cut standard datasheet/KiCad pads)
  3) All-net electrical clearances (HV outer/inner + reinforced barrier + Cu-thickness-dependent LV fab gap) + voxel short check
  4) Mechanical 3D checks: THT pins vs bottom-side heatsinks/TIM, 3D part-to-part collisions, board-edge margins
  5) Structured DrcReport with machine-readable violations for pytest gates.
Units: mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..common.paths import kb_root

KB_ROOT = kb_root()
PROFILES_PATH = KB_ROOT / "pcb" / "tech_profiles.yaml"


@dataclass
class Violation:
    rule: str  # e.g. "DRC-1:PAD", "DRC-2:SPACE", "DRC-2:SHORT", "DRC-3:TECH", "DRC-4:THT_COOL", "DRC-4:COLLISION", "DRC-4:EDGE"
    message: str
    detail: dict = field(default_factory=dict)


@dataclass
class DrcReport:
    profile: str
    violations: list[Violation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.violations) == 0

    def summary(self) -> str:
        if self.ok:
            return f"DRC PASS ({self.profile}): 0 violations"
        lines = [f"DRC FAIL ({self.profile}): {len(self.violations)} violation(s)"]
        for v in self.violations[:20]:
            lines.append(f"  [{v.rule}] {v.message}")
        return "\n".join(lines)


def load_profile(name: str = "T0_std_4L", path: Path | None = None) -> dict:
    """Load a PCB technology profile from pcb/tech_profiles.yaml (KB root)."""
    p = Path(path) if path else PROFILES_PATH
    data = yaml.safe_load(p.read_text())
    if name not in data["profiles"]:
        raise KeyError(
            f"Unknown PCB tech profile {name!r}; available: {sorted(data['profiles'])}"
        )
    prof = dict(data["profiles"][name])
    prof["name"] = name
    return prof


def lv_gap_for_copper(profile: dict, cu_um: float) -> float:
    """Return minimum LV manufacturing clearance (mm) for given copper thickness (um) in `profile`."""
    tbl = {float(k): float(v) for k, v in profile["gap_min_mm_by_cu_um"].items()}
    for k in sorted(tbl):
        if cu_um <= k + 1e-6:
            return tbl[k]
    return tbl[max(tbl)]


def check_tech_compliance(
    profile: dict,
    *,
    n_layers: int,
    t_out_mm: float,
    t_in_mm: float,
    via_drill_mm: float = 0.30,
    via_pitch_mm: float = 1.0,
    uses_blind_buried: bool = False,
    uses_vippo: bool = False,
) -> list[Violation]:
    """DRC-3: Verify board stackup & via technology stay strictly inside the agreed technology tier."""
    out: list[Violation] = []
    p_name = profile["name"]
    if int(n_layers) not in [int(x) for x in profile["layers_allowed"]]:
        out.append(
            Violation(
                "DRC-3:TECH",
                f"n_layers={n_layers} exceeds {p_name} allowed {profile['layers_allowed']}",
            )
        )
    t_out_um = round(float(t_out_mm) * 1e3, 1)
    t_in_um = round(float(t_in_mm) * 1e3, 1)
    if t_out_um > max(float(x) for x in profile["copper_outer_um"]) + 0.5:
        out.append(
            Violation(
                "DRC-3:TECH",
                f"t_out={t_out_um} um exceeds {p_name} max {max(profile['copper_outer_um'])} um",
            )
        )
    if t_in_um > max(float(x) for x in profile["copper_inner_um"]) + 0.5:
        out.append(
            Violation(
                "DRC-3:TECH",
                f"t_in={t_in_um} um exceeds {p_name} max {max(profile['copper_inner_um'])} um",
            )
        )
    if float(via_drill_mm) < float(profile["via_drill_min_mm"]) - 1e-6:
        out.append(
            Violation(
                "DRC-3:TECH",
                f"via_drill={via_drill_mm} mm < {p_name} min {profile['via_drill_min_mm']} mm",
            )
        )
    if float(via_pitch_mm) < float(profile["via_pitch_min_mm"]) - 1e-6:
        out.append(
            Violation(
                "DRC-3:TECH",
                f"via_pitch={via_pitch_mm} mm < {p_name} min {profile['via_pitch_min_mm']} mm",
            )
        )
    if uses_blind_buried and not profile.get("blind_buried_vias", False):
        out.append(
            Violation("DRC-3:TECH", f"Blind/buried vias not allowed in {p_name}")
        )
    if uses_vippo and not profile.get("vippo", False):
        out.append(
            Violation(
                "DRC-3:TECH",
                f"VIPPO (filled/capped via-in-pad) not allowed in {p_name}",
            )
        )
    return out


def check_pad_integrity(
    actual_pads: dict[str, tuple[float, float, float, float]],
    reference_pads: dict[str, tuple[float, float, float, float]],
    tol_mm: float = 1e-3,
) -> list[Violation]:
    """DRC-1: Verify component pads match unmodified datasheet/KiCad reference rectangles (no silent trimming/cutting)."""
    out: list[Violation] = []
    for k, ref in reference_pads.items():
        if k not in actual_pads:
            out.append(Violation("DRC-1:PAD", f"Missing reference pad {k}"))
            continue
        act = actual_pads[k]
        diffs = [abs(float(a) - float(r)) for a, r in zip(act, ref)]
        if max(diffs) > tol_mm:
            out.append(
                Violation(
                    "DRC-1:PAD",
                    f"Pad {k} modified vs footprint (max diff {max(diffs):.3f} mm > {tol_mm} mm): act={act}, ref={ref}",
                    detail=dict(pad=k, actual=list(act), reference=list(ref)),
                )
            )
    return out


def check_voxel_shorts(
    solids, layers: dict[str, tuple[float, float]], h_mm: float = 0.05
) -> list[Violation]:
    """DRC-2 (exact geometric short check): rasterise every copper layer at h_mm and flag any pixel claimed by >= 2 nets."""
    out: list[Violation] = []
    for lname, (z0, z1) in layers.items():
        zc = 0.5 * (z0 + z1)
        S = [
            s
            for s in solids
            if s.net is not None
            and not s.name.startswith("via_")
            and s.z0 <= zc <= s.z1
        ]
        if not S:
            continue
        x0 = min(s.x0 for s in S) - h_mm
        x1 = max(s.x1 for s in S) + h_mm
        y0 = min(s.y0 for s in S) - h_mm
        y1 = max(s.y1 for s in S) + h_mm
        nx = int(np.ceil((x1 - x0) / h_mm))
        ny = int(np.ceil((y1 - y0) / h_mm))
        owner = np.full((nx, ny), -1, dtype=np.int32)
        nets: list[str] = []
        net_id: dict[str, int] = {}
        seen_pairs: set[tuple[str, str]] = set()
        for s in S:
            nid = net_id.setdefault(s.net, len(nets))
            if nid == len(nets):
                nets.append(s.net)
            ix0 = max(0, int(np.ceil((s.x0 - x0) / h_mm - 0.5 + 1e-6)))
            ix1 = min(nx, int(np.floor((s.x1 - x0) / h_mm - 0.5 - 1e-6)) + 1)
            iy0 = max(0, int(np.ceil((s.y0 - y0) / h_mm - 0.5 + 1e-6)))
            iy1 = min(ny, int(np.floor((s.y1 - y0) / h_mm - 0.5 - 1e-6)) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            sub = owner[ix0:ix1, iy0:iy1]
            conflict = (sub >= 0) & (sub != nid)
            if np.any(conflict):
                other_ids = np.unique(sub[conflict])
                for oid in other_ids:
                    pair = tuple(sorted((s.net, nets[int(oid)])))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        out.append(
                            Violation(
                                "DRC-2:SHORT",
                                f"{lname}: copper overlap/short between {pair[0]} and {pair[1]} (solid {s.name})",
                            )
                        )
            sub[:] = nid
    return out


def check_tht_cooling_collision(
    placed_parts: list[dict],
    cooling_boxes: list,
    profile: dict | None = None,
    margin_mm: float | None = None,
) -> list[Violation]:
    """DRC-4: Flag any THT component (mount=='THT' or pin_z_min_mm < 0) whose pins overlap bottom-side cooling hardware."""
    out: list[Violation] = []
    if profile and profile.get("tht_over_cooling_allowed", False):
        return out
    m = float(
        margin_mm
        if margin_mm is not None
        else (profile.get("tht_cooling_margin_mm", 1.5) if profile else 1.5)
    )
    for p in placed_parts:
        is_tht = (
            str(p.get("mount", "SMD")).upper() == "THT"
            or float(p.get("pin_z_min_mm", 0.0)) < -1e-6
        )
        if not is_tht:
            continue
        for c in cooling_boxes:
            cx0 = c["x0"] if isinstance(c, dict) else c.x0
            cx1 = c["x1"] if isinstance(c, dict) else c.x1
            cy0 = c["y0"] if isinstance(c, dict) else c.y0
            cy1 = c["y1"] if isinstance(c, dict) else c.y1
            cname = c["name"] if isinstance(c, dict) else c.name
            if not (
                p["x1"] + m <= cx0
                or p["x0"] - m >= cx1
                or p["y1"] + m <= cy0
                or p["y0"] - m >= cy1
            ):
                out.append(
                    Violation(
                        "DRC-4:THT_COOL",
                        f"THT part {p.get('label', p.get('key'))} (pin_z={p.get('pin_z_min_mm')} mm) collides with bottom cooling '{cname}' (margin {m} mm)",
                    )
                )
    return out


def check_part_collisions(
    placed_parts: list[dict], clearance_mm: float = 0.05
) -> list[Violation]:
    """DRC-4: Check 3D axis-aligned bounding-box overlaps between placed components."""
    out: list[Violation] = []
    for i, a in enumerate(placed_parts):
        for b in placed_parts[i + 1 :]:
            if a["z1"] <= b["z0"] or b["z1"] <= a["z0"]:
                continue
            ov_x = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
            ov_y = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
            if ov_x > clearance_mm and ov_y > clearance_mm:
                out.append(
                    Violation(
                        "DRC-4:COLLISION",
                        f"3D body overlap ({ov_x:.2f} x {ov_y:.2f} mm) between {a.get('label', a.get('key'))} and {b.get('label', b.get('key'))}",
                    )
                )
    return out


def check_board_margin(
    placed_parts: list[dict],
    board: tuple[float, float, float, float],
    edge_part_min_mm: float = 0.50,
) -> list[Violation]:
    """DRC-4: Verify all placed components stay inside the PCB outline with >= edge_part_min_mm margin."""
    out: list[Violation] = []
    bx0, bx1, by0, by1 = [float(v) for v in board]
    for p in placed_parts:
        m = min(p["x0"] - bx0, bx1 - p["x1"], p["y0"] - by0, by1 - p["y1"])
        if m < edge_part_min_mm - 1e-6:
            out.append(
                Violation(
                    "DRC-4:EDGE",
                    f"Part {p.get('label', p.get('key'))} violates board edge margin ({m:.2f} mm < {edge_part_min_mm:.2f} mm)",
                )
            )
    return out


def check_all(
    *,
    profile_name: str = "T0_std_4L",
    n_layers: int,
    t_out_mm: float,
    t_in_mm: float,
    solids,
    layers: dict[str, tuple[float, float]],
    actual_pads: dict | None = None,
    reference_pads: dict | None = None,
    spacing_violations: list | None = None,
    placed_parts: list[dict] | None = None,
    cooling_boxes: list | None = None,
    board: tuple[float, float, float, float] | None = None,
    via_drill_mm: float = 0.30,
    via_pitch_mm: float = 1.0,
    uses_blind_buried: bool = False,
    uses_vippo: bool = False,
    voxel_h_mm: float = 0.05,
) -> DrcReport:
    """Run all PCB DRC gates and return a structured DrcReport."""
    prof = load_profile(profile_name)
    rep = DrcReport(profile=profile_name)
    rep.violations.extend(
        check_tech_compliance(
            prof,
            n_layers=n_layers,
            t_out_mm=t_out_mm,
            t_in_mm=t_in_mm,
            via_drill_mm=via_drill_mm,
            via_pitch_mm=via_pitch_mm,
            uses_blind_buried=uses_blind_buried,
            uses_vippo=uses_vippo,
        )
    )
    if actual_pads is not None and reference_pads is not None:
        rep.violations.extend(check_pad_integrity(actual_pads, reference_pads))
    for sv in spacing_violations or []:
        rep.violations.append(Violation("DRC-2:SPACE", str(sv)))
    rep.violations.extend(check_voxel_shorts(solids, layers, h_mm=voxel_h_mm))
    if placed_parts:
        rep.violations.extend(check_part_collisions(placed_parts))
        if cooling_boxes:
            rep.violations.extend(
                check_tht_cooling_collision(placed_parts, cooling_boxes, profile=prof)
            )
        if board is not None:
            rep.violations.extend(
                check_board_margin(
                    placed_parts,
                    board,
                    edge_part_min_mm=float(prof["edge_part_min_mm"]),
                )
            )
    return rep
