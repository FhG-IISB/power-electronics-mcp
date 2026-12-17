"""Static checker for Elmer .sif files — catches the known pitfalls of the Elmer runner before a run.

Checks (each one was a real failure in an earlier project):
  E-TYPE   numeric value without type for a keyword Elmer does not know (`AV {e} = 0`, `Linear System Divergence Limit = 1e20`)
           → write `= Real 0`. Known keywords come from SOLVER.KEYWORDS of the selected Elmer build.
  E-ILU    harmonic WhitneyAV solver with an ILU preconditioner (diverges at once) → `Linear System Preconditioning = None`, BiCGStabl.
  E-DIRECT direct solver Umfpack/Mumps requested but not linked in the selected Elmer build.
  E-HYPRE  Hypre solver/preconditioner (Use HYPRE / AMS / BoomerAMG / ParaSails) requested, but not linked in the selected Elmer build.
  E-AMS-TREE Hypre AMS combined with Use Tree Gauge = True (causes NaN in hypre_PCGSolve in Elmer 26.2; use AMS Singular Matrix = True instead).
  E-HARM-BC WhitneyAVHarmonicSolver with `AV {e} = ...` instead of `AV re {e}` / `AV im {e}` (silently ignored!).
  E-NUM    sections of one kind not numbered 1..n (Body, Material, Solver, …).
  W-CIRC   circuit solver with more than one Body Force → put ALL circuit source values into ONE body force (others get 0 A silently).
  W-BODY   `Body i` with `Target Bodies(1) = j`, j ≠ i → VTU GeometryIds follow the Body section index, not the mesh body.
  W-ITER   harmonic WhitneyAV with an iterative method other than BiCGStabl.
  W-TYPE   array with explicit size (`Polyline Coordinates(2,3) = …`) without type — worked in past runs, `Real` is safer.
  W-ABORT  WhitneyAV with `Linear System Abort Not Converged = False` hides non-convergence.
  W-AMS-SINGULAR  static WhitneyAV with Hypre AMS without `AMS Singular Matrix = Logical True`.
  W-AMS-METHOD    Hypre AMS with BiCGStab (unstable on curl-curl; use PCG).
  W-STATIC-NOPREC static WhitneyAV with unpreconditioned iterative solver (slow/fragile at high μr).
  W-JFIX-CORE     WhitneyAV with high-μr core (>= 10) and Body Force Current Density (global jfix leaks -∇φ_fix into core; prefer CoilSolver).
  W-COIL-NORM     CoilSolver with `Normalize Coil Current = True` forces constant |J| and breaks total NI on variable-thickness windings.
  W-COIL-CUT      CoilSolver closed coil without `Narrow Interface = True`, or `Single Coil Cut = True` without explicit `Coil Center` in Component.
Suppress a check deliberately with a comment line in the SIF: `! sifcheck: allow E-ILU  <reason>` (codes comma-separated).
Usage: `issues = check(path_or_text, elmer_prefix=...)`; `python -m power_electronics_mcp.modules.solvers.elmer.sifcheck [--prefix DIR] case.sif` (exit 1 on errors).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

KEYWORDS_FILES = [
    Path("/usr/share/elmersolver/lib/SOLVER.KEYWORDS"),
    Path("/usr/local/share/elmersolver/lib/SOLVER.KEYWORDS"),
]
SECTION_PREFIX = {
    "simulation": "simulation",
    "solver": "solver",
    "boundary condition": "bc",
    "body": "body",
    "body force": "bodyforce",
    "equation": "equation",
    "material": "material",
    "initial condition": "ic",
    "constants": "constants",
    "component": "component",
    "run control": "run control",
}
TYPES = {
    "real",
    "integer",
    "logical",
    "string",
    "file",
    "variable",
    "equals",
    "opposes",
    "true",
    "false",
}
NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")
SEC = re.compile(
    r"^(header|simulation|constants|run control|solver|boundary condition|body force|body|equation|material|"
    r"initial condition|component)(\s+(\d+))?\s*$",
    re.IGNORECASE,
)


@dataclass
class Issue:
    code: str
    line: int
    msg: str

    @property
    def error(self) -> bool:
        return self.code.startswith("E")

    def __str__(self) -> str:
        return f"{self.code} line {self.line}: {self.msg}"


def resolve_prefix(elmer_prefix: str | Path | None = None) -> Path | None:
    """Resolve optional custom Elmer prefix: explicit argument > $PEM_ELMER_PREFIX > None (system Elmer)."""
    raw = (
        elmer_prefix
        if elmer_prefix is not None
        else os.environ.get("PEM_ELMER_PREFIX")
    )
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


@lru_cache(maxsize=32)
def _probe_binary_libs(solver_path: str, mtime_ns: int) -> frozenset[str]:
    """Return lower-cased shared library basenames linked by ElmerSolver (and its libelmersolver.so)."""
    del mtime_ns  # cache key only
    libs: set[str] = set()
    to_check = [Path(solver_path)]
    prefix = Path(solver_path).resolve().parent.parent
    for cand in (
        prefix / "lib" / "libelmersolver.so",
        prefix / "lib" / "elmersolver" / "libelmersolver.so",
        prefix / "share" / "elmersolver" / "lib" / "libelmersolver.so",
    ):
        if cand.exists():
            to_check.append(cand)
    for target in to_check:
        try:
            out = subprocess.check_output(
                ["ldd", str(target)], text=True, stderr=subprocess.DEVNULL
            )
        except Exception:
            continue
        for line in out.splitlines():
            tok = line.strip().split()[0].lower() if line.strip() else ""
            if tok:
                libs.add(tok)
    return frozenset(libs)


def elmer_capabilities(elmer_prefix: str | Path | None = None) -> dict:
    """Inspect an Elmer installation (default: system Elmer) for solver binaries, SOLVER.KEYWORDS and linked solver libraries."""
    pref = resolve_prefix(elmer_prefix)
    if pref is not None:
        solver = pref / "bin" / "ElmerSolver"
        solver_mpi = pref / "bin" / "ElmerSolver_mpi"
        grid = pref / "bin" / "ElmerGrid"
        kw_cands = [
            pref / "share" / "elmersolver" / "lib" / "SOLVER.KEYWORDS",
            pref / "lib" / "elmersolver" / "SOLVER.KEYWORDS",
        ]
    else:
        s_str = shutil.which("ElmerSolver")
        solver = Path(s_str) if s_str else Path("/usr/bin/ElmerSolver")
        sm_str = shutil.which("ElmerSolver_mpi")
        solver_mpi = Path(sm_str) if sm_str else Path("/usr/bin/ElmerSolver_mpi")
        g_str = shutil.which("ElmerGrid")
        grid = Path(g_str) if g_str else Path("/usr/bin/ElmerGrid")
        kw_cands = list(KEYWORDS_FILES)

    keywords = next((p for p in kw_cands if p.exists()), None)
    libs: frozenset[str] = frozenset()
    if solver.exists():
        libs = _probe_binary_libs(str(solver), solver.stat().st_mtime_ns)
    if solver_mpi.exists():
        libs = libs | _probe_binary_libs(str(solver_mpi), solver_mpi.stat().st_mtime_ns)

    has_mumps = any("mumps" in lib for lib in libs)
    has_umfpack = any("umfpack" in lib for lib in libs)
    has_hypre = any("hypre" in lib for lib in libs)
    has_mpi = solver_mpi.exists() and any("libmpi" in lib for lib in libs)
    return dict(
        prefix=str(pref) if pref else None,
        solver=str(solver) if solver.exists() else None,
        solver_mpi=str(solver_mpi) if solver_mpi.exists() else None,
        grid=str(grid) if grid.exists() else None,
        keywords=str(keywords) if keywords else None,
        mumps=has_mumps,
        umfpack=has_umfpack,
        hypre=has_hypre,
        mpi=has_mpi,
    )


@cache
def known_keywords(path: str | None = None) -> tuple[frozenset, frozenset]:
    """(set of (prefix, keyword), set of keyword) from SOLVER.KEYWORDS, lower case, single spaces."""
    files = [Path(path)] if path else KEYWORDS_FILES
    pairs, names = set(), set()
    for f in files:
        if not f.exists():
            continue
        for line in f.read_text(errors="replace").splitlines():
            m = re.match(r"^([A-Za-z ]+):\s*[A-Za-z]+\s*:\s*'([^']+)'", line)
            if m:
                k = _norm(m.group(2))
                pairs.add((m.group(1).strip().lower(), k))
                names.add(k)
        break
    return frozenset(pairs), frozenset(names)


def _norm(key: str) -> str:
    key = re.sub(
        r"\(\s*[\d\s,]+\)\s*$", "", key.strip()
    )  # Target Bodies(2), Heat Conductivity(3,3)
    return re.sub(r"\s+", " ", key).lower()


def _sections(text: str):
    """Yield (kind, number, start_line, [(line_no, key, value)])."""
    lines = text.splitlines()
    i, cur = 0, None
    while i < len(lines):
        raw = lines[i].split("!")[0].rstrip()
        i += 1
        s = raw.strip()
        if (
            not s
            or s.startswith("$")
            or s.lower().startswith(("check keywords", "include"))
        ):
            continue
        if cur is None:
            m = SEC.match(s)
            if m:
                cur = (
                    m.group(1).lower(),
                    int(m.group(3)) if m.group(3) else None,
                    i,
                    [],
                )
            continue
        if s.lower() == "end":
            yield cur
            cur = None
            continue
        if "=" not in s:
            continue
        key, val = s.split("=", 1)
        val = val.strip()
        cur[3].append((i, key.strip(), val))
        toks = val.split()
        first = toks[0].lower() if toks else ""
        # table / variable-dependent values continue until a line "End" (belongs to the keyword, not the section)
        if first == "variable" or (
            first in TYPES and len(toks) == 1 and first not in ("true", "false")
        ):
            nxt = lines[i].strip().lower() if i < len(lines) else ""
            if first == "variable" and not re.match(r"^(real|integer)\b", nxt):
                continue
            if first == "variable" and re.match(r"^(real|integer)\s+matc\b", nxt):
                i += 1
                continue
            while i < len(lines) and lines[i].split("!")[0].strip().lower() != "end":
                i += 1
            i += 1


def _is_true(val: str) -> bool:
    toks = val.strip().lower().split()
    return bool(toks) and toks[-1] in ("true", ".true.", "yes", "1")


def _is_false(val: str) -> bool:
    toks = val.strip().lower().split()
    return bool(toks) and toks[-1] in ("false", ".false.", "no", "0")


def check(
    sif: str | Path,
    keywords: str | None = None,
    elmer_prefix: str | Path | None = None,
    capabilities: dict | None = None,
) -> list[Issue]:
    text = (
        Path(sif).read_text()
        if isinstance(sif, Path)
        or (isinstance(sif, str) and "\n" not in sif and Path(sif).exists())
        else sif
    )
    caps = (
        capabilities if capabilities is not None else elmer_capabilities(elmer_prefix)
    )
    kw_path = keywords if keywords is not None else caps.get("keywords")
    pairs, names = known_keywords(kw_path)
    issues: list[Issue] = []
    secs = list(_sections(text))
    if not names:
        issues.append(
            Issue(
                "W-KEYS", 0, "SOLVER.KEYWORDS not found — untyped-number check skipped"
            )
        )

    for kind, num, l0, kv in secs:
        pre = SECTION_PREFIX.get(kind)
        for ln, key, val in kv:
            toks = val.split()
            if names and toks and all(NUM.match(t) for t in toks):
                k = _norm(
                    key.split(":", 1)[1] if ":" in key else key
                )  # 'jfix: Linear System …' → solver-local prefix
                if k not in names and (pre, k) not in pairs:
                    if re.search(r"\(\s*[\d\s,]+\)\s*$", key):
                        issues.append(
                            Issue(
                                "W-TYPE",
                                ln,
                                f"'{key} = …' array without type (accepted by Elmer so far) → 'Real …' is safer",
                            )
                        )
                        continue
                    issues.append(
                        Issue(
                            "E-TYPE",
                            ln,
                            f"'{key} = {val}': keyword unknown to Elmer → needs a type, e.g. "
                            f"'{key} = Real {val}'",
                        )
                    )

    # numbering
    by_kind: dict[str, list[tuple[int, int]]] = {}
    for kind, num, l0, kv in secs:
        if num is not None:
            by_kind.setdefault(kind, []).append((num, l0))
    for kind, lst in by_kind.items():
        nums = sorted(n for n, _ in lst)
        if nums != list(range(1, len(nums) + 1)):
            issues.append(
                Issue(
                    "E-NUM",
                    lst[0][1],
                    f"'{kind}' sections numbered {nums}, Elmer needs 1..{len(nums)}",
                )
            )

    def val_of(kv, name):
        for ln, k, v in kv:
            if _norm(k) == name:
                return ln, v.strip('"').lower()
        return None, ""

    circuits = False
    any_harmonic_av = False
    any_high_mu = False
    any_bf_current = False
    has_coil_center = False
    for kind, num, l0, kv in secs:
        if kind == "material":
            for _, k, v in kv:
                if _norm(k) == "relative permeability":
                    try:
                        if (
                            float(v.split()[-1].replace("D", "E").replace("d", "e"))
                            >= 10.0
                        ):
                            any_high_mu = True
                    except ValueError:
                        pass
        elif kind == "body force":
            for _, k, _ in kv:
                if _norm(k).startswith("current density"):
                    any_bf_current = True
        elif kind == "component":
            for _, k, _ in kv:
                if _norm(k).startswith("coil center"):
                    has_coil_center = True

    for kind, num, l0, kv in secs:
        if kind != "solver":
            continue
        _, proc = val_of(kv, "procedure")
        proc_nospace = proc.replace('" "', " ").replace(" ", "")
        if "circuitsanddynamics" in proc_nospace:
            circuits = True
        is_coilsolver = "coilsolver" in proc_nospace
        harmonic = "whitneyavharmonicsolver" in proc_nospace
        if harmonic:
            any_harmonic_av = True
        static_av = ("whitneyavsolver" in proc_nospace) and not harmonic

        use_hypre = False
        hypre_ln = None
        prec_val = ""
        prec_ln = None
        solver_type = ""
        iter_method = ""
        iter_ln = None
        ams_singular = False
        use_tree = False
        tree_ln = None
        use_coil_curr = False
        jfix_explicit_false = False
        coil_closed = False
        coil_narrow = False
        coil_single_cut = False
        coil_single_ln = None
        for ln, k, v in kv:
            has_prefix = ":" in k
            kn, vl = _norm(k.split(":", 1)[-1]), v.strip('"').lower()
            if is_coilsolver and not has_prefix:
                if kn == "normalize coil current" and _is_true(v):
                    issues.append(
                        Issue(
                            "W-COIL-NORM",
                            ln,
                            "CoilSolver 'Normalize Coil Current = True' forces constant |J| and drops NI on variable-thickness windings (−42.8 %) → set Logical False and verify with Ampère gate",
                        )
                    )
                elif kn == "coil closed" and _is_true(v):
                    coil_closed = True
                elif kn == "narrow interface" and _is_true(v):
                    coil_narrow = True
                elif kn == "single coil cut" and _is_true(v):
                    coil_single_cut = True
                    coil_single_ln = ln
            if kn == "linear system direct method" and vl in (
                "umfpack",
                "mumps",
                "mumpslocal",
                "mumpsglobal",
            ):
                need = "umfpack" if vl == "umfpack" else "mumps"
                if not caps.get(need, False):
                    issues.append(
                        Issue(
                            "E-DIRECT",
                            ln,
                            f"direct method {v} not in this Elmer build → set elmer_prefix / PEM_ELMER_PREFIX to a build with {need.upper()}, or use Banded/iterative",
                        )
                    )
            if kn == "linear system use hypre" and _is_true(v):
                if not has_prefix:
                    use_hypre = True
                    hypre_ln = ln
                if not caps.get("hypre", False):
                    issues.append(
                        Issue(
                            "E-HYPRE",
                            ln,
                            "Linear System Use HYPRE requested, but this Elmer build has no Hypre → set elmer_prefix / PEM_ELMER_PREFIX",
                        )
                    )
            if kn == "linear system preconditioning" and vl in (
                "ams",
                "boomeramg",
                "parasails",
                "fsai",
            ):
                if not caps.get("hypre", False):
                    issues.append(
                        Issue(
                            "E-HYPRE",
                            ln,
                            f"Hypre preconditioner {v} requested, but this Elmer build has no Hypre",
                        )
                    )
            if not has_prefix:
                if kn == "linear system solver":
                    solver_type = vl
                elif kn == "linear system preconditioning":
                    prec_val = vl
                    prec_ln = ln
                elif kn == "linear system iterative method":
                    iter_method = vl
                    iter_ln = ln
                elif kn == "ams singular matrix" and _is_true(v):
                    ams_singular = True
                elif kn == "use tree gauge" and _is_true(v):
                    use_tree = True
                    tree_ln = ln
                elif kn in (
                    "use elemental coilcurrent",
                    "use nodal coilcurrent",
                ) and _is_true(v):
                    use_coil_curr = True
                elif kn == "fix input current density" and _is_false(v):
                    jfix_explicit_false = True
                elif (
                    (harmonic or static_av)
                    and kn == "linear system abort not converged"
                    and _is_false(v)
                ):
                    issues.append(
                        Issue(
                            "W-ABORT",
                            ln,
                            "Linear System Abort Not Converged = False hides non-convergence",
                        )
                    )
            if (
                harmonic
                and kn == "linear system preconditioning"
                and vl.startswith("ilu")
            ):
                issues.append(
                    Issue(
                        "E-ILU",
                        ln,
                        "harmonic WhitneyAV with ILU diverges → 'Linear System Preconditioning = None' + BiCGStabl(4)",
                    )
                )
            if (
                harmonic
                and kn == "linear system iterative method"
                and not has_prefix
                and vl != "bicgstabl"
            ):
                issues.append(
                    Issue(
                        "W-ITER",
                        ln,
                        f"harmonic WhitneyAV with {v}; verified recipe is BiCGStabl(4), no preconditioner",
                    )
                )

        if static_av and prec_val == "ams" and use_tree:
            issues.append(
                Issue(
                    "E-AMS-TREE",
                    tree_ln or prec_ln or l0,
                    "Hypre AMS + Use Tree Gauge = True causes NaN in hypre_PCGSolve → remove Use Tree Gauge and set 'AMS Singular Matrix = Logical True'",
                )
            )
        if static_av and prec_val == "ams" and not ams_singular and not use_tree:
            issues.append(
                Issue(
                    "W-AMS-SINGULAR",
                    prec_ln or l0,
                    "static WhitneyAV with Hypre AMS should set 'AMS Singular Matrix = Logical True' (zero-mass curl-curl)",
                )
            )
        if static_av and prec_val == "ams" and iter_method == "bicgstab":
            issues.append(
                Issue(
                    "W-AMS-METHOD",
                    iter_ln or l0,
                    "Hypre AMS with BiCGStab is unstable on curl-curl → use 'Linear System Iterative Method = PCG'",
                )
            )
        if (
            static_av
            and solver_type == "iterative"
            and prec_val in ("", "none")
            and not use_hypre
        ):
            issues.append(
                Issue(
                    "W-STATIC-NOPREC",
                    prec_ln or l0,
                    "static WhitneyAV without preconditioner can be slow/fragile at high μr → use Tree Gauge + MUMPS or Hypre PCG + AMS",
                )
            )
        if (
            (static_av or harmonic)
            and any_high_mu
            and any_bf_current
            and not use_coil_curr
            and not jfix_explicit_false
        ):
            issues.append(
                Issue(
                    "W-JFIX-CORE",
                    l0,
                    "high-μr core with Body Force Current Density + global jfix leaks -∇φ_fix into the core (grows ×μr) → prefer CoilSolver ('Use Elemental CoilCurrent = True', 'Normalize Coil Current = False') or analytically div-free J",
                )
            )
        if is_coilsolver and coil_closed and not coil_narrow:
            issues.append(
                Issue(
                    "W-COIL-CUT",
                    l0,
                    "CoilSolver 'Coil Closed = True' without 'Narrow Interface = Logical True' can leak cut artefacts",
                )
            )
        if is_coilsolver and coil_single_cut and not has_coil_center:
            issues.append(
                Issue(
                    "W-COIL-CUT",
                    coil_single_ln or l0,
                    "CoilSolver 'Single Coil Cut = True' without explicit 'Coil Center(3)' in Component can cut across turns and short the coil (place Coil Center between straight leads; verify with Ampère gate)",
                )
            )

    if any_harmonic_av:
        for kind, num, l0, kv in secs:
            if kind == "boundary condition":
                for ln, k, _ in kv:
                    kn = _norm(k)
                    if kn == "av {e}":
                        issues.append(
                            Issue(
                                "E-HARM-BC",
                                ln,
                                "WhitneyAVHarmonicSolver ignores 'AV {e} =' → set both 'AV re {e} = Real 0' and 'AV im {e} = Real 0'",
                            )
                        )

    n_bf = sum(1 for kind, *_ in secs if kind == "body force")
    if circuits and n_bf > 1:
        issues.append(
            Issue(
                "W-CIRC",
                0,
                f"circuit solver with {n_bf} Body Force sections → all circuit sources into ONE body force "
                "(other circuits got 0 A silently); check component currents after the run",
            )
        )
    for kind, num, l0, kv in secs:
        if kind == "body" and num is not None:
            ln, v = val_of(kv, "target bodies")
            if (
                v
                and v.split()
                and v.split()[0].isdigit()
                and len(v.split()) == 1
                and int(v) != num
            ):
                issues.append(
                    Issue(
                        "W-BODY",
                        ln,
                        f"Body {num} targets mesh body {v}: VTU GeometryIds will be {num}, not {v}",
                    )
                )
    allowed = {
        c.strip().upper()
        for m in re.finditer(
            r"!\s*sifcheck:\s*allow\s+([A-Z0-9\-, ]+?)(\s{2,}|$)", text, re.MULTILINE | re.IGNORECASE
        )
        for c in m.group(1).split(",")
    }
    issues = [x for x in issues if x.code not in allowed]
    return sorted(issues, key=lambda x: (not x.error, x.line))


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    prefix = None
    files = []
    i = 0
    while i < len(argv):
        if argv[i] == "--prefix" and i + 1 < len(argv):
            prefix = argv[i + 1]
            i += 2
        else:
            files.append(argv[i])
            i += 1
    bad = 0
    for f in files:
        for x in check(Path(f), elmer_prefix=prefix):
            print(f"{f}: {x}")
            bad += x.error
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
