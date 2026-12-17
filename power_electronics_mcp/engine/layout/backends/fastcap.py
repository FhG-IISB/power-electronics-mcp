"""FastCap2 (MIT 2003 licence, CLI built from PyPI fastcap2 2.1 sources) — panel writer, runner, parser.

Geometry = triangle/quad panel surfaces. Conductors: closed surfaces (or single-sheet thin plates) with the
permittivity of the SURROUNDING medium. Dielectric interfaces: surfaces between two media. FastCap's D line
"D file eps1 eps2 … xref yref zref": eps1 is the permittivity on the side of the reference point, decided PER PANEL
→ the reference point must lie on the same side of every panel: for a closed convex body use an interior point
(a far outside point lies behind the back panels → wrong side → C 245 % off).
Units: SI in the API (m); FastCap itself is unit-agnostic in length and returns C in pF for metre input …
we write metres and read the matrix in the printed unit (the header states it).

Usage:
    p = Problem()
    p.conductor("top", tris, perm=1.0)          # tris: array (n, 3, 3) in m
    p.dielectric("shell", tris, eps_ref=4.4, eps_other=1.0, ref=(0, 0, 0))   # ref = point inside the shell volume
    C = p.run(workdir)                          # Maxwell capacitance matrix, F, order = conductor order
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np


def _write_panels(path: Path, title: str, cond: str, tris) -> None:
    tris = np.asarray(tris, float)
    lines = [f"0 {title}"]
    for t in tris:
        if len(t) == 3:
            lines.append(f"T {cond} " + " ".join(f"{v:.12g}" for v in t.ravel()))
        else:
            lines.append(f"Q {cond} " + " ".join(f"{v:.12g}" for v in t.ravel()))
    path.write_text("\n".join(lines) + "\n")


class Problem:
    def __init__(self):
        self.items = []  # (kind, name, panels, params)

    def conductor(self, name: str, panels, perm: float = 1.0):
        """panels: (n, 3|4, 3) array of triangles/quads in m. Several calls with the same name = one conductor."""
        self.items.append(("C", name, np.asarray(panels, float), {"perm": perm}))

    def dielectric(self, name: str, panels, eps_ref: float, eps_other: float, ref):
        """Interface panels; eps_ref = permittivity on the side of point `ref` (same side for ALL panels:
        for a closed convex body give an interior point and eps_ref = the body's permittivity)."""
        self.items.append(
            (
                "D",
                name,
                np.asarray(panels, float),
                {"eps_ref": eps_ref, "eps_other": eps_other, "ref": ref},
            )
        )

    def conductor_names(self):
        seen = []
        for k, n, *_ in self.items:
            if k == "C" and n not in seen:
                seen.append(n)
        return seen

    def write(self, workdir) -> Path:
        wd = Path(workdir)
        wd.mkdir(parents=True, exist_ok=True)
        lst = []
        for i, (kind, name, pan, prm) in enumerate(self.items):
            fn = f"p{i:03d}_{kind}_{name}.qui"
            _write_panels(wd / fn, f"{kind} {name}", name if kind == "C" else "d", pan)
            if kind == "C":
                # '+' would merge with the next file; we give every conductor file its own conductor name instead
                lst.append(f"C {fn} {prm['perm']:.9g} 0 0 0")
            else:
                r = prm["ref"]
                lst.append(
                    f"D {fn} {prm['eps_ref']:.9g} {prm['eps_other']:.9g} 0 0 0 {r[0]:.12g} {r[1]:.12g} {r[2]:.12g}"
                )
        (wd / "problem.lst").write_text("\n".join(lst) + "\n")
        return wd

    def run(
        self,
        workdir,
        exe: str = "fastcap",
        order: int = 2,
        tol: float = 0.001,
        timeout: float = 3600,
        extra_args=(),
    ) -> np.ndarray:
        """Run FastCap; returns the Maxwell capacitance matrix in F (rows/cols = conductor_names())."""
        wd = self.write(workdir)
        if shutil.which(exe) is None:
            raise FileNotFoundError(f"{exe} not on PATH (build the FastCap tool first)")
        args = [exe, "-lproblem.lst", f"-o{order}", f"-t{tol:g}", *extra_args]
        r = subprocess.run(
            args,
            cwd=wd,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        (wd / "fastcap.log").write_text(r.stdout + r.stderr)
        # FastCap exits with a nonzero code even on success (the K&R main in the
        # ediloren/FastCap2 fork falls off the end; rc 2/3 observed) -> judge by
        # the capacitance matrix, exactly like the fasthenry backend judges by Zc.mat.
        if "CAPACITANCE MATRIX" not in r.stdout:
            raise RuntimeError(
                f"FastCap failed (rc={r.returncode}), see {wd / 'fastcap.log'}"
            )
        names, C = parse_output(r.stdout)
        want = self.conductor_names()
        idx = [
            next(i for i, n in enumerate(names) if n.split("%")[0].lower() == w.lower())
            for w in want
        ]
        return C[np.ix_(idx, idx)]


_UNITS = {
    "femtofarads": 1e-15,
    "picofarads": 1e-12,
    "nanofarads": 1e-9,
    "microfarads": 1e-6,
    "millifarads": 1e-3,
    "farads": 1.0,
}


def parse_output(txt: str):
    """Last 'CAPACITANCE MATRIX, <unit>' block → (names, C in F). Rows: '<name>%<group> <i> v1 v2 ...'.
    Wide matrices are printed in column blocks — handled by collecting all numbers per row index."""
    k = txt.rfind("CAPACITANCE MATRIX")
    block = txt[k:]
    unit = re.match(r"CAPACITANCE MATRIX,\s*(\w+)", block).group(1).lower()
    scale = _UNITS[unit]
    rows: dict[int, list] = {}
    names: dict[int, str] = {}
    for line in block.split("\n")[1:]:
        m = re.match(r"^(\S+)\s+(\d+)\s+(.*)$", line.strip())
        if not m:
            continue
        nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", m.group(3))
        if not nums:
            continue
        i = int(m.group(2))
        names[i] = m.group(1)
        rows.setdefault(i, []).extend(float(v) for v in nums)
    n = len(rows)
    C = np.array([rows[i][:n] for i in sorted(rows)]) * scale
    return [names[i] for i in sorted(names)], C


# ---------- panel generators (triangles, outward normals not required by FastCap) ----------


def icosphere(radius: float, center=(0, 0, 0), level: int = 3) -> np.ndarray:
    """Triangulated sphere (icosahedron subdivided `level` times, vertices projected) → (n, 3, 3)."""
    t = (1 + 5**0.5) / 2
    v = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        float,
    )
    f = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    tris = v[np.array(f)]
    tris /= np.linalg.norm(tris, axis=2, keepdims=True)
    for _ in range(level):
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = (a + b), (b + c), (c + a)
        ab, bc, ca = (
            x / np.linalg.norm(x, axis=1, keepdims=True) for x in (ab, bc, ca)
        )
        tris = np.concatenate(
            [
                np.stack(s, 1)
                for s in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
            ]
        )
    return tris * radius + np.asarray(center, float)


def disk(
    radius: float, z: float, nr: int = 12, nphi: int = 48, edge_ratio: float = 0.85
) -> np.ndarray:
    """Zero-thickness disk at height z, rings graded towards the edge (charge singularity) → triangles."""
    # ring radii: geometric refinement towards r = radius
    s = np.cumsum(edge_ratio ** np.arange(nr))
    r = np.concatenate([[0.0], radius * s / s[-1]])
    phi = np.linspace(0, 2 * np.pi, nphi + 1)
    out = []
    for i in range(nr):
        r0, r1 = r[i], r[i + 1]
        for j in range(nphi):
            p0, p1 = phi[j], phi[j + 1]
            A = (r0 * np.cos(p0), r0 * np.sin(p0), z)
            B = (r1 * np.cos(p0), r1 * np.sin(p0), z)
            Cc = (r1 * np.cos(p1), r1 * np.sin(p1), z)
            D = (r0 * np.cos(p1), r0 * np.sin(p1), z)
            if i == 0:
                out.append((A, B, Cc))
            else:
                out.append((A, B, Cc))
                out.append((A, Cc, D))
    return np.array(out)


def _spacing(n: int, graded: bool) -> np.ndarray:
    """0…1 in n intervals; graded = Chebyshev (cosine) clustering at both ends (edge charge singularity)."""
    i = np.arange(n + 1) / n
    return 0.5 * (1 - np.cos(np.pi * i)) if graded else i


def box(x0, y0, z0, dx, dy, dz, n=(1, 1, 1), graded: bool = False) -> np.ndarray:
    """Closed box surface as triangles, n = divisions per axis; graded=True clusters panels towards the edges
    (uniform panels on buried plates converged slowly, −3 % vs Elmer at 60×60)."""

    def face(o, u, v, nu, nv):
        tr = []
        su, sv = _spacing(nu, graded), _spacing(nv, graded)
        u, v = np.asarray(u, float), np.asarray(v, float)
        for i in range(nu):
            for j in range(nv):
                p = np.asarray(o) + u * su[i] + v * sv[j]
                a, b = u * (su[i + 1] - su[i]), v * (sv[j + 1] - sv[j])
                tr.append((p, p + a, p + a + b))
                tr.append((p, p + a + b, p + b))
        return tr

    o = np.array([x0, y0, z0], float)
    X, Y, Z = np.array([dx, 0, 0]), np.array([0, dy, 0]), np.array([0, 0, dz])
    nx, ny, nz = n
    t = []
    t += face(o, X, Y, nx, ny)
    t += face(o + Z, X, Y, nx, ny)
    t += face(o, X, Z, nx, nz)
    t += face(o + Y, X, Z, nx, nz)
    t += face(o, Y, Z, ny, nz)
    t += face(o + X, Y, Z, ny, nz)
    return np.array(t)


from power_electronics_mcp.core.runner import RunnerError, _resolve_bin


def run_fastcap_capacitance(
    t,
    conductors: list[dict],
    dielectrics: list[dict] | None = None,
    order: int = 2,
    tol: float = 1e-3,
):
    """Capacitance matrix via power_electronics_mcp.modules.layout.fastcap (FastCap2 boundary elements, card ).
    conductors: [{name, shape, ...}] in METRES - shape 'sphere' (radius_m, level), 'disk'
    (radius_m, z_m), 'box' (x0,y0,z0, dx,dy,dz) - each becomes one conductor of the C matrix.
    dielectrics: optional [{name, panels?, eps_ref, eps_other, ref}] - leave empty for free space
    (piecewise-constant dielectrics are the card's slow-converging case; thin PCB dielectrics are
    better served by elmer electrostatics). Returns the Maxwell capacitance matrix C in farad
    (rows/cols = conductor names); the two-terminal C of an isolated pair is
    (C11*C22 - C12^2)/(C11 + C22 + 2*C12)."""
    import re as _re
    import tempfile as _tempfile

    from power_electronics_mcp.engine.layout.backends.fastcap import (
        Problem,
        box,
        disk,
        icosphere,
    )

    _ident = _re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    def _num(v, what):
        try:
            f = float(v)
        except (TypeError, ValueError) as e:
            raise RunnerError(f"{what} must be a number, got {v!r}") from e
        if not np.isfinite(f):
            raise RunnerError(f"{what} must be finite, got {v!r}")
        return f

    if not conductors:
        raise RunnerError("conductors must be a non-empty list")
    if order < 1:
        raise RunnerError("order must be >= 1")
    if tol <= 0:
        raise RunnerError("tol must be > 0")
    names = []
    p = Problem()
    for c in conductors:
        name = c.get("name")
        if not _ident.fullmatch(str(name)):
            raise RunnerError(
                f"bad conductor name {name!r} (must match [A-Za-z_][A-Za-z0-9_]*)"
            )
        shape = c.get("shape")
        if shape == "sphere":
            rad = _num(c.get("radius_m"), "radius_m")
            lv = int(_num(c.get("level", 3), "level"))
            if rad <= 0:
                raise RunnerError(f"conductor {c!r}: radius_m must be > 0")
            if lv < 1 or lv > 5:
                raise RunnerError(f"conductor {c!r}: level must be in 1..5")
            pan = icosphere(rad, level=lv)
        elif shape == "disk":
            rad = _num(c.get("radius_m"), "radius_m")
            if rad <= 0:
                raise RunnerError(f"conductor {c!r}: radius_m must be > 0")
            pan = disk(rad, _num(c.get("z_m"), "z_m"))
        elif shape == "box":
            dx = _num(c.get("dx"), "dx")
            dy = _num(c.get("dy"), "dy")
            dz = _num(c.get("dz"), "dz")
            if not (dx > 0 and dy > 0 and dz > 0):
                raise RunnerError(f"conductor {c!r}: dx, dy, dz must all be > 0")
            pan = box(
                _num(c.get("x0"), "x0"),
                _num(c.get("y0"), "y0"),
                _num(c.get("z0"), "z0"),
                dx,
                dy,
                dz,
            )
        else:
            raise RunnerError(
                f"conductor {c!r}: shape must be 'sphere', 'disk' or 'box'"
            )
        if not np.all(np.isfinite(pan)):
            raise RunnerError(f"conductor {c!r}: panels not finite")
        p.conductor(str(name), pan)
        names.append(str(name))
    for d in dielectrics or []:
        name = d.get("name")
        if not _ident.fullmatch(str(name)):
            raise RunnerError(f"bad dielectric name {name!r}")
        ref = d.get("ref")
        if not isinstance(ref, (list, tuple)) or len(ref) != 3:
            raise RunnerError(
                f"dielectric {name!r}: ref must be [x, y, z] (interior point)"
            )
        p.dielectric(
            str(name),
            np.asarray(d.get("panels"), float),
            _num(d.get("eps_ref"), "eps_ref"),
            _num(d.get("eps_other"), "eps_other"),
            tuple(float(x) for x in ref),
        )
    fastcap = _resolve_bin("fastcap", "PEM_FASTCAP_PREFIX")
    if fastcap is None:
        return {
            "ok": False,
            "error": "fastcap binary not found (set PEM_FASTCAP_PREFIX or put fastcap on PATH; build per kb/tools/fastcap/build.sh)",
        }
    with _tempfile.TemporaryDirectory() as td:
        try:
            C = p.run(Path(td), exe=fastcap, order=order, tol=tol, timeout=300)
        except (RuntimeError, OSError) as e:
            return {"ok": False, "error": f"fastcap failed: {e}"}
    return {
        "ok": True,
        "C_farad": {
            a: {b: float(C[i, j]) for j, b in enumerate(names)}
            for i, a in enumerate(names)
        },
    }
