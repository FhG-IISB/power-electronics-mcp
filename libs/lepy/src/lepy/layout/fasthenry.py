"""FastHenry 3.0.1 input writer, runner and Zc.mat parser (tool.fasthenry).

Model: nodes + rectangular segments (+ optional uniform ground planes); ports via `.external`.
Units in the written file: mm (σ in S/mm, card pitfall). The Python API takes SI (m, S/m) and converts.
run() returns the port impedance matrix Z(f) (complex, ohm); frequencies are log-spaced fmin…fmax with
ndec points/decade derived from len(freqs) — use the returned f, not the requested list.

Usage:
    m = Model(sigma=5.8e7)
    m.node("a", 0, 0, 0); m.node("b", 0.02, 0, 0)
    m.seg("a", "b", w=2e-3, h=35e-6, nw=9, nh=3)
    m.port("a", "b", name="p1")
    f, Z = m.run(workdir, freqs=[1e3, 1e6, 1e8])
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_MM = 1e3  # m → mm


@dataclass
class Plane:
    """Uniform ground plane (FastHenry G statement): rectangle given by 3 corners (SI), thickness, segments."""
    name: str
    c1: tuple
    c2: tuple
    c3: tuple
    thick: float
    seg1: int
    seg2: int
    sigma: float | None = None
    nhinc: int = 1
    nodes: dict = field(default_factory=dict)  # node name -> (x,y,z) on the plane (SI)
    holes: list = field(default_factory=list)  # raw FastHenry hole lines in mm, e.g. "hole rect (x1,y1,z1,x2,y2,z2)"


class Model:
    def __init__(self, sigma: float = 5.8e7, title: str = "lepy.layout model"):
        self.sigma = sigma
        self.title = title
        self.nodes: dict[str, tuple] = {}
        self.segs: list[str] = []
        self.planes: list[Plane] = []
        self.equiv: list[tuple] = []
        self.ports: list[tuple] = []

    def node(self, name: str, x: float, y: float, z: float):
        self.nodes[name] = (x, y, z)
        return name

    def seg(self, n1: str, n2: str, w: float, h: float, nw: int = 1, nh: int = 1,
            wdir: tuple | None = None, sigma: float | None = None, rw: float = 2.0, rh: float = 2.0, name: str | None = None):
        """Rectangular segment n1→n2, width w along wdir (default: FastHenry's choice ⟂ z), height h."""
        sname = name or f"E{len(self.segs) + 1}"
        s = f"{sname} N{n1} N{n2} w={w * _MM:.9g} h={h * _MM:.9g} nwinc={nw} nhinc={nh}"
        if nw > 1:
            s += f" rw={rw:g}"
        if nh > 1:
            s += f" rh={rh:g}"
        if wdir is not None:
            s += f" wx={wdir[0]:.9g} wy={wdir[1]:.9g} wz={wdir[2]:.9g}"
        if sigma is not None:
            s += f" sigma={sigma / _MM:.9g}"
        self.segs.append(s)
        return sname

    def plane(self, p: Plane):
        self.planes.append(p)

    def short(self, n1: str, n2: str):
        """Electrically join two nodes (.equiv)."""
        self.equiv.append((n1, n2))

    def port(self, n1: str, n2: str, name: str | None = None):
        self.ports.append((n1, n2, name or f"p{len(self.ports) + 1}"))

    def text(self, freqs) -> str:
        L = [f"* {self.title}", ".units mm", f".default sigma={self.sigma / _MM:.9g}"]
        for n, (x, y, z) in self.nodes.items():
            L.append(f"N{n} x={x * _MM:.9g} y={y * _MM:.9g} z={z * _MM:.9g}")
        for p in self.planes:
            s = (f"G{p.name} x1={p.c1[0]*_MM:.9g} y1={p.c1[1]*_MM:.9g} z1={p.c1[2]*_MM:.9g}"
                 f" x2={p.c2[0]*_MM:.9g} y2={p.c2[1]*_MM:.9g} z2={p.c2[2]*_MM:.9g}"
                 f" x3={p.c3[0]*_MM:.9g} y3={p.c3[1]*_MM:.9g} z3={p.c3[2]*_MM:.9g}"
                 f" thick={p.thick*_MM:.9g} seg1={p.seg1} seg2={p.seg2} nhinc={p.nhinc}")
            if p.sigma is not None:
                s += f" sigma={p.sigma / _MM:.9g}"
            L.append(s)
            for n, (x, y, z) in p.nodes.items():
                L.append(f"+ N{n} ({x*_MM:.9g},{y*_MM:.9g},{z*_MM:.9g})")
            for h in p.holes:
                L.append(f"+ {h}")
        L += self.segs
        for a, b in self.equiv:
            L.append(f".equiv N{a} N{b}")
        for a, b, _ in self.ports:
            L.append(f".external N{a} N{b}")
        # ONE .freq line only: FastHenry silently evaluates just the last of several .freq lines (switchcell-bot V0.1)
        freqs = np.atleast_1d(np.asarray(freqs, float))
        fmin, fmax = freqs.min(), freqs.max()
        if len(freqs) == 1 or fmax == fmin:
            L.append(f".freq fmin={fmin:.9g} fmax={fmin:.9g} ndec=1")
        else:
            ndec = max(1, round((len(freqs) - 1) / np.log10(fmax / fmin)))
            L.append(f".freq fmin={fmin:.9g} fmax={fmax:.9g} ndec={ndec}")
        L.append(".end")
        return "\n".join(L) + "\n"

    def run(self, workdir, freqs, exe: str = "fasthenry", timeout: float = 3600, extra_args=()):
        """Write model.inp, run FastHenry in workdir, return (f, Z[nf, np, np])."""
        wd = Path(workdir)
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "Zc.mat").unlink(missing_ok=True)
        (wd / "model.inp").write_text(self.text(freqs))
        if shutil.which(exe) is None:
            raise FileNotFoundError(f"{exe} not on PATH (copy kb/tools/_setup/fasthenry to tools/bin)")
        r = subprocess.run([exe, *extra_args, "model.inp"], cwd=wd, capture_output=True, text=True, timeout=timeout)
        (wd / "fasthenry.log").write_text(r.stdout + r.stderr)
        # FastHenry exits with a nonzero code even on success (rc 163 observed) → judge by Zc.mat + lines starting with error/fatal ("Error tolerance:" is normal output)
        if not (wd / "Zc.mat").exists() or re.search(r"^\s*(error|fatal)(?!\s+tolerance)", r.stdout + r.stderr, re.I | re.M):
            raise RuntimeError(f"FastHenry failed (rc={r.returncode}), see {wd / 'fasthenry.log'}")
        return parse_zc(wd / "Zc.mat")


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def parse_zc(path) -> tuple[np.ndarray, np.ndarray]:
    """Parse Zc.mat → (f, Z[nf, n, n]). Lines: 'Impedance matrix for frequency = F  n x n', then rows 'R +Xj ...'."""
    txt = Path(path).read_text()
    blocks = re.split(r"Impedance matrix for frequency\s*=\s*", txt)[1:]
    fs, Zs = [], []
    for b in blocks:
        head, *rows = b.strip().split("\n")
        m = re.match(rf"({_NUM})\s+(\d+)\s*x\s*(\d+)", head.strip())
        f, n = float(m.group(1)), int(m.group(2))
        Z = np.zeros((n, n), complex)
        for i in range(n):
            nums = [float(v) for v in re.findall(_NUM, rows[i].replace("j", " "))]
            Z[i] = np.array(nums[0::2]) + 1j * np.array(nums[1::2])
        fs.append(f)
        Zs.append(Z)
    return np.array(fs), np.array(Zs)


def rl(f, Z, i: int = 0, j: int = 0):
    """R and L of matrix entry (i, j) per frequency."""
    z = Z[:, i, j]
    return z.real, z.imag / (2 * np.pi * np.asarray(f))
