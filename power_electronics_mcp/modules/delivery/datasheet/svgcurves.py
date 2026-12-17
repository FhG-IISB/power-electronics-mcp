"""Read vector curves from a datasheet page (pdftocairo -svg) instead of digitizing a bitmap.

Each stroked <path> is returned as a polyline in page coordinates (y downwards) together with
its stroke width and dash pattern. Cubic Béziers are sampled. Axis calibration is done by the
caller from grid lines (thin strokes) of the plot frame.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

_num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass
class Stroke:
    pts: np.ndarray  # (n, 2) page coordinates
    width: float
    dashed: bool
    style: dict


def _matrix(tr: str | None) -> np.ndarray:
    m = np.eye(3)
    if not tr:
        return m
    for name, args in re.findall(r"(\w+)\(([^)]*)\)", tr):
        v = [float(x) for x in re.findall(_num, args)]
        if name == "matrix":
            a, b, c, d, e, f = v
            t = np.array([[a, c, e], [b, d, f], [0, 0, 1]])
        elif name == "translate":
            t = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif name == "scale":
            sx = v[0]
            sy = v[1] if len(v) > 1 else sx
            t = np.diag([sx, sy, 1.0])
        else:
            raise ValueError(f"transform {name} not supported")
        m = m @ t
    return m


def _parse_d(d: str, nbez: int = 12) -> list[np.ndarray]:
    toks = re.findall(r"[MLCZHVmlczhv]|" + _num, d)
    subs, cur, p, i, cmd = [], [], np.zeros(2), 0, None
    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur:
                    cur.append(cur[0])
                    subs.append(np.array(cur))
                    cur = []
                continue
        if cmd == "M":
            if cur:
                subs.append(np.array(cur))
            p = np.array([float(toks[i]), float(toks[i + 1])])
            i += 2
            cur = [p]
            cmd = "L"
        elif cmd == "L":
            p = np.array([float(toks[i]), float(toks[i + 1])])
            i += 2
            cur.append(p)
        elif cmd == "C":
            c = [
                np.array([float(toks[i + 2 * k]), float(toks[i + 2 * k + 1])])
                for k in range(3)
            ]
            i += 6
            for s in np.linspace(0, 1, nbez + 1)[1:]:
                cur.append(
                    (1 - s) ** 3 * p
                    + 3 * (1 - s) ** 2 * s * c[0]
                    + 3 * (1 - s) * s**2 * c[1]
                    + s**3 * c[2]
                )
            p = c[2]
        else:
            raise ValueError(
                f"path command {cmd} not supported (absolute M/L/C/Z only)"
            )
    if cur:
        subs.append(np.array(cur))
    return subs


def strokes(svg_file: str) -> list[Stroke]:
    root = ET.parse(svg_file).getroot()
    out: list[Stroke] = []

    def walk(el, m):
        m = m @ _matrix(el.get("transform"))
        tag = el.tag.split("}")[-1]
        if tag == "path" and el.get("fill") == "none" and el.get("stroke-width"):
            for sub in _parse_d(el.get("d", "")):
                h = np.c_[sub, np.ones(len(sub))] @ m.T
                out.append(
                    Stroke(
                        h[:, :2],
                        float(el.get("stroke-width")),
                        el.get("stroke-dasharray") is not None,
                        dict(el.attrib),
                    )
                )
        for ch in el:
            walk(ch, m)

    walk(root, np.eye(3))
    return out


def log_axis(p0: float, p1: float, v0: float, v1: float):
    """Map page coordinate → value on a log axis given two reference positions."""
    a = (np.log10(v1) - np.log10(v0)) / (p1 - p0)
    return lambda p: 10 ** (np.log10(v0) + a * (np.asarray(p) - p0))
