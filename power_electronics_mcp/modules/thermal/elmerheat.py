"""Elmer steady heat conduction on a power_electronics_mcp.modules.layout.stackmesh mesh — SIF writer, run via power_electronics_mcp.modules.solvers.elmer.solve, result reader.

    from power_electronics_mcp.modules.layout.stackmesh import Box, build
    from power_electronics_mcp.modules.thermal.elmerheat import HeatCase, BC
    info = build(boxes, domain, wd / "m", ...)                     # mm coordinates
    case = HeatCase(info, k={"cu": 385, "pcb": (0.8, 0.8, 0.3)},   # scalar or (kx, ky, kz) orthotropic
                    bcs=[BC("src", ["zmax:cu"], flux=1e5), BC("sink", ["zmin:al"], h=[(20, 5.0), (120, 8.0)], T_ext=40)],
                    probes=[(x, y, z), ...])
    res = case.run(wd)   # {"mean": {bc: T}, "load": {bc: W}, "probe": [T...], "log": path}

Conventions: coordinates in mm (Coordinate Scaling 0.001); temperatures in °C; flux in W/m² INTO the domain; h either a
number or a table [(T, h), ...] (Elmer interpolates linearly → nonlinear BC, iterated); body heat sources in W/m³ are
converted to Elmer's W/kg with an explicit density (a common pitfall). Mean temperatures per BC via SaveScalars
'boundary int mean' (AREA-weighted; plain 'boundary mean' averages nodes → biased low by edge refinement, −5 % in V0.3) with a mask; loads = 'Temperature Loads' boundary sum (heat leaving through Dirichlet/Robin BCs).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from power_electronics_mcp.modules.solvers.elmer import solve


@dataclass
class BC:
    name: str
    targets: (
        list  # boundary names from stackmesh info (exact) or prefixes ending with '*'
    )
    flux: float | None = None  # W/m² into the domain
    T: float | None = None  # fixed temperature °C
    h: float | list | None = None  # W/(m² K) or [(T °C, h), ...]
    T_ext: float = 40.0
    save: bool = True  # mean temperature + load of this BC


@dataclass
class HeatCase:
    info: dict
    k: dict  # body name -> scalar or (kx, ky, kz)
    bcs: list
    sources: dict = field(default_factory=dict)  # body name -> W/m³
    probes: list = field(default_factory=list)  # [(x, y, z) mm]
    tol: float = 1e-10
    max_nonlin: int = 60

    def _ids(self, targets):
        bn = self.info["boundaries"]
        ids = []
        for t in targets:
            ids += [
                i
                for n, i in bn.items()
                if (n.startswith(t[:-1]) if t.endswith("*") else n == t)
            ]
        if not ids:
            raise ValueError(f"no boundary matches {targets}; have {sorted(bn)}")
        return sorted(set(ids))

    def sif(self) -> str:
        bo = self.info["bodies"]
        nonlin = any(isinstance(b.h, (list, tuple)) for b in self.bcs)
        s = [
            'Header\n  Mesh DB "." "m"\nEnd',
            "Simulation\n  Coordinate System = Cartesian 3D\n  Coordinate Scaling = 0.001\n  Simulation Type = Steady state\n"
            '  Steady State Max Iterations = 1\n  Output Intervals = 1\n  Post File = "res.vtu"\nEnd',
            "Constants\nEnd",
        ]
        bf_id = {
            n: j + 1
            for j, n in enumerate(
                sorted((n for n in bo if n in self.sources), key=lambda n: bo[n])
            )
        }  # 1..n (E-NUM)
        for name, i in sorted(bo.items(), key=lambda x: x[1]):
            if name not in self.k and name != "air":
                raise ValueError(f"no conductivity for body '{name}'")
            kk = self.k.get(
                name, 0.026
            )  # background 'air' (stackmesh) defaults to still air
            kline = (
                f"  Heat Conductivity = Real {kk}"
                if np.isscalar(kk)
                else f"  Heat Conductivity(3,3) = Real {kk[0]} 0 0  0 {kk[1]} 0  0 0 {kk[2]}"
            )
            s.append(
                f"Body {i}\n  Target Bodies(1) = {i}\n  Equation = 1\n  Material = {i}\n"
                + (f"  Body Force = {bf_id[name]}\n" if name in self.sources else "")
                + "End"
            )
            s.append(f"Material {i}\n{kline}\n  Density = Real 1000.0\nEnd")
            if name in self.sources:
                s.append(
                    f"Body Force {bf_id[name]}\n  Heat Source = Real {self.sources[name] / 1000.0}\nEnd"
                )  # W/kg with ρ = 1000
        ns = 3 if self.probes else 2
        s.append(
            f"Equation 1\n  Active Solvers({ns}) = {' '.join(map(str, range(1, ns + 1)))}\nEnd"
        )
        s.append(
            'Solver 1\n  Equation = Heat Equation\n  Procedure = "HeatSolve" "HeatSolver"\n  Variable = Temperature\n'
            "  Calculate Loads = True\n  Linear System Solver = Iterative\n  Linear System Iterative Method = BiCGStab\n"
            "  Linear System Preconditioning = ILU0\n  Linear System Max Iterations = 20000\n"
            f"  Linear System Convergence Tolerance = {self.tol:g}\n"
            f"  Nonlinear System Max Iterations = {self.max_nonlin if nonlin else 2}\n"
            "  Nonlinear System Convergence Tolerance = 1e-8\nEnd"
        )
        saved = [b for b in self.bcs if b.save]
        lines = [
            'Solver 2\n  Exec Solver = After All\n  Equation = SaveScalars\n  Procedure = "SaveData" "SaveScalars"\n'
            '  Filename = "scalars.dat"'
        ]
        j = 1
        for b in saved:
            lines.append(
                f"  Variable {j} = Temperature\n  Operator {j} = boundary int mean\n  Mask Name {j} = mask_{b.name}"
            )
            lines.append(
                f"  Variable {j + 1} = Temperature Loads\n  Operator {j + 1} = boundary sum\n  Mask Name {j + 1} = mask_{b.name}"
            )
            j += 2
        s.append("\n".join(lines) + "\nEnd")
        if self.probes:
            pc = "  ".join(
                f"{x * 1e-3} {y * 1e-3} {z * 1e-3}" for x, y, z in self.probes
            )  # SCALED coords (m), nearest node
            s.append(
                'Solver 3\n  Exec Solver = After All\n  Equation = SaveProbes\n  Procedure = "SaveData" "SaveScalars"\n'
                f'  Filename = "probes.dat"\n  Variable 1 = Temperature\n  Save Coordinates({len(self.probes)},3) = {pc}\nEnd'
            )
        for i, b in enumerate(self.bcs, 1):
            ids = self._ids(b.targets)
            body = [
                f"Boundary Condition {i}",
                f"  Target Boundaries({len(ids)}) = {' '.join(map(str, ids))}",
            ]
            if b.flux is not None:
                body.append(f"  Heat Flux = Real {b.flux}")
            if b.T is not None:
                body.append(f"  Temperature = Real {b.T}")
            if b.h is not None:
                if isinstance(b.h, (list, tuple)):
                    tab = "\n".join(f"    {t} {h}" for t, h in b.h)
                    body.append(
                        f"  Heat Transfer Coefficient = Variable Temperature\n    Real\n{tab}\n    End"
                    )
                else:
                    body.append(f"  Heat Transfer Coefficient = Real {b.h}")
                body.append(f"  External Temperature = Real {b.T_ext}")
            if b.save:
                body.append(f"  mask_{b.name} = Logical True")
            s.append("\n".join(body) + "\nEnd")
        return "\n".join(s) + "\n"

    def run_transient(
        self,
        wd,
        rho_c: dict,
        t_first=1e-4,
        t_end=1e4,
        per_decade=6,
        T_init=None,
        order=2,
        log="run_tr.log",
        timeout=14400,
    ) -> dict:
        """Step response: sources on at t = 0, T(0) = T_init (default first Robin T_ext). BDF(order), dt constant within each decade
        (per_decade steps). rho_c: body → J/(m³ K) → Elmer 'Heat Capacity' = ρc/1000 (Density 1000 J… consistent with Heat Source).
        Returns {'t': [...], 'mean': {bc: [...]}} (rise above T_init). Linear BCs recommended (scalar h) for Z_th."""
        wd = Path(wd)
        T0 = (
            T_init
            if T_init is not None
            else next(b.T_ext for b in self.bcs if b.h is not None)
        )
        dec = np.arange(np.floor(np.log10(t_first)), np.ceil(np.log10(t_end)))
        sizes = [10.0**d * 9.0 / per_decade for d in dec]
        nsteps = [per_decade] * len(dec)
        # first interval covers 0 … 10^dec0 too: prepend t_first-sized steps up to 10^dec0
        n0 = max(1, int(round(10.0 ** dec[0] / t_first)))
        sizes = [10.0 ** dec[0] / n0] + sizes
        nsteps = [n0] + nsteps
        s = self.sif()
        s = s.replace(
            '  Simulation Type = Steady state\n  Steady State Max Iterations = 1\n  Output Intervals = 1\n  Post File = "res.vtu"\n',
            f"  Simulation Type = Transient\n  Timestepping Method = BDF\n  BDF Order = {order}\n"
            f"  Timestep Intervals({len(sizes)}) = {' '.join(str(n) for n in nsteps)}\n"
            f"  Timestep Sizes({len(sizes)}) = {' '.join(f'{x:.6g}' for x in sizes)}\n"
            f"  Steady State Max Iterations = 1\n  Output Intervals({len(sizes)}) = {' '.join(['0'] * len(sizes))}\n",
        )
        for name, i in self.info["bodies"].items():
            rc = rho_c.get(name, 1.2e3 if name == "air" else None)
            if rc is None:
                raise ValueError(f"rho_c missing for body {name}")
            s = s.replace(
                f"Material {i}\n",
                f"Material {i}\n  Heat Capacity = Real {rc / 1000.0}\n",
                1,
            )
        s = s.replace(
            "Equation 1\n",
            f"Initial Condition 1\n  Temperature = Real {T0}\nEnd\nEquation 1\n",
            1,
        )
        import re

        s = re.sub(
            r"(Body \d+\n  Target Bodies\(1\) = \d+\n)",
            r"\1  Initial Condition = 1\n",
            s,
        )
        a_ = "  Exec Solver = After All\n  Equation = SaveScalars\n"
        if s.count(a_) != 1:
            raise RuntimeError("SaveScalars block not found once")
        s = s.replace(
            a_, "  Exec Solver = After Timestep\n  Equation = SaveScalars\n", 1
        )
        (wd / "case_tr.sif").write_text(s)
        (wd / "scalars.dat").unlink(missing_ok=True)
        logp = solve("case_tr.sif", cwd=wd, log=log, timeout=timeout)
        rows = np.atleast_2d(np.loadtxt(wd / "scalars.dat"))
        t = np.cumsum(np.repeat(sizes, nsteps))[: rows.shape[0]]
        names = (wd / "scalars.dat.names").read_text().splitlines()
        cols = [l for l in names if ": boundary int mean: temperature" in l]
        res = {
            "t": [0.0] + t.tolist(),
            "mean": {},
            "log": str(logp),
            "sizes": sizes,
            "nsteps": nsteps,
        }
        saved = [b for b in self.bcs if b.save]
        for n, b in enumerate(saved):
            res["mean"][b.name] = [0.0] + (rows[:, 2 * n] - T0).tolist()
        if len(cols) != len(saved):
            raise RuntimeError(
                f"scalars columns {cols} vs saved BCs {[b.name for b in saved]}"
            )
        (wd / "result_tr.json").write_text(json.dumps(res, indent=1))
        return res

    def run(self, wd, log="run.log", timeout=7200) -> dict:
        wd = Path(wd)
        (wd / "case.sif").write_text(self.sif())
        for f in ("scalars.dat", "probes.dat"):
            (wd / f).unlink(missing_ok=True)
        logp = solve("case.sif", cwd=wd, log=log, timeout=timeout)
        vals = np.atleast_1d(np.loadtxt(wd / "scalars.dat")).ravel()
        res = {"mean": {}, "load": {}, "probe": [], "log": str(logp)}
        for n, b in enumerate([b for b in self.bcs if b.save]):
            res["mean"][b.name] = float(vals[2 * n])
            res["load"][b.name] = float(vals[2 * n + 1])
        if self.probes:
            pr = np.atleast_2d(np.loadtxt(wd / "probes.dat"))[-1]
            names = (wd / "probes.dat.names").read_text().splitlines()
            cols = [
                int(l.split(":")[0]) - 1
                for l in names
                if ": value: temperature at node" in l
            ]
            if len(cols) != len(self.probes):
                raise RuntimeError(
                    f"probe columns {cols} vs {len(self.probes)} probes (see probes.dat.names)"
                )
            res["probe"] = [float(pr[c]) for c in cols]
        (wd / "result.json").write_text(json.dumps(res, indent=1))
        return res
