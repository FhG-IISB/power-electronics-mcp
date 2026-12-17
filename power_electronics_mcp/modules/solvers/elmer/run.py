"""Run Elmer the safe way: fresh mesh conversion, SIF check before every run, log scan after, one Elmer job at a time.

    from power_electronics_mcp.modules.solvers.elmer import convert_mesh, solve
    convert_mesh("case.msh", "m")              # deletes an old m/ first (ElmerGrid never overwrites → stale geometry)
    solve("case.sif", ranks=1, log="run.log")  # raises SifError / ElmerRunError / ElmerBusy

Optional custom Elmer installation (e.g. MUMPS + Hypre + UMFPACK build): pass `elmer_prefix="~/opt/elmer-mumps"` or set
`PEM_ELMER_PREFIX`. Without either, the system Elmer (`/usr`) is used.

The lock file (<workspace>/.agents/state/elmer.lock, machine-wide for all projects/agents) works across the sandbox's separate process namespaces, where
`ps` cannot see a background Elmer job; a second concurrent prterun fails (PMIx) and stopping one job killed the other.
"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

from ...common.paths import kb_root
from .sifcheck import check, resolve_prefix

BAD_LOG = re.compile(
    r"ERROR::|Unknown specifier|System diverged|diverged over maximum|\bNaN\b", re.IGNORECASE
)
NOCONV_LOG = re.compile(
    r"did not converge|not converged to tolerance|Linear system did not converge", re.IGNORECASE
)


class SifError(RuntimeError):
    pass


class ElmerRunError(RuntimeError):
    pass


class ElmerBusy(RuntimeError):
    pass


def _bin(name: str, prefix: Path | None) -> str:
    if prefix is None:
        return name
    p = prefix / "bin" / name
    if not p.exists():
        raise FileNotFoundError(f"Elmer binary not found in prefix {prefix}: {p}")
    return str(p)


def _elmer_env(base: dict[str, str], prefix: Path | None) -> dict[str, str]:
    env = dict(base)
    if prefix is not None:
        env["ELMER_PREFIX"] = str(prefix)
        env["ELMER_HOME"] = str(prefix)
        libdir = str(prefix / "lib")
        elmlib = str(prefix / "lib" / "elmersolver")
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{libdir}:{elmlib}" + (f":{cur}" if cur else "")
    return env


def _lockfile() -> Path:
    """Machine-wide lock shared by ALL projects and agents (arcp-pcb-solenoid 2026-11-26: a per-project lock let a second agent start
    Elmer beside a running job): $PEM_ELMER_LOCK, else <workspace>/.agents/state/elmer.lock (first parent of $PRJ / cwd that has
    .agents/state), else the old per-project file."""
    env = os.environ.get("PEM_ELMER_LOCK")
    if env:
        p = Path(env)
    else:
        start = Path(os.environ.get("PRJ") or os.getcwd()).resolve()
        ws = next(
            (d for d in (start, *start.parents) if (d / ".agents" / "state").is_dir()),
            None,
        )
        prj = os.environ.get("PRJ")
        p = (
            ws / ".agents" / "state" / "elmer.lock"
            if ws
            else (Path(prj) / ".home" / "elmer.lock" if prj else Path(".elmer.lock"))
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def elmer_lock(wait: float = 0.0):
    """Exclusive Elmer lock; waits up to `wait` seconds for a running job (polling every 2 s), then raises ElmerBusy."""
    import time

    f = open(_lockfile(), "a+")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() - t0 >= wait:
                f.seek(0)
                raise ElmerBusy(
                    f"another Elmer job holds {f.name}: {f.read().strip()} — one Elmer job at a time the Elmer runner"
                )
            time.sleep(2.0)
    try:
        f.truncate(0)
        f.write(f"pid {os.getpid()} cwd {os.getcwd()}\n")
        f.flush()
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def partition(
    mdir: str | Path,
    n: int,
    cwd: str | Path | None = None,
    elmer_prefix: str | Path | None = None,
) -> Path:
    """METIS partitioning of an existing Elmer mesh dir (e.g. written directly by power_electronics_mcp.modules.magnetics.rev3d)."""
    cwd = Path(cwd or ".")
    pref = resolve_prefix(elmer_prefix)
    env = _elmer_env(os.environ, pref)
    subprocess.run(
        [
            _bin("ElmerGrid", pref),
            "2",
            "2",
            str(mdir),
            "-partdual",
            "-metiskway",
            str(n),
        ],
        cwd=cwd,
        check=True,
        stdout=subprocess.DEVNULL,
        env=env,
    )
    return cwd / mdir


def convert_mesh(
    msh: str | Path,
    out: str | Path = "m",
    partitions: int | None = None,
    cwd: str | Path | None = None,
    elmer_prefix: str | Path | None = None,
) -> Path:
    """gmsh .msh (v2.2) → Elmer mesh dir `out` (old dir removed first); optional METIS partitioning (serial conversion first,
    because the partitioning call writes no mesh.names)."""
    cwd = Path(cwd or ".").resolve()
    out_p = (cwd / out).resolve()
    if out_p.exists():
        if cwd not in out_p.parents or not (out_p / "mesh.header").exists():
            raise ValueError(
                f"refusing to delete {out_p}: not an Elmer mesh dir below {cwd}"
            )
        shutil.rmtree(out_p)
    pref = resolve_prefix(elmer_prefix)
    grid = _bin("ElmerGrid", pref)
    env = _elmer_env(os.environ, pref)
    subprocess.run(
        [grid, "14", "2", str(msh), "-autoclean", "-out", str(out)],
        cwd=cwd,
        check=True,
        stdout=subprocess.DEVNULL,
        env=env,
    )
    if partitions and partitions > 1:
        subprocess.run(
            [grid, "2", "2", str(out), "-partdual", "-metiskway", str(partitions)],
            cwd=cwd,
            check=True,
            stdout=subprocess.DEVNULL,
            env=env,
        )
    if not (out_p / "mesh.names").exists():
        raise ElmerRunError(f"{out_p}/mesh.names missing after conversion")
    return out_p


def solve(
    sif: str | Path,
    ranks: int = 1,
    log: str | Path | None = None,
    cwd: str | Path | None = None,
    allow_warnings: bool = True,
    timeout: float | None = None,
    wait: float = 1800.0,
    guard: bool = True,
    elmer_prefix: str | Path | None = None,
    check_convergence: bool = True,
    mag_check: dict | bool | None = None,
) -> Path:
    """Check the SIF, run ElmerSolver (ranks > 1: kb/tools/_setup/elmer_mpi), scan the log, and run automatic
    magnetics physics gates when applicable. Returns the log path.
    guard=True (default, resources rule): run under power_electronics_mcp.modules.common.sysguard — paused while the machine is > 90 % CPU/RAM, terminated at 95 % RAM,
    preferred OOM victim (protects desktop/IDE); guard messages go to <log>.guard. Never switch it off for long runs.
    elmer_prefix: optional prefix of a custom Elmer build (default: $PEM_ELMER_PREFIX or system Elmer).
    check_convergence=True (default): also fail on 'did not converge' log lines (even if Abort Not Converged = False).
    mag_check: None/True (default: auto physics gates for high-μr WhitneyAV runs with VTU output), dict (kwargs passed to
      power_electronics_mcp.modules.solvers.elmer.magcheck.check_magnetics_run), or False (skip field physics gates — log check still runs)."""
    cwd = Path(cwd or Path(sif).parent or ".").resolve()
    sif_p = (cwd / Path(sif).name) if not Path(sif).is_absolute() else Path(sif)
    pref = resolve_prefix(elmer_prefix)
    issues = check(sif_p, elmer_prefix=pref)
    for x in issues:
        print(f"[sifcheck] {sif_p.name}: {x}")
    errs = [x for x in issues if x.error] + (
        [] if allow_warnings else [x for x in issues if not x.error]
    )
    if errs:
        raise SifError(f"{sif_p}: " + "; ".join(map(str, errs)))
    if ranks > 6:
        raise ValueError("max 6 MPI ranks (resources rule)")
    if ranks == 1:
        cmd = ["nice", "-n", "10", _bin("ElmerSolver", pref), sif_p.name]
    else:
        _bin("ElmerSolver_mpi", pref)  # validate existence before taking the lock
        cmd = [str(kb_root() / "tools/_setup/elmer_mpi"), str(ranks), sif_p.name]
    log_p = Path(log) if log else sif_p.with_suffix(".log")
    log_p = log_p if log_p.is_absolute() else cwd / log_p
    env = _elmer_env(os.environ, pref)
    if ranks == 1:
        env.setdefault("OMP_NUM_THREADS", "12")
    with elmer_lock(wait), open(log_p, "w") as fh:
        if guard:
            from power_electronics_mcp.modules.common.sysguard import run_guarded

            g_p = log_p.with_name(log_p.name + ".guard")

            def glog(m, _p=g_p):
                with open(_p, "a") as f:
                    f.write(m + "\n")

            rc = run_guarded(
                cmd,
                log=glog,
                timeout=timeout,
                cwd=cwd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        else:
            rc = subprocess.run(
                cmd,
                cwd=cwd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=timeout,
            ).returncode
    txt = log_p.read_text(errors="replace")
    bad = [l for l in txt.splitlines() if BAD_LOG.search(l)]
    if check_convergence:
        bad += [l for l in txt.splitlines() if NOCONV_LOG.search(l)]
    if rc != 0 or bad or "ALL DONE" not in txt:
        tail = "\n".join(txt.splitlines()[-15:])
        raise ElmerRunError(
            f"Elmer run failed (rc {rc}), log {log_p}\n"
            + "\n".join(bad[:10])
            + "\n--- tail ---\n"
            + tail
        )
    if mag_check is not False:
        _run_mag_postcheck(sif_p, cwd, log_p, ranks, mag_check)
    return log_p


def _run_mag_postcheck(
    sif_p: Path, cwd: Path, log_p: Path, ranks: int, mag_check: dict | bool | None
) -> None:
    from .magcheck import (
        MagCheckReport,
        auto_core_coherence,
        check_energy,
        check_jfix_core_leakage,
        check_magnetics_run,
        check_solver_log,
        core_mesh_quality,
        find_vtu_files,
        load_elmer_field,
        parse_sif_magnetics,
    )

    if isinstance(mag_check, dict):
        kw = dict(mag_check)
        kw.setdefault("log_path", log_p)
        kw.setdefault("ranks", ranks)
        check_magnetics_run(**kw)
        return
    info = parse_sif_magnetics(sif_p, cwd)
    if not info or not info["high_mu_bodies"]:
        return
    vtus = find_vtu_files(info["mesh_dir"], prefix=info["vtu_prefix"], ranks=ranks)
    if not vtus:
        return
    field = load_elmer_field(vtus, info["body_map"], info["mu_r_map"])
    gates = [check_solver_log(log_p)]
    g_eta, m_eta = auto_core_coherence(field, core_bodies=info["high_mu_bodies"])
    gates.append(g_eta)
    g_jf, m_jf = check_jfix_core_leakage(field, core_bodies=info["high_mu_bodies"])
    gates.append(g_jf)
    g_en, m_en = check_energy(field, core_bodies=info["high_mu_bodies"])
    gates.extend(g_en)
    rep = MagCheckReport(
        all(g.passed for g in gates),
        gates,
        {
            "flux_coherence": m_eta,
            "jfix_core_leakage": m_jf,
            "energy": m_en,
            "core_mesh_quality": core_mesh_quality(
                field, core_bodies=info["high_mu_bodies"]
            ),
        },
    )
    rep.raise_if_failed()
