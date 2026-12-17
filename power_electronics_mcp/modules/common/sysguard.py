"""System guard — keep the WHOLE machine below a CPU and a RAM limit (default 90 % each) by throttling or pausing our own work.

Why: projects run next to each other (and next to the user's desktop). A job must never push the machine over the limit; it adapts
its own thread count and waits when other jobs need the machine.

What it measures (Linux /proc, system-wide even inside the sandbox / a separate PID namespace):
  CPU busy  = 1 − Δ(idle + iowait)/Δtotal of the `cpu` line in /proc/stat, as CPUs (× n_cpu)
  own CPU   = Δ(utime + stime) of /proc/self/stat (all threads) — or of a guarded child process group
  others    = busy − own  → allowed threads = floor(cpu_max·n_cpu − others), capped at threads_max
  RAM used  = 1 − MemAvailable/MemTotal (/proc/meminfo) — the kernel's own estimate of what is free without swapping

Two ways to use it:
1. In-process (numpy/scipy code with natural checkpoints, e.g. per GMRES iteration or per block):
       from power_electronics_mcp.modules.common.sysguard import SysGuard
       g = SysGuard(threads_max=4, log=print)        # cpu_max = mem_max = 0.90 default
       for block in blocks:
           g.check(need_bytes=est)                    # may lower threads (threadpoolctl) or sleep until there is room
           y = scipy.fft.fft2(x, workers=g.threads)   # pass g.threads to APIs that take a worker count
       print(g.summary())
   check() is cheap (~50 µs; CPU is re-evaluated at most every `interval` s). It cannot interrupt a running numpy call — place
   checkpoints so that one step takes ≪ the reaction time you want (seconds).
2. External program (FastHenry, ngspice, ElmerSolver, …): the child's process group is stopped (SIGSTOP) while the machine is over a limit
   and continued (SIGCONT) when there is room again:
        python -m power_electronics_mcp.modules.common.sysguard run [--cpu 90 --mem 90 --log guard.log] -- FastHenry cell.inp
        python -m power_electronics_mcp.modules.common.sysguard status                 # current CPU/RAM load, one line
   or `run_guarded([...])` from Python. Thread counts of an external program cannot be changed — set them at its start (env vars).

OOM protection (a kernel OOM with an UNguarded Elmer next to a guarded job):
- Every guarded job marks itself (and its children) as the preferred OOM victim (`/proc/<pid>/oom_score_adj` = 1000, allowed unprivileged)
  → if the RAM runs out anyway, the kernel kills a guarded job, not the desktop/IDE.
- `run_guarded` terminates its child group itself at `mem_kill` (default 95 %) — a paused job keeps its RAM, so pausing alone cannot
  stop a foreign process from filling the machine. The caller sees a non-zero exit code; scripts must be resumable.
- A guard protects only jobs that run under it: EVERY long job of every project runs guarded (power_electronics_mcp.modules.solvers.elmer.solve does it by default).
Limits of the method:
- Pausing does not FREE memory; it only stops growth. If others fill the RAM while we hold memory, we wait (and log) — by design.
  For big allocations call check(need_bytes=…) BEFORE allocating, so the job waits instead of pushing the machine over the limit.
- The guard cannot slow down other processes; if they alone exceed the limit, our job simply waits.
- Hysteresis `margin` (default 3 percentage points) avoids flapping between pause and resume.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

N_CPU = os.cpu_count() or 1
OOM_ADJ = 1000  # guarded jobs are the preferred OOM victims (protect desktop/IDE)


def prefer_oom_kill(pid: int | str = "self", adj: int = OOM_ADJ) -> bool:
    """Raise oom_score_adj of a process (never lowers it; unprivileged raise is allowed). Returns True on success."""
    try:
        path = f"/proc/{pid}/oom_score_adj"
        if int(open(path).read()) < adj:
            with open(path, "w") as f:
                f.write(str(adj))
        return True
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------- readers (/proc) ----------------------------------------------
def read_cpu() -> tuple[int, int]:
    """(total, idle) jiffies of all CPUs from /proc/stat (idle includes iowait)."""
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return sum(v[:8]), v[3] + v[
        4
    ]  # user nice system idle iowait irq softirq steal (guest is inside user)


def _stat_jiffies(path: str, children: bool = False) -> int:
    with open(path) as f:
        s = f.read()
    v = s[s.rfind(")") + 2 :].split()  # fields after the comm (comm may contain spaces)
    j = int(v[11]) + int(v[12])  # utime stime (fields 14, 15)
    if children:
        j += int(v[13]) + int(v[14])  # cutime cstime (waited-for children)
    return j


def read_self_cpu() -> int:
    """utime + stime jiffies of this process (all threads)."""
    return _stat_jiffies("/proc/self/stat")


def _proc_table() -> dict:
    """pid → (ppid, pgrp, jiffies incl. reaped children) of all visible processes."""
    t = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            v = s[s.rfind(")") + 2 :].split()
            t[int(d)] = (
                int(v[1]),
                int(v[2]),
                int(v[11]) + int(v[12]) + int(v[13]) + int(v[14]),
            )
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            continue
    return t


def job_pids(pgid: int, table: dict | None = None) -> set:
    """Processes of a guarded job: its process group PLUS all descendants of its leader (pid = pgid). mpirun puts every MPI rank
    into its own process group → signalling the group alone would miss the ranks."""
    t = table if table is not None else _proc_table()
    pids = {p for p, (_, g, _) in t.items() if g == pgid} | (
        {pgid} if pgid in t else set()
    )
    grew = True
    while grew:
        new = {p for p, (pp, _, _) in t.items() if pp in pids and p not in pids}
        pids |= new
        grew = bool(new)
    return pids


def read_group_cpu(pgid: int) -> int:
    """utime + stime (+ reaped children) of all processes of the job (process group pgid + descendants of its leader)."""
    t = _proc_table()
    return sum(t[p][2] for p in job_pids(pgid, t))


def signal_job(pgid: int, sig) -> None:
    """Send sig to the process group and to every descendant of its leader (MPI ranks in own groups)."""
    for pid in job_pids(pgid):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def read_mem() -> tuple[int, int]:
    """(MemTotal, MemAvailable) in bytes."""
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                d[k] = int(v.split()[0]) * 1024
            if len(d) == 2:
                break
    return d["MemTotal"], d["MemAvailable"]


def status(sample: float = 1.0) -> dict:
    """Current system load: CPU busy fraction over `sample` s, RAM used fraction."""
    a = read_cpu()
    time.sleep(sample)
    b = read_cpu()
    mt, ma = read_mem()
    dt = max(b[0] - a[0], 1)
    return dict(
        cpu=1 - (b[1] - a[1]) / dt,
        mem=1 - ma / mt,
        mem_total=mt,
        mem_avail=ma,
        n_cpu=N_CPU,
    )


# ---------------------------------------------------------------- decision logic (pure) ----------------------------------------
def allowed_threads(
    others_cpus: float, n_cpu: int, cpu_max: float, threads_max: int
) -> int:
    """Threads we may use so that others + ours ≤ cpu_max·n_cpu (≤ 0 → pause)."""
    return min(threads_max, math.floor(cpu_max * n_cpu - others_cpus + 1e-9))


def mem_ok(total: int, avail: int, need: int, mem_max: float) -> bool:
    """True if allocating `need` more bytes keeps RAM use ≤ mem_max."""
    return (total - avail + need) <= mem_max * total


# ---------------------------------------------------------------- in-process guard ---------------------------------------------
def _env_threads() -> int:
    for k in ("PEEC_THREADS", "SYSGUARD_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return N_CPU


@dataclass
class SysGuard:
    cpu_max: float = 0.90  # fraction of the whole machine (all logical CPUs)
    mem_max: float = 0.90  # fraction of MemTotal
    threads_max: int = (
        0  # 0 → env (PEEC_THREADS / SYSGUARD_THREADS / OMP_NUM_THREADS) or n_cpu
    )
    interval: float = 1.0  # s: CPU re-evaluated at most this often
    poll: float = 2.0  # s: sleep step while paused
    margin: float = 0.03  # hysteresis (fraction of machine / of RAM) for resuming
    max_wait: float | None = (
        None  # s: raise TimeoutError if a single pause lasts longer (None = wait forever)
    )
    log: object = None  # callable(str) or None
    apply_blas: bool = (
        True  # set BLAS/OpenMP pools via threadpoolctl when the thread count changes
    )
    blas_max: int = 0  # cap of the BLAS/OpenMP pools (0 → env SYSGUARD_BLAS_THREADS, else = threads). OpenBLAS threads
    # spin-wait after a call and burn CPU next to FFT workers: threads + blas_max ≤ thread limit
    oom_prefer: bool = (
        True  # mark this process as preferred OOM victim (protects desktop/IDE)
    )
    n_cpu: int = N_CPU
    # injectable readers / clock (tests)
    _read_cpu: object = read_cpu
    _read_own: object = read_self_cpu
    _read_mem: object = read_mem
    _sleep: object = time.sleep
    _time: object = time.monotonic
    stats: dict = field(
        default_factory=lambda: dict(
            checks=0,
            cpu_pauses=0,
            cpu_paused_s=0.0,
            mem_pauses=0,
            mem_paused_s=0.0,
            min_threads=None,
            changes=0,
        )
    )

    def __post_init__(self):
        if not self.threads_max:
            self.threads_max = _env_threads()
        self.threads = self.threads_max
        self._t = self._time()
        self._c = self._read_cpu()
        self._o = self._read_own()
        self._ctl = None
        self._apply(self.threads, force=True)
        if self.oom_prefer:
            prefer_oom_kill()

    # -- helpers
    def _say(self, msg):
        if self.log:
            self.log(f"[sysguard {time.strftime('%H:%M:%S')}] {msg}")

    def _apply(self, n, force=False):
        if n == self.threads and not force:
            return
        old = self.threads
        self.threads = n
        s = self.stats
        s["min_threads"] = n if s["min_threads"] is None else min(s["min_threads"], n)
        if not force:
            s["changes"] += 1
            self._say(f"threads {old} → {n}")
        if self.apply_blas:
            try:
                from threadpoolctl import threadpool_limits

                bm = (
                    self.blas_max
                    or int(os.environ.get("SYSGUARD_BLAS_THREADS", "0") or 0)
                    or n
                )
                self._ctl = threadpool_limits(limits=min(n, bm))
            except ImportError:
                pass

    def _measure(self):
        """(busy CPUs, own CPUs) since the last measurement; resets the window."""
        t, c, o = self._time(), self._read_cpu(), self._read_own()
        dt = c[0] - self._c[0]
        if dt <= 0:
            return None
        busy = (1 - (c[1] - self._c[1]) / dt) * self.n_cpu
        own = (o - self._o) / (dt / self.n_cpu)
        self._t, self._c, self._o = t, c, o
        return busy, min(own, busy)

    def others(self) -> float | None:
        m = self._measure()
        return None if m is None else max(m[0] - m[1], 0.0)

    # -- public
    def check(self, need_bytes: int = 0, label: str = "") -> int:
        """Checkpoint: wait for RAM headroom for `need_bytes`, adapt the thread count to the CPU load, pause if no CPU is free.
        Returns the thread count to use for the next step."""
        self.stats["checks"] += 1
        self._check_mem(need_bytes, label)
        if self._time() - self._t >= self.interval:
            oth = self.others()
            if oth is not None:
                n = allowed_threads(oth, self.n_cpu, self.cpu_max, self.threads_max)
                if n < 1:
                    n = self._pause_cpu(oth, label)
                self._apply(n)
        return self.threads

    def _check_mem(self, need, label):
        mt, ma = self._read_mem()
        if mem_ok(mt, ma, need, self.mem_max):
            return
        t0 = self._time()
        self.stats["mem_pauses"] += 1
        self._say(
            f"PAUSE RAM {label}: used {1 - ma / mt:.1%} + need {need / 2**30:.2f} GB > {self.mem_max:.0%}"
        )
        last = t0
        while not mem_ok(mt, ma, need, self.mem_max - self.margin):
            self._timeout(t0, "RAM")
            self._sleep(self.poll)
            mt, ma = self._read_mem()
            if self._time() - last > 60:
                last = self._time()
                self._say(f"  still waiting for RAM: used {1 - ma / mt:.1%}")
        dt = self._time() - t0
        self.stats["mem_paused_s"] += dt
        self._say(f"RESUME RAM after {dt:.0f} s: used {1 - ma / mt:.1%}")
        # a long pause distorts the CPU window → restart it
        self._t, self._c, self._o = self._time(), self._read_cpu(), self._read_own()

    def _pause_cpu(self, oth, label):
        t0 = self._time()
        self.stats["cpu_pauses"] += 1
        self._say(
            f"PAUSE CPU {label}: others {oth:.1f}/{self.n_cpu} CPUs ≥ {self.cpu_max:.0%}"
        )
        last = t0
        while True:
            self._timeout(t0, "CPU")
            self._sleep(self.poll)
            oth = self.others()
            if oth is None:
                continue
            n = allowed_threads(
                oth, self.n_cpu, self.cpu_max - self.margin, self.threads_max
            )
            if n >= 1:
                break
            if self._time() - last > 60:
                last = self._time()
                self._say(f"  still waiting for CPU: others {oth:.1f} CPUs")
        dt = self._time() - t0
        self.stats["cpu_paused_s"] += dt
        self._say(
            f"RESUME CPU after {dt:.0f} s with {n} threads (others {oth:.1f} CPUs)"
        )
        return n

    def _timeout(self, t0, what):
        if self.max_wait is not None and self._time() - t0 > self.max_wait:
            raise TimeoutError(f"sysguard: waited > {self.max_wait} s for {what}")

    def summary(self) -> str:
        s = self.stats
        return (
            f"sysguard: {s['checks']} checks, threads {self.threads_max} → min {s['min_threads']} ({s['changes']} changes), "
            f"CPU pauses {s['cpu_pauses']} ({s['cpu_paused_s']:.0f} s), RAM pauses {s['mem_pauses']} ({s['mem_paused_s']:.0f} s)"
        )


# ---------------------------------------------------------------- external processes -------------------------------------------
def run_guarded(
    cmd,
    cpu_max=0.90,
    mem_max=0.90,
    poll=2.0,
    margin=0.03,
    log=None,
    n_cpu=N_CPU,
    mem_kill=0.95,
    oom_prefer=True,
    timeout=None,
    **popen_kw,
) -> int:
    """Run cmd in its own process group; SIGSTOP the group while CPU or RAM of the machine is over the limit, SIGCONT when there
    is room again (CPU: others + the child's recent usage ≤ cpu_max − margin; RAM: used ≤ mem_max − margin). At RAM ≥ mem_kill the
    group is terminated (SIGTERM, then SIGKILL) before the kernel OOM killer hits the desktop. Returns the exit code."""
    say = (
        (lambda m: log(f"[sysguard {time.strftime('%H:%M:%S')}] {m}"))
        if log
        else (lambda m: None)
    )
    pre = popen_kw.pop("preexec_fn", None)

    def _pre():
        if oom_prefer:
            prefer_oom_kill()  # inherited by all children (MPI ranks)
        if pre:
            pre()

    p = subprocess.Popen(cmd, start_new_session=True, preexec_fn=_pre, **popen_kw)
    pg = p.pid
    t_start = time.monotonic()
    c0, g0 = read_cpu(), read_group_cpu(pg)
    child_cpus = 1.0
    stopped = False
    t_stop = 0.0
    paused = 0.0
    warned = False
    budget = (cpu_max - margin) * n_cpu
    try:
        while p.poll() is None:
            time.sleep(poll)
            if timeout is not None and time.monotonic() - t_start > timeout:
                say(f"TIMEOUT pgid {pg} after {timeout:.0f} s")
                raise subprocess.TimeoutExpired(
                    cmd, timeout
                )  # finally: CONT + TERM of the whole job
            c1, g1 = read_cpu(), read_group_cpu(pg)
            dt = max(c1[0] - c0[0], 1)
            busy = (1 - (c1[1] - c0[1]) / dt) * n_cpu
            own = (g1 - g0) / (dt / n_cpu)
            c0, g0 = c1, g1
            oth = max(busy - own, 0.0)
            mt, ma = read_mem()
            mem = 1 - ma / mt
            if mem_kill and mem >= mem_kill:
                say(
                    f"KILL pgid {pg}: RAM {mem:.0%} ≥ {mem_kill:.0%} (hard limit, protects desktop/IDE)"
                )
                try:
                    signal_job(pg, signal.SIGCONT)
                    signal_job(pg, signal.SIGTERM)
                    try:
                        p.wait(10)
                    except subprocess.TimeoutExpired:
                        signal_job(pg, signal.SIGKILL)
                        p.wait()
                except ProcessLookupError:
                    p.wait()
                say(f"exit {p.returncode} (killed at RAM limit)")
                return p.returncode if p.returncode else 137
            if not stopped:
                child_cpus = max(own, 0.5)
                if child_cpus > budget and not warned:
                    warned = True
                    say(
                        f"WARN pgid {pg}: the job alone uses {own:.1f} CPUs > budget {budget:.1f} → lower its thread count "
                        f"(pausing cannot fix this; the guard now only duty-cycles it)"
                    )
                if busy > cpu_max * n_cpu or mem > mem_max:
                    signal_job(pg, signal.SIGSTOP)
                    stopped = True
                    t_stop = time.monotonic()
                    say(
                        f"STOP pgid {pg}: CPU {busy / n_cpu:.0%} (child {own:.1f} CPUs), RAM {mem:.0%}"
                    )
            else:
                # a job that alone exceeds the budget would never be continued (deadlock) → count it at most
                # with half the budget: continue as soon as the OTHERS leave room; the stop/continue cycle then caps its mean share
                if (
                    oth + min(child_cpus, 0.5 * budget) <= budget
                    and mem <= mem_max - margin
                ):
                    signal_job(pg, signal.SIGCONT)
                    stopped = False
                    paused += time.monotonic() - t_stop
                    say(
                        f"CONT pgid {pg} after {time.monotonic() - t_stop:.0f} s: others {oth:.1f} CPUs, RAM {mem:.0%}"
                    )
        say(f"exit {p.returncode}, paused {paused:.0f} s in total")
        return p.returncode
    finally:
        if p.poll() is None:  # interrupted: never leave a stopped group behind
            try:
                signal_job(pg, signal.SIGCONT)
                signal_job(pg, signal.SIGTERM)
            except ProcessLookupError:
                pass


# ------------------------------------------------------------------------------------------------------------------- GPU
def find_gpu_card(root: str = "/sys/class/drm") -> str:
    """sysfs device dir of the GPU with the largest VRAM (the compute GPU; on a desktop this is typically also the display GPU)."""
    best, size = None, -1
    for c in sorted(os.listdir(root)):
        d = os.path.join(root, c, "device", "mem_info_vram_total")
        if c.startswith("card") and "-" not in c and os.path.exists(d):
            v = int(open(d).read())
            if v > size:
                best, size = os.path.dirname(d), v
    if best is None:
        raise RuntimeError("no amdgpu card with mem_info_vram_total in " + root)
    return best


def read_gpu(dev: str) -> tuple[int, int, int]:
    """(vram_used, vram_total, busy %) of the whole GPU from sysfs (all processes incl. desktop/games)."""
    rd = lambda n: int(open(os.path.join(dev, n)).read())
    return rd("mem_info_vram_used"), rd("mem_info_vram_total"), rd("gpu_busy_percent")


@dataclass
class GpuGuard:
    """Guard for GPU jobs (the display GPU keeps headroom; interactive/other GPU work has priority).
    - own VRAM ≤ own_max × total (default ½; also set as a hard cap: torch.cuda.set_per_process_memory_fraction(own_max))
    - whole GPU VRAM incl. others ≤ total_max × total before a new allocation (default 80 %), else pause
    - foreign GPU load: sampled while OUR work is idle (call check() between batches, after synchronize); busy > busy_max → pause
      until it stays below busy_max − margin (game / video → our job waits)
    - step time: a batch longer than step_max s is logged as WARN (kernels must stay ≪ 1 s; the display must not freeze)
    Call check(need_bytes=…, own_bytes=…) between batches; own_bytes = torch.cuda.memory_reserved()."""

    own_max: float = 0.5
    total_max: float = 0.80  # whole GPU incl. desktop/video/browser (idle desktop 1.5 GB/5 %, more while watching)
    busy_max: float = 30.0  # % GPU busy while we are idle → someone else uses the GPU
    margin: float = 10.0
    step_max: float = 0.5  # s
    poll: float = 2.0
    samples: int = 3  # busy samples (sysfs value is a short-window average)
    max_wait: float | None = None
    log: object = None
    dev: str | None = None
    _read: object = read_gpu
    _sleep: object = time.sleep
    _time: object = time.monotonic
    stats: dict = field(
        default_factory=lambda: dict(
            checks=0, pauses=0, paused_s=0.0, warn_steps=0, max_step_s=0.0
        )
    )

    def __post_init__(self):
        self.dev = self.dev or find_gpu_card()
        self._t_last = None

    def _say(self, m):
        if self.log:
            self.log(f"[gpuguard {time.strftime('%H:%M:%S')}] {m}")

    def busy(self) -> float:
        vals = []
        for i in range(self.samples):
            vals.append(self._read(self.dev)[2])
            if i + 1 < self.samples:
                self._sleep(0.05)
        return min(
            vals
        )  # min: our own last kernel may still be counted in the first sample

    def start(self):
        """Mark the start of a timed GPU step (step_done measures from here or from the last step_done/check)."""
        self._t_last = self._time()

    def step_done(self, label=""):
        """Call after each batch (after torch.cuda.synchronize()): checks the step time. Without a preceding start()/check()/step_done()
        nothing is measured (CPU work between steps must not count as GPU step time — false WARN 1.8 s)."""
        now = self._time()
        if self._t_last is not None:
            dt = now - self._t_last
            self.stats["max_step_s"] = max(self.stats["max_step_s"], dt)
            if dt > self.step_max:
                self.stats["warn_steps"] += 1
                self._say(
                    f"WARN step {label} took {dt:.2f} s > {self.step_max} s → smaller batches"
                )
        self._t_last = None

    def check(self, need_bytes: int = 0, own_bytes: int = 0, label: str = ""):
        self.stats["checks"] += 1
        used, total, _ = self._read(self.dev)
        if own_bytes + need_bytes > self.own_max * total:
            raise MemoryError(
                f"GPU job would hold {(own_bytes + need_bytes) / 2**30:.2f} GB > {self.own_max:.0%} of "
                f"{total / 2**30:.1f} GB VRAM ({label}) → smaller batches"
            )
        t0 = None
        while True:
            used, total, _ = self._read(self.dev)
            b = self.busy()
            lim_b = self.busy_max - (self.margin if t0 else 0.0)
            lim_m = self.total_max - (0.03 if t0 else 0.0)
            ok = b <= lim_b and (used + need_bytes) <= lim_m * total
            if ok:
                if t0 is not None:
                    dt = self._time() - t0
                    self.stats["paused_s"] += dt
                    self._say(
                        f"resume after {dt:.0f} s: busy {b:.0f} %, VRAM {used / total:.0%} ({label})"
                    )
                self._t_last = (
                    self._time()
                )  # pause is not step time; the step starts after the check
                return
            if t0 is None:
                t0 = self._time()
                self.stats["pauses"] += 1
                self._say(
                    f"pause: GPU busy {b:.0f} % (others) / VRAM {used / total:.0%} + need {need_bytes / 2**30:.2f} GB ({label})"
                )
            if self.max_wait is not None and self._time() - t0 > self.max_wait:
                raise TimeoutError(f"GPU not free for {self.max_wait:.0f} s ({label})")
            self._sleep(self.poll)

    def summary(self) -> str:
        s = self.stats
        return (
            f"gpuguard: {s['checks']} checks, {s['pauses']} pauses ({s['paused_s']:.0f} s), max step {s['max_step_s']:.2f} s, "
            f"{s['warn_steps']} slow steps"
        )


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(
         prog="python -m power_electronics_mcp.modules.common.sysguard", description=__doc__.split("\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="print current CPU/RAM load")
    r = sub.add_parser(
        "run",
        help="run a command under the guard (SIGSTOP/SIGCONT of its process group)",
    )
    r.add_argument(
        "--cpu",
        type=float,
        default=90.0,
        help="CPU limit of the whole machine in %% (default 90)",
    )
    r.add_argument(
        "--mem", type=float, default=90.0, help="RAM limit in %% (default 90)"
    )
    r.add_argument(
        "--kill",
        type=float,
        default=95.0,
        help="terminate the command at this RAM %% (default 95, 0 = never)",
    )
    r.add_argument("--poll", type=float, default=2.0)
    r.add_argument(
        "--log",
        default=None,
        help="append guard messages to this file (default stderr)",
    )
    r.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        s = status()
        print(
            f"CPU {s['cpu']:.1%} of {s['n_cpu']} · RAM {s['mem']:.1%} of {s['mem_total'] / 2**30:.1f} GB "
            f"({s['mem_avail'] / 2**30:.1f} GB available)"
        )
        return 0
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("run: command missing (use: run -- prog args)")
    if a.log:

        def log(m, _p=a.log):
            with open(_p, "a") as f:
                f.write(m + "\n")
    else:

        def log(m):
            print(m, file=sys.stderr, flush=True)

    return run_guarded(
        cmd, a.cpu / 100, a.mem / 100, a.poll, log=log, mem_kill=a.kill / 100
    )


if __name__ == "__main__":
    sys.exit(main())
