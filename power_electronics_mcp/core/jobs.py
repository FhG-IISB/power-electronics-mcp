"""Jobs: submit / status / result for long-running tool calls.

Tools stay synchronous by default; jobs.py is the optional async escape hatch
for runs that take minutes to hours (3D Elmer, ngspice sweeps). submit() hands
a callable to a worker thread with a monotonic timeout; status() and result()
poll the Job. In-memory only, no persistence, short ids.

Example:
    j = submit(lambda: t.elmer_magnetics(...), kind="elmer", timeout=3600)
    while status(j).status == "running": ...
    out = result(j)  # blocks until done; raises JobFailed on thread error
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

JobStatus = str  # "pending" | "running" | "done" | "failed"

_lock = threading.Lock()
_jobs: dict[str, Job] = {}


class JobNotFound(KeyError):
    pass


class JobFailed(RuntimeError):
    def __init__(self, job_id: str, error: str):
        super().__init__(f"job {job_id} failed: {error}")
        self.job_id = job_id
        self.error = error


@dataclass
class Job:
    id: str
    kind: str
    status: JobStatus = "pending"
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None

    @property
    def elapsed(self) -> float | None:
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return end - self.created_at


def _worker(
    job_id: str, fn: Callable[[], dict[str, Any]], timeout: float | None
) -> None:
    with _lock:
        job = _jobs[job_id]
        job.status = "running"
        job.started_at = time.monotonic()
    try:
        # run with a monotonic deadline; the runner's own subprocess timeout
        # stays the primary guard for processes, this is the outer backstop
        deadline = time.monotonic() + timeout if timeout else None
        result = fn()
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f"job {job_id} exceeded {timeout}s")
        with _lock:
            j = _jobs[job_id]
            j.status = "done"
            j.result = result
            j.finished_at = time.monotonic()
    except BaseException as e:  # noqa: BLE001 - capture everything into the job
        with _lock:
            j = _jobs[job_id]
            j.status = "failed"
            j.error = f"{type(e).__name__}: {e}"
            j.finished_at = time.monotonic()


def submit(
    fn: Callable[[], dict[str, Any]],
    *,
    kind: str = "tool",
    timeout: float | None = None,
) -> str:
    """Start fn in a worker thread; returns the job id. fn must return the
    tool-result dict convention (it is not logged again)."""
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = Job(id=job_id, kind=kind)
    t = threading.Thread(target=_worker, args=(job_id, fn, timeout), daemon=True)
    t.start()
    return job_id


def status(job_id: str) -> Job:
    with _lock:
        j = _jobs.get(job_id)
        if j is None:
            raise JobNotFound(job_id)
        return Job(**vars(j))  # snapshot copy


def result(job_id: str, *, timeout: float | None = None) -> dict[str, Any]:
    """Block until the job finishes and return its result dict. Raises
    JobFailed (or JobNotFound) on failure; `timeout` bounds the wait."""
    deadline = time.monotonic() + timeout if timeout else None
    while True:
        j = status(job_id)
        if j.status == "done":
            return dict(j.result or {})
        if j.status == "failed":
            raise JobFailed(job_id, j.error or "unknown error")
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f"job {job_id} still {j.status} after {timeout}s")
        time.sleep(0.1)


def cancel(job_id: str) -> Job:
    """Mark a job as failed with 'cancelled' (the worker thread is detached; a
    hard kill of the underlying solver is out of scope here)."""
    with _lock:
        j = _jobs[job_id]
        j.status = "failed"
        j.error = "cancelled"
        j.finished_at = time.monotonic()
        return Job(**vars(j))
