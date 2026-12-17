"""Guarded subprocess runner: list-argv only, pinned cwd, timeout, output cap."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_OUTPUT = 200_000


def _resolve_bin(name: str, prefix_env: str | None) -> str | None:
    """Locate an external solver binary: $<prefix_env>/bin/<name> then $<prefix_env>/<name>
    when the env var is set, otherwise search PATH. Returns the path or None."""
    base = os.environ.get(prefix_env) if prefix_env else None
    if base:
        base_p = Path(base)
        for cand in (base_p / "bin" / name, base_p / name):
            if cand.is_file():
                return str(cand)
    return shutil.which(name)


class RunnerError(RuntimeError):
    pass


@dataclass
class Result:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def text(self, cap: int = MAX_OUTPUT) -> str:
        parts = [self.stdout, self.stderr]
        out = "\n".join(p for p in parts if p)
        if len(out) > cap:
            out = out[:cap] + f"\n...[truncated {len(out) - cap} chars]"
        return out


def resolve_under(base: Path, rel: str, what: str) -> Path:
    base = base.resolve()
    candidate = (base / rel).resolve()
    if candidate != base and base not in candidate.parents:
        raise RunnerError(f"{what} escapes workspace: {rel}")
    return candidate


def run(
    argv: list[str],
    cwd: Path,
    timeout: float = 120.0,
    env_extra: dict[str, str] | None = None,
    check: bool = False,
) -> Result:
    if not argv:
        raise RunnerError("empty command")
    cwd = cwd.resolve()
    if not cwd.is_dir():
        raise RunnerError(f"cwd is not a directory: {cwd}")
    env = dict(os.environ)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.setdefault("LC_ALL", "C.UTF-8")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUNBUFFERED", "1")
    if env_extra:
        env.update(env_extra)
    try:
        p = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = (e.stderr or b"") if isinstance(e.stderr, bytes) else (e.stderr or "")
        raise RunnerError(
            f"timeout after {timeout:.0f}s: {shlex.join(argv)}\n"
            f"stdout: {out[-4000:]}\nstderr: {err[-4000:]}"
        ) from e
    except OSError as e:
        raise RunnerError(f"cannot run {argv[0]}: {e}") from e
    result = Result(p.returncode, p.stdout or "", p.stderr or "")
    if check and not result.ok:
        raise RunnerError(
            f"command failed ({result.returncode}): {shlex.join(argv)}\n{result.text()}"
        )
    return result
