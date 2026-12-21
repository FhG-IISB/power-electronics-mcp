"Shared tool infrastructure: audit logging, output-dir gating, binary/error helpers."

from __future__ import annotations

from pathlib import Path

import numpy as np

from power_electronics_mcp.core.runner import RunnerError


def _require_out_dir(out_dir: str, kb: Path) -> Path:
    """Validate a caller-supplied output dir: absolute, outside the knowledge base. The KB must
    stay clean (check_kb); this is the only sanctioned file-write vector in the server."""
    p = Path(out_dir).expanduser()
    if not p.is_absolute():
        raise RunnerError(f"out_dir must be an absolute path, got {out_dir!r}")
    if p.resolve().is_relative_to(kb.resolve()):
        raise RunnerError(f"out_dir must be outside the knowledge base ({kb})")
    return p


def _safe_dest(out_dir: Path, name: str) -> Path:
    """Resolve a final artifact path inside out_dir and refuse any escape: name must be a single
    path component, and neither the destination nor any ancestor may be a symlink (a symlinked
    artifact would follow the link and write outside out_dir)."""
    n = Path(name)
    if n.is_absolute() or len(n.parts) != 1 or n.name in ("", ".", ".."):
        raise RunnerError(
            f"artifact name must be a single file component, got {name!r}"
        )
    dest = (out_dir.resolve() / n.name).resolve()
    if not dest.is_relative_to(out_dir.resolve()):
        raise RunnerError(f"artifact {name!r} escapes out_dir")
    probe = dest
    while probe != out_dir.resolve().parent:
        if probe.is_symlink():
            raise RunnerError(
                f"artifact {name!r} is a symlink - refusing to write through it"
            )
        probe = probe.parent
    return dest


def _np(v):
    return None if v is None else float(np.ravel(v)[0])


_EXTRA_FOR_MODULE = {
    "gmsh": "field",
    "meshio": "field",
    "kiutils": "kicad",
    "pyvista": "render",
    "pdfplumber": "datasheet",
    "tables": "datasheet",
    "PyOpenMagnetics": "openmagnetics",
}


def _missing_extra_message(fn_name: str, err: ImportError) -> str:
    extra = _EXTRA_FOR_MODULE.get(getattr(err, "name", "") or "")
    hint = f" (pip install power-electronics-mcp[{extra}])" if extra else ""
    return f"{fn_name} needs a missing dependency: {err}{hint}"


def _logged(fn):
    """Record every tool call (name, bound args, result/error) to Tools.audit."""
    import functools
    import inspect

    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call_args = dict(bound.arguments)
        call_args.pop("self", None)
        try:
            result = fn(self, *args, **kwargs)
        except RunnerError as e:
            result = {"ok": False, "error": str(e)}
            self.audit.record(fn.__name__, call_args, result)
            raise
        except ImportError as e:
            raise RunnerError(_missing_extra_message(fn.__name__, e)) from e
        except Exception as e:
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            self.audit.record(fn.__name__, call_args, result)
            raise
        self.audit.record(fn.__name__, call_args, result)
        return result

    return wrapper


def _arr(x):
    return None if x is None else np.asarray(x, float)


def _patch_signal_for_worker_threads():
    """gmsh.initialize() calls signal.signal(), which raises outside the main thread; the MCP SDK
    runs tool calls in worker threads (anyio.to_thread), so signal.signal must be a no-op there
    (signals only ever arrive on the main thread anyway). Idempotent, one patch per process."""
    import signal as _signal
    import threading as _threading

    if getattr(_patch_signal_for_worker_threads, "_done", False):
        return
    main = _threading.main_thread()
    real_signal = _signal.signal

    def _safe_signal(signum, handler):
        if _threading.current_thread() is main:
            return real_signal(signum, handler)
        return None

    _signal.signal = _safe_signal
    _patch_signal_for_worker_threads._done = True
