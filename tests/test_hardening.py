"""Hardening tests: memory rlimit + optional ngspice sandbox."""

import os
import resource
import shutil
from pathlib import Path

import pytest

from power_electronics_mcp.core.hardening import (
    apply_mem_limit,
    install_ngspice_sandbox,
)
from power_electronics_mcp.core.runner import RunnerError, _resolve_bin


def test_apply_mem_limit_sets_soft_limit():
    before = resource.getrlimit(resource.RLIMIT_AS)
    try:
        applied = apply_mem_limit(8.0)
        after = resource.getrlimit(resource.RLIMIT_AS)
        assert applied == pytest.approx(8.0)
        assert after[0] == int(8.0 * 1e9)  # soft cap applied
    finally:
        resource.setrlimit(resource.RLIMIT_AS, before)


def test_apply_mem_limit_rejects_too_low():
    with pytest.raises(RunnerError):
        apply_mem_limit(0.000001)  # below current usage


def test_apply_mem_limit_none_disabled():
    assert apply_mem_limit(None) is None
    assert apply_mem_limit(0) is None


def test_apply_mem_limit_preserves_finite_hard():
    # run in a subprocess so the lowered hard limit (which cannot be raised back as non-root)
    # never leaks into the pytest process - it broke scipy's FFT thread pool later in the suite
    import subprocess
    import sys

    code = (
        "import resource\n"
        "from power_electronics_mcp.core.hardening import apply_mem_limit\n"
        "from power_electronics_mcp.core.runner import RunnerError\n"
        "resource.setrlimit(resource.RLIMIT_AS, (int(4e9), int(16e9)))\n"
        "applied = apply_mem_limit(8.0)\n"
        "after = resource.getrlimit(resource.RLIMIT_AS)\n"
        "assert applied == 8.0, applied\n"
        "assert after[0] == int(8e9), after\n"
        "assert after[1] == int(16e9), after  # hard limit preserved, not raised to infinity\n"
        "try:\n"
        "    apply_mem_limit(32.0)\n"
        "    raise SystemExit('no error')\n"
        "except RunnerError:\n"
        "    pass\n"
        "print('OK')\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout


def test_sandbox_disabled_leaves_path():
    env = dict(os.environ)
    env.pop("PE_DESIGN_MCP_SANDBOX", None)
    saved_path = os.environ.get("PATH", "")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("PE_DESIGN_MCP_SANDBOX", raising=False)
        assert install_ngspice_sandbox(Path("/tmp/nonexistent-sandbox")) is False
    assert os.environ.get("PATH", "") == saved_path


@pytest.mark.skipif(
    shutil.which("bwrap") is None
    or _resolve_bin("ngspice", "PEM_NGSPICE_PREFIX") is None,
    reason="ngspice sandbox needs bwrap and ngspice on PATH",
)
def test_sandbox_enabled_prepends_path(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PE_DESIGN_MCP_SANDBOX", "1")
        ok = install_ngspice_sandbox(tmp_path)
        assert ok is True
        assert str(tmp_path) in os.environ["PATH"]
        assert (tmp_path / "ngspice").is_file()


def test_sandbox_enabled_missing_bwrap_degrades(tmp_path, monkeypatch):
    monkeypatch.setenv("PE_DESIGN_MCP_SANDBOX", "1")
    monkeypatch.setattr(
        "shutil.which", lambda name: None if name == "bwrap" else "/usr/bin/" + name
    )
    with pytest.warns(UserWarning):
        assert install_ngspice_sandbox(tmp_path) is False


def test_gmsh_tools_work_in_worker_thread():
    # The MCP SDK runs tool calls in worker threads (anyio.to_thread); gmsh.initialize()
    # calls signal.signal() which raises outside the main thread. The server patches
    # signal.signal at init so elmer_thermal/elmer_magnetics work through the transport.
    # Regression: this failed through MCP while direct calls passed.
    import threading

    from power_electronics_mcp.server import Tools

    t = Tools(
        os.environ.get("PEM_DATA", str(Path(__file__).resolve().parents[1] / "data"))
    )
    out: dict = {}

    def run():
        r = t.elmer_thermal(
            [
                {
                    "name": "cu",
                    "x0": 0.0,
                    "x1": 20.0,
                    "y0": 0.0,
                    "y1": 20.0,
                    "z0": 0.0,
                    "z1": 1.0,
                }
            ],
            {"cu": 385.0},
            {},
            [
                {"name": "src", "targets": ["zmax:cu"], "flux_w_m2": 2500.0},
                {"name": "bot", "targets": ["zmin:cu"], "h_wm2k": 50.0, "t_ext_c": 0.0},
            ],
            [[10.0, 10.0, 0.5]],
        )
        out["r"] = r

    th = threading.Thread(target=run)
    th.start()
    th.join(timeout=120)
    assert not th.is_alive(), "elmer_thermal hung in worker thread"
    r = out["r"]
    if r.get("ok") is False and "Elmer" in r.get("error", ""):
        pytest.skip("Elmer not available on this machine")
    assert r["ok"] is True
    assert r["probes_degC"]["0"] == pytest.approx(50.0, abs=0.5)
