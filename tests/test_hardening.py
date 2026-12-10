"""Hardening tests: memory rlimit + optional ngspice sandbox."""

import os
import resource
from pathlib import Path

import pytest

from pe_design_mcp.hardening import apply_mem_limit, install_ngspice_sandbox
from pe_design_mcp.runner import RunnerError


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
        "from pe_design_mcp.hardening import apply_mem_limit\n"
        "from pe_design_mcp.runner import RunnerError\n"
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
