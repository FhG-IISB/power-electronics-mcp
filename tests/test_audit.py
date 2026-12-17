"""Audit log tests: every tool call (success and error paths) is recorded as one JSON line."""

import json
import os
from pathlib import Path

import pytest

from power_electronics_mcp.core.audit import AuditLog
from power_electronics_mcp.core.runner import RunnerError
from power_electronics_mcp.server import Tools

KB = Path(os.environ.get("PEM_DATA", Path(__file__).resolve().parents[1] / "data"))


def test_audit_log_records_success_and_error(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    t = Tools(KB, audit=log)
    t.core_loss("n97", 100e3, 0.1, 100.0)
    with pytest.raises(RunnerError):
        t.core_loss("n97", 100e3, 0.1, 100.0, waveform="square")
    recs = [
        json.loads(l)
        for l in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert {r["tool"] for r in recs} == {"core_loss"}
    assert any("error" in r["result"] for r in recs)  # error path logged too
    assert all("args" in r and "ts" in r for r in recs)


def test_audit_disabled_by_default(tmp_path):
    t = Tools(KB)  # no audit configured
    t.core_loss("n97", 100e3, 0.1, 100.0)  # must not raise, no file written
    assert not list(tmp_path.glob("audit.jsonl"))


def test_audit_records_args_and_result(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    t = Tools(KB, audit=log)
    r = t.core_loss("n97", 100e3, 0.1, 100.0)
    rec = json.loads(
        (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert rec["tool"] == "core_loss"
    assert rec["args"]["material"] == "n97"
    assert rec["result"]["P_v"] == r["P_v"]


def test_audit_records_non_runner_errors(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    t = Tools(KB, audit=log)
    with pytest.raises(
        ZeroDivisionError
    ):  # d0=1.0 -> division by zero, not RunnerError
        t.core_loss("n97", 100e3, 0.1, 100.0, waveform="trapezoid", d0=1.0)
    with pytest.raises(FileNotFoundError):  # unknown material
        t.core_loss("does-not-exist", 100e3, 0.1, 100.0)
    recs = [
        json.loads(l)
        for l in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(recs) == 2
    assert all("error" in r["result"] for r in recs)
    assert any("ZeroDivisionError" in r["result"]["error"] for r in recs)
    assert any("FileNotFoundError" in r["result"]["error"] for r in recs)
