"""Remote execution of power-electronics tools on a server.

A lightweight stdio-side companion to the server build: when an MCP tool is
called with ``run_on="server"``, the call (tool name + validated args) is
submitted to a power-electronics-mcp endpoint on a remote host (e.g. the
vendored clone inside simagent_api), the job is polled until it finishes, and
the exact result dict a local call would have produced is returned.

Endpoint contract:

    POST {base}/mcp/run            {"tool": <name>, "args": {...}}  -> 202 {"job_id": ...}
    GET  {base}/mcp/status/<id>    -> {"status": "done", "result": {...}}
                                   -> {"status": "failed"|"error", "error": "..."}
                                   -> {"status": "running", ...}

Only the Python standard library is used (urllib) — no new dependency.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any


class RemoteRunner:
    """Submit tool calls to a remote power-electronics-mcp endpoint and poll."""

    def __init__(
        self,
        server_url: str,
        token: str | None = None,
        total_timeout_s: float = 3600.0,
        poll_interval_s: float = 1.0,
        max_poll_interval_s: float = 10.0,
    ) -> None:
        self.base = server_url.rstrip("/")
        self.token = token
        self.total_timeout_s = total_timeout_s
        self.poll_interval_s = poll_interval_s
        self.max_poll_interval_s = max_poll_interval_s

    @classmethod
    def from_env(cls) -> RemoteRunner | None:
        """Build a runner from PEM_SERVER_URL/PEM_SERVER_TOKEN, else None."""
        url = os.environ.get("PEM_SERVER_URL")
        if not url:
            return None
        return cls(url, token=os.environ.get("PEM_SERVER_TOKEN"))

    # ------------------------------------------------------------------ http
    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            h["X-MCP-Token"] = self.token
        return h

    def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8") or "{}"
            return json.loads(body)

    def _get_json(self, path: str) -> Any:
        req = urllib.request.Request(
            self.base + path, headers=self._headers(), method="GET"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8") or "{}"
            return json.loads(body)

    # ---------------------------------------------------------------- run
    def run(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run ``tool`` remotely with ``args``; same result shape as a local call."""
        try:
            submit = self._post_json("/mcp/run", {"tool": tool, "args": args})
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
        ) as e:
            return {
                "ok": False,
                "error": f"server submit failed: {type(e).__name__}: {e}",
            }
        if not isinstance(submit, dict):
            return {
                "ok": False,
                "error": f"server submit returned an unexpected response: {submit!r}",
            }
        job_id = submit.get("job_id")
        if not job_id:
            return {"ok": False, "error": f"server did not return a job_id: {submit}"}

        deadline = time.monotonic() + self.total_timeout_s
        interval = self.poll_interval_s
        while True:
            try:
                status = self._get_json(f"/mcp/status/{job_id}")
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                OSError,
                ValueError,
            ) as e:
                return {
                    "ok": False,
                    "error": f"status poll failed: {type(e).__name__}: {e}",
                }
            if not isinstance(status, dict):
                return {
                    "ok": False,
                    "error": f"status returned an unexpected response: {status!r}",
                }
            st = status.get("status")
            if st == "done":
                result = status.get("result")
                return (
                    result
                    if isinstance(result, dict)
                    else {"ok": True, "result": result}
                )
            if st in ("failed", "error"):
                return {
                    "ok": False,
                    "error": status.get("error") or f"server job {job_id} failed",
                }
            if time.monotonic() >= deadline:
                return {
                    "ok": False,
                    "error": f"server job {job_id} timed out after {self.total_timeout_s}s",
                }
            time.sleep(interval)
            interval = min(interval * 2, self.max_poll_interval_s)
