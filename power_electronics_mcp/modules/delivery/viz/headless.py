"""Headless Firefox for page tests of offline HTML (LE-Atlas, report pages) — Marionette, page globals visible, no proxy dialog.
Needs `firefox` and `marionette-driver` (uv add --dev marionette-driver).
Pitfalls: page globals only with execute_script(sandbox=None); the sandbox proxy env triggers an auth dialog → proxy prefs off and env
without *proxy*; no WebGL headless (3D cannot be tested); navigate via about:blank between pages of the same site (goto()).
Use:  b = Browser(); b.goto(Path(...).as_uri() + "#sweep/<id>", "window.SWEEP && SWEEP.state.timing"); b.js("return 1+1"); b.close()
"""

import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Browser:
    def __init__(self):
        from marionette_driver.marionette import Marionette

        self.port = free_port()
        self.prof = tempfile.mkdtemp(prefix="ffprof_", dir=os.environ.get("TMPDIR"))
        # local file:// pages only: no proxy (the sandbox proxy from the environment triggers an auth dialog), no background services
        prefs = {
            "marionette.port": self.port,
            "network.proxy.type": 0,
            "app.update.enabled": False,
            "app.normandy.enabled": False,
            "browser.shell.checkDefaultBrowser": False,
            "datareporting.policy.dataSubmissionEnabled": False,
            "toolkit.telemetry.enabled": False,
            "browser.safebrowsing.malware.enabled": False,
            "browser.safebrowsing.phishing.enabled": False,
            "extensions.update.enabled": False,
            "network.captive-portal-service.enabled": False,
            "network.connectivity-service.enabled": False,
            "browser.newtabpage.enabled": False,
            "browser.startup.homepage": "about:blank",
            "remote.prefs.recommended": True,
        }
        Path(self.prof, "user.js").write_text(
            "".join(
                f"user_pref({json.dumps(k)}, {json.dumps(v)});\n"
                for k, v in prefs.items()
            )
        )
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        self.proc = subprocess.Popen(
            [
                "firefox",
                "--headless",
                "--marionette",
                "--no-remote",
                "--profile",
                self.prof,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self.m = Marionette(host="127.0.0.1", port=self.port)
        self.m.start_session()

    def goto(self, url, ready_js, timeout=60):
        """Navigate via about:blank (else a wait loop may still read the previous page of the same site) and wait until ready_js
        (a JS expression) is truthy; returns its value. Raises TimeoutError with the page text."""
        self.m.navigate("about:blank")
        self.m.navigate(url)
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = self.js(f"return ({ready_js}) || null")
            if r:
                return r
            time.sleep(0.2)
        raise TimeoutError(
            f"{url}: body={self.js('return document.body.innerText.slice(0,300)')!r}"
        )

    def js(self, code, *args):
        return self.m.execute_script(
            code, script_args=list(args), sandbox=None
        )  # page globals (no Xray wrapper)

    def close(self):
        try:
            self.m.delete_session()
        finally:
            self.proc.terminate()
            self.proc.wait(10)


def brush_chart(b, tool):
    """Apply FILTERS through the tool's own brushing API (the path a mouse drag takes)."""
    if tool == "echarts":
        return b.js(
            """
          const F = arguments[0], ch = echarts.getInstanceByDom(document.getElementById('sv-chart'));
          SV.sweep.cols.forEach((c, i) => { const f = F[c.key]; if (!f) return;
            let iv = c.kind === 'cat' ? f.in.map(lv => { const k = c.levels.indexOf(lv); return [k, k]; })
                                      : [[f[0] === null ? c.min : f[0], f[1] === null ? c.max : f[1]]];
            ch.dispatchAction({type: 'axisAreaSelect', parallelAxisId: 'ax' + i, intervals: iv}); });
          return SV.nSel;""",
            FILTERS,
        )
    if tool == "plotly":
        return b.js(
            """
          const F = arguments[0], gd = document.getElementById('sv-chart'); const upd = {};
          SV.sweep.cols.forEach((c, i) => { const f = F[c.key]; if (!f) return;
            const ax = v => c.log ? Math.log10(v) : v;
            upd['dimensions[' + i + '].constraintrange'] = [c.kind === 'cat'
              ? f.in.map(lv => { const k = c.levels.indexOf(lv); return [k - 0.4, k + 0.4]; })
              : [ax(f[0] === null ? c.min : f[0]), ax(f[1] === null ? c.max : f[1])]]; });
          return Plotly.restyle(gd, upd, [0]).then(() => SV.nSel);""",
            FILTERS,
        )
    return None


def run(tools, datasets=("pq40v3", "synth100k")):
    res = {}
    b = Browser()
    try:
        for tool in tools:
            for ds in datasets:
                url = (HERE / f"{tool}.html").as_uri() + f"?data={ds}"
                r = {"timing": b.open(url)}
                if ds in REAL:
                    df, cols = REAL[ds][0](), REAL[ds][1]
                    for path in ("input", "chart"):
                        b.js("SV.filters = {}; SV.refresh('reset');")
                        if path == "input":
                            b.js(
                                "const F = arguments[0]; for (const k in F) SV.setFilter(k, F[k], 'input'); return SV.nSel;",
                                FILTERS,
                            )
                        else:
                            try:
                                if brush_chart(b, tool) is None:
                                    r[path] = "n/a"
                                    continue
                            except Exception as e:  # noqa: BLE001
                                r[path] = f"error: {str(e)[:120]}"
                                continue
                        sel = b.js("return SV.selection(true);")
                        try:
                            got = read_selection(sel, df, cols)
                            r[path] = {
                                "n_browser": sel["n"],
                                "n_pandas": len(got),
                                "filters": sel["filters"],
                                "ok": len(got) == sel["n"],
                            }
                        except Exception as e:  # noqa: BLE001
                            r[path] = {
                                "n_browser": sel["n"],
                                "error": str(e)[:300],
                                "filters": sel["filters"],
                            }
                    r["js_errors"] = b.js("return (window.__errs || []).slice(0, 5)")
                res[f"{tool}/{ds}"] = r
                print(tool, ds, json.dumps(r, ensure_ascii=False)[:600], flush=True)
    finally:
        b.close()
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "roundtrip.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False)
    )
    return res


if __name__ == "__main__":
    run(sys.argv[1:] or ["echarts", "plotly"])
