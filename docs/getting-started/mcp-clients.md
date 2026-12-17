# Use with any MCP client

The server is a **standard stdio MCP server** — the same protocol every MCP host
speaks. It is not tied to opencode: once installed, any host that can launch a
stdio MCP server can use the 40+ typed tools.

## Universal contract

```bash
pip install "power-electronics-mcp[full]"
power-electronics-mcp --data /path/to/data --kb /path/to/knowledge
```

| Flag | What it is | Default |
|---|---|---|
| `--data <dir>` | data root: materials, cores, semiconductors (`PEM_DATA`, legacy alias `PEM_KB`) | bundled seed `data/` in the wheel, else `<repo>/data` |
| `--kb <dir>` | knowledge root: demo orchestration + recipes (`PEM_KNOWLEDGE`) | `<data>/../knowledge` |

Both are optional for the tools that only read seed facts; the ngspice DAB tool
and the demo need the knowledge root. A missing root never crashes — the tool
degrades with a clear error.

## VS Code

Add the server to your workspace's `.vscode/mcp.json` (`MCP: Open` in the user
settings UI also works):

```json
{
  "servers": {
    "power-electronics-mcp": {
      "command": ["power-electronics-mcp", "--data", "/path/to/data", "--kb", "/path/to/knowledge"],
      "env": {}
    }
  }
}
```

Reload the window, then use `MCP: List Servers` to check it started. To skip the
per-call approval prompt, add the server name to the `chat.mcp.tools.autoApprove`
setting.

## Claude Desktop

In `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "power-electronics-mcp": {
      "command": "power-electronics-mcp",
      "args": ["--data", "/path/to/data", "--kb", "/path/to/knowledge"]
    }
  }
}
```

## Any stdio MCP host (Cursor, Zed, generic clients, …)

Every host that supports stdio MCP servers takes the same command. The process
speaks JSON-RPC 2.0 framing on stdin/stdout and never writes to stdout beyond the
protocol, so it drops into any registry:

```
command:  power-electronics-mcp
args:     --data <dir> --kb <dir>
```

Every tool also accepts `run_on` (`"local"` default, or `"server"`): the call is
forwarded to a remote power-electronics-mcp endpoint instead of running locally —
handy when the heavy solvers and a bigger knowledge base live on a server.
Configure the endpoint with `--server-url` / `--server-token` (or
`PEM_SERVER_URL` / `PEM_SERVER_TOKEN`); the default is controlled by
`PEM_RUN_DEFAULT`. Without an endpoint a `run_on="server"` call returns a clear
`ok: false` error rather than failing the server.

## In-process (no server at all)

The `Tools` class is the same surface the server registers, importable directly:

```python
from power_electronics_mcp.server import Tools

t = Tools("data")                      # data root; knowledge -> <data>/../knowledge
print(t.magnetics_cores("pq40_40_tdk", 100e3, 0.1))
print(t.transformer_design("pq40_40_tdk", 400.0, 100e3, 0.1, l_sigma_uh=30.0))
```

For more control, `build_server(data, knowledge=..., audit=...)` returns the
`mcp` server object (FastMCP / MCPServer), and `serve(...)` runs it.

## Configuration knobs

All optional; set them via `--flag` or the matching env var:

| Flag | Env var | Effect |
|---|---|---|
| `--data` | `LEPY_DATA` (legacy `LEPY_KB`) | data root |
| `--kb` | `LEPY_KNOWLEDGE` | knowledge root |
| (`LEPY_BLOBS`) | `LEPY_BLOBS` | blob store dir (default `<data>/../power-electronics-mcp-blobs`) |
| (`PEM_ELMER_PREFIX`) | `PEM_ELMER_PREFIX` | Elmer FEM install prefix |
| (`PEM_NGSPICE_PREFIX`) | `PEM_NGSPICE_PREFIX` | ngspice prefix |
| (`PEM_KICAD_CLI_PREFIX`) | `PEM_KICAD_CLI_PREFIX` | kicad-cli prefix |
| (`PEM_FASTHENRY_PREFIX` / `PEM_FASTCAP_PREFIX`) | same | PEEC solvers |
| `--audit-log <f>` | `PE_DESIGN_MCP_AUDIT` | append one JSON line per tool call |
| `--mem-limit <GB>` | `PE_DESIGN_MCP_MEM_LIMIT` | soft RLIMIT_AS (inherited by the ngspice child) |
| — | `PE_DESIGN_MCP_SANDBOX=1` | run ngspice under `bwrap` when available |

External solver binaries resolve via the `LEPY_<NAME>_PREFIX` vars *or* `PATH`.
Missing solver = that tool degrades with `ok: false` and a clear reason — the
rest of the surface keeps working.
