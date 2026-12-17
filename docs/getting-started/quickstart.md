# Quickstart

## Run the demo

The demo is one scenario that designs and verifies a 3 kW DAB converter end to end. In a
checkout, start opencode with the local MCP server and paste the scenario:

```bash
cd power-electronics-mcp
opencode
```

then paste the content of `knowledge/demo_dab/demo.md` as the first message. Watch the agent
call the tools phase by phase. The run ends with a single `demo.html` dashboard showing
both the design and verification halves - every table, the charts, the KiCad PCB render
and the elmer |B| field render.

The scenario is split into two fixture sources, `knowledge/demo_dab/design.md` (design) and
`knowledge/demo_dab/verify.md` (verification); the combined `demo.md` runs both and ends with
one dashboard.

## Prove it passes (fixture + checker)

The repo records a live run's tool calls as fixtures and replays them deterministically:

```bash
PEM_ELMER_PREFIX=$HOME/opt/elmer-mumps .venv/bin/python scripts/acceptance/checker.py \
  --scenario knowledge/demo_dab/design.md --expectations knowledge/demo_dab/design_expectations.json \
  --fixture knowledge/demo_dab/runs/design_fixture.ndjson --check-fixture
```

Exit 0 = every expected tool was called with in-bounds arguments, its replayed result
matches the known answers, and the model reported each number.

## Use the tools directly

Every tool is a typed MCP tool, but the underlying `Tools` class is importable too:

```python
from power_electronics_mcp.server import Tools

t = Tools(
    "data"
)  # data root; knowledge defaults to <data>/../knowledge — pass knowledge=... to override
print(t.magnetics_cores("pq40_40_tdk", 100e3, 0.1))
print(t.transformer_design("pq40_40_tdk", 400.0, 100e3, 0.1, l_sigma_uh=30.0))
```

See the [API reference](../reference/api.md) for the tool list.
