# pe-design-mcp

MCP server for power-electronics design with a local LLM: **typed tools over the verified
[lepy](https://gitlab.internal/lepy) library**. No shell, no arbitrary code, no file writes by the
agent — the trust boundary is the tool definitions.

## Safety model

- Every tool is a **fixed lepy entry point** with validated data parameters only. There is no
  script-path, command-string or freeform-code parameter anywhere.
- The agent cannot execute arbitrary Python, cannot write files, and has no shell access. If a
  capability is missing, it is added as a new typed tool — never as a backdoor.
- Solver subprocesses (ngspice) run through a guarded runner: fixed argv, pinned cwd, timeout,
  output cap.
- **Threat model:** the LLM is treated as a remote, possibly malicious caller. Everything it can
  trigger must be safe even then.

## Tools

| Tool | What it does |
|---|---|
| `core_loss` | Ferrite P_v [W/m³] — sine (datasheet curve model) or DAB trapezoid (local Steinmetz), verified against the 2026-12 pilot |
| `material_lookup` | Bundled ferrite material metadata |
| `dab_operating_point` | DAB point via `lepy.dab.cycle_vec`: powers, Irms, ZVS residuals, LUT switching losses |
| `heatsink_sizing` | Plate-fin heat-sink base temperature and R_sa (`lepy.thermal.convection`) |
| `switch_loss` | Hard-switching E_on/E_off from the bundled DPT LUT |
| `ngspice_dab_sps` | DAB SPS point in ngspice via the verified recipe template (smooth-switch fast model, no arbitrary netlists) |

## Usage

```bash
pip install -e .
pe-design-mcp --kb /path/to/le-kb     # stdio MCP server
```

The KB is resolved via `--kb`, else `$LEPY_KB`. Configure the server in your MCP client
(OpenCode, Claude Desktop, ...); run it with a local model of your choice.

## Verification

`pytest` — known-answer tests against verified archive values (2026-12 pilot core loss,
dab-modulation cycle_vec, cell-thermal V0.8 heatsink, pq40 D-012 ngspice DAB).

## Status

v1: 6 tools, all with known-answer tests. Internal GitLab first; planned open-source.
Roadmap: more lepy domains (layout/PEEC, elmer), user-datasheet import, per-tool instruction
distillation from the KB cards.
