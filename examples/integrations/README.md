# EchoTime Agent & Workflow Integrations

Lightweight, zero-extra-dependency integration examples showing how to connect
EchoTime's explainable time-series comparison, scale/load-offset context,
multi-sensor channel attribution, rolling change-window localization,
missing/flatline telemetry guards, and `SearchIndex` analog retrieval to
external agent frameworks and industrial evaluation harnesses.

## 1. Runnable MCP Server (`mcp_server_template.py`)

Exposes five low-token JSON-RPC 2.0 tools (`ts_profile`, `ts_compare`, `ts_route`,
`ts_find_analogs`, `ts_compare_sensors`) over either **stdio** or **loopback
Streamable HTTP** (`http://127.0.0.1:8000/mcp`), with zero third-party MCP
dependencies:

```bash
# Inspect tool descriptors
python examples/integrations/mcp_server_template.py --describe

# Run built-in JSON-RPC 2.0 roundtrip self-test
python examples/integrations/mcp_server_template.py --self-test

# Start stdio MCP server (newline-delimited and Content-Length framed)
python examples/integrations/mcp_server_template.py

# Start loopback Streamable HTTP MCP server (/mcp + /health)
python examples/integrations/mcp_server_template.py --http --port 8000

# Benchmark evidence-only mode (emits facts/caveats only, no prescriptive next actions)
python examples/integrations/mcp_server_template.py --http --port 8000 --evidence-only
```

Supported telemetry input contracts include numeric arrays, `{"values": [...], "timestamps": [...]}`,
IoT observation pages (`{"observations": [{"timestamp": "...", "<sensor>": ...}], "sensor": "..."}`),
and CSV file pointers (`{"dataset_path": "...", "timestamp_column": "timestamp", "sensor": "..."}`).
Set `ECHOTIME_DATA_ROOTS` (or `TSFM_DATA_ROOTS`) to restrict file-pointer reads to approved directories.

Example MCP stdio client configuration:

```json
{
  "mcpServers": {
    "echotime": {
      "command": "python",
      "args": ["examples/integrations/mcp_server_template.py"]
    }
  }
}
```

## 2. Industrial Diagnostic Catalog & 20-Control Verifier Suite (`industrial_sensor_agent_eval.py`)

Demonstrates an extensible catalog of single-sensor and multi-sensor industrial
inspection angles across **HVAC chillers/AHUs**, **multi-rate hydraulic pumps**,
and **high-frequency rotating machinery**:

1. **Diurnal load masking slow condenser fouling** (`trend_drift_with_shared_rhythm`)
2. **Control-loop / actuator lag vs. mechanical failure** (`timing_lag`)
3. **Localized mid-horizon fault onset & maintenance window pinpointing** (`rolling_similarity.worst_window`)
4. **Rotating-machinery bearing harmonic chatter vs. zero-mean baseline** (`rhythm_shift`)
5. **Rotating-machinery trigger/phase jitter** (preventing false motor teardown)
6. **Peer-unit load setpoint offset (60% vs. 90% load)** (`consistent_match` + `scale_context.proportional_load_offset`)
7. **Multi-rate hydraulic pump cooler degradation masked in raw error by 2.5 kW motor power** (`ts_compare_sensors` channel attribution)
8. **Silent BMS telemetry pathologies: packet dropouts & frozen Modbus registers** (`missing_fraction` + `stuck_or_flatline` failure-aware abstention)

Includes a deterministic **4-case × 5-control = 20-control native `pass/fail` verifier**
(oracle pass, alternative valid pass, no-op fail, plausible wrong-sensor fail,
and overconfident wrong-mechanism / non-abstaining fail) with CSV file-pointer
roundtrips and certified `SearchIndex` fault-analog retrieval:

```bash
python examples/integrations/industrial_sensor_agent_eval.py
python examples/integrations/industrial_sensor_agent_eval.py --json
```

## 3. Controlled 7-Regime Synthetic Perturbation Benchmark (`industrial_eval_benchmark.py`)

Follows the four-step evaluation protocol in `website/content/industrial.html#benchmark`:
asset-separated calibration (`calib_group_A`, `seed=20261201`) and held-out
evaluation (`eval_group_B`, `seed=20261229`) disjoint from the homepage 3D
demonstration (`20261225`), frozen window and threshold parameters (`W=24, S=4`),
explicit healthy-control false-alarm reporting, separate abstention precision/recall/F1,
change-onset estimation within a `±12`-sample tolerance via `first_divergent_window`,
and optional `--export-predictions` output:

```bash
python examples/integrations/industrial_eval_benchmark.py
python examples/integrations/industrial_eval_benchmark.py --trials-per-regime 24 --json
python examples/integrations/industrial_eval_benchmark.py --export-predictions predictions.json
```

## 4. OpenAI Tool Calling & Pandas Templates

- `openai_tool_calling_template.py`: exports OpenAI function-calling schemas via `openai_function_schemas()`.
- `pandas_notebook_template.py`: wraps DataFrame/Series inputs into compact reports.
