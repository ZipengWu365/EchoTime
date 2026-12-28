# EchoTime Agent & Workflow Integrations

Lightweight, zero-extra-dependency integration examples showing how to connect
EchoTime's explainable time-series comparison, multi-sensor attribution, rolling
change-window localization, telemetry-quality caveats, and `SearchIndex` analog
retrieval to external agent frameworks and industrial evaluation harnesses.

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

## 2. Industrial Sensor & Rubric-Aligned Verifier Demo (`industrial_sensor_agent_eval.py`)

Demonstrates single-sensor and multi-sensor Chiller 6 telemetry evaluation
(IoT observation pages and CSV file-pointer roundtrips), native pass/fail
5-control verification (oracle pass, alternative valid pass, no-op fail,
plausible wrong-sensor fail, and overconfident non-abstaining fail), and
certified `SearchIndex` fault-analog lookup:

```bash
python examples/integrations/industrial_sensor_agent_eval.py
python examples/integrations/industrial_sensor_agent_eval.py --json
```

## 3. Quantitative Multi-Trial Benchmark (`industrial_eval_benchmark.py`)

Reproducible CPU benchmark (default: 120 trials across 5 industrial telemetry
regimes) comparing single-scalar Pearson `r`, pointwise z-shape, and EchoTime
multi-lens + rolling + quality-aware evaluation across accuracy, timing-lag
false-alarm rate, localized onset-window hit rate, failure-awareness abstention
F1, latency, and JSON token footprint:

```bash
python examples/integrations/industrial_eval_benchmark.py
python examples/integrations/industrial_eval_benchmark.py --trials-per-regime 24 --json
```

## 4. OpenAI Tool Calling & Pandas Templates

- `openai_tool_calling_template.py`: exports OpenAI function-calling schemas via `openai_function_schemas()`.
- `pandas_notebook_template.py`: wraps DataFrame/Series inputs into compact reports.
