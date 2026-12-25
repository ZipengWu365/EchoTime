# EchoTime Agent & Workflow Integrations

Lightweight, dependency-free integration examples showing how to connect EchoTime's
explainable time-series comparison, rolling change-window localization, telemetry
quality checks, and `SearchIndex` analog retrieval to external agent frameworks.

## 1. Runnable MCP Server (`mcp_server_template.py`)

Exposes four low-token JSON-RPC 2.0 tools over stdio (`ts_profile`, `ts_compare`,
`ts_route`, `ts_find_analogs`) with zero extra MCP dependencies:

```bash
# Inspect tool descriptors
python examples/integrations/mcp_server_template.py --describe

# Run built-in JSON-RPC 2.0 roundtrip self-test
python examples/integrations/mcp_server_template.py --self-test

# Start stdio MCP server for an MCP-compatible orchestrator
python examples/integrations/mcp_server_template.py
```

Example MCP client configuration:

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

## 2. Industrial Sensor Comparison & Agent Evaluation Demo (`industrial_sensor_agent_eval.py`)

Demonstrates four industrial telemetry evaluation patterns (slow efficiency drift,
control-loop timing lag, localized mid-horizon fault onset, and missing-sample
failure awareness) plus `SearchIndex` fault-analog lookup and a deterministic
agent-justification grader:

```bash
python examples/integrations/industrial_sensor_agent_eval.py
python examples/integrations/industrial_sensor_agent_eval.py --json
```

## 3. OpenAI Tool Calling & Pandas Templates

- `openai_tool_calling_template.py`: exports OpenAI function-calling schemas via `openai_function_schemas()`.
- `pandas_notebook_template.py`: wraps DataFrame/Series inputs into compact reports.
