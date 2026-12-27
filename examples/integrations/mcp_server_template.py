"""Zero-dependency runnable MCP stdio server for EchoTime agent tools.

Exposes EchoTime's low-token explainable time-series tools over the Model Context
Protocol (JSON-RPC 2.0 over stdio), supporting both newline-delimited JSON-RPC
and Content-Length framed streams without requiring third-party MCP packages.

Usage:
    # Run as an MCP stdio server (for MCP hosts / agent orchestrators)
    python examples/integrations/mcp_server_template.py

    # Print the exposed MCP tool descriptors
    python examples/integrations/mcp_server_template.py --describe

    # Run a self-contained JSON-RPC 2.0 roundtrip smoke test
    python examples/integrations/mcp_server_template.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, BinaryIO, Callable

import numpy as np

import echotime as et
from echotime import (
    SearchIndex,
    mcp_tool_descriptors,
    ts_compare,
    ts_profile,
    ts_route,
)

MCP_PROTOCOL_VERSION = "2024-11-05"

_FIND_ANALOGS_DESCRIPTOR: dict[str, Any] = {
    "name": "ts_find_analogs",
    "description": (
        "Rank historical reference signatures against a query time series using "
        "EchoTime's SearchIndex, optionally attaching an explainable ts_compare "
        "breakdown for the top match."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {
                "description": "Query time series as a numeric array or {'values': [...], 'timestamps': [...]}.",
                "oneOf": [
                    {"type": "array", "items": {"type": "number"}},
                    {"type": "object"},
                ],
            },
            "candidates": {
                "description": "Named mapping {label: series} or list of reference series.",
                "oneOf": [
                    {"type": "object"},
                    {"type": "array"},
                ],
            },
            "target": {
                "type": "string",
                "enum": ["dtw", "sbd", "max_ncc", "trend", "periodogram", "similarity_score", "component_mean"],
                "description": "SearchIndex metric used for ranking (default: 'dtw').",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "description": "Maximum number of ranked matches to return (default: 3).",
            },
            "explain_top": {
                "type": "boolean",
                "description": "Attach a compact ts_compare explanation for the top-ranked analog (default: true).",
            },
        },
        "required": ["query", "candidates"],
        "additionalProperties": False,
    },
}


def _extract_1d_series(raw: Any) -> np.ndarray:
    if isinstance(raw, dict) and "values" in raw:
        raw = raw["values"]
    arr = np.asarray(raw, dtype=float).reshape(-1)
    if arr.size < 4:
        raise ValueError("Each series must contain at least 4 numeric observations.")
    return arr


def _sanitize_json(obj: Any) -> Any:
    """Ensure NaN/Inf values are safely serialized to null for strict JSON-RPC."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    return obj


def ts_find_analogs(
    query: Any,
    candidates: dict[str, Any] | list[Any],
    *,
    target: str = "dtw",
    top_k: int = 3,
    explain_top: bool = True,
) -> dict[str, Any]:
    """Retrieve top-k historical analogs via SearchIndex with optional explanation."""
    q_arr = _extract_1d_series(query)
    if isinstance(candidates, dict):
        labels = [str(k) for k in candidates.keys()]
        raw_series = [_extract_1d_series(v) for v in candidates.values()]
    elif isinstance(candidates, list):
        labels = [f"candidate_{i}" for i in range(len(candidates))]
        raw_series = [_extract_1d_series(v) for v in candidates]
    else:
        raise ValueError("candidates must be a dict mapping names to series or a list of series.")

    if not raw_series:
        raise ValueError("candidates must contain at least one reference series.")

    k = max(1, min(int(top_k), len(raw_series)))
    params: dict[str, Any] = {}
    if target == "dtw":
        params["window"] = max(2, min(16, q_arr.size // 8))
    index = SearchIndex.build(raw_series, target=target, **params)
    res = index.search(q_arr, k=k)

    matches = []
    for rank, (idx, score) in enumerate(zip(res.ids.tolist(), res.values.tolist()), start=1):
        matches.append({
            "rank": rank,
            "id": labels[idx],
            "index": int(idx),
            "target": target,
            "value": round(float(score), 6) if math.isfinite(float(score)) else None,
        })

    out: dict[str, Any] = {
        "schema_version": et.TOOL_SCHEMA_VERSION,
        "tool": "ts_find_analogs",
        "ok": True,
        "target": target,
        "certified": bool(res.certified),
        "matches": matches,
        "search_stats": dict(res.stats),
        "error": None,
    }
    if explain_top and matches:
        top_idx = matches[0]["index"]
        top_comp = ts_compare(q_arr, raw_series[top_idx], budget="lean")
        out["top_match_explanation"] = {
            "candidate_id": matches[0]["id"],
            "verdict": top_comp.get("verdict"),
            "overall_similarity": top_comp.get("overall_similarity"),
            "divergence_pattern": top_comp.get("divergence_pattern"),
            "component_scores": top_comp.get("component_scores"),
            "limitations": top_comp.get("limitations"),
            "recommended_next_step": top_comp.get("recommended_next_step"),
        }
    return _sanitize_json(out)


TOOLS: list[dict[str, Any]] = [
    *mcp_tool_descriptors(format="dict")["tools"],
    _FIND_ANALOGS_DESCRIPTOR,
]

REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "ts_profile": ts_profile,
    "ts_compare": ts_compare,
    "ts_route": ts_route,
    "ts_find_analogs": ts_find_analogs,
}


def handle_jsonrpc_message(message: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single MCP JSON-RPC 2.0 request or notification."""
    if not isinstance(message, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object."},
        }

    method = message.get("method")
    req_id = message.get("id")
    params = message.get("params") or {}

    # Notifications have no id and expect no reply.
    if req_id is None and isinstance(method, str) and method.startswith("notifications/"):
        return None

    if method == "initialize":
        client_ver = params.get("protocolVersion") if isinstance(params, dict) else None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_ver or MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {
                    "name": "echotime-mcp",
                    "version": et.__version__,
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        if not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected object with 'name' and 'arguments'."},
            }
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(tool_name, str) or not tool_name:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string."},
            }
        if tool_name not in REGISTRY:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name!r}"},
            }
        if not isinstance(arguments, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Tool arguments must be a JSON object."},
            }
        try:
            raw_result = REGISTRY[tool_name](**arguments)
            result = _sanitize_json(raw_result)
            is_error = not bool(result.get("ok", True)) if isinstance(result, dict) else False
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "structuredContent": result,
                    "isError": is_error,
                },
            }
        except Exception as exc:
            err_payload = {"ok": False, "tool": tool_name, "error": {"code": "tool_execution_error", "message": str(exc)}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                    "structuredContent": err_payload,
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read either a Content-Length framed or newline-delimited JSON-RPC message."""
    while True:
        first = stream.readline()
        if not first:
            return None, "jsonl"
        stripped = first.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{"):
            return json.loads(stripped.decode("utf-8")), "jsonl"
        # Content-Length header framing (LSP / MCP compatibility)
        headers: dict[str, str] = {}
        line = first
        while line and line.strip():
            decoded = line.decode("ascii", errors="ignore")
            if ":" in decoded:
                key, val = decoded.split(":", 1)
                headers[key.strip().lower()] = val.strip()
            line = stream.readline()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            return None, "framed"
        body = stream.read(length)
        if not body:
            return None, "framed"
        return json.loads(body.decode("utf-8")), "framed"


def _write_message(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framing == "framed":
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> None:
    """Serve MCP JSON-RPC 2.0 requests over stdin/stdout until EOF."""
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_message(in_stream)
        except (json.JSONDecodeError, ValueError) as exc:
            _write_message(
                out_stream,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                "jsonl",
            )
            continue
        if msg is None:
            break
        reply = handle_jsonrpc_message(msg)
        if reply is not None:
            _write_message(out_stream, reply, framing)


def run_self_test() -> dict[str, Any]:
    """Run an in-process MCP JSON-RPC 2.0 smoke test across all exposed tools."""
    t = np.linspace(0.0, 6.0 * np.pi, 96)
    baseline = (20.0 + 3.0 * np.sin(t)).tolist()
    lagged = (20.0 + 3.0 * np.sin(t - 0.85)).tolist()
    drifted = (20.0 + 3.0 * np.sin(t) + np.linspace(0.0, 6.0, 96)).tolist()

    init = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init and init["result"]["serverInfo"]["name"] == "echotime-mcp"

    listed = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = [tool["name"] for tool in listed["result"]["tools"]]
    assert {"ts_profile", "ts_compare", "ts_route", "ts_find_analogs"} <= set(tool_names)

    routed = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "ts_route", "arguments": {"task": "Compare two chiller temperature sensors for lag."}},
    })
    assert routed["result"]["isError"] is False
    assert routed["result"]["structuredContent"]["recommended_tool"] == "ts_compare"

    compared = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "ts_compare",
            "arguments": {"left_ref": baseline, "right_ref": lagged, "include_rolling": True},
        },
    })
    comp_data = compared["result"]["structuredContent"]
    assert comp_data["ok"] is True
    assert comp_data["divergence_pattern"] == "timing_lag"
    assert "worst_window" in comp_data["rolling_similarity"]

    analogs = handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "ts_find_analogs",
            "arguments": {
                "query": drifted,
                "candidates": {"healthy": baseline, "lagged": lagged, "fouling_drift": drifted},
                "target": "dtw",
                "top_k": 2,
            },
        },
    })
    analog_data = analogs["result"]["structuredContent"]
    assert analog_data["ok"] is True
    assert analog_data["matches"][0]["id"] == "fouling_drift"

    return {
        "ok": True,
        "server": init["result"]["serverInfo"],
        "tools": tool_names,
        "sample_divergence_pattern": comp_data["divergence_pattern"],
        "top_analog": analog_data["matches"][0],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runnable EchoTime MCP stdio server.")
    parser.add_argument("--describe", action="store_true", help="Print MCP tool descriptors as JSON and exit.")
    parser.add_argument("--self-test", action="store_true", help="Run an in-process JSON-RPC 2.0 self-test and exit.")
    args = parser.parse_args(argv)

    if args.describe:
        print(json.dumps({"tools": TOOLS}, indent=2, ensure_ascii=False))
        return 0
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2, ensure_ascii=False))
        return 0

    serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
