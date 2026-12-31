"""Zero-dependency runnable MCP server for EchoTime agent tools (stdio + HTTP).

Exposes EchoTime's low-token explainable time-series tools over the Model Context
Protocol (JSON-RPC 2.0), supporting:
  1. stdio transport (newline-delimited JSON-RPC and Content-Length framing)
  2. loopback Streamable HTTP transport (`POST /mcp` + `GET /health`)
  3. `--evidence-only` benchmark mode (emits deterministic facts/caveats only,
     suppressing prescriptive recommendations so agent benchmarks test reasoning)
  4. Optional `ECHOTIME_DATA_ROOTS` / `TSFM_DATA_ROOTS` path-boundary enforcement
     for CSV file-pointer inputs.

Usage:
    # Run as an MCP stdio server (default)
    python examples/integrations/mcp_server_template.py

    # Run as a loopback Streamable HTTP MCP server at http://127.0.0.1:8000/mcp
    python examples/integrations/mcp_server_template.py --http --port 8000

    # Benchmark evidence-only mode (no prescriptive next actions)
    python examples/integrations/mcp_server_template.py --http --evidence-only

    # Print the exposed MCP tool descriptors
    python examples/integrations/mcp_server_template.py --describe

    # Run a self-contained JSON-RPC 2.0 roundtrip smoke test
    python examples/integrations/mcp_server_template.py --self-test
"""

from __future__ import annotations

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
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

_METADATA_KEYS = frozenset({
    "asset_id",
    "site_name",
    "site_id",
    "timestamp",
    "time",
    "t",
    "datetime",
    "date",
    "id",
    "_id",
    "_rev",
    "type",
})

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
            "evidence_only": {
                "type": "boolean",
                "description": "Suppress prescriptive next actions in the explanation (benchmark mode).",
            },
        },
        "required": ["query", "candidates"],
        "additionalProperties": False,
    },
}

_COMPARE_SENSORS_DESCRIPTOR: dict[str, Any] = {
    "name": "ts_compare_sensors",
    "description": (
        "Compare two multi-sensor telemetry snapshots of an asset (or two assets) "
        "channel by channel, rank sensors by divergence, localize rolling regime "
        "shifts, flag missing/degraded sensors, and emit auditable provenance."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "left_telemetry": {
                "description": (
                    "Baseline telemetry as an IoT history payload {'observations': [...]}, "
                    "a list of observation dicts, a CSV pointer {'dataset_path': '...', 'timestamp_column': 'timestamp'}, "
                    "or a mapping {sensor_name: values_or_dict}."
                ),
                "oneOf": [{"type": "object"}, {"type": "array"}],
            },
            "right_telemetry": {
                "description": "Observed/comparison telemetry in any format accepted by left_telemetry.",
                "oneOf": [{"type": "object"}, {"type": "array"}],
            },
            "sensors": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional subset of sensor names to compare (defaults to all shared numeric sensors).",
            },
            "include_rolling": {
                "type": "boolean",
                "description": "Run rolling-window change localization per sensor (default: false).",
            },
            "rolling_window": {"type": "integer", "minimum": 4},
            "rolling_step": {"type": "integer", "minimum": 1},
            "evidence_only": {
                "type": "boolean",
                "description": "Emit deterministic facts and caveats only, suppressing prescriptive recommendations.",
            },
        },
        "required": ["left_telemetry", "right_telemetry"],
        "additionalProperties": False,
    },
}


def _configured_data_roots() -> list[Path]:
    raw = os.environ.get("ECHOTIME_DATA_ROOTS") or os.environ.get("TSFM_DATA_ROOTS") or ""
    roots: list[Path] = []
    for part in raw.split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            roots.append(Path(cleaned).resolve())
    return roots


def _check_allowed_data_path(raw_path: str | Path) -> Path:
    resolved = Path(raw_path).resolve()
    roots = _configured_data_roots()
    if roots:
        allowed = False
        for root in roots:
            try:
                resolved.relative_to(root)
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            raise PermissionError(
                f"Path {str(raw_path)!r} is outside configured data roots (ECHOTIME_DATA_ROOTS / TSFM_DATA_ROOTS)."
            )
    if not resolved.is_file():
        raise FileNotFoundError(f"Telemetry dataset file not found: {raw_path}")
    return resolved


def _enforce_argument_paths(value: Any) -> None:
    roots = _configured_data_roots()
    if isinstance(value, dict):
        for key in ("dataset_path", "path"):
            if key in value and isinstance(value[key], (str, Path, os.PathLike)):
                _check_allowed_data_path(value[key])
        if roots:
            for key in ("data_ref", "left_ref", "right_ref"):
                if key in value and isinstance(value[key], (str, Path, os.PathLike)):
                    _check_allowed_data_path(value[key])
        for v in value.values():
            if isinstance(v, (dict, list)):
                _enforce_argument_paths(v)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                _enforce_argument_paths(item)


def _to_float_or_nan(raw: Any) -> float:
    if raw is None or isinstance(raw, bool):
        return float("nan")
    if isinstance(raw, (int, float, np.number)):
        val = float(raw)
        return val if math.isfinite(val) else float("nan")
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "null", "none", "na", "n/a"}:
        return float("nan")
    try:
        val = float(text)
        return val if math.isfinite(val) else float("nan")
    except ValueError:
        return float("nan")


def _extract_1d_series(raw: Any) -> np.ndarray:
    if isinstance(raw, dict) and "values" in raw:
        raw = raw["values"]
    arr = np.asarray(raw, dtype=float).reshape(-1)
    if arr.size < 4:
        raise ValueError("Each series must contain at least 4 numeric observations.")
    return arr


def _extract_channel_map(
    telemetry: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Normalize multi-sensor telemetry into {sensor_name: {'values': [...], 'timestamps': ...}}."""
    meta: dict[str, Any] = {}
    records: list[dict[str, Any]] | None = None
    ts_col: str | None = None

    if isinstance(telemetry, dict):
        if telemetry.get("asset_id") is not None:
            meta["asset_id"] = str(telemetry["asset_id"])
        if telemetry.get("site_name") is not None:
            meta["site_name"] = str(telemetry["site_name"])
        ts_col = telemetry.get("timestamp_column")

        if "observations" in telemetry and isinstance(telemetry["observations"], list):
            records = [r for r in telemetry["observations"] if isinstance(r, dict)]
            meta["source_format"] = "observations"
        elif "records" in telemetry and isinstance(telemetry["records"], list):
            records = [r for r in telemetry["records"] if isinstance(r, dict)]
            meta["source_format"] = "observations"
        elif "dataset_path" in telemetry or "path" in telemetry:
            path_val = telemetry.get("dataset_path", telemetry.get("path"))
            csv_path = _check_allowed_data_path(path_val)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                records = list(csv.DictReader(handle))
            meta["source_format"] = "csv_pointer"
            meta["dataset_path"] = str(csv_path)
        else:
            # Direct mapping {sensor_name: array_or_dict}
            channel_map: dict[str, dict[str, Any]] = {}
            for key, val in telemetry.items():
                if key in _METADATA_KEYS:
                    continue
                if isinstance(val, dict) and "values" in val:
                    channel_map[str(key)] = dict(val)
                elif isinstance(val, (list, tuple, np.ndarray)):
                    channel_map[str(key)] = {"values": list(val)}
            if not channel_map:
                raise ValueError("No sensor series found in telemetry mapping.")
            meta["source_format"] = "sensor_map"
            return channel_map, meta
    elif isinstance(telemetry, list) and telemetry and all(isinstance(r, dict) for r in telemetry):
        records = telemetry
        meta["source_format"] = "observations"
    else:
        raise ValueError("Unsupported telemetry container for ts_compare_sensors.")

    if not records:
        raise ValueError("Telemetry observation list is empty.")

    if "asset_id" not in meta and records[0].get("asset_id") is not None:
        meta["asset_id"] = str(records[0]["asset_id"])

    if ts_col is None:
        for candidate in ("timestamp", "time", "datetime", "date", "t"):
            if any(candidate in row and row[candidate] not in (None, "") for row in records[:5]):
                ts_col = candidate
                break

    timestamps = [row.get(ts_col) for row in records] if (ts_col and any(ts_col in r for r in records)) else None

    sensor_names: list[str] = []
    seen: set[str] = set()
    for row in records:
        for key, val in row.items():
            if key == ts_col or key in _METADATA_KEYS or key in seen:
                continue
            if math.isfinite(_to_float_or_nan(val)):
                seen.add(key)
                sensor_names.append(key)

    if not sensor_names:
        raise ValueError("No numeric sensor columns found in telemetry records.")

    channel_map = {}
    for name in sensor_names:
        vals = [_to_float_or_nan(row.get(name)) for row in records]
        entry: dict[str, Any] = {"values": vals, "sensor": name}
        if timestamps is not None:
            entry["timestamps"] = timestamps
        channel_map[name] = entry
    return channel_map, meta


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
    evidence_only: bool = False,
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
        "evidence_only": bool(evidence_only),
        "matches": matches,
        "search_stats": dict(res.stats),
        "error": None,
    }
    if explain_top and matches:
        top_idx = matches[0]["index"]
        top_comp = ts_compare(q_arr, raw_series[top_idx], budget="lean", evidence_only=evidence_only)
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


def ts_compare_sensors(
    left_telemetry: Any,
    right_telemetry: Any,
    *,
    sensors: list[str] | None = None,
    include_rolling: bool = False,
    rolling_window: int | None = None,
    rolling_step: int | None = None,
    evidence_only: bool = False,
) -> dict[str, Any]:
    """Compare two multi-sensor asset telemetry snapshots channel by channel."""
    left_map, left_meta = _extract_channel_map(left_telemetry)
    right_map, right_meta = _extract_channel_map(right_telemetry)

    if sensors is not None:
        if not sensors:
            raise ValueError("sensors must be a non-empty list when provided.")
        missing_left = [s for s in sensors if s not in left_map]
        missing_right = [s for s in sensors if s not in right_map]
        if missing_left or missing_right:
            raise ValueError(
                f"Requested sensor(s) missing from telemetry (left missing: {missing_left}, right missing: {missing_right})."
            )
        target_sensors = list(sensors)
    else:
        target_sensors = [s for s in left_map if s in right_map]
        if not target_sensors:
            raise ValueError("No shared numeric sensor columns between left_telemetry and right_telemetry.")

    per_sensor: list[dict[str, Any]] = []
    degraded_sensors: list[dict[str, Any]] = []
    cache_keys: dict[str, str] = {}

    for name in target_sensors:
        comp = ts_compare(
            left_map[name],
            right_map[name],
            budget="deep" if include_rolling else "lean",
            include_rolling=include_rolling,
            rolling_window=rolling_window,
            rolling_step=rolling_step,
            evidence_only=evidence_only,
        )
        if not comp.get("ok"):
            per_sensor.append({
                "sensor": name,
                "ok": False,
                "overall_similarity": float("nan"),
                "error": comp.get("error"),
            })
            continue

        dq = (comp.get("evidence") or {}).get("data_quality") or {}
        left_miss = float((dq.get("left") or {}).get("missing_fraction", 0.0))
        right_miss = float((dq.get("right") or {}).get("missing_fraction", 0.0))
        max_miss = max(left_miss, right_miss)
        left_flat = float((dq.get("left") or {}).get("flatline_fraction", 0.0))
        right_flat = float((dq.get("right") or {}).get("flatline_fraction", 0.0))
        max_flat = max(left_flat, right_flat)
        stuck = bool((dq.get("left") or {}).get("stuck_or_flatline") or (dq.get("right") or {}).get("stuck_or_flatline"))
        irreg = bool((dq.get("left") or {}).get("irregular_timestamps") or (dq.get("right") or {}).get("irregular_timestamps"))
        if max_miss > 0.05 or irreg or stuck:
            degraded_sensors.append({
                "sensor": name,
                "missing_fraction": round(max_miss, 4),
                "flatline_fraction": round(max_flat, 4),
                "stuck_or_flatline": stuck,
                "irregular_timestamps": irreg,
                "confidence": comp.get("confidence"),
            })

        rolling = comp.get("rolling_similarity")
        cache_keys[name] = str(comp.get("cache_key", ""))
        per_sensor.append({
            "sensor": name,
            "ok": True,
            "overall_similarity": round(float(comp["overall_similarity"]), 4),
            "qualitative_label": comp.get("qualitative_label"),
            "divergence_pattern": comp.get("divergence_pattern"),
            "strongest_agreement": comp.get("strongest_agreement"),
            "strongest_divergence": comp.get("strongest_divergence"),
            "component_scores": comp.get("component_scores"),
            "reference_metrics": comp.get("reference_metrics"),
            "scale_context": comp.get("scale_context"),
            "confidence": comp.get("confidence"),
            "missing_fraction": round(max_miss, 4),
            "flatline_fraction": round(max_flat, 4),
            "stuck_or_flatline": stuck,
            "irregular_timestamps": irreg,
            "regime_shift_detected": bool(rolling.get("regime_shift_detected")) if isinstance(rolling, dict) else False,
            "first_divergent_window": rolling.get("first_divergent_window") if isinstance(rolling, dict) else None,
            "worst_window": rolling.get("worst_window") if isinstance(rolling, dict) else None,
            "limitations": comp.get("limitations"),
            "cache_key": comp.get("cache_key"),
        })

    # Cross-channel physical context:
    # 1. Distinguish isolated frozen register (peer channels still vary) from an idle/off machine.
    valid_rows = [row for row in per_sensor if row.get("ok")]
    varying_peers = [row["sensor"] for row in valid_rows if not row.get("stuck_or_flatline")]
    flatline_sensors = [row["sensor"] for row in valid_rows if row.get("stuck_or_flatline")]
    for deg in degraded_sensors:
        if deg.get("stuck_or_flatline"):
            deg["active_peer_sensor_count"] = len(varying_peers)
            deg["flatline_context"] = (
                "isolated_flatline_while_peers_vary"
                if varying_peers
                else "all_channels_constant_check_idle_state"
            )

    # 2. Detect raw-unit scale masking (e.g., high-wattage motor ripple dominating raw RMSE while another sensor diverges).
    rows_with_rmse = [
        row for row in valid_rows
        if isinstance((row.get("scale_context") or {}).get("raw_rmse"), (int, float))
    ]
    raw_dominant = max(rows_with_rmse, key=lambda r: float(r["scale_context"]["raw_rmse"])) if rows_with_rmse else None

    # Rank most-divergent valid sensors first (lowest overall_similarity first)
    per_sensor.sort(
        key=lambda row: (
            0 if row.get("ok") else 1,
            row.get("overall_similarity", 1.0) if math.isfinite(float(row.get("overall_similarity", 1.0))) else 2.0,
            row["sensor"],
        )
    )
    most_divergent = per_sensor[0] if per_sensor and per_sensor[0].get("ok") else None

    scale_masking_detected = bool(
        raw_dominant is not None
        and most_divergent is not None
        and raw_dominant["sensor"] != most_divergent["sensor"]
        and float(raw_dominant["overall_similarity"]) >= 0.80
        and float(most_divergent["overall_similarity"]) <= 0.65
    )
    cross_channel_context = {
        "varying_sensor_count": len(varying_peers),
        "flatline_sensors": flatline_sensors,
        "flatline_interpretation": (
            "isolated_flatline_while_peers_vary"
            if (flatline_sensors and varying_peers)
            else ("all_channels_constant_check_idle_state" if flatline_sensors else "none")
        ),
        "raw_rmse_dominant_sensor": raw_dominant["sensor"] if raw_dominant is not None else None,
        "normalized_most_divergent_sensor": most_divergent["sensor"] if most_divergent is not None else None,
        "scale_masking_detected": scale_masking_detected,
    }

    provenance = {
        "source": "echotime-mcp",
        "tool": "ts_compare_sensors",
        "echotime_version": et.__version__,
        "schema_version": et.TOOL_SCHEMA_VERSION,
        "evidence_mode": "facts_only" if evidence_only else "standard",
        "assets": {"left": left_meta, "right": right_meta},
        "most_divergent_sensor": most_divergent["sensor"] if most_divergent else None,
        "degraded_sensor_count": len(degraded_sensors),
        "cache_keys": cache_keys,
    }

    return _sanitize_json({
        "schema_version": et.TOOL_SCHEMA_VERSION,
        "tool": "ts_compare_sensors",
        "ok": True,
        "evidence_only": bool(evidence_only),
        "assets": {"left": left_meta, "right": right_meta},
        "sensors_compared": target_sensors,
        "most_divergent_sensor": most_divergent,
        "ranked_sensors": per_sensor,
        "degraded_sensors": degraded_sensors,
        "cross_channel_context": cross_channel_context,
        "aob_source_provenance": provenance,
        "error": None,
    })


TOOLS: list[dict[str, Any]] = [
    *mcp_tool_descriptors(format="dict")["tools"],
    _FIND_ANALOGS_DESCRIPTOR,
    _COMPARE_SENSORS_DESCRIPTOR,
]

REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "ts_profile": ts_profile,
    "ts_compare": ts_compare,
    "ts_route": ts_route,
    "ts_find_analogs": ts_find_analogs,
    "ts_compare_sensors": ts_compare_sensors,
}


def handle_jsonrpc_message(
    message: dict[str, Any],
    *,
    evidence_only: bool = False,
) -> dict[str, Any] | None:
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
        call_args = dict(arguments)
        if evidence_only and tool_name in {"ts_profile", "ts_compare", "ts_find_analogs", "ts_compare_sensors"}:
            call_args["evidence_only"] = True
        try:
            _enforce_argument_paths(call_args)
            raw_result = REGISTRY[tool_name](**call_args)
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


def serve_stdio(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    *,
    evidence_only: bool = False,
) -> None:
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
        reply = handle_jsonrpc_message(msg, evidence_only=evidence_only)
        if reply is not None:
            _write_message(out_stream, reply, framing)


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    evidence_only: bool = False,
) -> ThreadingHTTPServer:
    """Create a loopback Streamable HTTP JSON-RPC 2.0 MCP server (`POST /mcp`, `GET /health`)."""

    class _MCPHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict[str, Any] | None) -> None:
            if body is None:
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {
                    "ok": True,
                    "server": "echotime-mcp",
                    "version": et.__version__,
                    "evidence_only": evidence_only,
                    "tools": [t["name"] for t in TOOLS],
                })
                return
            self._send_json(404, {"error": "Not found; POST JSON-RPC 2.0 messages to /mcp or GET /health."})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/mcp":
                self._send_json(404, {"error": "Not found; POST JSON-RPC 2.0 messages to /mcp."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 10_000_000:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Content-Length."}})
                    return
                raw = self.rfile.read(length)
                msg = json.loads(raw.decode("utf-8"))
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
                return
            reply = handle_jsonrpc_message(msg, evidence_only=evidence_only)
            if reply is None:
                self._send_json(202, None)
            else:
                self._send_json(200, reply)

    return ThreadingHTTPServer((host, port), _MCPHttpHandler)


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
    assert {"ts_profile", "ts_compare", "ts_route", "ts_find_analogs", "ts_compare_sensors"} <= set(tool_names)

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

    # Multi-sensor IoT observation comparison in evidence-only mode
    ts_labels = [f"2026-07-{1 + i // 24:02d}T{i % 24:02d}:00:00" for i in range(96)]
    left_obs = [
        {"asset_id": "Chiller 6", "timestamp": ts_labels[i], "Supply Temp": baseline[i], "Condenser Temp": baseline[i]}
        for i in range(96)
    ]
    right_obs = [
        {"asset_id": "Chiller 6", "timestamp": ts_labels[i], "Supply Temp": baseline[i], "Condenser Temp": drifted[i]}
        for i in range(96)
    ]
    multi = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "ts_compare_sensors",
                "arguments": {
                    "left_telemetry": {"asset_id": "Chiller 6", "observations": left_obs},
                    "right_telemetry": {"asset_id": "Chiller 6", "observations": right_obs},
                },
            },
        },
        evidence_only=True,
    )
    multi_data = multi["result"]["structuredContent"]
    assert multi_data["ok"] is True
    assert multi_data["evidence_only"] is True
    assert multi_data["most_divergent_sensor"]["sensor"] == "Condenser Temp"

    return {
        "ok": True,
        "server": init["result"]["serverInfo"],
        "tools": tool_names,
        "sample_divergence_pattern": comp_data["divergence_pattern"],
        "top_analog": analog_data["matches"][0],
        "most_divergent_sensor": multi_data["most_divergent_sensor"]["sensor"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Runnable EchoTime MCP server (stdio or loopback Streamable HTTP).")
    parser.add_argument("--describe", action="store_true", help="Print MCP tool descriptors as JSON and exit.")
    parser.add_argument("--self-test", action="store_true", help="Run an in-process JSON-RPC 2.0 self-test and exit.")
    parser.add_argument("--http", action="store_true", help="Serve Streamable HTTP at http://<host>:<port>/mcp.")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1 loopback).")
    parser.add_argument("--port", type=int, default=8000, help="HTTP bind port (default: 8000).")
    parser.add_argument(
        "--evidence-only",
        action="store_true",
        help="Benchmark mode: emit deterministic facts and caveats only, suppressing prescriptive next actions.",
    )
    args = parser.parse_args(argv)

    if args.describe:
        print(json.dumps({"tools": TOOLS}, indent=2, ensure_ascii=False))
        return 0
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2, ensure_ascii=False))
        return 0
    if args.http:
        server = create_http_server(host=args.host, port=args.port, evidence_only=args.evidence_only)
        print(f"http://{args.host}:{server.server_port}/mcp", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    serve_stdio(evidence_only=args.evidence_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
