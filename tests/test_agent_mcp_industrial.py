from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import tempfile

import numpy as np

from echotime import mcp_tool_descriptors, tool_schemas, ts_compare, ts_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_example_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ts_compare_exposes_all_components_divergence_pattern_and_iso_rolling() -> None:
    rng = np.random.default_rng(7)
    n = 128
    hours = np.arange(n, dtype=float)
    timestamps = [f"2026-08-{1 + i // 24:02d}T{i % 24:02d}:00Z" for i in range(n)]
    base = 10.0 + 2.5 * np.sin(2 * np.pi * hours / 24.0) + rng.normal(0.0, 0.1, size=n)

    # 1. Timing lag detection
    lagged = 10.0 + 2.5 * np.sin(2 * np.pi * (hours - 4.0) / 24.0) + rng.normal(0.0, 0.1, size=n)
    lag_res = ts_compare(
        {"values": base.tolist(), "timestamps": timestamps},
        {"values": lagged.tolist(), "timestamps": timestamps},
        budget="lean",
    )
    assert lag_res["ok"] is True
    assert lag_res["divergence_pattern"] == "timing_lag"
    assert len(lag_res["component_scores"]) == 5
    assert lag_res["strongest_agreement"]["score"] >= lag_res["strongest_divergence"]["score"]
    assert "best_lag_pearson_r" in lag_res["reference_metrics"]

    # 2. Localized mid-horizon fault onset with ISO-8601 window timestamps
    onset = base.copy()
    onset[80:] = 14.0 - 2.0 * np.sin(2 * np.pi * np.arange(n - 80) / 10.0) + rng.normal(0.0, 0.35, size=n - 80)
    roll_res = ts_compare(
        {"values": base.tolist(), "timestamps": timestamps},
        {"values": onset.tolist(), "timestamps": timestamps},
        budget="lean",
        include_rolling=True,
    )
    assert roll_res["ok"] is True
    rs = roll_res["rolling_similarity"]
    assert rs["regime_shift_detected"] is True
    ww = rs["worst_window"]
    assert ww["start_index"] >= 55
    assert ww["start_timestamp"].startswith("2026-08-")
    assert ww["stop_timestamp"].startswith("2026-08-")
    assert rs["min"] < rs["max"] - 0.25


def test_agent_tools_surface_telemetry_quality_and_failure_awareness() -> None:
    rng = np.random.default_rng(19)
    n = 100
    t_regular = np.arange(n, dtype=float)
    base = np.sin(2 * np.pi * t_regular / 20.0)
    degraded = base.copy()
    degraded[::4] = np.nan  # 25% missing samples

    comp = ts_compare(base, degraded, budget="lean")
    assert comp["ok"] is True
    assert comp["confidence"] == "low"
    assert comp["evidence"]["data_quality"]["right"]["missing_fraction"] == 0.25
    assert any("missing/non-finite" in note for note in comp["limitations"])

    # Irregular numeric timestamps
    t_irreg = np.cumsum(rng.choice([1.0, 1.0, 1.0, 8.0], size=n))
    prof = ts_profile({"values": base.tolist(), "timestamps": t_irreg.tolist()}, budget="lean")
    assert prof["ok"] is True
    assert prof["evidence"]["data_quality"]["irregular_timestamps"] is True
    assert any("Irregular sampling" in note for note in prof["limitations"])

    # Distinct content-addressed cache keys for distinct inline lists
    c1 = ts_compare(base.tolist(), base.tolist(), budget="lean")
    c2 = ts_compare(base.tolist(), (-base).tolist(), budget="lean")
    assert c1["cache_key"] != c2["cache_key"]


def test_agent_tools_handle_channel_first_rolling_cache_keys_and_multisubject_timestamps() -> None:
    # 1. Channel-first (2, 100) multivariate inputs must compute rolling windows along time=100
    t = np.linspace(0.0, 6.0 * np.pi, 100)
    left_cf = np.vstack([np.sin(t), np.cos(t)])
    right_cf = left_cf.copy()
    right_cf[:, 65:] *= -1.0
    comp_a = ts_compare(left_cf, right_cf, include_rolling=True, rolling_window=20, rolling_step=4)
    comp_b = ts_compare(left_cf, right_cf, include_rolling=True, rolling_window=30, rolling_step=5)
    assert comp_a["ok"] is True and comp_b["ok"] is True
    assert "rolling_similarity" in comp_a and comp_a["rolling_similarity"]["windows"] > 1
    assert comp_a["rolling_similarity"]["regime_shift_detected"] is True
    # 2. Different rolling_window / rolling_step produce distinct cache_key and artifact_uri
    assert comp_a["cache_key"] != comp_b["cache_key"]
    assert comp_a["artifact_uri"] != comp_b["artifact_uri"]

    # 3. Per-subject timestamp list on 3-D dataset (2, 100, 1) must stay a list, not collapse to 2D ndarray
    dataset_3d = np.stack([np.sin(t)[:, None], np.cos(t)[:, None]], axis=0)
    per_subj_num = [np.arange(100, dtype=float), np.arange(100, dtype=float)]
    prof_num = ts_profile(dataset_3d, timestamps_ref=per_subj_num, budget="lean")
    assert prof_num["ok"] is True
    assert prof_num["evidence"]["data_quality"]["irregular_timestamps"] is False

    iso_seq = [f"2026-08-{1 + i // 24:02d}T{i % 24:02d}:00Z" for i in range(100)]
    prof_iso = ts_profile(dataset_3d, timestamps_ref=[iso_seq, iso_seq], budget="lean")
    assert prof_iso["ok"] is True
    assert prof_iso["evidence"]["data_quality"]["irregular_timestamps"] is False


def test_tool_schemas_preserve_contract_and_expose_rolling_options() -> None:
    schemas = tool_schemas(format="dict")
    tools = {t["name"]: t for t in schemas["tools"]}
    assert "include_rolling" in tools["ts_compare"]["input_schema"]["properties"]
    mcp = mcp_tool_descriptors(format="dict")
    assert {t["name"] for t in mcp["tools"]} == {"ts_profile", "ts_compare", "ts_route"}


def test_mcp_server_jsonrpc_and_stdio_roundtrip() -> None:
    mcp_mod = _load_example_module("echotime_mcp_server_test", "examples/integrations/mcp_server_template.py")

    # Self-test covers initialize, tools/list, ts_route, ts_compare, ts_find_analogs
    summary = mcp_mod.run_self_test()
    assert summary["ok"] is True
    assert summary["sample_divergence_pattern"] == "timing_lag"
    assert summary["top_analog"]["id"] == "fouling_drift"

    # Notification yields no reply; unknown tool returns -32601; non-string tool name returns -32602
    assert mcp_mod.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    bad_name = mcp_mod.handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 98,
        "method": "tools/call",
        "params": {"name": ["ts_compare"], "arguments": {}},
    })
    assert bad_name["error"]["code"] == -32602
    err = mcp_mod.handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {"name": "nonexistent_tool", "arguments": {}},
    })
    assert err["error"]["code"] == -32601

    # Newline-delimited JSON-RPC stdio roundtrip
    req_lines = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
    ).encode("utf-8")
    out_buf = io.BytesIO()
    mcp_mod.serve_stdio(io.BytesIO(req_lines), out_buf)
    replies = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(replies) == 2 and replies[0]["id"] == 1 and len(replies[1]["result"]["tools"]) == 4

    # Content-Length framed stdio roundtrip
    body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
    framed_in = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    framed_out = io.BytesIO()
    mcp_mod.serve_stdio(io.BytesIO(framed_in), framed_out)
    raw = framed_out.getvalue()
    assert raw.startswith(b"Content-Length:")
    _, json_part = raw.split(b"\r\n\r\n", 1)
    assert json.loads(json_part.decode("utf-8"))["id"] == 7


def test_industrial_sensor_agent_eval_demo_end_to_end() -> None:
    demo_mod = _load_example_module("echotime_industrial_demo_test", "examples/integrations/industrial_sensor_agent_eval.py")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "reports"
        result = demo_mod.run_demo(export_html_dir=out_dir)
        assert len(result["scenarios"]) == 4
        for item in result["scenarios"]:
            assert item["grounded_agent_eval"]["score"] == 1.0, item["scenario_id"]
            assert item["ungrounded_agent_eval"]["score"] <= 0.5, item["scenario_id"]
            assert Path(item["html_report"]).is_file()
        assert result["analog_lookup"]["certified"] is True
        assert result["analog_lookup"]["ranked_fault_analogs"][0]["signature"] == "condenser_fouling_drift"
