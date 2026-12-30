from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import urllib.error
import urllib.request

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
    assert "first_divergent_window" in rs
    assert rs["first_divergent_window"]["start_index"] <= rs["worst_window"]["start_index"]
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

    # Frozen / stuck Modbus register flatline (>50% constant mid-range readings)
    frozen = base.copy()
    frozen[40:] = round(float(base[40]), 5)
    comp_frozen = ts_compare(base, frozen, budget="lean")
    assert comp_frozen["ok"] is True
    assert comp_frozen["confidence"] == "low"
    assert comp_frozen["evidence"]["data_quality"]["right"]["stuck_or_flatline"] is True
    assert comp_frozen["evidence"]["data_quality"]["right"]["flatline_fraction"] >= 0.60
    assert any("frozen/flatline" in note for note in comp_frozen["limitations"])

    # Peer-unit proportional load/setpoint offset context + rotating motor harmonic fault
    peer_60 = 300.0 + 40.0 * base
    peer_90 = 470.0 + 68.0 * base
    comp_peer = ts_compare(peer_60, peer_90, budget="lean")
    assert comp_peer["ok"] is True
    assert comp_peer["divergence_pattern"] == "consistent_match"
    assert comp_peer["scale_context"]["proportional_load_offset"] is True
    assert comp_peer["scale_context"]["raw_rmse"] > 150.0

    motor_base = 1.2 * np.sin(2 * np.pi * 5.0 * t_regular / n) + 0.3 * np.sin(2 * np.pi * 10.0 * t_regular / n)
    motor_chatter = 0.4 * np.sin(2 * np.pi * 5.0 * t_regular / n) + 1.2 * np.sin(2 * np.pi * 28.0 * t_regular / n) + 0.9 * np.sin(2 * np.pi * 41.0 * t_regular / n)
    nano_ts = [f"2026-07-01T00:00:{i * 0.00025:07.4f}12345Z" for i in range(n)]
    comp_motor = ts_compare(
        {"values": motor_base.tolist(), "timestamps": nano_ts},
        {"values": motor_chatter.tolist(), "timestamps": nano_ts},
        budget="lean",
    )
    assert comp_motor["ok"] is True
    assert comp_motor["divergence_pattern"] == "rhythm_shift"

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
    assert len(replies) == 2 and replies[0]["id"] == 1 and len(replies[1]["result"]["tools"]) == 5

    # Content-Length framed stdio roundtrip
    body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
    framed_in = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    framed_out = io.BytesIO()
    mcp_mod.serve_stdio(io.BytesIO(framed_in), framed_out)
    raw = framed_out.getvalue()
    assert raw.startswith(b"Content-Length:")
    _, json_part = raw.split(b"\r\n\r\n", 1)
    assert json.loads(json_part.decode("utf-8"))["id"] == 7


def test_agent_tools_ingest_iot_observations_csv_pointers_and_evidence_only_mode() -> None:
    rng = np.random.default_rng(101)
    n = 96
    hours = np.arange(n, dtype=float)
    timestamps = [f"2026-07-{1 + i // 24:02d}T{i % 24:02d}:00:00" for i in range(n)]
    wave = 2.5 * np.sin(2.0 * np.pi * hours / 24.0)
    base = 30.0 + wave + rng.normal(0.0, 0.1, size=n)
    drifted = 30.0 + wave + np.linspace(0.0, 4.8, n) + rng.normal(0.0, 0.1, size=n)

    left_obs = {
        "site_name": "MAIN",
        "asset_id": "Chiller 6",
        "sensor": "Chiller 6 Condenser Water Return To Tower Temperature",
        "observations": [
            {
                "asset_id": "Chiller 6",
                "timestamp": timestamps[i],
                "Chiller 6 Condenser Water Return To Tower Temperature": float(base[i]),
            }
            for i in range(n)
        ],
    }
    right_obs = {
        "site_name": "MAIN",
        "asset_id": "Chiller 6",
        "sensor": "Chiller 6 Condenser Water Return To Tower Temperature",
        "observations": [
            {
                "asset_id": "Chiller 6",
                "timestamp": timestamps[i],
                "Chiller 6 Condenser Water Return To Tower Temperature": float(drifted[i]),
            }
            for i in range(n)
        ],
    }

    std_res = ts_compare(left_obs, right_obs, budget="lean")
    ev_res = ts_compare(left_obs, right_obs, budget="lean", evidence_only=True)
    assert std_res["ok"] is True and ev_res["ok"] is True
    assert ev_res["divergence_pattern"] == "trend_drift_with_shared_rhythm"
    assert ev_res["evidence_only"] is True
    assert ev_res["recommended_next_step"] == ""
    assert ev_res["next_actions"] == []
    assert ev_res["cache_key"] != std_res["cache_key"]
    assert ev_res["evidence"]["provenance"]["left"]["asset_id"] == "Chiller 6"
    assert "next_actions" not in ev_res["compact_context"]

    # Missing sensor column raises a clean safe error envelope
    bad_obs = {**left_obs, "sensor": "Nonexistent Sensor"}
    err_res = ts_compare(bad_obs, right_obs, budget="lean", safe=True)
    assert err_res["ok"] is False
    assert "not found" in err_res["error"]["message"].lower()

    # TSFM-style CSV file-pointer ingestion + evidence-only profile
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_left = Path(tmpdir) / "left.csv"
        csv_right = Path(tmpdir) / "right.csv"
        for p, arr in ((csv_left, base), (csv_right, drifted)):
            with p.open("w", encoding="utf-8", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(["timestamp", "Chiller 6 Power Input"])
                for ts, val in zip(timestamps, arr):
                    w.writerow([ts, f"{val:.4f}"])

        csv_comp = ts_compare(
            {"dataset_path": str(csv_left), "timestamp_column": "timestamp", "sensor": "Chiller 6 Power Input"},
            {"dataset_path": str(csv_right), "timestamp_column": "timestamp", "sensor": "Chiller 6 Power Input"},
            evidence_only=True,
        )
        assert csv_comp["ok"] is True
        assert csv_comp["divergence_pattern"] == "trend_drift_with_shared_rhythm"
        assert csv_comp["evidence"]["provenance"]["left"]["source_format"] == "csv_pointer"

        prof_ev = ts_profile(
            {"dataset_path": str(csv_left), "timestamp_column": "timestamp", "sensor": "Chiller 6 Power Input"},
            evidence_only=True,
        )
        assert prof_ev["ok"] is True
        assert prof_ev["evidence_only"] is True
        assert prof_ev["recommended_next_step"] == ""
        assert prof_ev["next_actions"] == []


def test_mcp_streamable_http_server_and_data_root_enforcement() -> None:
    mcp_mod = _load_example_module("echotime_mcp_http_test", "examples/integrations/mcp_server_template.py")
    server = mcp_mod.create_http_server("127.0.0.1", 0, evidence_only=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True and health["evidence_only"] is True
            assert "ts_compare_sensors" in health["tools"]

        def _post_mcp(payload: dict):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/mcp",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = resp.read().decode("utf-8")
                return resp.status, (json.loads(body) if body else None)

        status, listed = _post_mcp({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert status == 200 and len(listed["result"]["tools"]) == 5

        status_notif, body_notif = _post_mcp({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert status_notif == 202 and body_notif is None

        # Verify ECHOTIME_DATA_ROOTS blocks CSV reads outside allowed directory
        with tempfile.TemporaryDirectory() as allowed_dir, tempfile.TemporaryDirectory() as outside_dir:
            outside_csv = Path(outside_dir) / "secret.csv"
            outside_csv.write_text("timestamp,s\n2026-01-01T00:00:00,1.0\n2026-01-01T01:00:00,2.0\n", encoding="utf-8")
            old_roots = os.environ.get("ECHOTIME_DATA_ROOTS")
            os.environ["ECHOTIME_DATA_ROOTS"] = allowed_dir
            try:
                status_blk, blk = _post_mcp({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "ts_profile",
                        "arguments": {"data_ref": {"dataset_path": str(outside_csv), "sensor": "s"}},
                    },
                })
                assert status_blk == 200
                assert blk["result"]["isError"] is True
                assert "outside configured data roots" in blk["result"]["structuredContent"]["error"]["message"]
            finally:
                if old_roots is None:
                    os.environ.pop("ECHOTIME_DATA_ROOTS", None)
                else:
                    os.environ["ECHOTIME_DATA_ROOTS"] = old_roots
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_industrial_sensor_agent_eval_demo_end_to_end() -> None:
    demo_mod = _load_example_module("echotime_industrial_demo_test", "examples/integrations/industrial_sensor_agent_eval.py")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "reports"
        result = demo_mod.run_demo(export_html_dir=out_dir)
        assert len(result["scenarios"]) == 8
        for item in result["scenarios"]:
            assert item["grounded_agent_eval"]["score"] == 1.0, item["scenario_id"]
            assert item["ungrounded_agent_eval"]["score"] <= 0.6, item["scenario_id"]
            assert Path(item["html_report"]).is_file()
        assert result["analog_lookup"]["certified"] is True
        assert result["analog_lookup"]["ranked_fault_analogs"][0]["signature"] == "condenser_fouling_drift"
        rc = result["multichannel_rubric_controls"]
        assert rc["repeatable"] is True
        assert rc["all_cases_passed"] is True
        assert len(rc["cases"]) == 4
        for case_rep in rc["cases"]:
            assert case_rep["csv_roundtrip_ranking_match"] is True
            assert len(case_rep["controls"]) == 5

    # Verify cross-channel physical confounder context (scale masking & isolated flatline vs idle)
    mcp_mod = _load_example_module("echotime_mcp_ctx_test", "examples/integrations/mcp_server_template.py")
    cases = {c["id"]: c for c in demo_mod.build_multichannel_chiller_cases()}
    hyd_ev = mcp_mod.ts_compare_sensors(
        cases["hyd1_multirate_cooler_degradation"]["left_telemetry"],
        cases["hyd1_multirate_cooler_degradation"]["right_telemetry"],
        evidence_only=True,
    )
    assert hyd_ev["cross_channel_context"]["scale_masking_detected"] is True
    assert hyd_ev["cross_channel_context"]["raw_rmse_dominant_sensor"] == "P1_MotorPower_W"
    assert hyd_ev["cross_channel_context"]["normalized_most_divergent_sensor"] == "TS1_OilTemp_C"

    froz_ev = mcp_mod.ts_compare_sensors(
        cases["chiller6_frozen_register_abstention"]["left_telemetry"],
        cases["chiller6_frozen_register_abstention"]["right_telemetry"],
        evidence_only=True,
    )
    assert froz_ev["cross_channel_context"]["flatline_interpretation"] == "isolated_flatline_while_peers_vary"


def test_industrial_eval_benchmark_beats_single_metric_baselines() -> None:
    bench_mod = _load_example_module("echotime_industrial_bench_test", "examples/integrations/industrial_eval_benchmark.py")
    summary = bench_mod.run_benchmark(trials_per_regime=6, seed=20261229, include_calibration_split=True)
    assert summary["dataset_kind"] == "synthetic_controlled_perturbation_protocol"
    assert summary["protocol"]["asset_separation"] == "calib_group_A vs eval_group_B"
    assert summary["calibration_methods"] is not None
    assert summary["total_trials"] == 42
    et_m = summary["methods"]["echotime_multilens"]
    r_m = summary["methods"]["raw_rmse_and_stats"]
    p_m = summary["methods"]["pearson_only"]
    z_m = summary["methods"]["pointwise_zshape_only"]
    assert et_m["overall_7class_accuracy"] > r_m["overall_7class_accuracy"] + 0.35
    assert et_m["overall_7class_accuracy"] > p_m["overall_7class_accuracy"] + 0.35
    assert et_m["overall_7class_accuracy"] > z_m["overall_7class_accuracy"] + 0.25
    assert et_m["healthy_controls_false_alarm_rate"] <= 0.05
    assert et_m["timing_lag_false_alarm_rate"] <= 0.10
    assert et_m["peer_load_false_alarm_rate"] == 0.0
    assert et_m["degraded_telemetry_abstention_f1"] >= 0.90
    assert et_m["onset_window_localization_rate"] >= 0.85
    assert et_m["onset_within_tolerance_rate"] >= 0.80
