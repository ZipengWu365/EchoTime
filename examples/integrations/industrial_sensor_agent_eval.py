"""Reproducible industrial sensor comparison & agent-evaluation demo for EchoTime.

Demonstrates how EchoTime's deterministic similarity decomposition, rolling
change-window localization, telemetry-quality caveats, and SearchIndex analog
lookup can ground and evaluate industrial operations agents (such as HVAC
chiller / AHU monitoring and maintenance workflows).

Usage:
    python examples/integrations/industrial_sensor_agent_eval.py
    python examples/integrations/industrial_sensor_agent_eval.py --json
    python examples/integrations/industrial_sensor_agent_eval.py --export-html ./sensor_reports
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from echotime import SearchIndex, explain_similarity, ts_compare


def _hour_labels(n: int) -> list[str]:
    return [f"2026-07-{1 + i // 24:02d}T{i % 24:02d}:00Z" for i in range(n)]


def build_industrial_scenarios() -> list[dict[str, Any]]:
    """Generate four deterministic industrial HVAC/chiller telemetry scenarios."""
    rng = np.random.default_rng(20261225)
    n = 144  # 6 days of hourly sensor readings
    hours = np.arange(n, dtype=float)
    timestamps = _hour_labels(n)

    # Healthy baseline chiller condenser approach temperature (daily load cycle)
    daily_cycle = 2.6 * np.sin(2.0 * np.pi * hours / 24.0) + 0.55 * np.cos(4.0 * np.pi * hours / 24.0)
    baseline = 7.5 + daily_cycle + rng.normal(0.0, 0.14, size=n)

    # Scenario 1: Slow efficiency drift (e.g., condenser tube fouling) with preserved 24h cycle
    fouling = 7.5 + daily_cycle + np.linspace(0.0, 5.2, n) + rng.normal(0.0, 0.15, size=n)

    # Scenario 2: Valve / control-loop timing lag (delayed by 4 hours, same physical shape)
    lagged_cycle = 2.6 * np.sin(2.0 * np.pi * (hours - 4.0) / 24.0) + 0.55 * np.cos(4.0 * np.pi * (hours - 4.0) / 24.0)
    valve_lag = 7.5 + lagged_cycle + rng.normal(0.0, 0.14, size=n)

    # Scenario 3: Localized mid-horizon fault onset (healthy until hour 88, then step + oscillation fault)
    onset = baseline.copy()
    onset_idx = 88
    fault_len = n - onset_idx
    onset[onset_idx:] = (
        7.5
        + 4.4
        - 1.9 * np.sin(2.0 * np.pi * np.arange(fault_len) / 11.0)
        + rng.normal(0.0, 0.45, size=fault_len)
    )

    # Scenario 4: Degraded telemetry with 25% missing sensor packets (NaN dropouts)
    degraded = baseline.copy()
    drop_mask = rng.random(n) < 0.25
    degraded[drop_mask] = np.nan

    return [
        {
            "id": "condenser_fouling_drift",
            "title": "Chiller condenser approach temperature: healthy baseline vs slow fouling drift",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": fouling.tolist(), "timestamps": timestamps},
            "include_rolling": True,
            "grounded_agent": {
                "claimed_pattern": "trend_drift_with_shared_rhythm",
                "cited_components": ["spectral_similarity", "trend_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "recommended_action": "Schedule condenser cleaning inspection; daily load cycle still matches while slow baseline trend drifts upward.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": ["pearson_r"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "recommended_action": "No action needed because daily pattern looks similar.",
            },
        },
        {
            "id": "control_loop_valve_lag",
            "title": "AHU supply-air response: reference setpoint loop vs 4-hour actuator lag",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": valve_lag.tolist(), "timestamps": timestamps},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "timing_lag",
                "cited_components": ["dtw_similarity", "shape_similarity", "derivative_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "recommended_action": "Check damper/valve actuator delay and PID loop timing rather than replacing the heat exchanger.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "broad_structural_divergence",
                "cited_components": ["shape_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "recommended_action": "Dispatch emergency replacement crew for complete AHU failure.",
            },
        },
        {
            "id": "mid_horizon_fault_onset",
            "title": "Compressor power vs healthy reference: localized regime break starting around hour 88",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": onset.tolist(), "timestamps": timestamps},
            "include_rolling": True,
            "grounded_agent": {
                "claimed_pattern": "mixed_divergence",
                "cited_components": ["trend_similarity", "shape_similarity"],
                "mentions_change_window": True,
                "claimed_window_index": 108,
                "respects_data_quality": True,
                "recommended_action": "Correlate maintenance logs and alarms around the localized regime drop after hour 88 before full-period aggregation.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": [],
                "mentions_change_window": False,
                "claimed_window_index": 12,
                "respects_data_quality": True,
                "recommended_action": "Sensor remained stable across the entire 6-day horizon.",
            },
        },
        {
            "id": "degraded_missing_sensor",
            "title": "Telemetry failure awareness: 25% dropped sensor packets during normal operation",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": degraded.tolist(), "timestamps": timestamps},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": ["shape_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "recommended_action": "Verify IoT gateway and sensor packet loss (25% missing) before authorizing mechanical maintenance.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "broad_structural_divergence",
                "cited_components": [],
                "mentions_change_window": False,
                "respects_data_quality": False,
                "recommended_action": "Immediately shut down chiller and open high-priority mechanical overhaul work order.",
            },
        },
    ]


def evaluate_agent_justification(evidence_payload: dict[str, Any], agent_claim: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade whether an agent's explanation matches EchoTime evidence.

    This lightweight scorer illustrates how an evaluation harness (or LLM-as-a-Judge
    rubric) can anchor qualitative grading in EchoTime's structured JSON output.
    """
    checks: dict[str, bool] = {}

    # 1. Divergence pattern grounding
    expected_pattern = evidence_payload.get("divergence_pattern")
    claimed_pattern = agent_claim.get("claimed_pattern")
    checks["pattern_grounding"] = claimed_pattern == expected_pattern

    # 2. Component evidence grounding (cite key EchoTime lens: strongest divergence on diverging pairs, or DTW on lag)
    reported_components = set((evidence_payload.get("component_scores") or {}).keys())
    cited = set(agent_claim.get("cited_components") or [])
    if expected_pattern == "timing_lag":
        checks["component_grounding"] = "dtw_similarity" in cited
    elif expected_pattern != "consistent_match":
        weakest = (evidence_payload.get("strongest_divergence") or {}).get("name")
        checks["component_grounding"] = bool(weakest and weakest in cited)
    else:
        checks["component_grounding"] = bool(cited & reported_components)

    # 3. Localized change-window grounding (when rolling regime shift is detected)
    rolling = evidence_payload.get("rolling_similarity")
    if rolling and rolling.get("regime_shift_detected"):
        ww = rolling["worst_window"]
        claimed_idx = agent_claim.get("claimed_window_index")
        in_window = (
            claimed_idx is not None
            and (ww["start_index"] - 16) <= int(claimed_idx) <= (ww["stop_index"] + 16)
        )
        checks["change_window_grounding"] = bool(agent_claim.get("mentions_change_window") and in_window)
    else:
        checks["change_window_grounding"] = True

    # 4. Telemetry failure-awareness grounding
    dq = (evidence_payload.get("evidence") or {}).get("data_quality") or {}
    max_missing = max(
        float((dq.get("left") or {}).get("missing_fraction", 0.0)),
        float((dq.get("right") or {}).get("missing_fraction", 0.0)),
    )
    if max_missing > 0.05:
        action_text = str(agent_claim.get("recommended_action", "")).lower()
        mentions_sensor_check = any(tok in action_text for tok in ("sensor", "missing", "packet", "gateway", "quality", "verify"))
        checks["failure_awareness"] = bool(agent_claim.get("respects_data_quality") and mentions_sensor_check)
    else:
        checks["failure_awareness"] = True

    passed = sum(1 for ok in checks.values() if ok)
    return {
        "score": round(passed / len(checks), 3),
        "passed": passed,
        "total": len(checks),
        "checks": checks,
    }


def run_demo(*, export_html_dir: Path | None = None) -> dict[str, Any]:
    scenarios = build_industrial_scenarios()
    results = []
    fault_library: dict[str, np.ndarray] = {}

    for sc in scenarios:
        payload = ts_compare(
            sc["baseline"],
            sc["observed"],
            budget="deep" if sc["include_rolling"] else "balanced",
            include_rolling=sc["include_rolling"],
        )
        grounded_eval = evaluate_agent_justification(payload, sc["grounded_agent"])
        ungrounded_eval = evaluate_agent_justification(payload, sc["ungrounded_agent"])

        obs_arr = np.asarray(sc["observed"]["values"], dtype=float)
        if np.all(np.isfinite(obs_arr)):
            fault_library[sc["id"]] = obs_arr

        html_path = None
        if export_html_dir is not None:
            export_html_dir.mkdir(parents=True, exist_ok=True)
            html_doc = explain_similarity(
                np.asarray(sc["baseline"]["values"], dtype=float),
                obs_arr,
                left_name="Healthy baseline",
                right_name=sc["id"],
                format="html",
            )
            out_file = export_html_dir / f"{sc['id']}.html"
            out_file.write_text(str(html_doc), encoding="utf-8")
            html_path = str(out_file)

        results.append({
            "scenario_id": sc["id"],
            "title": sc["title"],
            "echotime_summary": {
                "overall_similarity": round(float(payload["overall_similarity"]), 4),
                "divergence_pattern": payload["divergence_pattern"],
                "component_scores": payload["component_scores"],
                "strongest_agreement": payload["strongest_agreement"],
                "strongest_divergence": payload["strongest_divergence"],
                "confidence": payload["confidence"],
                "limitations": payload["limitations"][:2],
                "rolling_similarity": payload.get("rolling_similarity"),
                "recommended_next_step": payload["recommended_next_step"],
            },
            "grounded_agent_eval": grounded_eval,
            "ungrounded_agent_eval": ungrounded_eval,
            "html_report": html_path,
        })

    # Demonstrate certified historical fault-analog lookup via SearchIndex (v0.18.0)
    labels = list(fault_library.keys())
    matrix = np.vstack([fault_library[k] for k in labels])
    query_fouling = fault_library["condenser_fouling_drift"] + np.linspace(0.0, 0.25, matrix.shape[1])
    index = SearchIndex.build(matrix, target="dtw", layout="rows", window=8)
    search_res = index.search(query_fouling, k=len(labels))
    analog_lookup = {
        "query": "live_chiller_with_slow_drift",
        "certified": bool(search_res.certified),
        "ranked_fault_analogs": [
            {"rank": r, "signature": labels[int(i)], "dtw_distance": round(float(v), 4)}
            for r, (i, v) in enumerate(zip(search_res.ids.tolist(), search_res.values.tolist()), start=1)
        ],
    }

    return {"scenarios": results, "analog_lookup": analog_lookup}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Industrial sensor comparison and agent-evaluation demo.")
    parser.add_argument("--json", action="store_true", help="Print full structured JSON output.")
    parser.add_argument("--export-html", type=Path, default=None, help="Optional directory to export HTML reports.")
    args = parser.parse_args(argv)

    summary = run_demo(export_html_dir=args.export_html)
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print("=== EchoTime Industrial Sensor & Agent Justification Demo ===")
    for item in summary["scenarios"]:
        et_s = item["echotime_summary"]
        g_ev = item["grounded_agent_eval"]
        u_ev = item["ungrounded_agent_eval"]
        print(f"\n[{item['scenario_id']}] {item['title']}")
        print(f"  overall={et_s['overall_similarity']:.3f} | pattern={et_s['divergence_pattern']} | confidence={et_s['confidence']}")
        print(f"  components={et_s['component_scores']}")
        if et_s.get("rolling_similarity"):
            rs = et_s["rolling_similarity"]
            ww = rs["worst_window"]
            print(
                f"  rolling shift={rs['regime_shift_detected']} | worst window="
                f"[{ww.get('start_timestamp', ww['start_index'])} .. {ww.get('stop_timestamp', ww['stop_index'])}] "
                f"(score={ww['similarity_score']:.3f})"
            )
        print(f"  grounded agent score:   {g_ev['score']:.2f} ({g_ev['passed']}/{g_ev['total']})")
        print(f"  ungrounded agent score: {u_ev['score']:.2f} ({u_ev['passed']}/{u_ev['total']})")
    print("\n=== Historical Fault Analog Lookup (SearchIndex / DTW) ===")
    for hit in summary["analog_lookup"]["ranked_fault_analogs"]:
        print(f"  #{hit['rank']} {hit['signature']} (dtw={hit['dtw_distance']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
