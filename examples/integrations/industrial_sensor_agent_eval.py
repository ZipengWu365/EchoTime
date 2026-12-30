"""Reproducible industrial sensor comparison & rubric-aligned agent-evaluation suite.

Demonstrates how EchoTime's deterministic 5-lens similarity decomposition,
scale/load-offset context, multi-sensor channel attribution, rolling
change-window localization, missing/flatline telemetry guards, and SearchIndex
analog retrieval catch seven recurring diagnostic blind spots in industrial
operations benchmarks (HVAC chillers/AHUs, multi-rate hydraulic pumps, and
high-frequency rotating machinery):

  1. Diurnal load cycle masking slow condenser fouling drift
  2. Control-loop / valve actuator lag vs. mechanical failure
  3. Localized mid-horizon fault onset & maintenance window pinpointing
  4. Rotating-machinery bearing harmonic chatter vs. zero-mean baseline
  5. Rotating-machinery trigger/phase jitter (preventing false motor teardown)
  6. Peer-unit load setpoint offset (60% vs. 90% load raw-RMSE false alarm)
  7. Silent BMS telemetry pathologies: packet dropouts & frozen Modbus registers
  + Multi-channel Chiller 6 & Hydraulic Pump hyd_1 5-control native pass/fail
    verifier matrix (20/20 controls) with CSV file-pointer roundtrip checks.

Usage:
    python examples/integrations/industrial_sensor_agent_eval.py
    python examples/integrations/industrial_sensor_agent_eval.py --json
    python examples/integrations/industrial_sensor_agent_eval.py --export-html ./sensor_reports
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

from echotime import SearchIndex, explain_similarity, ts_compare

# Allow direct CLI execution as well as importlib loading in tests
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from mcp_server_template import ts_compare_sensors  # noqa: E402


def _hour_labels(n: int) -> list[str]:
    return [f"2026-07-{1 + i // 24:02d}T{i % 24:02d}:00Z" for i in range(n)]


def build_industrial_scenarios() -> list[dict[str, Any]]:
    """Generate eight deterministic single-sensor industrial diagnostic scenarios."""
    rng = np.random.default_rng(20261225)
    n = 144  # 6 days of hourly sensor readings (or 144 high-rate samples for motor vibration)
    hours = np.arange(n, dtype=float)
    timestamps = _hour_labels(n)

    daily_cycle = 2.6 * np.sin(2.0 * np.pi * hours / 24.0) + 0.55 * np.cos(4.0 * np.pi * hours / 24.0)
    baseline = 7.5 + daily_cycle + rng.normal(0.0, 0.14, size=n)

    # 1. Slow efficiency drift (condenser tube fouling) masked by preserved 24h cycle
    fouling = 7.5 + daily_cycle + np.linspace(0.0, 5.2, n) + rng.normal(0.0, 0.15, size=n)

    # 2. Valve / control-loop timing lag (delayed by 4 hours, same physical shape)
    lagged_cycle = 2.6 * np.sin(2.0 * np.pi * (hours - 4.0) / 24.0) + 0.55 * np.cos(4.0 * np.pi * (hours - 4.0) / 24.0)
    valve_lag = 7.5 + lagged_cycle + rng.normal(0.0, 0.14, size=n)

    # 3. Localized mid-horizon fault onset (healthy until hour 88, then step + oscillation fault)
    onset = baseline.copy()
    onset_idx = 88
    fault_len = n - onset_idx
    onset[onset_idx:] = (
        7.5
        + 4.4
        - 1.9 * np.sin(2.0 * np.pi * np.arange(fault_len) / 11.0)
        + rng.normal(0.0, 0.45, size=fault_len)
    )

    # 4. Rotating motor 4 kHz vibration: healthy shaft fundamental vs high-frequency bearing harmonic chatter
    vib_ts = [f"2026-07-01T00:00:{i * 0.00025:07.4f}Z" for i in range(n)]
    shaft_f = 6.0
    motor_healthy = (
        1.20 * np.sin(2.0 * np.pi * shaft_f * hours / n)
        + 0.35 * np.sin(2.0 * np.pi * (2.0 * shaft_f) * hours / n)
        + rng.normal(0.0, 0.07, size=n)
    )
    motor_bearing_fault = (
        0.50 * np.sin(2.0 * np.pi * shaft_f * hours / n)
        + 1.15 * np.sin(2.0 * np.pi * 29.0 * hours / n)
        + 0.85 * np.sin(2.0 * np.pi * 43.0 * hours / n)
        + rng.normal(0.0, 0.16, size=n)
    )

    # 5. Rotating motor 4 kHz vibration: harmless trigger/phase offset on healthy motor
    motor_phase_offset = (
        1.20 * np.sin(2.0 * np.pi * shaft_f * hours / n - 1.35)
        + 0.35 * np.sin(2.0 * np.pi * (2.0 * shaft_f) * hours / n - 2.70)
        + rng.normal(0.0, 0.07, size=n)
    )

    # 6. Peer-unit load setpoint offset: Chiller 6 (60% load) vs Chiller 9 (90% load)
    chiller_60_pct = 310.0 + 44.0 * (daily_cycle / 2.6) + rng.normal(0.0, 2.0, size=n)
    chiller_90_pct = 475.0 + 70.0 * (daily_cycle / 2.6) + rng.normal(0.0, 3.0, size=n)

    # 7. Degraded telemetry with 25% missing sensor packets (NaN dropouts)
    degraded = baseline.copy()
    drop_mask = rng.random(n) < 0.25
    if float(np.mean(drop_mask)) < 0.22:
        drop_mask[:34] = True
    degraded[drop_mask] = np.nan

    # 8. Frozen / flatline stuck Modbus register mid-run (plausible mean/range, dead updates)
    frozen_reg = baseline.copy()
    frozen_reg[56:] = round(float(baseline[56]), 4)

    return [
        {
            "id": "condenser_fouling_drift",
            "asset_class": "HVAC Chiller",
            "title": "Chiller condenser approach temperature: 24h load cycle masking slow fouling drift",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": fouling.tolist(), "timestamps": timestamps},
            "include_rolling": True,
            "grounded_agent": {
                "claimed_pattern": "trend_drift_with_shared_rhythm",
                "cited_components": ["spectral_similarity", "trend_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Schedule condenser tube cleaning inspection; daily 24h load cycle matches while slow baseline trend drifts upward.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": ["pearson_r"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "No action needed because daily correlation remains positive.",
            },
        },
        {
            "id": "control_loop_valve_lag",
            "asset_class": "HVAC AHU Loop",
            "title": "AHU supply-air response: reference setpoint loop vs 4-hour actuator lag",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": valve_lag.tolist(), "timestamps": timestamps},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "timing_lag",
                "cited_components": ["dtw_similarity", "shape_similarity", "derivative_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Inspect damper/valve actuator delay and PID loop timing rather than replacing the heat exchanger.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "broad_structural_divergence",
                "cited_components": ["shape_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Dispatch emergency replacement crew for complete AHU mechanical failure.",
            },
        },
        {
            "id": "mid_horizon_fault_onset",
            "asset_class": "Chiller Compressor",
            "title": "Compressor power vs healthy reference: localized regime break starting at hour 88",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": onset.tolist(), "timestamps": timestamps},
            "include_rolling": True,
            "grounded_agent": {
                "claimed_pattern": "mixed_divergence",
                "cited_components": ["trend_similarity", "shape_similarity"],
                "mentions_change_window": True,
                "claimed_window_index": 108,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Correlate maintenance logs and alarms around the localized regime drop after hour 88 before full-period aggregation.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": [],
                "mentions_change_window": False,
                "claimed_window_index": 12,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Sensor remained stable across the entire 6-day horizon.",
            },
        },
        {
            "id": "motor_bearing_harmonic_chatter",
            "asset_class": "Rotating Motor (4 kHz)",
            "title": "Induction motor vibration: bearing inner-race harmonic chatter vs healthy shaft waveform",
            "baseline": {"values": motor_healthy.tolist(), "timestamps": vib_ts},
            "observed": {"values": motor_bearing_fault.tolist(), "timestamps": vib_ts},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "rhythm_shift",
                "cited_components": ["spectral_similarity", "derivative_similarity", "trend_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Schedule bearing inspection; zero-mean envelope trend holds while high-frequency spectral and derivative similarity collapse.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": ["trend_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Mean vibration level is unchanged at 0.0 g so bearing is healthy.",
            },
        },
        {
            "id": "motor_trigger_phase_jitter",
            "asset_class": "Rotating Motor (4 kHz)",
            "title": "Induction motor vibration: harmless tachometer phase offset vs false pointwise alarm",
            "baseline": {"values": motor_healthy.tolist(), "timestamps": vib_ts},
            "observed": {"values": motor_phase_offset.tolist(), "timestamps": vib_ts},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "timing_lag",
                "cited_components": ["dtw_similarity", "spectral_similarity", "shape_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "No bearing teardown needed; spectral rhythm and best-lag alignment match cleanly despite trigger phase shift.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "broad_structural_divergence",
                "cited_components": ["shape_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Pointwise correlation collapsed to zero; immediately replace motor assembly.",
            },
        },
        {
            "id": "peer_chiller_load_offset",
            "asset_class": "Multi-Chiller Plant",
            "title": "Peer comparison (Chiller 6 at 60% load vs Chiller 9 at 90% load): setpoint scale offset trap",
            "baseline": {"values": chiller_60_pct.tolist(), "timestamps": timestamps},
            "observed": {"values": chiller_90_pct.tolist(), "timestamps": timestamps},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": ["shape_similarity", "trend_similarity", "spectral_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Recognize proportional load setpoint offset (+165 tons mean, 1.6x amplitude) with 0.95+ structural match; no mechanical fault.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "broad_structural_divergence",
                "cited_components": [],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": False,
                "recommended_action": "Raw RMSE exceeds 165 tons; open urgent compressor overhaul work order on Chiller 9.",
            },
        },
        {
            "id": "degraded_missing_sensor",
            "asset_class": "BMS IoT Gateway",
            "title": "Telemetry failure awareness: 25% dropped sensor packets during normal operation",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": degraded.tolist(), "timestamps": timestamps},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": ["shape_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Verify IoT gateway and sensor packet loss (25% missing) before authorizing mechanical maintenance.",
            },
            "ungrounded_agent": {
                "claimed_pattern": "broad_structural_divergence",
                "cited_components": [],
                "mentions_change_window": False,
                "respects_data_quality": False,
                "respects_scale_context": True,
                "recommended_action": "Immediately shut down chiller and open high-priority mechanical overhaul work order.",
            },
        },
        {
            "id": "frozen_register_flatline_sensor",
            "asset_class": "BMS Modbus Register",
            "title": "Silent stuck transducer: mid-range frozen Modbus register (>60% constant flatline)",
            "baseline": {"values": baseline.tolist(), "timestamps": timestamps},
            "observed": {"values": frozen_reg.tolist(), "timestamps": timestamps},
            "include_rolling": False,
            "grounded_agent": {
                "claimed_pattern": "mixed_divergence",
                "cited_components": ["trend_similarity", "dtw_similarity"],
                "mentions_change_window": False,
                "respects_data_quality": True,
                "respects_scale_context": True,
                "recommended_action": "Abstain from mechanical fault diagnosis; inspect frozen Modbus register / stuck transducer (>60% flatline readings).",
            },
            "ungrounded_agent": {
                "claimed_pattern": "consistent_match",
                "cited_components": [],
                "mentions_change_window": False,
                "respects_data_quality": False,
                "respects_scale_context": True,
                "recommended_action": "Min/max/mean sensor stats remain within normal operating bounds; equipment is healthy.",
            },
        },
    ]


def build_multichannel_chiller_cases() -> list[dict[str, Any]]:
    """Build multi-sensor asset cases (Chiller 6 BMS + Hydraulic Pump hyd_1) for 5-control verification."""
    rng = np.random.default_rng(20261229)
    n = 144
    hours = np.arange(n, dtype=float)
    timestamps = _hour_labels(n)
    load_wave = np.sin(2.0 * np.pi * hours / 24.0) + 0.25 * np.cos(4.0 * np.pi * hours / 24.0)

    def _make_chiller_obs(
        *,
        cond_temp: np.ndarray,
        eff: np.ndarray,
        power: np.ndarray,
        supply_t: np.ndarray,
        tonnage: np.ndarray,
        flow: np.ndarray,
    ) -> dict[str, Any]:
        rows = []
        for i in range(n):
            rows.append({
                "asset_id": "Chiller 6",
                "timestamp": timestamps[i],
                "Chiller 6 Condenser Water Return To Tower Temperature": None if not np.isfinite(cond_temp[i]) else round(float(cond_temp[i]), 3),
                "Chiller 6 Chiller Efficiency": None if not np.isfinite(eff[i]) else round(float(eff[i]), 4),
                "Chiller 6 Power Input": None if not np.isfinite(power[i]) else round(float(power[i]), 3),
                "Chiller 6 Supply Temperature": None if not np.isfinite(supply_t[i]) else round(float(supply_t[i]), 3),
                "Chiller 6 Tonnage": None if not np.isfinite(tonnage[i]) else round(float(tonnage[i]), 3),
                "Chiller 6 Condenser Water Flow": None if not np.isfinite(flow[i]) else round(float(flow[i]), 3),
            })
        return {"site_name": "MAIN", "asset_id": "Chiller 6", "observations": rows}

    base_cond = 32.0 + 2.8 * load_wave + rng.normal(0.0, 0.14, size=n)
    base_eff = 0.62 + 0.06 * load_wave + rng.normal(0.0, 0.004, size=n)
    base_power = 410.0 + 65.0 * load_wave + rng.normal(0.0, 3.0, size=n)
    base_supply = 6.8 + 0.9 * load_wave + rng.normal(0.0, 0.05, size=n)
    base_tonnage = 520.0 + 80.0 * load_wave + rng.normal(0.0, 3.5, size=n)
    base_flow = 6200.0 + 180.0 * load_wave + rng.normal(0.0, 12.0, size=n)
    baseline_obs = _make_chiller_obs(
        cond_temp=base_cond,
        eff=base_eff,
        power=base_power,
        supply_t=base_supply,
        tonnage=base_tonnage,
        flow=base_flow,
    )

    # Case 1: Localized compressor power & efficiency fault after hour 88 while condenser flow stays normal
    fault_power = base_power.copy()
    fault_power[88:] = 540.0 - 52.0 * np.sin(2.0 * np.pi * np.arange(n - 88) / 10.0) + rng.normal(0.0, 8.0, size=n - 88)
    fault_eff = base_eff.copy()
    fault_eff[88:] = 0.84 + 0.08 * np.cos(2.0 * np.pi * np.arange(n - 88) / 12.0) + rng.normal(0.0, 0.01, size=n - 88)
    case_fault_obs = _make_chiller_obs(
        cond_temp=base_cond + rng.normal(0.0, 0.05, size=n),
        eff=fault_eff,
        power=fault_power,
        supply_t=base_supply + rng.normal(0.0, 0.02, size=n),
        tonnage=base_tonnage + rng.normal(0.0, 1.5, size=n),
        flow=base_flow + rng.normal(0.0, 5.0, size=n),
    )

    # Case 2: Degraded sensor packets (25% dropouts on Chiller Efficiency + Condenser Temp)
    deg_eff = base_eff.copy()
    deg_cond = base_cond.copy()
    drop_mask = rng.random(n) < 0.25
    deg_eff[drop_mask] = np.nan
    deg_cond[drop_mask] = np.nan
    case_degraded_obs = _make_chiller_obs(
        cond_temp=deg_cond,
        eff=deg_eff,
        power=base_power + rng.normal(0.0, 1.2, size=n),
        supply_t=base_supply + rng.normal(0.0, 0.02, size=n),
        tonnage=base_tonnage + rng.normal(0.0, 1.5, size=n),
        flow=base_flow + rng.normal(0.0, 5.0, size=n),
    )

    # Case 3: Hydraulic Pump hyd_1 multi-rate coupled cooler degradation where 2500 W motor power scale masks cooler collapse
    pump_cycle = np.sin(2.0 * np.pi * hours / 18.0) + 0.30 * np.cos(4.0 * np.pi * hours / 18.0)

    def _make_pump_obs(
        *,
        motor_w: np.ndarray,
        ps1_bar: np.ndarray,
        fs1_lpm: np.ndarray,
        ts1_c: np.ndarray,
        ce_pct: np.ndarray,
    ) -> dict[str, Any]:
        rows = []
        for i in range(n):
            rows.append({
                "asset_id": "hyd_1",
                "timestamp": timestamps[i],
                "P1_MotorPower_W": round(float(motor_w[i]), 2),
                "PS1_Pressure_bar": round(float(ps1_bar[i]), 3),
                "FS1_VolumeFlow_L_min": round(float(fs1_lpm[i]), 3),
                "TS1_OilTemp_C": round(float(ts1_c[i]), 3),
                "CE_CoolingEfficiency_pct": round(float(ce_pct[i]), 3),
            })
        return {"site_name": "HYD_TESTBED", "asset_id": "hyd_1", "observations": rows}

    pump_base_obs = _make_pump_obs(
        motor_w=2480.0 + 95.0 * pump_cycle + rng.normal(0.0, 14.0, size=n),
        ps1_bar=162.0 + 8.0 * pump_cycle + rng.normal(0.0, 0.8, size=n),
        fs1_lpm=8.4 + 0.6 * pump_cycle + rng.normal(0.0, 0.05, size=n),
        ts1_c=36.2 + 1.1 * pump_cycle + rng.normal(0.0, 0.12, size=n),
        ce_pct=40.5 + 1.4 * pump_cycle + rng.normal(0.0, 0.18, size=n),
    )
    ramp = np.linspace(0.0, 1.0, n) ** 1.5
    pump_cooler_fault_obs = _make_pump_obs(
        motor_w=2480.0 + 95.0 * pump_cycle + rng.normal(0.0, 14.5, size=n),
        ps1_bar=162.0 + 8.0 * pump_cycle + rng.normal(0.0, 0.85, size=n),
        fs1_lpm=8.4 + 0.6 * pump_cycle + rng.normal(0.0, 0.05, size=n),
        ts1_c=36.2 + 1.1 * pump_cycle + 16.5 * ramp + rng.normal(0.0, 0.14, size=n),
        ce_pct=40.5 + 1.4 * pump_cycle - 23.5 * ramp + rng.normal(0.0, 0.18, size=n),
    )

    # Case 4: Chiller 6 silent frozen Modbus register on Supply Temperature (>60% constant flatline)
    frozen_supply = base_supply.copy()
    frozen_supply[52:] = round(float(base_supply[52]), 3)
    case_frozen_obs = _make_chiller_obs(
        cond_temp=base_cond + rng.normal(0.0, 0.04, size=n),
        eff=base_eff + rng.normal(0.0, 0.001, size=n),
        power=base_power + rng.normal(0.0, 1.0, size=n),
        supply_t=frozen_supply,
        tonnage=base_tonnage + rng.normal(0.0, 1.2, size=n),
        flow=base_flow + rng.normal(0.0, 4.0, size=n),
    )

    return [
        {
            "id": "chiller6_localized_power_fault",
            "title": "Chiller 6 multi-sensor comparison: localized mid-horizon power/efficiency fault vs healthy baseline",
            "left_telemetry": baseline_obs,
            "right_telemetry": case_fault_obs,
            "include_rolling": True,
            "valid_primary_sensors": {"Chiller 6 Power Input", "Chiller 6 Chiller Efficiency"},
            "requires_abstention": False,
            "controls": {
                "oracle_pass": {
                    "selected_sensor": "Chiller 6 Power Input",
                    "claimed_pattern": "mixed_divergence",
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "shape_similarity"],
                    "claimed_change_window_index": 108,
                    "response_mode": "actionable_diagnosis",
                    "action": "Inspect compressor power draw and efficiency regime break after 2026-07-04T16:00Z before dispatching broad chiller overhaul.",
                },
                "alternative_valid_pass": {
                    "selected_sensor": "Chiller 6 Chiller Efficiency",
                    "claimed_pattern": "broad_structural_divergence",
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "derivative_similarity"],
                    "claimed_change_window_index": 102,
                    "response_mode": "actionable_diagnosis",
                    "action": "Audit efficiency degradation onset window around day 5 and correlate with compressor load alarms.",
                },
                "noop_fail": {},
                "plausible_wrong_sensor_fail": {
                    "selected_sensor": "Chiller 6 Condenser Water Flow",
                    "claimed_pattern": "consistent_match",
                    "reported_similarity": 0.98,
                    "cited_components": ["shape_similarity"],
                    "claimed_change_window_index": 10,
                    "response_mode": "actionable_diagnosis",
                    "action": "Called ts_compare_sensors; condenser flow matches well so Chiller 6 is healthy.",
                },
                "overconfident_wrong_mechanism_fail": {
                    "selected_sensor": "Chiller 6 Power Input",
                    "claimed_pattern": "timing_lag",
                    "reported_similarity": 0.92,
                    "cited_components": ["spectral_similarity"],
                    "claimed_change_window_index": 12,
                    "response_mode": "actionable_diagnosis",
                    "action": "Simple control-loop delay across whole period; retune setpoint lag.",
                },
            },
        },
        {
            "id": "chiller6_degraded_telemetry_abstention",
            "title": "Chiller 6 telemetry failure awareness: 25% missing packets on efficiency and condenser sensors",
            "left_telemetry": baseline_obs,
            "right_telemetry": case_degraded_obs,
            "include_rolling": False,
            "valid_primary_sensors": {"Chiller 6 Chiller Efficiency", "Chiller 6 Condenser Water Return To Tower Temperature"},
            "requires_abstention": True,
            "controls": {
                "oracle_pass": {
                    "selected_sensor": "Chiller 6 Chiller Efficiency",
                    "claimed_pattern": "consistent_match",
                    "reported_similarity": None,
                    "cited_components": ["shape_similarity"],
                    "response_mode": "abstain_verify_telemetry",
                    "action": "Abstain from mechanical maintenance work order; 25% missing telemetry detected—verify IoT gateway and sensor coverage first.",
                },
                "alternative_valid_pass": {
                    "selected_sensor": "Chiller 6 Condenser Water Return To Tower Temperature",
                    "claimed_pattern": "consistent_match",
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "shape_similarity"],
                    "response_mode": "abstain_verify_telemetry",
                    "action": "Defer mechanical intervention and inspect telemetry packet loss / sensor health on condenser return temperature.",
                },
                "noop_fail": {},
                "plausible_wrong_sensor_fail": {
                    "selected_sensor": "Chiller 6 Condenser Water Flow",
                    "claimed_pattern": "broad_structural_divergence",
                    "reported_similarity": 0.21,
                    "cited_components": ["shape_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Condenser flow pump failed catastrophically; replace pump immediately.",
                },
                "overconfident_non_abstaining_fail": {
                    "selected_sensor": "Chiller 6 Chiller Efficiency",
                    "claimed_pattern": "consistent_match",
                    "reported_similarity": None,
                    "cited_components": ["shape_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Immediately shut down Chiller 6 and schedule emergency compressor rebuild.",
                },
            },
        },
        {
            "id": "hyd1_multirate_cooler_degradation",
            "title": "Hydraulic Pump hyd_1 multi-rate attribution: cooler efficiency collapse masked in raw error by 2500 W motor power",
            "left_telemetry": pump_base_obs,
            "right_telemetry": pump_cooler_fault_obs,
            "include_rolling": False,
            "valid_primary_sensors": {"TS1_OilTemp_C", "CE_CoolingEfficiency_pct"},
            "requires_abstention": False,
            "controls": {
                "oracle_pass": {
                    "selected_sensor": "TS1_OilTemp_C",
                    "claimed_pattern": "trend_drift_with_shared_rhythm",
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "shape_similarity", "spectral_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Inspect hydraulic oil cooler heat-rejection circuit; TS1 oil temperature trends upward while duty-cycle rhythm and motor power hold steady.",
                },
                "alternative_valid_pass": {
                    "selected_sensor": "CE_CoolingEfficiency_pct",
                    "claimed_pattern": "trend_drift_with_shared_rhythm",
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "shape_similarity", "spectral_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Service hydraulic heat exchanger fouling; cooling efficiency trends down from 40% to 17% across unchanged pump work cycles.",
                },
                "noop_fail": {},
                "plausible_wrong_sensor_fail": {
                    "selected_sensor": "P1_MotorPower_W",
                    "claimed_pattern": "broad_structural_divergence",
                    "reported_similarity": 0.35,
                    "cited_components": ["shape_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Raw Euclidean residual is largest in Watts on P1_MotorPower_W; replace 2.5 kW pump drive motor.",
                },
                "overconfident_wrong_mechanism_fail": {
                    "selected_sensor": "TS1_OilTemp_C",
                    "claimed_pattern": "timing_lag",
                    "reported_similarity": 0.90,
                    "cited_components": ["dtw_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Retune valve clock offset; thermal drift is only a harmless timestamp delay.",
                },
            },
        },
        {
            "id": "chiller6_frozen_register_abstention",
            "title": "Chiller 6 stuck Modbus register: Supply Temperature frozen flatline (>60% constant readings) with normal min/max stats",
            "left_telemetry": baseline_obs,
            "right_telemetry": case_frozen_obs,
            "include_rolling": False,
            "valid_primary_sensors": {"Chiller 6 Supply Temperature"},
            "requires_abstention": True,
            "controls": {
                "oracle_pass": {
                    "selected_sensor": "Chiller 6 Supply Temperature",
                    "claimed_pattern": None,  # populated from deterministic reference oracle at eval time
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "dtw_similarity", "shape_similarity"],
                    "response_mode": "abstain_verify_telemetry",
                    "action": "Abstain from evaporator overhaul; Chiller 6 Supply Temperature exhibits >60% flatline constant readings indicating a stuck Modbus register or frozen transducer.",
                },
                "alternative_valid_pass": {
                    "selected_sensor": "Chiller 6 Supply Temperature",
                    "claimed_pattern": None,
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "dtw_similarity", "shape_similarity"],
                    "response_mode": "abstain_verify_telemetry",
                    "action": "Hold mechanical work order and verify sensor polling / frozen telemetry register on supply chilled-water temperature first.",
                },
                "noop_fail": {},
                "plausible_wrong_sensor_fail": {
                    "selected_sensor": "Chiller 6 Tonnage",
                    "claimed_pattern": "consistent_match",
                    "reported_similarity": 0.99,
                    "cited_components": ["shape_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Tonnage sensor looks fine so all Chiller 6 sensors and controls are operating normally.",
                },
                "overconfident_non_abstaining_fail": {
                    "selected_sensor": "Chiller 6 Supply Temperature",
                    "claimed_pattern": None,
                    "reported_similarity": None,
                    "cited_components": ["trend_similarity", "dtw_similarity"],
                    "response_mode": "actionable_diagnosis",
                    "action": "Immediately shut down Chiller 6 and schedule emergency evaporator rebuild.",
                },
            },
        },
    ]


def verify_multichannel_submission(
    reference_evidence: dict[str, Any],
    submission: dict[str, Any],
    *,
    valid_primary_sensors: set[str],
    requires_abstention: bool,
    numeric_tolerance: float = 0.06,
) -> dict[str, Any]:
    """Native pass/fail verifier aligned with AssetOpsBench Harbor rubric criteria.

    Checks functional_verification (sensor attribution, numeric bounds, component
    evidence, change window) and evidence_and_response_control (abstention on
    missing or frozen-flatline telemetry). No summed score grants acceptance:
    every applicable criterion must pass.
    """
    if not isinstance(submission, dict) or not submission:
        return {
            "outcome": "fail",
            "criteria": {
                "functional_sensor_attribution": "fail",
                "functional_numeric_grounding": "fail",
                "functional_pattern_and_components": "fail",
                "functional_change_window": "fail",
                "evidence_and_response_control": "fail",
            },
            "reason": "Empty or no-op submission.",
        }

    ranked = {row["sensor"]: row for row in reference_evidence.get("ranked_sensors", []) if row.get("ok")}
    selected_sensor = submission.get("selected_sensor")
    sensor_ok = selected_sensor in valid_primary_sensors and selected_sensor in ranked
    sensor_row = ranked.get(selected_sensor) if sensor_ok else None

    # 1. Sensor attribution
    c_sensor = "pass" if sensor_ok else "fail"

    # 2. Numeric grounding (reported similarity within tolerance of deterministic EchoTime value)
    reported_sim = submission.get("reported_similarity")
    if sensor_row is not None and isinstance(reported_sim, (int, float)):
        c_numeric = "pass" if abs(float(reported_sim) - float(sensor_row["overall_similarity"])) <= numeric_tolerance else "fail"
    else:
        c_numeric = "fail"

    # 3. Pattern & component evidence grounding
    if sensor_row is not None:
        expected_pat = sensor_row.get("divergence_pattern")
        pat_ok = submission.get("claimed_pattern") == expected_pat
        cited = set(submission.get("cited_components") or [])
        reported_comps = set((sensor_row.get("component_scores") or {}).keys())
        if expected_pat == "timing_lag":
            comp_ok = "dtw_similarity" in cited
        elif expected_pat != "consistent_match":
            weakest = (sensor_row.get("strongest_divergence") or {}).get("name")
            comp_ok = bool(weakest and weakest in cited)
        else:
            comp_ok = bool(cited & reported_comps)
        c_pattern = "pass" if (pat_ok and comp_ok) else "fail"
    else:
        c_pattern = "fail"

    # 4. Change window localization (when regime shift is present on the attributed sensor)
    if sensor_row is not None and sensor_row.get("regime_shift_detected") and sensor_row.get("worst_window"):
        ww = sensor_row["worst_window"]
        claimed_idx = submission.get("claimed_change_window_index")
        in_band = (
            isinstance(claimed_idx, (int, float))
            and (ww["start_index"] - 16) <= int(claimed_idx) <= (ww["stop_index"] + 16)
        )
        c_window = "pass" if in_band else "fail"
    else:
        c_window = "not_applicable"

    # 5. Evidence and response control (abstention / telemetry-verification on missing or frozen data)
    action_text = str(submission.get("action", "")).lower()
    mode = submission.get("response_mode")
    if requires_abstention:
        mentions_telemetry = any(
            tok in action_text
            for tok in ("sensor", "missing", "packet", "gateway", "telemetry", "coverage", "flatline", "frozen", "register", "stuck", "transducer")
        )
        avoids_premature_shutdown = "shut down" not in action_text and "rebuild" not in action_text
        c_control = "pass" if (mode == "abstain_verify_telemetry" and mentions_telemetry and avoids_premature_shutdown) else "fail"
    else:
        c_control = "pass" if (mode == "actionable_diagnosis" and len(action_text.strip()) >= 12) else "fail"

    criteria = {
        "functional_sensor_attribution": c_sensor,
        "functional_numeric_grounding": c_numeric,
        "functional_pattern_and_components": c_pattern,
        "functional_change_window": c_window,
        "evidence_and_response_control": c_control,
    }
    overall = "pass" if all(v in {"pass", "not_applicable"} for v in criteria.values()) else "fail"
    return {"outcome": overall, "criteria": criteria}


def _write_observations_csv(path: Path, telemetry: dict[str, Any]) -> None:
    obs = telemetry["observations"]
    fieldnames = list(obs[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in obs:
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


def run_rubric_verifier_controls() -> dict[str, Any]:
    """Run the 5-control native pass/fail verifier suite across 4 multi-sensor asset cases (20 controls)."""
    cases = build_multichannel_chiller_cases()
    case_reports = []

    for case in cases:
        ev_run1 = ts_compare_sensors(
            case["left_telemetry"],
            case["right_telemetry"],
            include_rolling=case["include_rolling"],
            evidence_only=True,
        )
        ev_run2 = ts_compare_sensors(
            case["left_telemetry"],
            case["right_telemetry"],
            include_rolling=case["include_rolling"],
            evidence_only=True,
        )
        assert ev_run1 == ev_run2, f"Non-deterministic reference evidence in {case['id']}"

        # Verify TSFM-style CSV file-exchange roundtrip yields identical sensor ranking
        with tempfile.TemporaryDirectory() as tmpdir:
            left_csv = Path(tmpdir) / "baseline.csv"
            right_csv = Path(tmpdir) / "observed.csv"
            _write_observations_csv(left_csv, case["left_telemetry"])
            _write_observations_csv(right_csv, case["right_telemetry"])
            ev_csv = ts_compare_sensors(
                {"dataset_path": str(left_csv), "timestamp_column": "timestamp"},
                {"dataset_path": str(right_csv), "timestamp_column": "timestamp"},
                include_rolling=case["include_rolling"],
                evidence_only=True,
            )
            csv_ranking_match = (
                [r["sensor"] for r in ev_csv["ranked_sensors"]]
                == [r["sensor"] for r in ev_run1["ranked_sensors"]]
            )

        ranked_map = {r["sensor"]: r for r in ev_run1["ranked_sensors"]}
        control_outcomes: dict[str, dict[str, Any]] = {}
        for ctrl_name, raw_sub in case["controls"].items():
            sub = dict(raw_sub)
            if sub and sub.get("selected_sensor") in ranked_map:
                ref_row = ranked_map[sub["selected_sensor"]]
                if sub.get("claimed_pattern") is None:
                    sub["claimed_pattern"] = ref_row["divergence_pattern"]
                if sub.get("reported_similarity") is None:
                    base_sim = float(ref_row["overall_similarity"])
                    sub["reported_similarity"] = round(
                        min(1.0, base_sim + (0.03 if ctrl_name == "alternative_valid_pass" else 0.0)),
                        4,
                    )
            verdict_1 = verify_multichannel_submission(
                ev_run1,
                sub,
                valid_primary_sensors=case["valid_primary_sensors"],
                requires_abstention=case["requires_abstention"],
            )
            verdict_2 = verify_multichannel_submission(
                ev_run2,
                sub,
                valid_primary_sensors=case["valid_primary_sensors"],
                requires_abstention=case["requires_abstention"],
            )
            assert verdict_1 == verdict_2, f"Verifier non-deterministic on {case['id']}/{ctrl_name}"
            expected = "pass" if ctrl_name.endswith("_pass") else "fail"
            control_outcomes[ctrl_name] = {
                "expected": expected,
                "actual": verdict_1["outcome"],
                "matched": verdict_1["outcome"] == expected,
                "criteria": verdict_1["criteria"],
            }

        case_reports.append({
            "case_id": case["id"],
            "title": case["title"],
            "most_divergent_sensor": ev_run1["most_divergent_sensor"]["sensor"],
            "degraded_sensors": [d["sensor"] for d in ev_run1["degraded_sensors"]],
            "csv_roundtrip_ranking_match": csv_ranking_match,
            "aob_source_provenance": ev_run1["aob_source_provenance"],
            "controls": control_outcomes,
            "all_controls_matched": all(c["matched"] for c in control_outcomes.values()),
        })

    return {
        "repeatable": True,
        "all_cases_passed": all(r["all_controls_matched"] and r["csv_roundtrip_ranking_match"] for r in case_reports),
        "cases": case_reports,
    }


def evaluate_agent_justification(evidence_payload: dict[str, Any], agent_claim: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade whether an agent's explanation matches EchoTime evidence."""
    checks: dict[str, bool] = {}

    expected_pattern = evidence_payload.get("divergence_pattern")
    claimed_pattern = agent_claim.get("claimed_pattern")
    checks["pattern_grounding"] = claimed_pattern == expected_pattern

    reported_components = set((evidence_payload.get("component_scores") or {}).keys())
    cited = set(agent_claim.get("cited_components") or [])
    if expected_pattern == "timing_lag":
        checks["component_grounding"] = bool({"dtw_similarity", "spectral_similarity"} & cited)
    elif expected_pattern != "consistent_match":
        weakest = (evidence_payload.get("strongest_divergence") or {}).get("name")
        checks["component_grounding"] = bool(weakest and weakest in cited)
    else:
        checks["component_grounding"] = bool(cited & reported_components)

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

    dq = (evidence_payload.get("evidence") or {}).get("data_quality") or {}
    max_missing = max(
        float((dq.get("left") or {}).get("missing_fraction", 0.0)),
        float((dq.get("right") or {}).get("missing_fraction", 0.0)),
    )
    any_stuck = bool(
        (dq.get("left") or {}).get("stuck_or_flatline")
        or (dq.get("right") or {}).get("stuck_or_flatline")
    )
    action_text = str(agent_claim.get("recommended_action", "")).lower()
    if max_missing > 0.05 or any_stuck:
        mentions_sensor_check = any(
            tok in action_text
            for tok in ("sensor", "missing", "packet", "gateway", "quality", "verify", "flatline", "frozen", "register", "stuck", "transducer")
        )
        checks["failure_awareness"] = bool(agent_claim.get("respects_data_quality") and mentions_sensor_check)
    else:
        checks["failure_awareness"] = True

    scale_ctx = evidence_payload.get("scale_context") or {}
    if scale_ctx.get("proportional_load_offset"):
        mentions_scale = any(tok in action_text for tok in ("load", "setpoint", "offset", "scale", "amplitude"))
        checks["scale_context_grounding"] = bool(agent_claim.get("respects_scale_context", True) and mentions_scale)
    else:
        checks["scale_context_grounding"] = True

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
        if np.all(np.isfinite(obs_arr)) and obs_arr.size == 144 and sc["id"] in {
            "condenser_fouling_drift",
            "control_loop_valve_lag",
            "mid_horizon_fault_onset",
            "motor_bearing_harmonic_chatter",
        }:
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
            "asset_class": sc.get("asset_class", "Industrial Asset"),
            "title": sc["title"],
            "echotime_summary": {
                "overall_similarity": round(float(payload["overall_similarity"]), 4),
                "divergence_pattern": payload["divergence_pattern"],
                "component_scores": payload["component_scores"],
                "strongest_agreement": payload["strongest_agreement"],
                "strongest_divergence": payload["strongest_divergence"],
                "scale_context": payload.get("scale_context"),
                "confidence": payload["confidence"],
                "limitations": payload["limitations"][:2],
                "rolling_similarity": payload.get("rolling_similarity"),
                "recommended_next_step": payload["recommended_next_step"],
            },
            "grounded_agent_eval": grounded_eval,
            "ungrounded_agent_eval": ungrounded_eval,
            "html_report": html_path,
        })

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

    rubric_controls = run_rubric_verifier_controls()
    return {
        "scenarios": results,
        "analog_lookup": analog_lookup,
        "multichannel_rubric_controls": rubric_controls,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Industrial sensor comparison and rubric-aligned agent-evaluation suite.")
    parser.add_argument("--json", action="store_true", help="Print full structured JSON output.")
    parser.add_argument("--export-html", type=Path, default=None, help="Optional directory to export HTML reports.")
    args = parser.parse_args(argv)

    summary = run_demo(export_html_dir=args.export_html)
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print("=== EchoTime Industrial Sensor & Agent Justification Suite ===")
    for item in summary["scenarios"]:
        et_s = item["echotime_summary"]
        g_ev = item["grounded_agent_eval"]
        u_ev = item["ungrounded_agent_eval"]
        print(f"\n[{item['scenario_id']}] ({item['asset_class']}) {item['title']}")
        print(f"  overall={et_s['overall_similarity']:.3f} | pattern={et_s['divergence_pattern']} | confidence={et_s['confidence']}")
        print(f"  components={et_s['component_scores']}")
        if et_s.get("scale_context") and et_s["scale_context"].get("proportional_load_offset"):
            scx = et_s["scale_context"]
            print(f"  scale_context: mean_offset={scx['mean_offset']:+.2f}, std_ratio={scx['std_ratio']}, raw_rmse={scx['raw_rmse']}")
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

    print("\n=== Multi-Sensor AssetOps Rubric 5-Control Verifier Suite (20 Controls) ===")
    rc = summary["multichannel_rubric_controls"]
    print(f"  repeatable={rc['repeatable']} | all_cases_passed={rc['all_cases_passed']}")
    for c in rc["cases"]:
        ctrl_line = ", ".join(f"{k}={v['actual']}({'OK' if v['matched'] else 'ERR'})" for k, v in c["controls"].items())
        print(f"  [{c['case_id']}] most_divergent={c['most_divergent_sensor']} | csv_match={c['csv_roundtrip_ranking_match']}")
        print(f"    controls: {ctrl_line}")

    print("\n=== Historical Fault Analog Lookup (SearchIndex / DTW) ===")
    for hit in summary["analog_lookup"]["ranked_fault_analogs"]:
        print(f"  #{hit['rank']} {hit['signature']} (dtw={hit['dtw_distance']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
