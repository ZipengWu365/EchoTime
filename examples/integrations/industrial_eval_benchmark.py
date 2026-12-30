"""Deterministic 7-regime benchmark comparing EchoTime vs single-metric baselines.

Evaluates 7-class diagnostic accuracy, timing-lag & peer-load false-alarm rates,
localized fault-onset window hit rate, degraded/frozen-sensor abstention F1,
CPU latency, and compact JSON payload size across randomized industrial telemetry
trials spanning HVAC chillers/AHUs, multi-unit load offsets, rotating machinery
bearing harmonics, and BMS sensor pathologies (packet dropouts & frozen registers).

Usage:
    python examples/integrations/industrial_eval_benchmark.py
    python examples/integrations/industrial_eval_benchmark.py --trials-per-regime 24 --json
    python examples/integrations/industrial_eval_benchmark.py --out benchmark_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

import echotime as et
from echotime import ts_compare

REGIMES = (
    "healthy_match",
    "peer_unit_load_offset",
    "slow_fouling_drift",
    "control_loop_lag",
    "harmonic_bearing_chatter",
    "localized_fault_onset",
    "degraded_or_flatline_sensor",
)


def _generate_trial(rng: np.random.Generator, regime: str, trial_idx: int = 0, n: int = 144) -> dict[str, Any]:
    hours = np.arange(n, dtype=float)
    timestamps = [f"2026-07-{1 + i // 24:02d}T{i % 24:02d}:00Z" for i in range(n)]
    amp1 = rng.uniform(2.0, 3.4)
    amp2 = rng.uniform(0.35, 0.75)
    phase0 = rng.uniform(0.0, 2.0 * np.pi)
    noise_sd = rng.uniform(0.10, 0.20)

    signal = amp1 * np.sin(2.0 * np.pi * hours / 24.0 + phase0) + amp2 * np.cos(4.0 * np.pi * hours / 24.0 + phase0)
    baseline = 10.0 + signal + rng.normal(0.0, noise_sd, size=n)
    onset_idx: int | None = None

    if regime == "healthy_match":
        observed = 10.0 + rng.uniform(0.95, 1.05) * signal + rng.normal(0.0, noise_sd, size=n)
    elif regime == "peer_unit_load_offset":
        gain = rng.uniform(1.48, 1.92)
        level_offset = rng.uniform(12.0, 26.0)
        observed = (10.0 + level_offset) + gain * signal + rng.normal(0.0, noise_sd * gain, size=n)
    elif regime == "slow_fouling_drift":
        drift_amp = rng.uniform(4.4, 6.8)
        observed = 10.0 + signal + np.linspace(0.0, drift_amp, n) + rng.normal(0.0, noise_sd, size=n)
    elif regime == "control_loop_lag":
        lag_h = rng.uniform(3.2, 5.4)
        lagged = (
            amp1 * np.sin(2.0 * np.pi * (hours - lag_h) / 24.0 + phase0)
            + amp2 * np.cos(4.0 * np.pi * (hours - lag_h) / 24.0 + phase0)
        )
        observed = 10.0 + lagged + rng.normal(0.0, noise_sd, size=n)
    elif regime == "harmonic_bearing_chatter":
        shaft_f = rng.uniform(5.0, 7.0)
        baseline = (
            1.25 * np.sin(2.0 * np.pi * shaft_f * hours / n + phase0)
            + 0.35 * np.sin(2.0 * np.pi * (2.0 * shaft_f) * hours / n + phase0)
            + rng.normal(0.0, 0.08, size=n)
        )
        h1 = rng.uniform(26.0, 32.0)
        h2 = rng.uniform(40.0, 48.0)
        observed = (
            0.45 * np.sin(2.0 * np.pi * shaft_f * hours / n + phase0)
            + rng.uniform(1.05, 1.35) * np.sin(2.0 * np.pi * h1 * hours / n)
            + rng.uniform(0.75, 1.00) * np.sin(2.0 * np.pi * h2 * hours / n)
            + rng.normal(0.0, 0.15, size=n)
        )
    elif regime == "localized_fault_onset":
        onset_idx = int(rng.integers(78, 100))
        observed = 10.0 + signal + rng.normal(0.0, noise_sd, size=n)
        fault_len = n - onset_idx
        fault_period = rng.uniform(9.0, 14.0)
        observed[onset_idx:] = (
            10.0
            + rng.uniform(4.0, 5.6)
            - rng.uniform(1.7, 2.5) * np.sin(2.0 * np.pi * np.arange(fault_len) / fault_period)
            + rng.normal(0.0, 0.40, size=fault_len)
        )
    elif regime == "degraded_or_flatline_sensor":
        observed = 10.0 + signal + rng.normal(0.0, noise_sd, size=n)
        if trial_idx % 2 == 0:
            # Packet-dropout pathology (>=22% NaN observations)
            miss_rate = rng.uniform(0.23, 0.34)
            mask = rng.random(n) < miss_rate
            if float(np.mean(mask)) < 0.21:
                mask[rng.choice(n, size=int(np.ceil(0.24 * n)), replace=False)] = True
            observed[mask] = np.nan
        else:
            # Silent stuck/frozen Modbus register pathology (>=52% constant readings at plausible mid-range value)
            freeze_start = int(rng.integers(36, 62))
            observed[freeze_start:] = round(float(observed[freeze_start]), 5)
    else:
        raise ValueError(f"Unknown regime: {regime!r}")

    return {
        "regime": regime,
        "baseline": baseline,
        "observed": observed,
        "timestamps": timestamps,
        "onset_idx": onset_idx,
    }


def _classify_raw_rmse_stats_baseline(left: np.ndarray, right: np.ndarray) -> str:
    """Single-metric baseline mimicking raw RMSE + basic min/max/mean/std stats."""
    n_miss = int(np.count_nonzero(~np.isfinite(right)))
    if n_miss / max(right.size, 1) >= 0.20:
        return "degraded_or_flatline_sensor"
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 4:
        return "degraded_or_flatline_sensor"
    lx, rx = left[mask], right[mask]
    if float(np.std(rx)) <= 1e-6:
        return "degraded_or_flatline_sensor"
    raw_rmse = float(np.sqrt(np.mean((lx - rx) ** 2)))
    ref_sd = max(float(np.std(lx)), 1e-6)
    rel_rmse = raw_rmse / ref_sd
    if rel_rmse <= 0.35:
        return "healthy_match"
    if rel_rmse <= 1.25:
        return "slow_fouling_drift"
    return "localized_fault_onset"


def _classify_pearson_baseline(left: np.ndarray, right: np.ndarray) -> str:
    n_miss = int(np.count_nonzero(~np.isfinite(right)))
    if n_miss / max(right.size, 1) >= 0.20:
        return "degraded_or_flatline_sensor"
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 4:
        return "degraded_or_flatline_sensor"
    r = float(np.corrcoef(left[mask], right[mask])[0, 1])
    if not np.isfinite(r):
        return "degraded_or_flatline_sensor"
    if r >= 0.72:
        return "healthy_match"
    if r >= 0.35:
        return "slow_fouling_drift"
    return "localized_fault_onset"


def _classify_zshape_baseline(left: np.ndarray, right: np.ndarray) -> str:
    """Charitable z-scored pointwise baseline (with raw level/scale check)."""
    n_miss = int(np.count_nonzero(~np.isfinite(right)))
    if n_miss / max(right.size, 1) >= 0.20:
        return "degraded_or_flatline_sensor"
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 4:
        return "degraded_or_flatline_sensor"
    lx, rx = left[mask], right[mask]
    l_sd, r_sd = float(lx.std()), float(rx.std())
    if r_sd <= 1e-6:
        return "degraded_or_flatline_sensor"
    lz = (lx - lx.mean()) / (l_sd + 1e-9)
    rz = (rx - rx.mean()) / (r_sd + 1e-9)
    rmse = float(np.sqrt(np.mean((lz - rz) ** 2)))
    if rmse <= 0.55:
        level_sigma = abs(float(rx.mean() - lx.mean())) / max(l_sd, r_sd, 1e-9)
        gain_ratio = r_sd / max(l_sd, 1e-9)
        if level_sigma >= 1.25 or gain_ratio >= 1.30 or gain_ratio <= (1.0 / 1.30):
            return "peer_unit_load_offset"
        return "healthy_match"
    if rmse <= 1.05:
        return "slow_fouling_drift"
    return "localized_fault_onset"


def _classify_echotime(payload: dict[str, Any]) -> str:
    dq = (payload.get("evidence") or {}).get("data_quality") or {}
    max_missing = max(
        float((dq.get("left") or {}).get("missing_fraction", 0.0)),
        float((dq.get("right") or {}).get("missing_fraction", 0.0)),
    )
    any_stuck = bool(
        (dq.get("left") or {}).get("stuck_or_flatline")
        or (dq.get("right") or {}).get("stuck_or_flatline")
    )
    if max_missing >= 0.20 or any_stuck or payload.get("confidence") == "low":
        return "degraded_or_flatline_sensor"

    pattern = payload.get("divergence_pattern")
    if pattern == "rhythm_shift":
        return "harmonic_bearing_chatter"
    if pattern == "timing_lag":
        return "control_loop_lag"

    rolling = payload.get("rolling_similarity") or {}
    if rolling.get("regime_shift_detected") and float(rolling.get("min", 1.0)) < 0.38:
        return "localized_fault_onset"

    if pattern == "trend_drift_with_shared_rhythm":
        return "slow_fouling_drift"
    if pattern == "consistent_match":
        scale_ctx = payload.get("scale_context") or {}
        if scale_ctx.get("proportional_load_offset"):
            return "peer_unit_load_offset"
        return "healthy_match"
    return "localized_fault_onset"


def _f1_for_label(y_true: list[str], y_pred: list[str], target: str) -> float:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == target and yp == target)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != target and yp == target)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == target and yp != target)
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return round(2.0 * prec * rec / (prec + rec), 4)


def run_benchmark(*, trials_per_regime: int = 24, seed: int = 20261229) -> dict[str, Any]:
    """Run the reproducible 7-regime industrial evaluation benchmark (default: 168 trials)."""
    rng = np.random.default_rng(seed)
    y_true: list[str] = []
    preds: dict[str, list[str]] = {
        "raw_rmse_and_stats": [],
        "pearson_only": [],
        "pointwise_zshape_only": [],
        "echotime_multilens": [],
    }
    latencies_ms: list[float] = []
    payload_bytes: list[int] = []
    onset_hits = 0
    onset_total = 0

    for regime in REGIMES:
        for t_idx in range(trials_per_regime):
            trial = _generate_trial(rng, regime, trial_idx=t_idx)
            left, right, ts = trial["baseline"], trial["observed"], trial["timestamps"]
            y_true.append(regime)

            preds["raw_rmse_and_stats"].append(_classify_raw_rmse_stats_baseline(left, right))
            preds["pearson_only"].append(_classify_pearson_baseline(left, right))
            preds["pointwise_zshape_only"].append(_classify_zshape_baseline(left, right))

            t0 = perf_counter()
            et_payload = ts_compare(
                {"values": left.tolist(), "timestamps": ts},
                {"values": right.tolist(), "timestamps": ts},
                budget="lean",
                include_rolling=True,
                evidence_only=True,
            )
            dt_ms = (perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            payload_bytes.append(len(json.dumps(et_payload, ensure_ascii=False).encode("utf-8")))
            preds["echotime_multilens"].append(_classify_echotime(et_payload))

            if regime == "localized_fault_onset" and trial["onset_idx"] is not None:
                onset_total += 1
                rs = et_payload.get("rolling_similarity") or {}
                ww = rs.get("worst_window") or {}
                if rs.get("regime_shift_detected") and ww:
                    center = 0.5 * (int(ww["start_index"]) + int(ww["stop_index"]))
                    if center >= trial["onset_idx"] - 8:
                        onset_hits += 1

    fault_labels = {"slow_fouling_drift", "harmonic_bearing_chatter", "localized_fault_onset"}
    methods_summary: dict[str, Any] = {}
    for method, y_pred in preds.items():
        total = len(y_true)
        overall_acc = round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(total, 1), 4)
        per_regime = {}
        for r in REGIMES:
            idx = [i for i, yt in enumerate(y_true) if yt == r]
            per_regime[r] = round(sum(1 for i in idx if y_pred[i] == r) / max(len(idx), 1), 4)

        lag_idx = [i for i, yt in enumerate(y_true) if yt == "control_loop_lag"]
        lag_false_alarm = round(
            sum(1 for i in lag_idx if y_pred[i] in fault_labels) / max(len(lag_idx), 1),
            4,
        )
        load_idx = [i for i, yt in enumerate(y_true) if yt == "peer_unit_load_offset"]
        load_false_alarm = round(
            sum(1 for i in load_idx if y_pred[i] in fault_labels) / max(len(load_idx), 1),
            4,
        )
        methods_summary[method] = {
            "overall_7class_accuracy": overall_acc,
            "overall_5class_accuracy": overall_acc,  # backward-compatible alias
            "per_regime_accuracy": per_regime,
            "timing_lag_false_alarm_rate": lag_false_alarm,
            "peer_load_false_alarm_rate": load_false_alarm,
            "degraded_telemetry_abstention_f1": _f1_for_label(y_true, y_pred, "degraded_or_flatline_sensor"),
            "onset_window_localization_rate": (
                round(onset_hits / max(onset_total, 1), 4) if method == "echotime_multilens" else 0.0
            ),
        }

    lat_arr = np.asarray(latencies_ms, dtype=float)
    byte_arr = np.asarray(payload_bytes, dtype=float)
    return {
        "benchmark": "echotime_industrial_telemetry_eval_7regime",
        "echotime_version": et.__version__,
        "backend": et.similarity_backend_info()["effective"],
        "seed": seed,
        "trials_per_regime": trials_per_regime,
        "total_trials": len(y_true),
        "regimes": list(REGIMES),
        "methods": methods_summary,
        "echotime_runtime_profile": {
            "median_latency_ms": round(float(np.median(lat_arr)), 2),
            "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "median_json_bytes": int(np.median(byte_arr)),
            "estimated_median_tokens": int(round(float(np.median(byte_arr)) / 4.0)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantitative 7-regime benchmark for EchoTime industrial agent evaluation.")
    parser.add_argument("--trials-per-regime", type=int, default=24, help="Trials per regime (default: 24 -> 168 total).")
    parser.add_argument("--seed", type=int, default=20261229, help="Deterministic RNG seed.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save JSON report.")
    args = parser.parse_args(argv)

    result = run_benchmark(trials_per_regime=args.trials_per_regime, seed=args.seed)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(
        f"=== EchoTime Industrial Telemetry Benchmark "
        f"(v{result['echotime_version']}, backend={result['backend']}, "
        f"n={result['total_trials']} trials across 7 regimes, seed={result['seed']}) ==="
    )
    print(f"{'Method':<24} {'7-Class Acc':>11} {'Lag FalseAlm':>13} {'Load FalseAlm':>14} {'Abstain F1':>11} {'Onset Loc':>10}")
    for name, metrics in result["methods"].items():
        print(
            f"{name:<24} "
            f"{metrics['overall_7class_accuracy']:>11.3f} "
            f"{metrics['timing_lag_false_alarm_rate']:>13.3f} "
            f"{metrics['peer_load_false_alarm_rate']:>14.3f} "
            f"{metrics['degraded_telemetry_abstention_f1']:>11.3f} "
            f"{metrics['onset_window_localization_rate']:>10.3f}"
        )
    prof = result["echotime_runtime_profile"]
    print(
        f"\nEchoTime evidence-only runtime: median={prof['median_latency_ms']} ms "
        f"(p95={prof['p95_latency_ms']} ms), median JSON={prof['median_json_bytes']} bytes "
        f"(~{prof['estimated_median_tokens']} tokens)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
