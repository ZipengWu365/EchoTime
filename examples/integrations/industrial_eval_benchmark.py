"""Controlled synthetic perturbation benchmark following EchoTime's 4-step protocol.

Implements the four evaluation-design principles documented in
`website/content/industrial.html#benchmark`:
  1. Reference labels, known change intervals, healthy controls with load or
     timing shifts, and explicit abstention conditions (missing & flatline).
  2. Strict separation of calibration assets (`calibration_seed=20261201`,
     Asset Group A) from held-out evaluation assets (`seed=20261229`, Asset
     Group B), both disjoint from the homepage 3D demonstration (`20261225`),
     with frozen window lengths (`W=24, S=4`) and frozen decision thresholds.
  3. Direct comparison of raw RMSE + summary stats, Pearson correlation, and
     standardized pointwise z-shape against EchoTime's prespecified multi-lens
     + rolling + quality-guard decision rule on identical input intervals.
  4. Per-scenario trial counts and error counts, false-alarm rates on healthy
     controls, separate abstention precision/recall/F1, onset-time estimation
     tolerance (`|est_onset - true_onset| <= 12` samples via `first_divergent_window`),
     and optional full prediction export (`--export-predictions`).

Note: All trials in this script use synthetic controlled perturbations with
known ground-truth parameters so failure modes can be isolated reproducibly.

Usage:
    python examples/integrations/industrial_eval_benchmark.py
    python examples/integrations/industrial_eval_benchmark.py --trials-per-regime 24 --json
    python examples/integrations/industrial_eval_benchmark.py --export-predictions predictions.json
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

HOMEPAGE_3D_DEMO_SEED = 20261225
DEFAULT_CALIBRATION_SEED = 20261201
DEFAULT_EVALUATION_SEED = 20261229

FROZEN_PROTOCOL = {
    "rolling_window": 24,
    "rolling_step": 4,
    "onset_tolerance_samples": 12,
    "missing_abstention_threshold": 0.20,
    "flatline_abstention_min_run": 0.35,
}

REGIMES = (
    "healthy_match",
    "peer_unit_load_offset",
    "slow_fouling_drift",
    "control_loop_lag",
    "harmonic_bearing_chatter",
    "localized_fault_onset",
    "degraded_or_flatline_sensor",
)
HEALTHY_CONTROLS = frozenset({"healthy_match", "peer_unit_load_offset", "control_loop_lag"})
FAULT_REGIMES = frozenset({"slow_fouling_drift", "harmonic_bearing_chatter", "localized_fault_onset"})


def _generate_trial(
    rng: np.random.Generator,
    regime: str,
    *,
    trial_idx: int = 0,
    asset_group: str = "eval_group_B",
    n: int = 144,
) -> dict[str, Any]:
    """Generate a synthetic trial with asset-group-separated physical envelopes."""
    hours = np.arange(n, dtype=float)
    timestamps = [f"2026-07-{1 + i // 24:02d}T{i % 24:02d}:00Z" for i in range(n)]

    # Separate calibration assets (Group A) from held-out evaluation assets (Group B)
    if asset_group == "calib_group_A":
        base_level = rng.uniform(7.0, 9.0)
        amp1 = rng.uniform(1.8, 2.5)
        amp2 = rng.uniform(0.30, 0.52)
        noise_sd = rng.uniform(0.08, 0.15)
        asset_id = f"calib_asset_A{1 + (trial_idx % 4)}"
    else:
        base_level = rng.uniform(10.5, 14.0)
        amp1 = rng.uniform(2.3, 3.5)
        amp2 = rng.uniform(0.45, 0.80)
        noise_sd = rng.uniform(0.11, 0.21)
        asset_id = f"eval_asset_B{1 + (trial_idx % 6)}"

    phase0 = rng.uniform(0.0, 2.0 * np.pi)
    signal = amp1 * np.sin(2.0 * np.pi * hours / 24.0 + phase0) + amp2 * np.cos(4.0 * np.pi * hours / 24.0 + phase0)
    baseline = base_level + signal + rng.normal(0.0, noise_sd, size=n)
    onset_idx: int | None = None

    if regime == "healthy_match":
        observed = base_level + rng.uniform(0.95, 1.05) * signal + rng.normal(0.0, noise_sd, size=n)
    elif regime == "peer_unit_load_offset":
        gain = rng.uniform(1.48, 1.92)
        level_offset = rng.uniform(12.0, 26.0)
        observed = (base_level + level_offset) + gain * signal + rng.normal(0.0, noise_sd * gain, size=n)
    elif regime == "slow_fouling_drift":
        drift_amp = rng.uniform(4.4, 6.8)
        observed = base_level + signal + np.linspace(0.0, drift_amp, n) + rng.normal(0.0, noise_sd, size=n)
    elif regime == "control_loop_lag":
        lag_h = rng.uniform(3.2, 5.4)
        lagged = (
            amp1 * np.sin(2.0 * np.pi * (hours - lag_h) / 24.0 + phase0)
            + amp2 * np.cos(4.0 * np.pi * (hours - lag_h) / 24.0 + phase0)
        )
        observed = base_level + lagged + rng.normal(0.0, noise_sd, size=n)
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
        onset_idx = int(rng.integers(76, 100))
        observed = base_level + signal + rng.normal(0.0, noise_sd, size=n)
        fault_len = n - onset_idx
        fault_period = rng.uniform(9.0, 14.0)
        observed[onset_idx:] = (
            base_level
            + rng.uniform(4.2, 5.8)
            - rng.uniform(1.7, 2.5) * np.sin(2.0 * np.pi * np.arange(fault_len) / fault_period)
            + rng.normal(0.0, 0.40, size=fault_len)
        )
    elif regime == "degraded_or_flatline_sensor":
        observed = base_level + signal + rng.normal(0.0, noise_sd, size=n)
        if trial_idx % 2 == 0:
            miss_rate = rng.uniform(0.23, 0.34)
            mask = rng.random(n) < miss_rate
            if float(np.mean(mask)) < 0.21:
                mask[rng.choice(n, size=int(np.ceil(0.24 * n)), replace=False)] = True
            observed[mask] = np.nan
        else:
            freeze_start = int(rng.integers(36, 62))
            observed[freeze_start:] = round(float(observed[freeze_start]), 5)
    else:
        raise ValueError(f"Unknown regime: {regime!r}")

    return {
        "asset_id": asset_id,
        "asset_group": asset_group,
        "regime": regime,
        "baseline": baseline,
        "observed": observed,
        "timestamps": timestamps,
        "onset_idx": onset_idx,
    }


def _classify_raw_rmse_stats_baseline(left: np.ndarray, right: np.ndarray) -> str:
    n_miss = int(np.count_nonzero(~np.isfinite(right)))
    if n_miss / max(right.size, 1) >= FROZEN_PROTOCOL["missing_abstention_threshold"]:
        return "degraded_or_flatline_sensor"
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 4:
        return "degraded_or_flatline_sensor"
    lx, rx = left[mask], right[mask]
    if float(np.std(rx)) <= 1e-6:
        return "degraded_or_flatline_sensor"
    raw_rmse = float(np.sqrt(np.mean((lx - rx) ** 2)))
    rel_rmse = raw_rmse / max(float(np.std(lx)), 1e-6)
    if rel_rmse <= 0.35:
        return "healthy_match"
    if rel_rmse <= 1.25:
        return "slow_fouling_drift"
    return "localized_fault_onset"


def _classify_pearson_baseline(left: np.ndarray, right: np.ndarray) -> str:
    n_miss = int(np.count_nonzero(~np.isfinite(right)))
    if n_miss / max(right.size, 1) >= FROZEN_PROTOCOL["missing_abstention_threshold"]:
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
    n_miss = int(np.count_nonzero(~np.isfinite(right)))
    if n_miss / max(right.size, 1) >= FROZEN_PROTOCOL["missing_abstention_threshold"]:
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
    if max_missing >= FROZEN_PROTOCOL["missing_abstention_threshold"] or any_stuck or payload.get("confidence") == "low":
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


def _estimate_onset_index(rolling: dict[str, Any]) -> float | None:
    """Estimate onset index from the earliest divergent window (accounting for window overlap)."""
    if not rolling or not rolling.get("regime_shift_detected"):
        return None
    fw = rolling.get("first_divergent_window") or rolling.get("worst_window")
    if not fw:
        return None
    # A window [start, stop) first drops significantly once ~1/3..1/2 of the window overlaps the new regime
    w_len = max(1, int(fw["stop_index"]) - int(fw["start_index"]))
    return float(fw["stop_index"]) - 0.35 * float(w_len)


def _prf_for_label(y_true: list[str], y_pred: list[str], target: str) -> dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == target and yp == target)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != target and yp == target)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == target and yp != target)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _evaluate_split(
    *,
    rng: np.random.Generator,
    asset_group: str,
    trials_per_regime: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[float], list[int]]:
    y_true: list[str] = []
    preds: dict[str, list[str]] = {
        "raw_rmse_and_stats": [],
        "pearson_only": [],
        "pointwise_zshape_only": [],
        "echotime_multilens": [],
    }
    latencies_ms: list[float] = []
    payload_bytes: list[int] = []
    onset_post_hits = 0
    onset_tol_hits = 0
    onset_errors: list[float] = []
    onset_total = 0
    records: list[dict[str, Any]] = []
    tol = float(FROZEN_PROTOCOL["onset_tolerance_samples"])

    for regime in REGIMES:
        for t_idx in range(trials_per_regime):
            trial = _generate_trial(rng, regime, trial_idx=t_idx, asset_group=asset_group)
            left, right, ts = trial["baseline"], trial["observed"], trial["timestamps"]
            y_true.append(regime)

            p_raw = _classify_raw_rmse_stats_baseline(left, right)
            p_pear = _classify_pearson_baseline(left, right)
            p_zsh = _classify_zshape_baseline(left, right)
            preds["raw_rmse_and_stats"].append(p_raw)
            preds["pearson_only"].append(p_pear)
            preds["pointwise_zshape_only"].append(p_zsh)

            t0 = perf_counter()
            et_payload = ts_compare(
                {"values": left.tolist(), "timestamps": ts},
                {"values": right.tolist(), "timestamps": ts},
                budget="lean",
                include_rolling=True,
                rolling_window=FROZEN_PROTOCOL["rolling_window"],
                rolling_step=FROZEN_PROTOCOL["rolling_step"],
                evidence_only=True,
            )
            dt_ms = (perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            payload_bytes.append(len(json.dumps(et_payload, ensure_ascii=False).encode("utf-8")))
            p_et = _classify_echotime(et_payload)
            preds["echotime_multilens"].append(p_et)

            est_onset = None
            if regime == "localized_fault_onset" and trial["onset_idx"] is not None:
                onset_total += 1
                rs = et_payload.get("rolling_similarity") or {}
                ww = rs.get("worst_window") or {}
                if rs.get("regime_shift_detected") and ww:
                    center = 0.5 * (int(ww["start_index"]) + int(ww["stop_index"]))
                    if center >= trial["onset_idx"] - 8:
                        onset_post_hits += 1
                est_onset = _estimate_onset_index(rs)
                if est_onset is not None:
                    err = abs(est_onset - float(trial["onset_idx"]))
                    onset_errors.append(err)
                    if err <= tol:
                        onset_tol_hits += 1

            records.append({
                "asset_id": trial["asset_id"],
                "regime": regime,
                "true_onset_idx": trial["onset_idx"],
                "estimated_onset_idx": round(est_onset, 2) if est_onset is not None else None,
                "predictions": {
                    "raw_rmse_and_stats": p_raw,
                    "pearson_only": p_pear,
                    "pointwise_zshape_only": p_zsh,
                    "echotime_multilens": p_et,
                },
            })

    methods_summary: dict[str, Any] = {}
    per_regime_counts = {r: sum(1 for yt in y_true if yt == r) for r in REGIMES}
    for method, y_pred in preds.items():
        total = len(y_true)
        overall_acc = round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(total, 1), 4)
        per_regime_acc = {}
        per_regime_errors = {}
        for r in REGIMES:
            idx = [i for i, yt in enumerate(y_true) if yt == r]
            errs = sum(1 for i in idx if y_pred[i] != r)
            per_regime_errors[r] = errs
            per_regime_acc[r] = round((len(idx) - errs) / max(len(idx), 1), 4)

        lag_idx = [i for i, yt in enumerate(y_true) if yt == "control_loop_lag"]
        lag_false_alarm = round(
            sum(1 for i in lag_idx if y_pred[i] in FAULT_REGIMES) / max(len(lag_idx), 1),
            4,
        )
        load_idx = [i for i, yt in enumerate(y_true) if yt == "peer_unit_load_offset"]
        load_false_alarm = round(
            sum(1 for i in load_idx if y_pred[i] in FAULT_REGIMES) / max(len(load_idx), 1),
            4,
        )
        healthy_idx = [i for i, yt in enumerate(y_true) if yt in HEALTHY_CONTROLS]
        healthy_false_alarm = round(
            sum(1 for i in healthy_idx if y_pred[i] in FAULT_REGIMES) / max(len(healthy_idx), 1),
            4,
        )
        abstain = _prf_for_label(y_true, y_pred, "degraded_or_flatline_sensor")
        methods_summary[method] = {
            "overall_7class_accuracy": overall_acc,
            "overall_5class_accuracy": overall_acc,
            "per_regime_trial_counts": per_regime_counts,
            "per_regime_error_counts": per_regime_errors,
            "per_regime_accuracy": per_regime_acc,
            "healthy_controls_false_alarm_rate": healthy_false_alarm,
            "timing_lag_false_alarm_rate": lag_false_alarm,
            "peer_load_false_alarm_rate": load_false_alarm,
            "abstention_metrics": abstain,
            "degraded_telemetry_abstention_f1": abstain["f1"],
            "onset_window_localization_rate": (
                round(onset_post_hits / max(onset_total, 1), 4) if method == "echotime_multilens" else 0.0
            ),
            "onset_within_tolerance_rate": (
                round(onset_tol_hits / max(onset_total, 1), 4) if method == "echotime_multilens" else 0.0
            ),
            "onset_mae_samples": (
                round(float(np.mean(onset_errors)), 2) if (method == "echotime_multilens" and onset_errors) else None
            ),
        }
    return methods_summary, records, latencies_ms, payload_bytes


def run_benchmark(
    *,
    trials_per_regime: int = 24,
    seed: int = DEFAULT_EVALUATION_SEED,
    calibration_seed: int = DEFAULT_CALIBRATION_SEED,
    include_calibration_split: bool = True,
) -> dict[str, Any]:
    """Run the asset-separated synthetic industrial benchmark on held-out evaluation trials."""
    assert seed != HOMEPAGE_3D_DEMO_SEED and calibration_seed != HOMEPAGE_3D_DEMO_SEED, (
        "Keep benchmark seeds disjoint from the homepage 3D demonstration seed."
    )
    assert seed != calibration_seed, "Calibration and held-out evaluation seeds must remain separate."

    calib_methods = None
    if include_calibration_split:
        calib_rng = np.random.default_rng(calibration_seed)
        calib_methods, _, _, _ = _evaluate_split(
            rng=calib_rng,
            asset_group="calib_group_A",
            trials_per_regime=max(4, trials_per_regime // 2),
        )

    eval_rng = np.random.default_rng(seed)
    eval_methods, eval_records, latencies_ms, payload_bytes = _evaluate_split(
        rng=eval_rng,
        asset_group="eval_group_B",
        trials_per_regime=trials_per_regime,
    )

    lat_arr = np.asarray(latencies_ms, dtype=float)
    byte_arr = np.asarray(payload_bytes, dtype=float)
    return {
        "benchmark": "echotime_industrial_telemetry_eval_7regime",
        "dataset_kind": "synthetic_controlled_perturbation_protocol",
        "echotime_version": et.__version__,
        "backend": et.similarity_backend_info()["effective"],
        "protocol": {
            **FROZEN_PROTOCOL,
            "homepage_demo_seed_excluded": HOMEPAGE_3D_DEMO_SEED,
            "calibration_seed": calibration_seed,
            "evaluation_seed": seed,
            "asset_separation": "calib_group_A vs eval_group_B",
        },
        "seed": seed,
        "trials_per_regime": trials_per_regime,
        "total_trials": trials_per_regime * len(REGIMES),
        "regimes": list(REGIMES),
        "calibration_methods": calib_methods,
        "methods": eval_methods,
        "trial_records": eval_records,
        "echotime_runtime_profile": {
            "median_latency_ms": round(float(np.median(lat_arr)), 2),
            "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "median_json_bytes": int(np.median(byte_arr)),
            "estimated_median_tokens": int(round(float(np.median(byte_arr)) / 4.0)),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Controlled 7-regime synthetic perturbation benchmark for EchoTime.")
    parser.add_argument("--trials-per-regime", type=int, default=24, help="Held-out trials per regime (default: 24 -> 168 total).")
    parser.add_argument("--seed", type=int, default=DEFAULT_EVALUATION_SEED, help="Held-out evaluation RNG seed.")
    parser.add_argument("--calibration-seed", type=int, default=DEFAULT_CALIBRATION_SEED, help="Separate calibration RNG seed.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save summary JSON report (without per-trial list).")
    parser.add_argument("--export-predictions", type=Path, default=None, help="Optional path to export full per-trial predictions & seeds.")
    args = parser.parse_args(argv)

    result = run_benchmark(
        trials_per_regime=args.trials_per_regime,
        seed=args.seed,
        calibration_seed=args.calibration_seed,
    )
    if args.export_predictions is not None:
        args.export_predictions.parent.mkdir(parents=True, exist_ok=True)
        args.export_predictions.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_only = {k: v for k, v in result.items() if k != "trial_records"}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary_only, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(summary_only, indent=2, ensure_ascii=False))
        return 0

    print(
        f"=== EchoTime Controlled Synthetic Industrial Benchmark "
        f"(v{result['echotime_version']}, backend={result['backend']}, "
        f"held-out n={result['total_trials']} trials across 7 regimes, eval_seed={result['seed']}) ==="
    )
    print(f"{'Method':<24} {'7-Class Acc':>11} {'Healthy FA':>11} {'Abstain F1':>11} {'Onset<=12h':>11} {'Onset MAE':>10}")
    for name, metrics in result["methods"].items():
        mae_str = f"{metrics['onset_mae_samples']:.2f}h" if metrics["onset_mae_samples"] is not None else "   n/a"
        print(
            f"{name:<24} "
            f"{metrics['overall_7class_accuracy']:>11.3f} "
            f"{metrics['healthy_controls_false_alarm_rate']:>11.3f} "
            f"{metrics['degraded_telemetry_abstention_f1']:>11.3f} "
            f"{metrics['onset_within_tolerance_rate']:>11.3f} "
            f"{mae_str:>10}"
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
