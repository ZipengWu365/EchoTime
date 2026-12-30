"""Stable agent-first tool wrappers and schemas for echotime.

The purpose of this module is to expose a *small, stable, low-token* surface
for external agents. The wrappers are intentionally narrower than the full
package API and return a consistent success/error envelope.
"""

from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

from .agent import agent_context
from .communication import summary_card_dict
from .positioning import tooling_router
from .profile import profile_dataset
from .similarity import (
    _as_matrix,
    _normalize_channel_layout,
    compare_profiles,
    compare_series,
    rolling_similarity,
)

TOOL_SCHEMA_VERSION = "2.4.0"
ToolFormat = Literal["dict", "json"]
Budget = Literal["lean", "balanced", "deep"]
CompareMode = Literal["auto", "series", "profile"]
InputKind = Literal[
    "auto",
    "array",
    "table",
    "irregular",
    "event_stream",
    "path_or_uri",
    "dataframe_like",
    "typed_wrapper",
]


def _level(score: float) -> str:
    score = float(score)
    if score >= 0.75:
        return "very high"
    if score >= 0.55:
        return "high"
    if score >= 0.35:
        return "moderate"
    if score >= 0.15:
        return "low"
    return "very low"



def _confidence_from_reliability(value: float) -> str:
    if value >= 0.8:
        return "high"
    if value >= 0.55:
        return "moderate"
    return "low"



def _profile_limitations(profile: Any) -> list[str]:
    caveats: list[str] = []
    rel = profile.reliability.get("axes", {})
    for axis, info in rel.items():
        if float(info.get("score", 0.0)) < 0.45:
            for note in info.get("caveats", [])[:1]:
                caveats.append(f"{axis}: {note}")
    caveats.extend(profile.notes[:2])
    if not caveats:
        caveats.append(
            "This is a structural summary, not a task-specific guarantee."
        )
    return caveats[:4]



def _similarity_ambiguous(report: Any) -> bool:
    score = float(report.similarity_score)
    vals = [float(v) for v in report.component_scores.values() if np.isfinite(v)]
    spread = float(np.std(vals)) if len(vals) >= 2 else 0.0
    return (0.40 <= score <= 0.72) or (spread >= 0.18)



def _infer_ref_kind(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, (str, Path, os.PathLike)):
        return "path_or_uri"
    cls_name = value.__class__.__name__.lower()
    if cls_name in {"fmriinput", "eeginput", "irregulartimeseriesinput", "irregularsubjectinput", "eventstreaminput"}:
        return "typed_wrapper"
    if hasattr(value, "columns"):
        return "dataframe_like"
    if hasattr(value, "dims") or hasattr(value, "coords"):
        return "xarray_like"
    if hasattr(value, "get_data"):
        return "typed_wrapper"
    if isinstance(value, np.ndarray):
        return "array"
    if hasattr(value, "__array__"):
        return "array_like"
    if isinstance(value, dict):
        return "mapping"
    if isinstance(value, (list, tuple)):
        return "list_like"
    return cls_name or "object"



_METADATA_RECORD_KEYS = frozenset({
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


def _to_float_or_nan(raw: Any) -> float:
    if raw is None or isinstance(raw, bool):
        return float("nan")
    if isinstance(raw, (int, float, np.number)):
        val = float(raw)
        return val if np.isfinite(val) else float("nan")
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "null", "none", "na", "n/a"}:
        return float("nan")
    try:
        val = float(text)
        return val if np.isfinite(val) else float("nan")
    except ValueError:
        return float("nan")


def _extract_from_records(
    records: list[dict[str, Any]],
    *,
    sensor: str | None = None,
    channels: list[str] | tuple[str, ...] | None = None,
    timestamp_column: str | None = None,
) -> tuple[np.ndarray, list[Any] | None, list[str]]:
    if not records:
        raise ValueError("Observation record list is empty.")

    # Resolve timestamp column
    ts_col = timestamp_column
    if ts_col is None:
        for candidate in ("timestamp", "time", "datetime", "date", "t"):
            if any(candidate in row and row[candidate] not in (None, "") for row in records[:5]):
                ts_col = candidate
                break

    timestamps: list[Any] | None = None
    if ts_col is not None and any(ts_col in row for row in records):
        timestamps = [row.get(ts_col) for row in records]

    # Resolve target sensor/channel column(s)
    available_keys = {key for row in records for key in row.keys()}
    if sensor is not None:
        selected = [str(sensor)]
        if selected[0] not in available_keys:
            raise ValueError(f"Requested sensor column not found: {selected[0]!r}")
    elif channels is not None:
        selected = [str(col) for col in channels]
        if not selected:
            raise ValueError("channels must contain at least one column name.")
        missing_cols = [col for col in selected if col not in available_keys]
        if missing_cols:
            raise ValueError(f"Requested channel column(s) not found: {missing_cols!r}")
    else:
        seen: list[str] = []
        seen_set: set[str] = set()
        for row in records:
            for key, val in row.items():
                if key == ts_col or key in _METADATA_RECORD_KEYS or key in seen_set:
                    continue
                if np.isfinite(_to_float_or_nan(val)):
                    seen_set.add(key)
                    seen.append(key)
        selected = seen
        if not selected:
            raise ValueError("No numeric sensor columns found in observation records.")

    matrix = np.empty((len(records), len(selected)), dtype=float)
    for row_idx, row in enumerate(records):
        for col_idx, col_name in enumerate(selected):
            matrix[row_idx, col_idx] = _to_float_or_nan(row.get(col_name))

    arr = matrix[:, 0] if len(selected) == 1 else matrix
    return arr, timestamps, selected


def _unpack_telemetry_ref(
    value: Any,
    explicit_timestamps: Any | None = None,
) -> tuple[Any, Any | None, dict[str, Any]]:
    """Unpack inline values, IoT observation pages, or CSV file-pointer dicts cleanly."""
    meta: dict[str, Any] = {}
    if isinstance(value, dict):
        if "asset_id" in value and value["asset_id"] is not None:
            meta["asset_id"] = str(value["asset_id"])
        if "site_name" in value and value["site_name"] is not None:
            meta["site_name"] = str(value["site_name"])

        if "values" in value:
            meta["source_format"] = "values_dict"
            raw = value["values"]
            mat = np.asarray(raw, dtype=float) if isinstance(raw, (list, tuple, np.ndarray)) else raw
            ts = explicit_timestamps
            if ts is None:
                ts = value.get("timestamps") if value.get("timestamps") is not None else value.get("t")
            if "sensor" in value and value["sensor"] is not None:
                meta["channels"] = [str(value["sensor"])]
            elif "channels" in value and value["channels"] is not None:
                meta["channels"] = [str(c) for c in value["channels"]]
            return mat, ts, meta

        obs_key = "observations" if "observations" in value else ("records" if "records" in value else None)
        if obs_key is not None and isinstance(value[obs_key], list):
            records = [row for row in value[obs_key] if isinstance(row, dict)]
            arr, rec_ts, cols = _extract_from_records(
                records,
                sensor=value.get("sensor"),
                channels=value.get("channels"),
                timestamp_column=value.get("timestamp_column"),
            )
            meta["source_format"] = "observations"
            meta["channels"] = cols
            if "asset_id" not in meta and records and records[0].get("asset_id") is not None:
                meta["asset_id"] = str(records[0]["asset_id"])
            return arr, explicit_timestamps if explicit_timestamps is not None else rec_ts, meta

        path_key = "dataset_path" if "dataset_path" in value else ("path" if "path" in value else None)
        if path_key is not None and isinstance(value[path_key], (str, Path, os.PathLike)):
            csv_path = Path(value[path_key])
            if not csv_path.is_file():
                raise FileNotFoundError(f"Telemetry dataset file not found: {csv_path}")
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            arr, rec_ts, cols = _extract_from_records(
                rows,
                sensor=value.get("sensor"),
                channels=value.get("channels"),
                timestamp_column=value.get("timestamp_column"),
            )
            meta["source_format"] = "csv_pointer"
            meta["dataset_path"] = str(csv_path)
            meta["channels"] = cols
            return arr, explicit_timestamps if explicit_timestamps is not None else rec_ts, meta

    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        arr, rec_ts, cols = _extract_from_records(value)
        meta["source_format"] = "observations"
        meta["channels"] = cols
        if value[0].get("asset_id") is not None:
            meta["asset_id"] = str(value[0]["asset_id"])
        return arr, explicit_timestamps if explicit_timestamps is not None else rec_ts, meta

    if isinstance(value, (list, tuple)):
        try:
            return np.asarray(value, dtype=float), explicit_timestamps, meta
        except Exception:
            return np.asarray(value), explicit_timestamps, meta
    return value, explicit_timestamps, meta


def _materialize_ref(value: Any) -> Any:
    mat, _, _ = _unpack_telemetry_ref(value, None)
    return mat


def _extract_embedded_timestamps(value: Any, explicit: Any | None) -> Any | None:
    if explicit is not None:
        return explicit
    if isinstance(value, dict):
        if "timestamps" in value and value["timestamps"] is not None:
            return value["timestamps"]
        if "t" in value and value["t"] is not None:
            return value["t"]
    return None


def _coerce_numeric_timestamps(timestamps: Any | None) -> Any | None:
    """Convert ISO-8601 string timestamps into numeric seconds while preserving per-subject lists."""
    if timestamps is None:
        return None
    if isinstance(timestamps, (list, tuple)) and timestamps:
        if any(isinstance(item, (list, tuple, np.ndarray)) for item in timestamps):
            coerced = [
                None if item is None else _coerce_numeric_timestamps(item)
                for item in timestamps
            ]
            return tuple(coerced) if isinstance(timestamps, tuple) else coerced
    try:
        arr = np.asarray(timestamps)
        if arr.size == 0:
            return timestamps
        if np.issubdtype(arr.dtype, np.number):
            return arr.astype(float, copy=False)
        parsed = []
        for item in arr.reshape(-1):
            text = str(item).strip()
            if text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            # Normalize arbitrary-length fractional seconds to 6 microsecond digits for Python 3.10 compatibility
            text = re.sub(r"\.(\d+)(?=$|[+-])", lambda m: "." + m.group(1)[:6].ljust(6, "0"), text)
            parsed.append(datetime.fromisoformat(text).timestamp())
        return np.asarray(parsed, dtype=float)
    except Exception:
        return timestamps


def _is_irregular_sequence(seq: Any) -> bool:
    try:
        ts_arr = np.asarray(seq, dtype=float).reshape(-1)
        if ts_arr.size >= 4 and np.all(np.isfinite(ts_arr)):
            diffs = np.diff(ts_arr)
            med = float(np.median(diffs))
            if np.any(diffs <= 0) or (med > 0 and float(np.std(diffs)) / med > 0.25):
                return True
    except Exception:
        pass
    return False


def _safe_timestamp_label(timestamps: Any | None, index: int) -> Any:
    if timestamps is None:
        return None
    try:
        seq = list(timestamps) if not isinstance(timestamps, np.ndarray) else timestamps.tolist()
        if not seq:
            return None
        clamped = max(0, min(len(seq) - 1, int(index)))
        val = seq[clamped]
        if isinstance(val, (int, float, str, bool)) or val is None:
            return val
        return str(val)
    except Exception:
        return None


def _longest_flatline_fraction(arr_1d: np.ndarray, tol: float = 1e-12) -> float:
    finite = arr_1d[np.isfinite(arr_1d)]
    n_fin = int(finite.size)
    if n_fin < 2:
        return 0.0
    if n_fin >= 8 and float(np.std(finite)) <= tol:
        return 1.0
    same = np.abs(np.diff(finite)) <= tol
    if not np.any(same):
        return round(1.0 / n_fin, 4)
    # Longest run of consecutive True entries in `same` (+1 sample for run length)
    padded = np.concatenate(([False], same, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    stops = np.flatnonzero(~padded[1:] & padded[:-1])
    max_run = int(np.max(stops - starts)) + 1 if starts.size else 1
    return round(float(max_run) / float(n_fin), 4)


def _min_nonzero_step(arr_1d: np.ndarray, tol: float = 1e-12) -> float:
    finite = arr_1d[np.isfinite(arr_1d)]
    if finite.size < 2:
        return 0.0
    diffs = np.abs(np.diff(finite))
    nonzero = diffs[diffs > tol]
    return round(float(np.min(nonzero)), 6) if nonzero.size else 0.0


def _data_quality_summary(value: Any, timestamps: Any | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_samples": None,
        "missing_count": 0,
        "missing_fraction": 0.0,
        "flatline_fraction": 0.0,
        "stuck_or_flatline": False,
        "min_nonzero_step": 0.0,
        "irregular_timestamps": False,
    }
    try:
        arr = np.asarray(value, dtype=float)
        if arr.size:
            n_total = int(arr.size)
            n_missing = int(np.count_nonzero(~np.isfinite(arr)))
            n_samples = int(arr.shape[0]) if arr.ndim >= 1 else n_total
            summary["n_samples"] = n_samples
            summary["missing_count"] = n_missing
            summary["missing_fraction"] = round(n_missing / max(n_total, 1), 4)

            if arr.ndim == 1:
                max_flat = _longest_flatline_fraction(arr)
                min_step = _min_nonzero_step(arr)
                time_len = int(arr.size)
            elif arr.ndim == 2:
                norm_mat = _normalize_channel_layout(_as_matrix(arr))
                time_len = int(norm_mat.shape[0])
                summary["n_samples"] = time_len
                max_flat = max(
                    (_longest_flatline_fraction(norm_mat[:, col]) for col in range(norm_mat.shape[1])),
                    default=0.0,
                )
                steps = [_min_nonzero_step(norm_mat[:, col]) for col in range(norm_mat.shape[1])]
                pos_steps = [s for s in steps if s > 0.0]
                min_step = min(pos_steps) if pos_steps else 0.0
            else:
                time_len = int(arr.shape[1]) if arr.ndim >= 3 else n_samples
                flat_view = arr.reshape(-1, time_len) if time_len > 1 and arr.size % time_len == 0 else arr.reshape(1, -1)
                max_flat = max(
                    (_longest_flatline_fraction(flat_view[row]) for row in range(min(flat_view.shape[0], 32))),
                    default=0.0,
                )
                steps = [_min_nonzero_step(flat_view[row]) for row in range(min(flat_view.shape[0], 32))]
                pos_steps = [s for s in steps if s > 0.0]
                min_step = min(pos_steps) if pos_steps else 0.0
            summary["flatline_fraction"] = round(float(max_flat), 4)
            summary["stuck_or_flatline"] = bool(time_len >= 16 and max_flat >= 0.35)
            summary["min_nonzero_step"] = round(float(min_step), 6)
    except Exception:
        pass
    if timestamps is not None:
        if isinstance(timestamps, (list, tuple)) and timestamps and any(
            isinstance(item, (list, tuple, np.ndarray)) for item in timestamps
        ):
            summary["irregular_timestamps"] = any(
                _is_irregular_sequence(item) for item in timestamps if item is not None
            )
        else:
            summary["irregular_timestamps"] = _is_irregular_sequence(timestamps)
    return summary


def _compute_scale_context(
    left_value: Any,
    right_value: Any,
    divergence_pattern: str,
) -> dict[str, Any] | None:
    try:
        l_arr = np.asarray(left_value, dtype=float)
        r_arr = np.asarray(right_value, dtype=float)
        if l_arr.size == 0 or r_arr.size == 0:
            return None
        l_fin = l_arr[np.isfinite(l_arr)]
        r_fin = r_arr[np.isfinite(r_arr)]
        if l_fin.size < 2 or r_fin.size < 2:
            return None
        l_mean = float(np.mean(l_fin))
        r_mean = float(np.mean(r_fin))
        l_std = float(np.std(l_fin))
        r_std = float(np.std(r_fin))
        mean_offset = r_mean - l_mean
        std_ratio = round(r_std / l_std, 4) if l_std > 1e-9 else None

        raw_rmse: float | None = None
        if l_arr.shape == r_arr.shape:
            both = np.isfinite(l_arr) & np.isfinite(r_arr)
            if int(np.count_nonzero(both)) >= 2:
                raw_rmse = round(float(np.sqrt(np.mean((l_arr[both] - r_arr[both]) ** 2))), 4)

        ref_scale = max(l_std, r_std, 1e-9)
        level_shift_sigma = abs(mean_offset) / ref_scale
        gain_shifted = std_ratio is not None and (std_ratio >= 1.30 or std_ratio <= (1.0 / 1.30))
        proportional_load_offset = bool(
            divergence_pattern == "consistent_match"
            and (level_shift_sigma >= 1.25 or gain_shifted)
        )
        return {
            "left_mean": round(l_mean, 4),
            "right_mean": round(r_mean, 4),
            "mean_offset": round(mean_offset, 4),
            "left_std": round(l_std, 4),
            "right_std": round(r_std, 4),
            "std_ratio": std_ratio,
            "raw_rmse": raw_rmse,
            "proportional_load_offset": proportional_load_offset,
        }
    except Exception:
        return None


def _classify_divergence_pattern(
    component_scores: dict[str, float],
    reference_metrics: dict[str, float],
    overall_similarity: float,
) -> str:
    finite = {k: float(v) for k, v in component_scores.items() if np.isfinite(v)}
    if not finite:
        return "insufficient_signal"
    shape = finite.get("shape_similarity", float("nan"))
    trend = finite.get("trend_similarity", float("nan"))
    spectral = finite.get("spectral_similarity", float("nan"))
    deriv = finite.get("derivative_similarity", float("nan"))
    dtw = finite.get("dtw_similarity", float("nan"))
    pearson = float(reference_metrics.get("pearson_r", float("nan")))
    best_lag = float(reference_metrics.get("best_lag_pearson_r", float("nan")))

    min_score = min(finite.values())
    max_score = max(finite.values())
    if min_score >= 0.72 or (overall_similarity >= 0.78 and min_score >= 0.60):
        return "consistent_match"
    if (
        (np.isfinite(dtw) and np.isfinite(shape) and (dtw - shape) >= 0.20 and dtw >= 0.55)
        or (np.isfinite(best_lag) and np.isfinite(pearson) and (best_lag - pearson) >= 0.25 and best_lag >= 0.70)
    ):
        return "timing_lag"
    if (
        np.isfinite(spectral)
        and np.isfinite(trend)
        and spectral >= 0.70
        and (trend <= 0.45 or ((spectral - trend) >= 0.30 and trend <= 0.62))
    ):
        return "trend_drift_with_shared_rhythm"
    if (
        np.isfinite(spectral)
        and spectral <= 0.45
        and (
            (np.isfinite(shape) and shape >= 0.60)
            or (
                np.isfinite(trend)
                and trend >= 0.55
                and np.isfinite(deriv)
                and deriv <= 0.38
                and (not np.isfinite(best_lag) or best_lag < 0.68)
            )
        )
    ):
        return "rhythm_shift"
    if np.isfinite(trend) and np.isfinite(deriv) and trend >= 0.65 and deriv <= 0.40:
        return "local_shock_or_cumulative_trap"
    if max_score < 0.45:
        return "broad_structural_divergence"
    return "mixed_divergence"


def _summarize_rolling_windows(
    windows: list[dict[str, float]],
    timestamps: Any | None = None,
) -> dict[str, Any] | None:
    valid = [item for item in windows if np.isfinite(item.get("similarity_score", float("nan")))]
    if not valid:
        return None
    scores = [float(item["similarity_score"]) for item in valid]
    worst = min(valid, key=lambda item: float(item["similarity_score"]))
    best = max(valid, key=lambda item: float(item["similarity_score"]))

    def _window_view(item: dict[str, float]) -> dict[str, Any]:
        start_idx = int(item.get("start", 0))
        stop_idx = int(item.get("stop", 0))
        view: dict[str, Any] = {
            "start_index": start_idx,
            "stop_index": stop_idx,
            "similarity_score": round(float(item["similarity_score"]), 4),
        }
        for key in ("shape_similarity", "trend_similarity", "spectral_similarity", "first_difference_r"):
            val = item.get(key, float("nan"))
            if np.isfinite(val):
                view[key] = round(float(val), 4)
        start_ts = _safe_timestamp_label(timestamps, start_idx)
        stop_ts = _safe_timestamp_label(timestamps, max(start_idx, stop_idx - 1))
        if start_ts is not None:
            view["start_timestamp"] = start_ts
        if stop_ts is not None:
            view["stop_timestamp"] = stop_ts
        return view

    min_score = float(np.min(scores))
    max_score = float(np.max(scores))
    shift_detected = bool((max_score - min_score) >= 0.25 or (min_score < 0.45 and max_score >= 0.70))
    first_divergent: dict[str, Any] | None = None
    if shift_detected:
        # Earliest overlapping window dropping below the pre-shift baseline envelope
        drop_threshold = min(0.58, max(0.38, max_score - 0.22))
        for item in valid:
            if float(item["similarity_score"]) <= drop_threshold:
                first_divergent = _window_view(item)
                break
        if first_divergent is None:
            first_divergent = _window_view(worst)
    out = {
        "mean": round(float(np.mean(scores)), 4),
        "min": round(min_score, 4),
        "max": round(max_score, 4),
        "windows": len(scores),
        "regime_shift_detected": shift_detected,
        "worst_window": _window_view(worst),
        "best_window": _window_view(best),
    }
    if first_divergent is not None:
        out["first_divergent_window"] = first_divergent
    return out


def _stable_digest(value: Any) -> str:
    try:
        if value is None:
            payload = b'none'
        elif isinstance(value, (str, Path, os.PathLike)):
            payload = f'path:{Path(value)}'.encode('utf-8', errors='ignore')
        elif isinstance(value, (np.ndarray, list, tuple)) or hasattr(value, '__array__'):
            arr = np.asarray(value)
            flat = arr.reshape(-1) if arr.size else arr
            head = flat[:64].astype(float, copy=False).tolist() if flat.size else []
            tail = flat[-64:].astype(float, copy=False).tolist() if flat.size else []
            summary = {
                'shape': tuple(arr.shape),
                'dtype': str(arr.dtype),
                'head': head,
                'tail': tail,
                'mean': float(np.nanmean(arr)) if arr.size else 0.0,
                'std': float(np.nanstd(arr)) if arr.size else 0.0,
            }
            payload = json.dumps(summary, sort_keys=True).encode('utf-8')
        elif isinstance(value, dict):
            path_key = "dataset_path" if "dataset_path" in value else ("path" if "path" in value else None)
            if path_key is not None and isinstance(value[path_key], (str, Path, os.PathLike)):
                p = Path(value[path_key])
                stat_sig = (p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else None
                payload = json.dumps(
                    {
                        "dataset_path": str(p),
                        "stat": stat_sig,
                        "sensor": value.get("sensor"),
                        "channels": value.get("channels"),
                        "timestamp_column": value.get("timestamp_column"),
                    },
                    sort_keys=True,
                    default=str,
                ).encode("utf-8")
            else:
                payload = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
        elif hasattr(value, 'to_dict'):
            payload = json.dumps(value.to_dict(), sort_keys=True, default=str).encode('utf-8')
        elif hasattr(value, 'columns'):
            payload = f'dataframe_like:{getattr(value, "shape", None)}:{list(getattr(value, "columns", []))[:16]}'.encode('utf-8')
        else:
            payload = repr(type(value)).encode('utf-8')
    except Exception:
        payload = repr(type(value)).encode('utf-8')
    return hashlib.sha1(payload).hexdigest()[:16]


def _cache_key(tool: str, *parts: str) -> str:
    raw = ':'.join([tool, *parts])
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()[:20]


def _artifact_uri(tool: str, cache_key: str) -> str:
    return f'artifact://echotime/{tool}/{cache_key}.json'


def _cost_hint(*, budget: str, primary: Any, secondary: Any | None = None) -> str:
    size = 0
    try:
        size += int(np.asarray(primary).size)
    except Exception:
        size += 0
    if secondary is not None:
        try:
            size += int(np.asarray(secondary).size)
        except Exception:
            size += 0
    if budget == 'lean' and size < 50_000:
        return 'low'
    if budget == 'deep' or size >= 250_000:
        return 'high'
    return 'medium'


def _input_contract(
    *,
    primary: Any | None = None,
    secondary: Any | None = None,
    timestamps: Any | None = None,
    reference_timestamps: Any | None = None,
    input_kind: str = "auto",
    mode: str | None = None,
    budget: str | None = None,
    domain: str | None = None,
    audience: str | None = None,
    available_inputs: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    return {
        "accepted_input_kinds": [
            "array",
            "dataframe_like",
            "table",
            "typed_wrapper",
            "path_or_uri",
            "irregular",
            "event_stream",
        ],
        "requested_input_kind": input_kind,
        "resolved_input_kind": _infer_ref_kind(primary),
        "resolved_reference_kind": _infer_ref_kind(secondary) if secondary is not None else None,
        "has_timestamps": timestamps is not None,
        "has_reference_timestamps": reference_timestamps is not None,
        "mode": mode,
        "budget": budget,
        "domain": domain,
        "audience": audience,
        "available_inputs": list(available_inputs) if available_inputs is not None else None,
    }



def _success_envelope(tool: str, *, input_contract: dict[str, Any], artifact_uri: str | None = None, cost_hint: str | None = None, input_digest: str | None = None, cache_key: str | None = None, **payload: Any) -> dict[str, Any]:
    base = {
        "schema_version": TOOL_SCHEMA_VERSION,
        "tool": tool,
        "ok": True,
        "input_contract": input_contract,
        "artifact_uri": artifact_uri,
        "cost_hint": cost_hint,
        "input_digest": input_digest,
        "cache_key": cache_key,
        "error": None,
    }
    base.update(payload)
    return base



def _error_envelope(tool: str, *, input_contract: dict[str, Any], code: str, message: str, input_digest: str | None = None, cache_key: str | None = None, cost_hint: str | None = None) -> dict[str, Any]:
    return {
        "schema_version": TOOL_SCHEMA_VERSION,
        "tool": tool,
        "ok": False,
        "input_contract": input_contract,
        "artifact_uri": None,
        "cost_hint": cost_hint,
        "input_digest": input_digest,
        "cache_key": cache_key,
        "error": {"code": code, "message": message},
        "limitations": [message],
        "recommended_next_step": "Check the input contract and retry with a supported reference or in-memory object.",
        "next_actions": [
            "Verify the input reference resolves to supported time-series data.",
            "Retry with explicit timestamps if the data are irregular.",
        ],
    }



def ts_profile(
    data_ref: Any,
    *,
    input_kind: InputKind = "auto",
    timestamps_ref: Any | None = None,
    domain: str | None = None,
    budget: Budget = "lean",
    audience: str = "agent",
    safe: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    evidence_only = bool(kwargs.pop("evidence_only", False))
    input_timestamps = _extract_embedded_timestamps(data_ref, timestamps_ref)
    input_contract = _input_contract(
        primary=data_ref,
        timestamps=input_timestamps,
        input_kind=input_kind,
        budget=budget,
        domain=domain,
        audience=audience,
    )
    input_digest = _stable_digest(data_ref)
    cache_key = _cache_key(
        "ts_profile",
        input_digest,
        _stable_digest(input_timestamps),
        str(domain or "generic"),
        budget,
        "evidence_only" if evidence_only else "standard",
    )
    try:
        materialized, resolved_timestamps, source_meta = _unpack_telemetry_ref(data_ref, timestamps_ref)
        if resolved_timestamps is not None:
            input_contract["has_timestamps"] = True
        numeric_timestamps = _coerce_numeric_timestamps(resolved_timestamps)
        quality = _data_quality_summary(materialized, numeric_timestamps)
        profile = profile_dataset(materialized, domain=domain, timestamps=numeric_timestamps, **kwargs)
        card = summary_card_dict(profile, audience=audience)
        next_actions = [] if evidence_only else card["recommended_next_actions"][: (3 if budget == "lean" else 5)]
        limitations = _profile_limitations(profile)
        confidence = _confidence_from_reliability(float(profile.reliability.get("overall_score", 0.0)))
        if quality["stuck_or_flatline"]:
            limitations.insert(
                0,
                f"Input telemetry exhibits frozen/flatline segments ({quality['flatline_fraction'] * 100:.1f}% constant readings); verify stuck register or dead transducer before interpreting flat output as healthy stability.",
            )
            if quality["flatline_fraction"] >= 0.40:
                confidence = "low"
        if quality["missing_fraction"] > 0.05:
            limitations.insert(
                0,
                f"Input telemetry has {quality['missing_fraction'] * 100:.1f}% missing/non-finite observations; verify sensor health before relying on downstream conclusions.",
            )
            if quality["missing_fraction"] >= 0.20:
                confidence = "low"
        if quality["irregular_timestamps"]:
            limitations.insert(
                0,
                "Irregular sampling intervals detected; preserve timestamps and avoid pointwise assumptions.",
            )
        limitations = limitations[:5]
        provenance = {
            "tool": "ts_profile",
            "schema_version": TOOL_SCHEMA_VERSION,
            "cache_key": cache_key,
            "input_digest": input_digest,
            **source_meta,
        }
        evidence = {
            "domain": str(profile.metadata.get("domain", domain or "generic")),
            "observation_mode": str(profile.metadata.get("observation_mode", "dense")),
            "n_subjects": int(profile.metadata.get("n_subjects", 1) or 1),
            "n_channels_median": int(profile.metadata.get("n_channels_median", 1) or 1),
            "length_median": int(profile.metadata.get("length_median", profile.metadata.get("length", 0)) or 0),
            "dominant_axes": str(profile.metadata.get("dominant_axes", "")),
            "top_axis_scores": [
                {
                    "axis": item["axis"],
                    "score": float(item["score"]),
                    "level": str(item["level"]),
                }
                for item in card["top_structure_axes"][: (3 if budget == "lean" else 5)]
            ],
            "data_quality": quality,
            "evidence_mode": "facts_only" if evidence_only else "standard",
            "provenance": provenance,
        }
        headline = (
            f"Evidence summary: profiled {evidence['n_channels_median']} channel(s) ({evidence['length_median']} samples, reliability {float(profile.reliability.get('overall_score', 0.0)):.2f})."
            if evidence_only
            else card["executive_summary"]
        )
        recommended_next = (
            ""
            if evidence_only
            else (next_actions[0] if next_actions else "Review the summary card and inspect the strongest axes.")
        )
        compact = agent_context(profile, budget=budget, audience=audience, format="dict")
        if evidence_only and isinstance(compact, dict):
            compact = {k: v for k, v in compact.items() if k not in {"task_hints", "next_actions", "suggestions", "recommended_next_step"}}
        return _success_envelope(
            "ts_profile",
            input_contract=input_contract,
            artifact_uri=_artifact_uri("ts_profile", cache_key),
            cost_hint=_cost_hint(budget=budget, primary=materialized),
            input_digest=input_digest,
            cache_key=cache_key,
            headline=headline,
            archetypes=list(profile.archetypes[:4]),
            top_axes=card["top_structure_axes"][: (3 if budget == "lean" else 5)],
            reliability={
                "score": float(profile.reliability.get("overall_score", 0.0)),
                "level": str(profile.reliability.get("overall_level", "unknown")),
                "method": str(profile.reliability.get("method", "heuristic")),
            },
            confidence=confidence,
            limitations=limitations,
            evidence=evidence,
            evidence_only=evidence_only,
            recommended_next_step=recommended_next,
            next_actions=next_actions,
            compact_context=compact,
        )
    except Exception as exc:  # pragma: no cover - safety path only
        if not safe:
            raise
        return _error_envelope(
            "ts_profile",
            input_contract=input_contract,
            code="profiling_failed",
            message=str(exc),
            input_digest=input_digest,
            cache_key=cache_key,
            cost_hint=_cost_hint(budget=budget, primary=data_ref),
        )



def ts_compare(
    left_ref: Any,
    right_ref: Any,
    *,
    left_timestamps_ref: Any | None = None,
    right_timestamps_ref: Any | None = None,
    mode: CompareMode = "auto",
    budget: Budget = "lean",
    safe: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    include_rolling = bool(kwargs.pop("include_rolling", False))
    rolling_window = kwargs.pop("rolling_window", None)
    rolling_step = kwargs.pop("rolling_step", None)
    evidence_only = bool(kwargs.pop("evidence_only", False))
    mode_tag = "evidence_only" if evidence_only else "standard"
    left_ts = _extract_embedded_timestamps(left_ref, left_timestamps_ref)
    right_ts = _extract_embedded_timestamps(right_ref, right_timestamps_ref)
    input_contract = _input_contract(
        primary=left_ref,
        secondary=right_ref,
        timestamps=left_ts,
        reference_timestamps=right_ts,
        mode=mode,
        budget=budget,
    )
    left_digest = _stable_digest(left_ref)
    right_digest = _stable_digest(right_ref)
    input_digest = f"{left_digest}:{right_digest}"
    rolling_enabled = bool(include_rolling or budget == "deep")
    cache_key = _cache_key(
        "ts_compare",
        input_digest,
        _stable_digest(left_ts),
        _stable_digest(right_ts),
        mode,
        budget,
        mode_tag,
        f"rolling:{rolling_window}:{rolling_step}" if rolling_enabled else "static",
    )
    try:
        left_mat, left_ts_resolved, left_meta = _unpack_telemetry_ref(left_ref, left_timestamps_ref)
        right_mat, right_ts_resolved, right_meta = _unpack_telemetry_ref(right_ref, right_timestamps_ref)
        left_ts = left_ts_resolved
        right_ts = right_ts_resolved
        if left_ts is not None:
            input_contract["has_timestamps"] = True
        if right_ts is not None:
            input_contract["has_reference_timestamps"] = True
        left_ts_num = _coerce_numeric_timestamps(left_ts)
        right_ts_num = _coerce_numeric_timestamps(right_ts)
        left_quality = _data_quality_summary(left_mat, left_ts_num)
        right_quality = _data_quality_summary(right_mat, right_ts_num)
        series_report = compare_series(
            left_mat,
            right_mat,
            left_timestamps=left_ts_num,
            right_timestamps=right_ts_num,
            **kwargs,
        )
        profile_report = None
        stop_here = False
        if mode == "profile":
            profile_report = compare_profiles(left_mat, right_mat, **kwargs)
        elif mode == "auto":
            ambiguous = _similarity_ambiguous(series_report)
            stop_here = budget == "lean" and not ambiguous and not include_rolling and (
                series_report.similarity_score >= 0.72 or series_report.similarity_score <= 0.32
            )
            if not stop_here and budget != "lean":
                profile_report = compare_profiles(left_mat, right_mat, **kwargs)
        verdict = str(series_report.interpretation)
        next_actions = [] if evidence_only else list(series_report.suggestions[: (2 if budget == "lean" else 4)])
        if profile_report is not None and not evidence_only:
            next_actions.append("Inspect profile-level differences when raw shape alone is not enough.")
        confidence = "high" if stop_here or series_report.similarity_score >= 0.75 or series_report.similarity_score <= 0.25 else "moderate"

        ranked_components = [
            {"name": key, "score": round(float(value), 4), "level": _level(float(value))}
            for key, value in sorted(series_report.component_scores.items(), key=lambda kv: kv[1], reverse=True)
            if np.isfinite(value)
        ]
        all_components = {item["name"]: item["score"] for item in ranked_components}
        strongest_agreement = ranked_components[0] if ranked_components else None
        strongest_divergence = ranked_components[-1] if ranked_components else None
        ref_metrics = {
            key: round(float(series_report.reference_metrics[key]), 4)
            for key in ("pearson_r", "first_difference_r", "best_lag_pearson_r")
            if key in series_report.reference_metrics and np.isfinite(series_report.reference_metrics[key])
        }
        divergence_pattern = _classify_divergence_pattern(
            series_report.component_scores,
            series_report.reference_metrics,
            float(series_report.similarity_score),
        )
        scale_context = _compute_scale_context(left_mat, right_mat, divergence_pattern)

        limitations = list(series_report.notes[:3]) or ["Similarity is a summary and can hide local mismatches."]
        if scale_context is not None and scale_context["proportional_load_offset"]:
            limitations.insert(
                0,
                f"Normalized structural dynamics match closely under a raw level/gain offset (mean offset {scale_context['mean_offset']:+.3g}, std ratio {scale_context['std_ratio']}); verify operating load setpoint before flagging amplitude differences as faults.",
            )
        if left_quality["stuck_or_flatline"] or right_quality["stuck_or_flatline"]:
            max_flat = max(left_quality["flatline_fraction"], right_quality["flatline_fraction"])
            limitations.insert(
                0,
                f"Sensor telemetry exhibits frozen/flatline segments (up to {max_flat * 100:.1f}% constant readings); verify stuck register or dead transducer before interpreting divergence or flat stability.",
            )
            if not evidence_only:
                next_actions.insert(0, "Verify sensor register freeze or dead transducer before acting on flatline telemetry.")
            if max_flat >= 0.40:
                confidence = "low"
        max_missing = max(left_quality["missing_fraction"], right_quality["missing_fraction"])
        if max_missing > 0.05:
            limitations.insert(
                0,
                f"Sensor telemetry contains missing/non-finite observations (up to {max_missing * 100:.1f}%); verify sensor health before triggering downstream maintenance actions.",
            )
            if not evidence_only:
                next_actions.insert(0, "Inspect missing/degraded telemetry segments and sensor health before acting on divergence.")
            if max_missing >= 0.20:
                confidence = "low"
        if left_quality["irregular_timestamps"] or right_quality["irregular_timestamps"]:
            limitations.insert(
                0,
                "Irregular sampling intervals detected; rely on timestamp-aligned or elastic metrics rather than lock-step point differences.",
            )
        limitations = limitations[:5]

        rolling_summary = None
        if rolling_enabled:
            left_norm = _normalize_channel_layout(_as_matrix(left_mat))
            right_norm = _normalize_channel_layout(_as_matrix(right_mat))
            min_len = min(int(left_norm.shape[0]), int(right_norm.shape[0]))
            if min_len >= 12:
                eff_window = int(rolling_window) if rolling_window is not None else max(12, min_len // 4)
                eff_window = max(4, min(eff_window, min_len))
                eff_step = int(rolling_step) if rolling_step is not None else max(1, (min_len - eff_window) // 24)
                eff_step = max(1, eff_step)
                cache_key = _cache_key(
                    "ts_compare",
                    input_digest,
                    _stable_digest(left_ts),
                    _stable_digest(right_ts),
                    mode,
                    budget,
                    mode_tag,
                    f"rolling:{eff_window}:{eff_step}",
                )
                windows = rolling_similarity(
                    left_mat,
                    right_mat,
                    left_timestamps=left_ts_num,
                    right_timestamps=right_ts_num,
                    window=eff_window,
                    step=eff_step,
                )
                rolling_summary = _summarize_rolling_windows(windows, timestamps=left_ts)
                if rolling_summary is not None and rolling_summary["regime_shift_detected"] and not evidence_only:
                    ww = rolling_summary["worst_window"]
                    span = (
                        f"{ww['start_timestamp']}..{ww['stop_timestamp']}"
                        if "start_timestamp" in ww and "stop_timestamp" in ww
                        else f"indices {ww['start_index']}..{ww['stop_index']}"
                    )
                    next_actions.insert(
                        0,
                        f"Inspect localized divergence window ({span}, rolling similarity {ww['similarity_score']:.2f}) before generalizing across the full horizon.",
                    )

        provenance = {
            "tool": "ts_compare",
            "schema_version": TOOL_SCHEMA_VERSION,
            "cache_key": cache_key,
            "input_digest": input_digest,
            "left": left_meta,
            "right": right_meta,
        }
        evidence = {
            "series_similarity": float(series_report.similarity_score),
            "qualitative_label": str(series_report.qualitative_label),
            "top_component_scores": ranked_components[: (3 if budget == "lean" else 5)],
            "component_scores": all_components,
            "strongest_agreement": strongest_agreement,
            "strongest_divergence": strongest_divergence,
            "divergence_pattern": divergence_pattern,
            "reference_metrics": ref_metrics,
            "data_quality": {"left": left_quality, "right": right_quality},
            "left_length": left_quality["n_samples"],
            "right_length": right_quality["n_samples"],
            "evidence_mode": "facts_only" if evidence_only else "standard",
            "provenance": provenance,
        }
        if rolling_summary is not None:
            evidence["rolling_summary"] = rolling_summary
        if scale_context is not None:
            evidence["scale_context"] = scale_context

        factual_headline = (
            f"Evidence summary: overall similarity {float(series_report.similarity_score):.3f} ({divergence_pattern})."
        )
        headline = factual_headline if evidence_only else verdict
        recommended_next = (
            ""
            if evidence_only
            else (next_actions[0] if next_actions else "Overlay the two series and inspect the component scores.")
        )

        compact = agent_context(series_report, budget=budget, format="dict")
        if evidence_only and isinstance(compact, dict):
            compact = {k: v for k, v in compact.items() if k not in {"task_hints", "next_actions", "suggestions", "recommended_next_step"}}

        payload = _success_envelope(
            "ts_compare",
            input_contract=input_contract,
            artifact_uri=_artifact_uri("ts_compare", cache_key),
            cost_hint=_cost_hint(budget=budget, primary=left_mat, secondary=right_mat),
            input_digest=input_digest,
            cache_key=cache_key,
            headline=headline,
            verdict=headline,
            overall_similarity=float(series_report.similarity_score),
            qualitative_label=str(series_report.qualitative_label),
            top_components=evidence["top_component_scores"],
            component_scores=all_components,
            strongest_agreement=strongest_agreement,
            strongest_divergence=strongest_divergence,
            divergence_pattern=divergence_pattern,
            reference_metrics=ref_metrics,
            stop_here=stop_here,
            confidence=confidence,
            limitations=limitations,
            evidence=evidence,
            evidence_only=evidence_only,
            recommended_next_step=recommended_next,
            next_actions=[] if evidence_only else next_actions[:5],
            compact_context=compact,
        )
        if profile_report is not None:
            payload["profile_similarity"] = float(profile_report.similarity_score)
        if rolling_summary is not None:
            payload["rolling_similarity"] = rolling_summary
        if scale_context is not None:
            payload["scale_context"] = scale_context
        return payload
    except Exception as exc:  # pragma: no cover - safety path only
        if not safe:
            raise
        return _error_envelope(
            "ts_compare",
            input_contract=input_contract,
            code="comparison_failed",
            message=str(exc),
            input_digest=input_digest,
            cache_key=cache_key,
            cost_hint=_cost_hint(budget=budget, primary=left_ref, secondary=right_ref),
        )



def ts_route(
    task: str,
    *,
    available_inputs: list[str] | tuple[str, ...] | None = None,
    has_reference: bool | None = None,
    safe: bool = True,
) -> dict[str, Any]:
    available_inputs = list(available_inputs or [])
    if has_reference is None:
        has_reference = any(item in {"right_ref", "reference", "comparison_pair", "two_series", "left_ref"} for item in available_inputs)
    input_contract = _input_contract(
        available_inputs=available_inputs,
        mode="routing",
        budget="lean",
    )
    input_digest = _stable_digest(task)
    cache_key = _cache_key("ts_route", input_digest, json.dumps(sorted(available_inputs)), str(has_reference))
    try:
        route = tooling_router(task, format="object")
        route_dict = route.to_dict()
        primary = list(route_dict.get("primary_packages", []))
        detected_task = str(route_dict.get("detected_task", task))
        task_l = task.lower()
        compare_like = has_reference or any(token in task_l for token in ["compare", "similar", "similarity", "vs", "versus", "analog", "match", "relative to", "reference"])
        if compare_like:
            recommended_tool = "ts_compare"
            route_class = "comparison"
            why_echotime = "Use echotime first when you need a compact, human-readable similarity verdict before dropping into lower-level distance tooling."
            expected_output = "compact similarity verdict with evidence, confidence, and next actions"
            recommended_next_step = "Call ts_compare with left_ref and right_ref."
        else:
            recommended_tool = "ts_profile"
            route_class = "profiling"
            why_echotime = "Use echotime first when you need a plain-English structural report before choosing a modelling stack."
            expected_output = "compact structural report with headline, top axes, reliability, and next actions"
            recommended_next_step = "Call ts_profile with data_ref."
        next_actions = list(route_dict.get("next_steps", []))[:3]
        if not next_actions:
            next_actions = [recommended_next_step]
        return _success_envelope(
            "ts_route",
            input_contract=input_contract,
            artifact_uri=_artifact_uri("ts_route", cache_key),
            cost_hint="low",
            input_digest=input_digest,
            cache_key=cache_key,
            recommended_tool=recommended_tool,
            reason=str(route_dict.get("echotime_role", route_dict.get("first_step", ""))),
            expected_output=expected_output,
            confidence=str(route_dict.get("confidence", "moderate")),
            limitations=[str(route_dict.get("caution", "Routing is heuristic and should be reviewed for high-stakes use."))],
            evidence={
                "detected_task": detected_task,
                "first_step": str(route_dict.get("first_step", "")),
                "ecosystem_companions": primary,
                "routing_rule": route_class,
                "fallback_used": False,
            },
            recommended_next_step=recommended_next_step,
            next_actions=next_actions,
            ecosystem_companions=primary,
            route_class=route_class,
            why_echotime=why_echotime,
            stable_contract=True,
            route_status="stable",
        )
    except Exception as exc:  # pragma: no cover - safety path only
        if not safe:
            raise
        return _error_envelope(
            "ts_route",
            input_contract=input_contract,
            code="routing_failed",
            message=str(exc),
            input_digest=input_digest,
            cache_key=cache_key,
            cost_hint="low",
        )



def _data_ref_schema(description: str) -> dict[str, Any]:
    return {
        "description": description,
        "oneOf": [
            {"type": "string", "description": "Path, URI, or caller-managed handle."},
            {"type": "array", "description": "Inline array-like numeric values."},
            {"type": "object", "description": "Typed wrapper, values dict {'values': [...], 'timestamps': [...]}, IoT history page {'observations': [...], 'sensor': '...'}, CSV pointer {'dataset_path': '...', 'timestamp_column': 'timestamp', 'sensor': '...'}, or DataFrame-like object."},
        ],
    }



def tool_schemas(*, format: ToolFormat = "dict") -> dict[str, Any] | str:
    success_envelope = {
        "type": "object",
        "required": [
            "schema_version",
            "tool",
            "ok",
            "input_contract",
            "artifact_uri",
            "cost_hint",
            "input_digest",
            "cache_key",
            "confidence",
            "limitations",
            "recommended_next_step",
            "next_actions",
            "error",
        ],
        "properties": {
            "schema_version": {"type": "string"},
            "tool": {"type": "string"},
            "ok": {"type": "boolean"},
            "input_contract": {"type": "object"},
            "artifact_uri": {"oneOf": [{"type": "null"}, {"type": "string"}]},
            "cost_hint": {"oneOf": [{"type": "null"}, {"type": "string"}]},
            "input_digest": {"oneOf": [{"type": "null"}, {"type": "string"}]},
            "cache_key": {"oneOf": [{"type": "null"}, {"type": "string"}]},
            "confidence": {"type": "string"},
            "limitations": {"type": "array", "items": {"type": "string"}},
            "evidence": {"type": "object"},
            "recommended_next_step": {"type": "string"},
            "next_actions": {"type": "array", "items": {"type": "string"}},
            "error": {"oneOf": [{"type": "null"}, {"type": "object"}]},
        },
    }
    schemas = {
        "schema_version": TOOL_SCHEMA_VERSION,
        "tools": [
            {
                "name": "ts_profile",
                "description": "Profile a time-series dataset for modelling handoff and return a compact structural summary.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "data_ref": _data_ref_schema("Array-like data, typed wrapper, DataFrame-like table, or a caller-managed path/URI."),
                        "input_kind": {"type": "string", "enum": ["auto", "array", "table", "irregular", "event_stream", "path_or_uri", "dataframe_like", "typed_wrapper"]},
                        "timestamps_ref": _data_ref_schema("Optional timestamps aligned with data_ref for irregular or explicitly timed series."),
                        "domain": {"type": "string", "description": "Optional domain hint such as generic, traffic, clinical, wearable, fmri, or eeg."},
                        "budget": {"type": "string", "enum": ["lean", "balanced", "deep"]},
                        "audience": {"type": "string", "description": "general, agent, clinical, product, neuroscience, etc."},
                        "evidence_only": {"type": "boolean", "description": "Emit deterministic facts and caveats only, suppressing prescriptive next actions (benchmark mode)."},
                        "safe": {"type": "boolean"},
                    },
                    "required": ["data_ref"],
                    "additionalProperties": True,
                },
                "output_schema": {
                    **success_envelope,
                    "required": success_envelope["required"] + ["headline", "archetypes", "top_axes", "reliability"],
                },
            },
            {
                "name": "ts_compare",
                "description": "Compare two time-series inputs across 5 interpretable lenses, classify divergence patterns, optionally localize rolling change windows, and surface telemetry quality caveats.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "left_ref": _data_ref_schema("Primary series or dataset reference."),
                        "right_ref": _data_ref_schema("Reference series or dataset to compare against."),
                        "left_timestamps_ref": _data_ref_schema("Optional timestamps for left_ref."),
                        "right_timestamps_ref": _data_ref_schema("Optional timestamps for right_ref."),
                        "mode": {"type": "string", "enum": ["auto", "series", "profile"]},
                        "budget": {"type": "string", "enum": ["lean", "balanced", "deep"]},
                        "include_rolling": {"type": "boolean", "description": "Force rolling-window change localization even when budget is not 'deep'."},
                        "rolling_window": {"type": "integer", "description": "Optional rolling window length in samples."},
                        "rolling_step": {"type": "integer", "description": "Optional rolling window stride in samples."},
                        "evidence_only": {"type": "boolean", "description": "Emit deterministic facts and caveats only, suppressing prescriptive next actions (benchmark mode)."},
                        "safe": {"type": "boolean"},
                    },
                    "required": ["left_ref", "right_ref"],
                    "additionalProperties": True,
                },
                "output_schema": {
                    **success_envelope,
                    "required": success_envelope["required"] + ["verdict", "overall_similarity", "qualitative_label", "top_components", "stop_here"],
                },
            },
            {
                "name": "ts_route",
                "description": "Route a natural-language time-series task to the smallest useful echotime tool and expected output.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string"},
                        "available_inputs": {"type": "array", "items": {"type": "string"}, "description": "Optional caller-side hints such as ['data_ref'] or ['left_ref', 'right_ref']."},
                        "has_reference": {"type": "boolean"},
                        "safe": {"type": "boolean"},
                    },
                    "required": ["task"],
                    "additionalProperties": False,
                },
                "output_schema": {
                    **success_envelope,
                    "required": success_envelope["required"] + ["recommended_tool", "reason", "expected_output"],
                },
            },
        ],
    }
    return schemas if format == "dict" else json.dumps(schemas, indent=2)



def openai_function_schemas(*, format: ToolFormat = "dict") -> dict[str, Any] | str:
    payload = {
        "schema_version": TOOL_SCHEMA_VERSION,
        "functions": [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in tool_schemas(format="dict")["tools"]
        ],
    }
    return payload if format == "dict" else json.dumps(payload, indent=2)



def mcp_tool_descriptors(*, format: ToolFormat = "dict") -> dict[str, Any] | str:
    payload = {
        "schema_version": TOOL_SCHEMA_VERSION,
        "tools": [
            {
                "name": tool["name"],
                "description": tool["description"],
                "inputSchema": tool["input_schema"],
            }
            for tool in tool_schemas(format="dict")["tools"]
        ],
    }
    return payload if format == "dict" else json.dumps(payload, indent=2)
