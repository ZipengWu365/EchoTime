"""Interactive 3D time-series decomposition explorer for the EchoTime homepage.

All curves, frequency spectra, first differences, constrained DTW alignments,
rolling-window curves, and similarity scores are computed directly from
EchoTime's bundled datasets and similarity routines at build time. The browser
renders the stacked 3D slices with a zero-dependency high-DPI HTML5 Canvas
projection so the demo works offline, on GitHub Pages, and without CDN scripts.
"""

from __future__ import annotations

import json
from functools import lru_cache
from html import escape
from typing import Any

import numpy as np

from echotime.datasets import starter_dataset
from echotime.metrics import _normalized_spectrum
from echotime.real_tutorial_data import (
    ai_attention_breakouts,
    btc_oil_vix_2024,
    heatwave_city_temps_2024,
    python_javascript_pageviews_2024,
)
from echotime.similarity import (
    _difference_view,
    _smooth_trend,
    _zscore,
    compare_series,
    rolling_similarity,
)


def _round_list(values: np.ndarray, digits: int = 3) -> list[float]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return [round(float(v), digits) if np.isfinite(v) else 0.0 for v in arr]


def _resample_1d(values: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == n or arr.size <= 1:
        return arr.copy()
    src = np.linspace(0.0, 1.0, arr.size)
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, arr)


def _norm_clip(values: np.ndarray, scale: float = 2.6) -> np.ndarray:
    """Map standardized values cleanly into [-1, 1] for 3D layer elevation."""
    arr = np.asarray(values, dtype=float)
    peak = max(float(np.max(np.abs(arr))) if arr.size else 1.0, 1e-6)
    denom = min(max(peak, 1.0), scale) if peak > scale else peak
    return np.clip(arr / denom, -1.0, 1.0)


def _dtw_warping_pairs(x: np.ndarray, y: np.ndarray, *, n_samples: int = 44, max_links: int = 26) -> list[list[float]]:
    """Compute a real Sakoe-Chiba constrained DTW backtrace normalized to [0, 1]."""
    xs = _resample_1d(x, n_samples)
    ys = _resample_1d(y, n_samples)
    n = xs.size
    window = max(3, min(14, n // 8))
    cost = np.full((n + 1, n + 1), np.inf, dtype=float)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        j0 = max(1, i - window)
        j1 = min(n + 1, i + window + 1)
        for j in range(j0, j1):
            d = abs(float(xs[i - 1]) - float(ys[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    path: list[tuple[int, int]] = []
    i, j = n, n
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            prev = (
                (cost[i - 1, j - 1], i - 1, j - 1),
                (cost[i - 1, j], i - 1, j),
                (cost[i, j - 1], i, j - 1),
            )
            _, i, j = min(prev, key=lambda item: item[0])
    path.reverse()
    if len(path) > max_links:
        idx = np.linspace(0, len(path) - 1, max_links).round().astype(int)
        sampled = [path[int(k)] for k in idx]
    else:
        sampled = path
    denom = max(n - 1, 1)
    return [[round(a / denom, 3), round(b / denom, 3)] for a, b in sampled]


def _binned_spectrum(left: np.ndarray, right: np.ndarray, n_bins: int = 32) -> tuple[list[float], list[float], int]:
    """Compute normalized power spectra aligned onto a compact 0..1 bin grid."""
    _, pl = _normalized_spectrum(_zscore(left))
    _, pr = _normalized_spectrum(_zscore(right))
    m = min(pl.size, pr.size)
    if m < 4:
        zeros = [0.0] * n_bins
        return zeros, zeros, 0
    pl = pl[:m]
    pr = pr[:m]
    bl = _resample_1d(pl, n_bins)
    br = _resample_1d(pr, n_bins)
    peak = max(float(np.max(bl)), float(np.max(br)), 1e-6)
    bl = np.clip(bl / peak, 0.0, 1.0)
    br = np.clip(br / peak, 0.0, 1.0)
    shared = np.sqrt(bl * br)
    peak_idx = int(np.argmax(shared)) if shared.size else 0
    return _round_list(bl, 3), _round_list(br, 3), peak_idx


def _rolling_curve(windows: list[dict[str, Any]], total_len: int, n_disp: int) -> tuple[list[float], float, float, float]:
    if not windows:
        return [0.5] * n_disp, 0.5, 0.5, 0.5
    centers = []
    vals = []
    for item in windows:
        score = float(item.get("component_mean", item.get("similarity_score", np.nan)))
        if np.isfinite(score):
            c = 0.5 * (float(item.get("start", 0.0)) + float(item.get("stop", 0.0)))
            centers.append(c / max(total_len - 1, 1))
            vals.append(float(np.clip(score, 0.0, 1.0)))
    if not vals:
        return [0.5] * n_disp, 0.5, 0.5, 0.5
    grid = np.linspace(0.0, 1.0, n_disp)
    interp = np.interp(grid, centers, vals, left=vals[0], right=vals[-1])
    return (
        _round_list(interp, 3),
        round(float(np.mean(vals)), 3),
        round(float(np.min(vals)), 3),
        round(float(np.max(vals)), 3),
    )


def _sample_labels(raw_labels: list[str], n_disp: int) -> list[str]:
    if not raw_labels:
        return [f"t={i}" for i in range(n_disp)]
    idx = np.linspace(0, len(raw_labels) - 1, n_disp).round().astype(int)
    return [str(raw_labels[int(k)]) for k in idx]


def _make_case(
    *,
    case_id: str,
    short_title: str,
    title: str,
    left_name: str,
    right_name: str,
    left_raw: np.ndarray,
    right_raw: np.ndarray,
    labels: list[str],
    unit_a: str,
    unit_b: str,
    source_label: str,
    report_href: str,
    playground_href: str,
    window: int,
    step: int,
    n_disp: int,
    badge: str,
    badge_tone: str,
    hook: str,
    layer_notes: dict[str, str],
    python_snippet: str,
) -> dict[str, Any]:
    l_arr = np.asarray(left_raw, dtype=float).reshape(-1)
    r_arr = np.asarray(right_raw, dtype=float).reshape(-1)
    n_orig = min(l_arr.size, r_arr.size)
    l_arr = l_arr[:n_orig]
    r_arr = r_arr[:n_orig]

    report = compare_series(l_arr, r_arr, left_name=left_name, right_name=right_name)
    windows = rolling_similarity(l_arr, r_arr, window=window, step=step)

    comps = {k: round(float(v), 3) if np.isfinite(v) else 0.0 for k, v in report.component_scores.items()}
    refs = {k: round(float(v), 3) if np.isfinite(v) else 0.0 for k, v in report.reference_metrics.items()}
    comp_mean = round(float(report.component_mean), 3) if np.isfinite(report.component_mean) else 0.0

    l_disp_raw = _resample_1d(l_arr, n_disp)
    r_disp_raw = _resample_1d(r_arr, n_disp)
    obs_idx = np.linspace(0, max(n_orig - 1, 0), n_disp).round().astype(int)
    labels_orig = list(labels)[:n_orig] if labels else []
    sampled_labels = (
        [str(labels_orig[int(k)]) for k in obs_idx]
        if len(labels_orig) == n_orig
        else _sample_labels(labels, n_disp)
    )
    raw_a_obs = l_arr[obs_idx]
    raw_b_obs = r_arr[obs_idx]
    lz = _zscore(l_disp_raw)
    rz = _zscore(r_disp_raw)

    # Share one amplitude scale per pair on each plane so relative strength stays honest.
    joint_shape = np.concatenate([lz, rz])
    shape_scale = max(float(np.max(np.abs(joint_shape))), 1.0)
    shape_a = np.clip(lz / shape_scale, -1.0, 1.0)
    shape_b = np.clip(rz / shape_scale, -1.0, 1.0)

    lt = _smooth_trend(lz)
    rt = _smooth_trend(rz)
    trend_scale = max(float(np.max(np.abs(np.concatenate([lt, rt])))), 1.0)
    trend_a = np.clip(lt / trend_scale, -1.0, 1.0)
    trend_b = np.clip(rt / trend_scale, -1.0, 1.0)

    ld_raw = _difference_view(lz)
    rd_raw = _difference_view(rz)
    ld = np.concatenate([[0.0], ld_raw])[:n_disp]
    rd = np.concatenate([[0.0], rd_raw])[:n_disp]
    deriv_scale = max(float(np.max(np.abs(np.concatenate([ld, rd])))), 1.0)
    deriv_a = np.clip(ld / deriv_scale, -1.0, 1.0)
    deriv_b = np.clip(rd / deriv_scale, -1.0, 1.0)

    spec_a, spec_b, spec_peak = _binned_spectrum(l_arr, r_arr, n_bins=32)
    dtw_links = _dtw_warping_pairs(lz, rz, n_samples=min(48, n_disp), max_links=26)
    roll_vals, roll_mean, roll_min, roll_max = _rolling_curve(windows, n_orig, n_disp)

    return {
        "id": case_id,
        "shortTitle": short_title,
        "title": title,
        "leftName": left_name,
        "rightName": right_name,
        "unitA": unit_a,
        "unitB": unit_b,
        "nPoints": n_orig,
        "window": window,
        "sourceLabel": source_label,
        "reportHref": report_href,
        "playgroundHref": playground_href,
        "badge": badge,
        "badgeTone": badge_tone,
        "hook": hook,
        "interpretation": report.interpretation,
        "componentMean": comp_mean,
        "scores": {
            "shape": comps.get("shape_similarity", 0.0),
            "trend": comps.get("trend_similarity", 0.0),
            "spectral": comps.get("spectral_similarity", 0.0),
            "derivative": comps.get("derivative_similarity", 0.0),
            "dtw": comps.get("dtw_similarity", 0.0),
            "rolling": roll_mean,
        },
        "rollingStats": {"mean": roll_mean, "min": roll_min, "max": roll_max, "count": len(windows)},
        "refs": {
            "pearson": refs.get("pearson_r", 0.0),
            "spearman": refs.get("spearman_rho", 0.0),
            "diffR": refs.get("first_difference_r", 0.0),
            "bestLag": refs.get("best_lag_pearson_r", 0.0),
            "nmi": refs.get("normalized_mutual_information", 0.0),
        },
        "labels": sampled_labels,
        "rawA": _round_list(raw_a_obs, 2),
        "rawB": _round_list(raw_b_obs, 2),
        "shapeA": _round_list(shape_a, 3),
        "shapeB": _round_list(shape_b, 3),
        "trendA": _round_list(trend_a, 3),
        "trendB": _round_list(trend_b, 3),
        "specA": spec_a,
        "specB": spec_b,
        "specPeak": spec_peak,
        "derivA": _round_list(deriv_a, 3),
        "derivB": _round_list(deriv_b, 3),
        "dtwLinks": dtw_links,
        "rolling": roll_vals,
        "layerNotes": layer_notes,
        "python": python_snippet,
    }


@lru_cache(maxsize=1)
def build_explorer_payload() -> dict[str, Any]:
    heat = heatwave_city_temps_2024()
    hw_rep = compare_series(heat["phoenix_temp_max"], heat["las_vegas_temp_max"], left_name="Phoenix", right_name="Las Vegas")
    hw_c = hw_rep.component_scores
    hw_r = hw_rep.reference_metrics

    ai = ai_attention_breakouts()
    ai_rep = compare_series(ai["deepseek_cumulative"], ai["threads_cumulative"], left_name="DeepSeek", right_name="Threads")
    ai_c = ai_rep.component_scores
    ai_r = ai_rep.reference_metrics

    pyjs = python_javascript_pageviews_2024()
    py_n = 84  # 12 exact weeks so weekday/weekend rhythm renders without aliasing
    py_l = np.asarray(pyjs["python_views"], dtype=float)[:py_n]
    py_r = np.asarray(pyjs["javascript_views"], dtype=float)[:py_n]
    py_rep = compare_series(py_l, py_r, left_name="Python", right_name="JavaScript")
    py_c = py_rep.component_scores
    py_r_ref = py_rep.reference_metrics

    gh = starter_dataset("github_breakout_analogs")
    gh_rep = compare_series(gh["target"], gh["durable_breakout"], left_name="OpenClaw-style", right_name="Durable analog")
    gh_c = gh_rep.component_scores

    btc = btc_oil_vix_2024()
    btc_rep = compare_series(btc["btc_usd"], btc["vix"], left_name="BTC", right_name="VIX")
    btc_c = btc_rep.component_scores
    btc_r = btc_rep.reference_metrics

    cases = [
        _make_case(
            case_id="heatwave",
            short_title="Heatwave cities",
            title="Phoenix vs Las Vegas daily max temperature",
            left_name="Phoenix",
            right_name="Las Vegas",
            left_raw=heat["phoenix_temp_max"],
            right_raw=heat["las_vegas_temp_max"],
            labels=list(heat["dates"]),
            unit_a="°C",
            unit_b="°C",
            source_label="Open-Meteo archive · Jul–Aug 2024 (62 days)",
            report_href="blog/heatwave_vs_grid_load.html",
            playground_href="playground.html?case=energy_load_heatwave",
            window=14,
            step=2,
            n_disp=62,
            badge=f"Shared trend ({hw_c['trend_similarity']:.2f}) · Weak daily jumps ({hw_c['derivative_similarity']:.2f})",
            badge_tone="warn",
            hook=(
                f"A single Pearson score ({hw_r['pearson_r']:.2f}) makes these two cities look uniformly linked. "
                f"Slice the series into 3D layers: their broad summer trend matches closely ({hw_c['trend_similarity']:.2f}), "
                f"while day-to-day temperature jumps barely line up ({hw_c['derivative_similarity']:.2f})."
            ),
            layer_notes={
                "shape": f"After z-scaling away Phoenix's hotter baseline, exact same-day shape agreement is only {hw_c['shape_similarity']:.2f} — the two cities crest slightly out of sync.",
                "trend": f"Both cities follow the exact same broad July–August heatwave arc ({hw_c['trend_similarity']:.2f}), driving almost all of the apparent similarity.",
                "spectral": f"Moderate rhythm overlap ({hw_c['spectral_similarity']:.2f}): both share slow multi-week weather swells, with smaller differences at fast frequencies.",
                "derivative": f"Score {hw_c['derivative_similarity']:.2f} (diff r = {hw_r['first_difference_r']:.2f}): when Phoenix jumps hotter today, Las Vegas does not reliably jump on the same day.",
                "dtw": f"Allowing a small timing stretch lifts similarity to {hw_c['dtw_similarity']:.2f}. Notice the slanted amber cords where one city leads the other by a day or two (best-lag r = {hw_r['best_lag_pearson_r']:.2f}).",
                "rolling": "Drag the time slider: similarity rises during the shared heatwave surge and dips when local desert weather diverges.",
            },
            python_snippet=(
                "from echotime import compare_series\n"
                "from echotime.real_tutorial_data import heatwave_city_temps_2024\n"
                "d = heatwave_city_temps_2024()\n"
                "rep = compare_series(d['phoenix_temp_max'], d['las_vegas_temp_max'],\n"
                "                     left_name='Phoenix', right_name='Las Vegas')\n"
                "print(rep.to_summary_card_markdown())"
            ),
        ),
        _make_case(
            case_id="ai_attention",
            short_title="AI attention trap",
            title="DeepSeek vs Threads cumulative pageviews",
            left_name="DeepSeek",
            right_name="Threads",
            left_raw=ai["deepseek_cumulative"],
            right_raw=ai["threads_cumulative"],
            labels=[f"Day {int(x) + 1}" for x in ai["day"]],
            unit_a="views",
            unit_b="views",
            source_label="Wikimedia Pageviews · 85-day breakout window",
            report_href="blog/github_breakout_analogs.html",
            playground_href="playground.html?case=openclaw_breakout_analogs",
            window=16,
            step=3,
            n_disp=64,
            badge=f"Cumulative trap · r = {ai_r['pearson_r']:.2f} vs Δt {ai_c['derivative_similarity']:.2f}",
            badge_tone="warn",
            hook=(
                f"Because cumulative curves only climb, Pearson ({ai_r['pearson_r']:.2f}) and Spearman ({ai_r['spearman_rho']:.2f}) "
                f"look nearly perfect. EchoTime flags the trap immediately: inspect Layer 4 to see daily changes score only {ai_c['derivative_similarity']:.2f}."
            ),
            layer_notes={
                "shape": f"EchoTime adjusts monotonic inputs so shape similarity reads {ai_c['shape_similarity']:.2f} instead of exaggerating a 0.94+ correlation.",
                "trend": f"Both climb rapidly after launch, then taper ({ai_c['trend_similarity']:.2f}), though Threads flattens earlier than DeepSeek.",
                "spectral": f"Spectrum overlap ({ai_c['spectral_similarity']:.2f}) is concentrated near the lowest frequency bins because both series are dominated by one upward surge.",
                "derivative": f"Only {ai_c['derivative_similarity']:.2f}! Once you strip away the upward accumulation, the actual day-by-day hype spikes happen on very different schedules.",
                "dtw": f"Elastic warping ({ai_c['dtw_similarity']:.2f}) bridges the sharper early Threads burst to DeepSeek's wider breakout ramp.",
                "rolling": "Rolling similarity changes across the 85-day window — strong during the synchronized climb, weaker once attention cools at different speeds.",
            },
            python_snippet=(
                "from echotime import compare_series\n"
                "from echotime.real_tutorial_data import ai_attention_breakouts\n"
                "d = ai_attention_breakouts()\n"
                "rep = compare_series(d['deepseek_cumulative'], d['threads_cumulative'],\n"
                "                     left_name='DeepSeek', right_name='Threads')\n"
                "print(rep.to_summary_card_markdown())"
            ),
        ),
        _make_case(
            case_id="py_js",
            short_title="Weekly web rhythm",
            title="Python vs JavaScript daily pageviews",
            left_name="Python",
            right_name="JavaScript",
            left_raw=py_l,
            right_raw=py_r,
            labels=list(pyjs["dates"])[:py_n],
            unit_a="views/d",
            unit_b="views/d",
            source_label="Wikimedia Pageviews · Jan–Mar 2024 (12 weeks)",
            report_href="reports/weekly_website_traffic_report.html",
            playground_href="playground.html?case=weekly_website_traffic",
            window=21,
            step=3,
            n_disp=84,
            badge=f"Twin rhythm ({py_c['spectral_similarity']:.2f}) · Divergent drift ({py_c['trend_similarity']:.2f})",
            badge_tone="good",
            hook=(
                f"Both languages follow developer workweeks: peak Monday–Friday, drop every weekend. "
                f"Look at Layer 3 (Spectrum): tall paired bars lock onto the same 7-day cycle ({py_c['spectral_similarity']:.2f}), "
                f"even though their slow 12-week drift diverges ({py_c['trend_similarity']:.2f}) — dragging plain Pearson r down to {py_r_ref['pearson_r']:.2f}."
            ),
            layer_notes={
                "shape": f"Same-day shape tracks moderately well ({py_c['shape_similarity']:.2f}) because both series dip on the exact same Saturday–Sunday troughs.",
                "trend": f"Sharp contrast ({py_c['trend_similarity']:.2f}): once you smooth away the weekly sawtooth, Python and JavaScript drift differently over Jan–Mar 2024.",
                "spectral": f"Strongest highlight ({py_c['spectral_similarity']:.2f})! Look at the twin golden and blue spikes rising together at the weekly cycle (and its harmonics).",
                "derivative": f"Day-to-day rises and drops match cleanly ({py_c['derivative_similarity']:.2f}) thanks to predictable Monday rebounds and Friday drops.",
                "dtw": f"DTW ({py_c['dtw_similarity']:.2f}) stays nearly vertical across the plane — very little time-warping is needed because both obey the same calendar.",
                "rolling": "Agreement stays remarkably steady from week to week, confirming a durable structural rhythm rather than a coincidence.",
            },
            python_snippet=(
                "from echotime import compare_series\n"
                "from echotime.real_tutorial_data import python_javascript_pageviews_2024\n"
                "d = python_javascript_pageviews_2024()\n"
                "rep = compare_series(d['python_views'][:84], d['javascript_views'][:84],\n"
                "                     left_name='Python', right_name='JavaScript')\n"
                "print(rep.component_scores)"
            ),
        ),
        _make_case(
            case_id="openclaw",
            short_title="Breakout analog",
            title="OpenClaw-style candidate vs durable breakout analog",
            left_name="OpenClaw-style",
            right_name="Durable analog",
            left_raw=gh["target"],
            right_raw=gh["durable_breakout"],
            labels=[f"Day {int(x)}" for x in gh["timestamps"]],
            unit_a="index",
            unit_b="index",
            source_label="EchoTime starter dataset · 120 time steps",
            report_href="guide/example-github-breakout-analogs.html",
            playground_href="playground.html?case=openclaw_breakout_analogs",
            window=20,
            step=4,
            n_disp=64,
            badge="All 5 lenses agree strongly",
            badge_tone="good",
            hook=(
                f"Here is what a genuinely consistent analog looks like: every single 3D layer lights up together — "
                f"spectral ({gh_c['spectral_similarity']:.2f}), trend ({gh_c['trend_similarity']:.2f}), "
                f"shape ({gh_c['shape_similarity']:.2f}), derivative ({gh_c['derivative_similarity']:.2f}), and DTW ({gh_c['dtw_similarity']:.2f})."
            ),
            layer_notes={
                "shape": f"Very high raw shape match ({gh_c['shape_similarity']:.2f}): the two normalized trajectories stay tightly nested from start to finish.",
                "trend": f"Nearly identical smoothed growth trajectory ({gh_c['trend_similarity']:.2f}).",
                "spectral": f"Matched frequency balance ({gh_c['spectral_similarity']:.2f}): low-frequency growth and subtle ripples carry the same share of energy.",
                "derivative": f"Unlike a fake cumulative match, step-to-step changes also align strongly ({gh_c['derivative_similarity']:.2f}).",
                "dtw": f"DTW stays high ({gh_c['dtw_similarity']:.2f}) with mostly short, parallel cords — almost no warping required.",
                "rolling": "Even across a high whole-series score, the bottom rolling slab shows how early ramp windows compare with the steadier plateau.",
            },
            python_snippet=(
                "from echotime import compare_series, starter_dataset\n"
                "c = starter_dataset('github_breakout_analogs')\n"
                "rep = compare_series(c['target'], c['durable_breakout'],\n"
                "                     left_name='OpenClaw-style candidate',\n"
                "                     right_name='durable breakout analog')\n"
                "print(rep.to_summary_card_markdown())"
            ),
        ),
        _make_case(
            case_id="btc_vix",
            short_title="Market shock regimes",
            title="BTC price vs VIX volatility index (2024)",
            left_name="BTC",
            right_name="VIX",
            left_raw=btc["btc_usd"],
            right_raw=btc["vix"],
            labels=list(btc["dates"]),
            unit_a="USD",
            unit_b="pts",
            source_label="FRED archive · Jan–Dec 2024 (254 trading days)",
            report_href="blog/btc_vs_gold_under_shocks.html",
            playground_href="playground.html?case=btc_gold_oil_shocks",
            window=30,
            step=8,
            n_disp=68,
            badge=f"Weak overall · Diff r = {btc_r['first_difference_r']:.2f}",
            badge_tone="cool",
            hook=(
                f"Whole-year correlation is near zero (r = {btc_r['pearson_r']:.2f}, shape = {btc_c['shape_similarity']:.2f}) "
                f"and daily shocks actually lean opposite (diff r = {btc_r['first_difference_r']:.2f}). "
                f"Inspect Layer 6 to catch the brief 2024 shock windows where alignment momentarily shifts."
            ),
            layer_notes={
                "shape": f"Shape similarity hits {btc_c['shape_similarity']:.2f}: BTC climbed broadly across 2024 while VIX stayed calm except for sharp volatility spikes.",
                "trend": f"Trend similarity is {btc_c['trend_similarity']:.2f} — the slow multi-month drifts move in incompatible directions.",
                "spectral": f"Only modest spectral overlap ({btc_c['spectral_similarity']:.2f}): sharp isolated spikes spread energy differently from a trending asset.",
                "derivative": f"Derivative similarity is {btc_c['derivative_similarity']:.2f} (first-difference r = {btc_r['first_difference_r']:.2f}), reflecting mild risk-off inverse moves on shock days.",
                "dtw": f"Even with elastic warping, DTW only reaches {btc_c['dtw_similarity']:.2f} — the stretched amber cords show the mismatch cannot be explained by a simple lag.",
                "rolling": "Crucial finance guardrail: instead of a constant link, the rolling terrain ripples across regimes as volatility spikes arrive and fade.",
            },
            python_snippet=(
                "from echotime import compare_series, rolling_similarity\n"
                "from echotime.real_tutorial_data import btc_oil_vix_2024\n"
                "d = btc_oil_vix_2024()\n"
                "rep = compare_series(d['btc_usd'], d['vix'], left_name='BTC', right_name='VIX')\n"
                "wins = rolling_similarity(d['btc_usd'], d['vix'], window=30, step=10)\n"
                "print(rep.interpretation)"
            ),
        ),
    ]

    layers = [
        {
            "id": "shape",
            "index": 1,
            "name": "Raw Shape",
            "shortTag": "Lock-step · z-scored",
            "color": "#c98600",
            "tint": "rgba(255, 247, 220, 0.72)",
            "border": "#e3b23c",
            "asks": "If we put both curves on the same scale, do they go up and down together at the exact same timestamp?",
            "method": "Resamples both curves, removes mean and scale (z-score), and scores point-by-point agreement (with a monotonic guardrail for cumulative data).",
            "action": "If Shape is low while DTW or Trend is high, do not discard the pair — check for a time lag or noisy daily spikes first.",
            "camera": {"yaw": -0.52, "pitch": 0.34},
            "domain": "time",
        },
        {
            "id": "trend",
            "index": 2,
            "name": "Slow Trend",
            "shortTag": "Broad direction",
            "color": "#0f766e",
            "tint": "rgba(232, 247, 244, 0.72)",
            "border": "#3fa89c",
            "asks": "Ignoring short-term wiggles, are both curves drifting in the same big-picture direction?",
            "method": "Applies EchoTime's Savitzky-Golay smoother to extract each curve's backbone, then compares the smoothed shapes.",
            "action": "High Trend + low Derivative means you have a macro/seasonal analogy — detrend before building short-horizon models.",
            "camera": {"yaw": -0.34, "pitch": 0.24},
            "domain": "time",
        },
        {
            "id": "spectral",
            "index": 3,
            "name": "Rhythm & Spectrum",
            "shortTag": "Repeating cycles",
            "color": "#6d28d9",
            "tint": "rgba(243, 238, 254, 0.72)",
            "border": "#9672df",
            "asks": "Do both series repeat on the same schedule (such as 7-day workweeks or seasonal waves)?",
            "method": "Converts each signal to its normalized power spectrum (FFT) and compares energy distributions via Jensen-Shannon similarity and pattern correlation.",
            "action": "Tall paired bars at the same bin tell you seasonality-aware or frequency models are worth trying. Note: bins represent frequency, not one single date.",
            "camera": {"yaw": -0.44, "pitch": 0.50},
            "domain": "freq",
        },
        {
            "id": "derivative",
            "index": 4,
            "name": "Local Changes (Δt)",
            "shortTag": "Step-to-step spikes",
            "color": "#c2410c",
            "tint": "rgba(254, 243, 234, 0.72)",
            "border": "#e08456",
            "asks": "When Curve A jumps up on a single day, does Curve B jump up too — or drop?",
            "method": "Takes standardized first differences (value[t] − value[t−1]) to cancel slow drift and isolate sharp shocks and local slopes.",
            "action": "Always inspect this slice on cumulative curves (stars, totals, GDP) to catch spurious 'both go up' correlations.",
            "camera": {"yaw": -0.22, "pitch": 0.26},
            "domain": "time",
        },
        {
            "id": "dtw",
            "index": 5,
            "name": "Elastic Alignment",
            "shortTag": "Constrained DTW",
            "color": "#0369a1",
            "tint": "rgba(234, 245, 253, 0.72)",
            "border": "#4b9ed1",
            "asks": "If we gently stretch or shift time to forgive small delays, how well do the two curves align?",
            "method": "Runs banded Dynamic Time Warping on both values and first differences. Amber slanted cords mark stretched lags; cool vertical cords mark synced points.",
            "action": "When DTW beats Shape, one signal likely leads or lags the other — prefer shift-aware or elastic metrics over plain Euclidean distance.",
            "camera": {"yaw": -0.18, "pitch": 0.96},
            "domain": "time",
        },
        {
            "id": "rolling",
            "index": 6,
            "name": "Rolling Stability",
            "shortTag": "Window mean over time",
            "color": "#3953a3",
            "tint": "rgba(237, 241, 251, 0.82)",
            "border": "#758bd0",
            "asks": "Does the match hold steady all the way through, or only during one lucky window?",
            "method": "Slides a fixed window along both series and averages the component scores at every stop (green ≥ 0.70, amber 0.45–0.70, coral < 0.45).",
            "action": "Scrub the time slider to see the vertical scanner slice through all layers at the exact window where similarity rises or breaks.",
            "camera": {"yaw": -0.62, "pitch": 0.42},
            "domain": "time",
        },
    ]

    return {"cases": cases, "layers": layers}


def explorer_3d_css() -> str:
    return """
    /* Interactive 3D Decomposition Explorer (TimeInfra surface + EchoTime palette) */
    .x3d-cases, .x3d-shell {
      --ink: #181e3b;
      --dim: #505d76;
      --line: #dce1ef;
      --sun-500: #FFC83D;
      --sun-100: #FFF4C2;
      --blue-600: #2554cc;
      --blue-700: #1e46b0;
      --wash: #edf1fb;
      --mono: ui-monospace, SFMono-Regular, Consolas, Menlo, monospace;
      font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
      box-sizing: border-box;
    }
    .x3d-cases *, .x3d-shell * { box-sizing: border-box; }
    .x3d-cases {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }
    .x3d-case-btn {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 9px 14px;
      border-radius: 11px;
      border: 1px solid #d5dceb;
      background: #ffffff;
      color: var(--ink);
      font: 580 14px/1.25 'Inter', system-ui, sans-serif;
      cursor: pointer;
      transition: border-color 0.16s ease, background-color 0.16s ease, box-shadow 0.16s ease;
    }
    .x3d-case-btn:hover {
      border-color: #c98600;
      background: #fffdf4;
    }
    .x3d-case-btn[aria-pressed='true'] {
      background: var(--ink);
      color: #ffffff;
      border-color: var(--ink);
      box-shadow: 0 4px 12px rgba(24, 30, 59, 0.16);
    }
    .x3d-case-dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: var(--sun-500);
      flex-shrink: 0;
    }
    .x3d-shell {
      display: grid;
      grid-template-columns: minmax(0, 1.58fr) minmax(320px, 1fr);
      border: 1px solid var(--line);
      border-radius: 18px;
      background: #ffffff;
      overflow: hidden;
      box-shadow: 0 8px 28px rgba(24, 30, 59, 0.06);
    }
    .x3d-stage-col {
      display: flex;
      flex-direction: column;
      min-width: 0;
      background:
        radial-gradient(circle at 18% 12%, rgba(255, 200, 61, 0.10), transparent 36%),
        radial-gradient(circle at 88% 88%, rgba(47, 107, 255, 0.07), transparent 40%),
        linear-gradient(180deg, #ffffff 0%, #f7f9fe 100%);
    }
    .x3d-stage-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px 14px;
      padding: 13px 16px;
      border-bottom: 1px solid #e6eaf4;
      background: rgba(255, 255, 255, 0.85);
      backdrop-filter: blur(8px);
    }
    .x3d-legend {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      color: var(--ink);
    }
    .x3d-key {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .x3d-swatch {
      width: 11px;
      height: 4px;
      border-radius: 99px;
      display: inline-block;
    }
    .x3d-swatch.a { background: #d49200; }
    .x3d-swatch.b { background: #2563eb; }
    .x3d-swatch.scan { width: 8px; height: 8px; border-radius: 2px; background: rgba(255, 200, 61, 0.55); border: 1px solid #b47600; }
    .x3d-hint {
      font-size: 12px;
      font-weight: 500;
      color: var(--dim);
    }
    .x3d-cam-group {
      display: inline-flex;
      align-items: center;
      gap: 2px;
      background: #e9edf7;
      border-radius: 10px;
      padding: 3px;
      flex-wrap: wrap;
    }
    .x3d-cam-btn {
      border: 0;
      background: transparent;
      color: var(--dim);
      font: 600 12px/1.2 'Inter', system-ui, sans-serif;
      padding: 6px 10px;
      border-radius: 7px;
      cursor: pointer;
    }
    .x3d-cam-btn:hover { color: var(--ink); }
    .x3d-cam-btn[aria-pressed='true'] {
      background: #ffffff;
      color: var(--ink);
      box-shadow: 0 1px 3px rgba(24, 30, 59, 0.14);
    }
    .x3d-canvas-wrap {
      position: relative;
      flex: 1 1 auto;
      min-height: 560px;
      width: 100%;
      touch-action: none;
      user-select: none;
    }
    #x3d-canvas {
      display: block;
      width: 100%;
      height: 100%;
      cursor: grab;
    }
    #x3d-canvas.dragging { cursor: grabbing; }
    #x3d-canvas.hovering-layer { cursor: pointer; }
    .x3d-axis-note {
      position: absolute;
      left: 14px;
      right: 88px;
      width: fit-content;
      bottom: 10px;
      font: 600 11px/1.3 'JetBrains Mono', monospace;
      color: #64708a;
      background: rgba(255, 255, 255, 0.86);
      border: 1px solid #e1e6f2;
      border-radius: 8px;
      padding: 4px 9px;
      pointer-events: none;
    }
    .x3d-zoom-pad {
      position: absolute;
      right: 14px;
      bottom: 10px;
      display: flex;
      gap: 4px;
    }
    .x3d-zoom-btn {
      width: 30px;
      height: 30px;
      border-radius: 8px;
      border: 1px solid #d5dceb;
      background: rgba(255, 255, 255, 0.92);
      color: var(--ink);
      font: 700 15px/1 'Inter', sans-serif;
      cursor: pointer;
      display: grid;
      place-items: center;
    }
    .x3d-zoom-btn:hover { border-color: var(--ink); background: #ffffff; }
    .x3d-controls {
      display: grid;
      grid-template-columns: auto minmax(150px, 1fr) minmax(130px, 0.8fr);
      align-items: center;
      gap: 12px 18px;
      padding: 13px 16px;
      border-top: 1px solid #e6eaf4;
      background: #ffffff;
    }
    .x3d-play-row {
      display: flex;
      gap: 6px;
    }
    .x3d-action-btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 13px;
      border-radius: 9px;
      border: 1px solid #ccd4e8;
      background: #f4f6fc;
      color: var(--ink);
      font: 620 13px/1.2 'Inter', system-ui, sans-serif;
      cursor: pointer;
      white-space: nowrap;
    }
    .x3d-action-btn:hover { background: #e8eefb; border-color: #9fb0db; }
    .x3d-action-btn.tour {
      background: var(--sun-100);
      border-color: rgba(201, 134, 0, 0.45);
      color: #6b4400;
    }
    .x3d-action-btn.tour[aria-pressed='true'],
    .x3d-action-btn[aria-pressed='true'] {
      background: var(--ink);
      border-color: var(--ink);
      color: #ffffff;
    }
    .x3d-slider-field {
      display: grid;
      gap: 4px;
      min-width: 0;
    }
    .x3d-slider-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;
      font-weight: 600;
      color: var(--dim);
      gap: 8px;
    }
    .x3d-slider-head output {
      font-family: 'JetBrains Mono', monospace;
      color: var(--ink);
      font-size: 11.5px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .x3d-slider-field input[type='range'] {
      width: 100%;
      padding: 0;
      margin: 0;
      border: 0;
      background: transparent;
      accent-color: #d49200;
      cursor: pointer;
    }
    .x3d-inspector {
      display: flex;
      flex-direction: column;
      gap: 14px;
      padding: 18px 20px;
      border-left: 1px solid #e6eaf4;
      background: #fbfcff;
      min-width: 0;
    }
    .x3d-case-head {
      display: grid;
      gap: 6px;
    }
    .x3d-badge {
      display: inline-flex;
      align-items: center;
      width: fit-content;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 700;
      letter-spacing: 0.01em;
    }
    .x3d-badge.warn { background: #fff4c2; color: #7c4d00; border: 1px solid #f0cf65; }
    .x3d-badge.good { background: #e3f5ef; color: #0f624d; border: 1px solid #a7dfc9; }
    .x3d-badge.cool { background: #edf1fb; color: #2b448f; border: 1px solid #c5d1ef; }
    .x3d-case-head h3 {
      font-size: 18px;
      letter-spacing: -0.025em;
      line-height: 1.25;
      color: var(--ink);
    }
    .x3d-source {
      font-size: 12px;
      color: var(--dim);
    }
    .x3d-hook {
      font-size: 13.5px;
      line-height: 1.5;
      color: #36435e;
      margin: 2px 0 0;
    }
    .x3d-contrast-strip {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .x3d-kpi {
      border: 1px solid #dfe4f1;
      border-radius: 11px;
      background: #ffffff;
      padding: 9px 11px;
    }
    .x3d-kpi span {
      display: block;
      font-size: 11px;
      font-weight: 600;
      color: var(--dim);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .x3d-kpi strong {
      display: block;
      font-size: 20px;
      font-weight: 760;
      letter-spacing: -0.03em;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
      line-height: 1.2;
      margin-top: 2px;
    }
    .x3d-kpi.highlight {
      background: #fffdf3;
      border-color: #f0cf65;
    }
    .x3d-layers-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;
      font-weight: 700;
      color: var(--dim);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .x3d-all-btn {
      border: 0;
      background: none;
      color: var(--blue-700);
      font: 620 12px/1 'Inter', sans-serif;
      cursor: pointer;
      padding: 3px 6px;
      border-radius: 6px;
    }
    .x3d-all-btn:hover { background: var(--wash); }
    .x3d-layer-list {
      display: grid;
      gap: 6px;
    }
    .x3d-layer-row {
      display: grid;
      grid-template-columns: 10px minmax(0, 1fr) auto;
      grid-template-rows: auto auto;
      gap: 3px 9px;
      align-items: center;
      width: 100%;
      text-align: left;
      padding: 8px 10px;
      border-radius: 10px;
      border: 1px solid #e3e7f3;
      background: #ffffff;
      cursor: pointer;
      font-family: inherit;
      transition: border-color 0.14s ease, background-color 0.14s ease, transform 0.14s ease;
    }
    .x3d-layer-row:hover {
      border-color: var(--layer-color);
      background: #fcfdff;
    }
    .x3d-layer-row[aria-pressed='true'] {
      border-color: var(--layer-color);
      background: #ffffff;
      box-shadow: inset 3px 0 0 var(--layer-color), 0 3px 10px rgba(24, 30, 59, 0.06);
    }
    .x3d-ldot {
      width: 9px;
      height: 9px;
      border-radius: 999px;
      background: var(--layer-color);
      grid-row: 1 / 3;
    }
    .x3d-lname {
      font-size: 13px;
      font-weight: 660;
      color: var(--ink);
      display: flex;
      align-items: baseline;
      gap: 6px;
      min-width: 0;
    }
    .x3d-lname small {
      font-size: 11px;
      font-weight: 500;
      color: var(--dim);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .x3d-lscore {
      font: 700 13px/1 'JetBrains Mono', monospace;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
    }
    .x3d-lbar {
      grid-column: 2 / 4;
      height: 5px;
      border-radius: 999px;
      background: #eceff7;
      overflow: hidden;
    }
    .x3d-lbar > i {
      display: block;
      height: 100%;
      border-radius: 999px;
      background: var(--layer-color);
      transition: width 0.28s ease;
    }
    .x3d-detail-card {
      border: 1px solid #dfe4f1;
      border-left: 3px solid var(--sun-500);
      border-radius: 12px;
      background: #ffffff;
      padding: 12px 14px;
      display: grid;
      gap: 7px;
      font-size: 13px;
      line-height: 1.48;
      color: #36435e;
    }
    .x3d-detail-card h4 {
      margin: 0;
      font-size: 14px;
      font-weight: 700;
      color: var(--ink);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .x3d-detail-card p { margin: 0; color: #36435e; }
    .x3d-detail-card strong { color: var(--ink); font-weight: 650; }
    .x3d-readout {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 6px;
      padding: 8px 10px;
      border-radius: 10px;
      background: #f1f4fb;
      font-size: 11.5px;
    }
    .x3d-readout span { display: block; color: var(--dim); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .x3d-readout b { display: block; color: var(--ink); font-family: 'JetBrains Mono', monospace; font-size: 12px; font-variant-numeric: tabular-nums; }
    .x3d-foot-links {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px 14px;
      padding-top: 4px;
      font-size: 13px;
      font-weight: 600;
    }
    .x3d-code-details {
      border: 1px solid #dfe4f1;
      border-radius: 10px;
      background: #ffffff;
      padding: 7px 11px;
    }
    .x3d-code-details summary {
      cursor: pointer;
      list-style: none;
      font-size: 12.5px;
      font-weight: 620;
      color: var(--blue-700);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .x3d-code-details summary::-webkit-details-marker { display: none; }
    .x3d-code-details summary::after { content: '+'; font-size: 16px; }
    .x3d-code-details[open] summary::after { content: '−'; }
    .x3d-code-wrap {
      margin-top: 8px;
      position: relative;
    }
    .x3d-code-wrap pre {
      font-family: var(--mono);
      font-size: 11.5px;
      padding: 12px 58px 12px 12px;
      line-height: 1.5;
      margin: 0;
      border-radius: 8px;
      border: 1px solid #dfe4f1;
      border-left: 3px solid var(--sun-500);
      background: #f4f6fb;
      color: var(--ink);
      overflow-x: auto;
      white-space: pre;
    }
    .x3d-copy-btn {
      position: absolute;
      top: 6px;
      right: 6px;
      border: 1px solid #cfd6e8;
      background: #ffffff;
      color: var(--ink);
      font: 600 11px/1 'Inter', sans-serif;
      padding: 5px 8px;
      border-radius: 6px;
      cursor: pointer;
    }
    .x3d-copy-btn:hover { background: var(--wash); border-color: var(--blue-600); }
    @media (max-width: 1080px) {
      .x3d-shell { grid-template-columns: 1fr; }
      .x3d-inspector { border-left: 0; border-top: 1px solid #e6eaf4; }
      .x3d-canvas-wrap { min-height: 440px; }
    }
    @media (max-width: 680px) {
      .x3d-controls { grid-template-columns: 1fr; gap: 10px; }
      .x3d-canvas-wrap { min-height: 360px; }
      .x3d-readout { grid-template-columns: 1fr; }
    }
    """


def explorer_3d_html() -> str:
    payload = build_explorer_payload()
    cases = payload["cases"]
    layers = payload["layers"]
    first = cases[0]
    case_buttons = "".join(
        f"<button type='button' class='x3d-case-btn' data-case='{c['id']}' aria-pressed='{'true' if i == 0 else 'false'}'>"
        f"<span class='x3d-case-dot'></span>{c['shortTitle']}</button>"
        for i, c in enumerate(cases)
    )
    layer_rows = "".join(
        f"<button type='button' class='x3d-layer-row' data-layer='{ly['id']}' style='--layer-color:{ly['color']}' aria-pressed='false'>"
        f"<span class='x3d-ldot'></span>"
        f"<span class='x3d-lname'>{ly['index']}. {ly['name']} <small>{ly['shortTag']}</small></span>"
        f"<span class='x3d-lscore' data-score-for='{ly['id']}'>{first['scores'][ly['id']]:.2f}</span>"
        f"<span class='x3d-lbar'><i data-bar-for='{ly['id']}' style='width:{first['scores'][ly['id']]*100:.1f}%'></i></span>"
        f"</button>"
        for ly in layers
    )
    return f"""
    <div class='x3d-cases' role='group' aria-label='Choose a real-data EchoTime case'>
      {case_buttons}
    </div>
    <div class='x3d-shell' id='x3d-root'>
      <div class='x3d-stage-col'>
        <div class='x3d-stage-bar'>
          <div class='x3d-legend'>
            <span class='x3d-key'><span class='x3d-swatch a'></span><span id='x3d-leg-a'>{first['leftName']}</span></span>
            <span class='x3d-key'><span class='x3d-swatch b'></span><span id='x3d-leg-b'>{first['rightName']}</span></span>
            <span class='x3d-key'><span class='x3d-swatch scan'></span><span>Time slice</span></span>
            <span class='x3d-hint'>Drag to rotate · Click any layer</span>
          </div>
          <div class='x3d-cam-group' role='group' aria-label='3D camera angle'>
            <button type='button' class='x3d-cam-btn' data-view='iso' aria-pressed='true'>3D</button>
            <button type='button' class='x3d-cam-btn' data-view='front' aria-pressed='false'>Front</button>
            <button type='button' class='x3d-cam-btn' data-view='side' aria-pressed='false'>Side</button>
            <button type='button' class='x3d-cam-btn' data-view='top' aria-pressed='false'>Top</button>
            <button type='button' class='x3d-cam-btn' data-view='reset' aria-pressed='false'>Reset</button>
          </div>
        </div>
        <div class='x3d-canvas-wrap'>
          <canvas id='x3d-canvas' role='img' aria-label='Interactive 3D exploded stack of six EchoTime similarity decomposition layers: raw shape, slow trend, rhythm spectrum, local changes, elastic DTW alignment, and rolling stability.'></canvas>
          <div class='x3d-axis-note' id='x3d-axis-note'>X: Time · Y: Signal · Z: 6 Decomposition Slices</div>
          <div class='x3d-zoom-pad' aria-label='Zoom controls'>
            <button type='button' class='x3d-zoom-btn' id='x3d-zoom-in' aria-label='Zoom in'>+</button>
            <button type='button' class='x3d-zoom-btn' id='x3d-zoom-out' aria-label='Zoom out'>−</button>
          </div>
        </div>
        <div class='x3d-controls'>
          <div class='x3d-play-row'>
            <button type='button' class='x3d-action-btn tour' id='x3d-tour' aria-pressed='false'>Guided tour</button>
            <button type='button' class='x3d-action-btn' id='x3d-play' aria-pressed='false'>Play scan</button>
          </div>
          <div class='x3d-slider-field'>
            <div class='x3d-slider-head'>
              <label for='x3d-time'>Scan time window</label>
              <output id='x3d-time-out' for='x3d-time'>{first['labels'][len(first['labels'])//2]}</output>
            </div>
            <input id='x3d-time' type='range' min='0' max='{len(first['labels'])-1}' value='{len(first['labels'])//2}' step='1'>
          </div>
          <div class='x3d-slider-field'>
            <div class='x3d-slider-head'>
              <label for='x3d-explode'>Explode layers</label>
              <output id='x3d-explode-out' for='x3d-explode'>82%</output>
            </div>
            <input id='x3d-explode' type='range' min='0' max='100' value='82' step='1'>
          </div>
        </div>
      </div>

      <aside class='x3d-inspector' aria-live='polite'>
        <div class='x3d-case-head'>
          <span class='x3d-badge {escape(first['badgeTone'])}' id='x3d-badge'>{escape(first['badge'])}</span>
          <h3 id='x3d-title'>{escape(first['title'])}</h3>
          <span class='x3d-source' id='x3d-source'>{escape(first['sourceLabel'])}</span>
          <p class='x3d-hook' id='x3d-hook'>{escape(first['hook'])}</p>
        </div>

        <div class='x3d-contrast-strip'>
          <div class='x3d-kpi'>
            <span>Pearson r (1 score)</span>
            <strong id='x3d-pearson'>{first['refs']['pearson']:.2f}</strong>
          </div>
          <div class='x3d-kpi highlight'>
            <span>EchoTime 5-lens mean</span>
            <strong id='x3d-mean'>{first['componentMean']:.2f}</strong>
          </div>
        </div>

        <div class='x3d-layers-head'>
          <span>Click a layer to isolate in 3D</span>
          <button type='button' class='x3d-all-btn' id='x3d-show-all'>Show all 6</button>
        </div>
        <div class='x3d-layer-list' role='group' aria-label='Decomposition layers'>
          {layer_rows}
        </div>

        <div class='x3d-detail-card' id='x3d-detail'>
          <h4><span id='x3d-detail-title'>All 6 layers · Exploded overview</span><span id='x3d-detail-score' style='font-family:JetBrains Mono,monospace;font-size:12px;'></span></h4>
          <p id='x3d-detail-asks'><strong>How to read this stack:</strong> EchoTime opens a single similarity score into six slices. Drag the 3D cube to orbit, drag <em>Explode layers</em> to collapse or separate slices, or click any row above to inspect one component.</p>
          <p id='x3d-detail-case'><strong>In this case:</strong> {escape(first['interpretation'])}</p>
          <p id='x3d-detail-action'><strong>Tip for beginners:</strong> Press <em>Guided tour</em> to walk through layers 1 to 6 step by step.</p>
        </div>

        <div class='x3d-readout' aria-label='Active timestamp readout'>
          <div><span id='x3d-ro-la'>{first['leftName']}</span><b id='x3d-ro-va'>—</b></div>
          <div><span id='x3d-ro-lb'>{first['rightName']}</span><b id='x3d-ro-vb'>—</b></div>
          <div><span>Rolling mean</span><b id='x3d-ro-vr'>—</b></div>
        </div>

        <details class='x3d-code-details'>
          <summary>Reproduce this exact case in Python</summary>
          <div class='x3d-code-wrap'>
            <button type='button' class='x3d-copy-btn' id='x3d-copy'>Copy</button>
            <pre><code id='x3d-code'>{escape(first['python'])}</code></pre>
          </div>
        </details>

        <div class='x3d-foot-links'>
          <a id='x3d-report-link' href='{first['reportHref']}'>Read full case story →</a>
          <a id='x3d-play-link' href='{first['playgroundHref']}'>Open 2D playground →</a>
        </div>
      </aside>
    </div>
    <noscript><p class='note-box warn' style='margin-top:12px'>Enable JavaScript to rotate and scrub the 3D decomposition stack. Static reports and plots remain available in the case cards and <a href='guide/tutorials.html'>tutorials</a>.</p></noscript>
    """


def explorer_3d_data_json() -> str:
    return json.dumps(build_explorer_payload(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def explorer_3d_js() -> str:
    return f"""(() => {{
  const dataNode = document.getElementById('x3d-data');
  const canvas = document.getElementById('x3d-canvas');
  if (!canvas || (!window.echoExplorerData && !dataNode)) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const DATA = window.echoExplorerData || JSON.parse(dataNode.textContent);
  const CASES = DATA.cases;
  const LAYERS = DATA.layers;
  const reducedPref = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reducedMotion = reducedPref.matches;
  let motionPaused = reducedMotion;
  try {{ if (localStorage.getItem('echo-pause') === '1') motionPaused = true; }} catch {{}}

  const VIEWS = {{
    iso:   {{ yaw: -0.46, pitch: 0.34 }},
    front: {{ yaw: -0.02, pitch: 0.08 }},
    side:  {{ yaw: -1.16, pitch: 0.28 }},
    top:   {{ yaw: -0.06, pitch: 1.18 }},
  }};

  const state = {{
    caseIdx: 0,
    activeLayer: null,
    hoverLayer: null,
    yaw: VIEWS.iso.yaw,
    pitch: VIEWS.iso.pitch,
    targetYaw: VIEWS.iso.yaw,
    targetPitch: VIEWS.iso.pitch,
    zoom: 1.0,
    targetZoom: 1.0,
    explode: 0.82,
    targetExplode: 0.82,
    tIdx: Math.floor(CASES[0].labels.length / 2),
    tFloat: Math.floor(CASES[0].labels.length / 2),
    playing: false,
    touring: false,
    tourStep: 0,
    tourTimer: 0,
    dragging: false,
    dragMoved: false,
    dragDist: 0,
    userMoved: false,
    lastX: 0,
    lastY: 0,
    hitPolys: [],
    alphas: LAYERS.map(() => 1.0),
    w: 760,
    h: 520,
    dpr: 1,
    lastTs: 0,
    idleTime: 0,
    inView: true,
  }};

  const $ = (id) => document.getElementById(id);
  const caseBtns = Array.from(document.querySelectorAll('.x3d-case-btn'));
  const layerBtns = Array.from(document.querySelectorAll('.x3d-layer-row'));
  const camBtns = Array.from(document.querySelectorAll('.x3d-cam-btn'));
  const timeInput = $('x3d-time');
  const timeOut = $('x3d-time-out');
  const explodeInput = $('x3d-explode');
  const explodeOut = $('x3d-explode-out');
  const playBtn = $('x3d-play');
  const tourBtn = $('x3d-tour');
  const copyBtn = $('x3d-copy');

  function currentCase() {{ return CASES[state.caseIdx]; }}

  function fmtVal(v, unit) {{
    if (Math.abs(v) >= 1e6) return (v / 1e6).toFixed(2) + 'M';
    if (Math.abs(v) >= 1e4) return (v / 1e3).toFixed(1) + 'k';
    return (Number.isInteger(v) ? String(v) : v.toFixed(1)) + (unit && unit.length <= 4 ? ' ' + unit : '');
  }}

  function setPressedCam(viewName) {{
    camBtns.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === viewName)));
  }}

  function updateReadout() {{
    const c = currentCase();
    const n = c.labels.length;
    const idx = Math.max(0, Math.min(n - 1, Math.round(state.tFloat)));
    state.tIdx = idx;
    timeInput.value = String(idx);
    timeOut.textContent = c.labels[idx] || ('t=' + idx);
    $('x3d-ro-va').textContent = fmtVal(c.rawA[idx], c.unitA);
    $('x3d-ro-vb').textContent = fmtVal(c.rawB[idx], c.unitB);
    $('x3d-ro-vr').textContent = (c.rolling[idx] ?? 0).toFixed(2);
  }}

  function updateInspector() {{
    const c = currentCase();
    const detail = $('x3d-detail');
    if (!state.activeLayer) {{
      detail.style.borderLeftColor = '#FFC83D';
      $('x3d-detail-title').textContent = 'All 6 layers · Exploded overview';
      $('x3d-detail-score').textContent = 'mean ' + c.componentMean.toFixed(2);
      $('x3d-detail-asks').innerHTML = '<strong>How to read this stack:</strong> EchoTime opens a single similarity score into six slices. Drag the 3D view to orbit, slide <em>Explode layers</em> to collapse or separate slices, or click any row above.';
      $('x3d-detail-case').innerHTML = '<strong>EchoTime verdict:</strong> ' + escapeHtml(c.interpretation);
      $('x3d-detail-action').innerHTML = '<strong>New to this?</strong> Click <em>Guided tour</em> to walk through layers 1 to 6 one by one, or press <em>Play scan</em> to sweep the window slice.';
      $('x3d-axis-note').textContent = 'X: Time (or Frequency on #3) · Y: Signal · Z: 6 Decomposition Slices';
      return;
    }}
    const ly = LAYERS.find(item => item.id === state.activeLayer);
    if (!ly) return;
    const sc = c.scores[ly.id];
    detail.style.borderLeftColor = ly.color;
    $('x3d-detail-title').textContent = ly.index + '. ' + ly.name;
    $('x3d-detail-score').textContent = (ly.id === 'rolling' ? 'avg ' : 'score ') + sc.toFixed(2);
    $('x3d-detail-asks').innerHTML = '<strong>What it asks:</strong> ' + escapeHtml(ly.asks);
    $('x3d-detail-case').innerHTML = '<strong>In this case:</strong> ' + escapeHtml(c.layerNotes[ly.id] || ly.method);
    $('x3d-detail-action').innerHTML = '<strong>How it works &amp; what to do:</strong> ' + escapeHtml(ly.method + ' ' + ly.action);
    $('x3d-axis-note').textContent = ly.domain === 'freq'
      ? 'X: Frequency (slow cycles → fast) · Y: Normalized power · Z: Focused layer #3'
      : 'X: Time (' + c.labels[0] + ' → ' + c.labels[c.labels.length - 1] + ') · Y: Signal · Z: Focused layer #' + ly.index;
  }}

  function escapeHtml(s) {{
    return String(s).replace(/[&<>"']/g, ch => ({{ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }}[ch]));
  }}

  function selectCase(id) {{
    const idx = CASES.findIndex(c => c.id === id);
    if (idx < 0) return;
    state.caseIdx = idx;
    const c = currentCase();
    caseBtns.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.case === id)));
    const badge = $('x3d-badge');
    badge.className = 'x3d-badge ' + c.badgeTone;
    badge.textContent = c.badge;
    $('x3d-title').textContent = c.title;
    $('x3d-source').textContent = c.sourceLabel;
    $('x3d-hook').textContent = c.hook;
    $('x3d-pearson').textContent = c.refs.pearson.toFixed(2);
    $('x3d-mean').textContent = c.componentMean.toFixed(2);
    $('x3d-leg-a').textContent = c.leftName;
    $('x3d-leg-b').textContent = c.rightName;
    $('x3d-ro-la').textContent = c.leftName;
    $('x3d-ro-lb').textContent = c.rightName;
    $('x3d-code').textContent = c.python;
    $('x3d-report-link').setAttribute('href', c.reportHref);
    $('x3d-play-link').setAttribute('href', c.playgroundHref);
    LAYERS.forEach(ly => {{
      const sc = c.scores[ly.id];
      const sEl = document.querySelector('[data-score-for="' + ly.id + '"]');
      const bEl = document.querySelector('[data-bar-for="' + ly.id + '"]');
      if (sEl) sEl.textContent = sc.toFixed(2);
      if (bEl) bEl.style.width = Math.max(2, sc * 100).toFixed(1) + '%';
    }});
    timeInput.max = String(c.labels.length - 1);
    state.tFloat = Math.floor(c.labels.length * 0.45);
    updateReadout();
    updateInspector();
  }}

  function selectLayer(layerId, moveCamera = true) {{
    state.activeLayer = layerId || null;
    layerBtns.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.layer === state.activeLayer)));
    if (moveCamera) {{
      if (state.activeLayer) {{
        const ly = LAYERS.find(item => item.id === state.activeLayer);
        if (ly && ly.camera) {{
          state.targetYaw = ly.camera.yaw;
          state.targetPitch = ly.camera.pitch;
          state.targetExplode = Math.max(state.targetExplode, 0.72);
          explodeInput.value = String(Math.round(state.targetExplode * 100));
          explodeOut.textContent = explodeInput.value + '%';
          setPressedCam('');
        }}
      }} else {{
        state.targetYaw = VIEWS.iso.yaw;
        state.targetPitch = VIEWS.iso.pitch;
        setPressedCam('iso');
      }}
    }}
    updateInspector();
  }}

  function stopTour() {{
    if (!state.touring) return;
    state.touring = false;
    tourBtn.setAttribute('aria-pressed', 'false');
    tourBtn.textContent = 'Guided tour';
  }}

  function stopPlay() {{
    if (!state.playing) return;
    state.playing = false;
    playBtn.setAttribute('aria-pressed', 'false');
    playBtn.textContent = 'Play scan';
  }}

  // Expose lightweight helper so homepage search / case cards can jump straight to a case or layer
  window.echoTime3D = {{
    selectCase(id) {{ stopTour(); selectCase(id); }},
    selectLayer(id) {{ stopTour(); selectLayer(id, true); }},
  }};

  caseBtns.forEach(b => b.addEventListener('click', () => {{
    stopTour();
    selectCase(b.dataset.case);
  }}));

  layerBtns.forEach(b => b.addEventListener('click', () => {{
    stopTour();
    const id = b.dataset.layer;
    selectLayer(state.activeLayer === id ? null : id, true);
  }}));

  $('x3d-show-all').addEventListener('click', () => {{
    stopTour();
    selectLayer(null, true);
  }});

  camBtns.forEach(b => b.addEventListener('click', () => {{
    stopTour();
    const v = b.dataset.view;
    if (v === 'reset') {{
      state.userMoved = false;
      state.idleTime = 0;
      state.targetYaw = VIEWS.iso.yaw;
      state.targetPitch = VIEWS.iso.pitch;
      state.targetZoom = 1.0;
      state.targetExplode = 0.82;
      explodeInput.value = '82';
      explodeOut.textContent = '82%';
      selectLayer(null, false);
      setPressedCam('iso');
      return;
    }}
    if (VIEWS[v]) {{
      state.targetYaw = VIEWS[v].yaw;
      state.targetPitch = VIEWS[v].pitch;
      setPressedCam(v);
    }}
  }}));

  $('x3d-zoom-in').addEventListener('click', () => {{ state.targetZoom = Math.min(1.42, state.targetZoom + 0.14); }});
  $('x3d-zoom-out').addEventListener('click', () => {{ state.targetZoom = Math.max(0.72, state.targetZoom - 0.14); }});

  timeInput.addEventListener('input', () => {{
    stopPlay();
    state.tFloat = Number(timeInput.value);
    updateReadout();
  }});

  explodeInput.addEventListener('input', () => {{
    const v = Number(explodeInput.value);
    state.targetExplode = v / 100;
    explodeOut.textContent = v + '%';
  }});

  playBtn.addEventListener('click', () => {{
    state.playing = !state.playing;
    playBtn.setAttribute('aria-pressed', String(state.playing));
    playBtn.textContent = state.playing ? 'Pause scan' : 'Play scan';
  }});

  tourBtn.addEventListener('click', () => {{
    if (state.touring) {{
      stopTour();
      return;
    }}
    state.touring = true;
    state.tourStep = 0;
    state.tourTimer = 0;
    tourBtn.setAttribute('aria-pressed', 'true');
    tourBtn.textContent = 'Stop tour (1/6)';
    selectLayer(LAYERS[0].id, true);
  }});

  copyBtn.addEventListener('click', async () => {{
    try {{
      await navigator.clipboard.writeText(currentCase().python);
      copyBtn.textContent = 'Copied!';
      setTimeout(() => {{ copyBtn.textContent = 'Copy'; }}, 1400);
    }} catch {{
      copyBtn.textContent = 'Select text';
      setTimeout(() => {{ copyBtn.textContent = 'Copy'; }}, 1400);
    }}
  }});

  // Pointer orbit + click-picking
  function currentDrift() {{
    return (!state.activeLayer && !state.dragging && !state.userMoved && !motionPaused)
      ? Math.sin(state.idleTime * 0.42) * 0.028 : 0;
  }}

  function setMotionPaused(nextPaused) {{
    if (nextPaused && !motionPaused) {{
      const drift = currentDrift();
      state.yaw += drift;
      state.targetYaw += drift;
      state.idleTime = 0;
      stopPlay();
      stopTour();
    }}
    motionPaused = Boolean(nextPaused);
  }}
  window.addEventListener('echotime-motion', (e) => {{
    const active = Boolean(e.detail && e.detail.active);
    setMotionPaused(reducedMotion || !active);
  }});
  if (reducedPref.addEventListener) {{
    reducedPref.addEventListener('change', () => {{
      reducedMotion = reducedPref.matches;
      let savedPaused = false;
      try {{ savedPaused = localStorage.getItem('echo-pause') === '1'; }} catch {{}}
      setMotionPaused(reducedMotion || savedPaused);
    }});
  }}

  function pointInQuad(px, py, quad) {{
    let sign = 0;
    for (let i = 0; i < 4; i++) {{
      const a = quad[i];
      const b = quad[(i + 1) % 4];
      const cross = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
      if (Math.abs(cross) < 1e-4) continue;
      const s = cross > 0 ? 1 : -1;
      if (sign === 0) sign = s;
      else if (sign !== s) return false;
    }}
    return true;
  }}

  function pickLayer(mx, my) {{
    for (let i = state.hitPolys.length - 1; i >= 0; i--) {{
      const item = state.hitPolys[i];
      if (pointInQuad(mx, my, item.quad)) return item.id;
    }}
    return null;
  }}

  canvas.addEventListener('pointerdown', (e) => {{
    if (typeof canvas.setPointerCapture === 'function') canvas.setPointerCapture(e.pointerId);
    const drift = currentDrift();
    state.yaw += drift;
    state.targetYaw = state.yaw;
    state.targetPitch = state.pitch;
    state.idleTime = 0;
    state.dragging = true;
    state.dragMoved = false;
    state.dragDist = 0;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
    canvas.classList.add('dragging');
  }});

  canvas.addEventListener('pointermove', (e) => {{
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (state.dragging) {{
      const rawDx = e.clientX - state.lastX;
      const rawDy = e.clientY - state.lastY;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      state.dragDist += Math.hypot(rawDx, rawDy);
      if (state.dragDist > 5) {{
        state.dragMoved = true;
        state.userMoved = true;
        stopTour();
        setPressedCam('');
      }}
      const dx = Math.max(-50, Math.min(50, rawDx));
      const dy = Math.max(-50, Math.min(50, rawDy));
      // Right-handed projection: decreasing yaw swings the front face (+z) to the right (+x).
      state.targetYaw = Math.max(-1.45, Math.min(1.45, state.targetYaw - dx * 0.0036));
      state.targetPitch = Math.max(0.05, Math.min(1.38, state.targetPitch + dy * 0.0032));
      return;
    }}
    const hit = pickLayer(mx, my);
    state.hoverLayer = hit;
    canvas.classList.toggle('hovering-layer', Boolean(hit));
  }});

  canvas.addEventListener('pointerup', (e) => {{
    if (!state.dragging) return;
    state.dragging = false;
    canvas.classList.remove('dragging');
    if (!state.dragMoved) {{
      const rect = canvas.getBoundingClientRect();
      const hit = pickLayer(e.clientX - rect.left, e.clientY - rect.top);
      if (hit) {{
        stopTour();
        selectLayer(state.activeLayer === hit ? null : hit, true);
      }}
    }}
  }});

  canvas.addEventListener('pointercancel', () => {{
    state.dragging = false;
    canvas.classList.remove('dragging');
  }});

  canvas.addEventListener('pointerleave', () => {{
    if (!state.dragging) {{
      state.hoverLayer = null;
      canvas.classList.remove('hovering-layer');
    }}
  }});

  canvas.addEventListener('wheel', (e) => {{
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    state.targetZoom = Math.max(0.72, Math.min(1.42, state.targetZoom - e.deltaY * 0.0012));
  }}, {{ passive: false }});

  function resize() {{
    const rect = canvas.parentElement.getBoundingClientRect();
    state.w = Math.max(300, rect.width);
    state.h = Math.max(320, rect.height);
    state.dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(state.w * state.dpr);
    canvas.height = Math.round(state.h * state.dpr);
    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
  }}
  let resizeRaf = 0;
  function scheduleResize() {{
    if (resizeRaf) return;
    resizeRaf = requestAnimationFrame(() => {{
      resizeRaf = 0;
      resize();
    }});
  }}
  window.addEventListener('resize', scheduleResize);
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(scheduleResize).observe(canvas.parentElement);
  resize();

  if (typeof IntersectionObserver !== 'undefined') {{
    new IntersectionObserver(entries => {{
      state.inView = entries[0].isIntersecting;
    }}, {{ threshold: 0.02 }}).observe(canvas);
  }}

  // 3D projection helpers (right-handed: X = time, Y = up/height, Z = slab depth)
  function makeCamera(yaw, pitch, zoom, w, h) {{
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const fov = Math.min(w * 0.98, h * 1.16) * zoom;
    const dist = 8.1;
    const cx = w * (w < 540 ? 0.54 : 0.60);
    const cyScr = h * 0.50;
    return function project(x, y, z) {{
      const rx = x * cy - z * sy;
      const rz = x * sy + z * cy;
      const ry = y * cp - rz * sp;
      const rz2 = y * sp + rz * cp;
      const k = fov / (dist - rz2);
      return [cx + rx * k, cyScr - ry * k, rz2];
    }};
  }}

  function poly(pts) {{
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
  }}

  function roundedRect(x, y, w, h, r) {{
    ctx.beginPath();
    if (typeof ctx.roundRect === 'function') {{
      ctx.roundRect(x, y, w, h, r);
      return;
    }}
    const rr = Math.min(r, w / 2, h / 2);
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }}

  function rollingColor(score) {{
    if (score >= 0.70) return '#0d9468';
    if (score >= 0.45) return '#d49200';
    return '#d14b3a';
  }}

  function drawLayer(ly, layerIdx, baseY, proj, c, alpha, isFocused, isHovered) {{
    const halfX = 2.02;
    const halfZ = 0.46;
    const amp = 0.23;
    const n = c.labels.length;
    const tFrac = state.tIdx / Math.max(n - 1, 1);
    const scanX = -halfX + 0.08 + tFrac * (2 * halfX - 0.16);

    const c0 = proj(-halfX, baseY, -halfZ);
    const c1 = proj( halfX, baseY, -halfZ);
    const c2 = proj( halfX, baseY,  halfZ);
    const c3 = proj(-halfX, baseY,  halfZ);
    state.hitPolys.push({{ id: ly.id, quad: [c0, c1, c2, c3] }});

    ctx.save();
    ctx.globalAlpha = alpha;

    // Soft floating drop shadow directly below slab
    const shOff = 0.07;
    poly([
      proj(-halfX, baseY - shOff, -halfZ),
      proj( halfX, baseY - shOff, -halfZ),
      proj( halfX, baseY - shOff,  halfZ),
      proj(-halfX, baseY - shOff,  halfZ),
    ]);
    ctx.fillStyle = isFocused ? 'rgba(24, 30, 59, 0.085)' : 'rgba(24, 30, 59, 0.038)';
    ctx.fill();

    // Translucent glass slab
    poly([c0, c1, c2, c3]);
    ctx.fillStyle = isFocused ? '#ffffff' : ly.tint;
    ctx.fill();
    ctx.lineWidth = isFocused ? 2.2 : (isHovered ? 1.7 : 1.05);
    ctx.strokeStyle = isFocused ? ly.color : (isHovered ? ly.color : ly.border);
    ctx.stroke();

    // Thin accent stripe along the front-left leading edge
    ctx.beginPath();
    ctx.moveTo(c3[0], c3[1]);
    ctx.lineTo(c2[0], c2[1]);
    ctx.lineWidth = isFocused ? 3.2 : 1.8;
    ctx.strokeStyle = ly.color;
    ctx.globalAlpha = alpha * (isFocused ? 0.95 : 0.55);
    ctx.stroke();
    ctx.globalAlpha = alpha;

    // Subtle interior grid lines
    ctx.strokeStyle = 'rgba(24, 30, 59, 0.065)';
    ctx.lineWidth = 0.8;
    for (let g = 1; g < 6; g++) {{
      const gx = -halfX + (g / 6) * 2 * halfX;
      const pA = proj(gx, baseY, -halfZ);
      const pB = proj(gx, baseY,  halfZ);
      ctx.beginPath();
      ctx.moveTo(pA[0], pA[1]);
      ctx.lineTo(pB[0], pB[1]);
      ctx.stroke();
    }}

    // Zero / center guideline
    const midA = proj(-halfX, baseY, 0);
    const midB = proj( halfX, baseY, 0);
    ctx.beginPath();
    ctx.setLineDash([4, 4]);
    ctx.moveTo(midA[0], midA[1]);
    ctx.lineTo(midB[0], midB[1]);
    ctx.strokeStyle = 'rgba(24, 30, 59, 0.14)';
    ctx.stroke();
    ctx.setLineDash([]);

    const xAt = (i, total) => -halfX + 0.08 + (i / Math.max(total - 1, 1)) * (2 * halfX - 0.16);
    const yLift = baseY + 0.16;

    if (ly.id === 'shape' || ly.id === 'trend') {{
      const arrA = ly.id === 'shape' ? c.shapeA : c.trendA;
      const arrB = ly.id === 'shape' ? c.shapeB : c.trendB;
      const zA = -0.17;
      const zB =  0.17;
      const ptsA = arrA.map((v, i) => proj(xAt(i, arrA.length), yLift + v * amp, zA));
      const ptsB = arrB.map((v, i) => proj(xAt(i, arrB.length), yLift + v * amp, zB));
      const baseA = arrA.map((_, i) => proj(xAt(i, arrA.length), baseY, zA));
      const baseB = arrB.map((_, i) => proj(xAt(i, arrB.length), baseY, zB));

      // Ghost raw trace on Trend layer so beginners see smoothing in action
      if (ly.id === 'trend') {{
        ctx.beginPath();
        c.shapeA.forEach((v, i) => {{
          const p = proj(xAt(i, c.shapeA.length), yLift + v * amp, zA);
          if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
        }});
        ctx.strokeStyle = 'rgba(212, 146, 0, 0.24)';
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.beginPath();
        c.shapeB.forEach((v, i) => {{
          const p = proj(xAt(i, c.shapeB.length), yLift + v * amp, zB);
          if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
        }});
        ctx.strokeStyle = 'rgba(37, 99, 235, 0.22)';
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }}

      // Subtle translucent curtains underneath each 3D ribbon
      ctx.beginPath();
      ptsA.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      for (let i = baseA.length - 1; i >= 0; i--) ctx.lineTo(baseA[i][0], baseA[i][1]);
      ctx.closePath();
      ctx.fillStyle = 'rgba(255, 200, 61, 0.17)';
      ctx.fill();

      ctx.beginPath();
      ptsB.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      for (let i = baseB.length - 1; i >= 0; i--) ctx.lineTo(baseB[i][0], baseB[i][1]);
      ctx.closePath();
      ctx.fillStyle = 'rgba(47, 107, 255, 0.14)';
      ctx.fill();

      // Delicate vertical comparison ticks on Shape layer so users see lock-step differences
      if (ly.id === 'shape') {{
        const tickStep = Math.max(2, Math.floor(arrA.length / 20));
        ctx.strokeStyle = 'rgba(24, 30, 59, 0.14)';
        ctx.lineWidth = 0.9;
        for (let i = 0; i < arrA.length; i += tickStep) {{
          ctx.beginPath();
          ctx.moveTo(ptsA[i][0], ptsA[i][1]);
          ctx.lineTo(ptsB[i][0], ptsB[i][1]);
          ctx.stroke();
        }}
      }}

      // Main curves (A gold, B blue)
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      ptsA.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      ctx.strokeStyle = '#d49200';
      ctx.lineWidth = ly.id === 'trend' ? 3.2 : 2.5;
      ctx.stroke();

      ctx.beginPath();
      ptsB.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      ctx.strokeStyle = '#2563eb';
      ctx.lineWidth = ly.id === 'trend' ? 3.2 : 2.5;
      ctx.stroke();

      // Active scanner beads
      const bi = Math.min(arrA.length - 1, state.tIdx);
      [ [ptsA[bi], '#d49200'], [ptsB[bi], '#2563eb'] ].forEach(([pt, col]) => {{
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], 4.6, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.lineWidth = 2.4;
        ctx.strokeStyle = col;
        ctx.stroke();
      }});
    }} else if (ly.id === 'spectral') {{
      const sA = c.specA;
      const sB = c.specB;
      const nb = sA.length;
      const bw = 0.042;
      for (let i = 0; i < nb; i++) {{
        const x = xAt(i, nb);
        const hA = Math.max(0.02, sA[i] * 0.42);
        const hB = Math.max(0.02, sB[i] * 0.42);
        // Back bar (Series A gold)
        poly([
          proj(x - bw, baseY, -0.16), proj(x + bw, baseY, -0.16),
          proj(x + bw, baseY + hA, -0.16), proj(x - bw, baseY + hA, -0.16),
        ]);
        ctx.fillStyle = i === c.specPeak ? 'rgba(212, 146, 0, 0.95)' : 'rgba(229, 168, 0, 0.66)';
        ctx.fill();
        // Front bar (Series B blue)
        poly([
          proj(x - bw, baseY, 0.16), proj(x + bw, baseY, 0.16),
          proj(x + bw, baseY + hB, 0.16), proj(x - bw, baseY + hB, 0.16),
        ]);
        ctx.fillStyle = i === c.specPeak ? 'rgba(37, 99, 235, 0.95)' : 'rgba(47, 107, 255, 0.60)';
        ctx.fill();
      }}
      // Frequency axis micro-label placed cleanly in right margin (no overlap with Layer 4)
      if (state.w >= 540) {{
        const fRight = proj(halfX + 0.08, baseY + 0.06, 0);
        ctx.font = '600 9.5px "JetBrains Mono", monospace';
        ctx.fillStyle = '#5b21b6';
        ctx.textAlign = 'left';
        ctx.fillText('slow → fast', Math.min(state.w - 72, fRight[0]), fRight[1]);
      }}
      // Shared peak highlight pill
      if (c.specPeak >= 0 && c.specPeak < nb) {{
        const px = xAt(c.specPeak, nb);
        const ph = Math.max(sA[c.specPeak], sB[c.specPeak]) * 0.42;
        const pt = proj(px, baseY + ph + 0.08, 0);
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], 3.5, 0, Math.PI * 2);
        ctx.fillStyle = '#6d28d9';
        ctx.fill();
        if (isFocused) {{
          ctx.textAlign = 'center';
          ctx.fillText('peak rhythm', pt[0], pt[1] - 7);
        }}
      }}
    }} else if (ly.id === 'derivative') {{
      const dA = c.derivA;
      const dB = c.derivB;
      const stride = dA.length > 70 ? 2 : 1;
      for (let i = 0; i < dA.length; i += stride) {{
        const x = xAt(i, dA.length);
        const a0 = proj(x, baseY + 0.14, -0.17);
        const a1 = proj(x, baseY + 0.14 + dA[i] * 0.24, -0.17);
        ctx.beginPath(); ctx.moveTo(a0[0], a0[1]); ctx.lineTo(a1[0], a1[1]);
        ctx.strokeStyle = 'rgba(212, 146, 0, 0.85)'; ctx.lineWidth = 1.65; ctx.stroke();
        ctx.beginPath(); ctx.arc(a1[0], a1[1], 2.0, 0, Math.PI * 2);
        ctx.fillStyle = '#c98600'; ctx.fill();

        const b0 = proj(x, baseY + 0.14, 0.17);
        const b1 = proj(x, baseY + 0.14 + dB[i] * 0.24, 0.17);
        ctx.beginPath(); ctx.moveTo(b0[0], b0[1]); ctx.lineTo(b1[0], b1[1]);
        ctx.strokeStyle = 'rgba(37, 99, 235, 0.78)'; ctx.lineWidth = 1.65; ctx.stroke();
        ctx.beginPath(); ctx.arc(b1[0], b1[1], 2.0, 0, Math.PI * 2);
        ctx.fillStyle = '#2563eb'; ctx.fill();
      }}
    }} else if (ly.id === 'dtw') {{
      const arrA = c.shapeA;
      const arrB = c.shapeB;
      const zA = -0.27;
      const zB =  0.27;
      const dtwAmp = 0.16;
      const sampleAt = (arr, u) => {{
        const f = u * (arr.length - 1);
        const i0 = Math.floor(f), i1 = Math.min(arr.length - 1, i0 + 1);
        return arr[i0] + (arr[i1] - arr[i0]) * (f - i0);
      }};
      // Draw real elastic warping bridges first
      c.dtwLinks.forEach(([ua, ub]) => {{
        const xa = -halfX + 0.08 + ua * (2 * halfX - 0.16);
        const xb = -halfX + 0.08 + ub * (2 * halfX - 0.16);
        const ya = yLift + sampleAt(arrA, ua) * dtwAmp;
        const yb = yLift + sampleAt(arrB, ub) * dtwAmp;
        const lag = Math.abs(ua - ub);
        const pA = proj(xa, ya, zA);
        const pB = proj(xb, yb, zB);
        ctx.beginPath();
        ctx.moveTo(pA[0], pA[1]);
        ctx.lineTo(pB[0], pB[1]);
        ctx.strokeStyle = lag > 0.045 ? 'rgba(212, 118, 0, 0.85)' : 'rgba(71, 118, 173, 0.45)';
        ctx.lineWidth = lag > 0.045 ? 1.85 : 1.1;
        ctx.stroke();
      }});
      const ptsA = arrA.map((v, i) => proj(xAt(i, arrA.length), yLift + v * dtwAmp, zA));
      const ptsB = arrB.map((v, i) => proj(xAt(i, arrB.length), yLift + v * dtwAmp, zB));
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ptsA.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      ctx.strokeStyle = '#d49200'; ctx.lineWidth = 2.4; ctx.stroke();
      ctx.beginPath();
      ptsB.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      ctx.strokeStyle = '#2563eb'; ctx.lineWidth = 2.4; ctx.stroke();
    }} else if (ly.id === 'rolling') {{
      const rv = c.rolling;
      const rAmp = 0.44;
      // 0.50 & 0.80 reference lines
      [0.5, 0.8].forEach(lvl => {{
        const p1 = proj(-halfX + 0.08, baseY + lvl * rAmp, 0);
        const p2 = proj( halfX - 0.08, baseY + lvl * rAmp, 0);
        ctx.beginPath(); ctx.setLineDash([3, 4]);
        ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
        ctx.strokeStyle = 'rgba(24, 30, 59, 0.18)'; ctx.lineWidth = 0.9; ctx.stroke();
        ctx.setLineDash([]);
      }});
      // Colored 3D vertical terrain ribbon
      for (let i = 0; i < rv.length - 1; i++) {{
        const x0 = xAt(i, rv.length), x1 = xAt(i + 1, rv.length);
        const y0 = baseY + rv[i] * rAmp, y1 = baseY + rv[i + 1] * rAmp;
        const col = rollingColor(0.5 * (rv[i] + rv[i + 1]));
        poly([proj(x0, baseY, 0), proj(x1, baseY, 0), proj(x1, y1, 0), proj(x0, y0, 0)]);
        ctx.fillStyle = col + '33';
        ctx.fill();
        ctx.beginPath();
        const t0 = proj(x0, y0, 0), t1 = proj(x1, y1, 0);
        ctx.moveTo(t0[0], t0[1]); ctx.lineTo(t1[0], t1[1]);
        ctx.strokeStyle = col; ctx.lineWidth = 2.8; ctx.stroke();
      }}
      const ri = Math.min(rv.length - 1, state.tIdx);
      const rp = proj(xAt(ri, rv.length), baseY + rv[ri] * rAmp, 0);
      ctx.beginPath(); ctx.arc(rp[0], rp[1], 5, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff'; ctx.fill();
      ctx.lineWidth = 2.5; ctx.strokeStyle = rollingColor(rv[ri]); ctx.stroke();
    }}

    // Subtle scanner crosshair line on time-domain slabs
    if (ly.domain === 'time') {{
      const s0 = proj(scanX, baseY, -halfZ);
      const s1 = proj(scanX, baseY,  halfZ);
      ctx.beginPath(); ctx.moveTo(s0[0], s0[1]); ctx.lineTo(s1[0], s1[1]);
      ctx.strokeStyle = 'rgba(201, 134, 0, 0.72)';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }}

    // Crisp left-edge floating pill tag for this 3D slice
    if (state.explode > 0.14 || isFocused) {{
      const anchor = proj(-halfX - 0.24, baseY + 0.08, 0.10);
      const compact = state.w < 560;
      const labelText = compact
        ? '#' + ly.index + ' · ' + c.scores[ly.id].toFixed(2)
        : ly.index + ' · ' + ly.name + '  ' + c.scores[ly.id].toFixed(2);
      ctx.font = (isFocused ? '700 ' : '600 ') + (compact ? '10.5px' : '11.5px') + ' "Inter", system-ui, sans-serif';
      const tw = ctx.measureText(labelText).width;
      const pw = tw + 16;
      const ph = 22;
      const px = Math.max(8, Math.min(state.w - pw - 8, anchor[0] - pw));
      const py = anchor[1] - ph / 2;

      // Connector tick
      const edgePt = proj(-halfX, baseY, 0.12);
      ctx.beginPath();
      ctx.moveTo(px + pw, anchor[1]);
      ctx.lineTo(edgePt[0], edgePt[1]);
      ctx.strokeStyle = isFocused ? ly.color : 'rgba(24, 30, 59, 0.2)';
      ctx.lineWidth = 1;
      ctx.stroke();

      roundedRect(px, py, pw, ph, 7);
      ctx.fillStyle = isFocused ? ly.color : 'rgba(255, 255, 255, 0.96)';
      ctx.fill();
      ctx.lineWidth = 1.1;
      ctx.strokeStyle = isFocused ? ly.color : ly.border;
      ctx.stroke();

      ctx.fillStyle = isFocused ? '#ffffff' : '#181e3b';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(labelText, px + 8, py + ph / 2 + 0.5);

      state.hitPolys.push({{
        id: ly.id,
        quad: [[px, py], [px + pw, py], [px + pw, py + ph], [px, py + ph]],
      }});
    }}

    ctx.restore();
  }}

  function render(ts) {{
    requestAnimationFrame(render);
    if (!state.inView && state.lastTs !== 0) {{ state.lastTs = ts; return; }}
    const dt = Math.min(0.05, state.lastTs ? (ts - state.lastTs) / 1000 : 0.016);
    state.lastTs = ts;

    const c = currentCase();
    const ease = reducedMotion ? 1.0 : Math.min(1.0, dt * 7.2);

    if (state.playing) {{
      state.tFloat += dt * Math.max(6, c.labels.length * 0.095);
      if (state.tFloat >= c.labels.length - 1) state.tFloat = 0;
      updateReadout();
    }}

    if (state.touring) {{
      state.tourTimer += dt;
      if (state.tourTimer >= 3.4) {{
        state.tourTimer = 0;
        state.tourStep = (state.tourStep + 1) % LAYERS.length;
        tourBtn.textContent = 'Stop tour (' + (state.tourStep + 1) + '/6)';
        selectLayer(LAYERS[state.tourStep].id, true);
      }}
    }}

    if (!state.dragging && !state.activeLayer && !state.userMoved && !motionPaused) {{
      state.idleTime += dt;
    }}
    const driftYaw = currentDrift();

    state.yaw += (state.targetYaw - state.yaw) * ease;
    state.pitch += (state.targetPitch - state.pitch) * ease;
    state.zoom += (state.targetZoom - state.zoom) * ease;
    state.explode += (state.targetExplode - state.explode) * ease;

    for (let i = 0; i < LAYERS.length; i++) {{
      const ly = LAYERS[i];
      const want = !state.activeLayer ? 1.0 : (state.activeLayer === ly.id ? 1.0 : 0.16);
      state.alphas[i] += (want - state.alphas[i]) * ease;
    }}

    ctx.clearRect(0, 0, state.w, state.h);

    const proj = makeCamera(state.yaw + driftYaw, state.pitch, state.zoom, state.w, state.h);
    const halfX = 2.02, halfZ = 0.46;
    const spacing = 0.08 + state.explode * 0.84;
    const mid = (LAYERS.length - 1) / 2;
    const yFor = (idx) => (mid - idx) * spacing;
    const topY = yFor(0);
    const botY = yFor(LAYERS.length - 1);

    // Subtle vertical prism corner rails (echoing EchoTime's hero 3D cube)
    ctx.save();
    ctx.setLineDash([4, 5]);
    ctx.strokeStyle = 'rgba(24, 30, 59, 0.13)';
    ctx.lineWidth = 1;
    [[-halfX, -halfZ], [halfX, -halfZ], [halfX, halfZ], [-halfX, halfZ]].forEach(([cx, cz]) => {{
      const pTop = proj(cx, topY + 0.35, cz);
      const pBot = proj(cx, botY, cz);
      ctx.beginPath(); ctx.moveTo(pTop[0], pTop[1]); ctx.lineTo(pBot[0], pBot[1]); ctx.stroke();
    }});
    ctx.setLineDash([]);

    // Translucent vertical glass time-scanner plane across the whole prism
    const tFrac = state.tIdx / Math.max(c.labels.length - 1, 1);
    const scanX = -halfX + 0.08 + tFrac * (2 * halfX - 0.16);
    poly([
      proj(scanX, botY, -halfZ),
      proj(scanX, botY,  halfZ),
      proj(scanX, topY + 0.38,  halfZ),
      proj(scanX, topY + 0.38, -halfZ),
    ]);
    ctx.fillStyle = 'rgba(255, 200, 61, 0.075)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(201, 134, 0, 0.32)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    // Sort layers back-to-front by camera depth
    const order = LAYERS.map((ly, idx) => ({{
      ly,
      idx,
      baseY: yFor(idx),
      depth: proj(0, yFor(idx), 0)[2],
    }})).sort((a, b) => a.depth - b.depth);

    state.hitPolys = [];
    order.forEach(({{ ly, idx, baseY }}) => {{
      drawLayer(ly, idx, baseY, proj, c, state.alphas[idx], state.activeLayer === ly.id, state.hoverLayer === ly.id);
    }});

    // Bottom X-axis start/end time ticks & floating scanner timestamp pill
    ctx.save();
    ctx.font = '600 10.5px "JetBrains Mono", monospace';
    ctx.fillStyle = '#505d76';
    const bStart = proj(-halfX, botY - 0.22, halfZ + 0.14);
    const bEnd = proj(halfX, botY - 0.22, halfZ + 0.14);
    ctx.textAlign = 'left';
    ctx.fillText(c.labels[0], bStart[0], bStart[1]);
    ctx.textAlign = 'right';
    ctx.fillText(c.labels[c.labels.length - 1], bEnd[0] + 10, bEnd[1] + 2);

    const scanTop = proj(scanX, topY + 0.44, 0);
    const scanLbl = c.labels[state.tIdx] || ('t=' + state.tIdx);
    const stw = ctx.measureText(scanLbl).width + 12;
    roundedRect(scanTop[0] - stw / 2, scanTop[1] - 10, stw, 19, 6);
    ctx.fillStyle = '#fff4c2';
    ctx.fill();
    ctx.strokeStyle = '#d49200';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#6b4400';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(scanLbl, scanTop[0], scanTop[1]);
    ctx.restore();
  }}

  selectCase(CASES[0].id);
  requestAnimationFrame(render);
}})();"""


def explorer_3d_script() -> str:
    return (
        f"<script id='x3d-data' type='application/json'>{explorer_3d_data_json()}</script>\n"
        f"<script>\n{explorer_3d_js()}\n</script>"
    )


METHOD_FAMILIES = (
    {
        "key": "native",
        "title": "EchoTime Native",
        "tone": "#a16207",
        "desc": "Default 5-part report lenses plus familiar correlation checks.",
        "examples": "shape · trend · spectral · dtw · derivative · Pearson r",
        "svg": (
            "<path d='M2 24C14 21 20 10 32 13C44 16 52 5 64 9C76 13 84 23 95 16'/>"
            "<path opacity='.45' stroke-dasharray='3 4' d='M2 27C16 24 24 16 34 18C46 20 56 12 66 15C78 18 86 27 95 21'/>"
            "<circle cx='32' cy='13' r='2.8' fill='currentColor' stroke='none'/>"
            "<circle cx='64' cy='9' r='2.8' fill='currentColor' stroke='none'/>"
        ),
    },
    {
        "key": "lock-step",
        "title": "Lock-Step",
        "tone": "#3953a3",
        "desc": "Compare exact matching timestamps when two clocks already align.",
        "examples": "Euclidean · RMSE · Manhattan · Cosine · Chebyshev",
        "svg": (
            "<path opacity='.32' d='M12 11V24M28 17V22M46 7V21M64 14V25M82 9V19'/>"
            "<path d='M4 15L12 11L28 17L46 7L64 14L82 9L94 14'/>"
            "<path opacity='.58' d='M4 26L12 24L28 22L46 21L64 25L82 19L94 23'/>"
        ),
    },
    {
        "key": "sliding",
        "title": "Sliding (Lead–Lag)",
        "tone": "#097969",
        "desc": "Shift one curve left or right to catch delayed echoes.",
        "examples": "Max NCC · SBD · Shift Euclidean · Best-lag Pearson",
        "svg": (
            "<path d='M4 23H14L22 8L30 26L38 17H48'/>"
            "<path opacity='.55' d='M36 23H46L54 8L62 26L70 17H92'/>"
            "<path stroke-dasharray='3 3' d='M25 6H51'/>"
            "<path d='M47 3L51 6L47 9'/>"
        ),
    },
    {
        "key": "elastic",
        "title": "Elastic (Warping)",
        "tone": "#236a8c",
        "desc": "Stretch or compress local timing when one signal runs faster.",
        "examples": "DTW · cDTW · Soft-DTW · LCSS · ERP · TWED",
        "svg": (
            "<path opacity='.36' d='M16 11L28 24M34 8L54 22M56 14L72 25M76 9L84 21'/>"
            "<path d='M4 13L16 11L34 8L56 14L76 9L94 12'/>"
            "<path opacity='.62' d='M4 25L28 24L54 22L72 25L84 21L94 23'/>"
        ),
    },
    {
        "key": "kernel",
        "title": "Kernel",
        "tone": "#8051a1",
        "desc": "Turn alignments into smooth kernel scores for ML pipelines.",
        "examples": "RBF · DTW-RBF · GAK · SBD Kernel · Weighted NCC",
        "svg": (
            "<path opacity='.16' fill='currentColor' stroke='none' d='M10 29Q49 -8 88 29Z'/>"
            "<path d='M6 29C22 29 33 6 49 6C65 6 76 29 92 29'/>"
            "<path opacity='.45' stroke-dasharray='3 4' d='M2 29H96'/>"
        ),
    },
    {
        "key": "feature-based",
        "title": "Feature-Based",
        "tone": "#b45628",
        "desc": "Compare rhythm, autocorrelation, and traits instead of raw points.",
        "examples": "ACF · Periodogram · Spectral JS · Trend · Stats",
        "svg": (
            "<rect x='10' y='19' width='8' height='10' rx='2' fill='currentColor' stroke='none' opacity='.35'/>"
            "<rect x='25' y='11' width='8' height='18' rx='2' fill='currentColor' stroke='none' opacity='.7'/>"
            "<rect x='40' y='5' width='8' height='24' rx='2' fill='currentColor' stroke='none'/>"
            "<rect x='55' y='15' width='8' height='14' rx='2' fill='currentColor' stroke='none' opacity='.55'/>"
            "<rect x='70' y='8' width='8' height='21' rx='2' fill='currentColor' stroke='none' opacity='.85'/>"
            "<path opacity='.4' d='M4 30H94'/>"
        ),
    },
    {
        "key": "model-based",
        "title": "Model-Based",
        "tone": "#176f66",
        "desc": "Fit compact dynamics models first, then compare parameters.",
        "examples": "AR Distance · AR Spectrum · Markov · Linear Trend",
        "svg": (
            "<path opacity='.45' d='M4 26Q16 14 28 21T54 15T80 12L94 6'/>"
            "<path d='M4 28L94 9'/>"
            "<circle cx='30' cy='22.5' r='3' fill='white'/>"
            "<circle cx='66' cy='15' r='3' fill='white'/>"
        ),
    },
    {
        "key": "embedding",
        "title": "Embedding",
        "tone": "#435eb4",
        "desc": "Compress curves into vectors or symbols before measuring distance.",
        "examples": "PAA · DFT · Wavelet · SAX · Bag-of-Patterns",
        "svg": (
            "<g fill='currentColor' stroke='none'>"
            "<circle cx='12' cy='21' r='3'/><circle cx='22' cy='15' r='3' opacity='.7'/>"
            "<circle cx='18' cy='9' r='2.6' opacity='.55'/><circle cx='49' cy='18' r='3'/>"
            "<circle cx='58' cy='12' r='3' opacity='.75'/><circle cx='78' cy='20' r='3'/>"
            "<circle cx='85' cy='10' r='3' opacity='.6'/></g>"
            "<path opacity='.3' stroke-dasharray='2 3' d='M22 15L49 18L78 20'/>"
        ),
    },
)


__all__ = [
    "METHOD_FAMILIES",
    "build_explorer_payload",
    "explorer_3d_css",
    "explorer_3d_data_json",
    "explorer_3d_html",
    "explorer_3d_js",
    "explorer_3d_script",
]
