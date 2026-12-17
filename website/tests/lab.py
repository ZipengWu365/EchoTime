"""Recompute the teaching matrix and check the browser's implementations.

Run with Node on PATH and EchoTime 0.18.0.dev0 installed. To regenerate the
literal in assets/lab.js, pass --print-data and review the new JSON before use.
"""
import json
from pathlib import Path
import subprocess
import sys

import echotime as et
from echotime import metrics
import numpy as np


def datasets():
    """Small, synthetic time x channel arrays, with a shared sampling grid."""
    rng = np.random.default_rng(42)
    time = np.arange(192)[:, None]
    phase = np.arange(3) * 0.6
    wave = np.sin(2 * np.pi * time / 32 + phase)
    perturbation = rng.normal(0, 0.09, wave.shape)
    return {
        "Cycles": wave + perturbation,
        "Delayed": np.roll(wave + perturbation, 8, axis=0),
        "Drift": 0.04 * time + phase + perturbation,
        "Bursts": 3 * (rng.random(wave.shape) < 0.055) + perturbation,
        "Noise": rng.normal(0, 1, wave.shape),
    }


def dataset_info():
    inputs = datasets()
    profiles = [et.profile_dataset(x, time_axis=0, channel_axis=1) for x in inputs.values()]
    return {
        "names": list(inputs),
        "axes": list(profiles[0].axes),
        "values": [[round(float(v), 9) for v in p.axes.values()] for p in profiles],
        "scores": [[round(et.compare_profiles(a, b).similarity_score, 9) for b in profiles]
                   for a in profiles],
    }


def verify():
    root = Path(__file__).resolve().parent.parent
    js = """
        const m=require('./assets/lab.js');
        const pairs=[];
        for(const params of [m.initial, m.neutral,
                {gain:2,shift:24,frequency:1.5,trend:3,noise:.6},
                {gain:.25,shift:-24,frequency:.5,trend:-3,noise:0},
                {gain:1.35,shift:0,frequency:1,trend:0,noise:0}]) {
            for(const standard of [true,false]){
                const [a,b]=m.signals(params,standard);
                pairs.push({a,b,dist:m.distances(a,b),features:m.profile(b)});
            }
        }
        process.stdout.write(JSON.stringify({matrix:m.matrix,pairs}));
    """
    raw = subprocess.check_output(["node", "-e", js], cwd=root, text=True)
    result = json.loads(raw)
    data = dataset_info()
    for key in ("names", "axes"):
        assert data[key] == result["matrix"][key]
    for key in ("scores", "values"):
        np.testing.assert_allclose(result["matrix"][key], data[key], atol=2e-8, rtol=0)
    for row in result["pairs"]:
        a, b = np.array(row["a"]), np.array(row["b"])
        targets = {
            "rmse": np.sqrt(np.mean((a - b) ** 2)),
            "dtw": et.dtw_distance(a, b, normalize=True),
            "sbd": et.sbd(a, b),
            "lag": et.best_shift(a, b),
            "spectrum": et.periodogram_distance(a, b),
        }
        assert set(targets) == set(row["dist"])
        for key, target in targets.items():
            np.testing.assert_allclose(row["dist"][key], target, atol=1e-10, rtol=0, err_msg=key)
        assert len(row["features"]) == 6
        for name, value in row["features"].items():
            np.testing.assert_allclose(value, getattr(metrics, name)(b), atol=1e-10, rtol=0, err_msg=name)
    print(f"EchoTime {et.__version__} | {len(result['pairs'])} signal pairs | "
          "5 distances/lag checks and 6 profile metrics each | 25 matrix cells and axes passed")


if __name__ == "__main__":
    if "--print-data" in sys.argv:
        print(json.dumps(dataset_info(), separators=(",", ":"), allow_nan=False))
    else:
        verify()
