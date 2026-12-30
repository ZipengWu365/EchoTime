# EchoTime

EchoTime compares time series and datasets in Python. Two curves can have
the same daily cycle even when their peaks arrive several hours apart.
Read the shape, timing and frequency components separately to see which
features account for a match.

[Interactive examples](https://timeinfra.tech/echotime/) ·
[User guide](https://timeinfra.tech/echotime/guide.html) ·
[API](https://timeinfra.tech/echotime/api.html) ·
[Source](https://github.com/ZipengWu365/EchoTime)

## Install

Use Python 3.10 or newer. The universal wheel includes the tutorial data.
Its default Python implementation requires NumPy and SciPy.

```sh
pip install echotime
```

If you installed 0.17.1 and see an error about `real_example_sources.json`,
run `python -m pip install --upgrade echotime` and restart your interpreter.
You can check the installation outside the source repository.

```python
import echotime as et

print(et.__version__)
print(et.dtw_distance([0, 1, 0], [0, 1, 0]))
```

The distance between the identical signals is zero.

## Compare two signals

```python
import numpy as np
from echotime import compare_series

hours = np.arange(96)
a = 3 + np.cos(2 * np.pi * hours / 24)
b = np.roll(a, 6)
report = compare_series(a, b)
print(report.component_scores)
print(report.to_summary_card_markdown())
```

A circular shift preserves the magnitude of each Fourier component.
Pointwise comparisons still see a difference at most time steps.
The aggregate score is a diagnostic summary. It cannot establish a common
cause or the accuracy of a forecast.

## Work with your own data

Use `profile_series` for one vector and `profile_dataset` for a collection.
For tabular input, install `"echotime[io]"` for pandas or
`"echotime[parquet]"` for pandas and PyArrow. Keep the timestamp column
if samples arrive at irregular intervals.

For repeated comparisons, [build a search index](https://timeinfra.tech/echotime/tutorials.html#indexed).
Certified retrieval targets the exhaustive ranking. Approximate search
can miss neighbors. The optional C++ kernels are available through
[a source installation](https://timeinfra.tech/echotime/installation.html#native).

The local command `echotime-demo --open-browser` opens a form for your
own data. To inspect the environment, run `echotime --guide doctor`.
Use `echotime --export-pages docs` to export the original static examples.

[Release notes](https://timeinfra.tech/echotime/releases.html) ·
[Citation](https://timeinfra.tech/echotime/research.html#citation) ·
[Maintainers](https://timeinfra.tech/echotime/about.html#maintainers) ·
[MIT license](https://github.com/ZipengWu365/EchoTime/blob/main/LICENSE)
