# Install EchoTime

Use Python 3.10 or newer. If [PyPI](https://pypi.org/project/echotime/)
still lists 0.17.1, install the [0.18.0 release](https://github.com/ZipengWu365/EchoTime/releases/tag/v0.18.0) directly.
The command works for a new environment or an upgrade.

```sh
python -m pip install --upgrade https://github.com/ZipengWu365/EchoTime/releases/download/v0.18.0/echotime-0.18.0-py3-none-any.whl
python -m pip check
python -c "import echotime as et; print(et.__version__, et.dtw_distance([0, 1, 0], [0, 1, 0]))"
```

For 0.18.0, the last line prints the version and a distance of zero.
Once the index lists 0.18.0, use `pip install echotime` in a clean environment
or `python -m pip install --upgrade echotime` in an existing one. Restart
your Python process after an upgrade.
The 0.18.0 wheel includes the tutorial data missing from 0.17.1.

## Optional dependencies

The universal wheel uses NumPy and SciPy. Choose the extras your input needs.

```sh
python -m pip install "echotime[io]"
python -m pip install "echotime[parquet]"
python -m pip install "echotime[search]"
```

The first adds pandas. The second adds pandas and PyArrow. The third adds
FAISS for optional candidate selection on supported platforms. Exact search
works without FAISS. For reproducibility, put the version after the extra,
as in `"echotime[parquet]==0.18.0"`.

## Optional native CPU kernels

Use a new environment with a working C++17 toolchain and install from the
source distribution. Leave NumPy and SciPy on their normal wheel paths.

```sh
python -m pip install --no-cache-dir https://github.com/ZipengWu365/EchoTime/releases/download/v0.18.0/echotime-0.18.0.tar.gz
python -c "import echotime as et; print(et.similarity_backend_info())"
```

Check that `effective` is `native`. If compilation is unavailable, EchoTime
can fall back to Python. Set `ECHOTIME_PURE_PYTHON=1` to skip compilation
when building from source. The [CUDA prototype](docs/experimental_cuda_dtw.md)
has a separate input contract and toolchain.

## Check the environment

Run `echotime --guide doctor` to inspect a mixed scientific environment.
For compatibility presets, see [compatibility notes](COMPATIBILITY.md).
The [installation guide](https://timeinfra.tech/echotime/installation.html)
also covers timestamps, notebook kernels and missing tutorial files.
