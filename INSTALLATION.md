# Install EchoTime

Use Python 3.10 or newer in a clean virtual environment.

```sh
python -m pip install echotime
python -m pip check
python -c "import echotime as et; print(et.__version__, et.dtw_distance([0, 1, 0], [0, 1, 0]))"
```

For 0.18.0, the last line prints the version and a distance of zero.
To reproduce this version, use `python -m pip install echotime==0.18.0`.
For an existing 0.17.1 installation, run
`python -m pip install --upgrade echotime` and restart the Python process.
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
python -m pip install --no-binary=echotime --no-cache-dir echotime==0.18.0
python -c "import echotime as et; print(et.similarity_backend_info())"
```

Check that `effective` is `native`. If compilation is unavailable, EchoTime
can fall back to Python. Set `ECHOTIME_PURE_PYTHON=1` to skip compilation
when building from source. The [CUDA prototype](docs/experimental_cuda_dtw.md)
has a separate input contract and toolchain.

## Check the environment

Run `echotime --guide doctor` to inspect a mixed scientific environment.
For compatibility presets, see [compatibility notes](COMPATIBILITY.md).
The [installation guide](https://zipengwu.me/EchoTime/installation.html)
also covers timestamps, notebook kernels and missing tutorial files.
