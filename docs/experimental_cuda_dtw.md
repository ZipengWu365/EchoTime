# Experimental CUDA DTW

This explicit opt-in prototype runs the actual dynamic-programming recurrence
on a CUDA GPU. It does not change `SearchIndex`, the Python reference, the native
CPU backend, golden fixtures, or approximate-search semantics.

## Supported contract

- FP64, finite, equal-length univariate arrays in `(series, time)` layout.
- Sequence length 1..1,000,000; absolute input values <=1e150 to avoid overflow.
- Effective Sakoe–Chiba window 0..31; `window=None` is supported only for T<=32.
- Absolute-difference local cost and optional division by `2*T`.
- Exhaustive candidate evaluation followed by CPU top-k selection on the
  original FP64 values with corpus-ID tie order (`_smallest`, linear-time
  partition); the result equals `np.argsort(values, kind='stable')[:k]`.
- Unsupported input/device/build conditions raise; no silent CPU fallback.

Ragged, nonfinite, multichannel, unrestricted long-sequence DTW, ERP, SBD, TWED,
GPU cutoff pruning, persistence of CUDA indexes, and FP32 algorithm execution
are not implemented. Use the existing CPU APIs explicitly for these operations.
Neither a GPU inventory nor GEMM throughput establishes DTW correctness or speed.

## Usage

Install the ordinary EchoTime package and an optional CUDA-enabled PyTorch with
a compatible `nvcc`/C++ toolchain. Compilation happens lazily on first use, so
build cost must be reported separately. Set `TORCH_EXTENSIONS_DIR` to a writable
cache. On a cluster, compile and test inside the allocated GPU job.

```python
from echotime.cuda import CudaDTWIndex

index = CudaDTWIndex(bank, window=16)  # bank: N x T; owned device snapshot
values = index.distances(query)       # query upload + kernel + result download
result = index.search(query, k=10)    # additionally CPU (value, row) selection

prepared = index.prepare_queries(queries)
device_values = index.distances_device(prepared)
# Synchronize the CUDA stream before timing completion or consuming externally.
```

The bank is uploaded once. `prepare_queries()` owns a copied snapshot as well.
Prepared tensors use PyTorch's current CUDA stream. When using another stream,
the caller must establish the usual PyTorch producer/consumer stream dependency.
Do not mutate private tensors or index configuration after construction.

## Implementation and verification

One warp computes one pair. Its lanes own adjacent cells along each
anti-diagonal, with warp shuffles providing predecessor values. The band width
limit ensures that a diagonal fits inside 32 lanes. All lanes participate in
shuffles, including inactive boundary lanes. FP64 subtraction, addition and
division use round-to-nearest operations; fast math and FMA contraction are
disabled. There are no approximate filters or atomic reductions.

`tests/test_cuda_dtw.py` compares complete output vectors as uint64 bits against
native CPU DTW and, for small cases, Python DTW. It includes zero/large windows,
normalization, ties, near duplicates, long sequences, exhaustive small ternary
inputs, subnormal/large values, pairwise matrices, copied input ownership,
nondefault streams, empty banks, and unsupported inputs. Set
`ECHOTIME_REQUIRE_CUDA=1` to make missing GPU support a failure instead of a skip.

```bash
ECHOTIME_REQUIRE_CUDA=1 python -m pytest tests/test_cuda_dtw.py -q
python benchmarks/run_cuda_acceptance.py --list --threads 8
python benchmarks/run_cuda_acceptance.py --threads 8 \
  --data /path/to/frozen/FordA.npz --out /path/to/new/results.json
```

The benchmark runs smoke and quick before 10k/100k candidate and T=5470 pairwise
cases. It records matched 1/8-thread CPU full scans and cached Certified search,
bank preparation/upload, query preparation/upload, GPU-resident execution,
query-to-host results, stable top-k, first calls, repeated samples, source and
extension hashes, and memory scope. All distances, not just returned top-k, are
compared. The 128 fixed held-out FordA queries are independently checked against
complete native CPU scans. Repeated fixed-query timings do not establish a
population tail-latency guarantee. GPU pairwise computes the full square whereas
CPU pairwise uses symmetry; timings compare the same output, not equal cell counts.

Record the device, compiler, precision and input dimensions with the results.
The CPU test suite alone cannot validate this optional CUDA implementation.
