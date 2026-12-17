"""Explicit experimental CUDA FP64 DTW, separate from the default CPU backend.

Finite equal-length univariate input only; window 0..31 (or full width for
T<=32). Unsupported inputs raise, never silently run Python/CPU instead.
PyTorch with CUDA and a compatible nvcc toolchain are optional requirements.
The extension is compiled lazily into PyTorch's cache on first use. Set
TORCH_EXTENSIONS_DIR to control that location (e.g. inside a Slurm workspace).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from operator import index as integer_index
from pathlib import Path
from typing import Any
import numpy as np


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be an integer >= {minimum}')
    try:
        result = integer_index(value)
    except TypeError:
        raise ValueError(f'{name} must be an integer >= {minimum}') from None
    if result < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return result


def _host_array(values: Any, *, query: bool = False) -> tuple[np.ndarray, bool]:
    arr = np.asarray(values, dtype=np.float64)
    single = query and arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.ndim != 2 or not 1 <= arr.shape[1] <= 1000000:
        raise ValueError('CUDA DTW requires (count, length) univariate rows with 1 <= length <= 1000000')
    if not np.isfinite(arr).all() or (arr.size and np.max(np.abs(arr)) > 1e150):
        raise ValueError('CUDA DTW requires finite values with magnitude <= 1e150; no implicit CPU fallback')
    return np.array(arr, dtype=np.float64, order='C', copy=True), single


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('CUDA DTW requires an optional CUDA-capable PyTorch installation') from exc
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA DTW requires an available CUDA device; CPU fallback is disabled')
    return torch


@lru_cache(maxsize=1)
def _extension():
    torch = _torch()
    from torch.utils.cpp_extension import load
    source = Path(__file__).with_name('csrc')
    paths = [source / 'dtw_cuda.cpp', source / 'dtw_cuda.cu']
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in paths) + torch.__version__.encode()).hexdigest()[:16]
    return load(name='echotime_dtw_cuda_' + digest, sources=[str(p) for p in paths],
        extra_cflags=['-O3', '-fno-fast-math', '-ffp-contract=off'],
        extra_cuda_cflags=['-O3', '--fmad=false', '--prec-div=true', '--prec-sqrt=true'],
        verbose=True)


@dataclass(frozen=True)
class CudaDTWQueries:
    """Owned validated device inputs; construct with index.prepare_queries()."""
    _tensor: Any
    single: bool


class CudaDTWIndex:
    """GPU-resident bank for exhaustive FP64 DTW and stable CPU top-k.

    This API deliberately does not change SearchIndex or backend='native'.
    Nonfinite/ragged/multichannel data and wider windows are rejected. Call the
    established CPU API explicitly for those inputs. No new cutoff is used.
    """
    def __init__(self, bank: Any, *, window: int | None = 16, normalize: bool = False, device: Any = 'cuda'):
        values, _ = _host_array(bank)
        self.length, self.count = values.shape[1], values.shape[0]
        if window is None:
            window = self.length - 1
        window = min(_integer(window, 'window'), self.length - 1)
        if window > 31:
            raise ValueError('experimental CUDA DTW supports effective windows 0..31 only; use CPU explicitly')
        if not isinstance(normalize, (bool, np.bool_)):
            raise ValueError('normalize must be boolean')
        self.window, self.normalize = window, bool(normalize)
        torch = _torch()
        target = torch.device(device)
        if target.type != 'cuda':
            raise ValueError('CudaDTWIndex requires a CUDA device')
        # JIT before uploading the immutable bank; compilation failures propagate.
        self._kernel = _extension()
        self._bank = torch.from_numpy(values).to(device=target)
        self.device = self._bank.device

    def prepare_queries(self, queries: Any) -> CudaDTWQueries:
        values, single = _host_array(queries, query=True)
        if values.shape[1] != self.length:
            raise ValueError('CUDA DTW query length must equal bank length')
        return CudaDTWQueries(_torch().from_numpy(values).to(device=self.device), single)

    def distances_device(self, queries: CudaDTWQueries):
        """Enqueue actual CUDA DP for prepared inputs; caller synchronizes timing."""
        if not isinstance(queries, CudaDTWQueries):
            raise TypeError('use prepare_queries before distances_device')
        result = self._kernel.dtw(queries._tensor, self._bank, self.window, self.normalize)
        return result[0] if queries.single else result

    def distances(self, queries: Any) -> np.ndarray:
        """Host input -> upload -> CUDA DP -> host FP64 distances, synchronously."""
        prepared = queries if isinstance(queries, CudaDTWQueries) else self.prepare_queries(queries)
        return self.distances_device(prepared).cpu().numpy()

    def search(self, query: Any, k: int = 10):
        """Exhaustive GPU distances followed by original stable ascending order."""
        from .search import SearchResult
        from ._search_candidates import _smallest
        k = min(_integer(k, 'k'), self.count)
        values = self.distances(query)
        if values.ndim != 1:
            raise ValueError('search accepts one 1-D query')
        # Linear-time selection on the original FP64 values with corpus-ID tie
        # order; identical to np.argsort(values, kind='stable')[:k] for finite input.
        ids = _smallest(values, k)
        return SearchResult(ids, values[ids], True, {
            'backend': 'cuda', 'dtype': 'float64', 'cpu_fallback': False,
            'target': 'dtw', 'window': self.window, 'normalize': self.normalize,
            'coverage_complete': True, 'covered_candidates': self.count,
            'exact_evaluations': self.count, 'sorting_backend': 'cpu_stable_partition',
            'device': str(self.device),
        })
