"""Actual CUDA DP parity, plus CPU-only rejection/optional dependency contracts."""
import os
import subprocess
import sys
import numpy as np
import pytest
from echotime import one_vs_many, pairwise_distance_matrix
from echotime.cuda import CudaDTWIndex, _host_array


@pytest.fixture(scope='module')
def gpu():
    try:
        import torch
        available = torch.cuda.is_available()
    except ImportError:
        available = False
    if not available:
        if os.environ.get('ECHOTIME_REQUIRE_CUDA') == '1':
            pytest.fail('required CUDA device is unavailable')
        pytest.skip('optional CUDA backend requires an allocated GPU')
    return torch


def bits_equal(actual, expected):
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint64), np.asarray(expected).view(np.uint64))


@pytest.mark.parametrize('size,k', [(1,0),(1,1),(5,5),(5,9),(64,10),(1000,10),(100000,10),(100000,1000)])
def test_search_selection_equals_full_stable_argsort(size,k):
    from echotime._search_candidates import _smallest
    rng=np.random.default_rng(size*7+k)
    # Heavy ties, signed zeros and denormals: the selection must keep (value, row) order.
    values=rng.choice(np.array([0.,-0.,5e-324,1.,1.+2**-52,2.,1e150]),size=size)
    mask=rng.random(size)<0.1
    values[mask]=rng.normal(size=int(mask.sum()))
    expected=np.argsort(values,kind='stable')[:k]
    np.testing.assert_array_equal(_smallest(values,k),expected)
    np.testing.assert_array_equal(_smallest(values[::-1].copy(),k),np.argsort(values[::-1],kind='stable')[:k])


def test_import_does_not_load_optional_torch():
    subprocess.run([sys.executable, '-c', 'import sys; import echotime.cuda; assert "torch" not in sys.modules'], check=True)


@pytest.mark.parametrize('values', [np.array([1,2]), np.empty((2,0)), np.zeros((2,3,4)),
    np.array([[np.nan]]), np.array([[np.inf]]), np.array([[1e151]]),
    np.array([[np.nextafter(1e150, np.inf)]])])
def test_unsupported_arrays_are_rejected_without_fallback(values):
    with pytest.raises(ValueError): _host_array(values)


@pytest.mark.parametrize('length,window', [(1,0),(2,0),(2,1),(3,1),(7,2),(17,16),(32,None),
                                         (33,31),(256,0),(256,1),(256,16),(500,16),(5470,16)])
@pytest.mark.parametrize('normalize', [False,True])
def test_cuda_matches_complete_cpu_batch_bitwise(gpu,length,window,normalize):
    rng=np.random.default_rng(390+length)
    query=rng.normal(size=length).cumsum()
    rows=rng.normal(size=(19,length)).cumsum(axis=1)
    rows[0]=query; rows[1]=query; rows[2]=np.nextafter(query,np.inf)
    rows[3]=0; rows[4]=-0.
    index=CudaDTWIndex(rows,window=window,normalize=normalize)
    actual=index.distances(query)
    expected=one_vs_many(query,rows,layout='rows',metric='dtw',window=window,normalize=normalize,backend='native',n_jobs=2)
    bits_equal(actual,expected)
    if length<=33:
        bits_equal(actual,one_vs_many(query,rows,layout='rows',metric='dtw',window=window,normalize=normalize,backend='python'))
    hit=index.search(query,k=10)
    np.testing.assert_array_equal(hit.ids,np.argsort(expected,kind='stable')[:10])
    bits_equal(hit.values,expected[hit.ids])
    assert hit.certified and hit.stats['cpu_fallback'] is False and hit.stats['exact_evaluations']==len(rows)


def test_cuda_batched_queries_pairwise_snapshot_and_stream(gpu):
    rng=np.random.default_rng(206)
    bank=rng.normal(size=(17,65)); source=bank.copy()
    index=CudaDTWIndex(bank,window=7)
    prepared=index.prepare_queries(bank)
    bank[:]=100
    expected=pairwise_distance_matrix(source,layout='rows',metric='dtw',window=7,backend='native',n_jobs=2)
    # Use a nondefault stream, after explicitly waiting for input preparation.
    stream=gpu.cuda.Stream()
    stream.wait_stream(gpu.cuda.current_stream())
    with gpu.cuda.stream(stream):
        result=index.distances_device(prepared)
    stream.synchronize()
    bits_equal(result.cpu().numpy(),expected)
    with pytest.raises(ValueError): index.distances(np.ones(64))
    with pytest.raises(ValueError): index.distances(np.full(65,np.nan))
    with pytest.raises(TypeError): index.distances_device(source)
    with pytest.raises(ValueError): index.search(source,k=2)
    assert index.search(source[0],k=0).ids.size==0


def test_cuda_small_exhaustive_inputs_and_extreme_finite_values(gpu):
    import itertools
    for length in range(1,5):
        bank=np.array(list(itertools.product((-1.,0.,1.),repeat=length)))
        for window in range(length):
            index=CudaDTWIndex(bank,window=window)
            expected=pairwise_distance_matrix(bank,layout='rows',metric='dtw',window=window,backend='python')
            bits_equal(index.distances(bank),expected)
    # The template contains 2, so 5e149 reaches the supported 1e150 boundary.
    for magnitude in (1e-310,1e-150,5e149):
        bank=np.array([[0,1,-1,2],[-1,0,1,0],[1,1,1,1]],dtype=float)*magnitude
        bits_equal(CudaDTWIndex(bank,window=2).distances(bank),
                   pairwise_distance_matrix(bank,layout='rows',metric='dtw',window=2,backend='python'))


def test_cuda_empty_bank_and_invalid_parameters(gpu):
    index=CudaDTWIndex(np.empty((0,64)),window=16)
    assert index.distances(np.zeros(64)).shape==(0,)
    assert index.search(np.zeros(64)).ids.size==0
    for window in (32,None,-1,True,1.5):
        with pytest.raises(ValueError): CudaDTWIndex(np.zeros((2,64)),window=window)
    with pytest.raises(ValueError): CudaDTWIndex(np.zeros((2,64)),device='cpu')
    with pytest.raises(ValueError): CudaDTWIndex(np.zeros((2,64)),normalize='yes')
