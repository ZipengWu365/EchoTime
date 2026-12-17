"""Optimized corpus preparation must preserve the pre-existing scalar descriptors."""
import numpy as np
import pytest
from echotime._search_candidates import CandidateEngine, _finite_clip, _resample, _FEATURE_CLIP, _INPUT_CLIP


def bits_equal(actual, expected):
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint64), np.asarray(expected).view(np.uint64))


def corpus(channels, rng):
    rows = [rng.normal(size=(length, channels)) for length in (1, 2, 7, 37, 37, 37, 37, 81, 256, 256)]
    rows += [np.zeros((37, channels)), np.full((37, channels), -0.),
             np.full((37, channels), 1e300), np.empty((0, channels))]
    rows[3][::5] = np.nan
    return rows


def scalar_cache(engine, mode, points):
    """The original per-series value scale and resampling, kept as the reference."""
    channels = 1 if mode == 'mean' else engine._channels
    scale = np.zeros(channels)
    for item in engine._series:
        values = engine._values(item, mode)
        if len(values):
            scale = np.maximum(scale, np.max(np.abs(values), axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    cache = engine._cache(mode)
    assert cache.channels == channels
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        samples = np.stack([_resample(_finite_clip(engine._values(item, mode) / scale, _INPUT_CLIP), points, channels)
                            for item in engine._series])
    return scale, samples


@pytest.mark.parametrize('points', [17, 32, 128, 256, 512])
@pytest.mark.parametrize('channels', [1, 3, 9])
@pytest.mark.parametrize('mode', ['channels', 'mean'])
def test_batched_descriptors_equal_original_scalar_reductions(points, channels, mode, monkeypatch):
    import echotime._search_candidates as module
    # Force partial chunks and several same-length/ragged groups.
    monkeypatch.setattr(module, '_FEATURE_BLOCK_BYTES', 4096)
    rows = corpus(channels, np.random.default_rng(508))
    engine = CandidateEngine(rows, n_points=points)
    value_scale, samples = scalar_cache(engine, mode, points)
    cache = engine._cache(mode)
    bits_equal(cache.value_scale, value_scale)
    bits_equal(cache.samples, samples)
    for name in ('events', 'trend', 'paa16', 'spectrum'):
        raw = np.stack([engine._raw_feature(name, cache.samples[i],
            engine._scaled(item, mode, cache) if name in ('events', 'spectrum') else None)
            for i, item in enumerate(engine._series)])
        mean, scale = np.mean(raw[cache.valid], axis=0), np.std(raw[cache.valid], axis=0)
        scale = np.where(scale > 0, scale, 1.)
        expected = _finite_clip((raw - mean) / scale, _FEATURE_CLIP)
        actual = engine._feature(name, mode, cache)
        bits_equal(actual.matrix, expected)
        bits_equal(actual.mean, mean)
        bits_equal(actual.scale, scale)


def test_mixed_channel_corpus_groups_by_shape(monkeypatch):
    import echotime._search_candidates as module
    monkeypatch.setattr(module, '_FEATURE_BLOCK_BYTES', 4096)
    rng = np.random.default_rng(77)
    rows = [rng.normal(size=(length, channels)) * 10.0 ** int(rng.integers(-3, 3))
            for length in (5, 37, 37, 64, 64, 64) for channels in (1, 3, 5)]
    rows.append(np.empty((0, 3)))
    engine = CandidateEngine(rows, n_points=64)
    assert engine._mixed
    scale, samples = scalar_cache(engine, 'mean', 64)
    cache = engine._cache('mean')
    bits_equal(cache.value_scale, scale)
    bits_equal(cache.samples, samples)
    for name in ('events', 'spectrum'):
        expected = np.stack([engine._raw_feature(name, cache.samples[i], engine._scaled(item, 'mean', cache))
                             for i, item in enumerate(engine._series)])
        mean = np.mean(expected[cache.valid], axis=0)
        std = np.std(expected[cache.valid], axis=0)
        bits_equal(engine._feature(name, 'mean', cache).matrix,
                   _finite_clip((expected - mean) / np.where(std > 0, std, 1.), _FEATURE_CLIP))


@pytest.mark.parametrize('name', ['events', 'spectrum'])
def test_corpus_features_do_not_call_per_series_descriptor(name, monkeypatch):
    engine = CandidateEngine(np.random.default_rng(51).normal(size=(40, 256)))
    cache = engine._cache('channels')
    def forbidden(*args):
        raise AssertionError('corpus feature construction regressed to per-series Python loops')
    monkeypatch.setattr(engine, '_raw_feature', forbidden)
    width = 50 if name == 'events' else max(8, engine.n_points // 2 + 1)
    assert engine._feature(name, 'channels', cache).matrix.shape == (40, width)
