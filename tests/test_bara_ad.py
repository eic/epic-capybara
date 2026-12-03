import importlib

import numpy as np
import pytest
from scipy.stats import PermutationMethod, anderson_ksamp

# epic_capybara.cli exports the click command under the same name as the module
bara_module = importlib.import_module("epic_capybara.cli.bara")


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.uint64, np.float32, np.float64])
@pytest.mark.parametrize("sizes", [(3, 4), (10, 10), (50, 80), (1000, 700)])
def test_ad_midrank_permutation_pvalue_matches_scipy(dtype, sizes):
    rng = np.random.default_rng(1)
    a = (rng.normal(size=sizes[0]) * 5).astype(dtype)
    b = (rng.normal(size=sizes[1]) * 5 + 0.5).astype(dtype)
    expected = anderson_ksamp(
        [a, b],
        method=PermutationMethod(n_resamples=999, batch=200, rng=np.random.default_rng(7)),
        variant="midrank",
    ).pvalue
    actual = bara_module._ad_midrank_permutation_pvalue(
        a, b, n_resamples=999, batch=200, rng=np.random.default_rng(7))
    # bit for bit, including the dtype
    assert repr(actual) == repr(expected)


def test_ad_midrank_permutation_pvalue_with_nan_and_ties():
    rng = np.random.default_rng(2)
    a = np.round(rng.normal(size=200), 1).astype(np.float32)
    a[::7] = np.nan
    b = np.round(rng.normal(size=150), 1).astype(np.float32)
    expected = anderson_ksamp(
        [a, b],
        method=PermutationMethod(n_resamples=999, batch=200, rng=np.random.default_rng(3)),
        variant="midrank",
    ).pvalue
    actual = bara_module._ad_midrank_permutation_pvalue(
        a, b, n_resamples=999, batch=200, rng=np.random.default_rng(3))
    assert repr(actual) == repr(expected)


@pytest.mark.parametrize("a, b", [
    (np.array([1., 1.]), np.array([1., 1., 1.])),
    (np.array([], dtype=float), np.array([1., 2.])),
])
def test_ad_midrank_permutation_pvalue_raises_like_scipy(a, b):
    with pytest.raises(ValueError):
        anderson_ksamp([a, b], method=PermutationMethod(n_resamples=9), variant="midrank")
    with pytest.raises(ValueError):
        bara_module._ad_midrank_permutation_pvalue(
            a, b, n_resamples=9, batch=None, rng=np.random.default_rng(0))
