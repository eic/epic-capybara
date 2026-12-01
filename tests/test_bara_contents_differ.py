import importlib

import awkward as ak
import numpy as np
import pytest

# epic_capybara.cli exports the click command under the same name as the module
bara_module = importlib.import_module("epic_capybara.cli.bara")


@pytest.mark.parametrize("a, b", [
    ([[1., 2.], [3.]], [[1., 2.], [3.]]),
    ([[1., 2.], [3.]], [[1., 2.], [4.]]),
    ([[1., 2.], [3.]], [[1.], [2., 3.]]),
    ([[1., 2.], [3.]], [[1., 2.]]),
    ([[1., np.nan], [3.]], [[1., 5.], [3.]]),
    ([[1., np.nan], [3.]], [[1., np.nan], [3.]]),
    ([[1, 2], []], [[1, 2], []]),
    ([[1, 2], []], [[1, 3], []]),
    ([[[1., 2.]], [[3.]]], [[[1., 2.]], [[3.]]]),
    ([[[1., 2.]], [[3.]]], [[[1., 2.]], [[4.]]]),
])
def test_contents_differ_matches_awkward(a, b):
    a, b = ak.Array(a), ak.Array(b)
    expected = bool(
        (ak.num(a, axis=0) != ak.num(b, axis=0))
        or ak.any(ak.num(a, axis=1) != ak.num(b, axis=1))
        or ak.any(ak.nan_to_none(a) != ak.nan_to_none(b))
    )
    flat_a = bara_module._flat_numpy(a)
    flat_b = bara_module._flat_numpy(b)
    assert bara_module._contents_differ(a, b, flat_a, flat_b) == expected
