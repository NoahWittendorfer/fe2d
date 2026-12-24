"""Large-deflection cantilever against the elastica, see benchmarks/cantilever_elastica.py."""
import numpy as np
import pytest

from cantilever_elastica import elastica, solve


@pytest.mark.parametrize("k, u, v", [(1.0, 0.05643, 0.30172), (10.0, 0.55500, 0.81061)])
def test_elastica_reference(k, u, v):
    """The reference solver gives the values confirmed in the phase 1 plan."""
    assert np.allclose(elastica(k), (u, v), atol=1e-5)


@pytest.mark.parametrize("k", [1.0, 10.0])
def test_difference_to_the_elastica_vanishes_with_slenderness(k):
    """Below 0.2 % at L/h = 40 and second order in h/L."""
    exact = np.array(elastica(k))
    e_20, e_40 = (np.array(solve(k, ratio, 160)[2]) / exact - 1 for ratio in (20, 40))
    assert np.all(abs(e_40) < 2e-3)
    assert np.allclose(np.log2(e_20 / e_40), 2, atol=0.1)
