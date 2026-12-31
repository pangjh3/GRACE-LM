from pathlib import Path

import numpy as np
import pytest

from grace_lm.schedule import Access


@pytest.fixture(params=["portable", "native"])
def backend(request):
    if request.param == "native":
        lib = Path("build/schedule.so")
        if not lib.exists():
            pytest.skip("Run make native to exercise C++ sampler")
        return lib


@pytest.mark.parametrize("policy", ["rotate", "static", "random", "recent"])
def test_schedule_invariants(policy, backend):
    a = Access(policy, 11, 6, 4)
    x = a.indices(64, 2, 3, 101, backend)
    assert x.shape == (53, 2, 3, 0 if policy == "recent" else 4)
    assert np.array_equal(x, a.indices(64, 2, 3, 101, backend))
    for t, matrix in enumerate(x, 11):
        for row in matrix.reshape(6, x.shape[-1]):
            assert len(set(row)) == len(row)
            assert all(0 <= j < max(11, t - 5) for j in row)
    if policy == "static":
        assert np.all(x == x[0])
    if policy in ("random", "rotate"):
        assert not np.array_equal(x[:, 0, 0], x[:, 1, 0])
        assert np.array_equal(a.indices(23, 2, 3, 101, backend), x[:12])


def test_first_draw_and_boundaries(backend):
    def plan(p):
        return Access(p, 7, 32, 3).indices(16, 1, 1, 101, backend)[:, 0, 0]

    x = plan("rotate")
    assert np.array_equal(plan("static")[0], x[0])
    assert np.array_equal(plan("random")[0], x[0])
    # A seven-element cycle ends one element into a three-position draw.
    for block in x.flatten()[:21].reshape(3, 7):
        assert sorted(block) == list(range(7))


def test_dense_and_prefix(backend):
    assert Access("dense").indices(600, 1, 1, 1, backend) is None
    assert Access("rotate").indices(512, 1, 1, 1, backend) is None
    with pytest.raises(ValueError):
        Access("rotate", prefix=5, budget=6)
