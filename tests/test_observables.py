import numpy as np
import pytest

from ising.physics.observables import observables, to_spins


def reference(x, boundary):
    s = 2 * x.astype(int) - 1
    result = []
    for r in (1, 2, 4, 8):
        pairs = []
        for i, j in np.ndindex(32, 32):
            for y, z in ((i + r, j), (i, j + r)):
                if boundary == "periodic" or (y < 32 and z < 32):
                    pairs.append(s[i, j] * s[y % 32, z % 32])
        result.append(np.mean(pairs))
    return result


@pytest.mark.parametrize("boundary", ["open", "periodic"])
def test_known_states(boundary):
    board = np.indices((32, 32)).sum(axis=0) % 2
    x = np.stack([np.zeros_like(board), np.ones_like(board), board]).astype(np.int8)
    original = x.copy()
    x.flags.writeable = False
    s = to_spins(x)
    assert s.dtype == np.float32
    np.testing.assert_array_equal(s, 2 * original - 1)
    m, absolute, c = observables(x, boundary=boundary)
    np.testing.assert_array_equal(m, [-1, 1, 0])
    np.testing.assert_array_equal(absolute, [1, 1, 0])
    np.testing.assert_array_equal(c, [[1]*4, [1]*4, [-1, 1, 1, 1]])
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("boundary", ["open", "periodic"])
def test_reference_and_flip(boundary):
    raw = np.random.default_rng(42).integers(2, size=(4, 32, 32), dtype=np.int8)
    m, a, c = observables(raw, boundary=boundary)
    np.testing.assert_allclose(c, [reference(x, boundary) for x in raw], atol=1e-7)
    assert np.all(np.abs(c) <= 1)
    flipped, abs_flip, c_flip = observables(1 - raw, boundary=boundary)
    np.testing.assert_array_equal(flipped, -m)
    np.testing.assert_array_equal(abs_flip, a)
    np.testing.assert_array_equal(c_flip, c)


def test_edges_and_bad_inputs():
    raw = np.zeros((32, 32), dtype=np.int8)
    raw[:, 0] = 1
    assert observables(raw, boundary="open")[2][0] == pytest.approx(30 / 31)
    assert observables(raw, boundary="periodic")[2][0] == pytest.approx(15 / 16)
    with pytest.raises(ValueError):
        observables(raw, boundary="invalid")
    for bad in (raw[:10], raw - 1, raw + 1, np.full(raw.shape, np.nan)):
        with pytest.raises(ValueError):
            to_spins(bad)
